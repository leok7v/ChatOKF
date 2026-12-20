import Foundation
import Metal

final class Gemma4MetalAssist {
    private let w: Gemma4Assist
    private let model: Gemma4Model
    private let ctx: MetalContext
    private let pools: [Int: MetalKVPool]
    private var scales: [String: SRQ] = [:]

    private let bCat, bx, bNormed, bContrib: MTLBuffer
    private let bQ, bAttnOut, bGateNull: MTLBuffer
    private let bFfnGate, bFfnUp, bClamp: MTLBuffer
    let bLogits: MTLBuffer
    let bBack: MTLBuffer
    private let bPick: MTLBuffer
    private let bScores: MTLBuffer
    private let bClusters: MTLBuffer
    private let clusterCount: Int
    private let perCluster: Int

    static let centroids = Flags.on("centroids")
    static let topClusters = max(1, Flags.int("top-clusters") ?? 32)

    private var usesCentroids: Bool {
        Gemma4MetalAssist.centroids && w.clustered && perCluster > 0
    }

    let slidingSource: Int
    let fullSource: Int

    private lazy var area = ArgArea(ctx)
    private(set) lazy var wires = Wires(ctx: ctx, scratch: GemmaDraftSlot.end)
    private(set) var graph: Graph?
    private var table: [MTLBuffer] = []

    init(_ model: Gemma4Model, _ head: Gemma4Assist, ctx: MetalContext,
         pools: [Int: MetalKVPool]) throws {
        w = head
        self.model = model
        self.ctx = ctx
        self.pools = pools
        let cfg = model.cfg
        var lastSliding = -1
        var lastFull = -1
        for il in 0..<cfg.nLayer where !cfg.isShared(il) {
            if cfg.isFull(il) { lastFull = il } else { lastSliding = il }
        }
        slidingSource = lastSliding
        fullSource = lastFull
        let maxHd = max(cfg.headDimSliding, cfg.headDimFull)
        let maxFF = head.layers.map { L in L.nFF }.max() ?? 0
        let nH = head.nHead
        bCat = ctx.makeF32(2 * head.backbone)
        bx = ctx.makeF32(head.nEmbd)
        bNormed = ctx.makeF32(head.nEmbd)
        bContrib = ctx.makeF32(head.nEmbd)
        bQ = ctx.makeF32(maxHd * nH)
        bAttnOut = ctx.makeF32(maxHd * nH)
        bGateNull = ctx.makeF32(maxHd * nH)
        bFfnGate = ctx.makeF32(maxFF)
        bFfnUp = ctx.makeF32(maxFF)
        bClamp = ctx.makeF32(max(maxFF, head.nEmbd, 2 * head.backbone))
        bLogits = ctx.makeF32(cfg.nVocab)
        bBack = ctx.makeF32(head.backbone)
        bPick = ctx.makeU32(1)
        clusterCount = head.centroids?.dims[1] ?? 0
        perCluster = clusterCount > 0 ? cfg.nVocab / clusterCount : 0
        bScores = ctx.makeF32(max(1, clusterCount))
        bClusters = ctx.makeU32(max(1, Gemma4MetalAssist.topClusters))
        let g = model.gguf
        for L in head.layers {
            for t in [L.wq, L.wo, L.ffnGate, L.ffnUp, L.ffnDown] {
                scales[t.name] = SRQ(g, t.name)
            }
            for t in [L.attnNorm, L.postAttnNorm, L.ffnNorm, L.postFfnNorm,
                      L.qNorm] {
                _ = try g.typed(t, [.bf16])
            }
        }
        _ = try g.typed(head.outputNorm, [.bf16])
        scales[head.output.name] = SRQ(g, head.output.name)
        scales[head.preProj.name] = SRQ(g, head.preProj.name)
        scales[head.postProj.name] = SRQ(g, head.postProj.name)
    }

    func seed(_ token: Int32) {
        bPick.contents().storeBytes(of: token, as: Int32.self)
    }

    private func framed(_ pos: Int) -> GraphFrame {
        GraphFrame(bufs: table, tensors: wires.tensors, refs: wires.refs,
                   pools: wires.pools, vars: [1, pos, pos, 0, 1], area: area,
                   srqs: wires.srqs, tables: wires.tables)
    }

    private func scratch() -> [MTLBuffer] {
        var out = SlotTable(GemmaDraftSlot.end)
        out.put(GemmaSlot.self, [
            .x: bx, .normed: bNormed, .contrib: bContrib, .q: bQ,
            .attnOut: bAttnOut, .gateNull: bGateNull, .ffnGate: bFfnGate,
            .ffnUp: bFfnUp, .clamp: bClamp,
        ])
        out.put(GemmaDraftSlot.self, [.back: bBack])
        out.idle([GemmaSlot.k, .v, .ple, .pleProj, .pleGate, .blocks], bx)
        return out.list
    }

    private func listed() -> Graph {
        if graph == nil {
            let made = GemmaBuilder.draft(
                GemmaParts(model: model, pools: pools, srqs: scales,
                           normed: bNormed, logits: bLogits, clamp: bClamp),
                GemmaDraft(head: w, cat: bCat, back: bBack, pick: bPick,
                           scores: bScores, clusters: bClusters,
                           sliding: slidingSource, full: fullSource,
                           per: perCluster,
                           top: usesCentroids
                               ? Gemma4MetalAssist.topClusters : 0),
                &wires)
            table = scratch() + wires.fixed
            let found = Verify.faults(made, framed(0))
            for line in found { Diag.shared.report("[graph] " + line) }
            precondition(found.isEmpty, "the graph of the gemma draft head "
                         + "has \(found.count) faults")
            graph = made
        }
        return graph!
    }

    func step(_ f: MetalEnc, hidden: MTLBuffer, at pos: Int, serial: Bool) {
        let g = listed()
        table[GemmaDraftSlot.back.rawValue] = hidden
        Runner.run(g, g.marks[0] ..< g.marks[1], f, framed(pos),
                   serial: serial)
    }

    func picked() -> Int32 {
        bPick.contents().assumingMemoryBound(to: Int32.self)[0]
    }
}
