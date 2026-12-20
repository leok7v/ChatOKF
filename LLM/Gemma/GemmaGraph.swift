import Foundation
import Metal

enum GemmaSlot: Int, GraphSlot {
    case x = 0, normed, contrib, q, k, v, attnOut, gateNull, ffnGate, ffnUp
    case ple, pleProj, pleGate, clamp, blocks
    static let parts = 3
}

enum GemmaTrunkSlot: Int, GraphSlot { case wide = 15 }

enum GemmaDraftSlot: Int, GraphSlot { case back = 15 }

struct GemmaRegime {
    let one: Bool
    let blocked: Bool
    var all = false
    var few = 0

    var key: Int {
        (one ? 1 : 0) | (blocked ? 2 : 0) | (all ? 4 : 0) | few << 3
    }
}

struct GemmaParts {
    let model: Gemma4Model
    let pools: [Int: MetalKVPool]
    let srqs: [String: SRQ]
    var normed: MTLBuffer? = nil
    var logits: MTLBuffer? = nil
    var clamp: MTLBuffer? = nil
    var ffn = Skips.runs("ffn")
}

struct GemmaDraft {
    let head: Gemma4Assist
    let cat: MTLBuffer
    let back: MTLBuffer
    let pick: MTLBuffer
    let scores: MTLBuffer
    let clusters: MTLBuffer
    let sliding: Int
    let full: Int
    let per: Int
    let top: Int
}

struct GemmaBuilder {
    let p: GemmaParts
    let regime: GemmaRegime
    let width: Int
    let activation: GemmaActivation
    var g = Graph()
    var w: Wires

    private var cfg: Gemma4Config { p.model.cfg }
    var rows: Val { regime.one ? .k(1) : .rows(1) }

    static func build(_ parts: GemmaParts, _ regime: GemmaRegime,
                      _ wires: inout Wires) -> Graph {
        var b = GemmaBuilder(p: parts, regime: regime,
                             width: parts.model.cfg.nEmbd,
                             activation: parts.model.cfg.activation, w: wires)
        b.chunk()
        wires = b.w
        return b.g
    }

    static func draft(_ parts: GemmaParts, _ d: GemmaDraft,
                      _ wires: inout Wires) -> Graph {
        var b = GemmaBuilder(p: parts,
                             regime: GemmaRegime(one: true, blocked: false),
                             width: d.head.nEmbd,
                             activation: parts.model.cfg.activation, w: wires)
        b.step(d)
        wires = b.w
        return b.g
    }

    func s(_ slot: some GraphSlot, _ width: Int) -> Operand {
        slot.span(rows.times(width * 4))
    }

    func named(_ name: String) -> GGUFTensor {
        p.model.gguf.known(name)
    }

    private func srq(_ t: GGUFTensor) -> SRQ { p.srqs[t.name] ?? SRQ.none }

    private func fused(_ t: GGUFTensor) -> Bool {
        let c = srq(t)
        return regime.one && t.type == .q4_0
            && (c.input.active || c.output.active)
    }

    mutating func linear(_ t: GGUFTensor, x: Operand, out: some GraphSlot) {
        linear(t, x: x, to: out.rawValue)
    }

    private mutating func linear(_ t: GGUFTensor, x: Operand, to slot: Int) {
        g.linear(w.weight(t, srq: srq(t)), x: x,
                 out: Operand(slot: slot, len: rows.times(t.dims[1] * 4)),
                 scratch: s(GemmaSlot.clamp, t.dims[0]), n: rows)
    }

    mutating func batchNorm(_ t: GGUFTensor, from x: some GraphSlot,
                            to y: some GraphSlot) {
        let at = w.window(t)
        g.kernel(.rmsnormBatchBF16, [s(x, width), at.bound, s(y, width)],
                 [at.at, .k(width), .f(cfg.eps)], grid: rows)
    }

    private mutating func together(_ on: Bool, _ body: (inout Self) -> Void) {
        if on { g.open() }
        body(&self)
        if on { g.shut() }
    }

    private mutating func chunk() {
        let c = cfg
        if c.hasPerLayerInputs { perLayer() }
        batchNorm(named("blk.0.attn_norm.weight"), from: GemmaSlot.x,
                  to: GemmaSlot.normed)
        for il in 0 ..< c.nLayer {
            g.mark(GemmaSlot.parts * il)
            attention(il)
            g.mark(GemmaSlot.parts * il + 1)
            feedForward(il)
            g.mark(GemmaSlot.parts * il + 2)
            tail(il)
        }
        g.mark(GemmaSlot.parts * c.nLayer)
        let output = p.model.output
        let head = w.weight(output, srq: srq(output))
        let logits = w.whole(p.logits!)
        g.linear(head, x: w.whole(p.normed!), out: logits,
                 scratch: w.whole(p.clamp!), n: .k(1))
        Emit.softcap(&g, logits, count: .k(c.nVocab), cap: c.logitSoftcap)
        g.mark(GemmaSlot.parts * c.nLayer + 1)
        if regime.all {
            let wide = s(GemmaTrunkSlot.wide, c.nVocab)
            g.linear(head, x: s(GemmaSlot.normed, c.nEmbd), out: wide,
                     scratch: s(GemmaSlot.clamp, output.dims[0]), n: rows)
            Emit.softcap(&g, wide, count: rows.times(c.nVocab),
                         cap: c.logitSoftcap)
        }
        g.mark(GemmaSlot.parts * c.nLayer + 2)
    }

    private mutating func perLayer() {
        let c = cfg
        let width = c.nLayer * c.perLayerDim
        let proj = p.model.perLayerModelProj!
        let made = s(GemmaSlot.pleProj, width)
        g.gemm(w.weight(proj), x: s(GemmaSlot.x, c.nEmbd), out: made,
               n: rows)
        g.kernel(.scaleInplace, [made],
                 [rows.times(width), .f(1 / Float(c.nEmbd).squareRoot())],
                 grid: rows.times(width))
        let norm = w.window(named("per_layer_proj_norm.weight"))
        g.kernel(.rmsnormRowsBF16, [made, norm.bound],
                 [norm.at, .k(c.perLayerDim), .k(0), .f(c.eps)],
                 grid: rows.times(c.nLayer))
        g.kernel(.addScaled, [s(GemmaSlot.ple, width), made],
                 [rows.times(width), .f(1 / Float(2).squareRoot())],
                 grid: rows.times(width))
    }

    private mutating func normAddNorm(post: GGUFTensor, pre: GGUFTensor?,
                                      scale: Float) {
        let after = w.window(post)
        let before = pre.map { t in w.window(t) }
        g.kernel(.normAddNormBF16,
                 [s(GemmaSlot.x, width), s(GemmaSlot.contrib, width),
                  after.bound, (before ?? after).bound,
                  s(GemmaSlot.normed, width)],
                 [after.at, before?.at ?? .k(0), .k(width), .f(cfg.eps),
                  .f(scale), .k(before == nil ? 0 : 1)], grid: rows)
    }

    private func nextNorm(_ il: Int) -> GGUFTensor {
        named(il + 1 < cfg.nLayer ? "blk.\(il + 1).attn_norm.weight"
                                  : "output_norm.weight")
    }

    mutating func activate(a: Operand, b: Operand, n: Val,
                                   from: Int) {
        if activation == .geluTanh {
            g.kernel(.geluMul, [a, b], [n, .k(from)], grid: n)
        } else {
            precondition(from == 0, "silu_mul takes no b offset")
            g.kernel(.siluMul, [a, b], [n], grid: n)
        }
    }

    private mutating func rope(_ x: Operand, hd: Int, heads: Int, full: Bool) {
        let c = cfg
        let turned = full ? c.rotatedPairsFull : c.rotatedPairsSliding
        let shape: [Val] = [.k(hd), .k(heads), .k(turned),
                            .f(full ? c.ropeBaseFull : c.ropeBaseSliding)]
        if regime.one {
            g.kernel(.ropeGemma, [x], shape + [.of(GraphVar.base)],
                     grid: .k(heads * turned))
        } else {
            g.kernel(.ropeGemmaBatch, [x],
                     shape + [.of(GraphVar.base), rows],
                     grid: rows.times(heads * turned))
        }
    }

    mutating func rowNorm(_ x: Operand, d: Int, heads: Int,
                          weight: GGUFTensor?) {
        if let weight {
            let at = w.window(weight)
            g.kernel(.rmsnormRowsBF16, [x, at.bound],
                     [at.at, .k(d), .k(0), .f(cfg.eps)],
                     grid: rows.times(heads))
        } else {
            g.kernel(.rmsnormRowsNoweight, [x],
                     [.k(0), .k(d), .k(0), .f(cfg.eps)],
                     grid: rows.times(heads))
        }
    }

    private mutating func attention(_ il: Int) {
        let c = cfg
        let L = p.model.layers[il]
        let hd = c.headDim(il), full = c.isFull(il), nKV = L.nHeadKV
        let own = !c.isShared(il)
        let normed = s(GemmaSlot.normed, c.nEmbd)
        let q = s(GemmaSlot.q, hd * c.nHead)
        let k = s(GemmaSlot.k, hd * nKV), v = s(GemmaSlot.v, hd * nKV)
        let wv = L.wv ?? L.wk
        let products = [L.wq] + (own ? [L.wk!, wv!] : [])
        together(products.allSatisfy { t in fused(t) }) { b in
            b.linear(L.wq, x: normed, out: GemmaSlot.q)
            if own {
                b.linear(L.wk!, x: normed, out: GemmaSlot.k)
                b.linear(wv!, x: normed, out: GemmaSlot.v)
            }
        }
        together(regime.one) { b in
            b.rowNorm(q, d: hd, heads: c.nHead,
                      weight: b.named("blk.\(il).attn_q_norm.weight"))
            if own {
                b.rowNorm(k, d: hd, heads: nKV,
                          weight: b.named("blk.\(il).attn_k_norm.weight"))
                b.rowNorm(v, d: hd, heads: nKV, weight: nil)
            }
        }
        together(regime.one) { b in
            b.rope(q, hd: hd, heads: c.nHead, full: full)
            if own { b.rope(k, hd: hd, heads: nKV, full: full) }
        }
        let pool = w.pool(p.pools[own ? il : c.sharedSource(il)]!)
        if own {
            g.append(pool: pool, k: k, v: v, kvDim: hd * nKV,
                     reserve: false)
        }
        attended(pool, hd: hd, heads: c.nHead, kvHeads: nKV, full: full,
                 wo: L.wo)
    }

    private mutating func attended(_ pool: Int, hd: Int, heads: Int,
                                   kvHeads: Int, full: Bool,
                                   wo: GGUFTensor) {
        let out = s(GemmaSlot.attnOut, hd * heads)
        g.attend(pool: pool,
                 AttendShape(headDim: hd, heads: heads, kvHeads: kvHeads,
                             scale: 1, gated: 0,
                             window: full ? 0 : cfg.slidingWindow),
                 q: s(GemmaSlot.q, hd * heads),
                 gate: s(GemmaSlot.gateNull, hd * heads), out: out,
                 blocks: regime.blocked
                     ? GemmaSlot.blocks.span(.rows(8, plus: 64)) : nil)
        linear(wo, x: out, out: GemmaSlot.contrib)
    }

    private mutating func feedForward(_ il: Int) {
        let L = p.model.layers[il]
        normAddNorm(post: named("blk.\(il).post_attn_norm.weight"),
                    pre: named("blk.\(il).ffn_norm.weight"), scale: 1)
        if p.ffn, let experts = L.experts {
            GemmaExpertLayer.add(&self, il, L, experts)
        } else if p.ffn {
            mlp(gate: L.ffnGate, up: L.ffnUp, down: L.ffnDown, nFF: L.nFF)
        } else {
            Emit.zeroed(&g, s(GemmaSlot.contrib, width),
                        count: rows.times(width))
        }
    }

    mutating func mlp(gate: GGUFTensor, up: GGUFTensor, down: GGUFTensor,
                      nFF: Int) {
        let normed = s(GemmaSlot.normed, width)
        together(fused(gate) && fused(up)) { b in
            b.linear(gate, x: normed, out: GemmaSlot.ffnGate)
            b.linear(up, x: normed, out: GemmaSlot.ffnUp)
        }
        let gated = s(GemmaSlot.ffnGate, nFF)
        activate(a: gated, b: s(GemmaSlot.ffnUp, nFF), n: rows.times(nFF),
                 from: 0)
        linear(down, x: gated, out: GemmaSlot.contrib)
    }

    private mutating func step(_ d: GemmaDraft) {
        let c = cfg, head = d.head
        let cat = w.whole(d.cat), pick = w.whole(d.pick)
        let normed = s(GemmaSlot.normed, width)
        g.mark(0)
        g.gather(w.table(p.model.tokEmbd), ids: pick,
                 out: Operand(slot: cat.slot, len: .k(head.backbone * 4)),
                 count: head.backbone, scale: c.embedScale)
        let bytes = Val.k(head.backbone * 4)
        g.copy(GemmaDraftSlot.back.span(bytes),
               out: Operand(slot: cat.slot, off: bytes, len: bytes),
               bytes: bytes)
        linear(head.preProj, x: cat, out: GemmaSlot.x)
        let first = w.window(head.layers[0].attnNorm)
        g.kernel(.rmsnormBF16, [s(GemmaSlot.x, width), first.bound, normed],
                 [first.at, .k(width), .f(c.eps)], grid: .k(1))
        for il in 0 ..< head.nLayer { draftLayer(d, il) }
        if d.top > 0 {
            clustered(d, normed, pick)
        } else {
            let logits = w.whole(p.logits!)
            linear(head.output, x: normed, to: logits.slot)
            g.kernel(.argmaxRows, [logits, pick], [.k(c.nVocab)],
                     grid: .k(1))
        }
        linear(head.postProj, x: normed, to: w.slot(d.back))
        g.mark(1)
    }

    private mutating func clustered(_ d: GemmaDraft, _ normed: Operand,
                                    _ pick: Operand) {
        let centroids = d.head.centroids!, output = d.head.output
        let count = centroids.dims[1]
        precondition(count <= 2048,
                     "assist_top_clusters stages the scores in s[2048]; "
                     + "asked for \(count)")
        precondition(output.type == .q4_0,
                     "assist_cluster_argmax reads the q4_0 row layout; "
                     + "\(output.name) is \(output.type)")
        let scores = w.whole(d.scores), clusters = w.whole(d.clusters)
        g.gemm(w.weight(centroids), x: normed, out: scores, n: .k(1))
        g.kernel(.assistTopClusters, [scores, clusters],
                 [.k(count), .k(d.top)], grid: .k(1))
        let table = w.window(output)
        let order = w.window(d.head.tokenOrdering!)
        g.kernel(.assistClusterArgmax,
                 [table.bound, normed, order.bound, clusters, pick],
                 [table.at, order.at, .k(width), .k(d.per), .k(d.top),
                  .k(GGUF.rowByteCount(output.type, width))], grid: .k(1))
    }

    private mutating func draftLayer(_ d: GemmaDraft, _ il: Int) {
        let c = cfg, head = d.head
        let L = head.layers[il]
        let full = head.isFull(il)
        let hd = full ? c.headDimFull : c.headDimSliding
        let q = s(GemmaSlot.q, hd * head.nHead)
        linear(L.wq, x: s(GemmaSlot.normed, width), out: GemmaSlot.q)
        rowNorm(q, d: hd, heads: head.nHead, weight: L.qNorm)
        rope(q, hd: hd, heads: head.nHead, full: full)
        attended(w.pool(p.pools[full ? d.full : d.sliding]!), hd: hd,
                 heads: head.nHead,
                 kvHeads: full ? c.nHeadKVFull : c.nHeadKV, full: full,
                 wo: L.wo)
        normAddNorm(post: L.postAttnNorm, pre: L.ffnNorm, scale: 1)
        mlp(gate: L.ffnGate, up: L.ffnUp, down: L.ffnDown, nFF: L.nFF)
        normAddNorm(post: L.postFfnNorm,
                    pre: il + 1 < head.nLayer ? head.layers[il + 1].attnNorm
                                              : head.outputNorm,
                    scale: L.layerScalar)
    }

    private mutating func tail(_ il: Int) {
        let c = cfg
        let L = p.model.layers[il]
        let post = named("blk.\(il).post_ffn_norm.weight")
        if c.hasPerLayerInputs {
            normAddNorm(post: post, pre: nil, scale: 1)
            linear(L.perLayerGate!, x: s(GemmaSlot.x, c.nEmbd),
                   out: GemmaSlot.pleGate)
            let gate = s(GemmaSlot.pleGate, c.perLayerDim)
            let table = s(GemmaSlot.ple, c.nLayer * c.perLayerDim)
            let from = il * c.perLayerDim
            if regime.one {
                activate(a: gate, b: table, n: .k(c.perLayerDim), from: from)
            } else {
                precondition(c.activation == .geluTanh, "gelu_mul_rows is "
                             + "the only strided form")
                g.kernel(.geluMulRows, [gate, table],
                         [.k(c.perLayerDim), rows, .k(c.perLayerDim),
                          .k(c.nLayer * c.perLayerDim), .k(from)],
                         grid: rows.times(c.perLayerDim))
            }
            linear(L.perLayerProj!, x: gate, out: GemmaSlot.contrib)
            normAddNorm(post: named("blk.\(il).per_layer_post_norm.weight"),
                        pre: nextNorm(il), scale: L.layerScalar)
        } else {
            normAddNorm(post: post, pre: nextNorm(il), scale: L.layerScalar)
        }
    }
}
