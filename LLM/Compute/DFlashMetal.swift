import Foundation
import Metal

enum DraftSlot {
    static let feats = 0, g = 1, gn = 2, ik = 3, iv = 4, x = 5, nn = 6
    static let dyn = 7, cin = 8, q = 9, k = 10, v = 11, att = 12, aout = 13
    static let gt = 14, up = 15, logits = 16, gates = 17, ids = 18
    static let blocks = 19, pos3 = 20
    static let count = 21
}

enum DraftPart { case inject, injectOne, picture, block }

struct DraftParts {
    let s: DraftShape
    let layers: [DraftLayer]
    let fc, encNorm, outNorm, selHidden, embed, head: GGUFTensor
    let pools: [MetalKVPool]
    let proj: Int
    let rows: Int
    let thin: Int
}

struct DraftBuilder {
    let p: DraftParts
    let thin: Int
    var d: Sheet

    private var s: DraftShape { p.s }

    static func build(_ parts: DraftParts, _ part: DraftPart,
                      _ wires: inout Wires) -> Graph {
        let block = part == .block
        var b = DraftBuilder(p: parts, thin: block ? parts.thin : 0, d: Sheet(
            rows: block ? .k(parts.rows) : .rows(1), w: wires))
        if block {
            b.block()
        } else {
            b.inject(one: part == .injectOne, picture: part == .picture)
        }
        wires = b.d.w
        return b.d.g
    }

    private mutating func gemm(_ t: GGUFTensor, x: Operand, out: Operand) {
        d.g.gemm(d.w.weight(t), x: x, out: out, n: d.rows, thin: thin)
    }

    private mutating func norm(_ x: Operand, _ t: GGUFTensor, _ y: Operand) {
        Emit.rmsnormBatch(&d.g, &d.w, x: x, norm: t, y: y, n: s.embd,
                          rows: d.rows, eps: s.eps)
    }

    private mutating func heads(_ x: Operand, _ t: GGUFTensor, count: Int) {
        Emit.rmsnormRows(&d.g, &d.w, x: x, d: s.hd,
                         rows: d.rows.times(count), norm: t, eps: s.eps)
    }

    private mutating func turn(_ x: Operand, count: Int, one: Bool) {
        Emit.rope(&d.g, x: x, pos3: nil, one: one, rows: d.rows,
                  headDim: s.hd, heads: count, nRot: s.hd, base: s.base)
    }

    private mutating func inject(one: Bool, picture: Bool) {
        let n = s.embd, kv = s.kv * s.hd
        let made = d.span(DraftSlot.g, n), normed = d.span(DraftSlot.gn, n)
        let k = d.span(DraftSlot.ik, kv), v = d.span(DraftSlot.iv, kv)
        gemm(p.fc, x: d.span(DraftSlot.feats, s.targets.count * n),
               out: made)
        norm(made, p.encNorm, normed)
        let shape = KeyShape(headDim: s.hd, heads: s.kv, nRot: s.hd,
                             base: s.base, eps: s.eps)
        for (il, L) in p.layers.enumerated() {
            d.keys(KeyWeights(wk: L.wk, wv: L.wv, norm: L.kNorm), shape,
                   p.pools[il], x: normed, k: k, v: v, one: one,
                   paired: true,
                   pos3: picture ? d.span(DraftSlot.pos3, 3) : nil)
        }
    }

    private mutating func block() {
        let n = s.embd
        let x = d.span(DraftSlot.x, n), nn = d.span(DraftSlot.nn, n)
        d.g.embed(d.w.weight(p.embed), ids: d.span(DraftSlot.ids, 1), out: x,
                  width: n)
        for (il, L) in p.layers.enumerated() {
            attention(L, d.w.pool(p.pools[il]))
            feed(L)
        }
        norm(x, p.outNorm, nn)
        d.g.open()
        gemm(p.head, x: nn, out: d.span(DraftSlot.logits, p.head.dims[1]))
        gemm(p.selHidden, x: nn, out: d.span(DraftSlot.gates, s.rank))
        d.g.shut()
    }

    private mutating func conv(_ src: Operand, _ base: GGUFTensor,
                               _ out: Operand, side: Int) {
        let at = d.w.window(base)
        let total = d.rows.times(s.embd)
        d.g.kernel(.q4Dconv,
                   [src, d.span(DraftSlot.dyn, p.proj), at.bound, out],
                   [at.at, .k(s.embd), .k(s.group), .k(s.kernel), .k(side),
                    .k(s.block), .k(p.proj), total], grid: total)
    }

    private mutating func add(_ x: Operand, _ y: Operand) {
        let total = d.rows.times(s.embd)
        d.g.kernel(.addInplace, [x, y], [total], grid: total)
    }

    private mutating func lead(_ x: Operand, _ weight: GGUFTensor,
                               _ proj: GGUFTensor, _ base: GGUFTensor) {
        let nn = d.span(DraftSlot.nn, s.embd)
        norm(x, weight, nn)
        gemm(proj, x: nn, out: d.span(DraftSlot.dyn, p.proj))
        conv(nn, base, d.span(DraftSlot.cin, s.embd), side: 0)
    }

    private mutating func attention(_ L: DraftLayer, _ pool: Int) {
        let n = s.embd, kv = s.kv * s.hd, wide = s.heads * s.hd
        let x = d.span(DraftSlot.x, n)
        let cin = d.span(DraftSlot.cin, n), aout = d.span(DraftSlot.aout, n)
        let q = d.span(DraftSlot.q, wide), att = d.span(DraftSlot.att, wide)
        let k = d.span(DraftSlot.k, kv), v = d.span(DraftSlot.v, kv)
        lead(x, L.attnNorm, L.attnProj, L.attnBase)
        d.g.open()
        gemm(L.wq, x: cin, out: q)
        gemm(L.wk, x: cin, out: k)
        gemm(L.wv, x: cin, out: v)
        d.g.shut()
        d.g.open()
        heads(q, L.qNorm, count: s.heads)
        heads(k, L.kNorm, count: s.kv)
        d.g.shut()
        d.g.open()
        turn(q, count: s.heads, one: false)
        turn(k, count: s.kv, one: false)
        d.g.shut()
        d.g.append(pool: pool, k: k, v: v, kvDim: kv)
        d.g.attend(pool: pool,
                   AttendShape(headDim: s.hd, heads: s.heads, kvHeads: s.kv,
                               scale: 1 / Float(s.hd).squareRoot(), gated: 0,
                               window: s.window),
                   q: q, gate: q, out: att,
                   blocks: Operand(slot: DraftSlot.blocks,
                                   len: .k(2 * (p.rows + 8) * 4)))
        gemm(L.wo, x: att, out: cin)
        conv(cin, L.attnBase, aout, side: 1)
        add(aout, x)
    }

    private mutating func feed(_ L: DraftLayer) {
        let n = s.embd, ff = L.gate.dims[1]
        let x = d.span(DraftSlot.x, n)
        let cin = d.span(DraftSlot.cin, n), aout = d.span(DraftSlot.aout, n)
        let gt = d.span(DraftSlot.gt, ff), up = d.span(DraftSlot.up, ff)
        lead(aout, L.ffnNorm, L.ffnProj, L.ffnBase)
        d.g.open()
        gemm(L.gate, x: cin, out: gt)
        gemm(L.up, x: cin, out: up)
        d.g.shut()
        let total = d.rows.times(ff)
        d.g.kernel(.siluMul, [gt, up], [total], grid: total)
        gemm(L.down, x: gt, out: cin)
        conv(cin, L.ffnBase, x, side: 1)
        add(x, aout)
    }
}

final class DFlashMetal {
    let s: DraftShape
    let rows: Int
    private let parts: DraftParts
    private let selPrev, selNext: GGUFTensor
    private let ctx: MetalContext
    private let vocab: Int
    private let pools: [MetalKVPool]
    private let x, nn, dyn, cin, q, k, v, att, aout, gt, up: MTLBuffer
    private let logits, gates, ids, blocks: MTLBuffer
    private var g, gn, ik, iv: MTLBuffer?
    private(set) var wires: Wires
    private(set) var graphs: [DraftPart: Graph] = [:]
    private let area: ArgArea

    init(_ g: GGUF, _ s: DraftShape, ctx: MetalContext, embed: GGUFTensor,
         head: GGUFTensor, drafts: Int? = nil, evicts: Bool = false,
         thin: Int = 0) throws {
        self.s = s
        self.ctx = ctx
        rows = drafts.map { n in min(s.block, n + 1) } ?? s.block
        let layers = try (0..<s.layers).map { il in try DraftLayer(g, il) }
        selPrev = try g.tensor("dflash.selector_predecessor.weight")
        selNext = try g.tensor("dflash.selector_successor.weight")
        vocab = head.dims[1]
        let pages = MetalKVPool.pagesFor(g, P: 512)
        pools = (0..<s.layers).map { _ in
            MetalKVPool(device: ctx.device, P: 512, kvDim: s.kv * s.hd,
                        window: evicts && s.window > 0 ? s.window : nil,
                        capacity: pages)
        }
        let n = s.embd
        let ff = layers[0].gate.dims[1]
        let proj = layers[0].attnProj.dims[1]
        parts = try DraftParts(
            s: s, layers: layers, fc: g.tensor("dflash.fc.weight"),
            encNorm: g.tensor("dflash.enc.output_norm.weight"),
            outNorm: g.tensor("dflash.output_norm.weight"),
            selHidden: g.tensor("dflash.selector_hidden.weight"),
            embed: embed, head: head, pools: pools, proj: proj, rows: rows,
            thin: thin)
        x = ctx.makeF32(rows * n); nn = ctx.makeF32(rows * n)
        dyn = ctx.makeF32(rows * proj); cin = ctx.makeF32(rows * n)
        q = ctx.makeF32(rows * s.heads * s.hd)
        k = ctx.makeF32(rows * s.kv * s.hd)
        v = ctx.makeF32(rows * s.kv * s.hd)
        att = ctx.makeF32(rows * s.heads * s.hd)
        aout = ctx.makeF32(rows * n)
        gt = ctx.makeF32(rows * ff); up = ctx.makeF32(rows * ff)
        logits = ctx.makeF32(rows * vocab)
        gates = ctx.makeF32(rows * s.rank)
        ids = ctx.makeU32(rows)
        blocks = ctx.makeU32(2 * (rows + 8))
        wires = Wires(ctx: ctx, scratch: DraftSlot.count)
        area = ArgArea(bytes: 1 << 16, ctx.device)
    }

    var len: Int { pools[0].len }

    var stores: [Int: MetalKVPool] {
        var out: [Int: MetalKVPool] = [:]
        for (k, pool) in pools.enumerated() { out[1000 + k] = pool }
        return out
    }

    var width: Int { s.targets.count * s.embd }

    var chunkFloats: Int { 2 * s.embd + 2 * s.kv * s.hd }

    var blockLogits: [Float] { Array(logits.f32(rows * vocab)) }

    var blockGates: [Float] { Array(gates.f32(rows * s.rank)) }

    func truncate(to rows: Int) {
        for p in pools where p.len > rows { p.truncate(to: rows) }
    }

    private func grown(_ buf: MTLBuffer?, _ floats: Int) -> MTLBuffer {
        ctx.grown(buf, floats: floats, kept: false)
    }

    private func frame(_ feats: MTLBuffer?, _ pos3: MTLBuffer?, rows: Int,
                       rope: Int) -> GraphFrame {
        let spare = x
        return GraphFrame(
            bufs: [feats ?? spare, g ?? spare, gn ?? spare, ik ?? spare,
                   iv ?? spare, x, nn, dyn, cin, q, k, v, att, aout, gt, up,
                   logits, gates, ids, blocks, pos3 ?? spare] + wires.fixed,
            tensors: wires.tensors, refs: wires.refs, pools: wires.pools,
            vars: [rows, len, rope], area: area, srqs: wires.srqs)
    }

    private func run(_ part: DraftPart, _ f: MetalEnc, feats: MTLBuffer?,
                     pos3: MTLBuffer? = nil, rows: Int, rope: Int,
                     serial: Bool) {
        let fresh = graphs[part] == nil
        if fresh { graphs[part] = DraftBuilder.build(parts, part, &wires) }
        Runner.whole(graphs[part]!, f,
                     frame(feats, pos3, rows: rows, rope: rope), fresh: fresh,
                     owner: "the DFlash draft head", serial: serial)
    }

    func inject(_ f: MetalEnc, feats: MTLBuffer, rows N: Int, pos: Int,
                pos3: MTLBuffer? = nil, serial: Bool) {
        let n = s.embd, kvDim = s.kv * s.hd
        g = grown(g, N * n); gn = grown(gn, N * n)
        ik = grown(ik, N * kvDim); iv = grown(iv, N * kvDim)
        var part = N == 1 ? DraftPart.injectOne : .inject
        if pos3 != nil { part = .picture }
        run(part, f, feats: feats, pos3: pos3, rows: N, rope: pos,
            serial: serial)
    }

    static func bound(_ blocks: MTLBuffer, rows N: Int, at: Int,
                      causal: Bool) {
        let bp = blocks.u32(2 * (N + 8))
        for r in 0..<(N + 8) {
            let open = r < N && !causal
            bp[2 * r] = open ? UInt32(at) : 0
            bp[2 * r + 1] = open ? UInt32(at + N) : 0
        }
    }

    var floor: Float = 0

    func draft(_ anchor: Int32, pos0: Int, _ work: GPUWork,
               serial: Bool) -> [Int32] {
        let N = rows, at = len
        let idp = ids.contents().assumingMemoryBound(to: Int32.self)
        idp[0] = anchor
        for r in 1..<N { idp[r] = s.mask }
        DFlashMetal.bound(blocks, rows: N, at: at, causal: s.causal)
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        run(.block, MetalEnc(ctx: ctx, e: e, concurrent: true), feats: nil,
            rows: N, rope: pos0, serial: serial)
        e.endEncoding()
        let ok = work.commit(cb, "dflash.draft", touching: [:])
        truncate(to: at)
        var out: [Int32] = []
        if ok {
            out = DFlash.walk(
                anchor, s, rows: N,
                logits: UnsafePointer(logits.f32(N * vocab).baseAddress!),
                gates: UnsafePointer(gates.f32(N * s.rank).baseAddress!),
                vocab: vocab, prev: selPrev, next: selNext, floor: floor)
        }
        return out
    }
}
