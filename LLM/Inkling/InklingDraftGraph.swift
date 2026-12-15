import Foundation
import Metal

enum InkDraftSlot {
    static let taps = 0, fused = 1, fresh = 2, late = 3, parts = 4
    static let mark = 5, x = 6, h = 7, q = 8, k = 9, v = 10, mixed = 11
    static let res = 12, gate = 13, up = 14, act = 15, down = 16
    static let scores = 17, base = 18, state = 19, joined = 20, raw = 21
    static let latent = 22, bias = 23, logits = 24, tokens = 25, sure = 26
    static let kept = 27, keys = 28

    static func values(_ c: InklingDraftConfig) -> Int { keys + c.nLayer }

    static func count(_ c: InklingDraftConfig) -> Int { keys + 2 * c.nLayer }
}

enum InkDraftVar {
    static let tap = GraphVar.count
    static let keeps = GraphVar.count + 1
    static let reads = GraphVar.count + 2
    static let seen = 0, from = 1, total = 2, chunk = 3, chunks = 4
    static let bytes = 5, each = 6
    static let rings = reads + 2 * each

    static func count(_ c: InklingDraftConfig) -> Int { rings + c.nLayer }
}

enum InkDraftMark {
    static let commit = 0, remark = 1, marked = 2
    static let draft = 0, steps = 1
}

struct InkDraftParts {
    let cfg: InklingDraftConfig
    let gguf: GGUF
    let lead: String
    let weights: MetalContext
    let output: GGUFTensor
    let mixes: [[Float]]
    let markMix: [Float]
    let batch: Int
    let most: Int
    let chunks: Int
}

struct InkDraftBuilder {
    let p: InkDraftParts
    var g = Graph()
    var w: Wires

    private var c: InklingDraftConfig { p.cfg }
    private var rows: Val { .rows(1) }

    static func build(_ parts: InkDraftParts, drafts: Bool,
                      _ wires: inout Wires) throws -> Graph {
        var b = InkDraftBuilder(p: parts, w: wires)
        if drafts {
            try b.block()
        } else {
            try b.context()
        }
        wires = b.w
        return b.g
    }

    private func s(_ slot: Int, _ width: Int) -> Operand {
        Operand(slot: slot, len: rows.times(width * 4))
    }

    private func part(_ slot: Int, _ floats: Int) -> Operand {
        Operand(slot: slot, len: .k(floats * 4))
    }

    private func ring(_ layer: Int) -> Val { .of(InkDraftVar.rings + layer) }

    private func keys(_ layer: Int) -> Operand {
        Operand(slot: InkDraftSlot.keys + layer,
                len: ring(layer).times(c.kvDim * 2))
    }

    private func values(_ layer: Int) -> Operand {
        Operand(slot: InkDraftSlot.values(c) + layer,
                len: ring(layer).times(c.kvDim * 2))
    }

    private func named(_ name: String) throws -> GGUFTensor {
        try p.gguf.tensor(p.lead + name)
    }

    private func tensor(_ layer: Int, _ name: String) throws -> GGUFTensor {
        try named("blk.\(layer).\(name).weight")
    }

    private mutating func file(_ t: GGUFTensor) -> Operand {
        precondition(t.type == .f32, "\(t.name) is not F32")
        return w.bound(t, ref: p.weights.ref(t))
    }

    private mutating func gemm(_ t: GGUFTensor, _ x: Operand, _ out: Int,
                               n: Val) {
        g.gemm(w.weight(t, ref: p.weights.ref(t)), x: x,
               out: Operand(slot: out, len: n.times(t.dims[1] * 4)), n: n,
               fixed: true)
    }

    private mutating func norm(_ src: Operand, _ dst: Operand,
                               _ weight: GGUFTensor, width: Int,
                               groups: Val) {
        let scale = file(weight)
        InkBuilder.whole(&g, w.ctx, .inkUnit, [src, dst, scale],
                         [.k(width), .k(1), .f(c.eps)], groups: groups)
    }

    private mutating func rope(_ slot: Int, heads: Int) {
        g.kernel(.inkRope, [s(slot, heads * c.headDim)],
                 [.k(c.headDim), .k(heads), .k(c.nRot / 2),
                  .of(GraphVar.base),
                  .f(powf(c.theta, -2 / Float(c.nRot)))],
                 grid: .k(c.nRot / 2), high: .k(heads), deep: rows)
    }

    private mutating func fuse(_ mix: [Float], _ weight: GGUFTensor,
                               from: Val, groups: Val, _ out: Int) {
        let n = c.nEmbd
        let stride = p.batch * n
        let taps = Operand(
            slot: InkDraftSlot.taps, off: from.times(n * 4),
            len: Val(b: (3 * stride + groups.b * n) * 4,
                     a: groups.a * n * 4, v: groups.v))
        let dst = Operand(slot: out, len: groups.times(n * 4))
        g.kernel(.inkFuse, [taps, dst],
                 [.k(n), .k(stride)] + mix[0 ..< 4].map { part in
                     Val.f(part)
                 }, grid: .k(n), high: groups)
        norm(dst, dst, weight, width: n, groups: groups)
    }

    private mutating func stored(_ i: Int) throws {
        let kv = c.kvDim
        let fused = s(InkDraftSlot.fused, c.nEmbd)
        let fresh = s(InkDraftSlot.fresh, kv)
        fuse(p.mixes[i], try tensor(i, "ctx_norm"), from: .k(0),
             groups: rows, InkDraftSlot.fused)
        gemm(try tensor(i, "attn_k_ctx"), fused, InkDraftSlot.fresh, n: rows)
        gemm(try tensor(i, "attn_v_ctx"), fused, InkDraftSlot.late, n: rows)
        norm(fresh, fresh, try tensor(i, "attn_k_ctx_norm"),
             width: c.headDim, groups: rows.times(c.nHeadKV))
        rope(InkDraftSlot.fresh, heads: c.nHeadKV)
        g.kernel(.inkDstore,
                 [fresh, s(InkDraftSlot.late, kv), keys(i), values(i)],
                 [.k(kv), ring(i), .of(GraphVar.base)], grid: .k(kv),
                 high: rows)
    }

    private mutating func attend(_ i: Int) {
        let hd = c.headDim
        let per = c.nHead / c.nHeadKV
        let at = InkDraftVar.reads + (c.local[i] ? InkDraftVar.each : 0)
        let total = Val.of(at + InkDraftVar.total)
        let chunks = Val.of(at + InkDraftVar.chunks)
        let shape: [Val] = [
            .k(hd), .k(c.nHead), .k(per), .k(c.kvDim),
            .of(at + InkDraftVar.seen), .of(at + InkDraftVar.from),
        ]
        let scores = Operand(slot: InkDraftSlot.scores,
                             len: .of(at + InkDraftVar.bytes))
        let parts = part(InkDraftSlot.parts,
                         (p.chunks + 1) * c.nHeadKV * 24 * hd)
        g.kernel(.inkDscores,
                 [s(InkDraftSlot.q, c.nHead * hd), keys(i),
                  s(InkDraftSlot.k, c.kvDim), scores],
                 shape + [total, rows, ring(i),
                          .f(1 / Float(hd).squareRoot())],
                 grid: total, high: .k(c.nHeadKV))
        InkBuilder.whole(&g, w.ctx, .inkDsoft, [scores], [total],
                         groups: rows.times(c.nHead))
        g.kernel(.inkDattend,
                 [scores, values(i), s(InkDraftSlot.v, c.kvDim), parts],
                 shape + [.of(at + InkDraftVar.chunk), total, rows, ring(i)],
                 grid: chunks, high: .k(c.nHeadKV), lanes: hd)
        g.kernel(.inkDsum, [parts, s(InkDraftSlot.mixed, c.nHead * hd)],
                 [.k(hd), .k(c.nHead), .k(per), chunks], grid: .k(hd),
                 high: rows.times(per), deep: .k(c.nHeadKV))
    }

    private mutating func layer(_ i: Int) throws {
        let n = c.nEmbd
        let hd = c.headDim
        let ff = try tensor(i, "ffn_gate").dims[1]
        let x = s(InkDraftSlot.x, n)
        let h = s(InkDraftSlot.h, n)
        let res = s(InkDraftSlot.res, n)
        let q = s(InkDraftSlot.q, c.nHead * hd)
        let k = s(InkDraftSlot.k, c.kvDim)
        let all = rows.times(n)
        norm(x, h, try tensor(i, "attn_norm"), width: n, groups: rows)
        gemm(try tensor(i, "attn_q"), h, InkDraftSlot.q, n: rows)
        gemm(try tensor(i, "attn_k"), h, InkDraftSlot.k, n: rows)
        gemm(try tensor(i, "attn_v"), h, InkDraftSlot.v, n: rows)
        norm(q, q, try tensor(i, "attn_q_norm"), width: hd,
             groups: rows.times(c.nHead))
        norm(k, k, try tensor(i, "attn_k_norm"), width: hd,
             groups: rows.times(c.nHeadKV))
        rope(InkDraftSlot.q, heads: c.nHead)
        rope(InkDraftSlot.k, heads: c.nHeadKV)
        attend(i)
        gemm(try tensor(i, "attn_output"),
             s(InkDraftSlot.mixed, c.nHead * hd), InkDraftSlot.res, n: rows)
        g.kernel(.inkAdd, [res, x, res], [all], grid: all)
        norm(res, h, try tensor(i, "ffn_norm"), width: n, groups: rows)
        gemm(try tensor(i, "ffn_gate"), h, InkDraftSlot.gate, n: rows)
        gemm(try tensor(i, "ffn_up"), h, InkDraftSlot.up, n: rows)
        g.kernel(.inkDsilu,
                 [s(InkDraftSlot.gate, ff), s(InkDraftSlot.up, ff),
                  s(InkDraftSlot.act, ff)], [rows.times(ff)],
                 grid: rows.times(ff))
        gemm(try tensor(i, "ffn_down"), s(InkDraftSlot.act, ff),
             InkDraftSlot.down, n: rows)
        g.kernel(.inkAdd, [res, s(InkDraftSlot.down, n), x], [all],
                 grid: all)
    }

    private mutating func step(_ r: Int) throws {
        let n = c.nEmbd
        let rank = c.rank
        let vocab = c.nVocab
        let wide = p.output.dims[1]
        let table = try named("markov_w1.weight")
        let at = w.window(table, ref: p.weights.ref(table))
        let state = part(InkDraftSlot.state, rank)
        let latent = part(InkDraftSlot.latent, rank)
        let joined = part(InkDraftSlot.joined, 2 * rank + 2 * n)
        let logits = part(InkDraftSlot.logits, vocab)
        g.kernel(.inkMjoin,
                 [state, at.bound, part(InkDraftSlot.tokens, r),
                  part(InkDraftSlot.x, (r + 1) * n),
                  part(InkDraftSlot.mark, n), joined],
                 [at.at, .k(rank), .k(n), .k(r),
                  .k(GGUF.rowByteCount(table.type, rank))],
                 grid: .k(2 * rank + 2 * n))
        gemm(try named("joint_proj.weight"), joined, InkDraftSlot.raw,
             n: .k(1))
        let lean = file(try named("joint_proj.bias"))
        g.kernel(.inkMstate,
                 [part(InkDraftSlot.raw, 3 * rank), lean, state, latent],
                 [.k(rank)], grid: .k(rank))
        gemm(try named("markov_w2.weight"), latent, InkDraftSlot.bias,
             n: .k(1))
        let fold = file(try named("markov_w2.bias"))
        g.kernel(.inkMlogits,
                 [part(InkDraftSlot.base, (r - 1) * wide + vocab),
                  part(InkDraftSlot.bias, vocab), fold, logits],
                 [.k(vocab), .k((r - 1) * wide)], grid: .k(vocab))
        g.kernel(.argmaxRows,
                 [logits, Operand(slot: InkDraftSlot.tokens, off: .k(r * 4),
                                  len: .k(4))], [.k(vocab)], grid: .k(1))
        InkBuilder.whole(&g, w.ctx, .inkMsure,
                         [logits, part(InkDraftSlot.tokens, r + 1),
                          part(InkDraftSlot.sure, r + 1)],
                         [.k(vocab), .k(r), .f(c.softcap)], groups: .k(1))
        g.when = InkDraftVar.keeps
        g.kernel(.inkCopy,
                 [logits, Operand(slot: InkDraftSlot.kept,
                                  off: .k((r - 1) * vocab * 4),
                                  len: .k(vocab * 4))], [.k(vocab)],
                 grid: .k(vocab))
        g.when = -1
    }

    private mutating func context() throws {
        g.mark(InkDraftMark.commit)
        for i in 0 ..< c.nLayer { try stored(i) }
        g.mark(InkDraftMark.remark)
        fuse(p.markMix, try named("markov_ctx_norm.weight"),
             from: .of(InkDraftVar.tap), groups: .k(1), InkDraftSlot.mark)
        g.mark(InkDraftMark.marked)
    }

    private mutating func block() throws {
        let n = c.nEmbd
        let table = try named("markov_w1.weight")
        precondition(GGUF.rowByteCount(table.type, c.rank) > 0
                         && p.output.dims[0] == n,
                     "the head does not fit the trunk")
        g.mark(InkDraftMark.draft)
        for i in 0 ..< c.nLayer { try layer(i) }
        let x = s(InkDraftSlot.x, n)
        norm(x, x, try named("output_norm.weight"), width: n, groups: rows)
        let drafts = Val.rows(1, plus: -1)
        g.gemm(w.weight(p.output),
               x: Operand(slot: InkDraftSlot.x, off: .k(n * 4),
                          len: drafts.times(n * 4)),
               out: Operand(slot: InkDraftSlot.base,
                            len: drafts.times(p.output.dims[1] * 4)),
               n: drafts, fixed: true)
        for r in 1 ... p.most {
            g.mark(InkDraftMark.steps + r - 1)
            try step(r)
        }
        g.mark(InkDraftMark.steps + p.most)
    }
}
