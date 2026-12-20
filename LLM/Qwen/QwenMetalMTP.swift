// The nextn drafter on the GPU with its own KV pool; mirrors llama.cpp
// qwen35.cpp graph_mtp. Leaves h_nextn for the tied lm_head.
import Foundation
import Metal

enum MTPSlot {
    static let embed = 0, cat = 1, cur = 2, normed = 3, contrib = 4
    static let qFull = 5, q = 6, gate = 7, k1 = 8, v1 = 9, attnOut = 10
    static let ffnGate = 11, ffnUp = 12, hidden = 13, logits = 14, rot = 15
    static let fed = 16, ids = 17, x = 18, past = 19
    static let seedCat = 20, seedCur = 21, seedNormed = 22
    static let seedK = 23, seedV = 24, pos3 = 25
    static let count = 26
}

enum MTPVar {
    static let token = 3, at = 4, step = 5
}

enum MTPPart {
    case first, chained, row, lead, seed, seedOne, picture, pictureOne
}

struct MTPParts {
    let cfg: QwenConfig
    let w: QwenMTP
    let embed, head: GGUFTensor
    let fold: FoldBuffers?
    let pool: MetalKVPool
}

struct MTPBuilder {
    let p: MTPParts
    var d: Sheet

    private var cfg: QwenConfig { p.cfg }

    static func build(_ parts: MTPParts, _ part: MTPPart,
                      _ wires: inout Wires) -> Graph {
        let single = part == .first || part == .chained || part == .row
        var b = MTPBuilder(p: parts, d: Sheet(
            rows: single ? .k(1) : .rows(1), w: wires))
        switch part {
        case .first, .chained: b.step(chained: part == .chained)
        case .row: b.row()
        case .lead: b.lead()
        case .seed, .seedOne: b.seed(one: part == .seedOne, picture: false)
        case .picture, .pictureOne:
            b.seed(one: part == .pictureOne, picture: true)
        }
        wires = b.d.w
        return b.d.g
    }

    private mutating func norm(_ x: Operand, _ t: GGUFTensor, _ y: Operand) {
        Emit.rmsnorm(&d.g, &d.w, x: x, norm: t, y: y, n: cfg.nEmbd,
                     eps: cfg.eps)
    }

    private mutating func keys(x: Operand, k: Int, v: Int, one: Bool,
                               picture: Bool = false) {
        let c = cfg, kv = c.headDim * c.nHeadKV
        d.keys(KeyWeights(wk: p.w.wk, wv: p.w.wv, norm: p.w.kNorm),
               KeyShape(headDim: c.headDim, heads: c.nHeadKV, nRot: c.nRot,
                        base: c.ropeBase, eps: c.eps),
               p.pool, x: x, k: d.span(k, kv), v: d.span(v, kv), one: one,
               paired: false, pos3: picture ? d.span(MTPSlot.pos3, 3) : nil)
    }

    private mutating func input(chained: Bool) {
        let c = cfg, n = c.nEmbd, row = n * 4
        let embed = d.span(MTPSlot.embed, n), cur = d.span(MTPSlot.cur, n)
        let table = d.w.weight(p.embed)
        if chained {
            d.g.embed(table,
                      ids: Operand(slot: MTPSlot.ids,
                                   off: Val(a: 4, v: MTPVar.step),
                                   len: .k(4)),
                      out: embed, width: n)
        } else {
            d.g.dequant(table, row: .of(MTPVar.token), out: embed, width: n)
        }
        if let fb = p.fold, let turn = fb.fold.inverseTransform(p.embed) {
            Emit.hadamard(&d.g, &d.w, x: embed, out: embed,
                          signs: fb.signs[n]!, K: n, rows: .k(1),
                          block: turn.block, inverse: true)
        }
        norm(embed, p.w.enorm, Operand(slot: MTPSlot.cat, len: .k(row)))
        norm(Operand(slot: MTPSlot.fed, off: .of(MTPVar.at), len: .k(row)),
             p.w.hnorm,
             Operand(slot: MTPSlot.cat, off: .k(row), len: .k(row)))
        d.gemm(p.w.ehProj, x: d.span(MTPSlot.cat, 2 * n), out: cur)
        norm(cur, p.w.attnNorm, d.span(MTPSlot.normed, n))
    }

    private mutating func row() {
        input(chained: false)
        keys(x: d.span(MTPSlot.normed, cfg.nEmbd), k: MTPSlot.k1,
             v: MTPSlot.v1, one: true)
    }

    private mutating func attention() {
        let c = cfg, heads = c.headDim * c.nHead
        let normed = d.span(MTPSlot.normed, c.nEmbd)
        let qFull = d.span(MTPSlot.qFull, 2 * heads)
        let q = d.span(MTPSlot.q, heads), gate = d.span(MTPSlot.gate, heads)
        let out = d.span(MTPSlot.attnOut, heads)
        d.gemm(p.w.wq, x: normed, out: qFull)
        d.g.kernel(.splitQGate, [qFull, q, gate],
                   [.k(c.headDim), .k(c.nHead)], grid: .k(heads))
        Emit.rmsnormRows(&d.g, &d.w, x: q, d: c.headDim, rows: .k(c.nHead),
                         norm: p.w.qNorm, eps: c.eps)
        Emit.rope(&d.g, x: q, pos3: nil, one: true, rows: d.rows,
                  headDim: c.headDim, heads: c.nHead, nRot: c.nRot,
                  base: c.ropeBase)
        keys(x: normed, k: MTPSlot.k1, v: MTPSlot.v1, one: true)
        d.g.attend(pool: d.w.pool(p.pool),
                   AttendShape(headDim: c.headDim, heads: c.nHead,
                               kvHeads: c.nHeadKV,
                               scale: 1 / Float(c.headDim).squareRoot(),
                               gated: 1, window: 0),
                   q: q, gate: gate, out: out)
        d.gemm(p.w.wo, x: out, out: d.span(MTPSlot.contrib, c.nEmbd))
    }

    private mutating func step(chained: Bool) {
        let c = cfg, n = c.nEmbd
        let cur = d.span(MTPSlot.cur, n)
        let contrib = d.span(MTPSlot.contrib, n)
        let normed = d.span(MTPSlot.normed, n)
        let gate = d.span(MTPSlot.ffnGate, c.nFF)
        let up = d.span(MTPSlot.ffnUp, c.nFF)
        input(chained: chained)
        attention()
        d.g.kernel(.addInplace, [cur, contrib], [.k(n)], grid: .k(n))
        norm(cur, p.w.attnPostNorm, normed)
        d.gemm(p.w.ffnGate, x: normed, out: gate)
        d.gemm(p.w.ffnUp, x: normed, out: up)
        d.g.kernel(.siluMul, [gate, up], [.k(c.nFF)], grid: .k(c.nFF))
        d.gemm(p.w.ffnDown, x: gate, out: contrib)
        d.g.kernel(.addInplace, [cur, contrib], [.k(n)], grid: .k(n))
        norm(cur, p.w.headNorm, d.span(MTPSlot.hidden, n))
        head()
    }

    private mutating func head() {
        let c = cfg, n = c.nEmbd
        let logits = d.span(MTPSlot.logits, c.nVocab)
        var fed = d.span(MTPSlot.hidden, n)
        if let fb = p.fold, let turn = fb.fold.transform(p.head) {
            let rot = d.span(MTPSlot.rot, n)
            Emit.hadamard(&d.g, &d.w, x: fed, out: rot, signs: fb.signs[n]!,
                          K: n, rows: .k(1), block: turn.block,
                          inverse: false)
            fed = rot
        }
        d.gemm(p.head, x: fed, out: logits)
        d.g.kernel(.argmaxRows,
                   [logits, Operand(slot: MTPSlot.ids,
                                    off: Val(b: 4, a: 4, v: MTPVar.step),
                                    len: .k(4))],
                   [.k(c.nVocab)], grid: .k(1))
    }

    private mutating func lead() {
        let c = cfg, n = c.nEmbd
        Emit.rmsnormBatch(&d.g, &d.w, x: d.span(MTPSlot.x, n),
                          norm: p.w.enorm, y: d.span(MTPSlot.seedCat, 2 * n),
                          n: n, rows: d.rows, eps: c.eps, apart: 2 * n)
    }

    private mutating func seed(one: Bool, picture: Bool) {
        let c = cfg, n = c.nEmbd, wide = 2 * n
        let cur = d.span(MTPSlot.seedCur, n)
        let normed = d.span(MTPSlot.seedNormed, n)
        norm(Operand(slot: MTPSlot.fed, len: .k(n * 4)), p.w.hnorm,
             Operand(slot: MTPSlot.seedCat, off: .k(n * 4), len: .k(n * 4)))
        if !one {
            let rest = Val.rows(1, plus: -1)
            Emit.rmsnormBatch(
                &d.g, &d.w,
                x: Operand(slot: MTPSlot.past, len: rest.times(n * 4)),
                norm: p.w.hnorm,
                y: Operand(slot: MTPSlot.seedCat, off: .k((wide + n) * 4),
                           len: Val(b: -(wide + n) * 4, a: wide * 4,
                                    v: GraphVar.rows)),
                n: n, rows: rest, eps: c.eps, apart: wide)
        }
        d.gemm(p.w.ehProj, x: d.span(MTPSlot.seedCat, wide), out: cur)
        Emit.rmsnormBatch(&d.g, &d.w, x: cur, norm: p.w.attnNorm, y: normed,
                          n: n, rows: d.rows, eps: c.eps)
        keys(x: normed, k: MTPSlot.seedK, v: MTPSlot.seedV, one: one,
             picture: picture)
    }
}

final class QwenMetalMTP {
    private let parts: MTPParts
    let pool: MetalKVPool
    private(set) var origin = 0
    private let own: [MTLBuffer]
    private(set) var wires: Wires
    private(set) var graphs: [MTPPart: Graph] = [:]
    private let area: ArgArea

    init(_ model: QwenModel, _ w: QwenMTP, ctx: MetalContext, pageP: Int) {
        let c = model.cfg
        let heads = c.headDim * c.nHead, kv = c.headDim * c.nHeadKV
        pool = MetalKVPool(device: ctx.device, P: pageP, kvDim: kv,
                           capacity: MetalKVPool.pagesFor(model.gguf,
                                                          P: pageP))
        parts = MTPParts(cfg: c, w: w, embed: model.tokEmbd,
                         head: model.output, fold: FoldBuffers(model, ctx),
                         pool: pool)
        let floats = [c.nEmbd, 2 * c.nEmbd, c.nEmbd, c.nEmbd, c.nEmbd,
                      2 * heads, heads, heads, kv, kv, heads, c.nFF, c.nFF,
                      c.nEmbd, c.nVocab, c.nEmbd]
        own = floats.map { count in ctx.makeF32(count) }
        wires = Wires(ctx: ctx, scratch: MTPSlot.count)
        area = ArgArea(bytes: 1 << 16, ctx.device)
    }

    var cached: Int { pool.len }

    var end: Int { origin + pool.len }

    var lastHidden: [Float] {
        Array(own[MTPSlot.hidden].f32(parts.cfg.nEmbd))
    }

    var lastLogits: [Float] {
        Array(own[MTPSlot.logits].f32(parts.cfg.nVocab))
    }

    func reset() { reorigin(at: 0) }

    func reorigin(at position: Int) {
        pool.truncate(to: 0)
        origin = position
    }

    func adopt(origin position: Int) { origin = position }

    func truncate(to n: Int) { pool.truncate(to: n) }

    func cut(at position: Int) {
        truncate(to: min(pool.len, max(0, position - origin)))
    }

    func snapshot() -> MetalKVPool.Snapshot { pool.snapshot() }

    func restore(_ s: MetalKVPool.Snapshot, origin position: Int) {
        pool.restore(s)
        origin = position
    }

    private struct Lent {
        var fed: MTLBuffer? = nil
        var ids: MTLBuffer? = nil
        var x: MTLBuffer? = nil
        var past: MTLBuffer? = nil
        var seed: QwenMTPSeedScratch? = nil
        var pos3: MTLBuffer? = nil
    }

    private func run(_ part: MTPPart, _ f: MetalEnc, _ lent: Lent,
                     rows: Int, rope: Int, token: Int = 0, at: Int = 0,
                     step: Int = 0) {
        let fresh = graphs[part] == nil
        if fresh { graphs[part] = MTPBuilder.build(parts, part, &wires) }
        let spare = own[0], s = lent.seed
        let bound = [lent.fed, lent.ids, lent.x, lent.past, s?.cat, s?.cur,
                     s?.normed, s?.k1, s?.v1, lent.pos3].map { b in
                         b ?? spare
                     }
        Runner.whole(
            graphs[part]!, f, GraphFrame(
                bufs: own + bound + wires.fixed, tensors: wires.tensors,
                refs: wires.refs, pools: wires.pools,
                vars: [rows, pool.len, rope, token, at, step], area: area,
                srqs: wires.srqs),
            fresh: fresh, owner: "the MTP head of Qwen")
    }

    func encodeDrafts(_ f: MetalEnc, token: Int, prev: MTLBuffer,
                      ids: MTLBuffer, count: Int, ropePos: Int) {
        for i in 0 ..< count {
            run(i == 0 ? .first : .chained, f,
                Lent(fed: i == 0 ? prev : own[MTPSlot.hidden], ids: ids),
                rows: 1, rope: ropePos + i, token: token, step: i)
        }
    }

    func encodeRow(_ f: MetalEnc, token: Int, hidden: MTLBuffer,
                   hiddenOffBytes: Int = 0, ropePos: Int) {
        run(.row, f, Lent(fed: hidden), rows: 1, rope: ropePos, token: token,
            at: hiddenOffBytes)
    }

    func encodeSeedInput(_ f: MetalEnc, x: MTLBuffer, N: Int,
                         _ s: QwenMTPSeedScratch) {
        run(.lead, f, Lent(x: x, seed: s), rows: N, rope: 0)
    }

    func encodeSeed(_ f: MetalEnc, hidden: MTLBuffer, prev: MTLBuffer,
                    N: Int, basePos: Int, pos3: MTLBuffer? = nil,
                    _ s: QwenMTPSeedScratch) {
        var part = N == 1 ? MTPPart.seedOne : .seed
        if pos3 != nil { part = N == 1 ? .pictureOne : .picture }
        run(part, f, Lent(fed: prev, past: hidden, seed: s, pos3: pos3),
            rows: N, rope: basePos)
    }
}

struct QwenMTPSeedScratch {
    let cat, cur, normed, k1, v1: MTLBuffer

    static func floats(_ c: QwenConfig) -> Int {
        4 * c.nEmbd + 2 * c.headDim * c.nHeadKV
    }

    init(ctx: MetalContext, cfg c: QwenConfig, N: Int) {
        cat = ctx.makeF32(N * 2 * c.nEmbd)
        cur = ctx.makeF32(N * c.nEmbd)
        normed = ctx.makeF32(N * c.nEmbd)
        k1 = ctx.makeF32(N * c.headDim * c.nHeadKV)
        v1 = ctx.makeF32(N * c.headDim * c.nHeadKV)
    }
}
