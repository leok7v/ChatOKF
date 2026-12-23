import Foundation
import Metal

enum Q4Slot: Int, GraphSlot {
    case x = 0, r, xn, li, lo, gate, cur, out, qkv, z, beta, alpha, betaG, g
    case convOut, o, qFull, q, aGate, k1, v1, attnOut, logits, moe, sg, su
    case sy, ss, picks, weights, ids, cells, count, emb, key, value, kn, qn
    case gated, normed, hist, routeArgs, dEg, dEu, dEy, firsts, pos3, qIdx
    case scores, bits, seat, share, tiles, grid, inv, bXe, bEg, bEu, bEy
    case wide, feats

    private static func at(_ slot: Q4Slot) -> Int { slot.rawValue }

    static let experts = MoeSlots(
        x: at(.cur), logits: at(.logits), picks: at(.picks),
        weights: at(.weights), out: at(.moe), routeArgs: at(.routeArgs),
        eg: at(.dEg), eu: at(.dEu), ey: at(.dEy), seat: at(.seat),
        share: at(.share), tiles: at(.tiles), grid: at(.grid), inv: at(.inv),
        bx: at(.bXe), bg: at(.bEg), bu: at(.bEu), by: at(.bEy),
        starts: Q4Var.starts)
}

enum Q4LayerSlot: Int, GraphSlot {
    case stage = 0, pooled, held, next

    static func first(_ layer: Int) -> Int { Q4Slot.end + end * layer }
}

enum Q4Var {
    static let starts = GraphVar.count
}

enum Q4Ahead: Int { case off = 0, follow, draft }

struct Q4Regime {
    let rows: Int
    let still: Bool
    let picture: Bool
    let ple: Bool
    let groups: Bool
    let all: Bool
    var ahead = Q4Ahead.off

    var key: Int {
        rows | (still ? 16 : 0) | (picture ? 32 : 0) | (ple ? 64 : 0)
            | (groups ? 128 : 0) | (all ? 256 : 0) | (ahead.rawValue << 9)
    }
}

struct Q4Draft {
    let w: Qwen4MTP
    let rows: MTLBuffer
    let state: MTLBuffer
    let joined: MTLBuffer
    let logits: MTLBuffer
}

struct Q4Parts {
    let model: QwenModel
    let shape: Qwen4Shape
    let w: Qwen4Weights
    let conv: [Int: MTLBuffer]
    let rec: [Int: MTLBuffer]
    let pools: [Int: MetalKVPool]
    let wide: [String: (tensor: GGUFTensor, ref: WeightRef)]
    let logits: MTLBuffer
    let taps: [Int]
    var draft: Q4Draft? = nil
}

struct Q4Builder {
    let p: Q4Parts
    let regime: Q4Regime
    var g = Graph()
    var w: Wires

    private var cfg: QwenConfig { p.model.cfg }
    private var narrow: Bool { regime.rows > 0 }
    private var one: Bool { regime.rows == 1 }
    private var rows: Val { narrow ? .k(regime.rows) : .rows(1) }
    private var n: Int { cfg.nEmbd }
    private var hc: Int { p.shape.streams }

    static func build(_ parts: Q4Parts, _ regime: Q4Regime,
                      _ wires: inout Wires) -> Graph {
        var b = Q4Builder(p: parts, regime: regime, w: wires)
        b.chunk()
        wires = b.w
        return b.g
    }

    static func tiled32(_ t: GGUFTensor, rows: Int) -> Bool {
        (rows == 0 || rows > MetalEnc.narrowMax) && t.dims[0] % 32 == 0
    }

    private func s(_ slot: Q4Slot, _ width: Int) -> Operand {
        slot.span(rows.times(width * 4))
    }

    private func d(_ slot: Q4Slot) -> Operand { slot.span(.k(1)) }

    private mutating func gemm(_ t: GGUFTensor, x: Operand, out: Operand,
                               exact: Bool = false) {
        g.gemm(w.weight(t), x: x, out: out, n: rows, exact: exact)
    }

    private mutating func chunk() {
        if !regime.picture {
            g.embed(w.weight(p.model.tokEmbd),
                    ids: s(Q4Slot.ids, 1), out: s(Q4Slot.x, n), width: n)
        }
        if let d = p.draft, regime.ahead == .draft {
            draft(d)
        } else {
            trunk()
            if let d = p.draft, regime.ahead == .follow { follow(d) }
        }
    }

    private mutating func trunk() {
        let cells = rows.times(n * hc)
        g.kernel(.q4Spread, [s(Q4Slot.x, n), s(Q4Slot.r, n * hc)],
                 [.k(n), .k(hc), cells], grid: cells)
        for il in 0 ..< cfg.nLayer {
            g.mark(2 * il)
            body(p.w.layers[il], il)
            g.mark(2 * il + 1)
            experts(p.w.layers[il].moe)
            combine(Q4Slot.moe)
        }
        g.mark(2 * cfg.nLayer)
        head()
    }

    private mutating func laced(_ from: Operand, _ to: Operand, at: Int) {
        let total = rows.times(n * hc)
        g.kernel(.q4Mean, [from, to],
                 [.k(n), .k(1), .k(2 * n), .k(at), total], grid: total)
    }

    private mutating func joined(_ d: Q4Draft, state: Operand) {
        let wide = n * hc, row = wide * 4
        let cur = s(Q4Slot.cur, n), xn = s(Q4Slot.xn, wide)
        let r = s(Q4Slot.r, wide), pairs = w.whole(d.joined)
        let total = rows.times(wide)
        normed(s(Q4Slot.x, n), d.w.enorm, cur, width: n, streams: 1,
               count: rows)
        g.kernel(.q4Spread, [cur, xn], [.k(n), .k(hc), total], grid: total)
        laced(xn, pairs, at: 0)
        normed(state, d.w.hnorm, Q4Slot.xn.span(.k(row)), width: wide,
               streams: 1, count: .k(1))
        if regime.rows != 1 {
            let rest = narrow ? Val.k(regime.rows - 1) : Val.rows(1, plus: -1)
            normed(Q4Slot.r.span(rest.times(row)), d.w.hnorm,
                   Q4Slot.xn.span(rest.times(row), off: .k(row)),
                   width: wide, streams: 1, count: rest)
        }
        laced(xn, pairs, at: n)
        g.gemm(w.weight(d.w.proj), x: pairs, out: r, n: rows.times(hc))
    }

    private mutating func follow(_ d: Q4Draft) {
        let wide = n * hc, row = wide * 4
        let held = w.slot(d.rows)
        let kept = narrow ? rows : Val.k(1)
        let from = Val(b: rows.b - kept.b, a: rows.a - kept.a, v: rows.v)
        g.kernel(.q4Copy,
                 [Q4Slot.r.span(kept.times(row), off: from.times(row)),
                  Operand(slot: held, off: .k(row), len: kept.times(row))],
                 [kept.times(wide)], grid: kept.times(wide))
        joined(d, state: Operand(slot: held, len: .k(row)))
        body(d.w.layer, cfg.nLayer, stores: true)
    }

    private mutating func draft(_ d: Q4Draft) {
        let wide = n * hc
        let state = w.whole(d.state)
        joined(d, state: state)
        body(d.w.layer, cfg.nLayer)
        experts(d.w.layer.moe)
        combine(Q4Slot.moe)
        g.kernel(.q4Copy, [s(Q4Slot.r, wide), state], [.k(wide)],
                 grid: .k(wide))
        mix(d.w.head)
        g.gemm(w.weight(p.model.output), x: s(Q4Slot.cur, n),
               out: w.whole(d.logits), n: .k(1))
    }

    private mutating func head() {
        let output = w.weight(p.model.output)
        mix(p.w.head)
        if regime.all {
            g.gemm(output, x: s(Q4Slot.cur, n), out: d(Q4Slot.wide), n: rows)
        } else {
            let end = rows.times(n * 4)
            let last = Q4Slot.cur.span(
                .k(n * 4), off: Val(b: end.b - n * 4, a: end.a, v: end.v))
            g.gemm(output, x: last, out: w.whole(p.logits), n: .k(1))
        }
    }

    private mutating func norm(_ x: Operand, _ t: GGUFTensor, _ y: Operand) {
        normed(x, t, y, width: n, streams: hc, count: rows.times(hc))
    }

    private mutating func normed(_ x: Operand, _ t: GGUFTensor,
                                 _ y: Operand, width: Int, streams: Int,
                                 count: Val) {
        let at = w.window(t)
        g.kernel(.q4GroupedNorm, [x, at.bound, y],
                 [at.at, .k(width), .k(streams), .f(cfg.eps)], grid: count)
    }

    private mutating func mix(_ m: Qwen4Mixer) {
        let cols = m.down.dims[1]
        let xn = s(Q4Slot.xn, n * hc), li = s(Q4Slot.li, cols)
        let lo = s(Q4Slot.lo, p.shape.rank)
        norm(s(Q4Slot.r, n * hc), m.norm, xn)
        gemm(m.down, x: xn, out: li)
        g.kernel(.q4Lo, [li, lo],
                 [.k(cols), .k(p.shape.rank), .k(hc), rows.times(cols)],
                 grid: rows.times(cols))
        let gate = s(Q4Slot.gate, n * hc)
        gemm(m.up, x: lo, out: gate)
        g.kernel(.q4Mix, [xn, gate, s(Q4Slot.cur, n)],
                 [.k(n), .k(hc), rows.times(n)], grid: rows.times(n))
    }

    private mutating func combine(_ from: Q4Slot) {
        let width = p.shape.rank + hc
        g.kernel(.q4Combine,
                 [s(Q4Slot.r, n * hc), s(from, n), s(Q4Slot.li, width)],
                 [.k(n), .k(hc), .k(width), .k(p.shape.rank),
                  rows.times(n * hc)], grid: rows.times(n * hc))
    }

    private mutating func tap(_ k: Int) {
        g.kernel(.q4Mean, [s(Q4Slot.r, n * hc), d(Q4Slot.feats)],
                 [.k(n), .k(hc), .k(n * p.taps.count), .k(k * n),
                  rows.times(n)], grid: rows.times(n))
    }

    private mutating func body(_ L: Qwen4Layer, _ il: Int,
                               stores: Bool = false) {
        if let k = p.taps.firstIndex(of: il) { tap(k) }
        if let ple = L.ple, regime.ple { perLayer(ple) }
        mix(L.attnMix)
        if let gdn = L.gdn {
            recurrent(gdn, il)
        } else {
            pick(L.indexer!, Q4LayerSlot.first(attentionIndex(il)))
            attention(L.attn!, il, reads: !stores)
        }
        if !stores {
            combine(Q4Slot.out)
            mix(L.ffnMix)
            shared(L.moe)
        }
    }

    private func attentionIndex(_ il: Int) -> Int {
        (0 ..< il).filter { j in p.w.layers[j].gdn == nil }.count
    }

    private mutating func perLayer(_ ple: Qwen4PLE) {
        let shape = p.shape.ple!
        let emb = s(Q4Slot.emb, shape.heads * shape.width)
        let key = s(Q4Slot.key, n * hc), value = s(Q4Slot.value, n)
        let gated = s(Q4Slot.gated, n * hc)
        let normed = s(Q4Slot.normed, n * hc), r = s(Q4Slot.r, n * hc)
        g.open()
        gemm(ple.key, x: emb, out: key)
        gemm(ple.value, x: emb, out: value)
        g.shut()
        norm(key, ple.normKey, s(Q4Slot.kn, n * hc))
        norm(r, ple.normQuery, s(Q4Slot.qn, n * hc))
        g.kernel(.q4PleGate,
                 [s(Q4Slot.kn, n * hc), s(Q4Slot.qn, n * hc), value, gated],
                 [.k(n), .k(hc), rows.times(n)], grid: rows.times(hc))
        norm(gated, ple.normConv, normed)
        precondition(ple.conv.type == .f16,
                     "q4_ple_conv reads its weight as half")
        let conv = w.window(ple.conv)
        g.kernel(.q4PleConv, [normed, gated, r, d(Q4Slot.hist), conv.bound],
                 [conv.at, .k(n * hc), rows, .k(shape.history),
                  .k(shape.kernel), .k(shape.gram)], grid: .k(n * hc))
    }

    private func slice(_ t: GGUFTensor, _ from: Int, _ count: Int)
        -> GGUFTensor {
        let k = t.dims[0]
        let bytes = GGUF.rowByteCount(t.type, k)
        return GGUFTensor(name: t.name, dims: [k, count], type: t.type,
                          base: t.base + from * bytes,
                          byteCount: count * bytes)
    }

    private mutating func recurrent(_ gdn: Qwen4GDN, _ il: Int) {
        let c = cfg
        let cur = s(Q4Slot.cur, n)
        let o = s(Q4Slot.o, c.valueDim)
        Emit.recurrent(
            &g, &w, RecurrentWeights(
                qkv: slice(gdn.qkvz, 0, c.convDim),
                z: slice(gdn.qkvz, c.convDim, c.valueDim),
                beta: slice(gdn.betaAlpha, 0, c.nVHead),
                alpha: slice(gdn.betaAlpha, c.nVHead, c.nVHead),
                dt: gdn.tail.dt, a: gdn.tail.a, conv: gdn.tail.conv,
                norm: gdn.tail.norm),
            c.recurrent, RecurrentSpans(
                x: cur, gated: cur, qkv: s(Q4Slot.qkv, c.convDim),
                z: s(Q4Slot.z, c.valueDim), betaPre: s(Q4Slot.beta, c.nVHead),
                alphaPre: s(Q4Slot.alpha, c.nVHead),
                beta: s(Q4Slot.betaG, c.nVHead), g: s(Q4Slot.g, c.nVHead),
                convOut: s(Q4Slot.convOut, c.convDim), o: o,
                conv: w.whole(p.conv[il]!), rec: w.whole(p.rec[il]!)),
            rows: rows, one: regime.still,
            ring: regime.still ? .inPlace : .live, curve: .sigmoid)
        gemm(gdn.out, x: o, out: s(Q4Slot.out, n))
    }

    private mutating func keys(_ t: GGUFTensor, out: Operand) {
        let cur = s(Q4Slot.cur, n)
        if Q4Builder.tiled32(t, rows: regime.rows) {
            gemm(t, x: cur, out: out, exact: true)
        } else {
            let wide = p.wide[t.name]!
            g.rows(w.weight(wide.tensor, ref: wide.ref), x: cur, out: out,
                   n: rows)
        }
    }

    private mutating func turn(_ x: Operand, headDim: Int, heads: Int) {
        Emit.rope(&g, x: x, pos3: regime.picture ? d(Q4Slot.pos3) : nil,
                  one: one, rows: rows, headDim: headDim, heads: heads,
                  nRot: cfg.nRot, base: cfg.ropeBase)
    }

    private func part(_ slot: Q4LayerSlot, _ first: Int) -> Operand {
        Operand(slot: first + slot.rawValue, len: .k(1))
    }

    private mutating func pick(_ ix: Qwen4Indexer, _ at: Int) {
        let c = cfg, shape = p.shape
        let dim = shape.indexDim, pool = shape.pool
        precondition(c.nRot <= dim, "q4_pool turns \(c.nRot) values of a "
                     + "key of \(dim)")
        let stage = part(.stage, at), pooled = part(.pooled, at)
        let from = part(.held, at)
        let base = Val.of(GraphVar.base), carried = Val.of(GraphVar.carried)
        keys(ix.k, out: stage)
        let kNorm = w.window(ix.kNorm)
        g.when = GraphVar.blocks
        g.kernel(.q4Pool,
                 [stage, from, pooled, kNorm.bound, d(Q4Slot.firsts)],
                 [kNorm.at, .k(dim), .k(pool), .of(GraphVar.first), base,
                  carried, .k(c.nRot), .f(c.ropeBase), .f(c.eps)],
                 grid: .of(GraphVar.blocks), lanes: dim,
                 tgmem: (32 + dim) * 4)
        g.when = -1
        g.kernel(.q4Carry, [stage, from, part(.next, at)],
                 [.k(dim), base, rows, carried, .k(pool)],
                 grid: .k(pool * dim))
        g.when = GraphVar.sparse
        let heads = shape.indexHeads
        let query = d(Q4Slot.qIdx), scores = d(Q4Slot.scores)
        keys(ix.q, out: query)
        Emit.rmsnormRows(&g, &w, x: query, d: dim, rows: rows.times(heads),
                         norm: ix.qNorm, eps: c.eps)
        turn(query, headDim: dim, heads: heads)
        let width = Val.of(GraphVar.width)
        g.kernel(.q4Score, [query, pooled, scores],
                 [.k(dim), .k(heads), .k(pool), base, width, rows,
                  .f(1 / Float(dim).squareRoot())],
                 grid: narrow ? width.times(regime.rows)
                              : .of(GraphVar.area))
        g.kernel(.q4Select,
                 [scores, d(Q4Slot.cells), d(Q4Slot.count)],
                 [.k(pool), .k(shape.indexTop / pool), base, width,
                  .k(shape.indexTop + pool)], grid: rows)
        g.when = -1
    }

    private mutating func attention(_ a: AttnWeights, _ il: Int,
                                    reads: Bool) {
        let c = cfg
        let heads = c.headDim * c.nHead, kv = c.headDim * c.nHeadKV
        let cur = s(Q4Slot.cur, n)
        let qFull = s(Q4Slot.qFull, 2 * heads), q = s(Q4Slot.q, heads)
        let gate = s(Q4Slot.aGate, heads)
        let k = s(Q4Slot.k1, kv), v = s(Q4Slot.v1, kv)
        g.open()
        gemm(a.wq, x: cur, out: qFull)
        gemm(a.wk, x: cur, out: k)
        gemm(a.wv, x: cur, out: v)
        g.shut()
        let split: [Val] = [.k(c.headDim), .k(c.nHead)]
        if one {
            g.kernel(.splitQGate, [qFull, q, gate], split, grid: .k(heads))
        } else {
            g.kernel(.splitQGateBatch, [qFull, q, gate], split + [rows],
                     grid: rows.times(heads))
        }
        Emit.rmsnormRows(&g, &w, x: q, d: c.headDim,
                         rows: rows.times(c.nHead), norm: a.qNorm, eps: c.eps)
        Emit.rmsnormRows(&g, &w, x: k, d: c.headDim,
                         rows: rows.times(c.nHeadKV), norm: a.kNorm,
                         eps: c.eps)
        turn(q, headDim: c.headDim, heads: c.nHead)
        turn(k, headDim: c.headDim, heads: c.nHeadKV)
        let pool = w.pool(p.pools[il]!)
        g.append(pool: pool, k: k, v: v, kvDim: kv)
        if reads { read(a, pool, q: q, gate: gate) }
    }

    private mutating func read(_ a: AttnWeights, _ pool: Int, q: Operand,
                               gate: Operand) {
        let c = cfg, shape = p.shape
        let heads = c.headDim * c.nHead
        let stride = shape.indexTop + shape.pool
        let cells = d(Q4Slot.cells), count = d(Q4Slot.count)
        let bits = d(Q4Slot.bits)
        g.when = GraphVar.masked
        g.kernel(.q4Bits, [cells, count, bits],
                 [.k(stride), .of(GraphVar.words), .k(shape.pool)],
                 grid: rows)
        g.when = -1
        let out = s(Q4Slot.attnOut, heads)
        g.attend(pool: pool, c.attend, q: q, gate: gate, out: out,
                 cells: cells, count: count, bits: bits, stride: stride,
                 block: shape.pool)
        gemm(a.wo, x: out, out: s(Q4Slot.out, n))
    }

    private mutating func shared(_ m: Qwen4MoE) {
        let shape = p.shape
        let cur = s(Q4Slot.cur, n)
        let sg = s(Q4Slot.sg, shape.sharedFF), sy = s(Q4Slot.sy, n)
        let ss = s(Q4Slot.ss, 1)
        let router = GGUFTensor(name: m.sharedRouter.name, dims: [n, 1],
                                type: .f32, base: m.sharedRouter.base,
                                byteCount: m.sharedRouter.byteCount)
        g.open()
        gemm(m.sharedGate, x: cur, out: sg)
        gemm(m.sharedUp, x: cur, out: s(Q4Slot.su, shape.sharedFF))
        gemm(router, x: cur, out: ss)
        gemm(m.router, x: cur, out: s(Q4Slot.logits, shape.experts),
             exact: Q4Builder.tiled32(m.router, rows: regime.rows))
        g.shut()
        g.kernel(.siluMul, [sg, s(Q4Slot.su, shape.sharedFF)],
                 [rows.times(shape.sharedFF)],
                 grid: rows.times(shape.sharedFF))
        gemm(m.sharedDown, x: sg, out: sy)
        g.kernel(.q4GateShared, [s(Q4Slot.moe, n), sy, ss],
                 [.k(n), rows.times(n)], grid: rows.times(n))
    }

    private mutating func experts(_ m: Qwen4MoE) {
        let parts = MoeParts(
            shape: MoeShape(experts: p.shape.experts, used: p.shape.used,
                            width: n, ff: p.shape.expertFF),
            gate: m.gate, up: m.up, down: m.down, slots: Q4Slot.experts,
            rows: rows, count: regime.rows)
        if narrow && regime.rows <= Qwen4MetalEngine.narrow {
            Moe.routed(&g, &w, parts)
        } else {
            Moe.sorted(&g, &w, parts,
                       tiled: Moe.grouped(parts) && regime.groups)
        }
    }
}
