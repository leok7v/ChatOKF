import Foundation
import Metal

enum Q4Slot {
    static let x = 0, r = 1, xn = 2, li = 3, lo = 4, gate = 5, cur = 6
    static let out = 7, qkv = 8, z = 9, beta = 10, alpha = 11, betaG = 12
    static let g = 13, convOut = 14, o = 15, qFull = 16, q = 17, aGate = 18
    static let k1 = 19, v1 = 20, attnOut = 21, logits = 22, moe = 23
    static let sg = 24, su = 25, sy = 26, ss = 27, picks = 28, weights = 29
    static let ids = 30, cells = 31, count = 32, emb = 33, key = 34, value = 35
    static let kn = 36, qn = 37, gated = 38, normed = 39
    static let hist = 40, routeArgs = 41, dEg = 42, dEu = 43, dEy = 44
    static let firsts = 45, pos3 = 46, qIdx = 47, scores = 48, bits = 49
    static let seat = 50, share = 51, tiles = 52, grid = 53, inv = 54
    static let bXe = 55, bEg = 56, bEu = 57, bEy = 58, wide = 59
    static let feats = 60
    static let layers = 61
    static let each = 4
}

enum Q4Var {
    static let starts = GraphVar.count
}

struct Q4Regime {
    let rows: Int
    let still: Bool
    let picture: Bool
    let ple: Bool
    let groups: Bool
    let all: Bool

    var key: Int {
        rows | (still ? 16 : 0) | (picture ? 32 : 0) | (ple ? 64 : 0)
            | (groups ? 128 : 0) | (all ? 256 : 0)
    }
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

    static func grouped(_ m: Qwen4MoE) -> Bool {
        [m.gate, m.up, m.down].allSatisfy { t in
            MetalEnc.idTileTypes.contains(t.type)
        }
    }

    private func s(_ slot: Int, _ width: Int) -> Operand {
        Operand(slot: slot, len: rows.times(width * 4))
    }

    private func d(_ slot: Int) -> Operand { Operand(slot: slot, len: .k(1)) }

    private func part(_ slot: Int, at: Int, bytes: Int) -> Operand {
        Operand(slot: slot, off: .k(at), len: .k(bytes))
    }

    private mutating func gemm(_ t: GGUFTensor, x: Operand, out: Operand,
                               exact: Bool = false) {
        g.gemm(w.weight(t), x: x, out: out, n: rows, exact: exact)
    }

    private mutating func chunk() {
        let cells = rows.times(n * hc)
        if !regime.picture {
            g.embed(w.weight(p.model.tokEmbd),
                    ids: Operand(slot: Q4Slot.ids, len: rows.times(4)),
                    out: s(Q4Slot.x, n), width: n)
        }
        g.kernel(.q4Spread, [s(Q4Slot.x, n), s(Q4Slot.r, n * hc)],
                 [.k(n), .k(hc), cells], grid: cells)
        for il in 0 ..< cfg.nLayer {
            g.mark(2 * il)
            body(il)
            g.mark(2 * il + 1)
            experts(p.w.layers[il].moe)
            combine(Q4Slot.moe)
        }
        g.mark(2 * cfg.nLayer)
        head()
    }

    private mutating func head() {
        let output = w.weight(p.model.output)
        mix(p.w.head)
        if regime.all {
            g.gemm(output, x: s(Q4Slot.cur, n), out: d(Q4Slot.wide), n: rows)
        } else {
            let end = rows.times(n * 4)
            let last = Operand(slot: Q4Slot.cur,
                               off: Val(b: end.b - n * 4, a: end.a, v: end.v),
                               len: .k(n * 4))
            g.gemm(output, x: last, out: w.whole(p.logits), n: .k(1))
        }
    }

    private mutating func norm(_ x: Operand, _ t: GGUFTensor, _ y: Operand) {
        let at = w.window(t)
        g.kernel(.q4GroupedNorm, [x, at.bound, y],
                 [at.at, .k(n), .k(hc), .f(cfg.eps)], grid: rows.times(hc))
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

    private mutating func combine(_ from: Int) {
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

    private mutating func body(_ il: Int) {
        let L = p.w.layers[il]
        if let k = p.taps.firstIndex(of: il) { tap(k) }
        if let ple = L.ple, regime.ple { perLayer(ple) }
        mix(L.attnMix)
        if let gdn = L.gdn {
            recurrent(gdn, il)
        } else {
            let at = Q4Slot.layers + Q4Slot.each * attentionIndex(il)
            pick(L.indexer!, at)
            attention(L.attn!, il, at)
        }
        combine(Q4Slot.out)
        mix(L.ffnMix)
        shared(L.moe)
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

    private mutating func pick(_ ix: Qwen4Indexer, _ at: Int) {
        let c = cfg, shape = p.shape
        let dim = shape.indexDim, pool = shape.pool
        precondition(c.nRot <= dim, "q4_pool turns \(c.nRot) values of a "
                     + "key of \(dim)")
        let stage = d(at), pooled = d(at + 1), from = d(at + 2)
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
        g.kernel(.q4Carry, [stage, from, d(at + 3)],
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

    private mutating func attention(_ a: AttnWeights, _ il: Int, _ at: Int) {
        let c = cfg, shape = p.shape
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
        if narrow && regime.rows <= Qwen4MetalEngine.narrow {
            routedExperts(m)
        } else {
            sortedExperts(m, tiled: Q4Builder.grouped(m) && regime.groups)
        }
    }

    private mutating func routedExperts(_ m: Qwen4MoE) {
        let shape = p.shape
        let ff = shape.expertFF, used = shape.used, count = regime.rows
        let gate = w.weight(Qwen4MoE.slice(m.gate, 0))
        let up = w.weight(Qwen4MoE.slice(m.up, 0))
        let down = w.weight(Qwen4MoE.slice(m.down, 0))
        let ty = [m.gate, m.up, m.down].map { t in MetalEnc.iqArgs(t.type) }
        let route: [Val] = [
            .k(Int(w.refs[gate].local)), .k(Int(w.refs[up].local)),
            .k(Int(w.refs[down].local)), .k(w.tensors[gate].byteCount),
            .k(w.tensors[up].byteCount), .k(w.tensors[down].byteCount),
            .k(shape.experts), .k(used), .k(n), .k(ff),
            .k(Int(ty[0].ty)), .k(Int(ty[0].blk)), .k(Int(ty[1].ty)),
            .k(Int(ty[1].blk)), .k(Int(ty[2].ty)), .k(Int(ty[2].blk)),
        ]
        MetalEnc.holdsTop("q4_route", experts: shape.experts, used: used)
        let size = 256
        let args = { (index: Int) in
            Operand(slot: Q4Slot.routeArgs, off: .k(index * size),
                    len: .k(size))
        }
        g.open()
        for t in 0 ..< count {
            g.kernel(.q4Route,
                     [part(Q4Slot.logits, at: t * shape.experts * 4,
                           bytes: shape.experts * 4),
                      part(Q4Slot.weights, at: t * used * 4, bytes: used * 4),
                      part(Q4Slot.routeArgs, at: t * 3 * used * size,
                           bytes: 3 * used * size)],
                     route, grid: .k(1))
        }
        g.shut()
        g.open()
        for t in 0 ..< count {
            let x = part(Q4Slot.cur, at: t * n * 4, bytes: n * 4)
            for k in 0 ..< used {
                let at = t * used + k, arg = 3 * used * t + k
                g.gemvAt(gate, rows: ff, x: x,
                         out: part(Q4Slot.dEg, at: at * ff * 4, bytes: ff * 4),
                         args: args(arg))
                g.gemvAt(up, rows: ff, x: x,
                         out: part(Q4Slot.dEu, at: at * ff * 4, bytes: ff * 4),
                         args: args(arg + used))
            }
        }
        g.shut()
        let all = count * used * ff
        g.kernel(.siluMul,
                 [part(Q4Slot.dEg, at: 0, bytes: all * 4),
                  part(Q4Slot.dEu, at: 0, bytes: all * 4)],
                 [.k(all)], grid: .k(all))
        g.open()
        for at in 0 ..< count * used {
            let t = at / used, k = at % used
            g.gemvAt(down, rows: n,
                     x: part(Q4Slot.dEg, at: at * ff * 4, bytes: ff * 4),
                     out: part(Q4Slot.dEy, at: at * n * 4, bytes: n * 4),
                     args: args(3 * used * t + k + 2 * used))
        }
        g.shut()
        g.open()
        for t in 0 ..< count {
            g.kernel(.q4MoeSum,
                     [part(Q4Slot.dEy, at: t * used * n * 4,
                           bytes: used * n * 4),
                      part(Q4Slot.weights, at: t * used * 4, bytes: used * 4),
                      part(Q4Slot.moe, at: t * n * 4, bytes: n * 4)],
                     [.k(n), .k(used)], grid: .k(n))
        }
        g.shut()
    }

    private mutating func sortedExperts(_ m: Qwen4MoE, tiled: Bool) {
        let ff = p.shape.expertFF, used = p.shape.used
        let pairs = rows.times(used)
        if tiled {
            tilePairs()
        } else {
            sortPairs()
        }
        g.kernel(.q4GatherRows,
                 [s(Q4Slot.cur, n), s(Q4Slot.picks, used), d(Q4Slot.bXe)],
                 [.k(n), pairs], grid: pairs.times(n))
        g.open()
        product(m.gate, x: Q4Slot.bXe, out: Q4Slot.bEg, at: 0, tiled: tiled)
        product(m.up, x: Q4Slot.bXe, out: Q4Slot.bEu, at: 0, tiled: tiled)
        g.shut()
        g.kernel(.siluMul, [d(Q4Slot.bEg), d(Q4Slot.bEu)],
                 [pairs.times(ff)], grid: pairs.times(ff))
        g.open()
        product(m.down, x: Q4Slot.bEg, out: Q4Slot.bEy, at: 12, tiled: tiled)
        g.shut()
        if tiled {
            g.kernel(.q4PairSum,
                     [d(Q4Slot.bEy), s(Q4Slot.weights, used), d(Q4Slot.inv),
                      s(Q4Slot.moe, n)],
                     [.k(n), .k(used), rows.times(n)], grid: rows.times(n))
        } else {
            scatter()
        }
    }

    private mutating func tilePairs() {
        let shape = p.shape
        let ff = shape.expertFF, used = shape.used
        let seat = d(Q4Slot.seat), share = d(Q4Slot.share)
        MetalEnc.holdsTop("q4_picks", experts: shape.experts, used: used)
        g.kernel(.q4Picks, [s(Q4Slot.logits, shape.experts), share, seat],
                 [.k(shape.experts), .k(used), rows], grid: rows)
        g.kernel(.q4Tiles,
                 [seat, share, s(Q4Slot.picks, used), s(Q4Slot.weights, used),
                  d(Q4Slot.inv), d(Q4Slot.tiles), d(Q4Slot.grid)],
                 [rows, .k(used), .k(shape.experts), .k((ff + 63) / 64),
                  .k((n + 63) / 64)], grid: .k(1))
    }

    private mutating func sortPairs() {
        let shape = p.shape, used = p.shape.used
        let seat = d(Q4Slot.seat), share = d(Q4Slot.share)
        g.wait()
        g.top(s(Q4Slot.logits, shape.experts), keys: seat, shares: share,
              rows: rows, most: shape.experts, used: used)
        g.sort(keys: seat, order: s(Q4Slot.picks, used), place: d(Q4Slot.inv),
               pairs: rows.times(used), most: shape.experts,
               into: Q4Var.starts, per: used,
               carried: [share, s(Q4Slot.weights, used)])
    }

    private mutating func product(_ t: GGUFTensor, x: Int, out: Int, at: Int,
                                  tiled: Bool) {
        if tiled {
            g.gemmId(w.weight(Qwen4MoE.slice(t, 0)), x: d(x), out: d(out),
                     tiles: d(Q4Slot.tiles), grid: d(Q4Slot.grid), at: at)
        } else {
            Emit.spread(&g, &w, (0 ..< p.shape.experts).map { e in
                Qwen4MoE.slice(t, e)
            }, x: x, out: out, starts: Q4Var.starts)
        }
    }

    private mutating func scatter() {
        let experts = p.shape.experts
        for e in 0 ..< experts {
            let first = Q4Var.starts + e, count = first + experts
            let from = { (slot: Int, width: Int) in
                Operand(slot: slot, off: Val(a: width * 4, v: first),
                        len: .k(1))
            }
            g.when = count
            g.kernel(.q4ScatterAdd,
                     [from(Q4Slot.bEy, n), from(Q4Slot.picks, 1),
                      from(Q4Slot.weights, 1), s(Q4Slot.moe, n)],
                     [.k(n), .of(count)], grid: Val(a: n, v: count))
        }
        g.when = -1
    }
}
