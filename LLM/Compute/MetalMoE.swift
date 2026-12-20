import Foundation
import Metal

struct MoeShape {
    let experts: Int
    let used: Int
    let width: Int
    let ff: Int
    var curve = Kernel.siluMul

    func gates(_ count: Val) -> [Val] {
        curve == .geluMul ? [count, .k(0)] : [count]
    }
}

struct MoeSlots {
    let x: Int
    let logits: Int
    let picks: Int
    let weights: Int
    let out: Int
    let routeArgs: Int
    let eg: Int
    let eu: Int
    let ey: Int
    let seat: Int
    let share: Int
    let tiles: Int
    let grid: Int
    let inv: Int
    let bx: Int
    let bg: Int
    let bu: Int
    let by: Int
    let starts: Int
}

struct MoeParts {
    let shape: MoeShape
    let gate: GGUFTensor
    let up: GGUFTensor
    let down: GGUFTensor
    let slots: MoeSlots
    let rows: Val
    let count: Int
}

enum Moe {

    static func slice(_ w: GGUFTensor, _ e: Int) -> GGUFTensor {
        let k = w.dims[0], m = w.dims[1]
        let bytes = GGUF.rowByteCount(w.type, k) * m
        return GGUFTensor(name: w.name, dims: [k, m], type: w.type,
                          base: w.base + e * bytes, byteCount: bytes)
    }

    static func route(_ logits: [Float], used: Int)
        -> [(expert: Int, weight: Float)] {
        let top = logits.max() ?? 0
        let e = logits.map { v in expf(v - top) }
        let total = e.reduce(0, +)
        let probs = e.map { v in v / total }
        let picked = logits.indices.sorted { a, b in
            logits[a] > logits[b] || (logits[a] == logits[b] && a < b)
        }.prefix(used)
        let sum = max(picked.reduce(Float(0)) { acc, i in acc + probs[i] },
                      6.103515625e-5)
        return picked.map { i in (i, probs[i] / sum) }
    }

    static func grouped(_ m: MoeParts) -> Bool {
        [m.gate, m.up, m.down].allSatisfy { t in
            MetalEnc.idTileTypes.contains(t.type)
        }
    }

    private static func s(_ m: MoeParts, _ slot: Int,
                          _ width: Int) -> Operand {
        Operand(slot: slot, len: m.rows.times(width * 4))
    }

    private static func d(_ slot: Int) -> Operand {
        Operand(slot: slot, len: .k(1))
    }

    private static func part(_ slot: Int, at: Int, bytes: Int) -> Operand {
        Operand(slot: slot, off: .k(at), len: .k(bytes))
    }

    typealias Beside = (inout Graph) -> Void

    static func routed(_ g: inout Graph, _ w: inout Wires, _ m: MoeParts,
                       beside: [Beside] = []) {
        let shape = m.shape, at = m.slots, n = shape.width
        let ff = shape.ff, used = shape.used, count = m.count
        let gate = w.weight(Moe.slice(m.gate, 0))
        let up = w.weight(Moe.slice(m.up, 0))
        let down = w.weight(Moe.slice(m.down, 0))
        let ty = [m.gate, m.up, m.down].map { t in MetalEnc.iqArgs(t.type) }
        let route: [Val] = [
            .k(Int(w.refs[gate].local)), .k(Int(w.refs[up].local)),
            .k(Int(w.refs[down].local)), .k(w.tensors[gate].byteCount),
            .k(w.tensors[up].byteCount), .k(w.tensors[down].byteCount),
            .k(shape.experts), .k(used), .k(n), .k(ff),
            .k(Int(ty[0].ty)), .k(Int(ty[0].blk)), .k(Int(ty[1].ty)),
            .k(Int(ty[1].blk)), .k(Int(ty[2].ty)), .k(Int(ty[2].blk)),
        ]
        MetalEnc.holdsTop("moe_route", experts: shape.experts, used: used)
        let size = 256
        let args = { (index: Int) in
            Operand(slot: at.routeArgs, off: .k(index * size),
                    len: .k(size))
        }
        g.open()
        for t in 0 ..< count {
            g.kernel(.moeRoute,
                     [part(at.logits, at: t * shape.experts * 4,
                           bytes: shape.experts * 4),
                      part(at.weights, at: t * used * 4, bytes: used * 4),
                      part(at.routeArgs, at: t * 3 * used * size,
                           bytes: 3 * used * size)],
                     route, grid: .k(1))
        }
        if beside.count > 0 { beside[0](&g) }
        g.shut()
        g.open()
        if beside.count > 1 { beside[1](&g) }
        for t in 0 ..< count {
            let x = part(at.x, at: t * n * 4, bytes: n * 4)
            for k in 0 ..< used {
                let pair = t * used + k, arg = 3 * used * t + k
                g.gemvAt(gate, rows: ff, x: x,
                         out: part(at.eg, at: pair * ff * 4, bytes: ff * 4),
                         args: args(arg))
                g.gemvAt(up, rows: ff, x: x,
                         out: part(at.eu, at: pair * ff * 4, bytes: ff * 4),
                         args: args(arg + used))
            }
        }
        g.shut()
        let all = count * used * ff
        g.kernel(shape.curve,
                 [part(at.eg, at: 0, bytes: all * 4),
                  part(at.eu, at: 0, bytes: all * 4)],
                 shape.gates(.k(all)), grid: .k(all))
        g.open()
        for pair in 0 ..< count * used {
            let t = pair / used, k = pair % used
            g.gemvAt(down, rows: n,
                     x: part(at.eg, at: pair * ff * 4, bytes: ff * 4),
                     out: part(at.ey, at: pair * n * 4, bytes: n * 4),
                     args: args(3 * used * t + k + 2 * used))
        }
        g.shut()
        g.open()
        for t in 0 ..< count {
            g.kernel(.moeSum,
                     [part(at.ey, at: t * used * n * 4,
                           bytes: used * n * 4),
                      part(at.weights, at: t * used * 4, bytes: used * 4),
                      part(at.out, at: t * n * 4, bytes: n * 4)],
                     [.k(n), .k(used)], grid: .k(n))
        }
        g.shut()
    }

    static func sorted(_ g: inout Graph, _ w: inout Wires, _ m: MoeParts,
                       tiled: Bool) {
        let at = m.slots, n = m.shape.width
        let ff = m.shape.ff, used = m.shape.used
        let pairs = m.rows.times(used)
        if tiled {
            tilePairs(&g, m)
        } else {
            sortPairs(&g, m)
        }
        g.kernel(.moeGatherRows,
                 [s(m, at.x, n), s(m, at.picks, used), d(at.bx)],
                 [.k(n), pairs], grid: pairs.times(n))
        g.open()
        product(&g, &w, m, m.gate, x: at.bx, out: at.bg, at: 0, tiled: tiled)
        product(&g, &w, m, m.up, x: at.bx, out: at.bu, at: 0, tiled: tiled)
        g.shut()
        g.kernel(m.shape.curve, [d(at.bg), d(at.bu)],
                 m.shape.gates(pairs.times(ff)), grid: pairs.times(ff))
        g.open()
        product(&g, &w, m, m.down, x: at.bg, out: at.by, at: 12,
                tiled: tiled)
        g.shut()
        if tiled {
            g.kernel(.moePairSum,
                     [d(at.by), s(m, at.weights, used), d(at.inv),
                      s(m, at.out, n)],
                     [.k(n), .k(used), m.rows.times(n)],
                     grid: m.rows.times(n))
        } else {
            scatter(&g, m)
        }
    }

    private static func tilePairs(_ g: inout Graph, _ m: MoeParts) {
        let shape = m.shape, at = m.slots, n = shape.width
        let ff = shape.ff, used = shape.used
        let seat = d(at.seat), share = d(at.share)
        MetalEnc.holdsTop("moe_picks", experts: shape.experts, used: used)
        g.kernel(.moePicks, [s(m, at.logits, shape.experts), share, seat],
                 [.k(shape.experts), .k(used), m.rows], grid: m.rows)
        g.kernel(.moeTiles,
                 [seat, share, s(m, at.picks, used), s(m, at.weights, used),
                  d(at.inv), d(at.tiles), d(at.grid)],
                 [m.rows, .k(used), .k(shape.experts), .k((ff + 63) / 64),
                  .k((n + 63) / 64)], grid: .k(1))
    }

    private static func sortPairs(_ g: inout Graph, _ m: MoeParts) {
        let shape = m.shape, at = m.slots, used = m.shape.used
        let seat = d(at.seat), share = d(at.share)
        g.wait()
        g.top(s(m, at.logits, shape.experts), keys: seat, shares: share,
              rows: m.rows, most: shape.experts, used: used)
        g.sort(keys: seat, order: s(m, at.picks, used), place: d(at.inv),
               pairs: m.rows.times(used), most: shape.experts,
               into: at.starts, per: used,
               carried: [share, s(m, at.weights, used)])
    }

    private static func product(_ g: inout Graph, _ w: inout Wires,
                                _ m: MoeParts, _ t: GGUFTensor, x: Int,
                                out: Int, at: Int, tiled: Bool) {
        if tiled {
            g.gemmId(w.weight(Moe.slice(t, 0)), x: d(x), out: d(out),
                     tiles: d(m.slots.tiles), grid: d(m.slots.grid), at: at)
        } else {
            Emit.spread(&g, &w, (0 ..< m.shape.experts).map { e in
                Moe.slice(t, e)
            }, x: x, out: out, starts: m.slots.starts)
        }
    }

    private static func scatter(_ g: inout Graph, _ m: MoeParts) {
        let experts = m.shape.experts, at = m.slots, n = m.shape.width
        for e in 0 ..< experts {
            let first = at.starts + e, count = first + experts
            let from = { (slot: Int, width: Int) in
                Operand(slot: slot, off: Val(a: width * 4, v: first),
                        len: .k(1))
            }
            g.when = count
            g.kernel(.moeScatterAdd,
                     [from(at.by, n), from(at.picks, 1),
                      from(at.weights, 1), s(m, at.out, n)],
                     [.k(n), .of(count)], grid: Val(a: n, v: count))
        }
        g.when = -1
    }
}
