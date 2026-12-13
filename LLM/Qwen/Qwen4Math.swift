import Foundation

enum Qwen4Math {

    static func matvec(_ w: GGUFTensor, _ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: w.dims.count > 1
                                                ? w.dims[1] : 1)
        QB.matvec(w, x: x, out: &out)
        return out
    }

    static func grouped(_ x: [Float], _ w: GGUFTensor, n: Int,
                        eps: Float) -> [Float] {
        let gamma = F32T.ptr(w)
        var out = [Float](repeating: 0, count: x.count)
        for s in 0..<(x.count / n) {
            var ss: Float = 0
            for i in 0..<n { ss += x[s * n + i] * x[s * n + i] }
            let scale = 1 / (ss / Float(n) + eps).squareRoot()
            for i in 0..<n {
                out[s * n + i] = x[s * n + i] * scale * gamma[s * n + i]
            }
        }
        return out
    }

    struct Mixed {
        let cur: [Float]
        let inject: [Float]
    }

    static func mix(_ r: [Float], _ m: Qwen4Mixer, streams: Int, n: Int,
                    eps: Float) -> Mixed {
        let xn = grouped(r, m.norm, n: n, eps: eps)
        let li = matvec(m.down, xn).map { v in v / Float(streams) }
        let rank = m.up.dims[0]
        let lo = li[0..<rank].map { v in silu(v) }
        let inject = m.injects ? Array(li[rank..<(rank + streams)]) : []
        let gate = matvec(m.up, lo)
        var cur = [Float](repeating: 0, count: n)
        for s in 0..<streams {
            for i in 0..<n {
                cur[i] += xn[s * n + i] * sigmoidf(gate[s * n + i])
            }
        }
        return Mixed(cur: cur.map { v in v / Float(streams) },
                     inject: inject)
    }

    static func combine(_ r: inout [Float], _ out: [Float],
                        _ inject: [Float]) {
        let n = out.count
        for s in 0..<inject.count {
            let w = 2 * sigmoidf(inject[s])
            for i in 0..<n { r[s * n + i] += out[i] * w }
        }
    }

    static func swiglu(_ x: [Float], gate: GGUFTensor, up: GGUFTensor,
                       down: GGUFTensor) -> [Float] {
        let g = matvec(gate, x)
        let u = matvec(up, x)
        var h = [Float](repeating: 0, count: g.count)
        for i in 0..<g.count { h[i] = silu(g[i]) * u[i] }
        return matvec(down, h)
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

    static func moe(_ x: [Float], _ m: Qwen4MoE, used: Int) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for pick in route(matvec(m.router, x), used: used) {
            let y = swiglu(x, gate: Qwen4MoE.slice(m.gate, pick.expert),
                           up: Qwen4MoE.slice(m.up, pick.expert),
                           down: Qwen4MoE.slice(m.down, pick.expert))
            for i in 0..<out.count { out[i] += y[i] * pick.weight }
        }
        let shared = swiglu(x, gate: m.sharedGate, up: m.sharedUp,
                            down: m.sharedDown)
        let wr = F32T.ptr(m.sharedRouter)
        var s: Float = 0
        for i in 0..<x.count { s += wr[i] * x[i] }
        let g = sigmoidf(s)
        for i in 0..<out.count { out[i] += shared[i] * g }
        return out
    }

    static func pleRows(_ t: Int32, prev: [Int32], _ p: PLEShape) -> [Int] {
        var ctx: [Int64] = [Int64(t)]
        var cut = false
        for s in 1..<p.gram {
            let at = prev.count - s
            let tok: Int32 = cut || at < 0 ? -1 : prev[at]
            cut = cut || tok < 0 || tok == p.eos
            ctx.append(Int64(cut ? p.eos : tok))
        }
        var rows: [Int] = []
        for n in 2...p.gram {
            var mixed = UInt64(bitPattern: ctx[0]) &* p.multipliers[0]
            for j in 1..<n {
                mixed ^= UInt64(bitPattern: ctx[j]) &* p.multipliers[j]
            }
            let base = (n - 2) * p.perGram
            for g in 0..<p.perGram {
                let h = base + g
                rows.append(Int(mixed % UInt64(p.sizes[h])) + p.offsets[h])
            }
        }
        return rows
    }

    static func pleEmbed(_ rows: [Int], _ table: GGUFTensor,
                         width: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows.count * width)
        out.withUnsafeMutableBufferPointer { ob in
            for (h, row) in rows.enumerated() {
                GQ.gather(table, row: row, from: 0, count: width,
                          into: ob.baseAddress! + h * width)
            }
        }
        return out
    }

    struct PLEInput {
        let emb: [Float]
        let streams: Int
        let n: Int
        let eps: Float
        let dilation: Int
    }

    static func ple(_ r: inout [Float], _ w: Qwen4PLE, _ feed: PLEInput,
                    history: inout [Float]) {
        let n = feed.n, hc = feed.streams, wide = n * hc
        let key = grouped(matvec(w.key, feed.emb), w.normKey, n: n,
                          eps: feed.eps)
        let value = matvec(w.value, feed.emb)
        let query = grouped(r, w.normQuery, n: n, eps: feed.eps)
        var gated = [Float](repeating: 0, count: wide)
        for s in 0..<hc {
            var dot: Float = 0
            for i in 0..<n { dot += key[s * n + i] * query[s * n + i] }
            let v = dot / Float(n).squareRoot()
            let mag = max(abs(v), 1e-6).squareRoot()
            let gate = sigmoidf(v < 0 ? -mag : (v > 0 ? mag : 0))
            for i in 0..<n { gated[s * n + i] = value[i] * gate }
        }
        let normed = grouped(gated, w.normConv, n: n, eps: feed.eps)
        let conv = pleConv(normed, w.conv, history: history,
                           dilation: feed.dilation)
        history = Array(history.dropFirst(wide)) + normed
        for i in 0..<wide { r[i] += gated[i] + silu(conv[i]) }
    }

    static func pleConv(_ x: [Float], _ w: GGUFTensor, history: [Float],
                        dilation: Int) -> [Float] {
        let wide = x.count
        let kern = w.count / wide
        let cols = history.count / wide
        let taps = Dense.floats(w)
        var out = [Float](repeating: 0, count: wide)
        for c in 0..<wide {
            var acc: Float = 0
            for k in 0..<kern {
                let back = (kern - 1 - k) * dilation
                let v = back == 0 ? x[c]
                    : history[(cols - back) * wide + c]
                acc += taps[c * kern + k] * v
            }
            out[c] = acc
        }
        return out
    }

    struct IndexCache {
        var raw: [[Float]] = []
        var pooled: [[Float]] = []
    }

    struct IndexShape {
        let pool: Int
        let top: Int
        let heads: Int
        let dim: Int
        let nRot: Int
        let base: Float
        let eps: Float
    }

    static func pooledKey(_ cache: IndexCache, _ ix: Qwen4Indexer,
                          _ s: IndexShape, block j: Int) -> [Float] {
        var mean = [Float](repeating: 0, count: s.dim)
        for m in 0..<s.pool {
            for i in 0..<s.dim { mean[i] += cache.raw[j * s.pool + m][i] }
        }
        mean = mean.map { v in v / Float(s.pool) }
        Kern.rmsnormRows(&mean, d: s.dim, rows: 1, w: F32T.ptr(ix.kNorm),
                         eps: s.eps)
        Kern.ropeNeox(&mean, headDim: s.dim, nHead: 1, nRot: s.nRot,
                      base: s.base, pos: j * s.pool)
        return mean
    }

    static func picked(_ x: [Float], _ ix: Qwen4Indexer,
                       _ cache: IndexCache, _ s: IndexShape,
                       pos: Int) -> [Int] {
        var q = matvec(ix.q, x)
        Kern.rmsnormRows(&q, d: s.dim, rows: s.heads, w: F32T.ptr(ix.qNorm),
                         eps: s.eps)
        Kern.ropeNeox(&q, headDim: s.dim, nHead: s.heads, nRot: s.nRot,
                      base: s.base, pos: pos)
        let scale = 1 / Float(s.dim).squareRoot()
        let scores = cache.pooled.map { k in
            (0..<s.heads).reduce(Float(0)) { acc, h in
                var d: Float = 0
                for i in 0..<s.dim { d += q[h * s.dim + i] * k[i] }
                return acc + max(d, 0) * scale
            }
        }
        let best = scores.indices.sorted { a, b in
            scores[a] > scores[b] || (scores[a] == scores[b] && a < b)
        }.prefix(s.top)
        let tail = (0..<((pos + 1) % s.pool)).map { k in pos - k }
        let blocks = best.flatMap { j in (j * s.pool)..<((j + 1) * s.pool) }
        return (blocks + tail).sorted()
    }

    static func index(_ x: [Float], _ ix: Qwen4Indexer,
                      _ cache: inout IndexCache, _ s: IndexShape,
                      pos: Int) -> [Int]? {
        remember(matvec(ix.k, x), ix, &cache, s, pos: pos)
        return cache.pooled.count > s.top
            ? picked(x, ix, cache, s, pos: pos) : nil
    }

    static func remember(_ raw: [Float], _ ix: Qwen4Indexer,
                         _ cache: inout IndexCache, _ s: IndexShape,
                         pos: Int) {
        cache.raw.append(raw)
        if (pos + 1) % s.pool == 0 {
            cache.pooled.append(pooledKey(cache, ix, s, block: pos / s.pool))
        }
    }
}
