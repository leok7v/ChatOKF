import Foundation

struct MuseKeys: Sendable {
    var k: [Float] = []
    var v: [Float] = []
}

struct MuseState: Sendable {
    var pos = 0
    var layers: [MuseKeys]
}

struct MuseAt {
    let layer: Int
    let pos: Int
}

enum MuseMath {

    static func fresh(_ c: MuseConfig) -> MuseState {
        MuseState(layers: [MuseKeys](repeating: MuseKeys(), count: c.nLayer))
    }

    static func product(_ w: GGUFTensor, _ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: w.dims[1])
        GQ.matvec(w, x: x, out: &out)
        return out
    }

    static func unit(_ x: [Float], _ eps: Float) -> [Float] {
        GK.rmsnorm(x, [Float](repeating: 1, count: x.count), eps)
    }

    static func turn(_ x: inout [Float], heads: Int, pos: Int,
                     _ c: MuseConfig) {
        let scale = powf(c.ropeBase, -2 / Float(c.rotated))
        for h in 0..<heads {
            let from = h * c.headDim
            var theta = Float(pos)
            for i in stride(from: from, to: from + c.rotated, by: 2) {
                let cosine = cosf(theta), sine = sinf(theta)
                let a = x[i], b = x[i + 1]
                x[i] = a * cosine - b * sine
                x[i + 1] = a * sine + b * cosine
                theta *= scale
            }
        }
    }

    static func keep(_ keys: inout MuseKeys, row: Int, k: [Float],
                     v: [Float]) {
        let at = row * k.count
        if at == keys.k.count {
            keys.k += [Float](repeating: 0, count: k.count)
            keys.v += [Float](repeating: 0, count: v.count)
        }
        for i in 0..<k.count {
            keys.k[at + i] = Float(Float16(k[i]))
            keys.v[at + i] = Float(Float16(v[i]))
        }
    }

    static func attend(_ q: [Float], _ keys: MuseKeys, _ at: MuseAt,
                       _ c: MuseConfig) -> [Float] {
        let hd = c.headDim, width = c.kvDim
        let group = c.nHead / c.nHeadKV
        let lo = c.first(key: at.pos, layer: at.layer)
        let n = at.pos + 1 - lo
        let rows = (0..<n).map { j in
            c.row(of: lo + j, layer: at.layer) * width
        }
        let scale = 1 / Float(hd).squareRoot()
        var out = [Float](repeating: 0, count: c.nHead * hd)
        var scores = [Float](repeating: 0, count: n)
        for h in 0..<c.nHead {
            let head = h / group * hd
            for j in 0..<n {
                var dot: Float = 0
                for i in 0..<hd {
                    dot += q[h * hd + i] * keys.k[rows[j] + head + i]
                }
                scores[j] = dot * scale
            }
            Kern.softmaxInPlace(&scores, n)
            for j in 0..<n {
                for i in 0..<hd {
                    out[h * hd + i] += scores[j] * keys.v[rows[j] + head + i]
                }
            }
        }
        return out
    }

    static func attention(_ h: [Float], _ L: MuseModel.Layer,
                          _ keys: inout MuseKeys, _ at: MuseAt,
                          _ c: MuseConfig, tap: Tap?) -> [Float] {
        let il = at.layer
        var q = product(L.wq, h)
        var k = product(L.wk, h)
        let v = product(L.wv, h)
        GK.rmsnormRows(&q, d: c.headDim, rows: c.nHead, w: L.qNorm,
                       eps: c.eps)
        GK.rmsnormRows(&k, d: c.headDim, rows: c.nHeadKV, w: L.kNorm,
                       eps: c.eps)
        tap?("Qcur_normed", il, q)
        tap?("Kcur_normed", il, k)
        if c.windowed[il] {
            turn(&q, heads: c.nHead, pos: at.pos, c)
            turn(&k, heads: c.nHeadKV, pos: at.pos, c)
            tap?("Qcur_rope", il, q)
            tap?("Kcur_rope", il, k)
        }
        keep(&keys, row: c.row(of: at.pos, layer: il), k: k, v: v)
        var out = attend(q, keys, at, c)
        tap?("attn_out", il, out)
        let gate = product(L.gate, h)
        for i in 0..<out.count { out[i] *= sigmoidf(gate[i]) }
        tap?("attn_gated", il, out)
        return product(L.wo, out)
    }

    static func feed(_ f: [Float], _ L: MuseModel.Layer) -> [Float] {
        var gate = product(L.ffnGate, f)
        let up = product(L.ffnUp, f)
        for i in 0..<gate.count { gate[i] = silu(gate[i]) * up[i] }
        return product(L.ffnDown, gate)
    }

    static func layer(_ x: [Float], _ L: MuseModel.Layer,
                      _ keys: inout MuseKeys, _ at: MuseAt,
                      _ c: MuseConfig, tap: Tap?) -> [Float] {
        let il = at.layer
        let h = GK.rmsnorm(x, L.attnNorm, c.eps)
        tap?("attn_norm", il, h)
        let a = attention(h, L, &keys, at, c, tap: tap)
        tap?("attn_o_proj", il, a)
        var mid = GK.rmsnorm(a, L.postAttnNorm, MuseConfig.postEps)
        tap?("attn_post_norm", il, mid)
        for i in 0..<mid.count { mid[i] += x[i] }
        tap?("ffn_inp", il, mid)
        let f = GK.rmsnorm(mid, L.ffnNorm, c.eps)
        tap?("ffn_norm", il, f)
        let wide = feed(f, L)
        tap?("ffn_out", il, wide)
        var out = GK.rmsnorm(wide, L.postFfnNorm, MuseConfig.postEps)
        tap?("ffn_post_norm", il, out)
        for i in 0..<out.count { out[i] += mid[i] }
        tap?("l_out", il, out)
        return out
    }

    static func forward(_ token: Int32, _ m: MuseModel,
                        _ s: inout MuseState, tap: Tap?) -> [Float] {
        let c = m.cfg
        var x = [Float](repeating: 0, count: c.nEmbd)
        GQ.dequantSpan(m.embed, row: Int(token), from: 0, count: c.nEmbd,
                       into: &x)
        x = unit(x, c.eps)
        tap?("embd_norm", -1, x)
        for il in 0..<c.nLayer {
            x = layer(x, m.layers[il], &s.layers[il],
                      MuseAt(layer: il, pos: s.pos), c, tap: tap)
        }
        x = GK.rmsnorm(x, m.outputNorm, c.eps)
        tap?("result_norm", -1, x)
        s.pos += 1
        return x
    }

    static func logits(_ hidden: [Float], _ m: MuseModel) -> [Float] {
        let cap = m.cfg.softcap
        var out = product(m.output, hidden)
        for i in 0..<out.count { out[i] *= m.cfg.logitScale }
        if cap > 0 {
            for i in 0..<out.count { out[i] = tanhf(out[i] * (1 / cap)) * cap }
        }
        return out
    }
}

package final class MuseEngine {
    let model: MuseModel
    package let cfg: MuseConfig
    var state: MuseState
    package var sampler: Sampler?
    private var marks = Slots<MuseState>()

    init(_ model: MuseModel) {
        self.model = model
        cfg = model.cfg
        state = MuseMath.fresh(model.cfg)
    }

    package convenience init(path: String) throws {
        self.init(try MuseModel(path: path))
    }

    package var pos: Int { state.pos }

    package func reset() { state = MuseMath.fresh(cfg) }

    func step(_ token: Int32, tap: Tap? = nil) -> [Float] {
        MuseMath.forward(token, model, &state, tap: tap)
    }

    package func logits(_ hidden: [Float]) -> [Float] {
        MuseMath.logits(hidden, model)
    }

    package func extend(_ ids: [Int32]) -> Int32 {
        var hidden = [Float]()
        for id in ids { hidden = step(id) }
        return hidden.isEmpty ? 0 : sampled(logits(hidden))
    }

    package func decode(_ token: Int32) -> Int32 {
        sampled(logits(step(token)))
    }

    package func mark() -> Int { marks.put(state, at: state.pos) }

    package func back(_ slot: Int) { state = marks.get(slot) ?? state }

    package func hold(_ kept: [Int]) { marks.keep(kept) }

    package func restorable(_ slot: Int) -> Bool { marks.get(slot) != nil }

    package func drop(_ slot: Int) { marks.drop(slot) }
}

extension MuseEngine: Loom {}
