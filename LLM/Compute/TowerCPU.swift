import Accelerate
import Foundation

enum TowerCPU {

    typealias Turns = (cos: [Float], sin: [Float])

    struct Shape {
        let embd: Int
        let heads: Int
        let ff: Int
        let eps: Float
    }

    struct Header {
        let ff: Int
        let layers: Int
        let heads: Int
        let side: Int
        let projDim: Int
        let eps: Float
        let mean: [Float]
        let std: [Float]

        init(_ g: GGUF) throws {
            let v = "clip.vision."
            ff = try g.tensor("v.blk.0.ffn_up.weight").dims[1]
            layers = try HeaderKey.int(g, v + "block_count")
            heads = try HeaderKey.int(g, v + "attention.head_count")
            side = Int(Double(try g.tensor("v.position_embd.weight").dims[1])
                .squareRoot())
            projDim = try g.tensor("mm.2.weight").dims[1]
            eps = try HeaderKey.real(g, v + "attention.layer_norm_epsilon")
            mean = try HeaderKey.reals(g, v + "image_mean")
            std = try HeaderKey.reals(g, v + "image_std")
        }
    }

    struct Tensors {
        let ln1w, ln1b, q, qB, k, kB, v, vB, out, outB: GGUFTensor
        let ln2w, ln2b, up, upB, down, downB: GGUFTensor
        let ls1, ls2: GGUFTensor?

        init(_ g: GGUF, _ il: Int, types: [GGUFType],
             scaled: Bool) throws {
            func t(_ s: String) throws -> GGUFTensor {
                try g.typed(g.tensor("v.blk.\(il).\(s)"), types)
            }
            ln1w = try t("ln1.weight"); ln1b = try t("ln1.bias")
            q = try t("attn_q.weight"); qB = try t("attn_q.bias")
            k = try t("attn_k.weight"); kB = try t("attn_k.bias")
            v = try t("attn_v.weight"); vB = try t("attn_v.bias")
            out = try t("attn_out.weight"); outB = try t("attn_out.bias")
            ln2w = try t("ln2.weight"); ln2b = try t("ln2.bias")
            up = try t("ffn_up.weight"); upB = try t("ffn_up.bias")
            down = try t("ffn_down.weight"); downB = try t("ffn_down.bias")
            ls1 = try scaled ? t("ls1.weight") : nil
            ls2 = try scaled ? t("ls2.weight") : nil
        }
    }

    struct Layer {
        let ln1w: [Float], ln1b: [Float]
        let qW: [Float], qB: [Float]
        let kW: [Float], kB: [Float]
        let vW: [Float], vB: [Float]
        let outW: [Float], outB: [Float]
        let ls1: [Float]?
        let ln2w: [Float], ln2b: [Float]
        let upW: [Float], upB: [Float]
        let downW: [Float], downB: [Float]
        let ls2: [Float]?

        init(_ w: Tensors) {
            func t(_ x: GGUFTensor) -> [Float] { Dense.floats(x) }
            func m(_ x: GGUFTensor) -> [Float] { TowerCPU.matrix(x) }
            ln1w = t(w.ln1w); ln1b = t(w.ln1b)
            qW = m(w.q); qB = t(w.qB)
            kW = m(w.k); kB = t(w.kB)
            vW = m(w.v); vB = t(w.vB)
            outW = m(w.out); outB = t(w.outB)
            ls1 = w.ls1.map(t)
            ln2w = t(w.ln2w); ln2b = t(w.ln2b)
            upW = m(w.up); upB = t(w.upB)
            downW = m(w.down); downB = t(w.downB)
            ls2 = w.ls2.map(t)
        }
    }

    static func block(_ l: Layer, _ x: inout [Float], _ r: Turns,
                      _ s: Shape, spans: [Range<Int>]) {
        let e = s.embd, n = x.count / e
        var h = x
        layerNorm(&h, l.ln1w, l.ln1b, eps: s.eps)
        let q = linear(h, l.qW, l.qB, n, e, e)
        let k = linear(h, l.kW, l.kB, n, e, e)
        let v = linear(h, l.vW, l.vB, n, e, e)
        let ctx = attention(q, k, v, r, embd: e, heads: s.heads,
                            spans: spans)
        var attn = linear(ctx, l.outW, l.outB, n, e, e)
        if let scale = l.ls1 { rowScale(&attn, scale) }
        vDSP_vadd(attn, 1, x, 1, &x, 1, vDSP_Length(n * e))
        h = x
        layerNorm(&h, l.ln2w, l.ln2b, eps: s.eps)
        var up = linear(h, l.upW, l.upB, n, s.ff, e)
        geluErf(&up)
        var down = linear(up, l.downW, l.downB, n, e, s.ff)
        if let scale = l.ls2 { rowScale(&down, scale) }
        vDSP_vadd(x, 1, down, 1, &x, 1, vDSP_Length(n * e))
    }

    static func matrix(_ t: GGUFTensor) -> [Float] {
        let rows = t.dims[t.dims.count - 1]
        return TowerGrid.transposed(Dense.floats(t), rows, t.count / rows)
    }

    static func patchRows(_ px: [Float], patch p: Int, gridW w: Int,
                          gridH h: Int) -> [Float] {
        let n = w * h, pd = 3 * p * p, img = w * p
        var rows = [Float](repeating: 0, count: n * pd)
        for s in 0..<n {
            let py = (s / w) * p
            let pxx = (s % w) * p
            for c in 0..<3 {
                for ky in 0..<p {
                    for kx in 0..<p {
                        rows[s * pd + c * p * p + ky * p + kx] =
                            px[((py + ky) * img + pxx + kx) * 3 + c]
                    }
                }
            }
        }
        return rows
    }

    static func gathered(_ x: [Float], _ order: [Int],
                         embd e: Int) -> [Float] {
        var out = [Float](repeating: 0, count: order.count * e)
        for (s, src) in order.enumerated() {
            for c in 0..<e { out[s * e + c] = x[src * e + c] }
        }
        return out
    }

    static func scattered(_ x: [Float], _ order: [Int],
                          embd e: Int) -> [Float] {
        var out = [Float](repeating: 0, count: order.count * e)
        for (s, dst) in order.enumerated() {
            for c in 0..<e { out[dst * e + c] = x[s * e + c] }
        }
        return out
    }

    static func interpolated(_ pe: [Float], embd e: Int, side: Int,
                             gridW w: Int, gridH h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h * e)
        let sf0 = Float(w) / Float(side)
        let sf1 = Float(h) / Float(side)
        let half: Float = 0.5
        for i1 in 0..<h {
            let y = (Float(i1) + half) / sf1 - half
            let fy = Int(y.rounded(.down))
            let y0 = max(0, min(fy, side - 1))
            let y1 = max(0, min(fy + 1, side - 1))
            let dy = max(0, min(y - Float(y0), 1))
            for i0 in 0..<w {
                let x = (Float(i0) + half) / sf0 - half
                let fx = Int(x.rounded(.down))
                let x0 = max(0, min(fx, side - 1))
                let x1 = max(0, min(fx + 1, side - 1))
                let dx = max(0, min(x - Float(x0), 1))
                let base = (i1 * w + i0) * e
                for ch in 0..<e {
                    let a = pe[(y0 * side + x0) * e + ch]
                    let b = pe[(y0 * side + x1) * e + ch]
                    let c = pe[(y1 * side + x0) * e + ch]
                    let d = pe[(y1 * side + x1) * e + ch]
                    out[base + ch] = a * (1 - dx) * (1 - dy)
                        + b * dx * (1 - dy) + c * (1 - dx) * dy
                        + d * dx * dy
                }
            }
        }
        return out
    }

    static func turns(xs: [Int], ys: [Int], headDim d: Int,
                      theta: Float) -> Turns {
        let pairs = d / 2
        let quarter = pairs / 2
        let n = xs.count
        let scale = pow(theta, -2 / Float(pairs))
        var cosT = [Float](repeating: 0, count: n * pairs)
        var sinT = [Float](repeating: 0, count: n * pairs)
        for s in 0..<n {
            var tx = Float(xs[s])
            var ty = Float(ys[s])
            for j in 0..<quarter {
                cosT[s * pairs + j] = cos(tx)
                sinT[s * pairs + j] = sin(tx)
                cosT[s * pairs + quarter + j] = cos(ty)
                sinT[s * pairs + quarter + j] = sin(ty)
                tx *= scale
                ty *= scale
            }
        }
        return (cosT, sinT)
    }

    static func slice(_ x: [Float], _ head: Int, _ d: Int,
                      _ e: Int) -> [Float] {
        let n = x.count / e
        var out = [Float](repeating: 0, count: n * d)
        for s in 0..<n {
            for i in 0..<d { out[s * d + i] = x[s * e + head * d + i] }
        }
        return out
    }

    static func rotate(_ b: inout [Float], _ r: Turns, _ d: Int) {
        let pairs = d / 2
        let n = b.count / d
        for s in 0..<n {
            for j in 0..<pairs {
                let c = r.cos[s * pairs + j]
                let sn = r.sin[s * pairs + j]
                let x0 = b[s * d + 2 * j]
                let x1 = b[s * d + 2 * j + 1]
                b[s * d + 2 * j] = x0 * c - x1 * sn
                b[s * d + 2 * j + 1] = x0 * sn + x1 * c
            }
        }
    }

    static func attended(_ q: [Float], _ k: [Float], _ v: [Float],
                         _ span: Range<Int>, _ d: Int) -> [Float] {
        let n = span.count
        let rows = (span.lowerBound * d)..<(span.upperBound * d)
        var scale = 1 / Float(d).squareRoot()
        var kT = [Float](repeating: 0, count: n * d)
        vDSP_mtrans(Array(k[rows]), 1, &kT, 1, vDSP_Length(d),
                    vDSP_Length(n))
        var scores = [Float](repeating: 0, count: n * n)
        matmul(Array(q[rows]), kT, n, n, d, &scores)
        vDSP_vsmul(scores, 1, &scale, &scores, 1, vDSP_Length(n * n))
        Vectors.softmaxRows(&scores, n)
        var o = [Float](repeating: 0, count: n * d)
        matmul(scores, Array(v[rows]), n, d, n, &o)
        return o
    }

    static func attention(_ q: [Float], _ k: [Float], _ v: [Float],
                          _ r: Turns, embd e: Int, heads: Int,
                          spans: [Range<Int>]) -> [Float] {
        let d = e / heads
        var ctx = [Float](repeating: 0, count: q.count)
        for head in 0..<heads {
            var qh = slice(q, head, d, e)
            var kh = slice(k, head, d, e)
            let vh = slice(v, head, d, e)
            rotate(&qh, r, d)
            rotate(&kh, r, d)
            for span in spans {
                let o = attended(qh, kh, vh, span, d)
                let at = span.lowerBound
                for s in 0..<span.count {
                    for i in 0..<d {
                        ctx[(at + s) * e + head * d + i] = o[s * d + i]
                    }
                }
            }
        }
        return ctx
    }

    static func linear(_ x: [Float], _ w: [Float], _ b: [Float]?,
                       _ n: Int, _ out: Int, _ k: Int) -> [Float] {
        var y = [Float](repeating: 0, count: n * out)
        matmul(x, w, n, out, k, &y)
        if let b { rowAdd(&y, b) }
        return y
    }

    static func matmul(_ a: [Float], _ b: [Float], _ m: Int, _ n: Int,
                       _ k: Int, _ c: inout [Float]) {
        vDSP_mmul(a, 1, b, 1, &c, 1,
                  vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
    }

    static func rowAdd(_ x: inout [Float], _ b: [Float]) {
        let n = b.count
        x.withUnsafeMutableBufferPointer { xp in
            b.withUnsafeBufferPointer { bp in
                for r in 0..<(xp.count / n) {
                    vDSP_vadd(xp.baseAddress! + r * n, 1, bp.baseAddress!, 1,
                              xp.baseAddress! + r * n, 1, vDSP_Length(n))
                }
            }
        }
    }

    static func rowScale(_ x: inout [Float], _ s: [Float]) {
        let n = s.count
        x.withUnsafeMutableBufferPointer { xp in
            s.withUnsafeBufferPointer { sp in
                for r in 0..<(xp.count / n) {
                    vDSP_vmul(xp.baseAddress! + r * n, 1, sp.baseAddress!, 1,
                              xp.baseAddress! + r * n, 1, vDSP_Length(n))
                }
            }
        }
    }

    static func layerNorm(_ x: inout [Float], _ w: [Float], _ b: [Float],
                          eps: Float) {
        let e = w.count
        x.withUnsafeMutableBufferPointer { xp in
            for r in 0..<(xp.count / e) {
                let row = xp.baseAddress! + r * e
                var sum: Float = 0
                vDSP_sve(row, 1, &sum, vDSP_Length(e))
                var mean = -(sum / Float(e))
                vDSP_vsadd(row, 1, &mean, row, 1, vDSP_Length(e))
                var variance: Float = 0
                vDSP_measqv(row, 1, &variance, vDSP_Length(e))
                var scale = 1 / (variance + eps).squareRoot()
                vDSP_vsmul(row, 1, &scale, row, 1, vDSP_Length(e))
                vDSP_vmul(row, 1, w, 1, row, 1, vDSP_Length(e))
                vDSP_vadd(row, 1, b, 1, row, 1, vDSP_Length(e))
            }
        }
    }

    static func geluErf(_ x: inout [Float]) {
        let root: Float = 0.70710678118654752440084436210484
        for i in 0..<x.count {
            let v = x[i]
            x[i] = 0.5 * v * (1 + erff(v * root))
        }
    }
}
