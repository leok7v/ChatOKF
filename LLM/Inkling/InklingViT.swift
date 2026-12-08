import Accelerate
import Foundation

public struct InklingViTConfig {
    public let patch: Int
    public let merge: Int
    public let embd: Int
    public let ff: Int
    public let layers: Int
    public let heads: Int
    public let side: Int
    public let projDim: Int
    public let eps: Float
    public let theta: Float
    public let mean: [Float]
    public let std: [Float]

    public var headDim: Int { embd / heads }
    public var patchDim: Int { 3 * patch * patch }
    public var align: Int { patch * merge }

    init(_ g: GGUF) {
        func i(_ k: String) -> Int { g.int("clip.vision." + k)! }
        func d(_ k: String) -> [Float] {
            g.doubles("clip.vision." + k)!.map { v in Float(v) }
        }
        patch = g.tensor("v.patch_embd.weight").dims[0]
        merge = i("spatial_merge_size")
        embd = g.tensor("v.class_embd").dims[0]
        ff = g.tensor("v.blk.0.ffn_up.weight").dims[1]
        layers = i("block_count")
        heads = i("attention.head_count")
        side = Int(Double(g.tensor("v.position_embd.weight").dims[1])
            .squareRoot())
        projDim = g.tensor("mm.2.weight").dims[1]
        eps = Float(g.double("clip.vision.attention.layer_norm_epsilon")!)
        theta = 10000
        mean = d("image_mean")
        std = d("image_std")
    }
}

public struct InklingPixels {
    public let pixels: [Float]
    public let width: Int
    public let height: Int
}

public enum InklingImage {
    public static let defaultTokens = 1024

    static func aligned(_ v: Int, _ a: Int) -> Int { (v + a - 1) / a * a }

    public static func size(width: Int, height: Int, align: Int,
                            maxPixels: Int) -> (w: Int, h: Int,
                                                resized: Bool) {
        let over = maxPixels > 0
            && aligned(width, align) * aligned(height, align) > maxPixels
        var w = width
        var h = height
        if over {
            let f = Float(align)
            func nearest(_ x: Float) -> Int {
                Int((x / f).rounded(.toNearestOrAwayFromZero)) * align
            }
            func below(_ x: Float) -> Int {
                Int((x / f).rounded(.down)) * align
            }
            w = max(align, nearest(Float(width)))
            h = max(align, nearest(Float(height)))
            if h * w > maxPixels {
                let beta = (Float(height) * Float(width) / Float(maxPixels))
                    .squareRoot()
                h = max(align, below(Float(height) / beta))
                w = max(align, below(Float(width) / beta))
            }
        }
        return (w, h, over)
    }

    public static func tokens(width: Int, height: Int, align: Int,
                              maxPixels: Int) -> Int {
        let s = size(width: width, height: height, align: align,
                     maxPixels: maxPixels)
        return aligned(s.w, align) / align * (aligned(s.h, align) / align)
    }

    static func normalized(_ rgb: [UInt8], width: Int, height: Int,
                           paddedW: Int, paddedH: Int, mean: [Float],
                           std: [Float]) -> [Float] {
        var px = [Float](repeating: -1, count: paddedW * paddedH * 3)
        for y in 0..<height {
            for i in 0..<(width * 3) {
                px[y * paddedW * 3 + i] = Float(rgb[y * width * 3 + i])
            }
        }
        let m = mean.map { v in v * 255 }
        let s = std.map { v in v * 255 }
        for i in 0..<(paddedW * paddedH) {
            for c in 0..<3 {
                px[i * 3 + c] = (px[i * 3 + c] - m[c]) / s[c]
            }
        }
        return px
    }

    static func pixels(_ data: Data, align: Int, maxPixels: Int,
                       mean: [Float], std: [Float]) throws
        -> InklingPixels {
        var out: InklingPixels? = nil
        if let img = VisionPreprocess.decodeCapped(data) {
            let s = size(width: img.width, height: img.height,
                         align: align, maxPixels: maxPixels)
            if let rgb = Resample.bicubicRGB(img, s.w, s.h) {
                let pw = aligned(s.w, align)
                let ph = aligned(s.h, align)
                out = InklingPixels(
                    pixels: normalized(rgb, width: s.w, height: s.h,
                                       paddedW: pw, paddedH: ph,
                                       mean: mean, std: std),
                    width: pw, height: ph)
            }
        }
        if out == nil { throw VisionError.decode }
        return out!
    }
}

private struct InklingViTLayer {
    let ln1w: [Float], ln1b: [Float]
    let qW: [Float], qB: [Float]
    let kW: [Float], kB: [Float]
    let vW: [Float], vB: [Float]
    let outW: [Float], outB: [Float]
    let ls1: [Float]
    let ln2w: [Float], ln2b: [Float]
    let upW: [Float], upB: [Float]
    let downW: [Float], downB: [Float]
    let ls2: [Float]

    init(_ g: GGUF, _ il: Int) {
        func t(_ s: String) -> [Float] {
            Dense.floats(g.tensor("v.blk.\(il).\(s)"))
        }
        func m(_ s: String) -> [Float] {
            InklingViT.matrix(g, "v.blk.\(il).\(s).weight")
        }
        ln1w = t("ln1.weight"); ln1b = t("ln1.bias")
        qW = m("attn_q"); qB = t("attn_q.bias")
        kW = m("attn_k"); kB = t("attn_k.bias")
        vW = m("attn_v"); vB = t("attn_v.bias")
        outW = m("attn_out"); outB = t("attn_out.bias")
        ls1 = t("ls1.weight")
        ln2w = t("ln2.weight"); ln2b = t("ln2.bias")
        upW = m("ffn_up"); upB = t("ffn_up.bias")
        downW = m("ffn_down"); downB = t("ffn_down.bias")
        ls2 = t("ls2.weight")
    }
}

public final class InklingViT {
    public let cfg: InklingViTConfig
    public var tap: ((String, [Float]) -> Void)?
    private let g: GGUF
    private let patchW: [Float]
    private let posEmbd: [Float]
    private let cls: [Float]
    private let preW: [Float], preB: [Float]

    public init(path: String) throws {
        g = try GGUF(path: path)
        cfg = InklingViTConfig(g)
        patchW = InklingViT.matrix(g, "v.patch_embd.weight")
        posEmbd = Dense.floats(g.tensor("v.position_embd.weight"))
        var c = Dense.floats(g.tensor("v.class_embd"))
        let cp = Dense.floats(g.tensor("v.class_position_embd.weight"))
        vDSP_vadd(c, 1, cp, 1, &c, 1, vDSP_Length(c.count))
        cls = c
        preW = Dense.floats(g.tensor("v.pre_ln.weight"))
        preB = Dense.floats(g.tensor("v.pre_ln.bias"))
    }

    public func pixels(_ data: Data,
                       tokens: Int = InklingImage.defaultTokens) throws
        -> InklingPixels {
        try InklingImage.pixels(data, align: cfg.align,
                                maxPixels: tokens * cfg.align * cfg.align,
                                mean: cfg.mean, std: cfg.std)
    }

    static func matrix(_ g: GGUF, _ name: String) -> [Float] {
        let t = g.tensor(name)
        let rows = t.dims[t.dims.count - 1]
        return QwenViT.transposed(Dense.floats(t), rows, t.count / rows)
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

    static func positions(_ pe: [Float], embd e: Int, side: Int,
                          gridW w: Int, gridH h: Int) -> [Float] {
        w == side && h == side
            ? pe : interpolated(pe, embd: e, side: side, gridW: w, gridH: h)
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

    static func rope(gridW w: Int, gridH h: Int, headDim d: Int,
                     theta: Float) -> (cos: [Float], sin: [Float]) {
        let pairs = d / 2
        let quarter = pairs / 2
        let n = w * h + 1
        let scale = pow(theta, -2 / Float(pairs))
        var cosT = [Float](repeating: 0, count: n * pairs)
        var sinT = [Float](repeating: 0, count: n * pairs)
        for s in 0..<n {
            var tx = Float(s == 0 ? 0 : (s - 1) % w + 1)
            var ty = Float(s == 0 ? 0 : (s - 1) / w + 1)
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

    static func merged(_ x: [Float], embd e: Int, gridW w: Int,
                       gridH h: Int, merge m: Int) -> [Float] {
        precondition(w % m == 0 && h % m == 0, "grid \(w)x\(h) is odd")
        let mw = w / m, mh = h / m, wide = e * m * m
        var out = [Float](repeating: 0, count: mw * mh * wide)
        for t in 0..<(mw * mh) {
            let hy = t / mw
            let wx = t % mw
            for dy in 0..<m {
                for dx in 0..<m {
                    let src = ((m * hy + dy) * w + m * wx + dx) * e
                    let dst = t * wide + (dy * m + dx) * e
                    for c in 0..<e { out[dst + c] = x[src + c] }
                }
            }
        }
        return out
    }

    public func forward(_ p: InklingPixels) -> [Float] {
        precondition(p.width % cfg.align == 0 && p.height % cfg.align == 0,
                     "\(p.width)x\(p.height) is not aligned")
        let gw = p.width / cfg.patch, gh = p.height / cfg.patch
        let n = gw * gh, e = cfg.embd
        var patches = [Float](repeating: 0, count: n * e)
        matmul(InklingViT.patchRows(p.pixels, patch: cfg.patch,
                                    gridW: gw, gridH: gh),
               patchW, n, e, cfg.patchDim, &patches)
        emit("patch_embd", patches)
        let pos = InklingViT.positions(posEmbd, embd: e, side: cfg.side,
                                       gridW: gw, gridH: gh)
        vDSP_vadd(patches, 1, pos, 1, &patches, 1, vDSP_Length(n * e))
        var x = cls + patches
        emit("embeddings", x)
        layerNorm(&x, preW, preB)
        emit("pre_ln", x)
        let r = InklingViT.rope(gridW: gw, gridH: gh, headDim: cfg.headDim,
                                theta: cfg.theta)
        for il in 0..<cfg.layers {
            block(InklingViTLayer(g, il), &x, r)
            emit("layer_out-\(il)", x)
        }
        emit("encoder_out", x)
        let m = InklingViT.merged(Array(x[e...]), embd: e, gridW: gw,
                                  gridH: gh, merge: cfg.merge)
        emit("pixel_shuffle", m)
        let out = project(m)
        emit("projected", out)
        return out
    }

    private func emit(_ name: String, _ x: [Float]) { tap?(name, x) }

    private func block(_ l: InklingViTLayer, _ x: inout [Float],
                       _ r: (cos: [Float], sin: [Float])) {
        let e = cfg.embd, n = x.count / e
        var h = x
        layerNorm(&h, l.ln1w, l.ln1b)
        let q = linear(h, l.qW, l.qB, n, e, e)
        let k = linear(h, l.kW, l.kB, n, e, e)
        let v = linear(h, l.vW, l.vB, n, e, e)
        var attn = linear(attention(q, k, v, r), l.outW, l.outB, n, e, e)
        rowScale(&attn, l.ls1)
        vDSP_vadd(attn, 1, x, 1, &x, 1, vDSP_Length(n * e))
        h = x
        layerNorm(&h, l.ln2w, l.ln2b)
        var up = linear(h, l.upW, l.upB, n, cfg.ff, e)
        InklingViT.geluErf(&up)
        var down = linear(up, l.downW, l.downB, n, e, cfg.ff)
        rowScale(&down, l.ls2)
        vDSP_vadd(x, 1, down, 1, &x, 1, vDSP_Length(n * e))
    }

    private func attention(_ q: [Float], _ k: [Float], _ v: [Float],
                           _ r: (cos: [Float], sin: [Float])) -> [Float] {
        let e = cfg.embd, d = cfg.headDim
        let n = q.count / e
        var scale = 1 / Float(d).squareRoot()
        var ctx = [Float](repeating: 0, count: n * e)
        for head in 0..<cfg.heads {
            var qh = InklingViT.slice(q, head, d, e)
            var kh = InklingViT.slice(k, head, d, e)
            let vh = InklingViT.slice(v, head, d, e)
            InklingViT.rotate(&qh, r, d)
            InklingViT.rotate(&kh, r, d)
            var kT = [Float](repeating: 0, count: n * d)
            vDSP_mtrans(kh, 1, &kT, 1, vDSP_Length(d), vDSP_Length(n))
            var scores = [Float](repeating: 0, count: n * n)
            matmul(qh, kT, n, n, d, &scores)
            vDSP_vsmul(scores, 1, &scale, &scores, 1, vDSP_Length(n * n))
            InklingViT.softmaxRows(&scores, n)
            var o = [Float](repeating: 0, count: n * d)
            matmul(scores, vh, n, d, n, &o)
            for s in 0..<n {
                for i in 0..<d { ctx[s * e + head * d + i] = o[s * d + i] }
            }
        }
        return ctx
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

    static func rotate(_ b: inout [Float],
                       _ r: (cos: [Float], sin: [Float]), _ d: Int) {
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

    private func project(_ m: [Float]) -> [Float] {
        let w1 = InklingViT.matrix(g, "mm.1.weight")
        let w2 = InklingViT.matrix(g, "mm.2.weight")
        let wide = g.tensor("mm.1.weight").dims[0]
        let mid = g.tensor("mm.1.weight").dims[1]
        let n = m.count / wide
        var h = linear(m, w1, nil, n, mid, wide)
        InklingViT.geluErf(&h)
        return linear(h, w2, nil, n, cfg.projDim, mid)
    }

    private func linear(_ x: [Float], _ w: [Float], _ b: [Float]?,
                        _ n: Int, _ out: Int, _ k: Int) -> [Float] {
        var y = [Float](repeating: 0, count: n * out)
        matmul(x, w, n, out, k, &y)
        if let b { rowAdd(&y, b) }
        return y
    }

    private func matmul(_ a: [Float], _ b: [Float], _ m: Int, _ n: Int,
                        _ k: Int, _ c: inout [Float]) {
        vDSP_mmul(a, 1, b, 1, &c, 1,
                  vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
    }

    private func rowAdd(_ x: inout [Float], _ b: [Float]) {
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

    private func rowScale(_ x: inout [Float], _ s: [Float]) {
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

    private func layerNorm(_ x: inout [Float], _ w: [Float],
                           _ b: [Float]) {
        let e = w.count
        let eps = cfg.eps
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

    static func softmaxRows(_ x: inout [Float], _ n: Int) {
        x.withUnsafeMutableBufferPointer { xp in
            for r in 0..<n {
                let row = xp.baseAddress! + r * n
                var mx: Float = 0
                var sum: Float = 0
                vDSP_maxv(row, 1, &mx, vDSP_Length(n))
                mx = -mx
                vDSP_vsadd(row, 1, &mx, row, 1, vDSP_Length(n))
                var cnt = Int32(n)
                vvexpf(row, row, &cnt)
                vDSP_sve(row, 1, &sum, vDSP_Length(n))
                var inv = 1 / sum
                vDSP_vsmul(row, 1, &inv, row, 1, vDSP_Length(n))
            }
        }
    }
}
