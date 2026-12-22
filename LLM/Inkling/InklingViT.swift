import Accelerate
import Foundation

package struct InklingViTConfig {
    package let patch: Int
    package let merge: Int
    package let embd: Int
    package let ff: Int
    package let layers: Int
    package let heads: Int
    package let side: Int
    package let projDim: Int
    package let eps: Float
    package let theta: Float
    package let mean: [Float]
    package let std: [Float]

    package var headDim: Int { embd / heads }
    package var patchDim: Int { 3 * patch * patch }
    package var align: Int { patch * merge }

    init(_ g: GGUF) throws {
        let v = "clip.vision."
        patch = try g.tensor("v.patch_embd.weight").dims[0]
        merge = try HeaderKey.int(g, v + "spatial_merge_size")
        embd = try g.tensor("v.class_embd").dims[0]
        let h = try TowerCPU.Header(g)
        ff = h.ff
        layers = h.layers
        heads = h.heads
        side = h.side
        projDim = h.projDim
        eps = h.eps
        theta = 10000
        mean = h.mean
        std = h.std
    }
}

package struct InklingPixels {
    package let pixels: [Float]
    package let width: Int
    package let height: Int
}

package enum InklingImage {
    package static let defaultTokens = 1024

    static func aligned(_ v: Int, _ a: Int) -> Int { (v + a - 1) / a * a }

    package static func size(width: Int, height: Int, align: Int,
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

    package static func tokens(width: Int, height: Int, align: Int,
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

package final class InklingViT {
    package let cfg: InklingViTConfig
    package var tap: ((String, [Float]) -> Void)?
    private let g: GGUF
    private let weights: [TowerCPU.Tensors]
    private let mm1, mm2: GGUFTensor
    private let patchW: [Float]
    private let posEmbd: [Float]
    private let cls: [Float]
    private let preW: [Float], preB: [Float]

    package init(path: String) throws {
        let file = try GGUF(path: path)
        g = file
        cfg = try InklingViTConfig(file)
        weights = try (0..<cfg.layers).map { il in
            try TowerCPU.Tensors(file, il, types: Dense.types, scaled: true)
        }
        func dense(_ name: String) throws -> GGUFTensor {
            try file.typed(file.tensor(name), Dense.types)
        }
        mm1 = try dense("mm.1.weight")
        mm2 = try dense("mm.2.weight")
        patchW = TowerCPU.matrix(try dense("v.patch_embd.weight"))
        posEmbd = Dense.floats(try dense("v.position_embd.weight"))
        var c = Dense.floats(try dense("v.class_embd"))
        let cp = Dense.floats(try dense("v.class_position_embd.weight"))
        vDSP_vadd(c, 1, cp, 1, &c, 1, vDSP_Length(c.count))
        cls = c
        preW = Dense.floats(try dense("v.pre_ln.weight"))
        preB = Dense.floats(try dense("v.pre_ln.bias"))
    }

    package func pixels(_ data: Data,
                       tokens: Int = InklingImage.defaultTokens) throws
        -> InklingPixels {
        try InklingImage.pixels(data, align: cfg.align,
                                maxPixels: tokens * cfg.align * cfg.align,
                                mean: cfg.mean, std: cfg.std)
    }

    static func positions(_ pe: [Float], embd e: Int, side: Int,
                          gridW w: Int, gridH h: Int) -> [Float] {
        w == side && h == side
            ? pe
            : TowerCPU.interpolated(pe, embd: e, side: side, gridW: w,
                                    gridH: h)
    }

    static func rope(gridW w: Int, gridH h: Int, headDim d: Int,
                     theta: Float) -> TowerCPU.Turns {
        let patches = 0..<(w * h)
        return TowerCPU.turns(xs: [0] + patches.map { s in s % w + 1 },
                              ys: [0] + patches.map { s in s / w + 1 },
                              headDim: d, theta: theta)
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

    package func forward(_ p: InklingPixels) -> [Float] {
        precondition(p.width % cfg.align == 0 && p.height % cfg.align == 0,
                     "\(p.width)x\(p.height) is not aligned")
        let gw = p.width / cfg.patch, gh = p.height / cfg.patch
        let n = gw * gh, e = cfg.embd
        var patches = [Float](repeating: 0, count: n * e)
        TowerCPU.matmul(TowerCPU.patchRows(p.pixels, patch: cfg.patch,
                                           gridW: gw, gridH: gh),
                        patchW, n, e, cfg.patchDim, &patches)
        emit("patch_embd", patches)
        let pos = InklingViT.positions(posEmbd, embd: e, side: cfg.side,
                                       gridW: gw, gridH: gh)
        vDSP_vadd(patches, 1, pos, 1, &patches, 1, vDSP_Length(n * e))
        var x = cls + patches
        emit("embeddings", x)
        TowerCPU.layerNorm(&x, preW, preB, eps: cfg.eps)
        emit("pre_ln", x)
        let r = InklingViT.rope(gridW: gw, gridH: gh, headDim: cfg.headDim,
                                theta: cfg.theta)
        let shape = TowerCPU.Shape(embd: e, heads: cfg.heads, ff: cfg.ff,
                                   eps: cfg.eps)
        for il in 0..<cfg.layers {
            TowerCPU.block(TowerCPU.Layer(weights[il]), &x, r, shape,
                           spans: [0..<(n + 1)])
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

    private func project(_ m: [Float]) -> [Float] {
        let w1 = TowerCPU.matrix(mm1)
        let w2 = TowerCPU.matrix(mm2)
        let wide = mm1.dims[0]
        let mid = mm1.dims[1]
        let n = m.count / wide
        var h = TowerCPU.linear(m, w1, nil, n, mid, wide)
        TowerCPU.geluErf(&h)
        return TowerCPU.linear(h, w2, nil, n, cfg.projDim, mid)
    }
}
