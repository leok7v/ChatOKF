import Accelerate
import Foundation

package struct MuseViTConfig {
    package let patch: Int
    package let merge: Int
    package let embd: Int
    let file: TowerCPU.Header
    package let theta: Float = 10000
    package let sparse = 4
    package let pool = 2

    package var layers: Int { file.layers }
    package var heads: Int { file.heads }
    package var ff: Int { file.ff }
    package var side: Int { file.side }
    package var projDim: Int { file.projDim }
    package var eps: Float { file.eps }
    package var mean: [Float] { file.mean }
    package var std: [Float] { file.std }
    package var headDim: Int { embd / file.heads }
    package var cell: Int { patch * merge }

    init(_ g: GGUF) throws {
        let v = "clip.vision."
        let kind = try HeaderKey.text(g, v + "projector_type")
        let kernel = try g.tensor("v.patch_embd.weight").dims
        patch = kernel[0]
        embd = kernel[kernel.count - 1]
        merge = g.int(v + "spatial_merge_size") ?? 2
        file = try TowerCPU.Header(g)
        if kind != "muse-glimmer-1.5" {
            throw GGUFErr.parse("the projector of \(g.file) is \(kind), "
                                + "and the tower reads muse-glimmer-1.5")
        }
    }
}

package struct MuseWindows {
    package let order: [Int]
    package let spans: [Range<Int>]
}

package struct MuseViT {
    package let cfg: MuseViTConfig
    private let g: GGUF
    private let weights: [TowerCPU.Tensors]
    private let mm: [GGUFTensor]
    private let patchW: [[Float]]
    private let posEmbd: [Float]
    private let preW: [Float], preB: [Float]
    private let postW: [Float], postB: [Float]

    package init(path: String) throws {
        let file = try GGUF(path: path)
        func dense(_ name: String) throws -> GGUFTensor {
            try file.typed(file.tensor(name), Dense.cpuTypes)
        }
        g = file
        cfg = try MuseViTConfig(file)
        weights = try (0..<cfg.layers).map { il in
            try TowerCPU.Tensors(file, il, types: Dense.cpuTypes,
                                 scaled: false)
        }
        mm = try ["mm.0.weight", "mm.1.weight", "mm.2.weight"].map(dense)
        patchW = try ["v.patch_embd.weight", "v.patch_embd.weight.1"]
            .map { name in TowerCPU.matrix(try dense(name)) }
        posEmbd = Dense.floats(try dense("v.position_embd.weight"))
        preW = Dense.floats(try dense("v.pre_ln.weight"))
        preB = Dense.floats(try dense("v.pre_ln.bias"))
        postW = Dense.floats(try dense("v.post_ln.weight"))
        postB = Dense.floats(try dense("v.post_ln.bias"))
    }

    package func pixels(_ data: Data,
                       tokens: Int = MusePicture.defaultTokens) throws
        -> MusePixels {
        try MusePicture.pixels(data, cell: cfg.cell, most: tokens,
                               mean: cfg.mean, std: cfg.std)
    }

    package func tokens(_ p: MusePixels) -> Int {
        let step = cfg.cell * (p.frames == 2 ? cfg.pool : 1)
        return (p.width / step) * (p.height / step)
    }

    package static func windows(gridW w: Int, gridH h: Int,
                               side: Int) -> MuseWindows {
        var order: [Int] = []
        var spans: [Range<Int>] = []
        order.reserveCapacity(w * h)
        for wy in 0..<((h + side - 1) / side) {
            for wx in 0..<((w + side - 1) / side) {
                let from = order.count
                for gy in (wy * side)..<min(h, (wy + 1) * side) {
                    for gx in (wx * side)..<min(w, (wx + 1) * side) {
                        order.append(gy * w + gx)
                    }
                }
                spans.append(from..<order.count)
            }
        }
        return MuseWindows(order: order, spans: spans)
    }

    static func pooled(_ x: [Float], embd e: Int, gridW w: Int,
                       gridH h: Int, by f: Int) -> [Float] {
        let pw = w / f, ph = h / f
        let part = 1 / Float(f * f)
        var out = [Float](repeating: 0, count: pw * ph * e)
        for t in 0..<(pw * ph) {
            for dy in 0..<f {
                for dx in 0..<f {
                    let src = ((t / pw * f + dy) * w + t % pw * f + dx) * e
                    for c in 0..<e { out[t * e + c] += x[src + c] }
                }
            }
            for c in 0..<e { out[t * e + c] *= part }
        }
        return out
    }

    static func shuffled(_ x: [Float], embd e: Int, gridW w: Int,
                         gridH h: Int, merge m: Int) -> [Float] {
        precondition(w % m == 0 && h % m == 0, "grid \(w)x\(h) is odd")
        let wide = e * m * m
        let order = TowerGrid.mergeOrderTable(h: h, w: w, merge: m)
        var out = [Float](repeating: 0, count: order.count * e)
        for (at, src) in order.enumerated() {
            let t = at / (m * m), s = at % (m * m)
            for c in 0..<e {
                out[t * wide + c * m * m + s] = x[src * e + c]
            }
        }
        return out
    }

    func patches(_ p: MusePixels) -> [Float] {
        let gw = p.width / cfg.patch, gh = p.height / cfg.patch
        let n = gw * gh, e = cfg.embd, k = 3 * cfg.patch * cfg.patch
        let one = p.pixels.count / p.frames
        var sum = [Float](repeating: 0, count: n * e)
        for slab in 0..<patchW.count {
            let from = (slab % p.frames) * one
            let rows = TowerCPU.patchRows(
                Array(p.pixels[from..<(from + one)]), patch: cfg.patch,
                gridW: gw, gridH: gh)
            let part = TowerCPU.linear(rows, patchW[slab], nil, n, e, k)
            vDSP_vadd(sum, 1, part, 1, &sum, 1, vDSP_Length(n * e))
        }
        return sum
    }

    package func forward(_ p: MusePixels,
                        tap: (String, [Float]) -> Void = { _, _ in })
        -> [Float] {
        let c = cfg, e = c.embd
        let gw = p.width / c.patch, gh = p.height / c.patch
        let n = gw * gh
        let f = p.frames == 2 ? c.pool : 1
        precondition(gw % (c.merge * f) == 0 && gh % (c.merge * f) == 0,
                     "\(p.width)x\(p.height) is not aligned")
        var x = patches(p)
        tap("patch_embd", x)
        let pos = TowerCPU.interpolated(posEmbd, embd: e, side: c.side,
                                        gridW: gw, gridH: gh)
        vDSP_vadd(x, 1, pos, 1, &x, 1, vDSP_Length(n * e))
        tap("after_posemb", x)
        let win = MuseViT.windows(gridW: gw, gridH: gh, side: c.side)
        x = TowerCPU.gathered(x, win.order, embd: e)
        TowerCPU.layerNorm(&x, preW, preB, eps: c.eps)
        tap("pre_ln", x)
        let r = TowerCPU.turns(xs: win.order.map { s in s % gw + 1 },
                               ys: win.order.map { s in s / gw + 1 },
                               headDim: c.headDim, theta: c.theta)
        let shape = TowerCPU.Shape(embd: e, heads: c.heads, ff: c.ff,
                                   eps: c.eps)
        for il in 0..<c.layers {
            let whole = (il + 1) % c.sparse == 0 || il == c.layers - 1
            TowerCPU.block(TowerCPU.Layer(weights[il]), &x, r, shape,
                           spans: whole ? [0..<n] : win.spans)
            tap("layer_out-\(il)", x)
        }
        TowerCPU.layerNorm(&x, postW, postB, eps: c.eps)
        x = TowerCPU.scattered(x, win.order, embd: e)
        tap("after_inv_perm", x)
        let small = f == 1
            ? x : MuseViT.pooled(x, embd: e, gridW: gw, gridH: gh, by: f)
        let m = MuseViT.shuffled(small, embd: e, gridW: gw / f,
                                 gridH: gh / f, merge: c.merge)
        tap("encoder_out", m)
        let out = project(m)
        tap("projected", out)
        return out
    }

    private func project(_ m: [Float]) -> [Float] {
        var h = m
        for (i, t) in mm.enumerated() {
            h = TowerCPU.linear(h, TowerCPU.matrix(t), nil,
                                h.count / t.dims[0], t.dims[1], t.dims[0])
            if i + 1 < mm.count { TowerCPU.geluErf(&h) }
        }
        return h
    }
}
