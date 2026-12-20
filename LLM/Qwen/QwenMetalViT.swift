import Accelerate
import Foundation
import Metal

package final class QwenMetalViT {
    package let cfg: QwenViTConfig
    // Holds the mmap alive: ctx wraps it bytesNoCopy.
    private let gguf: GGUF
    let ctx: MetalContext

    private struct Layer {
        let qkv: TowerWeight
        let qkvB: MTLBuffer
        let rest: TowerLayer
    }
    private enum List {
        static let still = 0
        static let pair = 1
        static let layers = 2
        static let merger = 3
    }
    private let blocks: [Layer]
    private let patch: TowerWeight
    private let patchPair: TowerWeight
    private let patchB: [Float]
    private let posEmbd: [Float]
    private let postW, postB: MTLBuffer
    private let mm0, mm2: TowerWeight
    private let mm0B, mm2B: MTLBuffer
    private var bufs: TowerBufs
    private var tower: Tower?

    package init(path: String) throws {
        let g = try GGUF(path: path)
        let c = try QwenViTConfig(g)
        let context = try MetalContext(g)
        try context.prewarm(KernelFamily.vit)
        let dev = context.device
        func floats(_ name: String) throws -> [Float] {
            try g.floats(g.tensor(name))
        }
        func f32(_ name: String) throws -> MTLBuffer {
            context.makeF32(try floats(name))
        }
        func f16(_ name: String, k: Int, m: Int) throws -> TowerWeight {
            .half(HalfMatrix(buf: QwenMetalViT.halfBuf(
                dev, try floats(name)), k: k, m: m))
        }
        // The two temporal conv kernels sum for a still image; conv is linear.
        let w0 = try floats("v.patch_embd.weight")
        let w1 = try floats("v.patch_embd.weight.1")
        var sum = w0
        vDSP_vadd(w0, 1, w1, 1, &sum, 1, vDSP_Length(w0.count))
        gguf = g
        cfg = c
        ctx = context
        let e = c.embd
        let wide = e * c.merge * c.merge
        patch = .half(HalfMatrix(buf: QwenMetalViT.halfBuf(dev, sum),
                                 k: c.patchDim, m: e))
        patchPair = .half(HalfMatrix(
            buf: QwenMetalViT.halfBuf(dev, QwenViT.pairKernel(
                w0, w1, embd: e, pd: c.patchDim)),
            k: 2 * c.patchDim, m: e))
        patchB = try floats("v.patch_embd.bias")
        posEmbd = try floats("v.position_embd.weight")
        postW = try f32("v.post_ln.weight")
        postB = try f32("v.post_ln.bias")
        mm0 = try f16("mm.0.weight", k: wide, m: wide)
        mm0B = try f32("mm.0.bias")
        mm2 = try f16("mm.2.weight", k: wide, m: c.projDim)
        mm2B = try f32("mm.2.bias")
        blocks = try (0 ..< c.layers).map { il in
            let at = "v.blk.\(il)."
            return try Layer(
                qkv: f16(at + "attn_qkv.weight", k: e, m: 3 * e),
                qkvB: f32(at + "attn_qkv.bias"),
                rest: TowerLayer(
                    ln1w: f32(at + "ln1.weight"), ln1b: f32(at + "ln1.bias"),
                    outB: f32(at + "attn_out.bias"),
                    ln2w: f32(at + "ln2.weight"), ln2b: f32(at + "ln2.bias"),
                    upB: f32(at + "ffn_up.bias"),
                    downB: f32(at + "ffn_down.bias"),
                    out: f16(at + "attn_out.weight", k: e, m: e),
                    up: f16(at + "ffn_up.weight", k: e, m: c.ff),
                    down: f16(at + "ffn_down.weight", k: c.ff, m: e),
                    scale1: nil, scale2: nil))
        }
        bufs = QwenMetalViT.scratch(context, c, c.patches)
    }

    private static func scratch(_ ctx: MetalContext, _ c: QwenViTConfig,
                                _ n: Int) -> TowerBufs {
        TowerBufs(ctx, capacity: n, embd: c.embd, row: 2 * c.patchDim,
                  ff: c.ff, out: n / (c.merge * c.merge) * c.projDim)
    }

    private func prepare(h: Int, w: Int) -> Tower {
        if tower?.tables.h != h || tower?.tables.w != w {
            let c = cfg
            let order = TowerGrid.mergeOrderTable(h: h, w: w, merge: c.merge)
            let pos = QwenViT.positionTable(posEmbd, embd: c.embd, h: h, w: w)
            var combined = [Float](repeating: 0, count: order.count * c.embd)
            for s in 0 ..< order.count {
                for i in 0 ..< c.embd {
                    combined[s * c.embd + i] =
                        patchB[i] + pos[order[s] * c.embd + i]
                }
            }
            let rope = QwenViT.ropeTables(c, order, w: w)
            if order.count > bufs.capacity {
                bufs = QwenMetalViT.scratch(ctx, c, order.count)
            }
            tower = graph(TowerTables(h: h, w: w, order: order,
                                      posBias: ctx.makeF32(combined),
                                      ropeCos: ctx.makeF32(rope.cos),
                                      ropeSin: ctx.makeF32(rope.sin)))
        }
        return tower!
    }

    package func forward(pixels: [Float]) throws -> [Float] {
        try forward(pixels: pixels, gridH: cfg.side, gridW: cfg.side)
    }

    package func forward(pixels: [Float], gridH: Int, gridW: Int,
                        stop: () -> Bool = { Task.isCancelled })
        throws -> [Float] {
        let t = prepare(h: gridH, w: gridW)
        return try run(QwenViT.patchRows(pixels, cfg, t.tables.order,
                                         w: gridW), List.still, t, stop)
    }

    package func forward(pair a: [Float], _ b: [Float], gridH: Int,
                        gridW: Int,
                        stop: () -> Bool = { Task.isCancelled })
        throws -> [Float] {
        let t = prepare(h: gridH, w: gridW)
        return try run(QwenViT.pairRows(a, b, cfg, t.tables.order, w: gridW),
                       List.pair, t, stop)
    }

    private func run(_ rows: [Float], _ embed: Int, _ t: Tower,
                     _ stop: () -> Bool) throws -> [Float] {
        rows.withUnsafeBytes { src in
            _ = memcpy(bufs.rows.contents(), src.baseAddress!, src.count)
        }
        try t.run(embed)
        try t.run(List.layers, stop: stop)
        try t.run(List.merger)
        let tokens = t.tables.order.count / (cfg.merge * cfg.merge)
        return Array(bufs.out.f32(tokens * cfg.projDim))
    }

    private func graph(_ t: TowerTables) -> Tower {
        var b = TowerBuilder(ctx, TowerShape(
            rows: t.order.count, embd: cfg.embd, heads: cfg.heads,
            headDim: cfg.headDim, ff: cfg.ff, eps: cfg.eps,
            curve: .geluTanh), t, bufs)
        embed(&b, patch)
        embed(&b, patchPair)
        for l in blocks {
            b.enter(l.rest)
            keys(&b, l)
            b.leave(l.rest)
        }
        b.close()
        merge(&b)
        return b.tower("qwen vit")
    }

    private func embed(_ b: inout TowerBuilder, _ weight: TowerWeight) {
        b.part()
        b.product(weight, bufs.rows, bufs.x, rows: b.s.rows)
        b.add(bufs.x, b.t.posBias)
        b.close()
    }

    private func keys(_ b: inout TowerBuilder, _ l: Layer) {
        let n = b.s.rows, e = cfg.embd
        b.product(l.qkv, bufs.norm, bufs.qkv, rows: n)
        b.bias(bufs.qkv, l.qkvB, width: 3 * e, rows: n)
        for from in [0, e] {
            b.g.kernel(.vitRope, [b.at(bufs.qkv, 3 * n * e),
                                  b.w.whole(b.t.ropeCos),
                                  b.w.whole(b.t.ropeSin)],
                       [.k(3 * e), .k(from), .k(cfg.headDim), .k(cfg.heads),
                        .k(n)], grid: .k(n * cfg.heads * (cfg.headDim / 2)))
        }
    }

    private func merge(_ b: inout TowerBuilder) {
        let m2 = cfg.merge * cfg.merge
        let wide = cfg.embd * m2
        let tokens = b.s.rows / m2
        b.part()
        b.norm(bufs.x, postW, postB, to: bufs.norm)
        b.product(mm0, bufs.norm, bufs.tmp, rows: tokens)
        b.bias(bufs.tmp, mm0B, width: wide, rows: tokens)
        b.curve(bufs.tmp, tokens * wide)
        b.product(mm2, bufs.tmp, bufs.out, rows: tokens)
        b.bias(bufs.out, mm2B, width: cfg.projDim, rows: tokens)
        b.close()
    }

    // One vectorized vImage pass: a scalar loop over ~250M params is seconds.
    private static func halfBuf(_ dev: MTLDevice, _ v: [Float]) -> MTLBuffer {
        let buf = dev.makeBuffer(length: v.count * 2,
                                 options: .storageModeShared)!
        v.withUnsafeBufferPointer { src in
            var s = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                height: 1, width: vImagePixelCount(v.count),
                rowBytes: v.count * 4)
            var d = vImage_Buffer(data: buf.contents(), height: 1,
                                  width: vImagePixelCount(v.count),
                                  rowBytes: v.count * 2)
            _ = vImageConvert_PlanarFtoPlanar16F(&s, &d, 0)
        }
        return buf
    }
}
