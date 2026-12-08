import Foundation
import Metal

public final class InklingMetalViT {
    public let cfg: InklingViTConfig
    private let gguf: GGUF
    private let ctx: MetalContext

    private struct Layer {
        let ln1w, ln1b, qB, kB, vB, outB, ls1: MTLBuffer
        let ln2w, ln2b, upB, downB, ls2: MTLBuffer
        let q, k, v, out, up, down: GGUFTensor
    }

    private struct Tables {
        let w: Int
        let h: Int
        let order: [Int]
        let posBias: MTLBuffer
        let ropeCos: MTLBuffer
        let ropeSin: MTLBuffer
    }

    private let blocks: [Layer]
    private let patchK: Int
    private let patchW: MTLBuffer
    private let patchT: GGUFTensor
    private let posEmbd: [Float]
    private let cls: [Float]
    private let preW, preB: MTLBuffer
    private let mm1, mm2: GGUFTensor
    private var tables: Tables?
    private var capacity = 0
    private var bRows, bX, bNorm, bQ, bK, bV: MTLBuffer
    private var bQkv, bCtx, bTmp, bFF, bOut: MTLBuffer

    public convenience init(path: String) throws {
        let g = try GGUF(path: path)
        self.init(g, ctx: try MetalContext(g))
    }

    init(_ g: GGUF, ctx context: MetalContext) {
        let c = InklingViTConfig(g)
        precondition(context.matrixUnits,
                     "the Inkling tower runs simdgroup-matrix GEMMs; this "
                     + "GPU has none, so InklingChat.media should be nil")
        func f32(_ name: String) -> MTLBuffer {
            context.makeF32(Dense.floats(g.tensor(name)))
        }
        func layer(_ il: Int) -> Layer {
            func t(_ s: String) -> GGUFTensor {
                g.tensor("v.blk.\(il).\(s).weight")
            }
            func b(_ s: String) -> MTLBuffer { f32("v.blk.\(il).\(s)") }
            return Layer(ln1w: b("ln1.weight"), ln1b: b("ln1.bias"),
                         qB: b("attn_q.bias"), kB: b("attn_k.bias"),
                         vB: b("attn_v.bias"), outB: b("attn_out.bias"),
                         ls1: b("ls1.weight"),
                         ln2w: b("ln2.weight"), ln2b: b("ln2.bias"),
                         upB: b("ffn_up.bias"), downB: b("ffn_down.bias"),
                         ls2: b("ls2.weight"),
                         q: t("attn_q"), k: t("attn_k"), v: t("attn_v"),
                         out: t("attn_out"), up: t("ffn_up"),
                         down: t("ffn_down"))
        }
        let k = (c.patchDim + 31) / 32 * 32
        let raw = Dense.floats(g.tensor("v.patch_embd.weight"))
        var padded = [Float](repeating: 0, count: c.embd * k)
        for o in 0..<c.embd {
            for i in 0..<c.patchDim {
                padded[o * k + i] = raw[o * c.patchDim + i]
            }
        }
        let w = context.makeF32(padded)
        var first = Dense.floats(g.tensor("v.class_embd"))
        let at = Dense.floats(g.tensor("v.class_position_embd.weight"))
        for i in 0..<first.count { first[i] += at[i] }
        let one = context.makeF32(1)
        cfg = c
        gguf = g
        ctx = context
        blocks = (0..<c.layers).map { il in layer(il) }
        patchK = k
        patchW = w
        patchT = GGUFTensor(name: "v.patch_embd.weight", dims: [k, c.embd],
                            type: .f32, base: w.contents(),
                            byteCount: w.length)
        posEmbd = Dense.floats(g.tensor("v.position_embd.weight"))
        cls = first
        preW = f32("v.pre_ln.weight")
        preB = f32("v.pre_ln.bias")
        mm1 = g.tensor("mm.1.weight")
        mm2 = g.tensor("mm.2.weight")
        bRows = one
        bX = one
        bNorm = one
        bQ = one
        bK = one
        bV = one
        bQkv = one
        bCtx = one
        bTmp = one
        bFF = one
        bOut = one
        precondition(mm1.dims[0] == c.embd * c.merge * c.merge
                     && mm2.dims[0] == mm1.dims[1],
                     "the merge feeds mm.1 \(c.embd * c.merge * c.merge) "
                     + "values, and mm.1 is \(mm1.dims), mm.2 \(mm2.dims)")
    }

    private func off(_ t: GGUFTensor) -> WeightRef {
        ctx.window(UInt64(t.base - gguf.map))
    }

    private func ensure(_ n: Int) {
        if n > capacity {
            let c = cfg
            let e = c.embd
            capacity = n
            bRows = ctx.makeF32(n * patchK)
            bX = ctx.makeF32(n * e)
            bNorm = ctx.makeF32(n * e)
            bQ = ctx.makeF32(n * e)
            bK = ctx.makeF32(n * e)
            bV = ctx.makeF32(n * e)
            bQkv = ctx.makeF32(n * 3 * e)
            bCtx = ctx.makeF32(n * e)
            bTmp = ctx.makeF32(n * e)
            bFF = ctx.makeF32(n * max(c.ff, mm1.dims[1]))
            bOut = ctx.makeF32((n / (c.merge * c.merge) + 1) * c.projDim)
        }
    }

    private func prepare(w: Int, h: Int) -> Tables {
        if tables?.w != w || tables?.h != h {
            let c = cfg
            let e = c.embd
            let pairs = c.headDim / 2
            let order = QwenViT.mergeOrderTable(h: h, w: w, merge: c.merge)
            let pos = InklingViT.positions(posEmbd, embd: e, side: c.side,
                                           gridW: w, gridH: h)
            let r = InklingViT.rope(gridW: w, gridH: h, headDim: c.headDim,
                                    theta: c.theta)
            let slots = [-1] + order
            var bias = [Float](repeating: 0, count: slots.count * e)
            var cosT = [Float](repeating: 0, count: slots.count * pairs)
            var sinT = cosT
            for (s, src) in slots.enumerated() {
                for i in 0..<e {
                    bias[s * e + i] = src < 0 ? cls[i] : pos[src * e + i]
                }
                for j in 0..<pairs {
                    cosT[s * pairs + j] = r.cos[(src + 1) * pairs + j]
                    sinT[s * pairs + j] = r.sin[(src + 1) * pairs + j]
                }
            }
            tables = Tables(w: w, h: h, order: order,
                            posBias: ctx.makeF32(bias),
                            ropeCos: ctx.makeF32(cosT),
                            ropeSin: ctx.makeF32(sinT))
        }
        return tables!
    }

    public func forward(_ p: InklingPixels,
                        stop: () -> Bool = { Task.isCancelled })
        throws -> [Float] {
        let t = try run(p, layers: cfg.layers, stop: stop)
        let tokens = t.order.count / (cfg.merge * cfg.merge)
        try pass { f in project(f, tokens) }
        return Array(bOut.f32(tokens * cfg.projDim))
    }

    public func state(_ p: InklingPixels, layers k: Int) throws -> [Float] {
        let t = try run(p, layers: k, stop: { false })
        let e = cfg.embd
        let x = bX.f32((t.order.count + 1) * e)
        var out = [Float](repeating: 0, count: x.count)
        for (s, src) in ([-1] + t.order).enumerated() {
            for i in 0..<e { out[(src + 1) * e + i] = x[s * e + i] }
        }
        return out
    }

    private func run(_ p: InklingPixels, layers k: Int,
                     stop: () -> Bool) throws -> Tables {
        precondition(p.width % cfg.align == 0 && p.height % cfg.align == 0,
                     "\(p.width)x\(p.height) is not aligned")
        let t = prepare(w: p.width / cfg.patch, h: p.height / cfg.patch)
        let n = t.order.count + 1
        ensure(n)
        stage(p, t)
        try pass { f in embed(f, t) }
        try GPUGate.shared.layers(
            "inkling vit", what: "the vision tower", count: k,
            state: bX, floats: n * cfg.embd, stop: stop) { il in
            encoded { f in block(f, blocks[il], n, t) }
        }
        return t
    }

    private func stage(_ p: InklingPixels, _ t: Tables) {
        let c = cfg
        let rows = InklingViT.patchRows(p.pixels, patch: c.patch,
                                        gridW: t.w, gridH: t.h)
        let dst = bRows.f32(t.order.count * patchK)
        for (s, src) in t.order.enumerated() {
            for i in 0..<patchK {
                dst[s * patchK + i] = i < c.patchDim
                    ? rows[src * c.patchDim + i] : 0
            }
        }
    }

    private func encoded(_ body: (MetalEnc) -> Void) -> MTLCommandBuffer {
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        body(MetalEnc(ctx: ctx, e: enc))
        enc.endEncoding()
        return cb
    }

    private func pass(_ body: (MetalEnc) -> Void) throws {
        if !GPUGate.shared.run("inkling vit", { encoded(body) }) {
            throw GPUFault(description: "the vision tower did not run")
        }
    }

    private func embed(_ f: MetalEnc, _ t: Tables) {
        let e = cfg.embd
        let n = t.order.count
        memset(bX.contents(), 0, e * MemoryLayout<Float>.stride)
        f.gemm(patchT, X: bRows, out: bX,
               off: WeightRef(buf: patchW, local: 0), N: n,
               at: MetalEnc.GemmAt(x: 0, out: e * 4), exact: true)
        f.add(x: bX, y: t.posBias, n: (n + 1) * e)
        f.layerNorm(x: bX, w: preW, b: preB, y: bX, n: e, rows: n + 1,
                    eps: cfg.eps)
    }

    private func block(_ f: MetalEnc, _ l: Layer, _ n: Int, _ t: Tables) {
        let e = cfg.embd
        let hd = cfg.headDim
        f.layerNorm(x: bX, w: l.ln1w, b: l.ln1b, y: bNorm, n: e, rows: n,
                    eps: cfg.eps)
        f.gemm(l.q, X: bNorm, out: bQ, off: off(l.q), N: n)
        f.gemm(l.k, X: bNorm, out: bK, off: off(l.k), N: n)
        f.gemm(l.v, X: bNorm, out: bV, off: off(l.v), N: n)
        f.adjacentRope(q: bQ, k: bK, v: bV, qBias: l.qB, kBias: l.kB,
                       vBias: l.vB, cos: t.ropeCos, sin: t.ropeSin,
                       qkv: bQkv, embd: e, headDim: hd, nHead: cfg.heads,
                       N: n)
        f.visionAttn(qkv: bQkv, out: bCtx, n: n, embd: e, hd: hd,
                     nHead: cfg.heads, scale: 1 / Float(hd).squareRoot())
        f.gemm(l.out, X: bCtx, out: bTmp, off: off(l.out), N: n)
        f.addScaledRows(x: bX, y: bTmp, bias: l.outB, scale: l.ls1, m: e,
                        rows: n)
        f.layerNorm(x: bX, w: l.ln2w, b: l.ln2b, y: bNorm, n: e, rows: n,
                    eps: cfg.eps)
        f.gemm(l.up, X: bNorm, out: bFF, off: off(l.up), N: n)
        f.addBiasRows(x: bFF, bias: l.upB, m: cfg.ff, rows: n)
        f.geluErf(x: bFF, n: n * cfg.ff)
        f.gemm(l.down, X: bFF, out: bTmp, off: off(l.down), N: n)
        f.addScaledRows(x: bX, y: bTmp, bias: l.downB, scale: l.ls2, m: e,
                        rows: n)
    }

    private func project(_ f: MetalEnc, _ tokens: Int) {
        f.gemm(mm1, X: bX, out: bFF, off: off(mm1), N: tokens,
               at: MetalEnc.GemmAt(x: cfg.embd * 4, out: 0))
        f.geluErf(x: bFF, n: tokens * mm1.dims[1])
        f.gemm(mm2, X: bFF, out: bOut, off: off(mm2), N: tokens)
    }
}
