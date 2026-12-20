import Foundation
import Metal

package final class InklingMetalViT {
    package let cfg: InklingViTConfig
    private let gguf: GGUF
    private let ctx: MetalContext

    private struct Layer {
        let q, k, v: GGUFTensor
        let qB, kB, vB: MTLBuffer
        let rest: TowerLayer
    }

    private enum List {
        static let embed = 0
        static let layers = 1
        static let projection = 2
    }

    private let blocks: [Layer]
    private let patchK: Int
    private let patchW: MTLBuffer
    private let patchT: GGUFTensor
    private let posEmbd: [Float]
    private let cls: [Float]
    private let preW, preB: MTLBuffer
    private let mm1, mm2: GGUFTensor
    private var bufs: TowerBufs
    private var tower: Tower?

    package convenience init(path: String) throws {
        let g = try GGUF(path: path)
        try self.init(g, ctx: try MetalContext(g))
    }

    init(_ g: GGUF, ctx context: MetalContext) throws {
        let c = try InklingViTConfig(g)
        precondition(context.matrixUnits,
                     "the Inkling tower runs simdgroup-matrix GEMMs; this "
                     + "GPU has none, so InklingChat.media should be nil")
        try context.prewarm(KernelFamily.vit)
        func floats(_ name: String) throws -> [Float] {
            try g.floats(g.tensor(name))
        }
        func f32(_ name: String) throws -> MTLBuffer {
            context.makeF32(try floats(name))
        }
        func layer(_ il: Int) throws -> Layer {
            func t(_ s: String) throws -> GGUFTensor {
                try g.tensor("v.blk.\(il).\(s).weight")
            }
            func b(_ s: String) throws -> MTLBuffer {
                try f32("v.blk.\(il).\(s)")
            }
            return try Layer(
                q: t("attn_q"), k: t("attn_k"), v: t("attn_v"),
                qB: b("attn_q.bias"), kB: b("attn_k.bias"),
                vB: b("attn_v.bias"),
                rest: TowerLayer(
                    ln1w: b("ln1.weight"), ln1b: b("ln1.bias"),
                    outB: b("attn_out.bias"),
                    ln2w: b("ln2.weight"), ln2b: b("ln2.bias"),
                    upB: b("ffn_up.bias"), downB: b("ffn_down.bias"),
                    out: .file(t("attn_out")), up: .file(t("ffn_up")),
                    down: .file(t("ffn_down")),
                    scale1: b("ls1.weight"), scale2: b("ls2.weight")))
        }
        let k = (c.patchDim + 31) / 32 * 32
        let raw = try floats("v.patch_embd.weight")
        var padded = [Float](repeating: 0, count: c.embd * k)
        for o in 0..<c.embd {
            for i in 0..<c.patchDim {
                padded[o * k + i] = raw[o * c.patchDim + i]
            }
        }
        let w = context.makeF32(padded)
        var first = try floats("v.class_embd")
        let at = try floats("v.class_position_embd.weight")
        for i in 0..<first.count { first[i] += at[i] }
        cfg = c
        gguf = g
        ctx = context
        blocks = try (0..<c.layers).map { il in try layer(il) }
        patchK = k
        patchW = w
        patchT = GGUFTensor(name: "v.patch_embd.weight", dims: [k, c.embd],
                            type: .f32, base: w.contents(),
                            byteCount: w.length)
        posEmbd = try floats("v.position_embd.weight")
        cls = first
        preW = try f32("v.pre_ln.weight")
        preB = try f32("v.pre_ln.bias")
        mm1 = try g.tensor("mm.1.weight")
        mm2 = try g.tensor("mm.2.weight")
        bufs = TowerBufs(context, capacity: 0, embd: c.embd, row: k,
                         ff: c.ff, out: 0, more: 3)
        let fed = c.embd * c.merge * c.merge
        if mm1.dims[0] != fed || mm2.dims[0] != mm1.dims[1] {
            throw GGUFErr.parse("the merge feeds mm.1 of \(g.file) \(fed) "
                + "values, and mm.1 is \(mm1.dims), mm.2 \(mm2.dims)")
        }
    }

    private func ensure(_ n: Int) {
        if n > bufs.capacity {
            let c = cfg
            bufs = TowerBufs(
                ctx, capacity: n, embd: c.embd, row: patchK,
                ff: max(c.ff, mm1.dims[1]),
                out: (n / (c.merge * c.merge) + 1) * c.projDim, more: 3)
        }
    }

    private func prepare(w: Int, h: Int) -> Tower {
        if tower?.tables.w != w || tower?.tables.h != h {
            let c = cfg
            let e = c.embd
            let pairs = c.headDim / 2
            let order = TowerGrid.mergeOrderTable(h: h, w: w, merge: c.merge)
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
            ensure(slots.count)
            tower = graph(TowerTables(h: h, w: w, order: order,
                                      posBias: ctx.makeF32(bias),
                                      ropeCos: ctx.makeF32(cosT),
                                      ropeSin: ctx.makeF32(sinT)),
                          layers: c.layers)
        }
        return tower!
    }

    package func forward(_ p: InklingPixels,
                        stop: () -> Bool = { Task.isCancelled })
        throws -> [Float] {
        let t = prepare(p)
        try run(p, t, stop: stop)
        try t.run(List.projection)
        let tokens = t.tables.order.count / (cfg.merge * cfg.merge)
        return Array(bufs.out.f32(tokens * cfg.projDim))
    }

    package func state(_ p: InklingPixels, layers k: Int) throws -> [Float] {
        let t = graph(prepare(p).tables, layers: k)
        try run(p, t, stop: { false })
        let e = cfg.embd
        let x = t.state.f32(t.rows * e)
        var out = [Float](repeating: 0, count: x.count)
        for (s, src) in ([-1] + t.tables.order).enumerated() {
            for i in 0..<e { out[(src + 1) * e + i] = x[s * e + i] }
        }
        return out
    }

    private func prepare(_ p: InklingPixels) -> Tower {
        precondition(p.width % cfg.align == 0 && p.height % cfg.align == 0,
                     "\(p.width)x\(p.height) is not aligned")
        return prepare(w: p.width / cfg.patch, h: p.height / cfg.patch)
    }

    private func run(_ p: InklingPixels, _ t: Tower,
                     stop: () -> Bool) throws {
        stage(p, t.tables)
        memset(t.state.contents(), 0, cfg.embd * 4)
        try t.run(List.embed)
        try t.run(List.layers, stop: stop)
    }

    private func stage(_ p: InklingPixels, _ t: TowerTables) {
        let c = cfg
        let rows = InklingViT.patchRows(p.pixels, patch: c.patch,
                                        gridW: t.w, gridH: t.h)
        let dst = bufs.rows.f32(t.order.count * patchK)
        for (s, src) in t.order.enumerated() {
            for i in 0..<patchK {
                dst[s * patchK + i] = i < c.patchDim
                    ? rows[src * c.patchDim + i] : 0
            }
        }
    }

    private func graph(_ t: TowerTables, layers k: Int) -> Tower {
        var b = TowerBuilder(ctx, TowerShape(
            rows: t.order.count + 1, embd: cfg.embd, heads: cfg.heads,
            headDim: cfg.headDim, ff: cfg.ff, eps: cfg.eps,
            curve: .geluErf), t, bufs)
        embed(&b)
        for l in blocks.prefix(k) {
            b.enter(l.rest)
            keys(&b, l)
            b.leave(l.rest)
        }
        b.close()
        project(&b)
        return b.tower("inkling vit")
    }

    private func embed(_ b: inout TowerBuilder) {
        let e = cfg.embd
        let n = b.t.order.count
        b.part()
        b.g.gemm(b.w.weight(patchT, ref: WeightRef(buf: patchW, local: 0)),
                 x: b.at(bufs.rows, n * patchK),
                 out: b.at(bufs.x, n * e, skip: e), n: .k(n), exact: true)
        b.add(bufs.x, b.t.posBias)
        b.norm(bufs.x, preW, preB, to: bufs.x)
        b.close()
    }

    private func keys(_ b: inout TowerBuilder, _ l: Layer) {
        let n = b.s.rows, e = cfg.embd
        for (weight, to) in zip([l.q, l.k, l.v], bufs.more) {
            b.product(.file(weight), bufs.norm, to, rows: n)
        }
        let apart = bufs.more.map { buf in b.at(buf, n * e) }
        let fixed = [l.qB, l.kB, l.vB, b.t.ropeCos, b.t.ropeSin]
            .map { buf in b.w.whole(buf) }
        b.g.kernel(.vitRopeAdjacent,
                   apart + fixed + [b.at(bufs.qkv, 3 * n * e)],
                   [.k(e), .k(cfg.headDim), .k(cfg.heads), .k(n)],
                   grid: .k(n * cfg.heads * (cfg.headDim / 2)))
    }

    private func project(_ b: inout TowerBuilder) {
        let tokens = b.t.order.count / (cfg.merge * cfg.merge)
        b.part()
        b.product(.file(mm1), bufs.x, bufs.ff, rows: tokens, skip: cfg.embd)
        b.curve(bufs.ff, tokens * mm1.dims[1])
        b.product(.file(mm2), bufs.ff, bufs.out, rows: tokens)
        b.close()
    }
}
