import Foundation
import Metal

package final class MuseMetalViT {
    package let cfg: MuseViTConfig
    private let gguf: GGUF
    let ctx: MetalContext

    private struct Layer {
        let keys: [TowerWeight]
        let biases: [MTLBuffer]
        let rest: TowerLayer
    }

    private enum List {
        static let embed = 0
        static let layers = 1
        static let head = 2
    }

    private struct Grid {
        let frames: Int
        let spans: [Range<Int>]
        let cells: MTLBuffer
    }

    private let blocks: [Layer]
    private let patches: [HalfMatrix]
    private let posEmbd: [Float]
    private let preW, preB, postW, postB: MTLBuffer
    private let mm: [GGUFTensor]
    private var bufs: TowerBufs
    private var grid: Grid?
    private var tower: Tower?

    package private(set) var halfBytes = 0

    package convenience init(path: String) throws {
        let g = try GGUF(path: path)
        try self.init(g, ctx: try MetalContext(g))
    }

    init(_ g: GGUF, ctx context: MetalContext) throws {
        let c = try MuseViTConfig(g)
        try context.prewarm(KernelFamily.vit)
        var decoded = 0
        func f32(_ name: String) throws -> MTLBuffer {
            context.makeF32(try g.floats(g.tensor(name)))
        }
        func half(_ name: String) throws -> HalfMatrix {
            let t = try g.typed(g.tensor(name), Dense.cpuTypes)
            let rows = t.dims[t.dims.count - 1]
            decoded += t.count * 2
            return HalfMatrix(
                buf: HalfMatrix.halves(context.device, Dense.floats(t)),
                k: t.count / rows, m: rows)
        }
        func weight(_ name: String) throws -> TowerWeight {
            let t = try g.typed(g.tensor(name), Dense.cpuTypes)
            return MetalEnc.kernelPrefix[t.type] == nil
                ? .half(try half(name)) : .file(t)
        }
        func layer(_ il: Int) throws -> Layer {
            let at = "v.blk.\(il)."
            return try Layer(
                keys: ["attn_q", "attn_k", "attn_v"].map { name in
                    try weight(at + name + ".weight")
                },
                biases: ["attn_q", "attn_k", "attn_v"].map { name in
                    try f32(at + name + ".bias")
                },
                rest: TowerLayer(
                    at, f32,
                    out: weight(at + "attn_out.weight"),
                    up: weight(at + "ffn_up.weight"),
                    down: weight(at + "ffn_down.weight")))
        }
        cfg = c
        gguf = g
        ctx = context
        blocks = try (0 ..< c.layers).map { il in try layer(il) }
        patches = try ["v.patch_embd.weight", "v.patch_embd.weight.1"]
            .map { name in try half(name) }
        posEmbd = try g.floats(g.tensor("v.position_embd.weight"))
        preW = try f32("v.pre_ln.weight")
        preB = try f32("v.pre_ln.bias")
        postW = try f32("v.post_ln.weight")
        postB = try f32("v.post_ln.bias")
        mm = try ["mm.0.weight", "mm.1.weight", "mm.2.weight"].map { name in
            try g.typed(g.tensor(name), Dense.types)
        }
        bufs = MuseMetalViT.scratch(context, c, patches[0].k, 0)
        halfBytes = decoded
        var fed = c.embd * c.merge * c.merge
        for t in mm {
            if t.dims[0] != fed {
                throw GGUFErr.parse("the tower feeds \(t.name) of \(g.file) "
                    + "\(fed) values, and the tensor is \(t.dims)")
            }
            fed = t.dims[1]
        }
    }

    private static func scratch(_ ctx: MetalContext, _ c: MuseViTConfig,
                                _ row: Int, _ n: Int) -> TowerBufs {
        TowerBufs(ctx, capacity: n, embd: c.embd, row: 2 * row, ff: c.ff,
                  out: n / (c.merge * c.merge) * c.projDim, more: 3)
    }

    static func cells(gridW w: Int, gridH h: Int, by f: Int, merge m: Int,
                      order: [Int]) -> [UInt32] {
        var place = [Int](repeating: 0, count: order.count)
        for (s, src) in order.enumerated() { place[src] = s }
        let wide = w / f
        var out: [UInt32] = []
        for src in TowerGrid.mergeOrderTable(h: h / f, w: wide, merge: m) {
            for dy in 0 ..< f {
                for dx in 0 ..< f {
                    let patch = (src / wide * f + dy) * w + src % wide * f + dx
                    out.append(UInt32(place[patch]))
                }
            }
        }
        return out
    }

    private func prepare(w: Int, h: Int, frames: Int, layers: Int) -> Tower {
        let marks = tower?.lists[List.layers].graph.marks.count
        let same = tower?.tables.w == w && tower?.tables.h == h
            && grid?.frames == frames && marks == layers + 1
        if !same {
            let c = cfg, e = c.embd
            let win = MuseViT.windows(gridW: w, gridH: h, side: c.side)
            let pos = TowerCPU.gathered(
                TowerCPU.interpolated(posEmbd, embd: e, side: c.side,
                                      gridW: w, gridH: h),
                win.order, embd: e)
            let r = TowerCPU.turns(xs: win.order.map { s in s % w + 1 },
                                   ys: win.order.map { s in s / w + 1 },
                                   headDim: c.headDim, theta: c.theta)
            let from = MuseMetalViT.cells(
                gridW: w, gridH: h, by: frames == 2 ? c.pool : 1,
                merge: c.merge, order: win.order)
            let table = ctx.makeU32(from.count)
            let slots = table.u32(from.count)
            for (i, row) in from.enumerated() { slots[i] = row }
            if w * h > bufs.capacity {
                bufs = MuseMetalViT.scratch(ctx, c, patches[0].k, w * h)
            }
            let made = Grid(frames: frames, spans: win.spans, cells: table)
            grid = made
            tower = graph(TowerTables(h: h, w: w, order: win.order,
                                      posBias: ctx.makeF32(pos),
                                      ropeCos: ctx.makeF32(r.cos),
                                      ropeSin: ctx.makeF32(r.sin)),
                          made, layers: layers)
        }
        return tower!
    }

    package func forward(_ p: MusePixels,
                        stop: () -> Bool = { Task.isCancelled })
        throws -> [Float] {
        let t = try embedded(p, layers: cfg.layers, stop: stop)
        try t.run(List.head)
        return Array(bufs.out.f32(MuseMetalViT.rows(p, cfg) * cfg.projDim))
    }

    package func state(_ p: MusePixels, layers k: Int) throws -> [Float] {
        let t = try embedded(p, layers: k, stop: { false })
        let e = cfg.embd
        return TowerCPU.scattered(Array(t.state.f32(t.rows * e)),
                                  t.tables.order, embd: e)
    }

    private static func step(_ p: MusePixels, _ c: MuseViTConfig) -> Int {
        c.cell * (p.frames == 2 ? c.pool : 1)
    }

    package static func rows(_ p: MusePixels, _ c: MuseViTConfig) -> Int {
        let side = step(p, c)
        return (p.width / side) * (p.height / side)
    }

    private func embedded(_ p: MusePixels, layers: Int,
                          stop: () -> Bool) throws -> Tower {
        let step = MuseMetalViT.step(p, cfg)
        precondition(p.width % step == 0 && p.height % step == 0
                     && p.frames >= 1 && p.frames <= 2,
                     "\(p.width)x\(p.height) with \(p.frames) frames is "
                     + "not aligned to \(step)")
        let t = prepare(w: p.width / cfg.patch, h: p.height / cfg.patch,
                        frames: p.frames, layers: layers)
        stage(p, t.tables)
        try t.run(List.embed)
        try t.run(List.layers, stop: stop)
        return t
    }

    private func stage(_ p: MusePixels, _ t: TowerTables) {
        let k = patches[0].k, n = t.order.count
        let one = p.pixels.count / p.frames
        let dst = bufs.rows.f32(p.frames * n * k)
        for frame in 0 ..< p.frames {
            let rows = TowerCPU.patchRows(
                Array(p.pixels[(frame * one) ..< ((frame + 1) * one)]),
                patch: cfg.patch, gridW: t.w, gridH: t.h)
            for (s, src) in t.order.enumerated() {
                for i in 0 ..< k {
                    dst[(frame * n + s) * k + i] = rows[src * k + i]
                }
            }
        }
    }

    private func graph(_ t: TowerTables, _ grid: Grid,
                       layers k: Int) -> Tower {
        var b = TowerBuilder(ctx, TowerShape(
            rows: t.order.count, embd: cfg.embd, heads: cfg.heads,
            headDim: cfg.headDim, ff: cfg.ff, eps: cfg.eps,
            curve: .geluErf), t, bufs)
        embed(&b, second: grid.frames == 2 ? t.order.count * patches[0].k : 0)
        for (il, l) in blocks.prefix(k).enumerated() {
            let whole = (il + 1) % cfg.sparse == 0 || il == cfg.layers - 1
            b.enter(l.rest)
            b.turned(l.keys, l.biases)
            b.leave(l.rest, spans: whole ? nil : grid.spans)
        }
        b.close()
        project(&b, grid)
        return b.tower("muse vit")
    }

    private func embed(_ b: inout TowerBuilder, second skip: Int) {
        let n = b.s.rows
        b.part()
        b.product(.half(patches[0]), bufs.rows, bufs.x, rows: n)
        b.product(.half(patches[1]), bufs.rows, bufs.tmp, rows: n, skip: skip)
        b.add(bufs.x, bufs.tmp)
        b.add(bufs.x, b.t.posBias)
        b.norm(bufs.x, preW, preB, to: bufs.x)
        b.close()
    }

    private func project(_ b: inout TowerBuilder, _ grid: Grid) {
        let side = cfg.merge * cfg.merge
        let per = grid.frames == 2 ? cfg.pool * cfg.pool : 1
        let tokens = b.s.rows / (side * per)
        let wide = cfg.embd * side
        b.part()
        b.norm(bufs.x, postW, postB, to: bufs.norm)
        b.g.kernel(.vitCells,
                   [b.at(bufs.norm, b.s.rows * cfg.embd),
                    b.w.whole(grid.cells), b.at(bufs.ctx, tokens * wide)],
                   [.k(cfg.embd), .k(per), .k(side), .k(tokens * wide)],
                   grid: .k(tokens * wide))
        b.product(.file(mm[0]), bufs.ctx, bufs.tmp, rows: tokens)
        b.curve(bufs.tmp, tokens * mm[0].dims[1])
        b.product(.file(mm[1]), bufs.tmp, bufs.norm, rows: tokens)
        b.curve(bufs.norm, tokens * mm[1].dims[1])
        b.product(.file(mm[2]), bufs.norm, bufs.out, rows: tokens)
        b.close()
    }
}
