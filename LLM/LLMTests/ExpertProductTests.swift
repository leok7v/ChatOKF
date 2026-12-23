import Foundation
import Metal
import Testing
@testable import LLM

@Suite(.gpu)
struct ExpertProductTests {

    static let types: [GGUFType] = [.q4_0, .q8_0]
    static let widths = [704, 1408, 2816]
    static let n = 2816
    static let ff = 704

    private static func blocks(_ type: GGUFType, _ count: Int,
                               seed: UInt64) -> [UInt8] {
        let size = GGUF.rowByteCount(type, 32)
        var s = seed
        var out = [UInt8](repeating: 0, count: count * size)
        out.withUnsafeMutableBufferPointer { p in
            for b in 0 ..< count {
                for i in 2 ..< size {
                    s = s &* 6364136223846793005 &+ 1442695040888963407
                    p[b * size + i] = UInt8(truncatingIfNeeded: s >> 40)
                }
                let d = Float16(0.004 + 0.0001 * Float(b % 97)).bitPattern
                p[b * size] = UInt8(truncatingIfNeeded: d)
                p[b * size + 1] = UInt8(truncatingIfNeeded: d >> 8)
            }
        }
        return out
    }

    private static func file(_ type: GGUFType, _ shapes: [[Int]]) throws
        -> (gguf: GGUF, tensors: [GGUFTensor]) {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        let names = shapes.indices.map { i in "experts.\(i).weight" }
        let w = try GGUFWriter(path: path, alignment: 32)
        w.meta("general.architecture", .string("planted"))
        for (name, dims) in zip(names, shapes) {
            w.declare(name, dims: dims, type: type)
        }
        w.finishHeader()
        for (i, name) in names.enumerated() {
            let count = shapes[i].reduce(1, *) / 32
            try blocks(type, count, seed: UInt64(i + 1)).withUnsafeBytes {
                raw in try w.append(raw, expecting: name)
            }
        }
        try w.close()
        let g = try GGUF(path: path)
        unlink(path)
        return (g, try names.map { name in try g.tensor(name) })
    }

    private static func expert(_ whole: GGUFTensor, _ k: Int, _ m: Int,
                               _ e: Int) -> GGUFTensor {
        Moe.slice(GGUFTensor(name: whole.name, dims: [k, m], type: whole.type,
                             base: whole.base, byteCount: whole.byteCount),
                  e)
    }

    private static func alike(_ got: [Float], _ want: [Float],
                              _ least: Double, _ what: String) {
        let cos = Vectors.cosine(want, got)
        #expect(cos >= least, "\(what): cosine \(cos)")
        let size = want.reduce(0) { most, v in max(most, abs(v)) }
        let apart = zip(got, want).reduce(Float(0)) { most, pair in
            max(most, abs(pair.0 - pair.1))
        }
        #expect(apart <= size * 0.02, "\(what): \(apart) apart of \(size)")
    }

    @Test(arguments: types)
    func aProductWithItsBlockInABufferMatchesTheOracle(type: GGUFType)
        throws {
        let n = ExpertProductTests.n
        let (g, whole) = try ExpertProductTests.file(type, [[n, n, 2]])
        let ctx = try MetalContext(g)
        let (ty, blk) = MetalEnc.iqArgs(type)
        for k in ExpertProductTests.widths {
            for m in ExpertProductTests.widths {
                let one = ExpertProductTests.expert(whole[0], k, m, 1)
                let x = activations(k)
                let at = ctx.ref(one), xb = ctx.makeF32(x)
                let out = ctx.makeF32(m), args = ctx.makeU32(128)
                let block = IQArgs(woff: at.local, K: UInt32(k),
                                   M: UInt32(m), ty: ty, blk: blk)
                args.contents().storeBytes(of: block, toByteOffset: 256,
                                           as: IQArgs.self)
                DraftHeadTests.run(ctx) { f in
                    f.gemvAt(one, rows: m, buf: at.buf, x: xb, xOffBytes: 0,
                             out: out, outOffBytes: 0, args: args,
                             argsOffBytes: 256)
                }
                ExpertProductTests.alike(
                    Array(out.f32(m)), matvecRows(one, x, n: 1), 0.999999,
                    "\(type) K \(k) M \(m)")
            }
        }
    }

    @Test(arguments: types)
    func aGroupedTileOfPackedExpertsMatchesTheOracle(type: GGUFType) throws {
        let n = ExpertProductTests.n
        let (g, whole) = try ExpertProductTests.file(type, [[n, n, 3]])
        let contexts = [try MetalContext(g),
                        try MetalContext(g, tensor: false)]
        for k in ExpertProductTests.widths {
            for m in ExpertProductTests.widths {
                let full = k * m <= n * ExpertProductTests.ff
                let tiles = full ? [(2, 5), (0, 32), (1, 1)]
                                 : [(2, 2), (0, 3), (1, 1)]
                let rows = tiles.reduce(0) { sum, t in sum + t.1 }
                let x = activations(rows * k)
                var want: [Float] = []
                var spans: [UInt32] = []
                for (e, count) in tiles {
                    let col = want.count / m
                    spans += [UInt32(e), UInt32(col), UInt32(count)]
                    want += matvecRows(
                        ExpertProductTests.expert(whole[0], k, m, e),
                        Array(x[col * k ..< (col + count) * k]), n: count)
                }
                for (ctx, name) in zip(contexts, ["tensor", "simdgroup"]) {
                    let out = ctx.makeF32(rows * m)
                    let table = ctx.makeU32(spans.count)
                    for i in spans.indices {
                        table.u32(spans.count)[i] = spans[i]
                    }
                    let grid = ctx.makeU32(3)
                    grid.u32(3)[0] = UInt32(tiles.count)
                    grid.u32(3)[1] = UInt32((m + 63) / 64)
                    grid.u32(3)[2] = 1
                    let first = ExpertProductTests.expert(whole[0], k, m, 0)
                    let xb = ctx.makeF32(x)
                    DraftHeadTests.run(ctx) { f in
                        f.gemmId(first, off: ctx.ref(first), X: xb, out: out,
                                 tiles: table, grid: grid, gridOffBytes: 0)
                    }
                    ExpertProductTests.alike(
                        Array(out.f32(rows * m)), want, 0.9999,
                        "\(type) K \(k) M \(m), the \(name) tile")
                }
            }
        }
    }

    private static func mixed(_ t: [GGUFTensor], _ x: [Float],
                              _ logits: [Float], rows: Int, _ s: MoeShape)
        -> [Float] {
        var out: [Float] = []
        for r in 0 ..< rows {
            let row = Array(x[r * s.width ..< (r + 1) * s.width])
            let routed = Array(logits[r * s.experts ..< (r + 1) * s.experts])
            var sum = [Float](repeating: 0, count: s.width)
            for pick in Moe.route(routed, used: s.used) {
                let gate = matvecRows(Moe.slice(t[0], pick.expert), row, n: 1)
                let up = matvecRows(Moe.slice(t[1], pick.expert), row, n: 1)
                let act = zip(gate, up).map { a, b in
                    (s.curve == .geluMul ? GemmaActivation.geluTanh.apply(a)
                                         : a / (1 + expf(-a))) * b
                }
                let down = matvecRows(Moe.slice(t[2], pick.expert), act, n: 1)
                for i in sum.indices { sum[i] += pick.weight * down[i] }
            }
            out += sum
        }
        return out
    }

    private static func slots(_ ctx: MetalContext, _ s: MoeShape,
                              rows: Int) -> (MoeSlots, [MTLBuffer]) {
        let pairs = rows * s.used
        let sizes = [rows * s.width, rows * s.experts, pairs, pairs,
                     rows * s.width, pairs * 3 * 64, pairs * s.ff,
                     pairs * s.ff, pairs * s.width,
                     max(rows * s.experts, pairs), pairs,
                     (pairs / 32 + s.experts) * 3, 6, pairs, pairs * s.width,
                     pairs * s.ff, pairs * s.ff, pairs * s.width]
        return (MoeSlots(x: 0, logits: 1, picks: 2, weights: 3, out: 4,
                         routeArgs: 5, eg: 6, eu: 7, ey: 8, seat: 9,
                         share: 10, tiles: 11, grid: 12, inv: 13, bx: 14,
                         bg: 15, bu: 16, by: 17, starts: GraphVar.count),
                sizes.map { count in ctx.makeU32(count) })
    }

    @Test(arguments: types, [3, 11])
    func aMixtureOfPackedExpertsMatchesTheOracle(type: GGUFType,
                                                 rows: Int) throws {
        for curve in [Kernel.siluMul, .geluMul] {
            try mixture(type, rows, curve)
        }
    }

    private func mixture(_ type: GGUFType, _ rows: Int,
                         _ curve: Kernel) throws {
        let s = MoeShape(experts: 5, used: 2, width: ExpertProductTests.n,
                         ff: ExpertProductTests.ff, curve: curve)
        let (g, t) = try ExpertProductTests.file(
            type, [[s.width, s.ff, s.experts], [s.width, s.ff, s.experts],
                   [s.ff, s.width, s.experts]])
        let ctx = try MetalContext(g)
        let (slots, bufs) = ExpertProductTests.slots(ctx, s, rows: rows)
        let x = activations(rows * s.width)
        let logits = Array(activations(rows * s.experts + 7).suffix(
            rows * s.experts))
        _ = x.withUnsafeBytes { raw in
            memcpy(bufs[0].contents(), raw.baseAddress!, raw.count)
        }
        _ = logits.withUnsafeBytes { raw in
            memcpy(bufs[1].contents(), raw.baseAddress!, raw.count)
        }
        let narrow = rows <= 8
        let parts = MoeParts(shape: s, gate: t[0], up: t[1], down: t[2],
                             slots: slots, rows: narrow ? .k(rows) : .rows(1),
                             count: rows)
        var graph = Graph()
        var w = Wires(ctx: ctx, scratch: bufs.count)
        #expect(Moe.grouped(parts), "no grouped tile for \(type)")
        if narrow {
            Moe.routed(&graph, &w, parts)
        } else {
            Moe.sorted(&graph, &w, parts, tiled: true)
        }
        let frame = GraphFrame(
            bufs: bufs + w.fixed, tensors: w.tensors, refs: w.refs, pools: [],
            vars: [rows] + [Int](repeating: 0,
                                 count: GraphVar.count + 2 * s.experts),
            area: ArgArea(ctx), srqs: w.srqs)
        DraftHeadTests.run(ctx) { f in
            Runner.run(graph, 0 ..< graph.ops.count, f, frame)
        }
        ExpertProductTests.alike(
            Array(bufs[4].f32(rows * s.width)),
            ExpertProductTests.mixed(t, x, logits, rows: rows, s), 0.9999,
            "\(type) over \(rows) rows")
    }
}
