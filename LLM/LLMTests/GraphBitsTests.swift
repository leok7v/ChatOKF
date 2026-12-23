import Foundation
import Metal
import XCTest
@testable import LLM

enum GraphBits {

    static func vals(_ v: Val) -> [Int] { [v.b, v.a, v.v] }

    static func hash(_ g: Graph) -> UInt64 {
        var out = Bits()
        out.fold(g.ops.flatMap { op in
            [Int(op.kind.rawValue), op.group, op.kernel, op.ref, op.aux,
             op.first, op.count, op.vals, op.per, op.lanes, op.tgmem,
             op.when] + vals(op.grid) + vals(op.high) + vals(op.deep)
        })
        out.fold(g.operands.flatMap { bound in
            [bound.slot] + vals(bound.off) + vals(bound.len)
        })
        out.fold(g.vals.flatMap { v in vals(v) })
        out.fold(g.attends.flatMap { s in
            [s.headDim, s.heads, s.kvHeads, Int(s.scale.bitPattern), s.gated,
             s.window]
        })
        out.fold(g.marks)
        for group in g.forced.keys.sorted() {
            out.fold([group])
            out.fold(Array(g.forced[group]!.utf8))
        }
        return out.hash
    }

    static func hash(_ w: Wires) -> UInt64 {
        var out = Bits()
        for (t, ref) in zip(w.tensors, w.refs) {
            out.fold(Array(t.name.utf8))
            out.fold(t.dims + [Int(t.type.rawValue), t.byteCount,
                               Int(ref.local)])
        }
        out.fold(w.srqs.flatMap { s in
            [s.input.scale, s.input.lo, s.input.hi, s.output.scale,
             s.output.lo, s.output.hi]
        })
        out.fold(w.pools.flatMap { p in [p.P, p.kvDim, p.window ?? 0] })
        for t in w.tables { out.fold(Array(t.name.utf8)) }
        out.fold([w.scratch, w.fixed.count])
        return out.hash
    }

    static func hash(_ rows: [KernelRow]) -> UInt64 {
        var out = Bits()
        for row in rows {
            out.fold(Array(row.name.utf8))
            out.fold([row.id, Int(row.rule.rawValue), row.lanes, row.tgmem])
            out.fold(row.binds.flatMap { b in
                [b.index, Int(b.touch.rawValue), b.weight ? 1 : 0]
            })
            for block in row.args {
                out.fold([block.index, block.stride])
                for field in block.fields {
                    out.fold(Array(field.name.utf8))
                    out.fold([Int(field.type.rawValue), field.offset])
                }
            }
        }
        return out.hash
    }
}

final class GraphBitsTests: XCTestCase {

    private func settle(_ lists: [(String, Graph)], _ wires: Wires,
                        _ name: String, file: String) throws {
        for (key, g) in lists {
            try BitsGate.settle("\(name) \(key)", file: file,
                                GraphBits.hash(g), in: BitsGate.graphs)
        }
        try BitsGate.settle("\(name) wires", file: file,
                            GraphBits.hash(wires), in: BitsGate.graphs)
    }

    private func keyed(_ graphs: [Int: Graph]) -> [(String, Graph)] {
        graphs.keys.sorted().map { key in ("\(key)", graphs[key]!) }
    }

    private func named<Part: Hashable>(_ graphs: [Part: Graph])
        -> [(String, Graph)] {
        graphs.map { part, g in ("\(part)", g) }.sorted { a, b in
            a.0 < b.0
        }
    }

    private func model(_ name: String,
                       _ run: (String) throws -> Void) throws {
        if let path = TestWeights.find(name) {
            try run(path)
        } else {
            throw XCTSkip(TestWeights.missing(name))
        }
    }

    static let ids = DraftHeadBitsTests.ids(0, count: 40)
    static let next = DraftHeadBitsTests.ids(100, count: 8)

    func testTheKernelTableHasItsRecordedRows() throws {
        try BitsGate.settle("rows", file: "Kernels.rows",
                            GraphBits.hash(Kernels.rows),
                            in: BitsGate.graphs)
    }

    static func planted(_ ctx: MetalContext, rows: Int) -> (Graph, Wires) {
        var w = Wires(ctx: ctx, scratch: 4)
        var g = Graph()
        let held = ctx.makeF32(16 * 64)
        let t = GGUFTensor(name: "planted", dims: [16, 64], type: .f32,
                           base: UnsafeRawPointer(held.contents()),
                           byteCount: 16 * 64 * 4)
        let span = { (slot: Int, width: Int) in
            Operand(slot: slot, len: .rows(width * 4))
        }
        let shape = AttendShape(headDim: 16, heads: 4, kvHeads: 2,
                                scale: 0.25, gated: 0, window: 512)
        g.gemm(w.weight(t, ref: WeightRef(buf: held, local: 0)),
               x: span(0, 16), out: span(1, 64), n: .rows(1))
        g.open()
        g.kernel(.siluMul, [span(1, 64), span(2, 64)], [.rows(64)],
                 grid: .rows(64))
        Emit.zeroed(&g, span(3, 64), count: .rows(64))
        g.shut()
        Emit.rope(&g, x: span(1, 64), pos3: nil, one: false, rows: .rows(1),
                  headDim: 16, heads: 4, nRot: 16, base: 10000)
        g.attend(pool: 0, shape, q: span(1, 64), gate: span(2, 64),
                 out: span(3, 64))
        Emit.softcap(&g, span(3, 64), count: .rows(rows), cap: 30)
        g.copy(span(3, 64), out: span(2, 64), bytes: .rows(256))
        return (g, w)
    }

    func testAPlantedGraphHasItsRecordedListAndACountMovesIt() throws {
        try TestGPU.need()
        let ctx = try MetalKVPoolTests.context()
        let (g, w) = GraphBitsTests.planted(ctx, rows: 64)
        let moved = GraphBitsTests.planted(ctx, rows: 65).0
        XCTAssertNotEqual(GraphBits.hash(g), GraphBits.hash(moved),
                          "one count of one dispatch moves no hash")
        try settle([("list", g)], w, "planted", file: "planted")
    }

    private func qwen(_ name: String, drafts: Int) throws {
        try model(name) { path in
            let e = try QwenMetalEngine(QwenModel(path: path))
            e.loadMTP(drafts: drafts)
            _ = e.graphReport(rows: 1)
            _ = e.graphReport(rows: 64)
            try settle(keyed(e.graphs), e.wires, "qwen", file: path)
            if let head = e.mtp {
                _ = e.extend(DraftHeadBitsTests.ids(0, count: 513))
                for token in GraphBitsTests.next.prefix(2) {
                    _ = e.verify(token, [])
                    _ = e.keep(1)
                }
                _ = e.extend(Array(GraphBitsTests.ids.prefix(1)))
                try settle(named(head.graphs), head.wires, "qwen-mtp",
                           file: path)
            }
        }
    }

    func testTheGraphsOfTheBonsai4BAreTheRecordedLists() throws {
        try qwen("Ternary-Bonsai-2-4B", drafts: 2)
    }

    func testTheGraphsOfTheBonsai9BAreTheRecordedLists() throws {
        try qwen("Ternary-Bonsai-2-9B", drafts: 0)
    }

    func testTheGraphsOfTheBonsai27BAreTheRecordedLists() throws {
        try qwen("Ternary-Bonsai-2.5-27B", drafts: 0)
    }

    private func cycled<E: Steps>(_ e: E) {
        let ids = GraphBitsTests.ids, next = GraphBitsTests.next
        _ = e.extend(ids)
        _ = e.verify(next[0], [next[1], next[2]])
        _ = e.keep(3)
    }

    private func gemma(_ name: String) throws {
        try model(name) { path in
            let e = try Gemma4MetalEngine(Gemma4Model(path: path), drafts: 3)
            _ = e.graphReport()
            cycled(e)
            try settle(keyed(e.graphs), e.wires, "gemma", file: path)
            if let head = e.assist {
                _ = e.assistDraft(GraphBitsTests.next[3], count: 1)
                try settle([("step", try XCTUnwrap(head.graph))], head.wires,
                           "gemma-assist", file: path)
            }
        }
    }

    func testTheGraphsOfTheGemmaE4BAreTheRecordedLists() throws {
        try gemma("gemma-4-E4B")
    }

    func testTheGraphsOfTheGemma12BAreTheRecordedLists() throws {
        try gemma("gemma-4-12B")
    }

    func testTheGraphsOfTheGemma26BAreTheRecordedLists() throws {
        try gemma("gemma-4-26B-A4B")
    }

    func testTheGraphsOfMuseAreTheRecordedLists() throws {
        try XCTSkipIf(museGgufPath == nil, museAbsent)
        let path = try XCTUnwrap(museGgufPath)
        let e = try MuseMetalEngine(MuseModel(path: path))
        _ = e.graphReport()
        cycled(e)
        try settle(keyed(e.graphs), e.wires, "muse", file: path)
    }

    private func turns(_ e: Qwen4MetalEngine) {
        let ids = GraphBitsTests.ids, next = GraphBitsTests.next
        e.reset()
        _ = e.extend(ids, soft: [])
        _ = e.draft(next[0])
        _ = e.single(next[0])
        _ = e.extend([next[1]], soft: [])
        _ = e.extend([next[2]], soft: [])
        if e.verify(next[3], Array(ids.prefix(3))) != nil { _ = e.keep(4) }
        for rows in [2, 3, 5, 6, 7, 8] {
            _ = e.extend(Array(ids.prefix(rows)), soft: [])
        }
    }

    func testTheGraphsOfQwen4AreTheRecordedLists() throws {
        try model("Qwen4-35B-A3B") { path in
            let e = try Qwen4MetalEngine(QwenModel(path: path), ahead: 0)
            for groups in [true, false] {
                e.groups = groups
                turns(e)
            }
            e.groups = true
            e.table = false
            turns(e)
            try settle(keyed(e.graphs), e.wires, "qwen4", file: path)
            if let head = e.drafter {
                try settle(named(head.graphs), head.wires, "qwen4-dflash",
                           file: path)
            }
        }
    }

    private func passes(_ e: InklingMetal) {
        let ids = GraphBitsTests.ids, next = GraphBitsTests.next
        e.reset()
        _ = e.extend(ids)
        _ = e.extend(Array(ids.prefix(12)))
        _ = e.single(next[0])
        if e.verify(next[1], Array(ids.prefix(3))) != nil { _ = e.keep(4) }
    }

    func testTheGraphsOfInklingAreTheRecordedLists() throws {
        try model("Inkling-2-Mini") { path in
            let e = try InklingMetal(path: path, capacity: 1024)
            try e.loadHead(path: path, drafts: 3)
            for narrowed in [0, MetalEnc.narrowMax] {
                e.narrowed = narrowed
                passes(e)
            }
            for (tensors, narrows, exact) in [(false, true, false),
                                              (true, false, false),
                                              (true, true, true)] {
                e.tensors = tensors
                e.narrows = narrows
                e.exact = exact
                e.reset()
                _ = e.extend(GraphBitsTests.ids)
            }
            try settle(keyed(e.graphs), e.wires, "inkling", file: path)
            if let head = e.head {
                let lists = head.graphs.enumerated().map { i, g in
                    ("\(i)", g)
                }
                try settle(lists, head.wires, "inkling-draft", file: path)
            }
        }
    }
}
