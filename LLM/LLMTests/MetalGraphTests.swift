import Foundation
import Metal
import Testing
@testable import LLM

struct MetalGraphTests {

    static let ids: [Int32] = [1, 450, 2793, 310, 3444, 338, 263, 4272,
                               297, 278, 5120, 29889]

    private static func compiled(_ row: KernelRow, _ dev: MTLDevice,
                                 _ lib: MTLLibrary) throws
        -> [Int: MTLBufferBinding] {
        var seen: MTLAutoreleasedComputePipelineReflection? = nil
        let fn = try #require(lib.makeFunction(name: row.name))
        _ = try dev.makeComputePipelineState(
            function: fn, options: [.bindingInfo, .bufferTypeInfo],
            reflection: &seen)
        var out: [Int: MTLBufferBinding] = [:]
        for b in seen?.bindings ?? [] {
            if let buffer = b as? MTLBufferBinding { out[b.index] = buffer }
        }
        return out
    }

    private static func typed(_ t: MTLDataType) -> ArgType? {
        var out: ArgType? = nil
        if t == .uint {
            out = .u32
        } else if t == .float {
            out = .f32
        } else if t == .ulong {
            out = .u64
        }
        return out
    }

    private static func layout(_ row: KernelRow, _ block: KernelArgs,
                               _ b: MTLBufferBinding) -> [String] {
        var out: [String] = []
        let at = "\(row.name) arguments at \(block.index)"
        if b.bufferDataSize != block.stride {
            out.append("\(at): \(block.stride) bytes here and "
                + "\(b.bufferDataSize) in the kernel")
        }
        if let members = b.bufferStructType?.members {
            let here = block.fields.map { f in "\(f.name)@\(f.offset)" }
            let there = members.map { m in "\(m.name)@\(m.offset)" }
            if here != there {
                out.append("\(at): fields \(here) here and \(there) in "
                    + "the kernel")
            }
            for (f, m) in zip(block.fields, members)
            where typed(m.dataType) != f.type {
                out.append("\(at): the type of \(f.name)")
            }
        } else if block.fields.count != 1
                    || typed(b.bufferDataType) != block.fields[0].type {
            out.append("\(at): one scalar in the kernel")
        }
        return out
    }

    private struct RowCheck {
        var faults: [String] = []
        var proven = 0
        var declared = 0
    }

    @Test func eachKernelRowAgreesWithTheCompiledKernel() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let lib = try dev.makeDefaultLibrary(
            bundle: Bundle(for: MetalContext.self))
        let rows = Kernels.rows.filter { row in
            dev.supportsFamily(.apple7)
                || !MetalContext.needsMatrixUnits(row.name)
        }
        let found = try MetalGraphTests.checked(rows, dev, lib)
        print("KERNEL-ROWS \(rows.count) rows, \(found.proven) "
            + "reads that the compiler proves, \(found.declared) reads "
            + "that only the row declares")
        #expect(found.faults.isEmpty,
                "\(found.faults.joined(separator: "\n"))")
    }

    private static func checked(_ rows: [KernelRow], _ dev: MTLDevice,
                                _ lib: MTLLibrary) throws -> RowCheck {
        var faults: [String] = []
        var proven = 0
        var declared = 0
        for row in rows {
            let seen = try MetalGraphTests.compiled(row, dev, lib)
            var named = Set<Int>()
            for bind in row.binds {
                named.insert(bind.index)
                if let b = seen[bind.index] {
                    let fixed = b.access == .readOnly
                    if bind.touch != .read && fixed {
                        faults.append("\(row.name) binding \(bind.index) "
                            + "is written here and constant in the kernel")
                    }
                    proven += bind.touch == .read && fixed ? 1 : 0
                    declared += bind.touch == .read && !fixed ? 1 : 0
                } else {
                    faults.append("\(row.name) has no binding "
                        + "\(bind.index)")
                }
            }
            for block in row.args {
                named.insert(block.index)
                if let b = seen[block.index] {
                    faults += MetalGraphTests.layout(row, block, b)
                } else {
                    faults.append("\(row.name) has no arguments at "
                        + "\(block.index)")
                }
            }
            for index in seen.keys where !named.contains(index) {
                faults.append("\(row.name) binds \(index), which the row "
                    + "does not name")
            }
        }
        return RowCheck(faults: faults, proven: proven, declared: declared)
    }

    private static func small(_ dev: MTLDevice, slots: Int) -> GraphFrame {
        GraphFrame(bufs: (0 ..< slots).map { _ in
            dev.makeBuffer(length: 4096, options: .storageModeShared)!
        }, tensors: [], refs: [], pools: [], vars: [8, 0, 0, 0, 1],
        area: ArgArea(bytes: 4096, dev))
    }

    @Test func twoWritersOfOneRangeInAGroupAreAFault() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 3)
        let whole = { (slot: Int) in Operand(slot: slot, len: .rows(64)) }
        var g = Graph()
        g.open()
        g.kernel(.siluMul, [whole(0), whole(1)], [.rows(16)],
                 grid: .rows(16))
        g.kernel(.addInplace, [whole(0), whole(2)], [.rows(16)],
                 grid: .rows(16))
        g.shut()
        #expect(Verify.faults(g, frame).count == 1)
        var apart = Graph()
        apart.open()
        apart.kernel(.siluMul, [whole(0), whole(2)], [.rows(16)],
                     grid: .rows(16))
        apart.kernel(.addInplace, [whole(1), whole(2)], [.rows(16)],
                     grid: .rows(16))
        apart.shut()
        #expect(Verify.faults(apart, frame).isEmpty)
        var forced = Graph()
        forced.open(forced: "a test")
        forced.kernel(.siluMul, [whole(0), whole(1)], [.rows(16)],
                      grid: .rows(16))
        forced.kernel(.addInplace, [whole(0), whole(2)], [.rows(16)],
                      grid: .rows(16))
        forced.shut()
        #expect(Verify.faults(forced, frame).isEmpty)
    }

    @Test func anAttentionInsideAGroupIsAFault() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 3)
        let shape = AttendShape(headDim: 16, heads: 1, kvHeads: 1, scale: 1,
                                gated: 0, window: 0)
        let whole = { (slot: Int) in Operand(slot: slot, len: .rows(64)) }
        for (grouped, want) in [(false, 0), (true, 1)] {
            var g = Graph()
            if grouped { g.open() }
            g.attend(pool: 0, shape, q: whole(0), gate: whole(1),
                     out: whole(2))
            g.shut()
            #expect(Verify.faults(g, frame).count == want,
                    "an attention in a group: \(grouped)")
        }
    }

    @Test func anOperandPastItsBufferIsAFault() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 2)
        var g = Graph()
        g.kernel(.siluMul, [Operand(slot: 0, len: .rows(1024)),
                            Operand(slot: 1, len: .rows(64))],
                 [.rows(16)], grid: .rows(16))
        #expect(Verify.faults(g, frame).count == 1)
    }

    private static func matrix(_ buf: MTLBuffer, _ k: Int,
                               _ m: Int) -> GGUFTensor {
        GGUFTensor(name: "held", dims: [k, m], type: .f32,
                   base: UnsafeRawPointer(buf.contents()),
                   byteCount: k * m * 4)
    }

    @Test func aWeightPastItsWindowIsAFaultOfAnOperationThatIsOff() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        var frame = MetalGraphTests.small(dev, slots: 2)
        let t = MetalGraphTests.matrix(frame.bufs[0], 16, 64)
        frame.tensors = [t]
        var g = Graph()
        g.when = GraphVar.base
        g.gemm(0, x: Operand(slot: 0, len: .k(64)),
               out: Operand(slot: 1, len: .k(256)), n: .k(1))
        for (local, want) in [(0, 0), (64, 1)] {
            frame.refs = [WeightRef(buf: frame.bufs[0],
                                    local: UInt64(local))]
            #expect(Verify.faults(g, frame).count == want,
                    "a weight at byte \(local) of its window")
        }
    }

    @Test(.gpu)
    func aWeightKeepsTheClampAndTheWindowOfItsFirstUse() throws {
        let ctx = try MetalKVPoolTests.context()
        let buf = ctx.makeF32(256), other = ctx.makeF32(256)
        let t = MetalGraphTests.matrix(buf, 16, 16)
        var w = Wires(ctx: ctx, scratch: 0)
        let ref = WeightRef(buf: buf, local: 0)
        let at = w.weight(t, ref: ref)
        let side = SRQ.Side(scale: 0, lo: -1, hi: 1)
        #expect(w.weight(t) == at)
        #expect(w.holds(at, srq: SRQ.none, ref: ref))
        #expect(!w.holds(at, srq: SRQ(input: side, output: .none), ref: nil))
        #expect(!w.holds(at, srq: nil, ref: WeightRef(buf: other, local: 0)))
        #expect(!w.holds(at, srq: nil, ref: WeightRef(buf: buf, local: 64)))
    }

    @Test func aDispatchPastALimitOfTheGPUHasAFault() {
        let fault = { (threads: Int, bytes: Int) in
            MetalEnc.overrun(threads: threads, most: 512, bytes: bytes,
                             room: 32768)
        }
        #expect(fault(512, 32768) == nil)
        #expect(fault(513, 0) != nil)
        #expect(fault(32, 32784) != nil)
    }

    @Test(.gpu) func aDenseTileNamesItsWeightToTheProfile() throws {
        let ctx = try MetalKVPoolTests.context()
        let name = try #require(TensorKernels.dense(.f32))
        let k = 64, m = 64, N = 64
        let held = ctx.makeF32(k * m)
        let t = MetalGraphTests.matrix(held, k, m)
        let prof = GPUProfile(ctx: ctx)
        let f = MetalEnc(ctx: ctx, profile: prof)
        f.gemmDense(t, X: ctx.makeF32(N * k), out: ctx.makeF32(N * m),
                    off: WeightRef(buf: held, local: 0), N: N,
                    at: MetalEnc.GemmAt(), exact: false, tensor: true)
        prof.close(f.sync)
        let row = try #require(prof.rows.first)
        #expect(row.tensor == "held" && row.bytes == t.byteCount)
        #expect((row.kernel == "tensor tile")
                == (ctx.tensorPipeline(name) != nil))
    }

    @Test func twoOpsThatShareNoBytesAreReportedAsSpare() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 4)
        let whole = { (slot: Int) in Operand(slot: slot, len: .rows(64)) }
        var g = Graph()
        g.kernel(.siluMul, [whole(0), whole(1)], [.rows(16)],
                 grid: .rows(16))
        g.kernel(.addInplace, [whole(2), whole(3)], [.rows(16)],
                 grid: .rows(16))
        g.kernel(.addInplace, [whole(2), whole(0)], [.rows(16)],
                 grid: .rows(16))
        #expect(Verify.spare(g, frame).count == 1)
    }

    private static func logits(_ path: String,
                               serial: Bool) throws -> [[Float]] {
        let engine = try QwenMetalEngine(QwenModel(path: path))
        engine.serial = serial
        var out: [[Float]] = []
        _ = engine.extend(MetalGraphTests.ids)
        out.append(engine.read() ?? [])
        for t in MetalGraphTests.ids.prefix(3) {
            out.append(engine.single(t) ?? [])
        }
        _ = engine.extend(Array(MetalGraphTests.ids.prefix(1)))
        out.append(engine.read() ?? [])
        return out
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aSerialRunGivesTheBitsOfTheScheduledRun() throws {
        let path = draftedGgufPath!
        let scheduled = try MetalGraphTests.logits(path, serial: false)
        let serial = try MetalGraphTests.logits(path, serial: true)
        #expect(scheduled.count == 5
                && scheduled.allSatisfy { row in !row.isEmpty })
        #expect(scheduled == serial)
    }

    static let folded = ["Ternary-Bonsai-2-4B", "Ternary-Bonsai-2-9B"]
        .compactMap { name in TestWeights.find(name) }

    @Test(.enabled(if: !MetalGraphTests.folded.isEmpty),
          arguments: MetalGraphTests.folded)
    func theGraphOfAQwenModelHasNoFault(path: String) throws {
        let engine = try QwenMetalEngine(QwenModel(path: path))
        let one = engine.graphReport(rows: 1)
        let wide = engine.graphReport(rows: 64)
        print("GRAPH-REPORT one \(one.ops) ops, \(one.spare.count) spare; "
            + "wide \(wide.ops) ops, \(wide.spare.count) spare")
        #expect(one.ops > 0 && wide.ops > 0)
        #expect(one.faults.isEmpty, "\(one.faults.prefix(8))")
        #expect(wide.faults.isEmpty, "\(wide.faults.prefix(8))")
    }

    private static func bare(_ w: Wires, _ rows: Int) -> GraphFrame {
        GraphFrame(bufs: [], tensors: w.tensors, refs: w.refs, pools: w.pools,
                   vars: [rows, 0, 0, 0, 1], area: ArgArea(w.ctx),
                   srqs: w.srqs)
    }

    private static func oldReads(_ g: Graph, _ fr: GraphFrame,
                                 slot: Int) -> (reads: Int, old: Int) {
        var fresh = false
        var out = (reads: 0, old: 0)
        for op in g.ops {
            let met = Verify.reaches(g, op, fr).filter { r in r.slot == slot }
            if met.contains(where: { r in r.touch == .read }) {
                out.reads += 1
                out.old += fresh ? 0 : 1
                fresh = false
            }
            if met.contains(where: { r in r.touch != .read }) { fresh = true }
        }
        return out
    }

    private static func qwenParts(_ e: QwenMetalEngine,
                                  ffn: Bool) -> QwenParts {
        let state = Dictionary(uniqueKeysWithValues: (0 ..< e.cfg.nLayer)
            .map { il in (il, e.ctx.makeF32(1)) })
        return QwenParts(model: e.model, fold: FoldBuffers(e.model, e.ctx),
                         conv: state, rec: state, pools: e.stores, sums: [:],
                         outers: [:], ffn: ffn)
    }

    @Test(.enabled(if: !MetalGraphTests.folded.isEmpty),
          arguments: MetalGraphTests.folded, [true, false])
    func aSkippedFeedForwardOfQwenAddsNoRowTwice(path: String,
                                                 one: Bool) throws {
        let e = try QwenMetalEngine(QwenModel(path: path))
        for ffn in [true, false] {
            var w = Wires(ctx: e.ctx, scratch: QwenSlot.count)
            let g = QwenBuilder.build(
                MetalGraphTests.qwenParts(e, ffn: ffn),
                QwenRegime(one: one, picture: false, ringed: false,
                           head: true, embed: true), &w)
            let found = MetalGraphTests.oldReads(
                g, MetalGraphTests.bare(w, one ? 1 : 8),
                slot: QwenSlot.contrib)
            #expect(found.reads == 2 * e.cfg.nLayer)
            #expect(found.old == 0, "\(found.old) old rows, ffn \(ffn)")
        }
    }

    @Test(.enabled(if: !MetalGraphTests.folded.isEmpty),
          arguments: MetalGraphTests.folded)
    func theGroupedRotationReadsItsInputAtTheGivenByte(path: String) throws {
        let e = try QwenMetalEngine(QwenModel(path: path))
        let out = try #require(e.model.layers.compactMap { L in L.ssmOut }
            .first { t in e.model.hadamard?.transform(t)?.grouping != nil })
        var b = QwenBuilder(
            p: MetalGraphTests.qwenParts(e, ffn: true),
            regime: QwenRegime(one: true, picture: false, ringed: false,
                               head: false),
            w: Wires(ctx: e.ctx, scratch: QwenSlot.count))
        _ = b.rotated(out, x: Operand(slot: QwenSlot.o, off: .k(64),
                                      len: .k(out.dims[0] * 4)),
                      into: QwenSlot.oRot, count: .k(1))
        #expect(Verify.name(b.g, b.g.ops[0]) == "hadamard_group")
        #expect(b.g.operands[0].off.b == 64,
                "the group reads byte \(b.g.operands[0].off.b)")
    }

    @Test func anOffsetThatTheExecutorDoesNotReadIsAFault() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 2)
        for (off, want) in [(0, 0), (64, 1)] {
            var g = Graph()
            g.outer(h: Operand(slot: 0, len: .k(1024)),
                    src: Operand(slot: 1, off: .k(off), len: .k(64)), n: 16)
            #expect(Verify.faults(g, frame).count == want,
                    "an offset of \(off) bytes")
        }
    }

    @Test(.gpu)
    func aCopyMovesItsBytesAndAnEndPastTheBufferIsAFault() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let frame = MetalGraphTests.small(dev, slots: 2)
        let half = Val.k(2048), n = 512
        for i in 0 ..< 2 * n { frame.bufs[0].f32(2 * n)[i] = Float(i) }
        for (off, faults) in [(half, 0), (Val.k(2052), 1)] {
            var g = Graph()
            g.copy(Operand(slot: 0, off: half, len: half),
                   out: Operand(slot: 1, off: off, len: half), bytes: half)
            #expect(Verify.faults(g, frame).count == faults)
            if faults == 0 {
                let cb = try #require(dev.makeCommandQueue()?
                    .makeCommandBuffer())
                let e = try #require(cb.makeComputeCommandEncoder())
                let ctx = try MetalKVPoolTests.context()
                Runner.run(g, 0 ..< 1, MetalEnc(ctx: ctx, e: e), frame)
                e.endEncoding()
            }
        }
        let got = Array(frame.bufs[1].f32(2 * n))
        #expect(got == [Float](repeating: 0, count: n)
                + (n ..< 2 * n).map { i in Float(i) })
    }

    private static func numbers<S: GraphSlot>(_ kind: S.Type) -> [Int] {
        kind.allCases.map { slot in slot.rawValue }
    }

    @Test func eachSlotOfAGraphHasANumberOfItsOwnAndNoNumberIsFree() {
        let shared = MetalGraphTests.numbers(GemmaSlot.self)
        let layers = (0 ..< 2).flatMap { k in
            MetalGraphTests.numbers(Q4LayerSlot.self).map { slot in
                Q4LayerSlot.first(k) + slot
            }
        }
        let graphs = [
            ("gemma", shared + MetalGraphTests.numbers(GemmaTrunkSlot.self)),
            ("gemma-experts",
             shared + MetalGraphTests.numbers(GemmaTrunkSlot.self)
                 + MetalGraphTests.numbers(GemmaExpertSlot.self)),
            ("gemma head",
             shared + MetalGraphTests.numbers(GemmaDraftSlot.self)),
            ("gemma vision",
             shared + MetalGraphTests.numbers(GemmaVisionSlot.self)),
            ("gemma audio",
             shared + MetalGraphTests.numbers(GemmaAudioSlot.self)),
            ("qwen4", MetalGraphTests.numbers(Q4Slot.self) + layers),
            ("muse", MetalGraphTests.numbers(MuseSlot.self)),
        ]
        for (name, slots) in graphs {
            #expect(slots == Array(0 ..< slots.count), "the graph of \(name)")
        }
    }

    @Test func aTableHoldsEachBufferAtTheNumberOfItsSlot() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let made = (0 ..< 5).map { k in
            dev.makeBuffer(length: 4 * (k + 1), options: .storageModeShared)!
        }
        var table = SlotTable(Q4LayerSlot.end + 1)
        table.put(Q4LayerSlot.self, at: 1, [
            .next: made[4], .stage: made[1], .held: made[3],
            .pooled: made[2],
        ])
        table.idle([GemmaSlot.x], made[0])
        #expect(table.list.map { b in b.length } == made.map { b in b.length })
    }

    static let gemma = TestWeights.find("gemma-4-E4B")

    @Test(.enabled(if: MetalGraphTests.gemma != nil), arguments: [true, false])
    func aSkippedFeedForwardOfGemmaAddsNoRowTwice(one: Bool) throws {
        let e = try Gemma4MetalEngine(
            Gemma4Model(path: MetalGraphTests.gemma!))
        for ffn in [true, false] {
            var w = Wires(ctx: e.ctx, scratch: GemmaTrunkSlot.end)
            let spare = e.ctx.makeF32(1)
            let g = GemmaBuilder.build(
                GemmaParts(model: e.model, pools: e.stores, srqs: [:],
                           normed: spare, logits: spare, clamp: spare,
                           ffn: ffn),
                GemmaRegime(one: one, blocked: false), &w)
            let found = MetalGraphTests.oldReads(
                g, MetalGraphTests.bare(w, one ? 1 : 8),
                slot: GemmaSlot.contrib.rawValue)
            #expect(found.reads >= 2 * e.cfg.nLayer)
            #expect(found.old == 0, "\(found.old) old rows, ffn \(ffn)")
        }
    }

    private static func gemmaLogits(serial: Bool) throws -> [[Float]] {
        let engine = try Gemma4MetalEngine(
            Gemma4Model(path: MetalGraphTests.gemma!))
        engine.serial = serial
        var out: [[Float]] = []
        let ids = MetalGraphTests.ids.map { id in id % 1000 + 10 }
        _ = Feed.run(engine, ids, soft: []) { _ in nil }
        out.append(engine.read() ?? [])
        for t in ids.prefix(3) { out.append(engine.single(t) ?? []) }
        return out
    }

    @Test(.enabled(if: MetalGraphTests.gemma != nil))
    func aSerialRunOfGemmaGivesTheBitsOfTheScheduledRun() throws {
        let scheduled = try MetalGraphTests.gemmaLogits(serial: false)
        let serial = try MetalGraphTests.gemmaLogits(serial: true)
        #expect(scheduled.count == 4
                && scheduled.allSatisfy { row in !row.isEmpty })
        #expect(scheduled == serial)
    }

    @Test(.enabled(if: MetalGraphTests.gemma != nil))
    func theGraphOfAGemmaModelHasNoFault() throws {
        let engine = try Gemma4MetalEngine(
            Gemma4Model(path: MetalGraphTests.gemma!))
        let found = engine.graphReport()
        print("GRAPH-REPORT gemma \(found.ops) ops, "
            + "\(found.spare.count) spare")
        #expect(found.ops > 0)
        #expect(found.faults.isEmpty, "\(found.faults.prefix(8))")
    }

    private static func q4Logits(serial: Bool,
                                 groups: Bool) throws -> [[Float]] {
        let engine = try Qwen4MetalEngine(
            QwenModel(path: TensorKernelTests.qwen4!))
        engine.serial = serial
        engine.groups = groups
        var out: [[Float]] = []
        _ = engine.extend(Qwen4MetalEngineTests.ids, soft: [])
        out.append(engine.read() ?? [])
        for t in Qwen4MetalEngineTests.ids.prefix(2) {
            out.append(engine.single(t) ?? [])
        }
        _ = engine.verify(Qwen4MetalEngineTests.ids[0],
                          Array(Qwen4MetalEngineTests.ids[1 ..< 4]))
        out.append((0 ..< 4).map { row in Float(engine.picked(row)) })
        return out
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil),
          arguments: [true, false])
    func aSerialRunOfQwen4GivesTheBitsOfTheScheduledRun(groups: Bool)
        throws {
        let scheduled = try MetalGraphTests.q4Logits(serial: false,
                                                     groups: groups)
        let serial = try MetalGraphTests.q4Logits(serial: true,
                                                  groups: groups)
        #expect(scheduled.count == 4
                && scheduled.allSatisfy { row in !row.isEmpty })
        #expect(scheduled == serial)
    }

    static let inkling = FileManager.default.fileExists(
        atPath: InklingTests.file)

    private static func inkLogits(serial: Bool) throws -> [[Float]] {
        let engine = try InklingMetal(path: InklingTests.file, capacity: 256)
        engine.serial = serial
        var out: [[Float]] = []
        let ids = MetalGraphTests.ids.map { id in id % 1000 + 10 }
        engine.forward(tokens: ids[...])
        out.append(engine.logits())
        for t in ids.prefix(2) { out.append(engine.single(t) ?? []) }
        engine.forward(tokens: (ids + ids + ids + ids)[..<40])
        out.append(engine.logits())
        out.append(engine.single(ids[0]) ?? [])
        print("GRAPH-REPORT inkling \(engine.operations) ops at most")
        return out
    }

    @Test(.enabled(if: MetalGraphTests.inkling))
    func aSerialRunOfInklingGivesTheBitsOfTheScheduledRun() throws {
        let scheduled = try MetalGraphTests.inkLogits(serial: false)
        let serial = try MetalGraphTests.inkLogits(serial: true)
        #expect(scheduled.count == 5
                && scheduled.allSatisfy { row in !row.isEmpty })
        #expect(scheduled == serial)
    }
}
