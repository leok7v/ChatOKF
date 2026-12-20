import Foundation
import Metal
import Testing
@testable import LLM

struct Qwen4MetalEngineTests {

    static let ids: [Int32] = [760, 6511, 314, 9338, 369, 11751, 13, 561,
                               6511, 314, 14898, 369]

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aBookmarkBeforeTheFirstChunkRestores() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        let start = engine.mark()
        let first = engine.extend(Qwen4MetalEngineTests.ids)
        engine.back(start)
        let again = engine.extend(Qwen4MetalEngineTests.ids)
        #expect(engine.pos == Qwen4MetalEngineTests.ids.count)
        #expect(first == again)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aMaskOnAQueuedDraftLaysEachTokenOnce() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        engine.loadLookup(NgramLookup(longest: Qwen4Chat.drafts))
        let prompt = (0 ..< 4).flatMap { _ in Qwen4MetalEngineTests.ids }
        DraftQueue.check(engine, prompt, vocab: model.cfg.nVocab, queue: 2)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aFeedOfOneTokenAfterADecodeReadsTheLiveRecurrentSlot() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        let ids = Qwen4MetalEngineTests.ids
        let tail = Array(ids[0 ..< 3])
        _ = engine.extend(ids)
        for t in tail.dropLast() { _ = engine.single(t) }
        _ = engine.extend([tail[2]])
        let stepped = engine.read() ?? []
        engine.reset()
        _ = engine.extend(ids + tail)
        let whole = engine.read() ?? []
        let apart = zip(stepped, whole).map { a, b in abs(a - b) }.max() ?? 9
        #expect(stepped.count == model.cfg.nVocab)
        #expect(apart < 0.5, "the logits are \(apart) apart")
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aProductForEachExpertReadsAsTheGroupedTiles() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        let prompt = (0 ..< 4).flatMap { _ in Qwen4MetalEngineTests.ids }
        _ = engine.extend(prompt)
        let tiled = engine.read() ?? []
        engine.reset()
        engine.groups = false
        _ = engine.extend(prompt)
        let looped = engine.read() ?? []
        let alike = Qwen4MetalEngineTests.correlation(tiled, looped)
        print("Q4-LOOP the logits correlate at \(alike)")
        #expect(looped.count == model.cfg.nVocab)
        #expect(alike > 0.97, "the logits correlate at \(alike)")
    }

    private static func correlation(_ x: [Float], _ y: [Float]) -> Float {
        let a = x.reduce(0, +) / Float(x.count)
        let b = y.reduce(0, +) / Float(y.count)
        var xy: Float = 0
        var xx: Float = 0
        var yy: Float = 0
        for (p, q) in zip(x, y) {
            xy += (p - a) * (q - b)
            xx += (p - a) * (p - a)
            yy += (q - b) * (q - b)
        }
        return xy / (xx * yy).squareRoot()
    }

    @Test func aBlockRowOfTheDraftHeadReadsItsOwnWindowAndNoLaterRow() {
        let span = { (r: Int, stored: Int, window: Int, causal: Bool) in
            Qwen4Draft.span(row: r, rows: 8, stored: stored, window: window,
                            causal: causal)
        }
        let deep = (0 ..< 8).map { r in span(r, 8940, 2048, true) }
        let whole = (0 ..< 8).map { r in span(r, 8940, 2048, false) }
        #expect(deep == (0 ..< 8).map { r in (6893 + r) ..< (8941 + r) })
        #expect(whole == (0 ..< 8).map { r in (6893 + r) ..< 8948 })
        #expect(span(3, 100, 2048, true) == 0 ..< 104)
        #expect(span(7, 8940, 0, true) == 0 ..< 8948)
        #expect(span(0, 8940, 0, false) == 0 ..< 8948)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil),
          arguments: [true, false])
    func theKernelReadsForEachBlockRowTheKeysOfTheOracle(causal: Bool)
        throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let ctx = try MetalContext(model.gguf)
        let hd = 128, P = 8, stored = 30, N = 8, window = 16
        let pool = MetalKVPool(device: ctx.device, P: P, kvDim: hd)
        try pool.attachTemp()
        pool.appendBatch(stored + N)
        for t in 0 ..< stored + N {
            let at = (t % P) * hd * MemoryLayout<Float16>.stride
            memset(pool.kPages[t / P].contents() + at, 0, hd * 2)
            let v = (pool.vPages[t / P].contents() + at)
                .assumingMemoryBound(to: Float16.self)
            v[0] = Float16(t)
            v[1] = Float16(t * t)
        }
        pool.refreshTable()
        let q = ctx.makeF32(N * hd), out = ctx.makeF32(N * hd)
        let blocks = ctx.makeU32(2 * (N + 8))
        Qwen4MetalDraft.bound(blocks, rows: N, at: stored, causal: causal)
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        MetalEnc(ctx: ctx, e: e).attnBatch(
            qN: q, kAddr: pool.kAddr, vAddr: pool.vAddr,
            pages: pool.residentPages, gateN: q, outN: out, hd: hd, nH: 1,
            nKV: 1, kvDim: hd, P: P, scale: 1, basePos: stored, N: N,
            gated: 0, window: window, blocks: blocks)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let got = out.f32(N * hd)
        #expect(cb.error == nil)
        for r in 0 ..< N {
            let keys = Qwen4Draft.span(row: r, rows: N, stored: stored,
                                       window: window, causal: causal)
            let sum = keys.reduce(0, +)
            let squares = keys.reduce(0) { acc, t in acc + t * t }
            #expect(abs(got[r * hd] * Float(keys.count) - Float(sum)) < 0.01)
            #expect(abs(got[r * hd + 1] * Float(keys.count) - Float(squares))
                    < 1)
        }
    }

    static let split = TensorKernelTests.found(
        "Qwen4-35B-A3B-GGUF/UD-Q4_K_M/"
            + "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")

    @Test(.enabled(if: Qwen4MetalEngineTests.split != nil))
    func aFileWithNoNgramTableDoesNotLoad() {
        #expect(throws: EngineError.self) {
            _ = try QwenModel(path: Qwen4MetalEngineTests.split!)
        }
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aFaultedFeedIsTakenBack() async throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        let prompt = (0 ..< 4).flatMap { _ in Qwen4MetalEngineTests.ids }
        await EngineFaults.feed(engine, prompt, cut: 24) {
            let b = engine.bookmark()
            return EngineFaults.sums([b.state.rec, b.state.conv,
                                      [0: b.hist]])
        }
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aFaultedDecodeIsTakenBackAndTheLaneKeepsItsIds() async throws {
        let chat = try Qwen4Chat(ggufPath: TensorKernelTests.qwen4!)
        let prompt = (0 ..< 4).flatMap { _ in Qwen4MetalEngineTests.ids }
        try await EngineFaults.decode(chat.backend(), prompt, again: true)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aFaultedSettleOfAPartialAcceptIsReported() async throws {
        let engine = try Qwen4Chat(ggufPath: TensorKernelTests.qwen4!).engine
        await EngineFaults.kept(engine, Qwen4MetalEngineTests.ids)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func theRouteGivesTheUpExpertsTheirOwnTypeAndStride() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let ctx = try MetalContext(model.gguf)
        let used = 8, experts = 256, size = 256
        let logits = ctx.makeF32((0 ..< experts).map { e in Float(e) })
        let weight = ctx.makeF32(used)
        let args = ctx.device.makeBuffer(length: 3 * used * size,
                                         options: .storageModeShared)!
        let route = [0, 1 << 20, 1 << 21, 1000, 3000, 5000, experts, used,
                     2048, 512, 12, 144, 13, 176, 14, 210]
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        MetalEnc(ctx: ctx, e: e).row(.moeRoute, [logits, weight, args],
                                     route, grid: 1)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let top = UInt64(experts - 1)
        let gate = args.contents().load(as: IQArgs.self)
        let up = args.contents().advanced(by: used * size)
            .load(as: IQArgs.self)
        #expect(cb.error == nil)
        #expect(gate.woff == top * 1000 && gate.ty == 12 && gate.blk == 144)
        #expect(up.woff == (1 << 20) + top * 3000)
        #expect(up.ty == 13 && up.blk == 176)
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aChunkDrawsTheStagedFaultOneTime() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        _ = engine.extend(Qwen4MetalEngineTests.ids)
        let rate = 0.5
        var dice = SplitMix(11)
        var want: [Bool] = []
        var got: [Bool] = []
        GPUGate.shared.simulate(thermal: nil, faultRate: rate, seed: 11)
        for _ in 0 ..< 12 {
            let failed = dice.next() < rate
            if failed { _ = dice.next() }
            want.append(failed)
            got.append(engine.single(Qwen4MetalEngineTests.ids[0]) == nil)
        }
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        #expect(got == want, "a chunk drew the staged fault two times")
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aStateOfAnotherLayoutLoadsAsNoState() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model)
        _ = engine.extend(Qwen4MetalEngineTests.ids)
        let whole = engine.parkHeader()
        func position(_ header: Data) -> Int? {
            let rows = StateBytes.read(header) { r in engine.parkLoad(&r) }
            return (rows ?? nil)?.pos
        }
        let tag = 12 ..< 20
        var untagged = whole
        untagged.removeSubrange(tag)
        let fill = Data(repeating: 0xFF, count: whole.count - tag.upperBound)
        let garbage = whole.prefix(tag.upperBound) + fill
        let wide = whole.prefix(tag.upperBound)
            + Data(repeating: 0x7F, count: fill.count)
        let cuts = stride(from: tag.upperBound, to: whole.count,
                          by: max(1, whole.count / 61))
        #expect(position(whole) == Qwen4MetalEngineTests.ids.count)
        #expect(position(untagged) == nil, "a header with no tag loaded")
        #expect(position(garbage) == nil, "a header of garbage loaded")
        #expect(position(wide) == nil, "a header of wide counts loaded")
        #expect(cuts.allSatisfy { cut in position(whole.prefix(cut)) == nil },
                "a cut header loaded")
        #expect(position(whole) == Qwen4MetalEngineTests.ids.count,
                "a refused header left the engine with no whole load")
    }

    @Test func theCpuRouterBreaksATieOfSharesOnTheLogit() {
        var logits = [Float](repeating: -200, count: 8)
        logits[0] = 0
        logits[3] = -100.00001
        logits[5] = -100
        let picks = Moe.route(logits, used: 2).map { p in p.expert }
        #expect(logits[3] < logits[5])
        #expect(picks == [0, 5])
    }
}
