import Testing
@testable import LLM

private final class ShortKeep: Steps, @unchecked Sendable {
    var pos = 0
    var sampler: Sampler?
    var spool = Spool()
    let span = 8
    let recovery: Recovery
    let whole: Bool
    var cuts = true
    private(set) var ends: [Int] = []
    var gpuFault = false
    var draftFails = false
    var keepFaults = false
    private(set) var reheads = 0
    private(set) var verified = 0
    private(set) var stopped = false

    init(whole: Bool, recovery: Recovery = .marksWhenHot) {
        self.whole = whole
        self.recovery = recovery
    }

    func reset() { pos = 0 }
    func mark() -> Int { pos }
    func back(_ slot: Int) { pos = slot }
    func requestStop() { stopped = true }
    func shouldStop() -> Bool { stopped }
    func resume() { stopped = false }
    var open = true
    func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool { open }
    func admit(_ rows: Int) -> Bool { open }

    var faultsFrom = Int.max
    var faults = 0
    var wide = 2

    func lay(_ ids: [Int32], at i: Int, most: Int,
             row: (Int, Int32) -> [Float]?) -> Int {
        let faulted = pos >= faultsFrom && faults > 0
        let count = faulted ? 0 : min(most, ids.count - i)
        if faulted { faults -= 1 }
        pos += count
        return count
    }

    private var logits: [Float] {
        [0, 1] + [Float](repeating: 0, count: wide - 2)
    }

    func read() -> [Float]? { logits }

    func draft(_ token: Int32) -> [Int32] {
        gpuFault = draftFails
        return [1, 1, 1]
    }

    func single(_ token: Int32) -> [Float]? {
        pos += 1
        return logits
    }

    func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        verified += 1
        return drafts
    }

    func picked(_ row: Int) -> Int32 { 1 }

    func keep(_ rows: Int) -> Bool {
        if whole { pos += rows }
        gpuFault = keepFaults
        return whole
    }

    func rehead() { reheads += 1 }

    func cut(to position: Int) -> Bool {
        ends.append(position)
        if cuts { pos = position }
        return cuts
    }
}

struct DrawFaultTests {

    @Test(arguments: [Recovery.marks, .marksWhenHot])
    func aFaultAfterTheAcceptEndsTheStep(recovery: Recovery) {
        let e = ShortKeep(whole: false, recovery: recovery)
        _ = e.decode(5)
        #expect(e.refusal != nil, "a step whose keep failed gave a token")
        #expect(e.stopped && e.spool.queue.isEmpty && e.pos == 0)
        #expect(e.verified == 1, "the sampler read the same rows again")
        let good = ShortKeep(whole: true, recovery: recovery)
        #expect(good.decode(5) == 1)
        #expect(good.refusal == nil && good.queued == 2 && good.pos == 4)
    }

    @Test func theDraftsOfAFaultedCallAreDropped() {
        let e = ShortKeep(whole: true)
        e.draftFails = true
        #expect(e.decode(5) == 1 && e.refusal == nil)
        #expect(e.verified == 0, "the drafts of a failed buffer were laid")
        #expect(!e.gpuFault, "the fault of a draft fails the token after it")
        #expect(e.pos == 1 && e.queued == 0)
    }

    @Test func aFaultOfTheHeadAfterTheAcceptStartsTheHeadAgain() {
        let e = ShortKeep(whole: true)
        e.keepFaults = true
        #expect(e.decode(5) == 1 && e.refusal == nil)
        #expect(e.pos == 4 && e.queued == 2, "the accepted rows were lost")
        #expect(e.reheads == 1, "nobody read the fault of the head")
        #expect(!e.gpuFault, "the fault of the head fails a later step")
    }

    @Test func aDroppedQueueCutsTheRowOfEachQueuedTokenAndOfTheHeldOne() {
        let e = ShortKeep(whole: true)
        e.dropQueued()
        #expect(e.ends.isEmpty, "a drop of no queue cut a row")
        _ = e.decode(5)
        _ = e.decode(1)
        #expect(e.pos == 4 && e.spool.queue.count == 2)
        e.dropQueued()
        #expect(e.ends == [2] && e.pos == 2)
        #expect(e.spool.queue.isEmpty && !e.spool.failed)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aQueueOverAMovedPositionOfQwenIsTornAndNotKept() throws {
        let e = try QwenMetalEngine(QwenModel(path: draftedGgufPath!))
        e.loadLookup(NgramLookup())
        let next = e.extend(DrawFaultTests.ids)
        #expect(e.verify(next, [7, 8]) != nil && e.keep(3))
        e.spool.queue = [7, 8]
        _ = e.step(9)
        #expect(e.retract(queued: 2) == .torn,
                "a queued token outlived the rows that it was drafted from")
    }

    @Test func aMaskOverATornQueueLaysNothing() {
        let e = ShortKeep(whole: true)
        _ = e.decode(5)
        e.cuts = false
        var sampler = Sampler(vocabSize: 2, config: .greedy)
        sampler.logitMask = { _ in }
        e.sampler = sampler
        let before = e.pos
        _ = e.decode(1)
        #expect(e.refusal != nil, "a token was laid over a torn state")
        #expect(e.pos == before && e.spool.queue.isEmpty)
    }

    @Test func aLaneRefusesTheStateOfATornDropUntilItGoesBack()
        async throws {
        let e = ShortKeep(whole: true)
        let lane = Lane(engine: e, tokenizer: Tape(scripts: [], vocab: [:]))
        _ = try await lane.extend([1, 2])
        try await lane.mark()
        _ = try await lane.decode(1)
        e.cuts = false
        await lane.useSampler(nil)
        let turn = try await lane.checkpoint()
        #expect(await EngineFaults.stops { try await lane.decode(1) },
                "a decode ran over a torn state")
        try await lane.rewind()
        #expect(e.pos == 2)
        #expect(try await lane.extend([3]) == 1)
        try await lane.rollback(turn)
        #expect(await EngineFaults.stops { try await lane.extend([3]) },
                "a checkpoint of a torn state came back whole")
    }

    @Test func aFaultInsideADocumentReadIsNoStopOfTheUser() async {
        let e = ShortKeep(whole: true)
        let tape = Tape(scripts: [], vocab: [:])
        let lane = Lane(engine: e, tokenizer: tape)
        let session = ChatSession(
            backend: lane, template: Tape.chatml(), system: "You are a bot.",
            vocabSize: 256, settings: ChatSettings(maxTokens: 2))
        let doc = String(repeating: "x", count: 3000)
        e.wide = 256
        e.faultsFrom = 1500
        e.faults = GPUGate.retries + 1
        for await _ in session.reply("paper.txt:\n" + doc + "\nSum it up.",
                                     stoppable: doc) {}
        let m = session.lastMetrics
        #expect(m.readFraction < 1 && m.readFraction > 0.2)
        #expect(m.readStop != "user", "a fault of the GPU reads as a Stop")
        #expect(!tape.text(lane.fed).contains("by the user"))
        #expect(await session.turnOutcome == .answered)
    }

    @Test func aStepThatTheEngineRefusesIsNoToken() async throws {
        let e = ShortKeep(whole: true)
        let lane = Lane(engine: e, tokenizer: Tape(scripts: [], vocab: [:]))
        _ = try await lane.extend([1, 2])
        e.open = false
        #expect(await EngineFaults.refuses { _ = try await lane.decode(1) },
                "a token that the engine refused came back as token 0")
        #expect(await EngineFaults.refuses {
            _ = try await lane.extend([3, 4])
        }, "a feed that the engine refused came back as laid")
        #expect(lane.fed == [1, 2] && e.pos == 2)
        e.open = true
        #expect(try await lane.extend([3]) == 1 && lane.fed == [1, 2, 3])
    }

    @Test func aCutDropsEachBookmarkAboveItAndAShiftMovesTheRest() {
        var slots = Slots<String>()
        let low = slots.put("low", at: 4)
        let high = slots.put("high", at: 9)
        slots.cut(to: 4)
        #expect(slots.get(low) == "low" && slots.get(high) == nil)
        let far = slots.put("far", at: 12)
        slots.shift(keep: 2, count: 6) { name in name + " moved" }
        #expect(slots.get(far) == "far moved" && slots.get(low) == nil)
        slots.cut(to: 5)
        #expect(slots.get(far) == nil, "a moved bookmark kept its old row")
    }

    static let ids = MetalGraphTests.ids.map { id in id % 1000 + 10 }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aBookmarkOfQwenOverACutBranchIsRefused() async throws {
        let e = try QwenMetalEngine(QwenModel(path: draftedGgufPath!))
        try await EngineFaults.stale(e, DrawFaultTests.ids)
    }

    @Test func aBookmarkFromBeforeAShiftIsRefused() async throws {
        let tape = Tape(scripts: [], vocab: [:])
        try await EngineFaults.shifted(Lane(engine: tape, tokenizer: tape),
                                       DrawFaultTests.ids)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aBookmarkOfQwenFromBeforeAShiftIsRefused() async throws {
        let e = try QwenMetalEngine(QwenModel(path: draftedGgufPath!))
        try await EngineFaults.shifted(
            Lane(engine: e, tokenizer: Tape(scripts: [], vocab: [:])),
            DrawFaultTests.ids)
    }

    @Test(.enabled(if: PrewarmTests.qwen4 != nil))
    func aBookmarkOfQwen4OverACutBranchIsRefused() async throws {
        let e = try Qwen4MetalEngine(QwenModel(path: PrewarmTests.qwen4!))
        try await EngineFaults.stale(e, DrawFaultTests.ids)
    }

    @Test(.enabled(if: MetalGraphTests.gemma != nil))
    func aBookmarkOfGemmaOverACutBranchIsRefused() async throws {
        let e = try Gemma4MetalEngine(
            Gemma4Model(path: MetalGraphTests.gemma!))
        try await EngineFaults.stale(e, DrawFaultTests.ids)
    }

    @Test(.enabled(if: inklingGgufPath != nil))
    func aBookmarkOfInklingOverACutBranchIsRefused() async throws {
        let e = try InklingMetal(path: inklingGgufPath!, capacity: 256)
        try await EngineFaults.stale(e, DrawFaultTests.ids)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func eachMissedBufferOfQwenLeavesTheStateBeforeTheCall() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine, ids = DrawFaultTests.ids
        e.loadMTP(drafts: 2)
        e.loadLookup(NgramLookup())
        let state = { e.parkHeader() }
        EngineFaults.missedLay(e, ids, cut: ids.count / 2, state: state)
        EngineFaults.missedCycle(e, ids, [], exact: false, state: state)
        EngineFaults.missedCycle(e, ids, [7, 8], exact: false, state: state)
    }

    @Test(.enabled(if: PrewarmTests.qwen4 != nil))
    func eachMissedBufferOfQwen4LeavesTheStateBeforeTheCall() throws {
        let e = try Qwen4MetalEngine(QwenModel(path: PrewarmTests.qwen4!))
        let ids = DrawFaultTests.ids
        let state = { EngineFaults.held(e) }
        EngineFaults.missedLay(e, ids, cut: ids.count / 2, state: state)
        EngineFaults.missedCycle(e, ids, [7, 8, 9], state: state)
    }

    @Test(needsGemmaMTPWeights)
    func eachMissedBufferOfGemmaLeavesTheStateBeforeTheCall() throws {
        let e = try Gemma4MetalEngine(Gemma4Model(path: gemmaMTPGgufPath!),
                                      drafts: 3)
        let ids = DrawFaultTests.ids
        let state = {
            let b = e.bookmark()
            return b.kv.mapValues { s in [Float(s.len)] }
                .merging([-1: [Float(b.pos)], -2: b.seed]) { a, _ in a }
        }
        EngineFaults.missedLay(e, ids, cut: ids.count / 2, state: state)
        EngineFaults.missedCycle(e, ids, [7, 8], state: state)
    }

    @Test(.enabled(if: inklingGgufPath != nil))
    func eachMissedBufferOfInklingLeavesTheStateBeforeTheCall() throws {
        let e = try InklingMetal(path: inklingGgufPath!, capacity: 256)
        e.loadLookup(NgramLookup(match: 8, longest: 8, shortest: 2))
        let ids = DrawFaultTests.ids
        let state = {
            let b = e.bookmark()
            return b.past.flatMap { slot in slot.flatMap { row in row } }
                + [Float(b.pos)]
        }
        EngineFaults.missedLay(e, ids, cut: ids.count / 2, state: state)
        EngineFaults.missedCycle(e, ids, [7, 8], exact: false, state: state)
    }

    @Test func aLaneRefusesAFeedAfterAFaultedDecodeUntilItGoesBack()
        async throws {
        let tape = Tape(scripts: [[65, 66, 67, 68]], vocab: [:])
        tape.faultAt = 1
        let lane = Lane(engine: tape, tokenizer: tape)
        await lane.reset()
        _ = try await lane.extend([1, 2])
        try await lane.mark()
        #expect(await EngineFaults.stops { try await lane.decode(65) })
        #expect(await EngineFaults.stops { try await lane.extend([3]) },
                "a feed ran over the state of a faulted decode")
        #expect(tape.kvIds == [1, 2])
        try await lane.rewind()
        _ = try await lane.extend([3])
        #expect(tape.kvIds == [1, 2, 3])
    }
}
