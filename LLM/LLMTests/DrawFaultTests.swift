import Testing
@testable import LLM

private final class ShortKeep: Steps, @unchecked Sendable {
    var pos = 0
    var sampler: Sampler?
    var spool = Spool()
    let span = 8
    let recovery: Recovery
    let whole: Bool
    var left = Dropped.cleared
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
    func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool { true }

    func lay(_ ids: [Int32], at i: Int, most: Int,
             row: (Int, Int32) -> [Float]?) -> Int {
        let count = min(most, ids.count - i)
        pos += count
        return count
    }

    func read() -> [Float]? { [0, 1] }
    func draft(_ token: Int32) -> [Int32] { [1, 1, 1] }

    func single(_ token: Int32) -> [Float]? {
        pos += 1
        return [0, 1]
    }

    func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        verified += 1
        return drafts
    }

    func picked(_ row: Int) -> Int32 { 1 }

    func keep(_ rows: Int) -> Bool {
        if whole { pos += rows }
        return whole
    }

    func retract(queued: Int, taken: Int) -> Dropped { left }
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

    @Test func aMaskOverATornQueueLaysNothing() {
        let e = ShortKeep(whole: true)
        _ = e.decode(5)
        e.left = .torn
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
        e.left = .torn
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
