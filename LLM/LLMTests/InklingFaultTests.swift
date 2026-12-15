import XCTest
@testable import LLM

final class InklingFaultTests: XCTestCase {

    override func tearDown() {
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
    }

    private func prompt(_ count: Int) throws -> [Int32] {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: InklingTests.file)
                && MetalContext.supported,
            "no Inkling model file, or no Metal")
        return Array(try InklingTests.copyPrompt().prefix(count))
    }

    func testAFaultedLayIsTakenBackAndTheNextLayIsThePlainLay() throws {
        let ids = try prompt(96)
        let plain = try InklingMetal(path: InklingTests.file, capacity: 256)
        _ = plain.extend(Array(ids[0..<64]))
        let want = plain.extend(Array(ids[64...]))
        let engine = try InklingMetal(path: InklingTests.file, capacity: 256)
        _ = engine.extend(Array(ids[0..<64]))
        XCTAssertGreaterThan(engine.gpuSeconds, 0,
                             "the lay reported no GPU time")
        GPUGate.shared.simulate(thermal: nil, faultRate: 1)
        let none = engine.extend(Array(ids[64...]))
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        XCTAssertEqual(none, 0)
        XCTAssertEqual(engine.pos, 64, "a faulted lay moved the position")
        XCTAssertTrue(engine.shouldStop(), "a faulted lay did not stop")
        XCTAssertEqual(engine.extend(Array(ids[64...])), want)
        XCTAssertEqual(engine.pos, ids.count)
        let apart = InklingTests.worst(plain.logits(), engine.logits())
        XCTAssertLessThan(apart, 1e-3,
                          "the lay after a fault differs by \(apart)")
    }

    func testAHeadOfAnotherModelBesideTheFileIsLeftOut() throws {
        _ = try prompt(1)
        let foreign = TestWeights.clone(
            "unsloth/Qwen4-35B-A3B-GGUF",
            "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf")
        try XCTSkipUnless(foreign != nil, "no head of another model")
        let engine = try InklingMetal(path: InklingTests.file, capacity: 256)
        XCTAssertThrowsError(
            try InklingChat.armed(engine, head: foreign!, own: true),
            "the head of another model loaded")
        XCTAssertFalse(
            try InklingChat.armed(engine, head: foreign!, own: false),
            "a head beside the file that does not load stopped the model")
        XCTAssertNil(engine.head)
    }

    func testAFaultedDecodeThrowsStoppedAndKeepsThePosition() async throws {
        let ids = try prompt(64)
        let chat = try InklingChat(ggufPath: InklingTests.file,
                                   capacity: 256)
        let backend = chat.backend()
        let next = try await backend.extend(ids)
        GPUGate.shared.simulate(thermal: nil, faultRate: 1)
        var stopped = false
        do {
            _ = try await backend.decode(next)
        } catch EngineError.stopped {
            stopped = true
        }
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        XCTAssertTrue(stopped, "a faulted decode did not throw")
        XCTAssertEqual(chat.engine.pos, ids.count,
                       "a faulted decode moved the position")
        XCTAssertTrue(backend.shouldStop())
    }

    private static func faultsFirstOnly(_ seed: UInt64,
                                        _ rate: Double) -> Bool {
        var dice = SplitMix(seed)
        let first = dice.next() < rate
        return first && (0..<8).allSatisfy { _ in dice.next() >= rate }
    }

    private func faultOnce(_ rate: Double) -> UInt64 {
        var seed: UInt64 = 1
        while !InklingFaultTests.faultsFirstOnly(seed, rate) { seed += 1 }
        return seed
    }

    private func decodedOnce(_ ids: [Int32],
                             thermal: ProcessInfo.ThermalState?) throws
        -> (engine: InklingMetal, token: Int32, failed: Bool) {
        let engine = try InklingMetal(path: InklingTests.file, capacity: 256)
        let next = engine.extend(ids)
        GPUGate.shared.simulate(thermal: thermal, faultRate: 0.5,
                                seed: faultOnce(0.5))
        let token = engine.decode(next)
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        return (engine, token, engine.refusal != nil)
    }

    private func wrapped(_ ids: [Int32]) throws
        -> (engine: InklingMetal, slot: Int) {
        let engine = try InklingMetal(path: InklingTests.file, capacity: 4096)
        _ = engine.extend(Array(ids[..<300]))
        let slot = engine.mark()
        engine.hold([slot])
        _ = engine.extend(Array(ids[300...]))
        return (engine, slot)
    }

    func testAFaultedRestoreOfAWindowIsRefusedAndTriedAgain() throws {
        _ = try prompt(1)
        let ids = (0 ..< 2000).map { i in Int32(1000 + (i * 37) % 9000) }
        let tail = Array(ids[700 ..< 740])
        let (engine, slot) = try wrapped(ids)
        engine.back(slot)
        let want = engine.extend(tail)
        let plain = engine.logits()
        engine.back(slot)
        _ = engine.extend(Array(ids[300...]))
        GPUGate.shared.simulate(thermal: nil, faultRate: 1)
        engine.back(slot)
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        XCTAssertEqual(engine.extend(tail), 0)
        XCTAssertNotNil(engine.refusal, "a feed ran over a lost window")
        XCTAssertEqual(engine.pos, 300)
        XCTAssertTrue(engine.restorable(slot))
        engine.back(slot)
        XCTAssertEqual(engine.extend(tail), want)
        XCTAssertNil(engine.refusal)
        let apart = InklingTests.worst(plain, engine.logits())
        XCTAssertLessThan(apart, 1e-3, "the window differs by \(apart)")
    }

    func testAFaultedTokenOnACoolGPUEndsTheTurnAndLaysNothing() throws {
        let ids = try prompt(64)
        let got = try decodedOnce(ids, thermal: nil)
        XCTAssertTrue(got.failed, "a faulted token was laid again")
        XCTAssertEqual(got.engine.pos, ids.count,
                       "a faulted token moved the position")
    }

    func testAFaultedTokenOnAHotGPUIsLaidAgainFromItsState() throws {
        let ids = try prompt(64)
        let plain = try InklingMetal(path: InklingTests.file, capacity: 256)
        let want = plain.decode(plain.extend(ids))
        let got = try decodedOnce(ids, thermal: .serious)
        XCTAssertFalse(got.failed, "the retry of a faulted token failed")
        XCTAssertEqual(got.token, want)
        let apart = InklingTests.worst(plain.logits(), got.engine.logits())
        XCTAssertLessThan(apart, 1e-3,
                          "the token laid again differs by \(apart)")
    }
}
