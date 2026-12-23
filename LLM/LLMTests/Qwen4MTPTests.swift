import Foundation
import Testing
@testable import LLM

struct Qwen4MTPTests {

    static let prompt = (0 ..< 4).flatMap { _ in Qwen4MetalEngineTests.ids }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func theDraftsOfBlock40GiveTheIdsOfAPlainDecode() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model, ahead: 3)
        let first = engine.extend(Qwen4MTPTests.prompt)
        let drafted = DraftQueue.tail(engine, after: first, count: 24)
        let turn = engine.spool.headTurn
        engine.setSpeculation(false)
        engine.reset()
        let again = engine.extend(Qwen4MTPTests.prompt)
        let plain = DraftQueue.tail(engine, after: again, count: 24)
        print("Q4-MTP drafted \(turn.drafted) accepted \(turn.accepted)")
        #expect(first == again)
        #expect(drafted == plain)
        #expect(turn.accepted > 0, "the trunk took no draft of block 40")
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aParkedStateHoldsTheStreamsOfItsLastRow() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model, ahead: 3)
        let first = engine.extend(Qwen4MTPTests.prompt)
        let held = engine.seated
        let header = engine.parkHeader()
        _ = engine.single(first)
        let moved = engine.seated
        let rows = StateBytes.read(header) { r in engine.parkLoad(&r) }
        engine.adopt(rows ?? nil)
        let plain = try Qwen4MetalEngine(model, ahead: 0)
        let other = StateBytes.read(header) { r in plain.parkLoad(&r) }
        #expect(held.contains { v in v != 0 } && held != moved)
        #expect(engine.pos == Qwen4MTPTests.prompt.count)
        #expect(engine.seated == held)
        #expect((other ?? nil) == nil, "an engine with no layer took it")
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aMaskOnAQueuedDraftOfBlock40LaysEachTokenOnce() throws {
        let model = try QwenModel(path: TensorKernelTests.qwen4!)
        let engine = try Qwen4MetalEngine(model, ahead: 3)
        DraftQueue.check(engine, Qwen4MTPTests.prompt,
                         vocab: model.cfg.nVocab, queue: 2)
    }
}
