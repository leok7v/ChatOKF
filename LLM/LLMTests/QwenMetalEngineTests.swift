import Foundation
import Testing
@testable import LLM

let draftedGgufPath = TestWeights.find("Ternary-Bonsai-2-4B")

@Suite(.serialized, .enabled(
    if: draftedGgufPath != nil,
    Comment(rawValue: TestWeights.missing("Ternary-Bonsai-2-4B"))))
struct QwenMetalEngineTests {

    static let prompts = [
        "List the numbers from one to forty in words, one per line: one, "
            + "two, three, four, five, six, seven, eight, nine, ten.",
        " Now name the planets of the solar system in order from the sun, "
            + "and say one fact about each.",
    ]

    static func offRing(_ e: QwenMetalEngine, _ k: Int) -> Bool {
        k >= 48 && e.queued == 0 && e.bookmark().recSlot != 0
    }

    static func turn(_ e: QwenMetalEngine, _ prompt: [Int32],
                     length: Int?) -> [Int32] {
        var out: [Int32] = []
        var next = e.extend(prompt)
        while length.map({ n in out.count < n })
                ?? (!offRing(e, out.count) && out.count < 96) {
            out.append(next)
            next = e.decode(next)
        }
        return out
    }

    static func turns(_ e: QwenMetalEngine, _ tok: Tokenizer,
                      lengths: [Int]?) -> [[Int32]] {
        e.reset()
        return prompts.enumerated().map { i, text in
            turn(e, tok.encode(text, addSpecial: true),
                 length: lengths?[i])
        }
    }

    static let laidSame = 4

    @Test func aSecondTurnAfterDraftedCyclesStartsFromTheLiveState() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine
        e.loadMTP(drafts: 1)
        e.loadLookup(NgramLookup(longest: 31, shortest: 16))
        let drafted = QwenMetalEngineTests.turns(e, chat.tokenizer,
                                                 lengths: nil)
        let cycles = e.specCycles + e.lookCycles
        e.setSpeculation(false)
        let plain = QwenMetalEngineTests.turns(
            e, chat.tokenizer, lengths: drafted.map { t in t.count })
        let said = Comment(rawValue: QwenMetalEngineTests.diverged(
            drafted, plain))
        #expect(cycles > 0)
        #expect(drafted[0].count < 96, "turn 1 never left slot 0")
        #expect(drafted[0] == plain[0], said)
        #expect(QwenMetalEngineTests.same(drafted[1], plain[1])
                >= QwenMetalEngineTests.laidSame, said)
    }

    static func same(_ a: [Int32], _ b: [Int32]) -> Int {
        zip(a, b).prefix { x, y in x == y }.count
    }

    static func diverged(_ a: [[Int32]], _ b: [[Int32]]) -> String {
        zip(a, b).enumerated().map { i, pair in
            "turn \(i + 1): \(pair.0.count) tokens, same for "
                + "\(same(pair.0, pair.1))"
        }.joined(separator: "; ")
    }
}
