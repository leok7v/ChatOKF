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
        k >= 48 && e.queued == 0 && e.states.live != 0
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
        let cycles = e.specTurn.cycles + e.lookTurn.cycles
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

    static func copyPrompt(_ chat: QwenMetalChat) -> [Int32] {
        ask(chat, "Repeat this paragraph exactly, with no comment:\n\n"
            + BenchPrompt.text.components(separatedBy: "\n\n")[0])
    }

    static func mixedPrompt(_ chat: QwenMetalChat) -> [Int32] {
        let lines = (0 ..< 12).map { i in
            "In the north wing of the main laboratory, next to the tall "
                + "window that faces the old courtyard garden, the alpha "
                + "sensor reports a steady reading, and the technician on "
                + "duty notes that it reads \(i * 7 + 10) degrees."
        }
        return ask(chat, "Copy these lines, but write every number as a "
                   + "word, and change nothing else:\n\n"
                   + lines.joined(separator: "\n"))
    }

    static func ask(_ chat: QwenMetalChat, _ ask: String) -> [Int32] {
        let text = (try? renderPrompt(
            template: chat.chatTemplate,
            messages: [AgentMessage(role: "user", content: ask)], tools: [],
            addGenerationPrompt: true, enableThinking: false)) ?? ask
        return chat.tokenizer.encode(text, addSpecial: true)
    }

    static func stopMidQueue(_ e: QwenMetalEngine,
                             _ prompt: [Int32]) -> [Int32] {
        var out: [Int32] = []
        var next = e.extend(prompt)
        while (out.count < 8 || e.queued == 0) && out.count < 400 {
            out.append(next)
            next = e.decode(next)
        }
        out.append(next)
        return out
    }

    @Test func aDroppedLookupQueueLeavesTheEngineWhereTheTurnStopped()
        throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine
        let tok = chat.tokenizer
        e.loadLookup(NgramLookup(longest: 31, shortest: 16))
        let prompt = QwenMetalEngineTests.copyPrompt(chat)
        let next = tok.encode(QwenMetalEngineTests.prompts[1],
                              addSpecial: true)
        e.reset()
        let drafted = QwenMetalEngineTests.stopMidQueue(e, prompt)
        let queued = e.queued
        let ahead = e.pos
        e.dropQueued()
        let dropped = e.pos
        let given = drafted[drafted.count - 1]
        let tail = QwenMetalEngineTests.turn(e, [given] + next, length: 8)
        e.setSpeculation(false)
        e.reset()
        let plain = QwenMetalEngineTests.turn(e, prompt,
                                              length: drafted.count)
        let plainPos = e.pos
        let plainTail = QwenMetalEngineTests.turn(e, next, length: 8)
        #expect(e.lookTurn.cycles > 0)
        #expect(queued > 0, "the turn never stopped with a queue")
        #expect(dropped == ahead - queued - 1)
        #expect(drafted == plain)
        #expect(dropped == plainPos - 1)
        #expect(QwenMetalEngineTests.same(tail, plainTail)
                >= QwenMetalEngineTests.laidSame,
                Comment(rawValue: "\(tail) against \(plainTail)"))
    }

    @Test func aMaskOnAQueuedLookupDraftLaysEachTokenOnce() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine
        e.loadLookup(NgramLookup(longest: 31, shortest: 16))
        DraftQueue.check(e, QwenMetalEngineTests.copyPrompt(chat),
                         vocab: e.cfg.nVocab, queue: 2)
    }

    static func headed() throws -> (e: QwenMetalEngine, prompt: [Int32]) {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        chat.engine.loadMTP(drafts: 2)
        return (chat.engine, chat.tokenizer.encode(
            QwenMetalEngineTests.prompts[0], addSpecial: true))
    }

    @Test func aMaskOnAQueuedDraftOfTheHeadAppliesToTheNextToken() throws {
        let (e, prompt) = try QwenMetalEngineTests.headed()
        DraftQueue.check(e, prompt, vocab: e.cfg.nVocab, queue: 1)
    }

    @Test func aFaultedFeedIsTakenBack() async throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let prompt = QwenMetalEngineTests.copyPrompt(chat)
        let e = chat.engine
        await EngineFaults.feed(e, prompt, cut: 64) {
            let b = e.bookmark()
            return EngineFaults.sums([b.state.rec, b.state.conv])
        }
    }

    @Test func aBookmarkOffSlotZeroCopiesTheLiveSlotAlone() throws {
        let (e, prompt) = try QwenMetalEngineTests.headed()
        let next = e.extend(prompt)
        #expect(e.verify(next, []) != nil && e.keep(1))
        #expect(e.states.live == 1 && e.states.slots == 4)
        let slot = e.mark(), state = e.bookmark().state
        let want = e.decodePlain(next)
        let floats = (state.conv.values.reduce(0) { sum, a in sum + a.count })
            + (state.rec.values.reduce(0) { sum, a in sum + a.count })
        #expect(floats * 4 * e.states.slots == e.states.bytes,
                "a bookmark copied \(floats * 4) of \(e.states.bytes) bytes")
        e.back(slot)
        #expect(e.states.live == 0 && e.decodePlain(next) == want)
        e.back(slot)
        #expect(e.verify(next, []) != nil && e.picked(0) == want)
    }

    @Test func aFaultedDecodeKeepsTheLaneAndThePosition() async throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let prompt = chat.tokenizer.encode(QwenMetalEngineTests.prompts[0],
                                           addSpecial: true)
        try await EngineFaults.decode(chat.backend(), prompt, again: false)
    }

    @Test func aFaultedReplayOfAPartialAcceptIsReported() async throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        chat.engine.loadLookup(NgramLookup(longest: 31, shortest: 16))
        await EngineFaults.kept(chat.engine, chat.tokenizer.encode(
            QwenMetalEngineTests.prompts[0], addSpecial: true))
    }

    @Test func aPartialAcceptKeepsTheLookupDrafting() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine
        e.loadLookup(NgramLookup(longest: 31, shortest: 16))
        e.reset()
        _ = QwenMetalEngineTests.turn(
            e, QwenMetalEngineTests.mixedPrompt(chat), length: 384)
        let turn = e.lookTurn
        #expect(turn.accepted < turn.drafted, "every draft was whole")
        #expect(turn.cycles >= 5, "\(turn.cycles) cycles in 384 tokens")
    }

    private static func parked(_ e: QwenMetalEngine) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("park-" + UUID().uuidString)
        try e.export(dir)
        return dir
    }

    @Test func aStateParkedWithoutADrafterOpensWithOne() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let plain = chat.engine
        let prompt = chat.tokenizer.encode(QwenMetalEngineTests.prompts[0],
                                           addSpecial: true)
        plain.reset()
        let next = plain.extend(prompt)
        let dir = try QwenMetalEngineTests.parked(plain)
        defer { try? FileManager.default.removeItem(at: dir) }
        let ring = try QwenMetalChat(ggufPath: draftedGgufPath!).engine
        ring.loadMTP(drafts: 1)
        try ring.attach(dir)
        #expect(ring.pos == plain.pos, "the parked state was thrown away")
        let want = QwenMetalEngineTests.plainRun(plain, next)
        #expect(QwenMetalEngineTests.plainRun(ring, next) == want)
    }

    @Test func aStateParkedOffSlotZeroOpensWhereItStopped() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine
        e.loadMTP(drafts: 1)
        let prompt = chat.tokenizer.encode(QwenMetalEngineTests.prompts[0],
                                           addSpecial: true)
        e.reset()
        let said = QwenMetalEngineTests.turn(e, prompt, length: nil)
        #expect(e.states.live != 0, "the turn never left slot 0")
        let next = try #require(said.last)
        let dir = try QwenMetalEngineTests.parked(e)
        defer { try? FileManager.default.removeItem(at: dir) }
        let again = try QwenMetalChat(ggufPath: draftedGgufPath!).engine
        again.loadMTP(drafts: 1)
        try again.attach(dir)
        #expect(again.pos == e.pos)
        let want = QwenMetalEngineTests.plainRun(e, next)
        #expect(QwenMetalEngineTests.plainRun(again, next) == want)
    }

    static func plainRun(_ e: QwenMetalEngine, _ first: Int32) -> [Int32] {
        var out: [Int32] = []
        var next = first
        for _ in 0 ..< 8 {
            next = e.decodePlain(next)
            out.append(next)
        }
        return out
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
