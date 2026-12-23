import Foundation
import Testing
@testable import LLM

private final class Seen: @unchecked Sendable {
    private let lock = NSLock()
    private var counts: [Int] = []
    var list: [Int] { lock.withLock { counts } }
    func add(_ count: Int) { lock.withLock { counts.append(count) } }
}

@MainActor struct LongChatTests {

    private static let floor = 5000

    private static func ask(_ turn: Int) -> String {
        "[q\(turn)] " + String(repeating: "word ", count: 80)
    }

    private static func store() -> Memories {
        Memories(root: FileManager.default.temporaryDirectory
            .appendingPathComponent("long-" + UUID().uuidString,
                                    isDirectory: true))
    }

    private static func chat(model: String = "") -> LongChat {
        LongChat(memories: store(), model: model)
    }

    private static func sealed(_ id: String) -> Concept {
        Concept(id: id, path: URL(fileURLWithPath: "/" + id + ".md"),
                type: ConversationNote.type, title: "A part", description: "",
                tags: [], status: "", staleAfter: nil, generatedBy: "m",
                verifiers: [], extraFrontmatter: [], body: "facts: " + id,
                links: [], hash: 0)
    }

    private static func session(
        _ tape: Tape, shift: ChatSession.ShiftMode,
        system: String = "You are a bot.",
        chatGuard: (@Sendable () -> String?)? = nil,
        soft: @escaping @Sendable (Int) -> String?
    ) -> ChatSession {
        tape.reply = { _ in "Ok.".utf8.map { byte in Int32(byte) } }
        return ChatSession(
            backend: tape, template: Tape.chatml(), system: system,
            vocabSize: 256, chatGuard: chatGuard, shiftGuard: soft,
            shift: shift)
    }

    private static func session(
        _ tape: Tape, shift: ChatSession.ShiftMode, floor: Int,
        _ asked: Seen, system: String = "You are a bot.",
        chatGuard: (@Sendable () -> String?)? = nil
    ) -> ChatSession {
        session(tape, shift: shift, system: system,
                chatGuard: chatGuard) { tokens in
            asked.add(tokens)
            return MemoryFloor.shiftGuard(tokens, at: floor)
        }
    }

    private struct FloorRun {
        let tape = Tape(scripts: [], vocab: [:])
        let asked = Seen()
        var replies: [String] = []
        var shed: [Int] = []

        var moved: [Int] {
            shed.indices.filter { turn in
                shed[turn] > (turn > 0 ? shed[turn - 1] : 0)
            }
        }

        var keptAtFirst: Int {
            moved.first.map { turn in turn - shed[turn] } ?? 0
        }
    }

    private static func floorRun(system: String, turns: Int) async
        -> FloorRun {
        var run = FloorRun()
        let session = LongChatTests.session(
            run.tape, shift: .soft, floor: LongChatTests.floor, run.asked,
            system: system)
        for turn in 1 ... turns {
            run.replies.append(await LongChatTests.drain(
                session.reply(LongChatTests.ask(turn))))
            run.shed.append(await session.shedCount)
        }
        return run
    }

    private static func holds(_ run: FloorRun, turns: Int) {
        let moved = run.moved
        #expect(run.replies == Array(repeating: "Ok.", count: turns))
        #expect(run.asked.list.filter { count in
            count >= LongChatTests.floor
        }.count == 1)
        #expect(!moved.isEmpty)
        #expect(run.tape.shifts == moved.count)
        #expect(zip(moved, moved.dropFirst()).allSatisfy { a, b in
            b > a + 1
        })
        #expect(run.keptAtFirst * 2 >= (moved.first ?? 0))
        #expect(!run.tape.kvText.contains("[q1] "))
        #expect(run.tape.kvText.contains("[q\(turns - 1)] "))
        #expect(run.tape.kvText.contains("[q\(turns)] "))
    }

    static func drain(_ stream: AsyncStream<String>) async -> String {
        var out = ""
        for await piece in stream { out += piece }
        return out
    }

    @Test func theNoteOfAPartThatLeftStaysOutOfTheRecall() {
        let long = LongChatTests.chat()
        long.heard("My dog is a beagle.")
        long.give(["person/dog"])
        long.heard("I live in Riga.")
        long.give(["person/home"])
        let first = long.own
        let slid = long.shelf.window.slide(to: 1)
        #expect(slid)
        #expect(long.own == first + "-2")
        #expect(long.recalled == ["person/home"])
        #expect(long.excluded() == [first, first + "-2", "person/home"])
    }

    @Test func theRecipeOfAModelPicksTheWayOfTheBlock() {
        #expect(LongChat.pick(.lines, mode: "") == .rank)
        #expect(LongChat.pick(.picks, mode: "") == .helps)
        #expect(LongChat.pick(.none, mode: "") == .none)
        #expect(LongChat.pick(.notes, mode: "") == .none)
        #expect(LongChat.pick(.notes, mode: "rank") == .rank)
        #expect(LongChat.pick(.lines, mode: "helps") == .helps)
        #expect(LongChat.pick(.lines, mode: "own") == .own)
        let small = LongChatTests.chat(model: "Ternary-Bonsai-2-2B")
        #expect(!small.judges(thinking: false))
        #expect(!small.judges(thinking: true))
        #expect(LongChatTests.chat(model: "gemma-4-12B")
            .judges(thinking: false))
    }

    @Test func aLineThatOnlyAsksDoesNotRideAloneInABlockOfOneLine() {
        let said = ["My dog Biscuit is a beagle.", "What breed is my dog?",
                    "Can my beagle eat cheese?"]
        let wide = ModelTraits.Told(lines: 7, answers: 2, past: false,
                                    asks: true)
        let two = ModelTraits.Told(lines: 2, answers: 0, past: false,
                                   asks: true)
        let one = ModelTraits.Told(lines: 1, answers: 2, past: false,
                                   asks: true)
        let barred = ModelTraits.Told(lines: 7, answers: 2, past: true,
                                      asks: false)
        #expect(EpisodeShelf.riding(said, wide) == said)
        #expect(EpisodeShelf.riding(said, two) == said)
        #expect(EpisodeShelf.riding(said, one) == [said[0]])
        #expect(EpisodeShelf.riding(said, barred) == [said[0]])
        #expect(EpisodeShelf.riding(
            said, ModelTraits.told("Ternary-Bonsai-2-2B")) == [said[0]])
    }

    @Test func aWindowBuiltAgainTakesItsPartFromTheLeftTurns() {
        let long = LongChatTests.chat()
        let first = long.own
        long.rebuild([(said: "My dog is a beagle.", answer: "Nice."),
                      (said: "I live in Riga.", answer: "Good.")], shed: 1)
        #expect(long.own == first + "-2")
        #expect(long.note()?.asked == ["I live in Riga."])
    }

    @Test func aWindowBuiltAgainOpensAPartAfterEachNoteOfTheChat() {
        let memories = LongChatTests.store()
        let long = LongChat(memories: memories)
        let first = long.own
        let other = ConversationNote.id(UUID(), part: 9)
        for id in [first, first + "-2", first + "-3", other] {
            memories.concepts[id] = LongChatTests.sealed(id)
        }
        long.rebuild([(said: "My dog is a beagle.", answer: "Nice."),
                      (said: "I live in Riga.", answer: "Good.")], shed: 0)
        let open = long.own
        let named = long.note()?.id
        let slid = long.shelf.window.slide(to: 1)
        #expect(open == first + "-4")
        #expect(named == first + "-4")
        #expect(slid)
        #expect(long.own == first + "-5")
        #expect(long.shelf.window.past.map { turn in turn.part } == [4])
        #expect(long.excluded().isSuperset(
            of: [first, first + "-2", first + "-3", first + "-4"]))
    }

    @Test func aHeldChatComesBackWithItsWindowAndItsId() {
        let long = LongChatTests.chat()
        long.heard("My daughter Anna turned nine in May.")
        let held = long.held()
        let own = long.own
        long.newChat()
        #expect(long.own != own)
        #expect(long.note() == nil)
        long.restore(held)
        #expect(long.own == own)
        #expect(long.note()?.asked
                == ["My daughter Anna turned nine in May."])
    }

    @Test func aSoftFloorDropsTheOldestOneTimeAndTheTurnAnswers() async {
        let faults = ChatSession.seamCount
        let run = await LongChatTests.floorRun(system: "You are a bot.",
                                               turns: 30)
        LongChatTests.holds(run, turns: 30)
        #expect(run.moved.count == 3)
        #expect(ChatSession.seamCount == faults)
    }

    @Test func aShiftAtTheCeilingOverALargePrefixKeepsTheNewest() async {
        let rules = String(repeating: "rule ", count: 400)
        let run = await LongChatTests.floorRun(system: rules, turns: 20)
        LongChatTests.holds(run, turns: 20)
        #expect(run.keptAtFirst >= 8)
        #expect(run.tape.kvText.contains(rules))
    }

    @Test func aDipUnderTheFloorAtASmallChatSetsNoSmallCeiling() async {
        let tape = Tape(scripts: [], vocab: [:])
        let session = LongChatTests.session(tape, shift: .soft) { _ in
            "the memory is low"
        }
        var replies: [String] = []
        for ask in ["q1", "q2", "q3", "q4", "q5"] {
            replies.append(await LongChatTests.drain(session.reply(ask)))
        }
        let shed = await session.shedCount
        #expect(replies == Array(repeating: "Ok.", count: 5))
        #expect(shed == 0)
        #expect(tape.shifts == 0)
        #expect(tape.kvText.contains("q1"))
    }

    @Test func withTheLongChatOffNoGuardOfTheSoftFloorIsGiven() {
        #expect(MemoryFloor.softGuard(long: false, at: 0) == nil)
        #expect(MemoryFloor.softGuard(long: true, at: 0) != nil)
        #expect(MemoryFloor.softGuard(long: false, at: 150) != nil)
    }

    @Test func theHardFloorStillEndsTheTurnUnderAShift() async {
        let tape = Tape(scripts: [], vocab: [:])
        let session = LongChatTests.session(
            tape, shift: .soft, floor: 1, Seen(),
            chatGuard: { "no memory is left" })
        let reply = await LongChatTests.drain(session.reply("q1"))
        let outcome = await session.turnOutcome
        #expect(reply.isEmpty)
        #expect(outcome == .memory)
        #expect(tape.shifts == 0)
    }

    @Test func underOffTheSoftFloorDropsNothing() async {
        let tape = Tape(scripts: [], vocab: [:])
        let asked = Seen()
        let session = LongChatTests.session(tape, shift: .off, floor: 1,
                                            asked)
        var replies: [String] = []
        for ask in ["q1", "q2", "q3", "q4"] {
            replies.append(await LongChatTests.drain(session.reply(ask)))
        }
        let shed = await session.shedCount
        #expect(replies == Array(repeating: "Ok.", count: 4))
        #expect(shed == 0)
        #expect(asked.list.isEmpty)
        #expect(tape.kvText.contains("q1"))
    }

    @Test func theNoteOfThePartIsSealedBeforeTheDrop() async {
        let tape = Tape(scripts: [], vocab: [:])
        let session = LongChatTests.session(
            tape, shift: .soft, floor: LongChatTests.floor, Seen())
        let long = LongChatTests.chat()
        let first = long.own
        var sealedAt: [Int] = []
        var left: [String?] = []
        var shed = 0
        var turn = 1
        while turn <= 40 && shed == 0 {
            let ask = LongChatTests.ask(turn)
            left.append(await long.room(session, for: ask) {
                sealedAt.append(await session.shedCount)
            })
            long.heard(ask)
            let text = await LongChatTests.drain(session.reply(ask))
            await long.answered(ask, text)
            shed = await session.shedCount
            turn += 1
        }
        let past = long.shelf.window.past.map { turn in turn.said }
        #expect(sealedAt == [0])
        #expect(shed > 0)
        #expect(left.dropLast().allSatisfy { id in id == nil })
        #expect(left.last == first)
        #expect(long.own == first + "-2")
        #expect(past.count == shed)
        #expect(past.first == LongChatTests.ask(1))
        #expect(long.shelf.window.said.count > shed)
    }

    @Test func aTurnStoppedBeforeItOpensDropsNothingAndEntersNothing()
        async {
        let tape = Tape(scripts: [], vocab: [:])
        let session = LongChatTests.session(
            tape, shift: .soft, floor: LongChatTests.floor, Seen())
        var turn = 1
        while turn < 40, !(await session.roomNeeded(
            for: LongChatTests.ask(turn), beside: 0)) {
            _ = await LongChatTests.drain(
                session.reply(LongChatTests.ask(turn)))
            turn += 1
        }
        let ask = LongChatTests.ask(turn)
        let stopped = await Task {
            withUnsafeCurrentTask { task in task?.cancel() }
            let shed = await session.makeRoom(for: ask, beside: 0)
            let text = await LongChatTests.drain(session.reply(ask))
            return (shed: shed, text: text)
        }.value
        await session.quiesce()
        let outcome = await session.turnOutcome
        let live = await session.makeRoom(for: ask, beside: 0)
        #expect(turn < 40)
        #expect(stopped.shed == 0)
        #expect(stopped.text.isEmpty)
        #expect(outcome == .stopped)
        #expect(!tape.kvText.contains("[q\(turn)] "))
        #expect(live > 0)
    }
}
