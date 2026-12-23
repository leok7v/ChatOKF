import XCTest
@testable import Chat
@testable import LLM

@MainActor final class LongChatDriverTests: XCTestCase {

    nonisolated private static let name = "long-chat-driver"
    private static let keys = ["flag.long-chat", "flag.shift",
                               "flag.context"]
    private static let chat = [
        "My dog Biscuit is a beagle.", "I was born in Trondheim.",
        "My sister Agnes blows glass.", "We painted the kitchen green.",
        "My car is an old Saab.", "I am allergic to walnuts.",
    ]
    private static let config = Session.SessionConfig(
        thinking: false, reasoningEffortRaw: "medium",
        reasoningEffortSlot: 1, thinkTokenCap: 200)

    private func driver() -> Session {
        let tape = Tape(scripts: [], vocab: [:], markers: [])
        tape.reply = { _ in "Ok.".utf8.map { byte in Int32(byte) } }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("long-" + UUID().uuidString,
                                    isDirectory: true)
        let session = Session(modelName: LongChatDriverTests.name,
                              systemPrompt: "You are a bot.",
                              memories: Memories(root: root))
        session.installBackend(Lane(engine: tape, tokenizer: tape),
                               template: systemFirstTemplate(),
                               vocabSize: 256, presets: .greedy)
        session.toolRunnerOverride = ToolSet([])
        return session
    }

    private func opened(_ session: Session, as id: UUID,
                        room: Int = 1400) async {
        let defaults = UserDefaults.standard
        defaults.set("1", forKey: "flag.long-chat")
        defaults.set("soft", forKey: "flag.shift")
        defaults.removeObject(forKey: "flag.context")
        await session.newChatEngine(LongChatDriverTests.config) { _ in }
        await session.awaitPrimed()
        let base = await session.session?.committedCount ?? 0
        defaults.set("\(base + room)", forKey: "flag.context")
        await session.newChatEngine(LongChatDriverTests.config,
                                    as: id) { _ in }
        await session.awaitPrimed()
    }

    private func restored(_ old: [String?]) {
        for (key, value) in zip(LongChatDriverTests.keys, old) {
            UserDefaults.standard.set(value, forKey: key)
        }
        sweepStates(of: LongChatDriverTests.name)
    }

    private func kept() -> [String?] {
        LongChatDriverTests.keys.map { key in
            UserDefaults.standard.string(forKey: key)
        }
    }

    private func started() async
        -> (old: [String?], session: Session, id: UUID) {
        let old = kept()
        let session = driver()
        let id = UUID()
        await opened(session, as: id)
        return (old, session, id)
    }

    func testALongChatOfTheDriverSlidesItsWindowAndNotesThePart()
        async throws {
        let (old, session, id) = await started()
        for said in LongChatDriverTests.chat {
            try await typed(session, id, said)
        }
        let shed = await session.session?.shedCount ?? 0
        let long = try XCTUnwrap(session.long)
        let said = LongChatDriverTests.chat
        let note = session.note(id, title: "", said: said,
                                last: said[said.count - 1], samples: [],
                                writes: true)
        restored(old)
        XCTAssertGreaterThan(shed, 0, "no exchange left the context")
        XCTAssertEqual(long.shelf.window.past.map { turn in turn.said },
                       Array(said.prefix(shed)))
        XCTAssertEqual(long.shelf.window.said, Array(said.dropFirst(shed)))
        XCTAssertEqual(long.shelf.window.past.first?.answer, "Ok.")
        XCTAssertGreaterThan(long.shelf.window.part, 1)
        XCTAssertEqual(note?.id, long.own)
        XCTAssertEqual(note?.asked, Array(said.dropFirst(shed)))
    }

    private func typed(_ session: Session, _ id: UUID, _ said: String,
                       document: String = "") async throws {
        let recall = await session.recall(said, also: [], within: id)
        let sent = try XCTUnwrap(session.sendText(
            prompt: (recall?.block ?? "") + document + said, display: said,
            docs: [], thinkTokenCap: 200, thinkingActive: false))
        for await _ in sent.events {}
    }

    private static let ask = "Read this for me."
    private static let large = String(repeating: "lorem ", count: 300)

    private func slidAfter(
        _ last: (Session, UUID) async throws -> Void
    ) async throws {
        let old = kept()
        let session = driver()
        let id = UUID()
        await opened(session, as: id, room: 3000)
        for said in LongChatDriverTests.chat {
            try await typed(session, id, said)
        }
        let before = await session.session?.shedCount ?? 0
        try await last(session, id)
        let shed = await session.session?.shedCount ?? 0
        let window = session.long?.shelf.window
        restored(old)
        XCTAssertEqual(before, 0, "the chat shifted before the large turn")
        XCTAssertGreaterThan(shed, 0, "the large turn made no shift")
        XCTAssertEqual(window?.past.count, shed,
                       "the session shifted and the window did not slide")
        XCTAssertEqual(window?.said.last, LongChatDriverTests.ask)
        XCTAssertEqual(window?.part, 2)
    }

    func testATurnWithADocumentSlidesTheWindowBeforeItsShift() async throws {
        try await slidAfter { session, id in
            try await self.typed(session, id, LongChatDriverTests.ask,
                                 document: LongChatDriverTests.large)
        }
    }

    private func heard(_ session: Session, typed: String) throws
        -> AsyncStream<TurnEvent> {
        Ears.give(session)
        let clip = ClipAttachment(
            name: "Audio1", file: "a.wav",
            url: URL(fileURLWithPath: "/tmp/long-chat-driver-a.wav"),
            isVideo: false, thumbnail: nil)
        return try XCTUnwrap(session.sendSoft(
            typed: typed, display: LongChatDriverTests.ask, images: [],
            clips: [clip], docs: [], budget: 280, labelled: true,
            placeholder: false, thinkTokenCap: 200,
            thinkingActive: false)).events
    }

    func testATurnWithASoundSlidesTheWindowBeforeItsShift() async throws {
        try await slidAfter { session, _ in
            let events = try self.heard(
                session,
                typed: LongChatDriverTests.large + LongChatDriverTests.ask)
            for await _ in events {}
        }
    }

    func testASoftTurnThatAStopCancelledLeavesNoMessageInTheWindow()
        async throws {
        let (old, session, id) = await started()
        _ = await session.recall(LongChatDriverTests.ask, also: [],
                                 within: id)
        let before = session.long?.shelf.window.said
        let events = try heard(session, typed: LongChatDriverTests.ask)
        session.stop()
        var ends: [TurnEvent] = []
        for await event in events { ends.append(event) }
        let after = session.long?.shelf.window.said
        restored(old)
        var cancelled = false
        if case .cancelled = ends.last { cancelled = true }
        XCTAssertEqual(before, [LongChatDriverTests.ask])
        XCTAssertTrue(cancelled, "the stopped soft turn did not cancel")
        XCTAssertEqual(after, [], "a turn with no answer stayed heard")
    }

    func testASpokenTurnPutsNoTextOfTheAppInTheWindow() async throws {
        let old = kept()
        let session = driver()
        let id = UUID()
        await opened(session, as: id)
        Ears.give(session)
        let sent = try XCTUnwrap(session.sendSpoken(
            said: [], typed: "About you: a test. " + Session.spokenPrompt,
            images: [], clips: [], docs: [], budget: 280,
            thinkTokenCap: 200, thinkingActive: false))
        for await _ in sent.events {}
        let window = session.long?.shelf.window
        let live = Session.exchanges(
            [sent.asked, Message(fromUser: false, text: "Ok.")])
        restored(old)
        XCTAssertEqual(window?.said, [""])
        XCTAssertEqual(live.map { turn in turn.said }, window?.said)
        XCTAssertEqual(window?.told(early: true), [])
    }

    private func replayed(_ session: Session, _ id: UUID) async -> Bool {
        let turns = LongChatDriverTests.chat.map { said in
            PlannedTurn(prompt: said, answer: "Ok.", soft: nil, images: [],
                        said: said)
        }
        return await session.replay(
            turns, of: id, budget: 0, LongChatDriverTests.config) { _ in }
    }

    func testAReplayedLongChatHasItsWindowBack() async throws {
        let old = kept()
        let session = driver()
        let id = UUID()
        await opened(session, as: id)
        let live = await replayed(session, id)
        let shed = await session.session?.shedCount ?? 0
        let window = session.long?.shelf.window
        restored(old)
        XCTAssertTrue(live, "the replay did not lay the chat")
        XCTAssertEqual(window?.past.count, shed)
        XCTAssertEqual((window?.past.map { turn in turn.said } ?? [])
                           + (window?.said ?? []),
                       LongChatDriverTests.chat)
        XCTAssertEqual(session.long?.chat, id)
    }

    private func part(_ id: String) -> Concept {
        Concept(id: id, path: URL(fileURLWithPath: "/" + id + ".md"),
                type: ConversationNote.type, title: "Earlier", description: "",
                tags: [], status: "", staleAfter: nil, generatedBy: "m",
                verifiers: [], extraFrontmatter: [], body: "facts: of " + id,
                links: [], hash: 0)
    }

    private func named(_ session: Session, _ id: UUID) -> String {
        let said = LongChatDriverTests.chat
        return session.note(id, title: "", said: said,
                            last: said[said.count - 1], samples: [],
                            writes: true)?.id ?? ""
    }

    func testAChatBuiltAgainNeverNamesTheNoteOfAnEarlierPart() async throws {
        let old = kept()
        let session = driver()
        let id = UUID()
        await opened(session, as: id)
        let head = ConversationNote.id(id)
        let sealed = [head, head + "-2", head + "-3"]
        for note in sealed { session.memories.concepts[note] = part(note) }
        let live = await replayed(session, id)
        let before = await session.session?.shedCount ?? 0
        var notes = [named(session, id)]
        for said in LongChatDriverTests.chat {
            try await typed(session, id, said)
            notes.append(named(session, id))
        }
        let shed = await session.session?.shedCount ?? 0
        let window = session.long?.shelf.window
        let bodies = sealed.map { note in
            session.memories.concepts[note]?.body ?? ""
        }
        restored(old)
        XCTAssertTrue(live, "the replay did not lay the chat")
        XCTAssertGreaterThan(shed, before, "no shift after the rebuild")
        XCTAssertEqual(notes.first, head + "-4")
        XCTAssertEqual(notes.filter { note in sealed.contains(note) }, [])
        XCTAssertGreaterThan(window?.part ?? 0, 4)
        XCTAssertEqual(window?.past.dropFirst(before).first?.part, 4)
        XCTAssertEqual(bodies, sealed.map { note in "facts: of " + note })
    }

    private func runs(knob: String?) async -> Bool {
        let old = kept()
        UserDefaults.standard.set(knob, forKey: "flag.long-chat")
        let session = driver()
        await session.newChatEngine(LongChatDriverTests.config) { _ in }
        await session.awaitPrimed()
        let on = session.long != nil
        restored(old)
        return on
    }

    func testWithTheKnobOffTheDriverRunsNoLongChat() async {
        let on = await runs(knob: "0")
        XCTAssertFalse(on, "a long chat ran with the knob off")
    }

    func testWithNoKnobGivenTheDriverRunsALongChat() async {
        let on = await runs(knob: nil)
        XCTAssertTrue(on, "no long chat ran by default")
    }
}
