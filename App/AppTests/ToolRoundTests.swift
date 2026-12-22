import XCTest
@testable import Chat
@testable import LLM

private final class PageMaker: ToolRunner, @unchecked Sendable {
    static let spec = ToolSpec(
        name: "make_page", description: "Make a page.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{}}")
    let file: URL
    let rounds: RoundTraits
    private(set) var contexts: [ToolContext] = []

    init(file: URL, rounds: RoundTraits = []) {
        self.file = file
        self.rounds = rounds
    }

    var tools: [Tool] {
        [Tool(PageMaker.spec, policy: ToolPolicy(rounds: rounds)) { _, turn in
            self.contexts.append(turn)
            turn.progress(ToolProgress("half", fraction: 0.5))
            return ToolResult("The page is made.", artifacts: [
                ToolArtifact(id: "a", kind: "text/html", title: "A page",
                             body: .bytes(Data("<p>secret</p>".utf8))),
                ToolArtifact(id: "b", kind: "text/plain", title: "A file",
                             body: .file(self.file)),
            ])
        }]
    }
}

private actor Diary {
    private(set) var heard: [String] = []
    private(set) var kept: Set<UUID> = []
    func note(_ id: UUID, _ life: ChatLife) {
        heard.append(life.rawValue + " " + id.uuidString)
    }
    func keep(_ ids: Set<UUID>) { kept = ids }
}

private struct Listener: ToolRunner {
    let diary: Diary
    var tools: [Tool] { [] }
    func chat(_ id: UUID, _ life: ChatLife) async {
        await diary.note(id, life)
    }
    func sweep(keeping ids: Set<UUID>) async { await diary.keep(ids) }
}

@MainActor final class ToolRoundTests: XCTestCase {

    private static let config = Session.SessionConfig(
        thinking: false, reasoningEffortRaw: "medium",
        reasoningEffortSlot: 1, thinkTokenCap: 200)

    private static let call = "<tool_call><function=make_page></function>"
        + "</tool_call>"

    private func driver(_ tape: Tape, _ runner: (any ToolRunner)?) -> Session {
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        session.installBackend(
            Lane(engine: tape, tokenizer: tape),
            template: systemFirstTemplate(), vocabSize: 256, presets: .greedy)
        session.toolRunnerOverride = runner
        return session
    }

    private func events(_ session: Session,
                        _ prompt: String) async throws -> [TurnEvent] {
        let sent = try XCTUnwrap(session.sendText(
            prompt: prompt, display: prompt, docs: [], thinkTokenCap: 200,
            thinkingActive: false))
        var out: [TurnEvent] = []
        for await event in sent.events { out.append(event) }
        return out
    }

    private func tape() -> Tape {
        let tape = Tape(scripts: [], vocab: [:], markers: [])
        let call = ToolRoundTests.call
        tape.reply = { text in
            let ask = text.components(separatedBy: "<|im_start|>").last {
                block in !block.hasPrefix("assistant")
            } ?? ""
            return (ask.hasPrefix("tool") ? "Here it is." : call).utf8
                .map { byte in Int32(byte) }
        }
        return tape
    }

    func testAnArtifactReachesTheEventAndTheFileAndNotTheContext()
        async throws {
        let file = Session.attachments.appendingPathComponent(
            "artifact-" + UUID().uuidString)
        let tape = tape()
        let session = driver(tape, PageMaker(file: file))
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        let seen = try await events(session, "make a page")
        let progress = seen.compactMap { event -> ToolProgress? in
            if case .toolProgress(let round) = event { round.progress }
            else { nil }
        }
        let rounds = seen.compactMap { event -> ToolRoundEvent? in
            if case .toolRound(let round) = event { round } else { nil }
        }
        XCTAssertEqual(progress, [ToolProgress("half", fraction: 0.5)])
        XCTAssertEqual(rounds.map { r in r.outcome?.artifacts.count }, [nil, 2])
        XCTAssertTrue(tape.longestText.contains("The page is made."))
        XCTAssertFalse(tape.longestText.contains("secret"))
        XCTAssertFalse(tape.longestText.contains("A page"))
        var answer = Message(fromUser: false, text: "Here it is.")
        answer.toolRounds = [ToolRound(try XCTUnwrap(rounds.last))]
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rounds-" + UUID().uuidString)
        let store = ConversationStore(root: root)
        await store.loaded()
        let id = UUID()
        store.commit(id: id, title: "A", fallbackTitle: "",
                     messages: [Message(fromUser: true, text: "make a page"),
                                answer], trace: [], extracted: nil)
        await store.settled()
        let opened = await store.open(id)
        let kept = try XCTUnwrap(opened?.messages.last?.toolRounds.first)
        XCTAssertEqual(kept.artifacts.map { a in a.id }, ["a", "b"])
        XCTAssertEqual(kept.artifacts.map { a in a.title },
                       ["A page", "A file"])
        XCTAssertEqual(kept.artifacts.first?.body,
                       .bytes(Data("<p>secret</p>".utf8)))
        XCTAssertEqual(kept.artifacts.last?.file?.path, file.path)
        XCTAssertEqual(kept.status, .done)
        let light = try XCTUnwrap(store.list.first?.messages.last)
        XCTAssertEqual(ConversationFiles.keptNames(light),
                       [file.lastPathComponent],
                       "the sweep would delete the file of the artifact")
        XCTAssertNil(light.rounds.first?.artifacts?.first?.data)
        try? FileManager.default.removeItem(at: root)
    }

    private func transcript(_ ask: String,
                            _ seen: [TurnEvent]) -> [Message] {
        var answer = Message(fromUser: false, text: "")
        for event in seen {
            if case .answer(let piece) = event { answer.text += piece }
            if case .toolRound(let round) = event {
                if round.result == nil {
                    answer.toolRounds.append(ToolRound(round))
                } else {
                    let last = answer.toolRounds.count - 1
                    answer.toolRounds[last].result = round.result
                    answer.toolRounds[last].status = round.outcome?.status
                }
            }
        }
        return [Message(fromUser: true, text: ask), answer]
    }

    private func reopened(_ messages: [Message]) async throws -> [Message] {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("replayed-" + UUID().uuidString)
        let store = ConversationStore(root: root)
        await store.loaded()
        let id = UUID()
        store.commit(id: id, title: "A", fallbackTitle: "",
                     messages: messages, trace: [], extracted: nil)
        await store.settled()
        let opened = await store.open(id)
        try? FileManager.default.removeItem(at: root)
        return try XCTUnwrap(opened?.messages)
    }

    private func planned(_ messages: [Message]) -> [PlannedTurn] {
        let plan = Session.plan(messages, loaded: "test", sees: false,
                                stamps: [:])
        return if case .replay(let turns) = plan { turns } else { [] }
    }

    func testAStoredChatLaysTheRoundsOfAToolThatAsks() async throws {
        let runner = PageMaker(file: Session.attachments, rounds: .replayed)
        let first = tape()
        let live = driver(first, runner)
        await live.newChatEngine(ToolRoundTests.config) { _ in }
        let seen = try await events(live, "make a page")
        let messages = try await reopened(transcript("make a page", seen))
        let turns = planned(messages)
        XCTAssertEqual(turns.map { t in t.answer }, ["Here it is."])
        XCTAssertEqual(turns.first?.rounds.map { r in r.result },
                       ["The page is made."])
        let second = tape()
        let again = driver(second, runner)
        let ok = await again.replay(turns, budget: 280,
                                    ToolRoundTests.config) { _ in }
        XCTAssertTrue(ok)
        _ = try await events(live, "more")
        _ = try await events(again, "more")
        XCTAssertEqual(second.kvText, first.kvText)
        XCTAssertEqual(second.kvIds, first.kvIds,
                       "the replay did not lay the ids of the live chat")
    }

    func testAStoppedRoundThatIsKeptCountsAsAnAnswer() async throws {
        var silent = Message(fromUser: false, text: "")
        silent.toolRounds = [ToolRound(
            id: 1, emitted: "f", label: "F", symbol: "s", args: "",
            result: "half", status: .stopped)]
        let asked = Message(fromUser: true, text: "go")
        let messages = try await reopened([asked, silent])
        XCTAssertEqual(Session.answered(messages), 1)
        XCTAssertEqual(planned(messages).map { t in t.answer },
                       [ChatSession.stoppedAnswer])
        silent.toolRounds[0].status = .done
        XCTAssertEqual(Session.answered([asked, silent]), 0)
    }

    func testAChatStoredOn20261218OpensAndReplaysAsBefore() async throws {
        let id = try XCTUnwrap(
            UUID(uuidString: "6E0F3C52-9B0B-4B63-8C6C-0C2C6C1E7A11"))
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("stored-" + UUID().uuidString)
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        try Data(contentsOf: fixture("stored-chat/2026-12-18.json")).write(
            to: root.appendingPathComponent(id.uuidString + ".json"))
        let store = ConversationStore(root: root)
        await store.loaded()
        XCTAssertEqual(store.list.map { c in c.title }, ["The sun"])
        let stored = await store.open(id)
        let opened = try XCTUnwrap(stored)
        let rounds = opened.messages[1].toolRounds
        XCTAssertEqual(rounds.map { r in r.status }, [.done, .failed, .done])
        XCTAssertEqual(rounds.map { r in r.artifacts.count }, [0, 0, 1])
        XCTAssertTrue(rounds.allSatisfy { r in r.call == nil })
        let turns = planned(opened.messages)
        XCTAssertEqual(turns.map { t in t.prompt },
                       ["Today is 2026-12-18.\n\nHow far is the sun?"])
        XCTAssertEqual(turns.map { t in t.answer },
                       ["Let me look. It is 1 AU away."])
        XCTAssertEqual(turns.first?.rounds.count, 0)
        XCTAssertEqual(opened.trace.count, 1)
        try? FileManager.default.removeItem(at: root)
    }

    func testARoundWithNoStatusAndNoArtifactStillOpens() throws {
        let json = "{\"emitted\":\"f\",\"label\":\"F\",\"symbol\":\"s\","
            + "\"args\":\"\",\"result\":\"error: no\"}"
        let round = try JSONDecoder().decode(
            ConversationStore.Round.self, from: Data(json.utf8))
        XCTAssertNil(round.artifacts)
        XCTAssertEqual(ConversationFiles.status(round), .failed)
    }

    func testEachChatGivesItsOwnIdToItsTools() async throws {
        let runner = PageMaker(file: Session.attachments)
        let session = driver(tape(), runner)
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        _ = try await events(session, "one")
        let first = session.conversation
        _ = try await events(session, "two")
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        _ = try await events(session, "three")
        let ids = runner.contexts.map { turn in turn.conversation }
        XCTAssertEqual(ids, [first, first, session.conversation])
        XCTAssertNotEqual(first, session.conversation)
        let long = String(repeating: "word ", count: 50)
        let messages = [Message(fromUser: true, text: long),
                        Message(fromUser: false, text: long)]
        let saved = session.commitCurrent(
            generatedTitle: nil, fallbackTitle: "", messages: messages,
            traceEvents: [], currentConversationId: nil, readOnly: true)
        XCTAssertNil(saved)
        let short = session.commitCurrent(
            generatedTitle: nil, fallbackTitle: "",
            messages: [Message(fromUser: true, text: "a"),
                       Message(fromUser: false, text: "b")],
            traceEvents: [], currentConversationId: nil, readOnly: false)
        XCTAssertEqual(short, session.conversation)
    }

    private func reckoned(_ session: Session, _ expression: String)
        async throws -> ToolResult? {
        try await events(session, expression).compactMap { event in
            if case .toolRound(let round) = event { round.outcome }
            else { nil }
        }.last
    }

    func testTheCalculatorKeepsItsVariablesUntilTheNextChat() async throws {
        let tape = Tape(scripts: [], vocab: [:], markers: [])
        tape.reply = { text in
            let block = text.components(separatedBy: "<|im_start|>").last {
                block in !block.hasPrefix("assistant")
            } ?? ""
            let ask = String(block.components(separatedBy: "<|im_end|>")[0]
                .dropFirst("user\n".count))
            let call = "<tool_call><function=calculator>"
                + "<parameter=expression>" + ask + "</parameter>"
                + "</function></tool_call>"
            return (block.hasPrefix("tool") ? "Done." : call).utf8
                .map { byte in Int32(byte) }
        }
        let session = driver(tape, nil)
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        let stored = try await reckoned(session, "x = 5")
        XCTAssertEqual(stored?.status, .done)
        session.webAccess.toggle()
        session.apply(ToolRoundTests.config)
        let tripled = try await reckoned(session, "x * 3")
        XCTAssertEqual(tripled?.text, "15",
                       "the web switch made a new calculator")
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        let fresh = try await reckoned(session, "x * 3")
        XCTAssertEqual(fresh?.status, .failed,
                       "a new chat kept the variables of the last one")
    }

    func testARunnerHearsTheLifeOfEachChat() async throws {
        let defaults = UserDefaults.standard
        let resumable = defaults.object(forKey: "flag.resumable")
        defer { defaults.set(resumable, forKey: "flag.resumable") }
        Flags.store("resumable", false)
        let diary = Diary()
        let tape = Tape(scripts: [], vocab: [:], markers: [])
        tape.reply = { _ in "Hi.".utf8.map { byte in Int32(byte) } }
        let session = driver(tape, ToolSet([Listener(diary: diary)]))
        await session.newChatEngine(ToolRoundTests.config) { _ in }
        let first = session.conversation
        _ = try await events(session, "one")
        await session.newChat(parking: first, ToolRoundTests.config) { _ in }
            .value
        await session.awaitPrimed()
        let second = session.conversation
        let resumed = await session.resumeParked(
            first, [Message(fromUser: true, text: "one"),
                    Message(fromUser: false, text: "Hi.")],
            ToolRoundTests.config) { _ in }
        XCTAssertEqual(resumed, .live)
        await session.trashed(first)
        await session.restored(first)
        await session.deleted(first)
        session.sweepRunners(keeping: [first])
        await session.awaitPrimed()
        let heard = await diary.heard
        XCTAssertEqual(heard, [
            "opened \(first)", "parked \(first)", "opened \(second)",
            "resumed \(first)", "trashed \(first)", "restored \(first)",
            "deleted \(first)"])
        let kept = await diary.kept
        XCTAssertTrue(kept.isSuperset(of: [first, session.conversation]))
    }

    func testAReplayedChatKeepsItsId() async throws {
        let runner = PageMaker(file: Session.attachments)
        let session = driver(tape(), runner)
        let id = UUID()
        let ok = await session.replay(
            [PlannedTurn(prompt: "q", answer: "a", soft: nil, images: [])],
            of: id, budget: 280, ToolRoundTests.config) { _ in }
        XCTAssertTrue(ok)
        _ = try await events(session, "one")
        XCTAssertEqual(runner.contexts.map { turn in turn.conversation }, [id])
    }
}
