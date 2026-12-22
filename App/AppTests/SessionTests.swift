import CoreGraphics
import Observation
import XCTest
@testable import Chat
import LLM

private final class MockBackend: Loom, Tokenizing, @unchecked Sendable {
    let eosId: Int32 = -1
    var eosIds: Set<Int32> { [eosId] }
    var bosToken: String { "" }
    var vocabCount: Int { 256 }
    var sampler: Sampler?
    private let scripts: [[Int32]]
    private let bytesOf: [Int32: [UInt8]]
    private var round = -1
    private var cursor = 0
    private(set) var pos = 0
    private var savedMark = 0
    private var serial = 0
    private var markSerial = -1
    private(set) var refusal: EngineError?
    var stopNextExtend = false
    var pauseOnExtend = false
    var pauseOnDecode = false
    private let lock = NSLock()
    private var paused = false
    private let gate = DispatchSemaphore(value: 0)
    private var stopped = false

    var isPaused: Bool {
        lock.lock()
        defer { lock.unlock() }
        return paused
    }

    private func pause() {
        lock.lock()
        paused = true
        lock.unlock()
        gate.wait()
    }

    init(scripts: [[Int32]], vocab: [Int32: [UInt8]]) {
        self.scripts = scripts
        self.bytesOf = vocab
    }

    func encode(_ text: String, addSpecial: Bool) -> [Int32] {
        text.utf8.map { byte in Int32(byte) }
    }

    func decodeBytes(_ ids: [Int32]) -> [UInt8] {
        ids.flatMap { id in bytesOf[id] ?? [] }
    }

    func decode(_ ids: [Int32]) -> String {
        String(decoding: decodeBytes(ids), as: UTF8.self)
    }

    func reset() {
        round += 1
        cursor = 1
        pos = 0
        stopped = false
    }

    func requestStop() { stopped = true }
    func shouldStop() -> Bool { stopped }

    private func script() -> [Int32] {
        round >= 0 && round < scripts.count ? scripts[round] : []
    }

    func extend(_ ids: [Int32]) -> Int32 {
        var out = eosId
        refusal = nil
        stopped = false
        if pauseOnExtend {
            pauseOnExtend = false
            pause()
        }
        if stopNextExtend || stopped {
            stopNextExtend = false
            refusal = .stopped
        } else {
            pos += ids.count
            let s = script()
            out = s.isEmpty ? eosId : s[0]
        }
        return out
    }

    func release() {
        lock.lock()
        let waiting = paused
        paused = false
        lock.unlock()
        if waiting { gate.signal() }
    }

    func decode(_ token: Int32) -> Int32 {
        refusal = nil
        if pauseOnDecode {
            pauseOnDecode = false
            pause()
        }
        let s = script()
        let out = cursor < s.count ? s[cursor] : eosId
        cursor += 1
        pos += 1
        return out
    }

    func attach(_ dir: URL) throws {}

    func export(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
    }

    struct Bookmark: Sendable {
        let serial: Int
        let pos: Int
        let mark: Int
        let saved: Int
    }

    func bookmark() -> Bookmark {
        serial += 1
        return Bookmark(serial: serial, pos: pos, mark: markSerial,
                        saved: savedMark)
    }

    func retain(from position: Int) {
        markSerial = serial
        savedMark = pos
    }

    func restore(_ b: Bookmark) {
        if b.serial == markSerial {
            round += 1
            cursor = 1
            pos = savedMark
        } else {
            pos = b.pos
            markSerial = b.mark
            savedMark = b.saved
        }
    }

    private var slots = Slots<Bookmark>()

    func mark() -> Int { slots.put(bookmark()) }

    func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }
}

private final class TestRunner: ToolRunner, @unchecked Sendable {
    let tools: [Tool]

    init(reply: String) {
        let spec = ToolSpec(
            name: "calculator", description: "evaluate math.",
            parametersJSON: "{\"type\":\"object\",\"properties\":"
                + "{\"expression\":{\"type\":\"string\"}}}")
        self.tools = [
            Tool(spec, look: ToolLook(label: "Calculator",
                                      symbol: "function")) { _, _ in
                ToolResult(reply)
            },
        ]
    }
}

func systemFirstTemplate(gen: String = "") -> String {
    "{%- if messages[0].role == 'system' -%}"
        + "<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n"
        + "{%- endif -%}"
        + "{%- for m in messages -%}"
        + "{%- if m.role != 'system' -%}"
        + "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        + "{%- endif -%}{%- endfor -%}"
        + "{%- if add_generation_prompt -%}<|im_start|>assistant\n" + gen
        + "{%- endif -%}"
}

@MainActor final class SessionDriverTests: XCTestCase {

    private let template = systemFirstTemplate()

    private func vocab(_ pairs: [(Int32, String)]) -> [Int32: [UInt8]] {
        var out: [Int32: [UInt8]] = [:]
        for (id, s) in pairs { out[id] = Array(s.utf8) }
        return out
    }

    private func driven(_ backend: MockBackend, runner: (any ToolRunner)? = nil)
        -> Session {
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        session.installBackend(Lane(engine: backend, tokenizer: backend),
                               template: template, vocabSize: 256,
                               presets: .greedy)
        session.toolRunnerOverride = runner
        let config = Session.SessionConfig(
            thinking: false, reasoningEffortRaw: "medium",
            reasoningEffortSlot: 1, thinkTokenCap: 200)
        session.makeSession(config) { _ in }
        return session
    }

    private func drain(_ events: AsyncStream<TurnEvent>) async -> [TurnEvent] {
        var out: [TurnEvent] = []
        for await event in events { out.append(event) }
        return out
    }

    private func finalOutcome(_ events: [TurnEvent])
        -> ChatSession.TurnOutcome? {
        var outcome: ChatSession.TurnOutcome? = nil
        if case .finished(let found, _) = events.last { outcome = found }
        return outcome
    }

    private func stoppedAtThePause(_ session: Session,
                                   _ backend: MockBackend) async throws
        -> [TurnEvent] {
        let sent = try XCTUnwrap(session.sendText(
            prompt: "count", display: "count", docs: [],
            thinkTokenCap: 200, thinkingActive: false))
        var collected: [TurnEvent] = []
        let consumer = Task { @MainActor in
            for await event in sent.events { collected.append(event) }
        }
        while !backend.isPaused { await Task.yield() }
        session.stop()
        backend.release()
        await consumer.value
        return collected
    }

    // A plain turn: the driver's sendText streams the model's answer as
    // `.answer` pieces and ends on `.finished(.answered, _)`.
    func testPlainTurnStreamsAnswerAndFinishes() async throws {
        let backend = MockBackend(scripts: [[1]],
                                  vocab: vocab([(1, "hello there")]))
        let session = driven(backend)
        let sent = session.sendText(prompt: "hi", display: "hi", docs: [],
                                    thinkTokenCap: 200, thinkingActive: false)
        let events = await drain(try XCTUnwrap(sent).events)
        let answer = events.compactMap { event -> String? in
            if case .answer(let piece) = event { return piece }
            return nil
        }.joined()
        XCTAssertEqual(answer, "hello there")
        let outcome = try XCTUnwrap(finalOutcome(events),
                                    "turn did not end on .finished")
        XCTAssertEqual(outcome, .answered)
    }

    // A turn stopped mid-prefill rolls back: `.finished(.stopped, _)` with
    // no answer pieces, the outcome the view model rolls its bubbles back on.
    func testStoppedTurnFinishesWithNoAnswer() async throws {
        let backend = MockBackend(
            scripts: [[1], [2]], vocab: vocab([(1, "one"), (2, "two")]))
        let session = driven(backend)
        _ = await drain(try XCTUnwrap(session.sendText(
            prompt: "first", display: "first", docs: [],
            thinkTokenCap: 200, thinkingActive: false)).events)
        backend.stopNextExtend = true
        let events = await drain(try XCTUnwrap(session.sendText(
            prompt: "second", display: "second", docs: [],
            thinkTokenCap: 200, thinkingActive: false)).events)
        let answered = events.contains { event in
            if case .answer = event { return true }
            return false
        }
        XCTAssertFalse(answered, "a rolled-back turn must yield no answer")
        let outcome = try XCTUnwrap(finalOutcome(events),
                                    "turn did not end on .finished")
        XCTAssertEqual(outcome, .stopped)
    }

    // An immediate EOS with no user stop ends answerless rather than
    // stopped, the outcome the view keeps the two bubbles for.
    func testEmptyDecodeEndsAnswerless() async throws {
        let backend = MockBackend(
            scripts: [[1], []], vocab: vocab([(1, "one")]))
        let session = driven(backend)
        _ = await drain(try XCTUnwrap(session.sendText(
            prompt: "first", display: "first", docs: [],
            thinkTokenCap: 200, thinkingActive: false)).events)
        let events = await drain(try XCTUnwrap(session.sendText(
            prompt: "second", display: "second", docs: [],
            thinkTokenCap: 200, thinkingActive: false)).events)
        let outcome = try XCTUnwrap(finalOutcome(events),
                                    "turn did not end on .finished")
        XCTAssertEqual(outcome, .answerless)
    }

    // A tool round reaches the event stream as `.toolRound`, resolved to
    // the advertised tool, before the final answer streams.
    func testToolRoundReachesTheEventStream() async throws {
        let call = "<tool_call><function=calculator>"
            + "<parameter=expression>2 + 2</parameter></function></tool_call>"
        let backend = MockBackend(
            scripts: [[1], [2]],
            vocab: vocab([(1, call), (2, "The answer is 4.")]))
        let session = driven(backend, runner: TestRunner(reply: "4"))
        let sent = session.sendText(prompt: "what is 2 + 2?",
                                    display: "what is 2 + 2?", docs: [],
                                    thinkTokenCap: 200, thinkingActive: false)
        let events = await drain(try XCTUnwrap(sent).events)
        let rounds = events.compactMap { event -> ToolRoundEvent? in
            if case .toolRound(let round) = event { return round }
            return nil
        }
        XCTAssertTrue(rounds.contains { round in
            round.resolved == "calculator"
        })
        let answer = events.compactMap { event -> String? in
            if case .answer(let piece) = event { return piece }
            return nil
        }.joined()
        XCTAssertEqual(answer, "The answer is 4.")
        let committed = await session.session!.committedCount
        let replayed = await session.session!.replayTokens
        XCTAssertLessThan(replayed, committed)
        XCTAssertGreaterThan(replayed, 0)
    }

    // A Stop raised while paused inside prefill (before any token decoded)
    func testStopMidPrefillRollsBackToFinished() async throws {
        let backend = MockBackend(scripts: [[1]], vocab: vocab([(1, "x")]))
        backend.pauseOnExtend = true
        let session = driven(backend)
        let collected = try await stoppedAtThePause(session, backend)
        let answered = collected.contains { event in
            if case .answer = event { return true }
            return false
        }
        XCTAssertFalse(answered, "a rolled-back turn must yield no answer")
        let outcome = try XCTUnwrap(finalOutcome(collected),
                                    "turn did not end on .finished")
        XCTAssertEqual(outcome, .stopped)
    }

    // A Stop raised AFTER text has streamed must keep it: only an empty
    // assistant message rolls back, so `.finished(.answered, _)` is expected.
    func testStopAfterAnswerStreamedKeepsTheAnswer() async throws {
        let backend = MockBackend(
            scripts: [[1, 2]], vocab: vocab([(1, "hello "), (2, "there")]))
        backend.pauseOnDecode = true
        let session = driven(backend)
        let collected = try await stoppedAtThePause(session, backend)
        let answer = collected.compactMap { event -> String? in
            if case .answer(let piece) = event { return piece }
            return nil
        }.joined()
        XCTAssertEqual(answer, "hello ")
        let cancelled = collected.contains { event in
            if case .cancelled = event { return true }
            return false
        }
        XCTAssertFalse(cancelled, "text already on screen must not be "
            + "attributed to a bare cancel")
        let outcome = try XCTUnwrap(finalOutcome(collected),
                                    "turn did not end on .finished")
        XCTAssertEqual(outcome, .answered)
    }

    func testVoiceRulesRideTheSystemTextWithTheToolsOn() {
        let backend = MockBackend(scripts: [], vocab: [:])
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        session.installBackend(Lane(engine: backend, tokenizer: backend),
                               template: template, vocabSize: 256,
                               presets: .greedy)
        session.toolRunnerOverride = TestRunner(reply: "4")
        let plain = Session.SessionConfig(
            thinking: true, reasoningEffortRaw: "medium",
            reasoningEffortSlot: 1, thinkTokenCap: 200)
        session.makeSession(plain) { _ in }
        XCTAssertTrue(session.systemText.hasPrefix("You are a bot."))
        XCTAssertFalse(session.systemText.contains("voice companion"))
        XCTAssertFalse(session.voiceRules)
        var voiced = plain
        voiced.voice = true
        session.makeSession(voiced) { _ in }
        XCTAssertTrue(session.systemText.hasPrefix("You are a bot."))
        XCTAssertTrue(session.systemText.hasSuffix("directly."))
        XCTAssertTrue(session.systemText.contains("exactly one sentence"))
        XCTAssertTrue(session.systemText.contains("Your tools are Calculator:"))
        XCTAssertTrue(session.voiceRules)
    }

    func testVoiceRulesNameEveryToolOnceAndNoToolsWhenThereAreNone() {
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(true)
        let set = ToolSet.standard(network: true, with: [NoteTools(
            memories: Memories(root: FileManager.default.temporaryDirectory),
            writes: false)])
        let rules = Session.voiceRules(
            tools: set.tools.map { tool in tool.look.label })
        SearchProvider.parallel.set(on)
        for label in ["Web Search", "URL Fetch", "Calculator", "Current Time",
                      "News", "Weather", "Wikipedia", "Note Search"] {
            XCTAssertEqual(rules.components(separatedBy: label).count, 2,
                           label)
        }
        XCTAssertTrue(rules.contains("Calculator, Web Search, Wikipedia, "
                                     + "URL Fetch"))
        XCTAssertFalse(Session.voiceRules(tools: []).contains("Your tools"))
        XCTAssertTrue(Session.voiceRules(tools: ["unknown_tool"])
            .contains("unknown_tool"))
    }

    func testMetaTaskClearingIsObservable() async throws {
        let backend = MockBackend(scripts: [[1]], vocab: vocab([(1, "hi")]))
        let session = driven(backend)
        _ = await drain(try XCTUnwrap(session.sendText(
            prompt: "hi", display: "hi", docs: [],
            thinkTokenCap: 200, thinkingActive: false)).events)
        session.runMetaTurns([.title]) { _ in }
        XCTAssertTrue(session.metaTaskRunning)
        await withCheckedContinuation {
            (k: CheckedContinuation<Void, Never>) in
            withObservationTracking {
                _ = session.metaTaskRunning
            } onChange: {
                k.resume()
            }
        }
        XCTAssertFalse(session.metaTaskRunning)
    }

}

@MainActor final class ReplayTests: XCTestCase {

    private let template = systemFirstTemplate()

    private let config = Session.SessionConfig(
        thinking: false, reasoningEffortRaw: "medium",
        reasoningEffortSlot: 1, thinkTokenCap: 200)

    private func driver() -> Session {
        let backend = MockBackend(scripts: [], vocab: [:])
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        session.installBackend(Lane(engine: backend, tokenizer: backend),
                               template: template, vocabSize: 256,
                               presets: .greedy)
        return session
    }

    func testAReplayLaysEachTurnAsItsDeltaOverThePrimedPrefix() async throws {
        let session = driver()
        await session.newChatEngine(config) { _ in }
        await session.awaitPrimed()
        let primed = await session.session!.committedCount
        XCTAssertGreaterThan(primed, 0)
        let turns = [
            PlannedTurn(prompt: "first", answer: "one", soft: nil, images: []),
            PlannedTurn(prompt: "second", answer: "two", soft: nil,
                        images: []),
        ]
        var rendered: [String] = []
        let ok = await session.replay(turns, budget: 280, config) { e in
            if e.kind == .render { rendered.append(e.text) }
        }
        XCTAssertTrue(ok)
        let first = "<|im_start|>user\nfirst<|im_end|>"
        let second = "<|im_start|>assistant\none<|im_end|>"
            + "<|im_start|>user\nsecond<|im_end|>"
        let gen = "<|im_start|>assistant"
        XCTAssertEqual(rendered, [first + gen, second + gen])
        let after = await session.session!.committedCount
        XCTAssertEqual(after, primed + first.utf8.count + second.utf8.count)
        let replayed = await session.session!.replayTokens
        XCTAssertEqual(replayed, first.utf8.count + second.utf8.count)
        let soft = await session.session!.hasSoftTurns
        XCTAssertFalse(soft)
    }

    private func user(_ text: String, soft: URL? = nil,
                      posters: Int = 0) -> Message {
        var m = Message(fromUser: true, text: text, soft: soft)
        m.posters = Array(repeating: try! ReplayTests.square(), count: posters)
        return m
    }

    private static func square() throws -> CGImage {
        let ctx = try XCTUnwrap(CGContext(
            data: nil, width: 4, height: 4, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        return try XCTUnwrap(ctx.makeImage())
    }

    private func answer(_ text: String) -> Message {
        Message(fromUser: false, text: text)
    }

    func testTextTurnsReplayAndAnUnansweredOneIsSkipped() {
        let plan = Session.plan(
            [user("a"), answer("A"), user("dropped"), answer(""),
             user("b"), answer("B")],
            loaded: "gemma-4-E4B", sees: true, stamps: [:])
        if case .replay(let turns) = plan {
            XCTAssertEqual(turns.map { t in t.prompt }, ["a", "b"])
            XCTAssertEqual(turns.map { t in t.answer }, ["A", "B"])
        } else {
            XCTFail("text turns must replay")
        }
    }

    func testAKinStampReplaysAndAForeignOneNamesItsModel() {
        let kept = URL(fileURLWithPath: "/tmp/kept.soft")
        let kin = Session.plan(
            [user("look", soft: kept), answer("A dog.")],
            loaded: "gemma-4-E4B-MTP", sees: true,
            stamps: [kept: "gemma-4-E4B.712cfb35"])
        if case .replay(let turns) = kin {
            XCTAssertEqual(turns.first?.soft, kept)
        } else {
            XCTFail("the MTP build shares the E4B towers")
        }
        let foreign = Session.plan(
            [user("look", soft: kept), answer("A dog.")],
            loaded: "gemma-4-E2B", sees: true,
            stamps: [kept: "gemma-4-E4B.712cfb35"])
        if case .needsModel(let name) = foreign {
            XCTAssertEqual(name, "gemma-4-E4B")
        } else {
            XCTFail("another family's rows need their model")
        }
        XCTAssertEqual(Session.stampModel("Qwen3.5-2B.2e65cddd"), "Qwen3.5-2B")
        XCTAssertEqual(Session.towerFamily("Qwen3.8-27B-IQ1_S"),
                       Session.towerFamily("Qwen3.8-27B-Q4_K_S"))
    }

    func testACancelledReplayStopsInsteadOfLayingOn() async throws {
        let backend = MockBackend(scripts: [], vocab: [:])
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        session.installBackend(Lane(engine: backend, tokenizer: backend),
                               template: template, vocabSize: 256,
                               presets: .greedy)
        let turns = (1 ... 3).map { i in
            PlannedTurn(prompt: "ask \(i)", answer: "answer \(i)",
                        soft: nil, images: [])
        }
        backend.pauseOnExtend = true
        let config = config
        let job = Task { @MainActor in
            await session.replay(turns, budget: 280, config) { _ in }
        }
        while !backend.isPaused { await Task.yield() }
        job.cancel()
        backend.release()
        let ok = await job.value
        XCTAssertFalse(ok, "a cancelled replay laid every turn and resumed")
    }

    func testAStampOfAModelWithNoCatalogSetNamesItsModel() {
        XCTAssertEqual(Session.stampModel("park-test.local"), "park-test")
        XCTAssertEqual(Session.stampModel("Qwen3.5-2B.2e65cddd"), "Qwen3.5-2B")
        XCTAssertEqual(Session.stampModel("Qwen3.5-2B"), "Qwen3.5-2B")
    }

    func testACancelledReplayEncodesNoFurtherPicture() async throws {
        let eyes = Ears()
        let picture = try ReplayTests.square()
        let turns = (0 ..< 3).map { _ in
            PlannedTurn(prompt: "look", answer: "A.", soft: nil,
                        images: [picture])
        }
        let job = Task.detached {
            try Session.materialized(turns, eyes, 280)
        }
        while eyes.looks.count == 0 { await Task.yield() }
        job.cancel()
        for _ in turns { eyes.gate.signal() }
        _ = await job.result
        XCTAssertEqual(eyes.looks.count, 1,
                       "a cancelled replay encoded each picture")
    }

    func testAProcessWithNoMemoryLimitHasNoHeadroom() {
        XCTAssertNil(MemoryFloor.headroom(0),
                     "0 is no limit, not 0 bytes left")
        XCTAssertEqual(MemoryFloor.headroom(300 << 20), 300 << 20)
    }

    func testATypedMessageThatBeginsAsASpokenOneReplays() {
        let typed = Session.plan(
            [user("Spoken, like a true poet."), answer("Yes.")],
            loaded: "gemma-4-E4B", sees: true, stamps: [:])
        if case .replay = typed {} else {
            XCTFail("a typed message reads as a spoken one, with no replay")
        }
    }

    func testWhatWasNotKeptReadsOnly() {
        let missing = URL(fileURLWithPath: "/tmp/gone.soft")
        let gone = Session.plan([user("look", soft: missing), answer("A.")],
                                loaded: "gemma-4-E4B", sees: true, stamps: [:])
        if case .readOnly = gone {} else { XCTFail("a lost file reads only") }
        let spoken = Session.plan([user("Spoken, 4.2s"), answer("Hi.")],
                                  loaded: "gemma-4-E4B", sees: true,
                                  stamps: [:])
        if case .readOnly = spoken {} else { XCTFail("speech reads only") }
        let clip = Session.plan([user("watch", posters: 1), answer("Dogs.")],
                                loaded: "gemma-4-E4B", sees: true, stamps: [:])
        if case .readOnly = clip {} else { XCTFail("a clip reads only") }
        let empty = Session.plan([user("a"), answer("")],
                                 loaded: "gemma-4-E4B", sees: true, stamps: [:])
        if case .readOnly = empty {} else { XCTFail("nothing to lay") }
    }

}

struct ByteMarks {
    struct Bookmark: Sendable {
        let serial: Int
        let pos: Int
        let marked: Int
        let mark: Int
    }

    var at = 0
    private var marked = 0
    private var serial = 0
    private var markSerial = -1

    mutating func bookmark() -> Bookmark {
        serial += 1
        return Bookmark(serial: serial, pos: at, marked: marked,
                        mark: markSerial)
    }

    mutating func retain() {
        marked = at
        markSerial = serial
    }

    mutating func restore(_ b: Bookmark) {
        if b.serial == markSerial {
            at = marked
        } else {
            at = b.pos
            marked = b.marked
            markSerial = b.mark
        }
    }
}

final class LaneBackend: Loom, Tokenizing, @unchecked Sendable {
    let eosId: Int32 = -1
    var eosIds: Set<Int32> { [eosId] }
    var bosToken: String { "" }
    var vocabCount: Int { 256 }
    var sampler: Sampler?
    private let lock = NSLock()
    private var inside = 0
    private var overlaps = 0
    private var marks = ByteMarks()
    private var fed: [UInt8] = []
    private var holding = false
    private var held = false
    private var answers = false
    private let gate = DispatchSemaphore(value: 0)
    private var heard: (@Sendable (String) -> Void)?

    static let note = ConversationNote(
        conversation: UUID(), title: "A walk",
        asked: ["where do I walk the dog"], concludes: true)

    var crossed: Int { lock.withLock { overlaps } }

    var isHeld: Bool { lock.withLock { held } }

    func holdNextExtend() { lock.withLock { holding = true } }

    func answer() { lock.withLock { answers = true } }

    func reached() async -> Bool {
        let deadline = Date().addingTimeInterval(5)
        while !isHeld && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(2))
        }
        return isHeld
    }

    func onFeed(_ hook: @escaping @Sendable (String) -> Void) {
        lock.withLock { heard = hook }
    }

    func release() {
        let waiting = lock.withLock { () -> Bool in
            let w = held
            held = false
            return w
        }
        if waiting { gate.signal() }
    }

    private func hold() {
        let wanted = lock.withLock { () -> Bool in
            let w = holding
            holding = false
            held = w
            return w
        }
        if wanted { gate.wait() }
    }

    var fedText: String {
        lock.withLock { String(decoding: fed, as: UTF8.self) }
    }

    func forget() { lock.withLock { fed = [] } }

    private func guarded<T>(_ body: () throws -> T) rethrows -> T {
        lock.withLock {
            inside += 1
            if inside > 1 { overlaps += 1 }
        }
        usleep(200)
        defer { lock.withLock { inside -= 1 } }
        return try body()
    }

    func encode(_ text: String, addSpecial: Bool) -> [Int32] {
        text.utf8.map { byte in Int32(byte) }
    }

    func decodeBytes(_ ids: [Int32]) -> [UInt8] {
        ids.flatMap { id in id >= 0 && id < 256 ? [UInt8(id)] : [] }
    }

    func decode(_ ids: [Int32]) -> String {
        String(decoding: decodeBytes(ids), as: UTF8.self)
    }

    var pos: Int { guarded { lock.withLock { marks.at } } }

    func reset() {
        guarded { lock.withLock { marks.at = 0 } }
    }

    func extend(_ ids: [Int32]) -> Int32 {
        hold()
        guarded {
            lock.withLock {
                marks.at += ids.count
                fed += ids.map { id in UInt8(truncatingIfNeeded: id) }
            }
        }
        let hook = lock.withLock { heard }
        hook?(decode(ids))
        return lock.withLock { answers } ? 65 : eosId
    }

    func decode(_ token: Int32) -> Int32 {
        guarded { lock.withLock { marks.at += 1 } }
        return eosId
    }

    func bookmark() -> ByteMarks.Bookmark {
        guarded { lock.withLock { marks.bookmark() } }
    }

    func retain(from position: Int) {
        guarded { lock.withLock { marks.retain() } }
    }

    func restore(_ b: ByteMarks.Bookmark) {
        guarded { lock.withLock { marks.restore(b) } }
    }

    private var slots = Slots<ByteMarks.Bookmark>()

    func mark() -> Int {
        let b = bookmark()
        return lock.withLock { slots.put(b) }
    }

    func back(_ slot: Int) {
        if let b = lock.withLock({ slots.get(slot) }) { restore(b) }
    }

    func attach(_ dir: URL) throws {
        try guarded { throw EngineError.missingModel("lane") }
    }

    func detach() { guarded {} }
}

final class Ears: Senses, @unchecked Sendable {
    let modalities: Modalities
    let audioSampleRate = 16000.0
    let maxAudioSeconds = 30.0
    let looks = Calls()
    let gate = DispatchSemaphore(value: 0)

    init(seeing: Bool = false) {
        modalities = Modalities(images: seeing, audio: true, video: seeing)
    }

    func image(_ data: Data, budget: Int) throws -> Attached {
        looks.bump()
        gate.wait()
        return Attached()
    }

    func audio(_ pcm: [Float]) throws -> [SoftSpan] { [] }

    func audio(url: URL) async throws -> [SoftSpan] { [] }

    func video(url: URL, budget: Int,
               onFrame: ((CGImage, Double) -> Void)?) async throws
        -> Attached { Attached() }

    @MainActor static func give(_ session: Session) { session.media = Ears() }
}

private struct SplitMix {
    private var state: UInt64

    init(_ seed: UInt64) { state = seed }

    mutating func below(_ n: Int) -> Int {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Int((z ^ (z >> 31)) % UInt64(n))
    }
}

@MainActor final class SessionLaneTests: XCTestCase {

    private let template = systemFirstTemplate(
        gen: "{%- if enable_thinking -%}<think>{%- endif -%}")

    private func config(_ thinking: Bool) -> Session.SessionConfig {
        Session.SessionConfig(thinking: thinking, reasoningEffortRaw: "medium",
                              reasoningEffortSlot: 1, thinkTokenCap: 200)
    }

    private func laned(_ backend: LaneBackend) -> Session {
        let session = Session(modelName: "lane-test",
                              systemPrompt: "You are a bot.")
        session.installBackend(Lane(engine: backend, tokenizer: backend),
                               template: template, vocabSize: 256,
                               presets: .greedy)
        session.makeSession(config(false)) { _ in }
        return session
    }

    private func turn(_ session: Session, thinks: Bool = false)
        -> Task<Void, Never> {
        let sent = session.sendText(prompt: "hi", display: "hi", docs: [],
                                    thinkTokenCap: 200, thinkingActive: thinks)
        let events = sent?.events ?? AsyncStream { k in k.finish() }
        return Task { @MainActor in
            for await _ in events {}
        }
    }

    private func fire(_ op: Int, _ session: Session, _ rng: inout SplitMix,
                      _ want: inout Bool, _ waits: inout [Task<Void, Never>]) {
        switch op {
        case 0:
            let asked = rng.below(2) == 1
            let leaving = rng.below(2) == 1 ? UUID() : nil
            waits.append(session.newChat(parking: leaving, config(asked)) {
                _ in
            })
            want = asked && session.modelSupportsThinking
        case 1:
            want = rng.below(2) == 1
            session.apply(config(want))
        case 2:
            var other = config(want)
            other.reasoningEffortRaw = rng.below(2) == 1 ? "high" : "low"
            session.apply(other)
        case 3:
            session.webAccess.toggle()
            session.apply(config(want))
        case 4:
            session.primeSession(resetFirst: true)
        case 5:
            waits.append(turn(session, thinks: want))
        case 6:
            session.runMetaTurns([.title, .followup]) { _ in }
        case 7:
            session.stop()
        case 8:
            var other = config(want)
            other.drafts = rng.below(2) == 1
            waits.append(session.apply(other))
        default:
            let id = UUID()
            waits.append(Task { await session.parkCurrent(id) })
        }
    }

    private func shuffled(_ seed: UInt64) async {
        let backend = LaneBackend()
        let session = laned(backend)
        session.primeSession()
        XCTAssertTrue(session.modelSupportsThinking)
        var rng = SplitMix(seed)
        var want = false
        var waits: [Task<Void, Never>] = []
        for _ in 0 ..< 48 {
            fire(rng.below(10), session, &rng, &want, &waits)
            for _ in 0 ..< rng.below(4) { await Task.yield() }
        }
        for wait in waits { await wait.value }
        await session.awaitPrimed()
        await session.awaitMeta()
        backend.forget()
        let set = await session.session?.settings.thinking
        XCTAssertEqual(set, want, "seed \(seed): a setting was lost")
        await turn(session, thinks: want).value
        XCTAssertEqual(backend.crossed, 0, "seed \(seed): the engine was "
            + "driven by two operations at once")
        XCTAssertEqual(backend.fedText.contains("<think>"), want,
                       "seed \(seed): the last thinking setting lost")
    }

    func testEveryEngineChangeRunsInOneLaneAndTheLastSettingWins() async {
        for seed in UInt64(1) ... 16 {
            await shuffled(seed)
        }
    }

    func testTheWebSwitchReachesAnEmptyChatAndWaitsInAStartedOne() async {
        let backend = LaneBackend()
        let session = laned(backend)
        session.primeSession()
        await session.awaitPrimed()
        let online = session.systemText
        session.webAccess.toggle()
        await session.apply(config(false)).value
        let offline = session.systemText
        XCTAssertNotEqual(online, offline,
                          "an empty chat kept the text of the old switch")
        XCTAssertFalse(session.priming)
        await turn(session).value
        XCTAssertTrue(backend.fedText.contains(offline))
        session.webAccess.toggle()
        await session.apply(config(false)).value
        XCTAssertEqual(session.systemText, offline,
                       "a chat with a message was made again")
        XCTAssertEqual(backend.crossed, 0)
    }

    private func answered() async throws -> (LaneBackend, Session) {
        let backend = LaneBackend()
        let session = laned(backend)
        backend.answer()
        session.primeSession()
        await turn(session).value
        await session.memories.awaitOpen()
        try XCTSkipUnless(session.memories.isOpen, "no encoder pack")
        return (backend, session)
    }

    func testAMessageThatWaitsForATitleSkipsTheNoteAfterIt() async throws {
        let (backend, session) = try await answered()
        for hurries in [false, true] {
            backend.forget()
            backend.holdNextExtend()
            session.runMetaTurns([.title, .note(LaneBackend.note)]) { _ in }
            let reached = await backend.reached()
            XCTAssertTrue(reached, "no title was asked")
            if hurries { session.hurryMeta() }
            backend.release()
            await session.awaitMeta()
            XCTAssertEqual(backend.fedText.contains("episode note"), !hurries)
        }
        XCTAssertEqual(backend.crossed, 0)
    }

    func testANoteCutByAMessageIsWrittenBeforeTheChatIsLeft() async throws {
        let (backend, session) = try await answered()
        backend.holdNextExtend()
        session.runMetaTurns([.note(LaneBackend.note)]) { _ in }
        let reached = await backend.reached()
        XCTAssertTrue(reached, "no note was asked")
        session.hurryMeta()
        backend.release()
        await session.awaitPrimed()
        backend.forget()
        await session.newChat(parking: nil, config(false)) { _ in }.value
        await session.awaitPrimed()
        XCTAssertTrue(backend.fedText.contains("episode note"),
                      "the chat was left and the cut note was not written")
        await session.memories.deleteForever(
            ConversationNote.id(LaneBackend.note.conversation))
        XCTAssertEqual(backend.crossed, 0)
    }

    func testATurnWithASoundFileDoesNotReplayAsText() async throws {
        let session = laned(LaneBackend())
        Ears.give(session)
        let clip = ClipAttachment(
            name: "Audio1", file: "a.wav",
            url: URL(fileURLWithPath: "/tmp/lane-test-a.wav"),
            isVideo: false, thumbnail: nil)
        let sent = try XCTUnwrap(session.sendSoft(
            typed: "what is this", display: "what is this", images: [],
            clips: [clip], docs: [], budget: 280, labelled: true,
            placeholder: false, thinkTokenCap: 200, thinkingActive: false))
        for await _ in sent.events {}
        let plan = Session.plan(
            [sent.asked, Message(fromUser: false, text: "A song.")],
            loaded: "lane-test", sees: true, stamps: [:])
        if case .readOnly = plan {} else {
            XCTFail("a turn with a sound file replays as a text turn")
        }
    }

    func testATurnStoppedBeforeItEntersTheEngineNeverEntersIt() async throws {
        let backend = LaneBackend()
        let session = laned(backend)
        let chat = try XCTUnwrap(session.session)
        let late = expectation(description: "the stopped turn fed the engine")
        late.isInverted = true
        backend.onFeed { text in
            if text.contains("user\nhi") { late.fulfill() }
        }
        backend.holdNextExtend()
        await chat.primeOrCook(at: FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString))
        while !backend.isHeld { await Task.yield() }
        let sent = try XCTUnwrap(session.sendText(
            prompt: "hi", display: "hi", docs: [], thinkTokenCap: 200,
            thinkingActive: false))
        var collected: [TurnEvent] = []
        let consumer = Task { @MainActor in
            for await event in sent.events { collected.append(event) }
        }
        session.stop()
        backend.release()
        await consumer.value
        await fulfillment(of: [late], timeout: 1)
        var outcome: ChatSession.TurnOutcome? = nil
        if case .finished(let found, _) = collected.last { outcome = found }
        XCTAssertEqual(outcome, .stopped)
        XCTAssertEqual(backend.crossed, 0)
    }

}
