import XCTest
@testable import LLM

final class GlimmerWireTests: XCTestCase {

    static func template() throws -> String {
        try String(contentsOf: fixture("muse-glimmer-chat-template.jinja"),
                   encoding: .utf8)
    }

    static let tools = [
        ToolSpec(name: "calculator", description: "Evaluate an expression.",
                 parametersJSON: "{\"type\": \"object\", \"properties\": "
                    + "{\"expression\": {\"type\": \"string\", "
                    + "\"description\": \"The expression.\"}}, "
                    + "\"required\": [\"expression\"]}"),
        ToolSpec(name: "clock", description: "Tell the time.",
                 parametersJSON: "{\"type\": \"object\", \"properties\": {}}"),
        ToolSpec(name: "ping", description: "", parametersJSON: "{}"),
    ]

    static let system = AgentMessage(role: "system",
                                     content: "You are helpful.")
    static let two = AgentToolCall(name: "calculator", arguments: [
        ToolArg(name: "expression", value: "2 + 2")])
    static let noon = AgentToolCall(name: "clock", arguments: [])
    static let typed = AgentToolCall(name: "plot", arguments: [
        ToolArg(name: "count", typed: .number(3)),
        ToolArg(name: "grid", typed: .bool(true)),
        ToolArg(name: "label", typed: .null),
        ToolArg(name: "points", typed: .array([.number(1), .number(2)])),
        ToolArg(name: "style", typed: .object(["a": .string("x"),
                                               "b": .number(2)])),
        ToolArg(name: "title", value: "a <|b|> c")])

    static let history = ThoughtHistoryTests.chat

    typealias Case = (name: String, messages: [AgentMessage],
                      tools: [ToolSpec], effort: String?)

    static func plain(_ role: String, _ content: String) -> AgentMessage {
        AgentMessage(role: role, content: content)
    }

    static func rounds() -> [Case] {
        let asked = plain("user", "What is 2 + 2?")
        let four = AgentMessage(role: "tool", content: "4",
                                name: "calculator")
        return [
            ("tool-round", [
                system, asked,
                AgentMessage(role: "assistant", content: "",
                             toolCalls: [two], reasoning: "I add."),
                four], tools, nil),
            ("parallel-calls", [
                system, plain("user", "Sum and time?"),
                AgentMessage(role: "assistant", content: "Let me check.",
                             toolCalls: [two, noon], reasoning: "Two."),
                four,
                AgentMessage(role: "tool", content: "12:00", name: "clock"),
                plain("assistant", "4, at noon."),
                plain("user", "Thanks")], tools, nil),
            ("call-with-no-thought", [
                asked,
                AgentMessage(role: "assistant", content: "",
                             toolCalls: [two]),
                four], tools, nil),
            ("typed-arguments", [
                plain("user", "Plot"),
                AgentMessage(role: "assistant", content: "",
                             toolCalls: [typed]),
                AgentMessage(role: "tool", content: "done\n<|eot|>",
                             name: "plot"),
                plain("assistant", "Done.")], [], nil),
        ]
    }

    static func cases() -> [Case] {
        let hi = plain("user", "Hi")
        let seen = AgentMessage(
            role: "user", content: "", contentParts: [
                .text("Picture 1: "), .image, .text("Picture 2: "), .image,
                .text("Compare them.")])
        let chats: [Case] = [
            ("bare", [hi], [], nil),
            ("system", [system, hi], [], nil),
            ("tools", [system, hi], tools, nil),
            ("thought-in-history", history, [], nil),
            ("two-images", [seen], [], nil),
            ("escapes", [
                plain("system", "Reasoning effort is yours."),
                plain("user", "a <|eot|> b <image> c <video> d")], [], nil),
        ]
        let efforts: [Case] = ["low", "medium", "high", "xhigh"].map { level in
            ("effort-" + level, [hi], [], level)
        }
        return chats + rounds() + efforts
    }

    static func render(_ messages: [AgentMessage], tools: [ToolSpec] = [],
                       effort: String? = nil, generation: Bool = true,
                       keep: Bool? = nil, now: Date = fixtureDay) throws
        -> String {
        try renderPrompt(template: try template(), messages: messages,
                         tools: tools, addGenerationPrompt: generation,
                         enableThinking: true, reasoningEffort: effort,
                         bosToken: "<BOS>", preserveThinking: keep, now: now)
    }

    func testEachRenderEqualsTheRenderOfJinja2() throws {
        for row in GlimmerWireTests.cases() {
            let want = try String(
                contentsOf: fixture("muse-glimmer/\(row.name).txt"),
                encoding: .utf8)
            let got = try GlimmerWireTests.render(
                row.messages, tools: row.tools, effort: row.effort)
            XCTAssertTrue(got == want, row.name + ": "
                          + firstDifference(got, want))
        }
    }

    func testTheTurnByTurnRenderEqualsTheWholeRender() throws {
        let chat = GlimmerWireTests.history
        let users = chat.indices.filter { at in chat[at].role == "user" }
        let lead = try GlimmerWireTests.render([], generation: false)
        var parts = try GlimmerWireTests.render(
            Array(chat[...users[0]]), generation: false)
        for (from, to) in zip(users, users.dropFirst()) {
            let part = try GlimmerWireTests.render(
                Array(chat[(from + 1)...to]), generation: to == users.last)
            XCTAssertTrue(part.hasPrefix(lead))
            parts += part.dropFirst(lead.count)
        }
        let whole = try GlimmerWireTests.render(chat)
        XCTAssertTrue(parts == whole, firstDifference(parts, whole))
    }

    func testTheTemplateAlwaysKeepsAnEarlierThought() throws {
        let template = try GlimmerWireTests.template()
        XCTAssertNil(templateKeepsThoughts(template))
        let dropped = try GlimmerWireTests.render(
            GlimmerWireTests.history, keep: false)
        XCTAssertTrue(dropped.contains("first thought, two and two"))
        XCTAssertTrue(dropped.contains("second thought, three and three"))
    }

    private final class Clock: @unchecked Sendable {
        private let lock = NSLock()
        private var at = fixtureDay

        var now: Date {
            lock.lock()
            defer { lock.unlock() }
            return at
        }

        func pass(days: Int) {
            lock.lock()
            at = at.addingTimeInterval(Double(days) * 86400)
            lock.unlock()
        }
    }

    private func said(_ stream: AsyncStream<String>) async -> String {
        var out = ""
        for await piece in stream { out += piece }
        return out
    }

    func testAChatKeepsItsDateOverMidnightAndANewChatTakesTheNewDate()
        async throws {
        let answers: [Int32: [UInt8]] = [
            1001: Array(" to=user<|message|>Yes.".utf8)]
        let backend = Tape(scripts: [], vocab: answers)
        backend.reply = { _ in [1001] }
        let clock = Clock()
        let session = ChatSession(
            backend: Lane(engine: backend, tokenizer: backend),
            template: try GlimmerWireTests.template(),
            system: "You are a bot.", vocabSize: 256,
            clock: { clock.now })
        let stamp = await session.precookStamp
        _ = await said(session.reply("first"))
        clock.pass(days: 1)
        _ = await said(session.reply("second"))
        let later = await session.precookStamp
        XCTAssertEqual(stamp, later, "the first block moved at midnight")
        let kv = backend.kvText
        XCTAssertEqual(kv.components(separatedBy: "Current date:").count, 2,
                       "the first block was laid again: \(kv)")
        XCTAssertTrue(kv.contains("Current date: 2026-12-21."), kv)
        XCTAssertTrue(kv.contains("<|message|>second<|eot|>"), kv)
        XCTAssertEqual(backend.resets, 1, "the second day laid the chat again")
        await session.reset()
        _ = await said(session.reply("third"))
        XCTAssertTrue(backend.kvText.contains("Current date: 2026-12-22."),
                      backend.kvText)
        let fresh = await session.precookStamp
        XCTAssertNotEqual(stamp, fresh)
    }

    func testDerivesTheWireOfTheTemplate() throws {
        let t = try GlimmerWireTests.template()
        let w = ChatWire.derive(t)
        XCTAssertEqual(w.header, "<|start|>")
        XCTAssertEqual(w.lead, "assistant")
        XCTAssertEqual(w.reasoningOpen, "assistant to=self<|message|>")
        XCTAssertEqual(w.reasoningClose, "<|eom|>")
        XCTAssertEqual(w.answerOpen, "assistant to=user<|message|>")
        XCTAssertEqual(w.answerClose, "<|eot|>")
        XCTAssertEqual(w.headEnd, "<|message|>")
        XCTAssertEqual(w.toolCallOpen, "<atem:function_calls>")
        XCTAssertEqual(w.toolCallClose, "</atem:function_calls>")
        XCTAssertEqual(w.turnOpen, "<|start|>user<|message|>")
        XCTAssertEqual(w.turnClose, "<|eot|>")
        XCTAssertTrue(w.nameLeads && w.segmented && w.derivedReasoning)
        XCTAssertTrue(w.reasons(template: t))
        XCTAssertFalse(w.startsInReasoning(genPrompt: "<|start|>assistant",
                                           enabled: true))
        XCTAssertEqual(w.led("<|eot|><|start|>assistant"), "assistant")
        XCTAssertEqual(w.led("<|start|>assistant to=user<|message|>"), "")
    }

    func testAnInvokeBlockIsReadWithEachParameterAsItIs() {
        let body = "\n<atem:invoke name=\"note\">\n"
            + "<atem:parameter name=\"title\"> Two\nlines\n</atem:parameter>\n"
            + "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n"
            + "</atem:invoke>\n"
        let call = Tools.parse(Substring(body))
        XCTAssertEqual(call?.functionName, "note")
        XCTAssertEqual(call?.params, [
            ToolArg(name: "title", value: " Two\nlines\n"),
            ToolArg(name: "tags", value: "[\"a\", \"b\"]")])
        XCTAssertEqual(Tools.openName("\n<atem:invoke name=\"note\">\n<at"),
                       "note")
        XCTAssertNil(Tools.parse(Substring("\n<atem:invoke>\n")))
    }

    private static let pieces: [(Int32, String)] = [
        (1900, "<|start|>"), (1901, "<|message|>"), (1902, "<|eom|>"),
        (1903, "<atem:function_calls>"), (1904, "</atem:function_calls>"),
        (1905, "assistant"), (1910, " to=self"), (1911, " to=user"),
        (1912, " to=commentary"), (1913, " to=calculator"),
        (1914, " to=clock"),
        (1920, "\n<atem:invoke name=\"calculator\">\n<atem:parameter "
            + "name=\"expression\">2 + 2</atem:parameter>\n</atem:invoke>\n"),
        (1921, "\n<atem:invoke name=\"clock\">\n</atem:invoke>\n"),
    ]
    private static let thought: [Int32] = [1910, 1901, 1001, 1902, 1900, 1905]
    private static let add: [Int32] = [1913, 1901, 1903, 1920, 1904]
    private static let time: [Int32] = [1914, 1901, 1903, 1921, 1904]
    private static let more: [Int32] = [1902, 1900, 1905]
    private static let sum = "<|start|>assistant to=calculator<|message|>"
        + "<atem:function_calls>\n<atem:invoke name=\"calculator\">\n"
        + "<atem:parameter name=\"expression\">2 + 2</atem:parameter>\n"
        + "</atem:invoke>\n</atem:function_calls><|eot|>"
        + "<|start|>tool calculator<|message|>"
        + "<tool_output name=\"calculator\">\n4\n</tool_output><|eot|>"

    private final class Ran: ToolRunner, @unchecked Sendable {
        private let lock = NSLock()
        private var seen: [String] = []

        var calls: [String] { lock.withLock { seen } }

        var tools: [Tool] {
            GlimmerWireTests.tools.map { spec in
                Tool(spec) { args, _ in
                    let given = args.map { a in " " + a.name + "=" + a.value }
                    self.lock.withLock {
                        self.seen.append(spec.name + given.joined())
                    }
                    return ToolResult(spec.name == "clock" ? "12:00" : "4")
                }
            }
        }
    }

    private final class Words: @unchecked Sendable {
        private let lock = NSLock()
        private var all = ""

        var text: String { lock.withLock { all } }

        func add(_ piece: String) { lock.withLock { all += piece } }
    }

    private var seams = 0

    override func setUp() { seams = ChatSession.seamCount }

    override func tearDown() {
        XCTAssertEqual(ChatSession.seamCount, seams, "a turn left a seam")
    }

    private func tape(_ scripts: [[Int32]],
                      _ words: [(Int32, String)]) -> Tape {
        var vocab: [Int32: [UInt8]] = [:]
        for (id, text) in GlimmerWireTests.pieces + words {
            vocab[id] = Array(text.utf8)
        }
        return Tape(scripts: scripts, vocab: vocab)
    }

    private func chat(_ backend: Tape, thinking: Bool = true,
                      runner: Ran? = nil) throws -> ChatSession {
        ChatSession(backend: backend,
                    template: try GlimmerWireTests.template(),
                    system: "You are a bot.", vocabSize: 256,
                    enableThinking: thinking, runner: runner)
    }

    private func heard(_ session: ChatSession, _ ask: String) async
        -> (thought: String, answer: String) {
        let thought = Words()
        let answer = await said(session.reply(
            ask, onReasoning: { piece in thought.add(piece) }))
        return (thought.text, answer)
    }

    func testAThoughtThenAnAnswerAreTwoPartsAndTheThoughtStays()
        async throws {
        let backend = tape(
            [GlimmerWireTests.thought + [1911, 1901, 1002],
             [1911, 1901, 1003]],
            [(1001, "plan"), (1002, "The sum is 12."), (1003, "Yes.")])
        let session = try chat(backend)
        let first = await heard(session, "go")
        XCTAssertEqual(first.thought, "plan")
        XCTAssertEqual(first.answer, "The sum is 12.")
        let next = await heard(session, "sure?")
        XCTAssertEqual(next.thought, "")
        XCTAssertEqual(next.answer, "Yes.")
        let kv = backend.longestText
        XCTAssertTrue(kv.contains(
            "<|start|>user<|message|>go<|eot|>"
            + "<|start|>assistant to=self<|message|>plan<|eom|>"
            + "<|start|>assistant to=user<|message|>The sum is 12.<|eot|>"
            + "<|start|>user<|message|>sure?<|eot|>"
            + "<|start|>assistant to=user<|message|>Yes."), kv)
        XCTAssertEqual(kv.components(separatedBy: "# Valid recip").count, 2,
                       "the first block was laid again: \(kv)")
    }

    func testAnAnswerAloneHasNoHeaderInItsText() async throws {
        let named = tape([[1911, 1901, 1001]], [(1001, "Yes.")])
        let first = await heard(try chat(named), "sure?")
        XCTAssertEqual(first.answer, "Yes.")
        XCTAssertEqual(first.thought, "")
        let bare = tape([[1901, 1001]], [(1001, "No.")])
        let second = await heard(try chat(bare, thinking: false), "sure?")
        XCTAssertEqual(second.answer, "No.")
    }

    func testAThoughtComesWithTheThinkingOff() async throws {
        let backend = tape(
            [GlimmerWireTests.thought + [1911, 1901, 1002]],
            [(1001, "plan"), (1002, "The sum is 12.")])
        let got = await heard(try chat(backend, thinking: false), "go")
        XCTAssertEqual(got.thought, "plan")
        XCTAssertEqual(got.answer, "The sum is 12.")
        XCTAssertTrue(backend.longestText.contains(
            "Reasoning strength: 512."), backend.longestText)
    }

    func testAToolCallAfterAThoughtRunsAndIsLaidAsTheTemplateLaysIt()
        async throws {
        let backend = tape(
            [GlimmerWireTests.thought + GlimmerWireTests.add + [1902],
             [1911, 1901, 1002]],
            [(1001, "I add."), (1002, "The answer is 4.")])
        let runner = Ran()
        let got = await heard(try chat(backend, runner: runner),
                              "what is 2 + 2?")
        XCTAssertEqual(runner.calls, ["calculator expression=2 + 2"])
        XCTAssertEqual(got.thought, "I add.")
        XCTAssertEqual(got.answer, "The answer is 4.")
        let kv = backend.longestText
        XCTAssertTrue(kv.contains(
            "<|start|>assistant to=self<|message|>I add.<|eom|>"
            + GlimmerWireTests.sum
            + "<|start|>assistant to=user<|message|>The answer is 4."), kv)
        XCTAssertTrue(kv.contains("// Function schemas\n{\"name\": "
                                  + "\"calculator\""), kv)
    }

    func testAToolCallWithNoThoughtRuns() async throws {
        let backend = tape([GlimmerWireTests.add, [1911, 1901, 1002]],
                           [(1002, "The answer is 4.")])
        let runner = Ran()
        let got = await heard(try chat(backend, runner: runner),
                              "what is 2 + 2?")
        XCTAssertEqual(runner.calls, ["calculator expression=2 + 2"])
        XCTAssertEqual(got.thought, "")
        XCTAssertEqual(got.answer, "The answer is 4.")
        XCTAssertTrue(backend.longestText.contains(
            "what is 2 + 2?<|eot|>" + GlimmerWireTests.sum
            + "<|start|>assistant to=user<|message|>The answer is 4."),
            backend.longestText)
    }

    func testTheSecondOfTwoCallsRunsInTheNextRound() async throws {
        let backend = tape(
            [GlimmerWireTests.add + GlimmerWireTests.more
                + GlimmerWireTests.time,
             GlimmerWireTests.time, [1911, 1901, 1002]],
            [(1002, "4, at noon.")])
        let runner = Ran()
        let got = await heard(try chat(backend, runner: runner),
                              "sum and time?")
        XCTAssertEqual(runner.calls, ["calculator expression=2 + 2",
                                      "clock"])
        XCTAssertEqual(got.answer, "4, at noon.")
        let kv = backend.longestText
        XCTAssertTrue(kv.contains(
            GlimmerWireTests.sum
            + "<|start|>assistant to=clock<|message|><atem:function_calls>"
            + "\n<atem:invoke name=\"clock\">\n</atem:invoke>\n"
            + "</atem:function_calls><|eot|><|start|>tool clock<|message|>"
            + "<tool_output name=\"clock\">\n12:00\n</tool_output><|eot|>"
            + "<|start|>assistant to=user<|message|>4, at noon."), kv)
    }

    func testACommentBeforeACallIsTextOfTheReply() async throws {
        let backend = tape(
            [[1912, 1901, 1001] + GlimmerWireTests.more
                + GlimmerWireTests.add,
             [1911, 1901, 1002]],
            [(1001, "Let me check."), (1002, "It is 4.")])
        let runner = Ran()
        let got = await heard(try chat(backend, runner: runner),
                              "what is 2 + 2?")
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertTrue(got.answer.hasPrefix("Let me check."), got.answer)
        XCTAssertTrue(got.answer.hasSuffix("It is 4."), got.answer)
        XCTAssertFalse(got.answer.contains("to="), got.answer)
        XCTAssertTrue(backend.longestText.contains(
            "<|start|>assistant to=commentary<|message|>Let me check.<|eom|>"
            + GlimmerWireTests.sum), backend.longestText)
    }

    func testATitleTurnStartsInTheAnswer() async throws {
        let backend = tape(
            [[1911, 1901, 1001], [1002]],
            [(1001, "The sky scatters blue light."),
             (1002, "Sky Color Question")])
        let session = try chat(backend)
        _ = await heard(session, "why is the sky blue in daytime")
        let before = backend.kvText
        let title = await session.ask(.title)
        XCTAssertEqual(title, "Sky Color Question")
        XCTAssertEqual(backend.kvText, before)
        XCTAssertTrue(backend.longestText.contains(
            "<|eot|><|start|>assistant to=user<|message|>```text\n"),
            backend.longestText)
    }

    func testTheTemplateTakesFourEffortsAndRefusesAnyOther() throws {
        let template = try GlimmerWireTests.template()
        XCTAssertEqual(templateEffortLevels(template),
                       ["low", "medium", "high", "xhigh"])
        XCTAssertThrowsError(try GlimmerWireTests.render(
            [GlimmerWireTests.plain("user", "Hi")], effort: "none"))
    }
}
