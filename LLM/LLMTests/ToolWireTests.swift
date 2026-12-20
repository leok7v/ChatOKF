import XCTest
@testable import LLM

private final class WireRunner: ToolRunner, @unchecked Sendable {
    let tools = ToolSet.standard(network: true).tools.map { tool in
        Tool(tool.spec) { _, _ in ToolResult("The result.") }
    }
}

private final class TypedRunner: ToolRunner, @unchecked Sendable {
    static let spec = ToolSpec(
        name: "run", description: "Run.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"count\":{\"type\":\"integer\"},"
            + "\"deep\":{\"type\":\"boolean\"},"
            + "\"share\":{\"type\":\"number\"},"
            + "\"list\":{\"type\":\"array\"},"
            + "\"text\":{\"type\":\"string\"}}}")
    private(set) var ran: [[String: JSONValue]] = []
    let rounds: RoundTraits

    let reply: String

    init(_ rounds: RoundTraits = [], reply: String = "The result.") {
        self.rounds = rounds
        self.reply = reply
    }

    var tools: [Tool] {
        [Tool(TypedRunner.spec, policy: ToolPolicy(
            typed: true, rounds: rounds)) { args, _ in
            self.ran.append(Dictionary(args.map { a in (a.name, a.typed) },
                                       uniquingKeysWith: { a, _ in a }))
            return ToolResult(self.reply)
        }]
    }
}

private final class Rounds: @unchecked Sendable {
    private let lock = NSLock()
    private var kept: [LaidRound] = []

    func add(_ event: ToolRoundEvent) {
        if let call = event.call, let result = event.result {
            lock.withLock {
                kept.append(LaidRound(call: call, result: result))
            }
        }
    }

    var list: [LaidRound] { lock.withLock { kept } }
}

final class ToolWireTests: XCTestCase {

    private func checkPin(_ name: String, _ got: String) throws {
        if let old = try pinned(fixture("tool-wire/" + name + ".txt"), got) {
            XCTAssertEqual(got, old, name + " differs from its pin")
        }
    }

    private func opened(_ template: String, _ call: String, _ done: String,
                        _ runner: any ToolRunner, scripts: [[Int32]],
                        context: Int = 0) throws
        -> (tape: Tape, session: ChatSession) {
        let source = try String(
            contentsOf: fixture(template + "-chat-template.jinja"),
            encoding: .utf8)
        let tape = Tape(scripts: scripts,
                        vocab: [1001: Array(call.utf8),
                                1002: Array(done.utf8)])
        return (tape, ChatSession(
            backend: tape, template: source, system: "You are a bot.",
            vocabSize: 256, runner: runner, context: context, shift: .off))
    }

    private func laid(_ template: String, _ call: String,
                      done: String = "Done.",
                      _ runner: any ToolRunner = WireRunner())
        async throws -> String {
        let (tape, session) = try opened(template, call, done, runner,
                                         scripts: [[1001], [1002]])
        for await _ in session.reply("go") {}
        let text = tape.longestText
        let at = try XCTUnwrap(text.range(of: "go", options: .backwards))
        return String(text[at.lowerBound...])
    }

    private static let xml = [
        "<tool_call>\n<function=fetch_url>\n<parameter=link>\na.com/x\n"
            + "</parameter>\n<parameter=limit>\n500\n</parameter>\n"
            + "</function>\n</tool_call>",
        "<tool_call>\n<function=wikipedia_query>\n<parameter=simple>\n"
            + "false\n</parameter>\n<parameter=query>\na < b & \"c\"\n"
            + "</parameter>\n</function>\n</tool_call>",
    ]

    private static let json = [
        "{\"name\":\"fetch_url\",\"args\":{\"url\":\"a.com/x\","
            + "\"limit\":500,\"offset\":1.5,\"objective\":null}}",
        "{\"name\":\"wikipedia_query\",\"args\":{\"simple\":false,"
            + "\"query\":[\"a/b\",{\"k\":1}],\"section\":\"\"}}",
        "{\"name\":\"calculator\",\"args\":{\"expression\":12}}",
    ]

    private static let gemma = [
        "<|tool_call>call:fetch_url{url:<|\"|>a.com/x<|\"|>,limit:500}"
            + "<tool_call|>",
        "<|tool_call>call:wikipedia_query{simple:false,query:"
            + "<|\"|>a, b: c<|\"|>}<tool_call|>",
    ]

    func testTheRenderOfACallKeepsItsBytesInEachDialect() async throws {
        for name in ["qwen35", "qwen4"] {
            var out = ""
            for call in ToolWireTests.xml { out += try await laid(name, call) }
            try checkPin(name, out)
        }
        var inkling = ""
        for call in ToolWireTests.json {
            inkling += try await laid(
                "inkling2", "<|content_invoke_tool_json|>" + call
                    + "<|end_message|>",
                done: "<|content_text|>Done.<|end_message|>")
        }
        try checkPin("inkling2", inkling)
        var gemma = ""
        for call in ToolWireTests.gemma {
            gemma += try await laid("gemma4", call)
        }
        try checkPin("gemma4", gemma)
    }

    func testATypedToolRunsTheValuesThatAreLaidAgain() async throws {
        let runner = TypedRunner()
        let xml = "<tool_call>\n<function=run>\n"
            + [("count", "3"), ("deep", "True"), ("share", "1.5"),
               ("list", "[1, 2]"), ("text", "500")].map { name, value in
                "<parameter=\(name)>\n\(value)\n</parameter>\n"
            }.joined() + "</function>\n</tool_call>"
        let json = "<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":"
            + "{\"count\":3,\"deep\":true,\"share\":1.5,\"list\":[1,2],"
            + "\"text\":\"500\"}}<|end_message|>"
        let gemma = "<|tool_call>call:run{count:3,deep:true,share:1.5,"
            + "list:[1,2],text:<|\"|>500<|\"|>}<tool_call|>"
        let qwen35 = try await laid("qwen35", xml, runner)
        let qwen4 = try await laid("qwen4", xml, runner)
        let inkling = try await laid(
            "inkling2", json, done: "<|content_text|>Done.<|end_message|>",
            runner)
        let gemma4 = try await laid("gemma4", gemma, runner)
        let want: [String: JSONValue] = [
            "count": .number(3), "deep": .bool(true), "share": .number(1.5),
            "list": .array([.number(1), .number(2)]), "text": .string("500")]
        XCTAssertEqual(runner.ran, [want, want, want, want])
        for laid in [qwen35, qwen4] {
            XCTAssertTrue(laid.contains("<parameter=list>\n[1, 2]\n"), laid)
            XCTAssertTrue(laid.contains("<parameter=share>\n1.5\n"), laid)
        }
        XCTAssertTrue(inkling.contains(
            "{\"name\":\"run\",\"args\":{\"count\":3,\"deep\":true,"
                + "\"list\":[1,2],\"share\":1.5,\"text\":\"500\"}}"), inkling)
        XCTAssertTrue(gemma4.contains(
            "call:run{count:3,deep:true,list:[1,2],share:1.5,"
                + "text:<|\"|>500<|\"|>}"), gemma4)
    }

    private func checkReplay(_ template: String, _ call: String,
                             done: String = "Done.",
                             reply: String = "The result.",
                             context: Int = 0) async throws -> String {
        let seen = Rounds()
        let runner = TypedRunner([.replayed, .repeats], reply: reply)
        let typed = call.utf8.map { byte in Int32(byte) }
        let live = try opened(template, call, done, runner,
                              scripts: [typed, typed, [1002], [1002]],
                              context: context)
        var text = ""
        for await piece in live.session.reply(
            "go", onToolRound: { event in seen.add(event) }) { text += piece }
        XCTAssertEqual(seen.list.count, 2, template)
        XCTAssertEqual(seen.list.first?.call.preamble, "Run it.", template)
        let rounds = try seen.list.map { round in
            LaidRound(call: try JSONDecoder().decode(
                RoundCall.self, from: JSONEncoder().encode(round.call)),
                result: round.result)
        }
        XCTAssertEqual(rounds.map { r in r.call },
                       seen.list.map { r in r.call })
        let said = try XCTUnwrap(rounds.last?.call.said)
        let answer = String(decoding: text.utf8.dropFirst(said),
                            as: UTF8.self)
        XCTAssertEqual(answer, "Done.", template)
        let again = try opened(template, call, done, runner,
                               scripts: [[], [], [1002]], context: context)
        again.tape.reply = { _ in [1002] }
        _ = try await again.session.replay([ChatSession.ReplayTurn(
            prompt: "go", answer: answer, parts: [], spans: [],
            labelled: true, rounds: rounds)])
        let owed = await live.session.replayTokens
        let paid = await again.session.replayTokens
        XCTAssertEqual(paid, owed, template)
        let committed = await live.session.committedCount
        let laid = again.tape.kvText
        XCTAssertEqual(again.tape.kvIds,
                       Array(live.tape.kvIds.prefix(committed)), template)
        for await _ in live.session.reply("next") {}
        for await _ in again.session.reply("next") {}
        if context == 0 {
            XCTAssertEqual(again.tape.kvText, live.tape.kvText, template)
            XCTAssertEqual(again.tape.kvIds, live.tape.kvIds, template)
        }
        return laid
    }

    func testAReplayCutsALongResultWhereTheLiveTurnDid() async throws {
        let laid = try await checkReplay(
            "qwen35", ToolWireTests.xmlRun,
            reply: String(repeating: "x", count: 9000), context: 8000)
        XCTAssertTrue(laid.contains(ChatSession.toolCut), laid)
    }

    private static let xmlRun = "Run it.\n<tool_call>\n<function=run>\n"
        + "<parameter=count>\n3\n</parameter>\n"
        + "<parameter=list>\n[1, \"a b\"]\n</parameter>\n"
        + "</function>\n</tool_call>"

    func testAReplayLaysTheIdsOfTheLiveChatInEachDialect() async throws {
        for name in ["qwen35", "qwen4"] {
            _ = try await checkReplay(name, ToolWireTests.xmlRun)
        }
        _ = try await checkReplay(
            "inkling2", "<|content_text|>Run it.<|end_message|>"
                + "<|message_model|>run<|content_invoke_tool_json|>"
                + "{\"name\":\"run\",\"args\":{\"count\":3,\"list\":"
                + "[1,\"a b\"]}}<|end_message|>",
            done: "<|content_text|>Done.<|end_message|>")
        _ = try await checkReplay(
            "gemma4", "Run it.\n<|tool_call>call:run{count:3,deep:true,"
                + "text:<|\"|>500<|\"|>}<tool_call|>")
    }

    func testAToolThatDoesNotAskLeavesNoRecordOfItsRound() async throws {
        var owed: [Int] = []
        var records: [Int] = []
        for traits in [RoundTraits(), .replayed] {
            let seen = Rounds()
            let live = try opened("qwen35", ToolWireTests.xmlRun, "Done.",
                                  TypedRunner(traits),
                                  scripts: [[1001], [1002]])
            for await _ in live.session.reply(
                "go", onToolRound: { event in seen.add(event) }) {}
            owed.append(await live.session.replayTokens)
            records.append(seen.list.count)
        }
        XCTAssertEqual(records, [0, 1])
        XCTAssertLessThan(owed[0], owed[1],
                          "a round that no replay lays was counted")
    }

    func testACompactValueKeepsTheBlanksInItsTexts() throws {
        let call = AgentToolCall(name: "f", arguments: [ToolArg(
            name: "v", typed: .object([
                "a b": .array([.string("x, \"y\": \\"), .number(1)])]))])
        let text = try renderPrompt(
            template: "{{ messages[0].tool_calls[0].arguments.v "
                + "| tojson(separators=(',', ':')) }}",
            messages: [AgentMessage(role: "assistant", content: "",
                                    toolCalls: [call])],
            tools: [], addGenerationPrompt: false, enableThinking: false)
        XCTAssertEqual(text, "{\"a b\":[\"x, \\\"y\\\": \\\\\",1]}")
    }

    func testAValueThatIsNotOfItsTypeStaysAText() {
        XCTAssertEqual(JSONValue.string("three").read(as: "integer"),
                       .string("three"))
        XCTAssertEqual(JSONValue.string("[1").read(as: "array"),
                       .string("[1"))
        XCTAssertEqual(JSONValue.string("3").read(as: "string"), .string("3"))
        XCTAssertEqual(JSONValue.string("3").read(as: ""), .string("3"))
        XCTAssertEqual(
            JSONValue.object(["a": .array([.string("x"), .null])])
                .mapped { text in text + "!" },
            .object(["a!": .array([.string("x!"), .null])]))
    }

    func testTheSpecsOfEachToolKeepTheirBytes() throws {
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(true)
        let specs = ToolSet.standard(network: true).tools.map { tool in
            tool.spec
        } + MemoryTools.specs
        SearchProvider.parallel.set(on)
        try checkPin("specs", specs.map { spec in
            [spec.name, spec.description, spec.parametersJSON]
                .joined(separator: "\n")
        }.joined(separator: "\n\n") + "\n")
    }
}
