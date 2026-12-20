import XCTest
@testable import Chat
@testable import LLM

private struct PalletRunner: ToolRunner {
    let tools = [Tool(ToolSpec(
        name: "count_pallets", description: "Count the pallets in a bay.",
        parametersJSON: "{\"type\":\"object\",\"properties\":"
            + "{\"bay\":{\"type\":\"string\"}}}")) { _, _ in
        ToolResult("42 pallets")
    }]
}

private struct Heard {
    var fed: [[Int32]] = []
    var asked: [[String]] = []
    var noteTurns: [Int] = []
    var body = ""
}

@MainActor final class DriverParityTests: XCTestCase {

    nonisolated private static let name = "driver-parity"
    private static let cap = 200
    private static let template = systemFirstTemplate(
        gen: "{%- if enable_thinking -%}<think>{%- endif -%}")
    private static let chat = [
        "My daughter Anna\nturned nine in May.",
        "How many pallets are in bay 7?",
        "How do you feel today?",
        "thanks",
        "What is my dog called, and how old is my daughter Anna?",
    ]

    nonisolated private static func reply(_ text: String) -> [Int32] {
        let blocks = text.components(separatedBy: "<|im_start|>")
        let ask = blocks.last { block in !block.hasPrefix("assistant") } ?? ""
        var out = "Noted."
        if ask.contains("episode note") {
            out = "title: Anna is nine\nfacts: the daughter Anna is nine"
        } else if text.hasSuffix("</think>\n\n") {
            out = "Fine."
        } else if ask.hasPrefix("tool") {
            out = "Bay 7 holds 42 pallets."
        } else if ask.contains("pallets") {
            out = "<tool_call><function=count_pallets><parameter=bay>7"
                + "</parameter></function></tool_call>"
        } else if ask.contains("do you feel") {
            out = "<think>They greet me.</think>Fine."
        }
        return out.utf8.map { byte in Int32(byte) }
    }

    private func engine() -> (lane: Lane, notes: Calls) {
        let tape = Tape(scripts: [], vocab: [:], markers: [])
        let notes = Calls()
        tape.reply = { text in
            let ask = text.components(separatedBy: "<|im_start|>user").last
            if text.hasSuffix("```text\n"),
               ask?.contains("episode note") == true {
                notes.bump()
            }
            return DriverParityTests.reply(text)
        }
        return (Lane(engine: tape, tokenizer: tape), notes)
    }

    private func root(_ label: String, seeded: Bool) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("parity-" + label + UUID().uuidString,
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        if seeded, let path = EncoderPack.path {
            let embedder = try XCTUnwrap(
                ModernBertEmbedder.load(ggufPath: path))
            _ = try Store(root: root, embedder: embedder).write(
                id: "person/pet-name", type: "Note", title: "The dog Biscuit",
                description: "My dog is called Biscuit.", tags: ["person"],
                body: "A beagle, three years old.")
        }
        return root
    }

    private func episodes(_ memories: Memories) -> String {
        memories.concepts.values.filter { note in
            ConversationNote.isChat(note)
        }.map { note in note.title + "\n" + note.body }
            .joined(separator: "\n\n")
    }

    private func byTheApp(_ root: URL, thinking: Bool) async throws
        -> (heard: Heard, system: String) {
        let (lane, notes) = engine()
        let session = Session(modelName: DriverParityTests.name,
                              systemPrompt: "You are a bot.",
                              memories: Memories(root: root))
        await session.memories.awaitOpen()
        session.installBackend(lane, template: DriverParityTests.template,
                               vocabSize: 256, presets: .greedy)
        session.toolRunnerOverride = PalletRunner()
        await session.newChatEngine(Session.SessionConfig(
            thinking: thinking, reasoningEffortRaw: "medium",
            reasoningEffortSlot: 1,
            thinkTokenCap: DriverParityTests.cap)) { _ in }
        await session.awaitPrimed()
        let id = UUID()
        var heard = Heard()
        for (index, said) in DriverParityTests.chat.enumerated() {
            let recall = await session.recall(said, also: [], within: id)
            let sent = try XCTUnwrap(session.sendText(
                prompt: TypedTurn.text(
                    said, preface: TypedTurn.preface(first: index == 0),
                    block: recall?.block ?? ""),
                display: said, docs: [],
                thinkTokenCap: DriverParityTests.cap,
                thinkingActive: thinking))
            for await _ in sent.events {}
            heard.fed.append(lane.fed)
            let note = ConversationNote.made(
                id, title: "",
                said: Array(DriverParityTests.chat[...index]), last: said)
            heard.asked.append(note?.asked ?? [])
            session.runMetaTurns(note.map { n in [.note(n)] } ?? []) { _ in }
            await session.awaitMeta()
            heard.noteTurns.append(notes.count)
        }
        heard.body = episodes(session.memories)
        return (heard, session.systemText)
    }

    private func byTheTool(_ root: URL, system: String,
                           thinking: Bool) async -> Heard {
        let (lane, notes) = engine()
        let drill = MemoryDrill(root: root.path, network: false, brief: false)
        await drill.memories.awaitOpen()
        let session = opened(
            lane, DriverParityTests.template, vocab: 256,
            ChatSetup(system: system, thinking: thinking,
                      maxReasoning: DriverParityTests.cap * 2,
                      softReasoning: DriverParityTests.cap,
                      runner: PalletRunner()))
        var heard = Heard()
        for (index, said) in DriverParityTests.chat.enumerated() {
            let sent = await typed(session, drill, said, index)
            for await _ in sent.stream {}
            heard.fed.append(lane.fed)
            heard.asked.append(drill.note()?.asked ?? [])
            if drill.memories.isOpen { _ = await drill.after(session) }
            heard.noteTurns.append(notes.count)
        }
        heard.body = episodes(drill.memories)
        return heard
    }

    private func shown(_ ids: [Int32]) -> String {
        String(decoding: ids.map { id in UInt8(truncatingIfNeeded: id) },
               as: UTF8.self)
    }

    private func compare(thinking: Bool, seeded: Bool) async throws -> Heard {
        let noon = try XCTUnwrap(Flags.day("2026-12-18T12:00"))
        let roots = (app: try root("app", seeded: seeded),
                     tool: try root("tool", seeded: seeded))
        Flags.moveToday(to: noon)
        let app = try await byTheApp(roots.app, thinking: thinking)
        Flags.moveToday(to: noon)
        let tool = await byTheTool(roots.tool, system: app.system,
                                   thinking: thinking)
        Flags.moveToday(to: Date())
        for (index, said) in DriverParityTests.chat.enumerated() {
            let fed = (app: app.heard.fed[index], tool: tool.fed[index])
            XCTAssertTrue(
                fed.app == fed.tool,
                "thinking \(thinking), \(said.debugDescription): the app fed "
                    + shown(fed.app.suffix(300)).debugDescription
                    + " and the tool "
                    + shown(fed.tool.suffix(300)).debugDescription)
        }
        XCTAssertEqual(app.heard.asked, tool.asked)
        XCTAssertEqual(app.heard.noteTurns, tool.noteTurns)
        XCTAssertEqual(app.heard.body, tool.body)
        for root in [roots.app, roots.tool] {
            try? FileManager.default.removeItem(at: root)
        }
        sweep()
        return app.heard
    }

    private func sweep() {
        let fm = FileManager.default
        let cooked = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(Bundle.main.bundleIdentifier ?? "app")
            .appendingPathComponent("precook")
        for dir in [cooked, Session.parked] {
            let names = (try? fm.contentsOfDirectory(atPath: dir.path)) ?? []
            for name in names where name.contains(DriverParityTests.name) {
                try? fm.removeItem(at: dir.appendingPathComponent(name))
            }
        }
    }

    func testTheAppAndTheToolFeedTheSameIds() async throws {
        for thinking in [false, true] {
            let heard = try await compare(thinking: thinking, seeded: false)
            let last = shown(heard.fed[heard.fed.count - 1])
            XCTAssertTrue(last.contains("42 pallets"), last)
            XCTAssertTrue(last.contains("It is Friday, 18 December 2026"),
                          last)
        }
    }

    func testTheAppAndTheToolRecallAndNoteTheSame() async throws {
        try XCTSkipUnless(EncoderPack.onDisk,
                          "no encoder pack in the app container")
        let heard = try await compare(thinking: false, seeded: true)
        let last = shown(heard.fed[heard.fed.count - 1])
        XCTAssertTrue(last.contains("Biscuit"),
                      "no note was recalled: " + last)
        XCTAssertEqual(heard.noteTurns, [1, 2, 3, 3, 4],
                       "a message of one word got a note turn")
        XCTAssertTrue(heard.body.contains("the daughter Anna is nine"),
                      heard.body)
    }

    func testALaidChatGetsANoteThoughItsLastMessageIsShort() throws {
        let drill = MemoryDrill(root: try root("laid", seeded: false).path,
                                network: false, brief: false)
        for said in DriverParityTests.chat.prefix(4) { drill.heard(said) }
        XCTAssertEqual(drill.note()?.concludes, false)
        XCTAssertEqual(drill.note(whole: true)?.concludes, true)
        XCTAssertEqual(drill.note(whole: true)?.asked.first,
                       "My daughter Anna turned nine in May.")
        try? FileManager.default.removeItem(at: drill.memories.root)
    }
}
