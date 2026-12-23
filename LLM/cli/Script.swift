import Foundation
import LLM

struct ScriptLine: Decodable {
    let chat: String
    let today: String
    let prompt: String
    let answer: String?
}

func scriptChats(_ path: String) -> [[ScriptLine]] {
    let text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
    let raw = text.split(separator: "\n")
    let decoder = JSONDecoder()
    let lines = raw.compactMap { line in
        try? decoder.decode(ScriptLine.self, from: Data(line.utf8))
    }
    if lines.count != raw.count {
        err("[script] \(raw.count - lines.count) of \(raw.count) line(s) "
            + "of \(path) do not parse\n")
    }
    var out: [[ScriptLine]] = []
    for line in lines {
        if out.last?.first?.chat == line.chat {
            out[out.count - 1].append(line)
        } else {
            out.append([line])
        }
    }
    return out
}

@MainActor func laid(_ session: ChatSession, _ line: ScriptLine,
                     _ answer: String, _ index: Int) async {
    memoryDrill?.long.heard(line.prompt)
    let turn = ChatSession.ReplayTurn(
        prompt: dated(line.prompt, index,
                      model: ModelTraits.of(file: arg1).name),
        answer: answer, parts: [], spans: [], labelled: false)
    do {
        _ = try await session.replay([turn])
    } catch {
        err("[script] \(line.chat) turn \(index) did not lay: \(error)\n")
    }
}

@MainActor func episode(_ session: ChatSession,
                        _ chat: [ScriptLine]) async {
    let told = chat.contains { line in line.answer != nil }
    if told, let drill = memoryDrill {
        traceWrite(["chat": chat[0].chat, "today": chat[0].today,
                    "kept": await drill.after(session, whole: true)])
    }
}

@MainActor func scriptStep(_ session: ChatSession, _ loaded: LoadedChat,
                           _ line: ScriptLine, _ index: Int) async {
    var row: [String: Any] = ["chat": line.chat, "index": index,
                              "today": line.today]
    if let answer = line.answer {
        await laid(session, line, answer, index)
    } else {
        let record = await runTurn(session, loaded, line.prompt, index)
        row["recalled"] = record.asked.ids
        row["block"] = record.asked.block
        row["answer"] = record.content
    }
    traceWrite(row)
}

@MainActor func runScript(_ loaded: LoadedChat, _ path: String) async {
    let chats = scriptChats(path)
    let t0 = Date()
    for (number, chat) in chats.enumerated() {
        Flags.moveToday(to: Flags.day(chat[0].today) ?? Flags.now())
        memoryDrill?.long.newChat()
        let session = makeSession(loaded)
        for (index, line) in chat.enumerated() {
            await scriptStep(session, loaded, line, index)
        }
        await episode(session, chat)
        err(String(format: "[script] chat %d of %d, %@, %.0fs\n",
                   number + 1, chats.count, chat[0].chat,
                   Date().timeIntervalSince(t0)))
    }
    exit(0)
}
