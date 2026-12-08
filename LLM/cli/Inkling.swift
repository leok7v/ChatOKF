import Foundation
import LLM

@MainActor func runInkling(_ path: String,
                           _ args: CommandArgs) async throws {
    if let deepest = args.int("--ladder") {
        print(try InklingGate.ladder(
            path: path, deepest: deepest, prefill: benchCtxVal ?? 512,
            decode: args.int("--decode") ?? 128,
            batch: args.int("--batch") ?? 512,
            half: args.flag("--kv16"), room: args.int("--room"),
            start: args.int("--start") ?? InklingMetal.start,
            tensors: !args.flag("--plain-attention")))
        exit(0)
    }
    if rawArgs.contains("--bench") {
        print(try InklingGate.bench(path: path,
                                    prefill: benchCtxVal ?? 512,
                                    decode: args.int("--decode") ?? 128,
                                    batch: args.int("--batch") ?? 512,
                                    sampled: args.flag("--sampled"),
                                    tensors: !args.flag(
                                        "--plain-attention")))
        exit(0)
    }
    if let file = args.value("--chats") {
        try runInklingChats(path, file, args)
        exit(0)
    }
    if let deepest = args.int("--draft-depths") {
        print(try InklingDraftGate.depths(
            trunkPath: path, headPath: args.value("--head") ?? "",
            deepest: deepest, drafts: args.int("--depth") ?? 3))
        exit(0)
    }
    if let file = args.value("--draft-quality")
        ?? args.value("--draft-timing") ?? args.value("--draft-metal")
        ?? args.value("--draft-speed") {
        let asked = args.value("--ask")
        let text = try asked
            ?? String(contentsOfFile: file, encoding: .utf8)
        let ids = try asked.map { user in
            try InklingGate.asked(path: path, user)
        } ?? Array(try InklingGate.tokenize(path: path, text)
            .prefix(benchCtxVal ?? 512))
        let head = args.value("--head") ?? ""
        let depth = args.int("--depth") ?? 4
        let rows = args.int("--rows")
        let gpu = !args.flag("--cpu-trunk")
        if args.value("--draft-metal") != nil {
            print(try InklingDraftGate.metal(
                trunkPath: path, headPath: head, ids: ids, depth: depth,
                rounds: args.int("--rounds") ?? 9))
        } else if args.value("--draft-speed") != nil {
            print(try InklingDraftGate.speed(
                trunkPath: path, headPath: head, ids: ids,
                decode: args.int("--decode") ?? 256, drafts: depth,
                narrowed: args.int("--narrowed") ?? 5,
                sampled: args.flag("--sampled"),
                floor: Float(args.double("--sure") ?? 0)))
        } else if args.value("--draft-timing") != nil {
            print(try InklingDraftGate.timing(
                trunkPath: path, headPath: head, ids: ids, depth: depth,
                rows: rows, rounds: args.int("--rounds") ?? 5, gpu: gpu))
        } else {
            print(try InklingDraftGate.quality(
                trunkPath: path, headPath: head, ids: ids, depth: depth,
                decode: args.int("--decode") ?? 256, rows: rows, gpu: gpu))
        }
        exit(0)
    }
    if let file = args.value("--verify") {
        let text = try String(contentsOfFile: file, encoding: .utf8)
        let ids = try InklingGate.tokenize(path: path, text)
        print(try InklingGate.verify(
            path: path, ids: ids, depth: benchCtxVal ?? 1024,
            rounds: args.int("--rounds") ?? 5,
            narrowed: args.int("--narrowed") ?? 0))
        exit(0)
    }
    if let file = args.value("--real") {
        let text = try String(contentsOfFile: file, encoding: .utf8)
        let ids = try InklingGate.tokenize(path: path, text)
        print(try InklingGate.real(
            path: path, ids: Array(ids.prefix(benchCtxVal ?? 8192)),
            decode: args.int("--decode") ?? 128,
            batch: args.int("--batch") ?? 512, half: args.flag("--kv16"),
            hints: args.value("--hints") ?? "none"))
        exit(0)
    }
    if args.value("--ids") == nil, args.value("--tokenize") == nil,
       args.value("--drift") == nil, args.value("--copy") == nil {
        err("loading GGUF \(path)...\n")
        let chat = try InklingChat(ggufPath: path)
        let loaded = LoadedChat(backend: chat.backend(),
                                template: chat.chatTemplate,
                                vocabCount: chat.tokenizer.vocabCount,
                                presets: chat.samplingPresets,
                                attachments: Attachments(),
                                media: chat.media())
        err("ready (Metal/GPU; vocab \(loaded.vocabCount)).\n")
        if args.flag("--template") {
            do {
                print(try renderPrompt(
                    template: loaded.template,
                    messages: [AgentMessage(role: "user", content: "Hi")],
                    tools: [], addGenerationPrompt: true,
                    enableThinking: false, bosToken: ""))
            } catch {
                print("the template failed: \(error)")
            }
            exit(0)
        }
        if rawArgs.contains("--probe") { try await runProbe(loaded) }
        try await runChat(loaded)
    }
    if let file = args.value("--copy") {
        let text = try String(contentsOfFile: file, encoding: .utf8)
        let ids = try InklingGate.tokenize(path: path, text)
        print(try InklingGate.copy(
            path: path, ids: Array(ids.prefix(benchCtxVal ?? 512)),
            repeated: args.int("--repeated") ?? 64,
            decode: args.int("--decode") ?? 128))
        exit(0)
    }
    if let file = args.value("--drift") {
        let text = try String(contentsOfFile: file, encoding: .utf8)
        let ids = try InklingGate.tokenize(path: path, text)
        print(try InklingGate.drift(
            path: path, ids: Array(ids.prefix(benchCtxVal ?? 512)),
            batch: args.int("--batch") ?? 512,
            half: args.flag("--kv16"),
            narrowed: args.int("--narrowed") ?? 0))
        exit(0)
    }
    if let said = args.value("--tokenize") {
        let ids = try InklingGate.tokenize(path: path, said)
        print(ids.map { id in String(id) }.joined(separator: ","))
        exit(0)
    }
    let text = args.value("--ids") ?? ""
    let ids = text.split(separator: ",").compactMap { part in
        Int32(part.trimmingCharacters(in: .whitespaces))
    }
    print(try InklingGate.run(path: path, ids: ids,
                              top: args.int("--top") ?? 5,
                              taps: args.flag("--taps"), gpu: useGPU,
                              batch: args.int("--batch") ?? 512))
    exit(0)
}

@MainActor func runInklingChats(_ path: String, _ file: String,
                                _ args: CommandArgs) throws {
    let room = args.int("--room") ?? 32768
    let decode = args.int("--decode") ?? 384
    let sampled = args.flag("--sampled")
    let chat = try InklingChat(ggufPath: path, capacity: room)
    let text = try String(contentsOfFile: file, encoding: .utf8)
    for line in text.split(separator: "\n") {
        let parsed = try JSONSerialization.jsonObject(with: Data(line.utf8))
        let row = parsed as? [String: Any] ?? [:]
        var turns = (row["turns"] as? [[String: String]] ?? []).map { t in
            AgentMessage(role: t["role"] ?? "user",
                         content: t["content"] ?? "")
        }
        if turns.last?.role == "assistant" { turns.removeLast() }
        let prompt = try renderPrompt(
            template: chat.chatTemplate, messages: turns, tools: [],
            addGenerationPrompt: true, enableThinking: false, bosToken: "")
        let ids = chat.tokenizer.encode(prompt)
        var cells = ["\(row["kind"] ?? "")", "ctx \(ids.count)"]
        if ids.count + decode + 64 < room, !turns.isEmpty {
            let plain = InklingGate.reply(chat, ids: ids, decode: decode,
                                          drafts: false, sampled: sampled)
            let fast = InklingGate.reply(chat, ids: ids, decode: decode,
                                         drafts: true, sampled: sampled)
            let same = zip(plain.wrote, fast.wrote).prefix { a, b in
                a == b
            }.count
            cells += ["wrote \(plain.wrote.count) \(fast.wrote.count)",
                      "same \(same)",
                      String(format: "plain %.3f s", plain.seconds),
                      String(format: "lookup %.3f s", fast.seconds),
                      "cycles \(fast.spec?.cycles ?? 0)",
                      "drafted \(fast.spec?.drafted ?? 0)",
                      "accepted \(fast.spec?.accepted ?? 0)"]
        } else {
            cells.append("skipped")
        }
        print(cells.joined(separator: " | "))
        fflush(stdout)
    }
}
