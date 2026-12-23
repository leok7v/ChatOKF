import Foundation
import LLM

let benchPrompt = BenchPrompt.text

// onReasoning / onTool fire on the session's task; the content stream here.
final class Acc: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String] = []
    func add(_ s: String) { lock.lock(); items.append(s); lock.unlock() }
    var text: String { lock.lock(); defer { lock.unlock() }; return items.joined() }
    var list: [String] { lock.lock(); defer { lock.unlock() }; return items }
}

final class SeedRow: @unchecked Sendable {
    private let lock = NSLock()
    private var row: [Float]?
    private var sealed = false
    func keep(_ logits: [Float]) {
        lock.lock()
        if !sealed { row = logits }
        lock.unlock()
    }
    func seal() { lock.lock(); sealed = true; lock.unlock() }
    var value: [Float]? { lock.lock(); defer { lock.unlock() }; return row }
}

@MainActor func reportLetters(_ loaded: LoadedChat, _ count: Int,
                              _ row: [Float]) {
    let judge = Judge(backend: loaded.backend, template: loaded.template,
                      vocabSize: loaded.vocabCount)
    let letters = (0 ..< count).map { i in
        String(UnicodeScalar(UInt8(65 + i)))
    }
    let shares = Judge.shares(row, letters.map { l in judge.ids(l) })
    let best = shares.indices.max { a, b in shares[a] < shares[b] } ?? 0
    print("LETTERS " + zip(letters, shares).map { l, s in
        String(format: "%@=%.4f", l, s)
    }.joined(separator: " ") + " best=" + letters[best]
        + String(format: " mass=%.4f", shares.reduce(0, +)))
}

final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    func next() -> Int { lock.lock(); defer { lock.unlock() }; n += 1; return n }
}
let traceCounter = Counter()
func traceWrite(_ obj: [String: Any]) {
    if let traceURL,
       let data = try? JSONSerialization.data(withJSONObject: obj),
       let handle = try? FileHandle(forWritingTo: traceURL) {
        handle.seekToEndOfFile()
        handle.write(data)
        handle.write(Data("\n".utf8))
        try? handle.close()
    }
}

@MainActor
func reportHints(_ s: ChatSession) async {
    let title = await s.ask(.title)
    let hint = await s.ask(.followup)
    err("[hint] title    = \(title.debugDescription)\n")
    err("[hint] followup = \(hint.debugDescription)\n")
}

func traceTurn(_ t0: Date, _ user: String, _ reasoning: String,
               _ content: String, _ tools: [String], _ m: TurnMetrics) {
    traceWrite([
        "turn": traceCounter.next(),
        "wall_ms": Int(Date().timeIntervalSince(t0) * 1000),
        "user": user,
        "reasoning": reasoning,
        "content": content,
        "tool_calls": tools,
        "ctx": m.ctx,
        "think_tokens": m.thinkTokens,
        "gen_tokens": m.contentTokens,
        "pp_tps": m.pp.isFinite ? m.pp : 0,
        "tg_tps": m.tg.isFinite ? m.tg : 0,
    ])
}

func cliToolRound(_ event: ToolRoundEvent) -> String {
    let named = event.resolved ?? event.name
    let args = event.params
        .map { arg in "\(arg.name)=\(arg.value)" }
        .joined(separator: " ")
    var out = "[tool \(event.round)] \(named) \(args)\n"
    if let result = event.result {
        out = "[tool \(event.round)] \(named) -> "
            + "\(result.count) chars\n"
    } else if let progress = event.progress {
        out = "[tool \(event.round)] \(named): \(progress.text)\n"
    }
    return out
}

@MainActor func cliDrain(_ session: ChatSession,
                         _ stream: AsyncStream<String>,
                         _ each: (String) -> Void) async -> String {
    let cap = stopArmed ? stopAtVal : nil
    var out = ""
    var taken = 0
    var it = stream.makeAsyncIterator()
    var more = true
    while more {
        let piece = await it.next()
        let room = cap.map { n in taken < n } ?? true
        if let piece, room {
            each(piece)
            out += piece
            taken += 1
        } else {
            more = false
        }
    }
    if let cap, taken >= cap {
        stopArmed = false
        session.requestStop()
        await session.quiesce()
        err("\n[stop-at] dropped the stream after \(taken) piece(s)\n")
    }
    return out
}

// Falling through to an engine 100x slower is the bug this fixes, not the
// error handler for it.
@MainActor func loadedOrExit(_ path: String) -> Mind {
    var result: Mind? = nil
    do {
        result = try Family.load(path)
    } catch {
        err("Metal backend unavailable: \(error)\n"
            + "re-run with --cpu for the pure-Swift SIMD engine\n")
        exit(2)
    }
    return result!
}

struct LoadedChat {
    let backend: Lane
    let template: String
    let vocabCount: Int
    let presets: SamplingPresets
    let attachments: Attachments
    var media: (any Senses)? = nil
}

extension LoadedChat {
    init(_ loaded: Mind, _ attachments: Attachments = Attachments()) {
        self.init(backend: loaded.backend, template: loaded.template,
                  vocabCount: loaded.vocab, presets: loaded.presets,
                  attachments: attachments, media: loaded.media)
    }

    init(_ made: Subject) {
        self.init(backend: made.lane, template: made.template,
                  vocabCount: made.vocab, presets: made.presets,
                  attachments: Attachments())
    }
}

struct Attachments {
    var parts: [ContentPart] = []
    var spans: [SoftSpan] = []
    var turn = 0
}

func benchIds(_ encode: (String) -> [Int32]) -> [Int32] {
    var ids = encode(benchPrompt)
    if let benchCtxVal {
        var padded = ids
        while padded.count < benchCtxVal { padded += ids }
        ids = Array(padded.prefix(benchCtxVal))
    }
    return ids
}

@MainActor func primeOrCook(_ session: ChatSession, _ path: String)
    async throws {
    let url = URL(fileURLWithPath: path)
    let t0 = Date()
    if await session.prime(from: url) {
        err(String(format: "[precook] primed in %.2fs\n",
                   Date().timeIntervalSince(t0)))
    } else {
        try await session.precook(to: url)
        err(String(format: "[precook] cooked + saved in %.1fs\n",
                   Date().timeIntervalSince(t0)))
    }
}

@MainActor func loadBonsai(_ path: String) throws -> LoadedChat {
    let out: LoadedChat
    if useGPU {
        out = LoadedChat(loadedOrExit(path))
    } else {
        out = LoadedChat(try Probe.reference(path))
    }
    return out
}

@MainActor func runGgufMain() async throws {
    // BEFORE the architecture routing on purpose: the kernels are shared, so
    // a golden capture has to run over BOTH lineages from one entry point.
    if let dir = metalGoldenDir {
        print(try MetalGolden.run(ggufPath: arg1, dir: dir))
        exit(0)
    }
    if rawArgs.contains("--kernel-bench") {
        print(try QwenMetalKernelBench.run(ggufPath: arg1))
        exit(0)
    }
    if rawArgs.contains("--ppl") { try runPerplexity(arg1, args) }
    let loaded: LoadedChat
    if Gemma4Model.isGemma4(path: arg1) {
        loaded = try await loadGemma(arg1, args, capVal)
    } else {
        try await runBonsaiModes()
        err("loading GGUF \(arg1)...\n")
        loaded = try loadBonsai(arg1)
    }
    err("ready (\(useGPU ? "Metal/GPU" : "SIMD/CPU"); "
        + "vocab \(loaded.vocabCount)).\n")
    if args.flag("--template") {
        print(try renderPrompt(
            template: loaded.template,
            messages: [AgentMessage(role: "user", content: "Hi")],
            tools: [], addGenerationPrompt: true, enableThinking: false,
            bosToken: loaded.backend.bosToken))
        exit(0)
    }
    if rawArgs.contains("--bench") {
        tuneInkling(loaded.backend.engine, args)
        try await runBackendBench(loaded, useGPU ? "Metal/GPU" : "SIMD/CPU ")
    }
    if rawArgs.contains("--probe") || rawArgs.contains("--ids") {
        try await runProbe(loaded)
    }
    if args.flag("--gate-turns") { try await runGateTurns(loaded) }
    if let file = args.value("--judge") { try await runJudge(loaded, file) }
    try await runChat(loaded)
}

@MainActor private func runBonsaiModes() async throws {
    // Diff each GPU kernel against the SIMD reference, then exit.
    if rawArgs.contains("--metal-selftest") {
        err("Metal self-test on \(arg1)...\n")
        print(try QwenMetalSelfTest.run(ggufPath: arg1))
        exit(0)
    }
    if args.flag("--gdn-dump") {
        let dir = args.value("--gdn-dump") ?? "build/gdn-ref"
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        let model = try QwenModel(path: arg1)
        let eng = QwenEngine(model)
        let seq = 64
        let ids = (0..<seq).map { Int32(($0 * 6151 + 17) % model.cfg.nVocab) }
        var gin: [Float] = [], gout: [Float] = []
        eng.reset()
        var p = 0
        for id in ids {
            eng.forward(token: Int(id), pos: p) { name, il, v in
                if il == 0 && name == "attn_norm" { gin += v }
                if il == 0 && name == "attn_out" { gout += v }
            }
            p += 1
        }
        func writeBin(_ a: [Float], _ f: String) {
            a.withUnsafeBytes { raw in
                try? Data(raw).write(to: URL(fileURLWithPath: dir + "/" + f))
            }
        }
        writeBin(gin, "gdn_in.bin")
        writeBin(gout, "gdn_out.bin")
        writeBin(ids.map { Float($0) }, "ids.bin")
        err("gdn-dump: layer0 seq=\(seq) nEmbd=\(model.cfg.nEmbd) -> \(dir)\n")
        exit(0)
    }
    if args.flag("--hess") {
        let v = args.values("--hess", 4)
        let dir = v[0]
        let lo = Int(v[1])!
        let up = Int(v[2])!
        let corpus = v[3]
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        let text = (try? String(contentsOfFile: corpus, encoding: .utf8)) ?? ""
        let chat = try QwenMetalChat(ggufPath: arg1)
        let ids = chat.tokenizer.encode(text, addSpecial: true)
        chat.engine.reset()
        chat.engine.collectHessians(from: lo, upto: up)
        chat.engine.collectImatrix()
        let t0 = Date()
        for id in ids {
            _ = chat.engine.decode(id)
        }
        for name in chat.engine.hessianNames() {
            try chat.engine.hessianBytes(name)
                .write(to: URL(fileURLWithPath: dir + "/" + name + ".h32"))
        }
        for (name, v) in chat.engine.imatrixSums() {
            v.withUnsafeBytes { raw in
                try? Data(raw).write(to: URL(
                    fileURLWithPath: dir + "/" + name + ".bin"))
            }
        }
        err(String(format: "[hess] %d tokens, layers %d..%d, %.0fs -> %@\n",
                   ids.count, lo, up, Date().timeIntervalSince(t0), dir))
        exit(0)
    }
    if args.flag("--imat") {
        let dir = args.value("--imat") ?? "tmp/imat"
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        let chat = try QwenMetalChat(ggufPath: arg1)
        let ids = benchIds { text in
            chat.tokenizer.encode(text, addSpecial: true)
        }
        chat.engine.reset()
        chat.engine.collectImatrix()
        for id in ids {
            _ = chat.engine.decode(id)
        }
        let sums = chat.engine.imatrixSums()
        for (name, v) in sums {
            v.withUnsafeBytes { raw in
                try? Data(raw).write(to: URL(
                    fileURLWithPath: dir + "/" + name + ".bin"))
            }
        }
        err("[imat] \(ids.count) tokens, \(sums.count) sites -> \(dir)\n")
        exit(0)
    }
    if args.flag("--tap") {
        let tap = args.values("--tap", 2)
        let dir = tap.count > 0 ? tap[0] : "tmp/tap"
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        let chat = try QwenMetalChat(ggufPath: arg1)
        let text = tap.count > 1 ? tap[1]
            : (turnArgs.first ?? "What is 2+2?")
        var ids: [Int32] = []
        if text.hasPrefix("@") {
            let raw = (try? String(contentsOfFile: String(text.dropFirst()),
                                   encoding: .utf8)) ?? ""
            ids = raw.split(whereSeparator: { c in c == "," || c.isWhitespace })
                .compactMap { s in Int32(s) }
        } else {
            ids = chat.tokenizer.encode(probeWrap(text), addSpecial: true)
        }
        err("[tap] \(ids.count) ids, first \(ids.prefix(8))\n")
        chat.engine.reset()
        for id in ids.dropLast() {
            _ = chat.engine.decode(id)
        }
        let layers = chat.engine.tapLayers(token: Int(ids.last!))
        for (i, v) in layers.enumerated() {
            v.withUnsafeBytes { raw in
                try? Data(raw).write(to: URL(
                    fileURLWithPath: String(format: "%@/l%02d.bin", dir, i)))
            }
        }
        err("[tap] \(layers.count) vectors of \(layers[0].count) -> \(dir)\n")
        exit(0)
    }
}

@MainActor func runProbe(_ loaded: LoadedChat) async throws {
    let backend = loaded.backend
    let gen = max(1, args.int("--count") ?? capVal ?? 32)
    let raw = args.flag("--raw") || args.value("--ids") != nil
    let ids = raw ? rawIds(backend) : templated(
        loaded, probeText() ?? "What is 2+2? Reply with just the number.")
    await backend.useSampler(nil)
    await backend.reset()
    let p0 = Date()
    var next = try await backend.extend(ids)
    let ppSec = Date().timeIntervalSince(p0)
    var out: [Int32] = []
    let g0 = Date()
    while out.count < gen && !backend.eosIds.contains(next) {
        out.append(next)
        next = try await backend.decode(next)
    }
    let tgSec = Date().timeIntervalSince(g0)
    err(String(format: "[probe] prefill %d tok in %.2fs (%.1f t/s) | "
        + "gen %d tok in %.2fs (%.1f t/s)\n",
        ids.count, ppSec, ppSec > 0 ? Double(ids.count) / ppSec : 0,
        out.count, tgSec, tgSec > 0 ? Double(out.count) / tgSec : 0))
    print("PROBE ids: \(out)")
    print("PROBE txt: \(backend.text(out))")
    exit(0)
}

@MainActor func makeSession(_ loaded: LoadedChat) -> ChatSession {
    opened(loaded.backend, loaded.template, vocab: loaded.vocabCount,
           ChatSetup(
               system: systemPrompt,
               presets: greedyDecode ? .greedy : loaded.presets,
               thinking: enableThinking, suppressed: suppressReasoning,
               effort: reasoningEffort, maxTokens: maxTokens,
               maxReasoning: maxReasoning, softReasoning: softReasoning,
               overthink: overthink, seed: seedVal, runner: toolRunner,
               context: contextVal,
               shift: ModelTraits.shift(ModelTraits.of(file: arg1).name),
               readGuard: MemoryFloor.readGuard,
               chatGuard: MemoryFloor.chatGuard,
               shiftGuard: MemoryFloor.softGuard))
}

@MainActor func runChat(_ loaded: LoadedChat) async throws {
    let session = makeSession(loaded)
    let live = scratchFolder("chatokf-live")
    if (try? await session.attach(live: live)) == nil {
        err("[state] this backend keeps no state on disk\n")
    }
    if let pkVal { try await primeOrCook(session, pkVal) }
    if let drill = memoryDrill {
        await drill.open(importing: args.value("--import"))
        if LongChat.on, drill.long.judges(thinking: enableThinking),
           let side = try loaded.backend.context() {
            drill.long.judged(by: Judge(backend: side,
                                        template: loaded.template,
                                        vocabSize: loaded.vocabCount))
        }
        if ModelTraits.of(file: arg1).brief, Flags.on("judge-aside"),
           let side = try loaded.backend.context() {
            drill.memories.noteJudge = Judge(backend: side,
                                             template: loaded.template,
                                             vocabSize: loaded.vocabCount)
        }
    }
    if let script = args.value("--script") {
        await runScript(loaded, script)
    }
    err("[chat] thinking \(enableThinking), template reasons "
        + "\(templateSupportsThinking(loaded.template)), soft tokens "
        + "\(await session.supportsSoftTokens()), tools "
        + "\(toolRunner?.tools.count ?? 0)\n")
    if !turnArgs.isEmpty {
        let fills = turnArgs.prefix { turn in askedBack(turn) == nil }.count
        let fillDir = Flags.value("fill-dir").flatMap { path in
            path.isEmpty ? nil : URL(fileURLWithPath: path, isDirectory: true)
        }
        let resumed = await resumedFill(session, fillDir)
        let script = scripted(turnArgs, fills: fills, resumed: resumed)
        for line in script.fills {
            await runLine(session, loaded, line.text, line.index)
        }
        if !resumed, let fillDir { await parkFill(session, fillDir) }
        for line in script.asks {
            await runLine(session, loaded, line.text, line.index)
        }
    } else {
        err("enter messages (Ctrl-D to end):\n")
        var index = 0
        var line = readLine(strippingNewline: true)
        while let text = line, text != "/quit" {
            if !text.isEmpty {
                await runLine(session, loaded, text, index)
                index += 1
            }
            line = readLine(strippingNewline: true)
        }
    }
    var ok = true
    if rawArgs.contains("--title") {
        let t1 = await session.ask(.title)
        let t2 = await session.ask(.title)
        err("[title] \"\(t1)\"\n")
        ok = t1 == t2 && !t1.isEmpty
        err(ok ? "[title] PASS: identical across regeneration "
                + "(state preserved)\n"
               : "[title] FAIL: t1=\"\(t1)\" t2=\"\(t2)\"\n")
    }
    if rawArgs.contains("--hint") { await reportHints(session) }
    exit(ok ? 0 : 1)
}

struct TurnRecord {
    var asked = MemoryDrill.Asked(text: "")
    var content = ""
}

let fillStamp = "fill"

@MainActor func resumedFill(_ session: ChatSession, _ dir: URL?) async
    -> Bool {
    var out = Fill.fresh
    if let dir, FileManager.default.fileExists(
        atPath: dir.appendingPathComponent("state").path) {
        let state = (try? await session.resume(
            from: dir.appendingPathComponent("state"), stamp: fillStamp))
            ?? false
        let window = state && memoryDrill.map { drill in
            drill.load(from: dir.appendingPathComponent("window.json"))
        } ?? state
        out = fill(state: state, window: window)
        err("[fill] \(out) from \(dir.path)\n")
    }
    if out == .torn {
        err("[fill] the state resumed and window.json did not load. Remove "
            + "the folder, or run with the --memories of the park.\n")
        exit(2)
    }
    return out == .resumed
}

@MainActor func parkFill(_ session: ChatSession, _ dir: URL) async {
    let state = dir.appendingPathComponent("state")
    try? FileManager.default.createDirectory(
        at: state, withIntermediateDirectories: true)
    let parked = (try? await session.park(to: state, stamp: fillStamp)) != nil
    let saved = memoryDrill.map { drill in
        drill.save(to: dir.appendingPathComponent("window.json"))
    } ?? true
    err("[fill] parked \(parked), window \(saved) at \(dir.path)\n")
}

let askBackMark = "?? "
let thinkBackMark = "??+ "

func askedBack(_ user: String) -> (text: String, thinks: Bool)? {
    var out: (text: String, thinks: Bool)? = nil
    if Flags.on("ask-back") {
        if user.hasPrefix(thinkBackMark) {
            out = (String(user.dropFirst(thinkBackMark.count)), true)
        } else if user.hasPrefix(askBackMark) {
            out = (String(user.dropFirst(askBackMark.count)), false)
        }
    }
    return out
}

@MainActor func runLine(_ session: ChatSession, _ loaded: LoadedChat,
                        _ user: String, _ index: Int) async {
    if let asked = askedBack(user) {
        await askBack(session, loaded, asked, index)
    } else {
        await runTurn(session, loaded, user, index)
    }
}

@MainActor private func askBack(_ session: ChatSession, _ loaded: LoadedChat,
                                _ asked: (text: String, thinks: Bool),
                                _ index: Int) async {
    let drill = memoryDrill
    let held = drill?.long.held()
    await withThought(session, asked.thinks) {
        await runTurn(session, loaded, asked.text, index, back: true)
    }
    let taken = await session.takeBack()
    if let drill, let held { drill.long.restore(held) }
    err("[ask-back] took back \(taken) message(s)\n")
}

@discardableResult
@MainActor func runTurn(_ session: ChatSession, _ loaded: LoadedChat,
                        _ user: String, _ index: Int,
                        back: Bool = false) async -> TurnRecord {
    var record = TurnRecord()
    let t0 = Date()
    let reasoning = Acc()
    let tools = Acc()
    let letters = lettersVal
    let first = SeedRow()
    if letters != nil {
        await session.setLogitTap { logits in first.keep(logits) }
        await session.apply { s in
            s.trace = { event in
                if event.kind == .prefill { first.seal() }
            }
        }
    }
    let quickAt = quickAfterVal
    let onReasoning: @Sendable (String) -> Void = { r in
        err(r)
        reasoning.add(r)
        if let quickAt, reasoning.list.count == quickAt {
            err("\n[quick] Quick Answer pressed\n")
            session.requestQuickAnswer()
        }
    }
    var stream: AsyncStream<String>? = nil
    var shown = user
    if user.hasPrefix("img:") {
        let body = user.dropFirst("img:".count)
        let cut = body.firstIndex(of: " ") ?? body.endIndex
        let text = cut < body.endIndex
            ? String(body[body.index(after: cut)...])
            : VLPrompt.defaultPrompt
        shown = "[image] \(text)"
        stream = await imageStream(session, loaded.media,
                                   String(body[..<cut]), text, onReasoning)
    } else if index == loaded.attachments.turn,
              !loaded.attachments.spans.isEmpty {
        let parts = args.flag("--audio-first")
            ? loaded.attachments.parts + [.text(user)]
            : Gemma4Media.ordered(loaded.attachments.parts,
                                  around: .text(user))
        stream = session.replySoft(
            user, parts: parts, spans: loaded.attachments.spans,
            labelled: !args.flag("--unlabelled"),
            onReasoning: onReasoning,
            onToolRound: { event in err(cliToolRound(event)) })
    } else {
        let sent = await typed(
            session, memoryDrill, user, index,
            model: ModelTraits.of(file: arg1).name, onReasoning: onReasoning,
            onTool: { name in tools.add(name) },
            onToolRound: { event in err(cliToolRound(event)) })
        record.asked = sent.asked
        stream = sent.stream
    }
    if let stream {
        print("\nUSER: \(shown)\nASSISTANT: ", terminator: "")
        fflush(stdout)
        let content = await cliDrain(session, stream) { piece in
            print(piece, terminator: "")
            fflush(stdout)
        }
        record.content = content
        print()
        let m = session.lastMetrics
        if m.pp > 0 { await session.apply { s in s.readRate = m.pp } }
        let outcome = await session.turnOutcome
        err(String(format: "[ctx %d | think %d | gen %d | pp %.1f t/s | "
            + "tg %.1f t/s | %@ %@ %.0fs]\n", m.ctx, m.thinkTokens,
            m.contentTokens, m.pp, m.tg, m.endReason, outcome.rawValue,
            Date().timeIntervalSince(t0)))
        traceTurn(t0, user, reasoning.text, content, tools.list, m)
        if let letters, let row = first.value {
            reportLetters(loaded, letters, row)
        }
        if !back, let drill = memoryDrill {
            await drill.long.answered(user, content)
            await drilled(drill, session, user, content)
        }
    }
    return record
}

@MainActor private func drilled(_ drill: MemoryDrill, _ session: ChatSession,
                                _ user: String, _ content: String) async {
    if user.hasPrefix("img:") {
        let body = user.dropFirst("img:".count)
        let path = String(body[..<(body.firstIndex(of: " ")
                                   ?? body.endIndex)])
        await drill.caption(session, picture: path, answer: content)
    } else if Flags.on("memory-writes") {
        _ = await drill.after(session)
    }
}

@MainActor private func attached(_ media: (any Senses)?,
                                  _ path: String) async -> Attached? {
    let url = URL(fileURLWithPath: path)
    var out: Attached? = nil
    if ["mp4", "mov", "m4v"].contains(url.pathExtension.lowercased()) {
        out = try? await media?.video(url: url, budget: imageBudget,
                                      onFrame: nil)
    } else if let data = try? Data(contentsOf: url) {
        out = try? media?.image(data, budget: imageBudget)
    }
    return out
}

@MainActor private func imageStream(
    _ session: ChatSession, _ media: (any Senses)?, _ path: String,
    _ text: String, _ onReasoning: @escaping @Sendable (String) -> Void
) async -> AsyncStream<String>? {
    let all = path.split(separator: ",").map { p in String(p) }
    var got: [Attached] = []
    for p in all {
        if let made = await attached(media, p) { got.append(made) }
    }
    var out: AsyncStream<String>? = nil
    if !got.isEmpty, got.count == all.count {
        for (p, g) in zip(all, got) {
            err("[vl] \(p): \(g.rows) soft tokens\n")
        }
        out = session.replySoft(
            text, parts: got.flatMap { g in g.parts } + [.text(text)],
            spans: got.flatMap { g in g.spans }, onReasoning: onReasoning)
    } else {
        err("no vision: mmproj missing or this backend has no tower\n")
    }
    return out
}

func reportHost(_ what: String, _ seen: EngineSeen?, per count: Int) {
    if let rows = seen?.rows, !rows.isEmpty {
        err("[host] \(what): " + rows.map { r in
            String(format: "%@ %.2f ms", r.kernel, r.ms / Double(count))
        }.joined(separator: ", ") + "\n")
    }
}

// Apples-to-apples with `llama-bench -p N -n 128`, shared so every lineage
// is measured the same way rather than each growing its own timer.
@MainActor func runBackendBench(_ loaded: LoadedChat,
                                _ label: String) async throws {
    let backend = loaded.backend
    let ids = benchIds { text in backend.encode(text) }
    let gen = capVal ?? 128
    await backend.useSampler(presetSampler(loaded))
    backend.useSpeculation(rawArgs.contains("--drafted")
                               || specNVal != nil)
    await backend.reset()
    var warm = try await backend.extend(ids)
    for _ in 0 ..< 8 { warm = try await backend.decode(warm) }
    await backend.reset()
    let timed = backend.engine as? any Looked
    _ = timed?.look(.host)
    let p0 = Date()
    var next = try await backend.extend(ids)
    let ppSec = Date().timeIntervalSince(p0)
    let reading = timed?.look(.host)
    let g0 = Date()
    for _ in 0 ..< gen { next = try await backend.decode(next) }
    let tgSec = Date().timeIntervalSince(g0)
    reportHost("the prompt", reading, per: 1)
    reportHost("a token", timed?.look(.host), per: gen)
    print(String(format: "%@  pp%d %.1f t/s  |  tg%d %.1f t/s", label,
                 ids.count, Double(ids.count) / ppSec, gen,
                 Double(gen) / tgSec))
    exit(0)
}

let retiredLadder = ["--kv16", "--start", "--room", "--decode", "--batch",
                     "--plain-attention", "--ctx"]

@MainActor func runLadder(_ path: String, _ args: CommandArgs) {
    let depths = (args.value("--depth") ?? "512").split(separator: ",")
        .compactMap { part in Int(part) }
    let old = retiredLadder.filter { flag in rawArgs.contains(flag) }
        + (args.int("--ladder") == nil ? [] : ["--ladder N"])
    if old.isEmpty {
        let engine = loadedOrExit(path).backend.engine
        engine.sampler = nil
        engine.setSpeculation(args.flag("--drafted"))
        print(Ladder.run(engine, depths: depths,
                         rounds: args.int("--rounds") ?? 3), terminator: "")
    } else {
        err("the ladder takes --depth a,b,c, --rounds N and --drafted; "
            + "these flags left it: " + old.joined(separator: " ") + "\n")
    }
    exit(old.isEmpty ? 0 : 2)
}
