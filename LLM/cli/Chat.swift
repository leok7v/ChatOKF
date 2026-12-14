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
    let title = await s.makeTitle()
    let hint = await s.makeFollowup()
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
        let chat = try QwenChat(ggufPath: path)
        out = LoadedChat(backend: chat.backend(), template: chat.chatTemplate,
                         vocabCount: chat.tokenizer.vocabCount,
                         presets: chat.samplingPresets,
                         attachments: Attachments())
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
    if rawArgs.contains("--bench") {
        try await runBackendBench(loaded.backend,
                                  useGPU ? "Metal/GPU" : "SIMD/CPU ")
    }
    if rawArgs.contains("--probe") { try await runProbe(loaded) }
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
    if args.flag("--tok") {
        let tok = try QwenChat(ggufPath: arg1).tokenizer
        for s in args.rest(after: "--tok") {
            let ids = tok.encode(s, addSpecial: true)
            let pieces = ids.map { tok.decode([$0]) }
            print("\(ids.count) ids  \(ids)\n  pieces \(pieces)")
        }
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
    if rawArgs.contains("--mtp-verify") || rawArgs.contains("--mtp-bench") {
        try runMetalMTP(arg1, verify: rawArgs.contains("--mtp-verify"))
    }
    if rawArgs.contains("--decode-profile") { try runDecodeProfile(arg1) }
    if rawArgs.contains("--lookup-verify")
        || rawArgs.contains("--lookup-bench") {
        try runMetalLookup(arg1, verify: rawArgs.contains("--lookup-verify"))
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
    let question = turnArgs.first
        ?? "What is 2+2? Reply with just the number."
    let prompt = (try? renderPrompt(
        template: loaded.template,
        messages: [AgentMessage(role: "user", content: question)],
        tools: [], addGenerationPrompt: true, enableThinking: false,
        bosToken: loaded.backend.bosToken)) ?? question
    let backend = loaded.backend
    let ids = backend.encode(prompt)
    let gen = max(1, capVal ?? 32)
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

@MainActor func makeSession(_ loaded: LoadedChat) async -> ChatSession {
    let session = ChatSession(
        backend: loaded.backend, template: loaded.template,
        system: systemPrompt, vocabSize: loaded.vocabCount,
        presets: greedyDecode ? SamplingPresets.greedy : loaded.presets,
        enableThinking: enableThinking, reasoningEffort: reasoningEffort,
        maxTokens: maxTokens,
        maxReasoning: maxReasoning, softReasoningCap: softReasoning,
        overthink: overthink, seed: seedVal, runner: toolRunner,
        context: contextVal)
    await session.setSuppressReasoning(suppressReasoning)
    return session
}

@MainActor func runChat(_ loaded: LoadedChat) async throws {
    let session = await makeSession(loaded)
    let live = FileManager.default.temporaryDirectory
        .appendingPathComponent("chatokf-live-\(UUID().uuidString)")
    if (try? await session.attach(live: live)) == nil {
        err("[state] this backend keeps no state on disk\n")
    }
    if let pkVal { try await primeOrCook(session, pkVal) }
    if let drill = memoryDrill {
        await drill.open(importing: args.value("--import"))
    }
    if let script = args.value("--script") {
        await runScript(loaded, script)
    }
    err("[chat] thinking \(enableThinking), template reasons "
        + "\(templateSupportsThinking(loaded.template)), soft tokens "
        + "\(await session.supportsSoftTokens()), tools "
        + "\(toolRunner?.tools.count ?? 0)\n")
    var index = 0
    if !turnArgs.isEmpty {
        for turn in turnArgs {
            await runTurn(session, loaded, turn, index)
            index += 1
        }
    } else {
        err("enter messages (Ctrl-D to end):\n")
        var line = readLine(strippingNewline: true)
        while let text = line, text != "/quit" {
            if !text.isEmpty {
                await runTurn(session, loaded, text, index)
                index += 1
            }
            line = readLine(strippingNewline: true)
        }
    }
    var ok = true
    if rawArgs.contains("--title") {
        let t1 = await session.makeTitle()
        let t2 = await session.makeTitle()
        err("[title] \"\(t1)\"\n")
        ok = t1 == t2 && !t1.isEmpty
        err(ok ? "[title] PASS: identical across regeneration "
                + "(state preserved)\n"
               : "[title] FAIL: t1=\"\(t1)\" t2=\"\(t2)\"\n")
    }
    if rawArgs.contains("--hint") { await reportHints(session) }
    exit(ok ? 0 : 1)
}

func dated(_ text: String, _ index: Int) -> String {
    (index == 0 ? Flags.todayLine() + "\n\n" : "") + text
}

struct TurnRecord {
    var asked = MemoryDrill.Asked(text: "")
    var content = ""
}

@discardableResult
@MainActor func runTurn(_ session: ChatSession, _ loaded: LoadedChat,
                        _ user: String, _ index: Int) async -> TurnRecord {
    var record = TurnRecord()
    let t0 = Date()
    let reasoning = Acc()
    let tools = Acc()
    let letters = lettersVal
    let first = SeedRow()
    if letters != nil {
        await session.setLogitTap { logits in first.keep(logits) }
        await session.setTrace { event in
            if event.kind == .prefill { first.seal() }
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
        record.asked = MemoryDrill.Asked(text: user)
        if let drill = memoryDrill {
            record.asked = await drill.before(user,
                                              pp: session.lastMetrics.pp)
        }
        let asked = dated(record.asked.text, index)
        stream = session.reply(
            asked, onReasoning: onReasoning,
            onTool: { name in tools.add(name) },
            onToolRound: { event in err(cliToolRound(event)) })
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
        ReadBudget.shared.setRate(m.pp)
        let outcome = await session.turnOutcome
        err(String(format: "[ctx %d | think %d | gen %d | pp %.1f t/s | "
            + "tg %.1f t/s | %@ %@ %.0fs]\n", m.ctx, m.thinkTokens,
            m.contentTokens, m.pp, m.tg, m.endReason, outcome.rawValue,
            Date().timeIntervalSince(t0)))
        traceTurn(t0, user, reasoning.text, content, tools.list, m)
        if let letters, let row = first.value {
            reportLetters(loaded, letters, row)
        }
        if let drill = memoryDrill {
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

// Apples-to-apples with `llama-bench -p N -n 128`, shared so every lineage
// is measured the same way rather than each growing its own timer.
@MainActor func runBackendBench(_ backend: Lane,
                                _ label: String) async throws {
    let ids = benchIds { text in backend.encode(text) }
    let gen = capVal ?? 128
    await backend.useSampler(nil)
    backend.useSpeculation(rawArgs.contains("--drafted")
                               || specNVal != nil)
    await backend.reset()
    var warm = try await backend.extend(ids)
    for _ in 0 ..< 8 { warm = try await backend.decode(warm) }
    await backend.reset()
    let p0 = Date()
    var next = try await backend.extend(ids)
    let ppSec = Date().timeIntervalSince(p0)
    let g0 = Date()
    for _ in 0 ..< gen { next = try await backend.decode(next) }
    let tgSec = Date().timeIntervalSince(g0)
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

// The drafter is blk.<nLayer> of the SAME GGUF; --mtp-verify proves the spec
// stream token-identical to plain greedy, --mtp-bench times it.
@MainActor private func mtpSampler(_ chat: QwenMetalChat) -> Sampler? {
    var out: Sampler? = nil
    if rawArgs.contains("--mtp-sampled") {
        var cfg = chat.samplingPresets.select(thinking: false, vision: false)
        cfg.seed = seedVal != 0 ? seedVal : 1
        out = Sampler(vocabSize: chat.tokenizer.vocabCount, config: cfg)
    }
    return out
}

@MainActor func runMetalMTP(_ path: String, verify: Bool) throws {
    let chat = try QwenMetalChat(ggufPath: path)
    let eng = chat.engine
    let n = specNVal ?? 2
    let sampled = rawArgs.contains("--mtp-sampled")
    eng.loadMTP(drafts: n)
    if !eng.mtpReady {
        err("\(path) carries no nextn drafter\n")
        exit(1)
    }
    let ids = benchIds { text in
        chat.tokenizer.encode(text, addSpecial: true)
    }
    let gen = capVal ?? (verify ? 64 : 128)
    // Both arms warm before either is timed: plain runs first and would
    // otherwise pay the cold cache alone.
    eng.reset()
    eng.sampler = mtpSampler(chat)
    var warm = eng.extend(ids)
    for _ in 0 ..< 8 { warm = eng.decode(warm) }
    eng.reset()
    eng.sampler = mtpSampler(chat)
    var plain: [Int32] = []
    var next = eng.extend(ids)
    let g0 = Date()
    var k = 0
    while k < gen {
        plain.append(next)
        next = eng.decodePlain(next)
        k += 1
    }
    let plainSec = Date().timeIntervalSince(g0)
    eng.reset()
    eng.sampler = mtpSampler(chat)
    var spec: [Int32] = []
    let e0 = Date()
    var cur = eng.extend(ids)
    let ppSec = Date().timeIntervalSince(e0)
    let s0 = Date()
    // Through decode(), the path the app takes: gates the queue too.
    var k2 = 0
    while k2 < gen {
        spec.append(cur)
        cur = eng.decode(cur)
        k2 += 1
    }
    let specSec = Date().timeIntervalSince(s0)
    spec = Array(spec.prefix(gen))
    let turn = eng.specTurn
    let cycles = max(turn.cycles, 1)
    let tpc = turn.tokensPerCycle
    let acc = turn.acceptRate
    if verify {
        var diff = -1
        var i = 0
        while i < gen && diff < 0 {
            if plain[i] != spec[i] { diff = i }
            i += 1
        }
        print("VERIFY-MTP (metal, n=\(n), gen=\(gen)): "
              + (diff < 0 ? "\(gen)/\(gen) EXACT"
                          : "DIVERGES at \(diff) "
                            + "(plain \(plain[diff]) spec \(spec[diff]))"))
        print("PLAIN ids: " + plain.map { id in String(id) }
            .joined(separator: " "))
    } else {
        print(String(
            format: "Metal/GPU  tg%d %.1f t/s  |  MTP n=%d pp%d %.1f t/s  "
                + "tg %.1f t/s  [%@]",
            gen, Double(gen) / plainSec, n, ids.count,
            Double(ids.count) / ppSec, Double(gen) / specSec,
            sampled ? "sampled seed \(seedVal != 0 ? seedVal : 1)" : "greedy"))
    }
    print(String(format: "  %.2f tok/cycle over %d cycles, accept %.0f%%",
                 tpc, cycles, acc * 100))
    exit(0)
}

typealias ProfileRow = (kernel: String, tensor: String, bytes: Int,
                        ms: Double)

func profileKey(_ r: ProfileRow) -> String {
    let parts = r.tensor.split(separator: ".")
    let short = parts.count > 2 && parts[0] == "blk"
        ? parts.dropFirst(2).joined(separator: ".") : r.tensor
    return short.isEmpty ? r.kernel : r.kernel + " " + short
}

func profileTable(_ rows: [ProfileRow], plainMs: Double) -> String {
    var sums: [String: (n: Int, ms: Double, bytes: Int)] = [:]
    for r in rows {
        let k = profileKey(r)
        let s = sums[k] ?? (0, 0, 0)
        sums[k] = (s.n + 1, s.ms + r.ms, s.bytes + r.bytes)
    }
    let total = rows.reduce(0) { a, r in a + r.ms }
    var out = String(format: "dispatches %d  sum %.2f ms  plain token "
        + "%.2f ms\n", rows.count, total, plainMs)
    out += "key                                        n      ms   share  "
        + "us/disp   GB/s\n"
    for (k, s) in sums.sorted(by: { a, b in a.value.ms > b.value.ms }) {
        let gbs = s.bytes > 0 ? Double(s.bytes) / (s.ms / 1000) / 1e9 : 0
        let pad = String(repeating: " ", count: max(0, 42 - k.count))
        let key = k + pad
        out += key + String(format: " %4d %7.2f  %5.1f%%  %7.1f  %5.1f\n",
                            s.n, s.ms, s.ms / total * 100,
                            s.ms * 1000 / Double(s.n), gbs)
    }
    out += "\nfirst layers, in order:\n"
    var i = 0
    while i < rows.count && !rows[i].tensor.hasPrefix("blk.4.") {
        out += String(format: "%4d %8.1f us  %@ %@\n", i, rows[i].ms * 1000,
                      rows[i].kernel, rows[i].tensor)
        i += 1
    }
    return out
}

@MainActor func runDecodeProfile(_ path: String) throws {
    let chat = try QwenMetalChat(ggufPath: path)
    let eng = chat.engine
    let ids = benchIds { text in
        chat.tokenizer.encode(text, addSpecial: true)
    }
    eng.reset()
    var next = eng.extend(ids)
    var k = 0
    while k < 16 {
        next = eng.decodePlain(next)
        k += 1
    }
    let t0 = Date()
    k = 0
    while k < 32 {
        next = eng.decodePlain(next)
        k += 1
    }
    let plainMs = Date().timeIntervalSince(t0) * 1000 / 32
    var best: [ProfileRow] = []
    var rep = 0
    while rep < 3 {
        let rows = eng.profileDecode(next)
        best = best.isEmpty ? rows
            : zip(best, rows).map { a, b in b.ms < a.ms ? b : a }
        rep += 1
    }
    print(profileTable(best, plainMs: plainMs))
    exit(0)
}

@MainActor func lookupIds(_ chat: QwenMetalChat) -> [Int32] {
    let file = args.value("--lookup-file") ?? "LLM/Base/NgramLookup.swift"
    let body = (try? String(contentsOfFile: file, encoding: .utf8))
        ?? benchPrompt
    let ask = "Repeat this file exactly, with no change and no comment:\n\n"
        + "```\n" + body + "```"
    let prompt = (try? renderPrompt(
        template: chat.chatTemplate,
        messages: [AgentMessage(role: "user", content: ask)], tools: [],
        addGenerationPrompt: true, enableThinking: false)) ?? ask
    return chat.tokenizer.encode(prompt, addSpecial: true)
}

@MainActor func timedDecode(_ eng: QwenMetalEngine, _ ids: [Int32],
                            _ gen: Int, plain: Bool) -> ([Int32], Double) {
    eng.reset()
    var out: [Int32] = []
    var next = eng.extend(ids)
    let t0 = Date()
    while out.count < gen {
        out.append(next)
        next = plain ? eng.decodePlain(next) : eng.decode(next)
    }
    return (Array(out.prefix(gen)), Date().timeIntervalSince(t0))
}

@MainActor func runMetalLookup(_ path: String, verify: Bool) throws {
    let chat = try QwenMetalChat(ggufPath: path)
    let eng = chat.engine
    if let n = specNVal { eng.loadMTP(drafts: n) }
    let sizes = QwenMetalChat.lookup
    eng.loadLookup(NgramLookup(
        longest: args.int("--lookup") ?? sizes.longest,
        shortest: args.int("--lookup-min") ?? sizes.shortest))
    if !eng.lookupReady {
        err("\(path): the lookup drafter did not load\n")
        exit(1)
    }
    let ids = args.flag("--lookup-plain")
        ? benchIds { text in chat.tokenizer.encode(text, addSpecial: true) }
        : lookupIds(chat)
    let gen = capVal ?? 256
    let arms = args.value("--lookup-arms") ?? "both"
    _ = timedDecode(eng, ids, 8, plain: true)
    let (plain, plainSec) = arms == "lookup" ? ([Int32](), 0.0)
        : timedDecode(eng, ids, gen, plain: true)
    let (look, lookSec) = arms == "plain" ? (plain, plainSec)
        : timedDecode(eng, ids, gen, plain: false)
    var diff = -1
    var i = 0
    while i < min(plain.count, look.count) && diff < 0 {
        if plain[i] != look[i] { diff = i }
        i += 1
    }
    let turn = eng.lookTurn
    print(String(format: "LOOKUP (metal, prompt %d, gen %d): %@  |  plain "
        + "%.1f t/s  lookup %.1f t/s", ids.count, gen,
        arms != "both" ? "one arm, \(arms)"
            : diff < 0 ? "EXACT" : "DIVERGES at \(diff)",
        Double(gen) / plainSec, Double(gen) / lookSec))
    print(String(format: "  %d cycles, %.2f tok/cycle, accept %.0f%%",
        turn.cycles, turn.tokensPerCycle, turn.acceptRate * 100))
    if verify {
        print("PLAIN txt: " + chat.tokenizer.decode(plain))
    }
    exit(0)
}
