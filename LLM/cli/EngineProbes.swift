import Foundation
import LLM

@MainActor func runEngineProbes(_ path: String) async throws {
    if args.flag("--tok") { try probeTokens(path) }
    if args.flag("--taps") { try probeTaps(path) }
    if args.flag("--profile") { try await probeProfile(path) }
    if args.flag("--park") { try await probePark(path) }
    if args.flag("--draft-check") || rawArgs.contains("--chats") {
        try await probeDrafts(path)
    }
    if args.flag("--draft-agree") { try await probeAgreement(path) }
    if args.flag("--draft-cpu") {
        print(try Probe.drafter(path, drafts: specNVal) { lane in
            rawIds(lane)
        })
        exit(0)
    }
}

func templated(_ loaded: LoadedChat, _ text: String) -> [Int32] {
    let prompt = (try? renderPrompt(
        template: loaded.template,
        messages: [AgentMessage(role: "user", content: text)],
        tools: [], addGenerationPrompt: true, enableThinking: false,
        bosToken: loaded.backend.bosToken)) ?? text
    return loaded.backend.encode(prompt)
}

@MainActor func probeText() -> String? {
    let file = args.value("--prompt-file").flatMap { path in
        try? String(contentsOfFile: path, encoding: .utf8)
    }
    return file ?? args.value("--prompt") ?? turnArgs.first
}

@MainActor func rawIds(_ lane: Lane) -> [Int32] {
    let given = args.value("--ids").map { text in
        text.split(separator: ",").compactMap { part in
            Int32(part.trimmingCharacters(in: .whitespaces))
        }
    }
    return given ?? lane.encode(probeText() ?? "The capital of France is")
}

@MainActor func presetSampler(_ loaded: LoadedChat) -> Sampler? {
    var out: Sampler? = nil
    if args.flag("--sampled") {
        var cfg = loaded.presets.select(thinking: false, vision: false)
        cfg.seed = seedVal != 0 ? seedVal : 1
        out = Sampler(vocabSize: loaded.vocabCount, config: cfg)
    }
    return out
}

func spaced(_ ids: [Int32]) -> String {
    ids.map { id in String(id) }.joined(separator: " ")
}

@MainActor func probeTokens(_ path: String) throws {
    let tok = try Probe.tokenizer(path)
    for text in args.rest(after: "--tok").map(CommandArgs.resolve) {
        let ids = tok.encode(text, addSpecial: true)
        let pieces = ids.map { id in tok.decode([id]) }
        print("\(ids.count) ids  \(ids)\n  pieces \(pieces)")
        print("  round-trip \(tok.decode(ids).debugDescription)")
    }
    exit(0)
}

func edges(_ row: [Float]) -> String {
    (Array(row.prefix(3)) + Array(row.suffix(3))).map { v in
        String(format: "%.4f", v)
    }.joined(separator: " ")
}

@MainActor func probeTaps(_ path: String) throws {
    let count = args.int("--top") ?? 5
    let lane = args.flag("--metal") ? try loadBonsai(path).backend
        : try Probe.reference(path).lane
    let ids = rawIds(lane)
    let engine = lane.engine as? any Tapped
    if let engine {
        var rows: [String: [[Float]]] = [:]
        var order: [String] = []
        let logits = engine.tapped(ids) { name, il, v in
            let key = il < 0 ? name : "\(name)-\(il)"
            if rows[key] == nil { order.append(key) }
            rows[key, default: []].append(v)
        }
        print("ids " + spaced(ids))
        for key in order {
            let all = rows[key]!
            let sum = all.reduce(Float(0)) { acc, row in
                acc + row.reduce(0, +)
            }
            print("\(key) sum \(sum)")
            for row in all { print("  " + edges(row)) }
        }
        reportTop(logits, count)
    } else {
        err("this engine gives no taps\n")
    }
    exit(engine == nil ? 2 : 0)
}

func reportTop(_ logits: [Float], _ count: Int) {
    let top = logits.max() ?? 0
    let total = logits.reduce(Float(0)) { acc, v in acc + expf(v - top) }
    let best = logits.indices.sorted { a, b in logits[a] > logits[b] }
        .prefix(count)
    print("top " + best.map { i in
        String(format: "%d:%.3f", i, expf(logits[i] - top) / total)
    }.joined(separator: " "))
    for i in best {
        print(String(format: "top id %d logit %.4f", i, logits[i]))
    }
}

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

func faster(_ a: [ProfileRow], _ b: [ProfileRow]) -> [ProfileRow] {
    var out = a
    if a.isEmpty {
        out = b
    } else if a.count == b.count {
        out = zip(a, b).map { x, y in y.ms < x.ms ? y : x }
    }
    return out
}

@MainActor func probeProfile(_ path: String) async throws {
    let lane = try loadBonsai(path).backend
    let width = args.int("--count") ?? 1
    var best: [ProfileRow] = []
    if let engine = lane.engine as? any Looked {
        lane.useSpeculation(false)
        await lane.reset()
        var next = try await lane.extend(benchIds(lane.encode))
        for _ in 0 ..< 16 { next = try await lane.decode(next) }
        let t0 = Date()
        for _ in 0 ..< 32 { next = try await lane.decode(next) }
        let plainMs = Date().timeIntervalSince(t0) * 1000 / 32
        let ids = width == 1 ? [next]
            : (0 ..< width).map { k in Int32(1000 + (k * 37) % 9000) }
        for _ in 0 ..< 3 {
            best = faster(best, engine.look(.profile(ids))?.rows ?? [])
        }
        if !best.isEmpty { print(profileTable(best, plainMs: plainMs)) }
    }
    if best.isEmpty { err("this engine has no profile of \(width) tokens\n") }
    exit(best.isEmpty ? 2 : 0)
}

func greedyIds(_ lane: Lane, from first: Int32,
               _ count: Int) async throws -> [Int32] {
    var out = [first]
    while out.count < count {
        out.append(try await lane.decode(out[out.count - 1]))
    }
    return out
}

@MainActor func probePark(_ path: String) async throws {
    let lane = try loadBonsai(path).backend
    let count = max(3, args.int("--count") ?? 24)
    let ids = lane.encode(probeText() ?? String(
        repeating: "The quarterly logistics review covered warehouse "
            + "throughput and pallet rotation. ", count: 40))
    let tmp = scratchFolder("park-gate")
    let live = tmp.appendingPathComponent("live")
    let parked = tmp.appendingPathComponent("parked")
    lane.useSpeculation(args.flag("--drafted"))
    if (try? await lane.attach(live)) == nil {
        print("park state           NONE -- this backend re-prefills")
        print("GATE FAIL")
        exit(1)
    }
    let t0 = Date()
    let first = try await lane.extend(ids)
    let cooked = Date().timeIntervalSince(t0)
    let at = await lane.position
    try await lane.mark()
    try await lane.park(to: parked, meta: Data())
    err(String(format: "[park] %d ids cooked in %.2fs -> %d KiB on disk\n",
               ids.count, cooked, ChatSession.allocated(parked) / 1024))
    let t1 = Date()
    _ = try await lane.resume(from: parked)
    let restored = Date().timeIntervalSince(t1)
    let back = await lane.position
    let got = try await greedyIds(lane, from: first, count)
    await lane.detach()
    await lane.reset()
    try await lane.attach(live)
    let ref = try await greedyIds(lane, from: try await lane.extend(ids),
                                  count)
    print(String(format: "cook                 %.2fs", cooked))
    print(String(format: "restore              %.3fs  (%.0fx faster)",
                 restored, cooked / max(restored, 1e-6)))
    print("next token           \(got[1]) vs \(ref[1]) "
        + (got[1] == ref[1] ? "MATCH" : "DIFFER"))
    print("and the one after    \(got[2]) vs \(ref[2]) "
        + (got[2] == ref[2] ? "MATCH" : "DIFFER"))
    let pass = got == ref && at == back && restored < cooked / 4
    print(pass ? "GATE PASS" : "GATE FAIL")
    print("parked at \(at), attached at \(back), same \(got == ref)\n"
        + "\(got)\n\(ref)")
    await lane.detach()
    exit(pass ? 0 : 1)
}

struct DraftArm {
    var ids: [Int32] = []
    var reading = 0.0
    var writing = 0.0
    var turn = SpecTurn()

    var rate: Double { Double(ids.count) / writing }
}

@MainActor func draftSubject(_ path: String, _ with: String) throws
    -> (loaded: LoadedChat, name: String) {
    let out: (loaded: LoadedChat, name: String)
    if with == "app" {
        out = (try loadBonsai(path), "drafted")
    } else {
        let made = try Probe.drafting(path, Drafter(
            head: with == "head", drafts: specNVal,
            file: args.value("--head"), longest: args.int("--longest"),
            shortest: args.int("--shortest")))
        let width = specNVal.map { n in "n=\(n)" } ?? "n=default"
        out = (LoadedChat(made), with == "head" ? "MTP \(width)" : "lookup")
    }
    return out
}

@MainActor func draftArm(_ loaded: LoadedChat, _ ids: [Int32], _ gen: Int,
                         drafted: Bool,
                         stops: Bool = false) async throws -> DraftArm {
    let lane = loaded.backend
    var out = DraftArm()
    lane.useSpeculation(drafted)
    await lane.reset()
    await lane.useSampler(presetSampler(loaded))
    _ = lane.drainSpecTurn()
    let t0 = Date()
    var next = try await lane.extend(ids)
    out.reading = Date().timeIntervalSince(t0)
    let t1 = Date()
    while out.ids.count < gen && !(stops && lane.eosIds.contains(next)) {
        out.ids.append(next)
        next = try await lane.decode(next)
    }
    out.writing = Date().timeIntervalSince(t1)
    out.turn = lane.drainSpecTurn() ?? SpecTurn()
    return out
}

func alike(_ a: [Int32], _ b: [Int32]) -> Int {
    zip(a, b).prefix { x, y in x == y }.count
}

@MainActor func probeDrafts(_ path: String) async throws {
    let (loaded, name) = try draftSubject(path, args.value("--with") ?? "app")
    if let chats = args.value("--chats") {
        try await draftChats(loaded, name, chats)
    } else {
        try await draftPair(loaded, name, try draftIds(loaded),
                            capVal ?? 128)
    }
    exit(0)
}

@MainActor func draftIds(_ loaded: LoadedChat) throws -> [Int32] {
    let body = try args.value("--repeat").map { file in
        try String(contentsOfFile: file, encoding: .utf8)
    }
    let out: [Int32]
    if let body, args.flag("--raw") {
        let ids = loaded.backend.encode(body).prefix(benchCtxVal ?? 512)
        out = Array(ids + ids.prefix(64))
    } else if let body {
        out = templated(loaded, "Repeat this file exactly, with no change "
            + "and no comment:\n\n```\n" + body + "```")
    } else if args.flag("--raw") {
        out = rawIds(loaded.backend)
    } else {
        out = probeText().map { text in templated(loaded, text) }
            ?? benchIds(loaded.backend.encode)
    }
    return out
}

@MainActor func draftPair(_ loaded: LoadedChat, _ name: String,
                          _ ids: [Int32], _ gen: Int) async throws {
    for drafted in [false, true] {
        _ = try await draftArm(loaded, ids, 8, drafted: drafted)
    }
    let plain = try await draftArm(loaded, ids, gen, drafted: false)
    let fast = try await draftArm(loaded, ids, gen, drafted: true)
    let mode = args.flag("--sampled")
        ? "sampled seed \(seedVal != 0 ? seedVal : 1)" : "greedy"
    print(String(format: "Metal/GPU  tg%d %.1f t/s  |  %@ pp%d %.1f t/s  "
        + "tg %.1f t/s  [%@]", gen, plain.rate, name, ids.count,
        Double(ids.count) / fast.reading, fast.rate, mode))
    print(String(format: "  %.2f tok/cycle over %d cycles, accept %.0f%%",
                 fast.turn.tokensPerCycle, fast.turn.cycles,
                 fast.turn.acceptRate * 100))
    let same = alike(plain.ids, fast.ids)
    print("VERIFY (\(name), gen=\(gen)): "
        + (same == gen ? "\(gen)/\(gen) EXACT"
            : "DIVERGES at \(same) (plain \(plain.ids[same]) "
                + "spec \(fast.ids[same]))"))
    print("PLAIN ids: " + spaced(plain.ids))
    print("PLAIN txt: " + loaded.backend.text(plain.ids))
}

func chatIds(_ loaded: LoadedChat, _ row: [String: Any]) throws -> [Int32] {
    var turns = (row["turns"] as? [[String: String]] ?? []).map { t in
        AgentMessage(role: t["role"] ?? "user", content: t["content"] ?? "")
    }
    if turns.last?.role == "assistant" { turns.removeLast() }
    return loaded.backend.encode(try renderPrompt(
        template: loaded.template, messages: turns, tools: [],
        addGenerationPrompt: true, enableThinking: false,
        bosToken: loaded.backend.bosToken))
}

@MainActor func chatPair(_ loaded: LoadedChat, _ ids: [Int32],
                         _ gen: Int) async throws
    -> (plain: DraftArm, fast: DraftArm) {
    (try await draftArm(loaded, ids, gen, drafted: false, stops: true),
     try await draftArm(loaded, ids, gen, drafted: true, stops: true))
}

@MainActor func draftChats(_ loaded: LoadedChat, _ name: String,
                           _ file: String) async throws {
    let text = try String(contentsOfFile: file, encoding: .utf8)
    for line in text.split(separator: "\n") {
        let parsed = try JSONSerialization.jsonObject(with: Data(line.utf8))
        let row = parsed as? [String: Any] ?? [:]
        let ids = try chatIds(loaded, row)
        var cells = ["\(row["kind"] ?? "")", "ctx \(ids.count)"]
        do {
            let pair = try await chatPair(loaded, ids, capVal ?? 384)
            let turn = pair.fast.turn
            cells += ["wrote \(pair.plain.ids.count) \(pair.fast.ids.count)",
                      "same \(alike(pair.plain.ids, pair.fast.ids))",
                      String(format: "plain %.3f s", pair.plain.writing),
                      String(format: "%@ %.3f s", name, pair.fast.writing),
                      "cycles \(turn.cycles)", "drafted \(turn.drafted)",
                      "accepted \(turn.accepted)"]
        } catch {
            cells.append("skipped: \(error)")
        }
        print(cells.joined(separator: " | "))
        fflush(stdout)
    }
}

struct Agreement {
    var wrote: [Int32] = []
    var drafted = 0
    var agree = 0
    var drafting = 0.0
    var trunk = 0.0
}

@MainActor func agreement(_ lane: Lane, _ engine: any Steps, _ ids: [Int32],
                          _ want: Int) async throws -> Agreement {
    var out = Agreement()
    lane.useSpeculation(false)
    var next = try await lane.extend(ids)
    while out.wrote.count < want && !lane.eosIds.contains(next)
        && (out.wrote.isEmpty || out.drafted > 0) {
        let t0 = Date()
        let drafts = engine.draft(next)
        let t1 = Date()
        let following = try await lane.decode(next)
        out.trunk += Date().timeIntervalSince(t1)
        out.drafting += t1.timeIntervalSince(t0)
        if out.wrote.isEmpty { print("anchor \(next) drafted \(drafts)") }
        if !drafts.isEmpty { out.drafted += 1 }
        if drafts.first == following { out.agree += 1 }
        out.wrote.append(next)
        next = following
    }
    return out
}

@MainActor func probeAgreement(_ path: String) async throws {
    let lane = try draftSubject(path, "head").loaded
    let ids = templated(lane, probeText()
        ?? "Explain, step by step, how a bicycle stays upright while it "
            + "is moving, and why it falls over when it stops.")
    var got = Agreement()
    if let engine = lane.backend.engine as? any Steps {
        got = try await agreement(lane.backend, engine, ids, capVal ?? 128)
    }
    if got.drafted > 0 {
        let steps = Double(got.wrote.count)
        print(lane.backend.text(got.wrote))
        print(String(format: "[draft] %d steps, %d drafted  top1 agree "
            + "%.1f%%  draft %.2f ms  trunk %.2f ms  cost %.2fx",
            got.wrote.count, got.drafted,
            100 * Double(got.agree) / Double(got.drafted),
            1000 * got.drafting / steps, 1000 * got.trunk / steps,
            got.drafting / got.trunk))
    } else {
        err("the head of this engine drafts inside its verify: "
            + "--draft-check measures it\n")
    }
    exit(got.drafted > 0 ? 0 : 2)
}
