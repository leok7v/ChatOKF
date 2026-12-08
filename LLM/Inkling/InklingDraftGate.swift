import Foundation

public enum InklingDraftGate {

    static let ranks = [1, 2, 4, 8]

    struct Tally {
        var seen = 0
        var within = [Int](repeating: 0, count: ranks.count)

        mutating func add(_ rank: Int) {
            seen += 1
            for (i, limit) in ranks.enumerated() where rank <= limit {
                within[i] += 1
            }
        }
    }

    struct Trunk {
        let model: InklingModel
        let feed: (Int32) -> [Float]
    }

    public static func isHead(_ path: String) -> Bool {
        InklingDraft.isDraft(path: path)
    }

    static func visit(_ c: InklingConfig,
                      _ v: Int) -> (pass: Int, layer: Int) {
        let looped = c.loopCount * c.core
        var out = (pass: 0, layer: v)
        if v >= c.loopStart + looped {
            out = (0, v - looped + c.core)
        } else if v >= c.loopStart {
            out = ((v - c.loopStart) / c.core,
                   c.loopStart + (v - c.loopStart) % c.core)
        }
        return out
    }

    static func source(_ c: InklingConfig, _ target: Int) -> Int {
        precondition(target > 0 && target <= c.slots,
                     "tap \(target) has no layer output before it")
        var out = -1
        if target < c.slots {
            let at = visit(c, target)
            let before = visit(c, target - 1)
            let prelude = at.pass > 0 && at.layer == c.loopStart
            out = prelude ? c.loopStart - 1
                          : c.slot(pass: before.pass, layer: before.layer)
        }
        return out
    }

    static func trunk(path: String, room: Int, gpu: Bool,
                      tap: @escaping (String, Int, [Float]) -> Void)
        throws -> Trunk {
        let out: Trunk
        if gpu {
            let engine = try InklingMetal(path: path, capacity: room)
            engine.tap = tap
            out = Trunk(model: engine.model) { id in
                engine.forward(tokens: [id][...])
                return engine.logits()
            }
        } else {
            let engine = try InklingEngine(path: path)
            engine.tap = tap
            out = Trunk(model: engine.model) { id in
                engine.logits(engine.forward(token: Int(id)))
            }
        }
        return out
    }

    static func rank(_ logits: [Float], _ token: Int32) -> Int {
        let own = logits[Int(token)]
        var out = 1
        for v in logits where v > own { out += 1 }
        return out
    }

    static func table(_ title: String, _ tallies: [Tally]) -> [String] {
        var out = ["\(title), \(tallies.first?.seen ?? 0) anchors"]
        for (j, tally) in tallies.enumerated() {
            let n = Double(max(1, tally.seen))
            var line = "  draft \(j + 1)"
            for (i, limit) in ranks.enumerated() {
                line += String(format: "  rank<=%d %.3f", limit,
                               Double(tally.within[i]) / n)
            }
            out.append(line)
        }
        return out
    }

    static func chains(_ runs: [Int], depth: Int) -> [String] {
        var out = ["chain on the greedy path, \(runs.count) anchors"]
        let n = Double(max(1, runs.count))
        for length in 1...depth {
            let whole = runs.filter { run in run >= length }.count
            out.append(String(
                format: "  the first %d drafts all accepted  %.3f", length,
                Double(whole) / n))
        }
        for length in 1...depth {
            var at = 0
            var cycles = 0
            var accepted = 0
            while at < runs.count {
                let kept = min(runs[at], length)
                accepted += kept
                cycles += 1
                at += kept + 1
            }
            let drafted = max(1, cycles * length)
            out.append(String(
                format: "  cycles of %d drafts  %d of %d accepted %.3f  "
                    + "%.2f tokens a cycle", length, accepted, drafted,
                Double(accepted) / Double(drafted),
                Double(accepted + cycles) / Double(max(1, cycles))))
        }
        return out
    }

    public static func quality(trunkPath: String, headPath: String,
                               ids: [Int32], depth: Int, decode: Int = 256,
                               rows: Int? = nil, gpu: Bool = false)
        throws -> String {
        var held: [Int: [Float]] = [:]
        var wanted = Set<Int>()
        let total = ids.count + decode
        let t = try trunk(path: trunkPath, room: total + 8, gpu: gpu) {
            name, slot, x in
            let key = name == "result_norm" ? -1 : slot
            if (name == "l_out" || key == -1) && wanted.contains(key) {
                held[key] = x
            }
        }
        let head = try InklingDraft(path: headPath, trunk: t.model)
        precondition(depth >= 1 && depth < (rows ?? head.cfg.block),
                     "depth \(depth) does not fit the block")
        precondition(!ids.isEmpty, "no text to read")
        let sources = head.cfg.targets.map { target in
            source(t.model.cfg, target)
        }
        wanted = Set(sources)
        var path = ids
        var greedy: [Int32] = []
        var waiting: [[[Float]]] = []
        var text = [Tally](repeating: Tally(), count: depth)
        var free = [Tally](repeating: Tally(), count: depth)
        var runs: [Int] = []
        let began = Date()
        for at in 0..<total {
            held = [:]
            greedy.append(Int32(Vectors.argmax(t.feed(path[at]))))
            precondition(held.count == wanted.count,
                         "the trunk gave \(held.count) of "
                             + "\(wanted.count) taps")
            waiting.append(sources.map { slot in held[slot]! })
            if path.count < total && at + 1 == path.count {
                path.append(greedy[at])
            }
            let p = at - depth
            if p >= 0 {
                head.commit(taps: waiting.removeFirst(), position: p)
                let read = p + depth < ids.count
                let wrote = p + 1 >= ids.count
                if read || wrote {
                    head.lay(anchor: path[p + 1], rows: rows)
                    var state = [Float](repeating: 0, count: head.cfg.rank)
                    var run = 0
                    for j in 1...depth {
                        let got = head.step(state, prev: path[p + j],
                                            row: j)
                        let r = rank(got.logits, greedy[p + j])
                        if read { text[j - 1].add(r) }
                        if wrote { free[j - 1].add(r) }
                        if r == 1 && run == j - 1 { run = j }
                        state = got.state
                    }
                    if wrote { runs.append(run) }
                }
            }
        }
        let seconds = Date().timeIntervalSince(began)
        var out = [
            "head \((headPath as NSString).lastPathComponent)",
            "trunk \((trunkPath as NSString).lastPathComponent) on the "
                + (gpu ? "GPU" : "CPU"),
            "\(ids.count) tokens of text, then \(decode) greedy tokens, "
                + "\(rows ?? head.cfg.block) block rows, depth \(depth)",
            String(format: "%.1f s", seconds)]
        out += table("text path, the trunk's token given the text", text)
        out += table("greedy path, the trunk's own tokens", free)
        if !runs.isEmpty { out += chains(runs, depth: depth) }
        return out.joined(separator: "\n")
    }

    public static func metal(trunkPath: String, headPath: String,
                             ids: [Int32], depth: Int, every: Int = 8,
                             rounds: Int = 9) throws -> String {
        var held: [Int: [Float]] = [:]
        var wanted = Set<Int>()
        let engine = try InklingMetal(path: trunkPath,
                                      capacity: ids.count + 64)
        engine.tap = { name, slot, x in
            let key = name == "result_norm" ? -1 : slot
            if (name == "l_out" || key == -1) && wanted.contains(key) {
                held[key] = x
            }
        }
        let cpu = try InklingDraft(path: headPath, trunk: engine.model)
        try engine.loadHead(path: headPath, drafts: depth)
        let gpu = engine.head!
        precondition(ids.count >= 2, "the check needs two tokens")
        wanted = Set(gpu.sources)
        var calls = 0
        var whole = 0
        var first = 0
        for (at, id) in ids.dropLast().enumerated() {
            held = [:]
            engine.forward(tokens: [id][...])
            _ = engine.logits()
            cpu.commit(taps: gpu.sources.map { slot in held[slot]! },
                       position: at)
            if at % every == every - 1 {
                let want = cpu.draft(anchor: ids[at + 1], count: depth,
                                     rows: depth + 1).map { s in s.token }
                let got = gpu.draft(anchor: ids[at + 1], count: depth)
                calls += 1
                whole += want == got ? 1 : 0
                first += want[0] == got[0] ? 1 : 0
            }
        }
        engine.tap = nil
        let anchor = ids[ids.count - 1]
        var best = Double.infinity
        for _ in 0..<rounds {
            let began = Date()
            _ = gpu.draft(anchor: anchor, count: depth)
            best = min(best, Date().timeIntervalSince(began))
        }
        return [
            "head \((headPath as NSString).lastPathComponent) on Metal "
                + "against the CPU reference",
            "\(ids.count) tokens, a draft of \(depth) each \(every) "
                + "positions",
            "the same first token \(first) of \(calls)",
            "the same \(depth) tokens \(whole) of \(calls)",
            String(format: "%.2f ms  one draft call of %d tokens at a "
                       + "depth of %d, the best of %d", best * 1000, depth,
                   ids.count - 1, rounds),
        ].joined(separator: "\n")
    }

    public static func depths(trunkPath: String, headPath: String,
                              deepest: Int, drafts: Int,
                              rounds: Int = 9) throws -> String {
        let engine = try InklingMetal(path: trunkPath,
                                      capacity: deepest + 64)
        try engine.loadHead(path: headPath, drafts: drafts)
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        let draw = { (count: Int) -> [Int32] in
            (0..<count).map { _ in
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                return Int32((seed >> 33) % UInt64(engine.cfg.nVocab))
            }
        }
        var out = ["a draft call of \(drafts) tokens, the best of "
                       + "\(rounds)"]
        var depth = 256
        while depth <= deepest {
            let anchor = engine.extend(draw(depth - engine.pos))
            var best = Double.infinity
            for _ in 0..<rounds {
                let began = Date()
                _ = engine.head!.draft(anchor: anchor, count: drafts)
                best = min(best, Date().timeIntervalSince(began))
            }
            out.append(String(format: "depth %6d  %6.2f ms", depth,
                              best * 1000))
            depth *= 2
        }
        engine.flush()
        engine.profile = [:]
        _ = engine.head!.draft(anchor: 0, count: drafts)
        let parts = (engine.profile ?? [:]).sorted { a, b in
            a.value > b.value
        }
        for (name, seconds) in parts.prefix(14) {
            out.append(String(format: "%7.3f ms  %@", seconds * 1000, name))
        }
        return out.joined(separator: "\n")
    }

    public static func speed(trunkPath: String, headPath: String,
                             ids: [Int32], decode: Int, drafts: Int,
                             narrowed: Int, sampled: Bool = false,
                             floor: Float = 0) throws -> String {
        var out: [String] = []
        var first: [Int32] = []
        let thinks = try InklingGate.tokenize(
            path: trunkPath, "<|content_thinking|>").last
        let answers = try InklingGate.tokenize(
            path: trunkPath, "<|content_text|>").last
        let ends = try Tokenizer(gguf: try GGUF(path: trunkPath)).eosIds
        for arm in ["plain", "head", "plain", "head"] {
            let engine = try InklingMetal(
                path: trunkPath, capacity: ids.count + decode + 64)
            if arm == "head" {
                try engine.loadHead(path: headPath, drafts: drafts)
                engine.narrowed = narrowed
                engine.head?.floor = floor
            }
            if sampled {
                let presets = SamplingPresets.require(
                    gguf: engine.model.gguf, path: trunkPath)
                engine.sampler = Sampler(
                    vocabSize: engine.cfg.nVocab,
                    config: presets.select(thinking: false, vision: false))
            }
            var next = engine.extend(ids)
            var wrote: [Int32] = []
            var spent = [0.0, 0.0]
            var count = [0, 0]
            var part = 1
            let began = Date()
            while wrote.count < decode && !ends.contains(next) {
                wrote.append(next)
                part = next == thinks ? 0 : next == answers ? 1 : part
                let at = Date()
                next = engine.decode(next)
                spent[part] += Date().timeIntervalSince(at)
                count[part] += 1
            }
            let seconds = Date().timeIntervalSince(began)
            engine.dropQueued()
            let spec = engine.drainSpecTurn()
            if first.isEmpty { first = wrote }
            let same = zip(first, wrote).prefix { a, b in a == b }.count
            out.append(String(
                format: "%@ tg%d %.1f t/s, %d cycles, %d of %d drafts "
                    + "accepted, %d tokens as the plain decode, thought "
                    + "%d at %.1f t/s, answer %d at %.1f t/s", arm,
                wrote.count, Double(wrote.count) / seconds,
                spec?.cycles ?? 0, spec?.accepted ?? 0, spec?.drafted ?? 0,
                same, count[0], Double(count[0]) / max(spent[0], 1e-9),
                count[1], Double(count[1]) / max(spent[1], 1e-9)))
        }
        return out.joined(separator: "\n")
    }

    public static func timing(trunkPath: String, headPath: String,
                              ids: [Int32], depth: Int, rows: Int? = nil,
                              rounds: Int = 5, gpu: Bool = false)
        throws -> String {
        var held: [Int: [Float]] = [:]
        var wanted = Set<Int>()
        let t = try trunk(path: trunkPath, room: ids.count + 8, gpu: gpu) {
            name, slot, x in
            let key = name == "result_norm" ? -1 : slot
            if (name == "l_out" || key == -1) && wanted.contains(key) {
                held[key] = x
            }
        }
        var began = Date()
        let head = try InklingDraft(path: headPath, trunk: t.model)
        let loaded = Date().timeIntervalSince(began)
        precondition(ids.count >= 2, "the timing needs two tokens")
        let sources = head.cfg.targets.map { target in
            source(t.model.cfg, target)
        }
        wanted = Set(sources)
        head.split = [:]
        for (at, id) in ids.dropLast().enumerated() {
            held = [:]
            _ = t.feed(id)
            head.commit(taps: sources.map { slot in held[slot]! },
                        position: at)
        }
        let anchor = ids[ids.count - 1]
        _ = head.draft(anchor: anchor, count: depth, rows: rows)
        let commits = head.split ?? [:]
        head.split = [:]
        began = Date()
        for _ in 0..<rounds {
            _ = head.draft(anchor: anchor, count: depth, rows: rows)
        }
        let wall = Date().timeIntervalSince(began) / Double(rounds)
        var out = [
            "CPU reference timing of the head, not the Metal path",
            "head \((headPath as NSString).lastPathComponent), context "
                + "\(head.pos) positions, \(rows ?? head.cfg.block) block "
                + "rows, depth \(depth), \(rounds) rounds",
            String(format: "%9.2f ms  load and dequantize the head",
                   loaded * 1000)]
        let parts = commits.filter { part in
            part.key.hasPrefix("context")
        }.merging(head.split ?? [:]) { first, _ in first }
        for (name, cost) in parts.sorted(by: { a, b in a.key < b.key }) {
            out.append(String(
                format: "%9.2f ms a call, %d calls  %@",
                cost.seconds * 1000 / Double(max(1, cost.calls)),
                cost.calls, name))
        }
        out.append(String(format: "%9.2f ms  one draft call of %d tokens",
                          wall * 1000, depth))
        return out.joined(separator: "\n")
    }
}
