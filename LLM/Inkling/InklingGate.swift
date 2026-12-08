import Foundation

public enum InklingGate {

    public static func isModel(_ path: String) -> Bool {
        InklingModel.isInkling(path: path)
    }

    public static func tokenize(path: String, _ text: String) throws
        -> [Int32] {
        try Tokenizer(gguf: try GGUF(path: path)).encode(text)
    }

    public static func asked(path: String, _ user: String) throws
        -> [Int32] {
        let g = try GGUF(path: path)
        let template = g.string("tokenizer.chat_template") ?? ""
        let text = try renderPrompt(
            template: template,
            messages: [AgentMessage(role: "user", content: user)],
            tools: [], addGenerationPrompt: true, enableThinking: true)
        return try Tokenizer(gguf: g).encode(
            text + ChatWire.derive(template).header)
    }

    public static func bench(path: String, prefill: Int, decode: Int,
                             batch: Int, sampled: Bool = false,
                             tensors: Bool = true) throws -> String {
        let engine = try InklingMetal(path: path,
                                      capacity: prefill + decode + 8,
                                      start: prefill + decode + 8)
        engine.tensors = tensors
        engine.narrows = !Flags.on("wide-experts")
        if sampled {
            let presets = SamplingPresets.require(gguf: engine.model.gguf,
                                                  path: path)
            engine.sampler = Sampler(
                vocabSize: engine.cfg.nVocab,
                config: presets.select(thinking: false, vision: false))
        }
        engine.width = batch
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        let ids = (0..<prefill).map { _ in
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Int32((seed >> 33) % UInt64(engine.cfg.nVocab))
        }
        _ = engine.extend(Array(ids.prefix(4)))
        engine.reset()
        let depth = max(0, prefill - batch)
        _ = engine.extend(Array(ids.prefix(depth)))
        if Flags.on("metal-timing") { engine.profile = [:] }
        engine.split = [:]
        var began = Date()
        var next = engine.extend(Array(ids.dropFirst(depth)))
        let read = Date().timeIntervalSince(began)
        let fill = engine.split ?? [:]
        let kernels = engine.profile ?? [:]
        if Flags.on("metal-timing") { engine.profile = [:] }
        engine.split = [:]
        began = Date()
        for _ in 0..<decode { next = engine.decode(next) }
        let wrote = Date().timeIntervalSince(began)
        var out = [String(format: "pp%d %.1f t/s", prefill,
                          Double(prefill - depth) / read),
                   String(format: "tg%d %.1f t/s", decode,
                          Double(decode) / wrote)]
        for (name, seconds) in (engine.profile ?? [:]).sorted(by: {
            a, b in a.value > b.value
        }) {
            out.append(String(format: "%7.2f ms a token  %@",
                              seconds * 1000 / Double(decode), name))
        }
        for (name, seconds) in kernels.sorted(by: { a, b in
            a.value > b.value
        }).prefix(14) {
            out.append(String(format: "%7.2f ms of the last batch  %@",
                              seconds * 1000, name))
        }
        let batches = 1.0
        for (part, seconds) in [("wall", read), ("wait", fill["wait"] ?? 0),
                                ("gpu", fill["gpu"] ?? 0),
                                ("sort", fill["sort"] ?? 0)] {
            out.append(String(format: "%7.2f ms a batch of the prefill in %@",
                              seconds * 1000 / batches, part))
        }
        let parts = engine.split ?? [:]
        let known = ["wait", "read", "pick"].reduce(0.0) { sum, part in
            sum + (parts[part] ?? 0)
        }
        for (part, seconds) in [("encode", wrote - known),
                                ("wait", parts["wait"] ?? 0),
                                ("gpu", parts["gpu"] ?? 0),
                                ("read", parts["read"] ?? 0),
                                ("pick", parts["pick"] ?? 0)] {
            out.append(String(format: "%7.2f ms a token in %@",
                              seconds * 1000 / Double(decode), part))
        }
        return out.joined(separator: "\n")
    }

    static func depths(to deepest: Int, room: Int) -> [Int] {
        var out = [0]
        var d = 1024
        while d + room <= deepest {
            out.append(d)
            d *= 2
        }
        if deepest - room > out[out.count - 1] { out.append(deepest - room) }
        return out
    }

    public static func ladder(path: String, deepest: Int, prefill: Int,
                              decode: Int, batch: Int,
                              half: Bool = false, room: Int? = nil,
                              start: Int = InklingMetal.start,
                              tensors: Bool = true) throws -> String {
        let rungs = depths(to: deepest, room: prefill + decode)
        let engine = try InklingMetal(path: path,
                                      capacity: max(deepest, room ?? 0),
                                      half: half, start: start)
        engine.tensors = tensors
        engine.width = batch
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        let draw = { (count: Int) -> [Int32] in
            (0..<count).map { _ in
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                return Int32((seed >> 33) % UInt64(engine.cfg.nVocab))
            }
        }
        _ = engine.extend(draw(4))
        engine.reset()
        var out: [String] = []
        for depth in rungs {
            _ = engine.extend(draw(depth - engine.pos))
            var began = Date()
            var next = engine.extend(draw(prefill))
            let read = Date().timeIntervalSince(began)
            began = Date()
            for _ in 0..<decode { next = engine.decode(next) }
            let wrote = Date().timeIntervalSince(began)
            out.append(String(
                format: "depth %5d  pp%d %7.1f t/s  tg%d %5.1f t/s", depth,
                prefill, Double(prefill) / read, decode,
                Double(decode) / wrote))
        }
        return out.joined(separator: "\n")
    }

    static func faults() -> Int {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        return usage.ru_majflt
    }

    static func hint(_ model: InklingModel, _ hints: String) {
        let experts = model.layers.flatMap { layer in
            [layer.gateUp, layer.down]
        }
        let names = Set(experts.map { t in t.name })
        if hints == "random" || hints == "both" {
            for t in experts { model.gguf.advise(t, MADV_RANDOM) }
        }
        if hints == "need" || hints == "both" {
            for t in model.gguf.tensors.values where !names.contains(t.name)
                && t.name != "token_embd.weight" {
                model.gguf.advise(t, MADV_WILLNEED)
            }
        }
    }

    public static func real(path: String, ids: [Int32], decode: Int,
                            batch: Int, half: Bool, hints: String,
                            step: Int = 4096) throws -> String {
        let engine = try InklingMetal(path: path,
                                      capacity: ids.count + decode + 8,
                                      half: half)
        engine.width = batch
        hint(engine.model, hints)
        var out = ["hints \(hints), \(ids.count) tokens of text"]
        var next: Int32 = 0
        var at = 0
        while at < ids.count {
            let end = min(ids.count, at + step)
            let before = faults()
            let began = Date()
            next = engine.extend(Array(ids[at..<end]))
            let read = Date().timeIntervalSince(began)
            out.append(String(
                format: "depth %6d  pp %7.1f t/s  %6d major faults", at,
                Double(end - at) / read, faults() - before))
            at = end
        }
        let before = faults()
        let began = Date()
        for _ in 0..<decode { next = engine.decode(next) }
        let wrote = Date().timeIntervalSince(began)
        out.append(String(
            format: "depth %6d  tg%d %5.1f t/s  %6d major faults", at, decode,
            Double(decode) / wrote, faults() - before))
        return out.joined(separator: "\n")
    }

    public static func verify(path: String, ids: [Int32], depth: Int,
                              rounds: Int, narrowed: Int = 0) throws
        -> String {
        let engine = try InklingMetal(path: path, capacity: depth + 256)
        engine.narrowed = narrowed
        _ = engine.extend(Array(ids.prefix(depth)))
        let mark = engine.bookmark()
        engine.retain(from: mark.pos)
        var out = ["depth \(depth), \(rounds) rounds a size, the narrow "
                       + "kernels to \(narrowed) tokens"]
        var one = 0.0
        for size in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
            let batch = Array(ids[depth ..< depth + size])
            var best = Double.infinity
            for _ in 0 ..< rounds {
                let began = Date()
                engine.forward(tokens: batch[...])
                _ = engine.logits(row: size - 1)
                best = min(best, Date().timeIntervalSince(began))
                engine.restore(mark)
            }
            if size == 1 { one = best }
            out.append(String(
                format: "batch %2d  %6.2f ms  %5.2f ms a token  %4.2f of "
                    + "one token", size, best * 1000,
                best * 1000 / Double(size), best / one))
        }
        return out.joined(separator: "\n")
    }

    public static func copy(path: String, ids: [Int32], repeated: Int,
                            decode: Int) throws -> String {
        var out: [String] = []
        var first: [Int32] = []
        for drafts in [false, true] {
            let engine = try InklingMetal(
                path: path, capacity: ids.count + repeated + decode + 64)
            if drafts {
                engine.loadLookup(NgramLookup(longest: InklingChat.drafts))
            }
            var next = engine.extend(ids + ids.prefix(repeated))
            var wrote: [Int32] = []
            let began = Date()
            for _ in 0..<decode {
                wrote.append(next)
                next = engine.decode(next)
            }
            let seconds = Date().timeIntervalSince(began)
            engine.dropQueued()
            let spec = engine.drainSpecTurn()
            if !drafts { first = wrote }
            let same = zip(first, wrote).prefix { a, b in a == b }.count
            out.append(String(
                format: "%@ tg%d %.1f t/s, %d cycles, %d of %d drafts "
                    + "accepted, %d tokens as the plain decode",
                drafts ? "lookup" : "plain ", decode,
                Double(decode) / seconds, spec?.cycles ?? 0,
                spec?.accepted ?? 0, spec?.drafted ?? 0, same))
        }
        return out.joined(separator: "\n")
    }

    public static func reply(_ chat: InklingChat, ids: [Int32],
                             decode: Int, drafts: Bool, sampled: Bool)
        -> (wrote: [Int32], seconds: Double, spec: SpecTurn?) {
        let engine = chat.engine
        engine.reset()
        engine.setSpeculation(drafts)
        let preset = chat.samplingPresets.select(thinking: false,
                                                 vision: false)
        engine.sampler = sampled
            ? Sampler(vocabSize: engine.cfg.nVocab, config: preset) : nil
        var next = engine.extend(ids)
        var wrote: [Int32] = []
        let began = Date()
        while wrote.count < decode && !chat.tokenizer.eosIds.contains(next) {
            wrote.append(next)
            next = engine.decode(next)
        }
        let seconds = Date().timeIntervalSince(began)
        engine.dropQueued()
        return (wrote, seconds, engine.drainSpecTurn())
    }

    static func logProbs(_ logits: [Float]) -> [Double] {
        let top = Double(logits.max() ?? 0)
        var sum = 0.0
        for v in logits { sum += exp(Double(v) - top) }
        let norm = top + log(sum)
        return logits.map { v in Double(v) - norm }
    }

    public static func drift(path: String, ids: [Int32], batch: Int,
                             half: Bool = false,
                             narrowed: Int = 0) throws -> String {
        let exact = try InklingMetal(path: path, capacity: ids.count + 8,
                                     batch: 1)
        let fast = try InklingMetal(path: path, capacity: ids.count + 8,
                                    batch: batch, half: half)
        fast.narrowed = narrowed
        var want: [[Double]] = []
        for id in ids {
            exact.forward(tokens: [id])
            want.append(logProbs(exact.logits()))
        }
        var got: [[Double]] = []
        var at = 0
        while at < ids.count {
            let end = min(ids.count, at + batch)
            fast.forward(tokens: ids[at..<end])
            for row in 0..<fast.rows {
                got.append(logProbs(fast.logits(row: row)))
            }
            at = end
        }
        var nllExact = 0.0
        var nllFast = 0.0
        var divergence = 0.0
        var worst = 0.0
        var same = 0
        for i in 0..<(ids.count - 1) {
            let next = Int(ids[i + 1])
            nllExact -= want[i][next]
            nllFast -= got[i][next]
            var kl = 0.0
            for v in 0..<want[i].count where want[i][v] > -30 {
                kl += exp(want[i][v]) * (want[i][v] - got[i][v])
            }
            divergence += kl
            worst = max(worst, kl)
            let a = want[i].indices.max { x, y in want[i][x] < want[i][y] }
            let b = got[i].indices.max { x, y in got[i][x] < got[i][y] }
            same += a == b ? 1 : 0
        }
        let n = Double(ids.count - 1)
        return String(
            format: "tokens %d batch %d\nnll exact %.4f\nnll batch %.4f\n"
                + "mean KL %.6f\nworst KL %.6f\nsame top token %d of %d",
            ids.count, batch, nllExact / n, nllFast / n, divergence / n,
            worst, same, ids.count - 1)
    }

    public static func run(path: String, ids: [Int32], top: Int,
                           taps: Bool, gpu: Bool,
                           batch: Int) throws -> String {
        var out: [String] = []
        var sums: [String: Double] = [:]
        var order: [String] = []
        let tap: (String, Int, [Float]) -> Void = { name, slot, x in
            let key = "\(name)[\(slot)]"
            if sums[key] == nil { order.append(key) }
            sums[key] = x.reduce(name == "result_norm" ? 0
                                                       : sums[key] ?? 0) {
                s, v in s + Double(v)
            }
        }
        var logits: [Float] = []
        let began = Date()
        if gpu {
            let engine = try InklingMetal(path: path)
            if taps { engine.tap = tap }
            if Flags.on("metal-timing") { engine.profile = [:] }
            engine.width = batch
            _ = engine.extend(ids)
            logits = engine.logits()
            for (name, seconds) in (engine.profile ?? [:]).sorted(by: {
                a, b in a.value > b.value
            }) {
                out.append(String(format: "%7.3f ms a token  %@",
                                  seconds * 1000 / Double(ids.count), name))
            }
        } else {
            let engine = try InklingEngine(path: path)
            if taps { engine.tap = tap }
            var hidden: [Float] = []
            for id in ids { hidden = engine.forward(token: Int(id)) }
            logits = engine.logits(hidden)
        }
        out.append(String(format: "%d tokens in %.2fs", ids.count,
                          Date().timeIntervalSince(began)))
        for key in order {
            out.append(String(format: "%@ n=0 sum=%.6f", key, sums[key]!))
        }
        let ranked = (0..<logits.count).sorted { a, b in
            logits[a] > logits[b]
        }
        for id in ranked.prefix(top) {
            out.append(String(format: "top id %d logit %.4f", id,
                              logits[id]))
        }
        return out.joined(separator: "\n")
    }
}
