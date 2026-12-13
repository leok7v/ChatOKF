import Foundation

public enum Qwen4Probe {

    public static func taps(path: String, prompt: String) throws -> String {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let ids = tok.encode(prompt, addSpecial: true)
        let engine = Qwen4Engine(model)
        var rows: [String: [[Float]]] = [:]
        var order: [String] = []
        var last: [Float] = []
        for id in ids {
            last = engine.step(id) { name, il, v in
                let key = il < 0 ? name : "\(name)-\(il)"
                if rows[key] == nil { order.append(key) }
                rows[key, default: []].append(v)
            }
        }
        let listed = ids.map { id in String(id) }.joined(separator: " ")
        var out = "ids \(listed)\n"
        for key in order {
            let all = rows[key]!
            let sum = all.reduce(Float(0)) { acc, row in
                acc + row.reduce(0, +)
            }
            out += "\(key) sum \(sum)\n"
            for row in all { out += "  " + edges(row) + "\n" }
        }
        out += "top " + best(engine.logits(last)) + "\n"
        return out
    }

    static func best(_ logits: [Float]) -> String {
        let top = logits.max() ?? 0
        let total = logits.reduce(Float(0)) { acc, v in acc + expf(v - top) }
        let five = logits.indices.sorted { a, b in logits[a] > logits[b] }
            .prefix(5)
        return five.map { i in
            String(format: "%d:%.3f", i, expf(logits[i] - top) / total)
        }.joined(separator: " ")
    }

    static func edges(_ row: [Float]) -> String {
        let pick = Array(row.prefix(3)) + Array(row.suffix(3))
        return pick.map { v in String(format: "%.4f", v) }
            .joined(separator: " ")
    }

    public static func greedy(path: String, prompt: String, count: Int,
                              metal: Bool, draft: Bool = false,
                              look: Bool = false) throws -> [Int32] {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let engine: any Loom = metal ? try Qwen4MetalEngine(model)
                                     : Qwen4Engine(model)
        engine.setSpeculation(draft || look)
        if let m = engine as? Qwen4MetalEngine {
            m.heads = draft
        }
        if look, let m = engine as? Qwen4MetalEngine {
            m.loadLookup(NgramLookup(longest: Qwen4Chat.drafts),
                         stops: tok.eosIds)
        }
        var cur = engine.extend(tok.encode(prompt, addSpecial: true))
        var out: [Int32] = []
        (engine as? Qwen4MetalEngine)?.clearHost()
        let gpu0 = engine.gpuSeconds
        let t0 = Date()
        while out.count < count {
            out.append(cur)
            cur = engine.decode(cur)
        }
        Diag.shared.report(String(
            format: "[q4] %d tokens: wall %.1f ms, gpu %.1f ms a token",
            count, Date().timeIntervalSince(t0) * 1000 / Double(count),
            (engine.gpuSeconds - gpu0) * 1000 / Double(count)))
        Diag.shared.report("[q4] text " + tok.decode(out))
        if let m = engine as? Qwen4MetalEngine {
            Diag.shared.report("[q4] host " + m.hostMs.map { k, v in
                String(format: "%@ %.0f ms", k, v)
            }.sorted().joined(separator: ", "))
        }
        if let t = engine.drainSpecTurn() {
            Diag.shared.report("[q4] drafts: \(t.cycles) cycles, "
                               + "\(t.accepted) of \(t.drafted) accepted")
        }
        return out
    }

    public static func park(path: String, prompt: String, count: Int,
                            draft: Bool) throws -> String {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let engine = try Qwen4MetalEngine(model)
        engine.setSpeculation(draft)
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("q4park-\(UUID().uuidString)")
        let first = engine.extend(tok.encode(prompt, addSpecial: true))
        try engine.export(dir)
        let at = engine.pos
        var a: [Int32] = [first]
        while a.count < count { a.append(engine.decode(a.last!)) }
        engine.detach()
        try engine.attach(dir)
        let back = engine.pos
        var b: [Int32] = [first]
        while b.count < count { b.append(engine.decode(b.last!)) }
        try? FileManager.default.removeItem(at: dir)
        return "parked at \(at), attached at \(back), "
            + "same \(a == b)\n\(a)\n\(b)"
    }

    public static func metalDrafter(path: String, prompt: String) throws
        -> String {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let engine = try Qwen4MetalEngine(model)
        engine.setSpeculation(false)
        let ids = tok.encode(prompt, addSpecial: true)
        let anchor = engine.extend(ids)
        let t0 = Date()
        let drafted = engine.draft(anchor)
        let ms = Date().timeIntervalSince(t0) * 1000
        return "anchor \(anchor) drafted \(drafted) "
            + String(format: "in %.1f ms", ms)
    }

    public static func perplexity(path: String, text: String, count: Int,
                                  table: Bool) throws -> Double {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let engine = try Qwen4MetalEngine(model)
        engine.table = table
        let ids = Array(tok.encode(text, addSpecial: true).prefix(count))
        var nll = 0.0
        var logits = engine.single(ids[0]) ?? []
        for k in 1..<ids.count {
            let top = logits.max() ?? 0
            let sum = logits.reduce(Double(0)) { acc, v in
                acc + Double(expf(v - top))
            }
            nll += log(sum) - Double(logits[Int(ids[k])] - top)
            logits = engine.single(ids[k]) ?? []
        }
        return exp(nll / Double(ids.count - 1))
    }

    public static func profile(path: String, width: Int) throws -> String {
        let model = try QwenModel(path: path)
        let engine = try Qwen4MetalEngine(model)
        let depth = max(5, Flags.int("q4-at") ?? 5)
        _ = engine.extend((0..<depth).map { k in Int32(2000 + (k * 53) % 9000) })
        let ids = (0..<width).map { k in Int32(1000 + (k * 37) % 9000) }
        let t0 = Date()
        let rows = engine.profile(ids)
        let wall = Date().timeIntervalSince(t0) * 1000
        return String(format: "wall %.1f ms for %d tokens\n", wall, width)
            + rows.map { row in
            String(format: "%8.3f ms  %@", row.ms, row.kernel)
        }.joined(separator: "\n")
    }

    public static func prefill(path: String, width: Int) throws -> String {
        let model = try QwenModel(path: path)
        let engine = try Qwen4MetalEngine(model)
        engine.groups = !Flags.on("q4-loop")
        let ids = (0..<width).map { k in Int32(1000 + (k * 37) % 9000) }
        _ = engine.extend(Array(ids.prefix(8)))
        var out = ""
        for _ in 0 ..< max(1, Flags.int("rounds") ?? 1) {
            engine.reset()
            engine.clearHost()
            let gpu0 = engine.gpuSeconds
            let t0 = Date()
            _ = engine.extend(ids)
            let wall = Date().timeIntervalSince(t0) * 1000
            let host = engine.hostMs.map { k, v in
                String(format: "%@ %.0f ms", k, v)
            }.sorted().joined(separator: ", ")
            out += String(format: "%d tokens: wall %.0f ms, gpu %.0f ms; ",
                          width, wall, (engine.gpuSeconds - gpu0) * 1000)
                + host + "\n"
        }
        return out
    }

    public static func kernels(path: String) throws -> String {
        let model = try QwenModel(path: path)
        let engine = try Qwen4MetalEngine(model)
        let tok = try Tokenizer(gguf: model.gguf)
        let text = (try? String(contentsOfFile: "README.md", encoding: .utf8))
            ?? ""
        let ids = Array(tok.encode(text, addSpecial: true).prefix(512))
        let g = engine.checkGroups(ids)
        return engine.checkPick() + String(
            format: "; ppl of 512 tokens: looped %.4f, grouped %.4f",
            g.looped, g.grouped)
    }

    public static func router(path: String, text: String) throws
        -> String {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let engine = try Qwen4MetalEngine(model)
        let ids = tok.encode(text, addSpecial: true)
        let found = engine.checkRouter(ids)
        return "router of \(ids.count) tokens: \(found.rows) rows, "
            + "\(found.sets) with another set of experts than a decode, "
            + "\(found.orders) with another order"
    }

    public static func drafter(path: String, prompt: String) throws
        -> String {
        let model = try QwenModel(path: path)
        let tok = try Tokenizer(gguf: model.gguf)
        let shape = try HeaderKey.found(DraftShape(model.gguf),
                                        "dflash.block_count")
        let draft = Qwen4Draft(model.gguf, shape, embed: model.tokEmbd,
                               head: model.output)
        let engine = Qwen4Engine(model)
        engine.tapLayers = shape.targets
        let ids = tok.encode(prompt, addSpecial: true)
        var last: [Float] = []
        for id in ids {
            last = engine.step(id)
            draft.inject(engine.taps, pos: engine.pos - 1)
        }
        var cur = Int32(Vectors.argmax(engine.logits(last)))
        let anchor = cur
        var greedy: [Int32] = []
        while greedy.count < shape.block - 1 {
            cur = engine.decode(cur)
            greedy.append(cur)
        }
        let drafted = draft.draft(anchor, pos0: ids.count)
        var accepted = 0
        while accepted < drafted.count
              && drafted[accepted] == greedy[accepted] {
            accepted += 1
        }
        return "anchor \(anchor) greedy \(greedy) drafted \(drafted) "
            + "accepted \(accepted) of \(drafted.count)"
    }
}
