import Foundation

public enum Qwen4Probe {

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
                                        "dflash.block_count", model.gguf)
        let draft = try Qwen4Draft(model.gguf, shape, embed: model.tokEmbd,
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
