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

    public static func tune(_ engine: any Loom, batch: Int?, tensors: Bool) {
        if let engine = engine as? InklingMetal {
            engine.width = batch ?? engine.width
            engine.tensors = tensors
            engine.narrows = !Flags.on("wide-experts")
        }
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
}
