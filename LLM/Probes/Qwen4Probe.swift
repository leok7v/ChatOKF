import Foundation
import LLM

package enum Qwen4Probe {

    private static func ids(_ path: String, _ text: String) throws
        -> [Int32] {
        try Family.wire(path).tokens.encode(text, addSpecial: true)
    }

    private static func engine(_ path: String) throws -> Qwen4MetalEngine {
        try Qwen4MetalEngine(QwenModel(path: path))
    }

    package static func perplexity(path: String, text: String, count: Int,
                                  table: Bool) throws -> Double {
        let engine = try engine(path)
        engine.table = table
        let ids = Array(try ids(path, text).prefix(count))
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

    package static func prefill(path: String, width: Int) throws -> String {
        let engine = try engine(path)
        engine.groups = !Flags.on("q4-loop")
        let ids = (0..<width).map { k in Int32(1000 + (k * 37) % 9000) }
        _ = engine.extend(Array(ids.prefix(8)))
        var out = ""
        for _ in 0 ..< max(1, Flags.int("rounds") ?? 1) {
            engine.reset()
            _ = engine.look(.host)
            let gpu0 = engine.gpuSeconds
            let t0 = Date()
            _ = engine.extend(ids)
            let wall = Date().timeIntervalSince(t0) * 1000
            let host = engine.look(.host)!.rows.map { r in
                String(format: "%@ %.0f ms", r.kernel, r.ms)
            }.sorted().joined(separator: ", ")
            out += String(format: "%d tokens: wall %.0f ms, gpu %.0f ms; ",
                          width, wall, (engine.gpuSeconds - gpu0) * 1000)
                + host + "\n"
        }
        return out
    }

    package static func kernels(path: String) throws -> String {
        let engine = try engine(path)
        let text = (try? String(contentsOfFile: "README.md", encoding: .utf8))
            ?? ""
        let g = engine.checkGroups(Array(try ids(path, text).prefix(512)))
        return engine.checkPick() + String(
            format: "; ppl of 512 tokens: looped %.4f, grouped %.4f",
            g.looped, g.grouped)
    }

    package static func router(path: String, text: String) throws
        -> String {
        let ids = try ids(path, text)
        let found = try engine(path).checkRouter(ids)
        return "router of \(ids.count) tokens: \(found.rows) rows, "
            + "\(found.sets) with another set of experts than a decode, "
            + "\(found.orders) with another order"
    }

    package static func drafter(path: String, prompt: String) throws
        -> String {
        let engine = Qwen4Engine(try QwenModel(path: path))
        let head = try Family.reference(of: engine)
        var last: [Float] = []
        for id in try ids(path, prompt) {
            last = head.follow(id, on: engine, behind: 0).logits
        }
        let anchor = Int32(Vectors.argmax(last))
        var cur = anchor
        var greedy: [Int32] = []
        while greedy.count < head.size - 1 {
            cur = engine.decode(cur)
            greedy.append(cur)
        }
        let drafted = head.draft(anchor: anchor, count: head.size - 1,
                                 rows: nil, along: []).ids
        var accepted = 0
        while accepted < drafted.count
              && drafted[accepted] == greedy[accepted] {
            accepted += 1
        }
        return "anchor \(anchor) greedy \(greedy) drafted \(drafted) "
            + "accepted \(accepted) of \(drafted.count)"
    }
}
