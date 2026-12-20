import Foundation
import LLM

package enum InklingDraftGate {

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

    static func trunk(path: String, room: Int,
                      gpu: Bool) throws -> any Tapped {
        let out: any Tapped
        if gpu {
            out = try InklingMetal(path: path, capacity: room)
        } else {
            out = try InklingEngine(path: path)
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

    package static func quality(trunkPath: String, headPath: String,
                               ids: [Int32], depth: Int, decode: Int = 256,
                               rows: Int? = nil, gpu: Bool = false)
        throws -> String {
        let total = ids.count + decode
        let engine = try trunk(path: trunkPath, room: total + 8, gpu: gpu)
        let head = try Family.reference(head: headPath, of: engine)
        precondition(depth >= 1 && depth < (rows ?? head.size),
                     "depth \(depth) does not fit the block")
        precondition(!ids.isEmpty, "no text to read")
        var path = ids
        var greedy: [Int32] = []
        var text = [Tally](repeating: Tally(), count: depth)
        var free = [Tally](repeating: Tally(), count: depth)
        var runs: [Int] = []
        let began = Date()
        for at in 0..<total {
            let read = head.follow(path[at], on: engine, behind: depth)
            greedy.append(Int32(Vectors.argmax(read.logits)))
            if path.count < total && at + 1 == path.count {
                path.append(greedy[at])
            }
            let p = at - depth
            let inText = p + depth < ids.count
            let wrote = p + 1 >= ids.count
            if p >= 0 && (inText || wrote) {
                let got = head.draft(
                    anchor: path[p + 1], count: depth, rows: rows,
                    along: Array(path[(p + 2)...].prefix(depth - 1)))
                let placed = got.logits.enumerated().map { j, row in
                    rank(row, greedy[p + 1 + j])
                }
                for (j, r) in placed.enumerated() {
                    if inText { text[j].add(r) }
                    if wrote { free[j].add(r) }
                }
                if wrote { runs.append(placed.prefix { r in r == 1 }.count) }
            }
        }
        let seconds = Date().timeIntervalSince(began)
        var out = [
            "head \((headPath as NSString).lastPathComponent)",
            "trunk \((trunkPath as NSString).lastPathComponent) on the "
                + (gpu ? "GPU" : "CPU"),
            "\(ids.count) tokens of text, then \(decode) greedy tokens, "
                + "\(rows ?? head.size) block rows, depth \(depth)",
            String(format: "%.1f s", seconds)]
        out += table("text path, the trunk's token given the text", text)
        out += table("greedy path, the trunk's own tokens", free)
        if !runs.isEmpty { out += chains(runs, depth: depth) }
        return out.joined(separator: "\n")
    }

    static func drafted(_ engine: InklingMetal, _ anchor: Int32,
                        _ count: Int) -> [Int32] {
        engine.look(.headDraft(anchor: anchor, count: count))!.ids
    }

    static func fastest(_ rounds: Int, _ body: () -> Void) -> Double {
        var best = Double.infinity
        for _ in 0..<rounds {
            let began = Date()
            body()
            best = min(best, Date().timeIntervalSince(began))
        }
        return best
    }

    package static func metal(trunkPath: String, headPath: String,
                             ids: [Int32], depth: Int, every: Int = 8,
                             rounds: Int = 9) throws -> String {
        let engine = try InklingMetal(path: trunkPath,
                                      capacity: ids.count + 64)
        let cpu = try Family.reference(head: headPath, of: engine)
        try engine.loadHead(path: headPath, drafts: depth)
        precondition(ids.count >= 2, "the check needs two tokens")
        var calls = 0
        var whole = 0
        var first = 0
        for (at, id) in ids.dropLast().enumerated() {
            _ = cpu.follow(id, on: engine, behind: 0)
            if at % every == every - 1 {
                let want = cpu.draft(anchor: ids[at + 1], count: depth,
                                     rows: depth + 1, along: []).ids
                let got = drafted(engine, ids[at + 1], depth)
                calls += 1
                whole += want == got ? 1 : 0
                first += want[0] == got[0] ? 1 : 0
            }
        }
        let best = fastest(rounds) {
            _ = drafted(engine, ids[ids.count - 1], depth)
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

    package static func depths(trunkPath: String, headPath: String,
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
            let best = fastest(rounds) { _ = drafted(engine, anchor, drafts) }
            out.append(String(format: "depth %6d  %6.2f ms", depth,
                              best * 1000))
            depth *= 2
        }
        let parts = engine.look(.headProfile(anchor: 0, count: drafts))!.rows
            .sorted { a, b in a.ms > b.ms }
        for r in parts.prefix(14) {
            out.append(String(format: "%7.3f ms  %@", r.ms, r.kernel))
        }
        return out.joined(separator: "\n")
    }

    static func sum(_ all: [[String: DraftCost]]) -> [String: DraftCost] {
        all.reduce(into: [:]) { out, costs in
            for (part, cost) in costs {
                var all = out[part] ?? cost
                if out[part] != nil {
                    all.seconds += cost.seconds
                    all.calls += cost.calls
                }
                out[part] = all
            }
        }
    }

    package static func timing(trunkPath: String, headPath: String,
                              ids: [Int32], depth: Int, rows: Int? = nil,
                              rounds: Int = 5, gpu: Bool = false)
        throws -> String {
        let engine = try trunk(path: trunkPath, room: ids.count + 8, gpu: gpu)
        var began = Date()
        let head = try Family.reference(head: headPath, of: engine)
        let loaded = Date().timeIntervalSince(began)
        precondition(ids.count >= 2, "the timing needs two tokens")
        let commits = sum(ids.dropLast().map { id in
            head.follow(id, on: engine, behind: 0).costs
        })
        let anchor = ids[ids.count - 1]
        _ = head.draft(anchor: anchor, count: depth, rows: rows, along: [])
        began = Date()
        let drafts = sum((0..<rounds).map { _ in
            head.draft(anchor: anchor, count: depth, rows: rows, along: [])
                .costs
        })
        let wall = Date().timeIntervalSince(began) / Double(rounds)
        var out = [
            "CPU reference timing of the head, not the Metal path",
            "head \((headPath as NSString).lastPathComponent), context "
                + "\(ids.count - 1) positions, \(rows ?? head.size) block "
                + "rows, depth \(depth), \(rounds) rounds",
            String(format: "%9.2f ms  load and dequantize the head",
                   loaded * 1000)]
        for (name, cost) in sum([commits, drafts])
            .sorted(by: { a, b in a.key < b.key }) {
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
