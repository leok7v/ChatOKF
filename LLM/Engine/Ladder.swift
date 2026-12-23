import Foundation

package enum Ladder {

    package static let read = 512
    package static let written = 128
    package static let warmups = 2

    static func ids(_ count: Int, from base: Int, by step: Int) -> [Int32] {
        (0..<count).map { k in Int32(base + (k * step) % 9000) }
    }

    package static func run(_ engine: any Loom, depths: [Int],
                           rounds: Int) -> String {
        for _ in 0..<warmups { _ = rung(engine, depth: 0, rounds: 0) }
        return depths.map { depth in
            rung(engine, depth: depth, rounds: rounds)
        }.joined()
    }

    static func rung(_ engine: any Loom, depth: Int, rounds: Int) -> String {
        let deep = ids(depth, from: 2000, by: 53)
        let prompt = ids(read, from: 1000, by: 37)
        var out = ""
        var laid = 0
        for round in 0...rounds {
            if laid != 0 && engine.restorable(laid) {
                engine.back(laid)
            } else {
                laid = lay(engine, deep)
            }
            let t0 = Date()
            var cur = engine.extend(prompt)
            let reading = Date().timeIntervalSince(t0)
            let t1 = Date()
            for _ in 0..<written { cur = engine.decode(cur) }
            let writing = Date().timeIntervalSince(t1)
            out += line(engine, depth: depth, warm: round == 0,
                        reading: reading, writing: writing)
        }
        if laid != 0 { engine.drop(laid) }
        return out
    }

    static func lay(_ engine: any Loom, _ deep: [Int32]) -> Int {
        var slot = 0
        engine.reset()
        if !deep.isEmpty {
            _ = engine.extend(deep)
            slot = engine.mark()
            engine.hold([slot])
        }
        return slot
    }

    static func line(_ engine: any Loom, depth: Int, warm: Bool,
                     reading: Double, writing: Double) -> String {
        let want = depth + read + written
        let held = engine.refusal == nil && engine.pos >= want
        var said = "refused: the engine holds \(engine.pos) of \(want) tokens"
        if held {
            said = String(format: "pp%d %.1f t/s, tg%d %.1f t/s", read,
                          Double(read) / reading, written,
                          Double(written) / writing)
        }
        let head = warm ? "warm-up " : ""
        return head + "d\(depth) " + said + "\n"
    }
}
