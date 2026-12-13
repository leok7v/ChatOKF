import Foundation
import Testing
@testable import LLM

let inklingGgufPath = TestWeights.find("Inkling-2-Mini")

@Suite(.serialized, .enabled(
    if: inklingGgufPath != nil && MetalContext.supported,
    Comment(rawValue: TestWeights.missing("Inkling-2-Mini"))))
struct InklingOracleTests {

    static let perToken = 0.01 / 3

    static func corpus(_ path: String, _ count: Int) throws -> [Int32] {
        let url = URL(fileURLWithPath: TestWeights.repoRoot)
            .appendingPathComponent("LLM/fixtures/pplit/pplit-corpus.txt")
        let text = try String(contentsOf: url, encoding: .utf8)
        return Array(try InklingGate.tokenize(path: path, text)
            .prefix(count))
    }

    static func scored(_ logits: [Float], _ next: Int32)
        -> (top: Int, nll: Double) {
        (Vectors.argmax(logits), -InklingGate.logProbs(logits)[Int(next)])
    }

    static func noise(_ w: Int, _ h: Int) -> InklingPixels {
        InklingPixels(pixels: (0..<(w * h * 3)).map { i in
            Float((i * 7919) % 255) / 127.5 - 1
        }, width: w, height: h)
    }

    @Test func tokensPastTheTapsGiveTheLayerOutputsOfTheCPUEngine()
        throws {
        let path = try #require(inklingGgufPath)
        let ids: [Int32] = [371, 151451, 149879, 151194, 149884, 152717]
        var want: [Int: Double] = [:]
        let cpu = try InklingEngine(path: path)
        cpu.tap = { name, slot, x in
            if name == "l_out" {
                want[slot, default: 0] += x.reduce(0) { s, v in
                    s + Double(v)
                }
            }
        }
        let next = cpu.extend(ids)
        let slots = cpu.cfg.slots
        let taps = cpu.cfg.taps
        #expect(ids.count >= 2 * (taps - 1),
                "the prompt does not fill the taps of two batches")
        #expect(want.count == slots)
        for step in [1, taps - 1] {
            let gpu = try InklingMetal(path: path, capacity: 16)
            gpu.width = step
            gpu.exact = true
            var got: [Int: Double] = [:]
            gpu.tap = { name, slot, x in
                if name == "l_out" {
                    got[slot, default: 0] += x.reduce(0) { s, v in
                        s + Double(v)
                    }
                }
            }
            #expect(gpu.extend(ids) == next, "batches of \(step)")
            #expect(got.count == slots)
            for slot in 0..<slots {
                let w = want[slot] ?? 0
                let g = got[slot] ?? .infinity
                let limit = InklingOracleTests.perToken * Double(ids.count)
                    + 1e-4 * abs(w)
                let note = "batches of \(step), slot \(slot): the CPU "
                    + "sums \(w), Metal \(g)"
                #expect(abs(w - g) < limit, "\(note)")
            }
        }
    }

    @Test func aBatchOnTheTilesOfTheAppKeepsTheTopTokensOfOneAtATime()
        throws {
        let path = try #require(inklingGgufPath)
        let ids = try InklingOracleTests.corpus(path, 512)
        let exact = try InklingMetal(path: path, capacity: ids.count + 8,
                                     batch: 1)
        exact.exact = true
        var want: [(top: Int, nll: Double)] = []
        for (i, id) in ids.dropLast().enumerated() {
            exact.forward(tokens: [id])
            want.append(InklingOracleTests.scored(exact.logits(),
                                                  ids[i + 1]))
        }
        let fast = try InklingMetal(path: path, capacity: ids.count + 8,
                                    batch: ids.count)
        fast.exact = false
        fast.forward(tokens: ids.dropLast())
        var same = 0
        var apart = 0.0
        #expect(fast.rows == want.count)
        for row in 0..<min(fast.rows, want.count) {
            let got = InklingOracleTests.scored(fast.logits(row: row),
                                                ids[row + 1])
            same += got.top == want[row].top ? 1 : 0
            apart += got.nll - want[row].nll
        }
        let n = want.count
        let note = "the same top token at \(same) of \(n) rows, the mean "
            + "NLL moved by \(apart / Double(max(1, n)))"
        print("[tiles] " + note)
        #expect(same * 100 >= n * 96, "\(note)")
        #expect(abs(apart) < 0.03 * Double(n), "\(note)")
    }

    @Test func theTowerOfTheCatalogFileIsTheTowerOfTheCPU() throws {
        let path = try #require(inklingGgufPath)
        let cpu = try InklingViT(path: path)
        let gpu = try InklingMetalViT(path: path)
        let c = cpu.cfg
        let px = InklingOracleTests.noise(6 * c.align, 4 * c.align)
        let want = cpu.forward(px)
        let got = try gpu.forward(px)
        let d = c.projDim
        #expect(got.count == want.count && want.count == 24 * d)
        var least = Double.infinity
        for r in 0..<(min(got.count, want.count) / d) {
            least = min(least, Vectors.cosine(
                Array(got[(r * d)..<((r + 1) * d)]),
                Array(want[(r * d)..<((r + 1) * d)])))
        }
        let whole = Vectors.cosine(got, want)
        #expect(whole > 0.999, "the whole cosine is \(whole)")
        #expect(least > 0.999, "the worst row cosine is \(least)")
    }
}
