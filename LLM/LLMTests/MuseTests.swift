import Foundation
import Testing
@testable import LLM

let museRepo = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
let museFile = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
let museGgufPath = TestWeights.skipped ? nil : TestWeights.clone(
    museRepo, museFile)

let museAbsent = "no \(museFile): clone \(museRepo) under "
    + "~/huggingface.co or ~/Models"

@Suite(.serialized, .enabled(if: museGgufPath != nil,
                             Comment(rawValue: museAbsent)))
struct MuseTests {

    struct Row: Decodable {
        let name: String
        let special: Bool
        let text: String
        let ids: [Int32]
    }

    struct Tokens: Decodable {
        let rows: [Row]
    }

    struct Layers: Decodable {
        let ids: [Int32]
        let sums: [Double]
        let next: Int
    }

    static func fixture<T: Decodable>(_ name: String,
                                      as type: T.Type) throws -> T {
        let url = URL(fileURLWithPath: TestWeights.repoRoot)
            .appendingPathComponent("LLM/LLMTests/fixtures/" + name)
        return try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }

    static func linked(_ path: String) throws -> String {
        let link = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        try FileManager.default.createSymbolicLink(
            atPath: link, withDestinationPath: path)
        return link
    }

    @Test func theTokenizerGivesTheIdsOfLlamaTokenize() throws {
        let path = try #require(museGgufPath)
        let rows = try MuseTests.fixture("muse-tokens.json",
                                         as: Tokens.self).rows
        let tok = try Family.wire(path).tokens
        #expect(rows.count >= 13)
        for row in rows {
            let got = tok.encode(row.text, addSpecial: row.special)
            let same = zip(got, row.ids).prefix { a, b in a == b }.count
            let note = "\(row.name): \(got.count) ids for "
                + "\(row.ids.count), the same up to \(same)"
            #expect(got == row.ids, "\(note)")
            #expect(tok.decode(row.ids) == row.text, "\(row.name)")
        }
    }

    @Test func theTemplateGetsOneBosAndTheChatStopsAtTwoIds() throws {
        let path = try #require(museGgufPath)
        let tok = try Family.wire(path).tokens
        let opened = tok.encode(tok.bosToken + "Hi", addSpecial: true)
        #expect(tok.bosToken == "<|begin_of_text|>")
        #expect(opened.filter { id in id == 200000 } == [200000])
        #expect(opened.first == 200000)
        #expect(tok.encode("Hi", addSpecial: true).contains(200000) == false)
        #expect(tok.eosIds == [200001, 200008])
        #expect(tok.encode("<|eom|>", addSpecial: true) == [200007])
    }

    @Test func theReaderTakesTheShapeFromTheTensorsAndTheKeys() throws {
        let path = try #require(museGgufPath)
        let c = try MuseModel(path: path).cfg
        let global = c.windowed.indices.filter { i in !c.windowed[i] }
        #expect(c.nLayer == 52 && c.nEmbd == 6656 && c.nFF == 19968)
        #expect(c.nHead == 32 && c.nHeadKV == 2 && c.headDim == 128)
        #expect(c.nVocab == 202048 && c.context == 1048576)
        #expect(c.window == 2048 && c.rotated == 128)
        #expect(global == Array(stride(from: 3, to: 52, by: 4)))
        #expect(c.ropeBase == 500000 && c.eps == 1e-5 && c.softcap == 20)
        #expect(abs(c.logitScale - 0.1961161345) < 1e-7)
        #expect(c.first(key: 2047, layer: 0) == 0)
        #expect(c.first(key: 2048, layer: 0) == 1)
        #expect(c.first(key: 5000, layer: 3) == 0)
    }

    @Test func aFileWithNoTensorOrNoKeyFailsItsLoadByName() throws {
        let path = try MuseTests.linked(try #require(museGgufPath))
        let file = URL(fileURLWithPath: path).lastPathComponent
        for name in ["blk.7.attn_gate.weight", "blk.51.post_ffw_norm.weight",
                     "output.weight"] {
            GGUF.hides.hide([name], of: path)
            #expect { try MuseModel(path: path) } throws: { error in
                "\(error)".contains(name) && "\(error)".contains(file)
            }
        }
        for key in ["muse-glimmer.logit_scale",
                    "muse-glimmer.attention.sliding_window",
                    "muse-glimmer.attention.sliding_window_pattern"] {
            GGUF.hides.hide([key], of: path)
            #expect { try MuseModel(path: path) } throws: { error in
                "\(error)".contains(key) && "\(error)".contains(file)
            }
        }
        GGUF.hides.hide([], of: path)
        #expect(throws: Never.self) { _ = try MuseModel(path: path) }
        #expect(throws: Never.self) { _ = try Family.load(path) }
    }

    static func layerSums(of engine: any Tapped, layers: Int) throws {
        let want = try MuseTests.fixture("muse-layers.json", as: Layers.self)
        var got = [Double](repeating: 0, count: layers)
        let logits = engine.tapped(want.ids) { name, layer, x in
            if name == "l_out" {
                got[layer] += x.reduce(0) { s, v in s + Double(v) }
            }
        }
        #expect(want.sums.count == layers - 1)
        for (layer, sum) in want.sums.enumerated() {
            let limit = MuseTests.apart + MuseTests.share * abs(sum)
            let note = "layer \(layer): llama.cpp sums \(sum), here "
                + "\(got[layer])"
            #expect(abs(got[layer] - sum) < limit, "\(note)")
        }
        #expect(Vectors.argmax(logits) == want.next)
        #expect(engine.pos == want.ids.count)
    }

    @Test func eightTokensGiveTheLayerOutputsOfLlamaCpp() throws {
        let cpu = try MuseEngine(path: try #require(museGgufPath))
        try MuseTests.layerSums(of: cpu, layers: cpu.cfg.nLayer)
    }

    static let apart = 4.0
    static let share = 0.004
}
