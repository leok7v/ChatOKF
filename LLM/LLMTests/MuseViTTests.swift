import Foundation
import Testing
@testable import LLM

let needsMuseTower = ConditionTrait.enabled(
    if: MuseViTTests.whole != nil,
    Comment(rawValue: TestWeights.absent(MuseViTTests.repo,
                                         MuseViTTests.wholeName)))

let needsSmallMuseTower = ConditionTrait.enabled(
    if: MuseViTTests.small != nil,
    Comment(rawValue: TestWeights.absent(MuseViTTests.repo,
                                         MuseViTTests.smallName)))

struct MuseViTTests {

    static let repo = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    static let wholeName = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
    static let smallName = "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

    private static func file(_ name: String) -> String? {
        TestWeights.skipped ? nil : TestWeights.clone(repo, name)
    }

    static let whole = file(wholeName)
    static let small = file(smallName)

    @Test func theGridOfAPictureIsTheGridOfLlamaCpp() {
        let stills: [(Int, Int, Int, Int, Int)] = [
            (512, 382, 1024, 19, 14), (1034, 304, 1024, 37, 11),
            (1473, 2000, 1024, 27, 37), (1473, 2000, 4096, 53, 72),
            (2400, 1788, 4096, 74, 55), (4032, 3024, 1024, 36, 27),
            (61, 53, 1024, 2, 2), (10, 400, 1024, 1, 15),
            (896, 896, 1024, 32, 32), (27, 27, 1024, 1, 1),
            (5000, 20, 1024, 179, 1),
        ]
        for (w, h, most, gw, gh) in stills {
            let g = MusePicture.grid(width: w, height: h, cell: 28,
                                     most: most)
            #expect(g.w == gw && g.h == gh, "\(w)x\(h) gives \(g)")
        }
        let frames: [(Int, Int, Int, Int)] = [
            (512, 382, 9, 7), (1473, 2000, 13, 18), (4032, 3024, 18, 14),
            (61, 53, 1, 1), (5000, 20, 90, 1),
        ]
        for (w, h, gw, gh) in frames {
            let g = MusePicture.grid(width: w, height: h, cell: 56,
                                     most: MusePicture.frameTokens)
            #expect(g.w == gw && g.h == gh, "frame \(w)x\(h) gives \(g)")
        }
    }

    private static func picture(_ w: Int, _ h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                for c in 0..<3 {
                    out[(y * w + x) * 3 + c] =
                        UInt8((x * 7 + y * 13 + c * 29 + x * y) % 256)
                }
            }
        }
        return out
    }

    @Test func theLanczosResizeIsThatOfPillow() {
        let cases: [(Int, Int, Int, Int, Int, Int, [UInt8])] = [
            (37, 23, 56, 28, 601204, 74955645, [0, 29, 58, 3, 32, 61]),
            (100, 60, 28, 28, 300169, 36863174, [17, 46, 75, 44, 73, 102]),
            (64, 48, 64, 84, 2061599, 259184550, [0, 28, 57, 6, 35, 64]),
            (300, 200, 84, 56, 1800497, 226143912,
             [28, 57, 86, 57, 84, 111]),
        ]
        for (w, h, tw, th, sum, weighted, head) in cases {
            let got = Resample.rgb(MuseViTTests.picture(w, h), width: w,
                                   height: h, tw, th, .lanczos)
            var plain = 0
            var placed = 0
            for (i, v) in got.enumerated() {
                plain += Int(v)
                placed += Int(v) * (i % 251 + 1)
            }
            #expect(got.count == tw * th * 3)
            #expect(Array(got.prefix(6)) == head, "\(w)x\(h) to \(tw)x\(th)")
            #expect(plain == sum && placed == weighted,
                    "\(w)x\(h) to \(tw)x\(th): \(plain) \(placed)")
        }
    }

    @Test func aPixelIsScaledThenShiftedAsLlamaCppDoes() {
        let half: [Float] = [0.5, 0.5, 0.5]
        let px = MusePicture.normalized([255, 0, 128], mean: half,
                                        std: half)
        #expect(px == [1, -1, (Float(128) / 255 - 0.5) / 0.5])
        let still = MusePicture.still(
            MuseViTTests.picture(61, 53), width: 61, height: 53, cell: 28,
            most: 1024, mean: half, std: half)
        #expect(still.width == 56 && still.height == 56)
        #expect(still.frames == 1 && still.pixels.count == 56 * 56 * 3)
    }

    @Test func aQ41BlockDecodesAsGgufPy() {
        let hex = "2b2083ab698bd875552649a7bf35e98156d48066"
        var block: [UInt8] = []
        var at = hex.startIndex
        while at < hex.endIndex {
            let next = hex.index(at, offsetBy: 2)
            block.append(UInt8(hex[at..<next], radix: 16) ?? 0)
            at = next
        }
        var out = [Float](repeating: 0, count: 32)
        block.withUnsafeBytes { b in
            Q4_1.dequant(b.baseAddress!, blocks: 1, into: &out)
        }
        let want: [Float] = [
            0.01457977294921875, 0.03086090087890625, 0.006439208984375,
            -0.01798248291015625, -0.01798248291015625,
            -0.0098419189453125,
        ]
        #expect(Array(out.prefix(6)) == want)
    }

    @Test(needsSmallMuseTower)
    func theTensorsOfTheSmallFileDecodeAsGgufPy() throws {
        let g = try GGUF(path: try #require(MuseViTTests.small))
        let cases: [(String, GGUFType, [Float], Double, Double)] = [
            ("v.blk.0.attn_q.weight", .q4_1,
             [-0.000640869140625, 0.0172882080078125,
              -0.0042266845703125, -0.0042266845703125],
             18.56499481201172, 49642.87280654907),
            ("v.blk.49.ffn_up.weight", .q4_1,
             [0.07025909423828125, -0.03490447998046875,
              0.04396820068359375, 0.12284088134765625],
             9992.739051818848, 479311.66760253906),
            ("v.blk.0.attn_v.weight", .q8_0,
             [-0.014840126037597656, -0.00624847412109375, 0,
              -0.0039052963256835938],
             6.68913346529007, 38102.89701706171),
        ]
        for (name, type, far, sum, size) in cases {
            let t = try g.typed(g.tensor(name), Dense.cpuTypes)
            let f = Dense.floats(t)
            var plain = 0.0
            var bare = 0.0
            for v in f {
                plain += Double(v)
                bare += Double(abs(v))
            }
            #expect(t.type == type, "\(name) is \(t.type)")
            #expect(Array(f[1000000..<1000004]) == far, "\(name)")
            #expect(abs(plain - sum) < 1e-6 && abs(bare - size) < 1e-6,
                    "\(name): \(plain) \(bare)")
        }
    }

    @Test func theFramesOfAClipAreThoseOfLlamaCpp() {
        let clips: [(Int, Float, [Int])] = [
            (360, 60, [0, 32, 65, 97, 130, 163, 195, 228, 261, 293, 326,
                       359]),
            (100, 29.97, [0, 19, 39, 59, 79, 99]),
            (7, 30, [0, 6]),
            (1, 30, [0]),
            (240, 23.976, [0, 12, 25, 37, 50, 62, 75, 88, 100, 113, 125,
                           138, 150, 163, 176, 188, 201, 213, 226, 239]),
        ]
        for (total, rate, want) in clips {
            let n = MusePicture.frameCount(total: total, rate: rate)
            #expect(n == want.count, "\(total) frames at \(rate)")
            #expect(MusePicture.frameIndices(total: total, count: n)
                    == want, "\(total) frames at \(rate)")
        }
        let long = MusePicture.frameCount(total: 54000, rate: 30)
        let at = MusePicture.frameIndices(total: 54000, count: long)
        #expect(long == 600 && at[7] == 631 && at[599] == 53999)
        let clip = clips[0].2
        #expect(MusePicture.stamp(pair: 0, indices: clip, rate: 60)
                == "Time: 0.0s")
        #expect(MusePicture.stamp(pair: 2, indices: clip, rate: 60)
                == "<|vid_frame_separator|>Time: 2.2s")
    }

    @Test func aWindowHoldsTheWholePatchesOfOneSquare() {
        let win = MuseViT.windows(gridW: 5, gridH: 3, side: 2)
        #expect(win.order == [0, 1, 5, 6, 2, 3, 7, 8, 4, 9, 10, 11, 12, 13,
                              14])
        #expect(win.spans == [0..<4, 4..<8, 8..<10, 10..<12, 12..<14,
                              14..<15])
        let x = (0..<30).map { i in Float(i) }
        let there = TowerCPU.gathered(x, win.order, embd: 2)
        #expect(Array(there[4..<8]) == [10, 11, 12, 13])
        #expect(TowerCPU.scattered(there, win.order, embd: 2) == x)
        let one = MuseViT.windows(gridW: 32, gridH: 32, side: 32)
        #expect(one.spans == [0..<1024])
        #expect(one.order == Array(0..<1024))
    }

    @Test func thePoolIsTheMeanOfFourAndTheShuffleKeepsAChannelTogether() {
        let x = (0..<16).map { i in Float(i) }
        #expect(MuseViT.pooled(x, embd: 1, gridW: 4, gridH: 4, by: 2)
                == [2.5, 4.5, 10.5, 12.5])
        let two = (0..<16).map { i in Float(i) }
        let m = MuseViT.shuffled(two, embd: 2, gridW: 4, gridH: 2,
                                 merge: 2)
        #expect(m == [0, 2, 8, 10, 1, 3, 9, 11,
                      4, 6, 12, 14, 5, 7, 13, 15])
    }

    private static func gray(_ w: Int, _ h: Int, _ vit: MuseViT,
                             _ level: UInt8) -> MusePixels {
        MusePixels(pixels: MusePicture.normalized(
            [UInt8](repeating: level, count: w * h * 3),
            mean: vit.cfg.mean, std: vit.cfg.std),
                   width: w, height: h, frames: 1)
    }

    @Test(needsMuseTower)
    func theTowerOfTheFileGivesOneRowPerFourPatches() throws {
        let vit = try MuseViT(path: try #require(MuseViTTests.whole))
        let c = vit.cfg
        #expect(c.layers == 50 && c.embd == 1536 && c.ff == 8960)
        #expect(c.heads == 16 && c.headDim == 96 && c.patch == 14)
        #expect(c.merge == 2 && c.side == 32 && c.projDim == 6656)
        var names: [String] = []
        let still = MuseViTTests.gray(56, 84, vit, 128)
        let out = vit.forward(still) { name, _ in names.append(name) }
        #expect(vit.tokens(still) == 6 && out.count == 6 * 6656)
        #expect(out.allSatisfy { v in v.isFinite })
        #expect(names.first == "patch_embd")
        #expect(names.last == "projected")
        #expect(names.contains("layer_out-49"))
        let pair = MusePicture.pair(MuseViTTests.gray(112, 56, vit, 90),
                                    MuseViTTests.gray(112, 56, vit, 160))
        let rows = vit.forward(pair)
        #expect(vit.tokens(pair) == 2 && rows.count == 2 * 6656)
        #expect(rows.allSatisfy { v in v.isFinite })
    }

    @Test(needsSmallMuseTower)
    func theSmallFileLoadsWithItsQ41Tensors() throws {
        let vit = try MuseViT(path: try #require(MuseViTTests.small))
        let still = MuseViTTests.gray(56, 56, vit, 128)
        let out = vit.forward(still)
        #expect(out.count == 4 * 6656)
        #expect(out.allSatisfy { v in v.isFinite })
    }
}
