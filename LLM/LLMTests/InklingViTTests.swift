import Foundation
import Testing
@testable import LLM

struct InklingViTTests {

    static let mmproj = NSString(
        string: "~/huggingface.co/unsloth/Inkling-2-Mini-GGUF/"
            + "mmproj-BF16.gguf").expandingTildeInPath

    static let cap = InklingImage.defaultTokens * 40 * 40

    @Test func theGridOfThirtyTwoIsTheIdentity() {
        let e = 3
        let pe: [Float] = (0..<(32 * 32 * e)).map { i in
            Float(i % 97) / 4 - 7
        }
        let same = InklingViT.interpolated(pe, embd: e, side: 32,
                                           gridW: 32, gridH: 32)
        #expect(same == pe)
        #expect(InklingViT.positions(pe, embd: e, side: 32,
                                     gridW: 32, gridH: 32) == pe)
    }

    @Test func aSampleSitsOnTheHalfPixelCentres() {
        let pe: [Float] = [1, 2, 3, 4]
        let got = InklingViT.interpolated(pe, embd: 1, side: 2,
                                          gridW: 4, gridH: 1)
        let want: [Float] = [2, 2.25, 2.75, 3]
        for i in 0..<4 {
            #expect(abs(got[i] - want[i]) < 1e-6,
                    "column \(i) is \(got[i]), not \(want[i])")
        }
    }

    @Test func thePaddingNormalizesToBelowMinusOne() {
        let px = InklingImage.normalized(
            [255, 0, 127], width: 1, height: 1, paddedW: 2, paddedH: 2,
            mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5])
        #expect(px.count == 12)
        #expect(px[0] == 1 && px[1] == -1)
        #expect(abs(px[2] + 0.5 / 127.5) < 1e-7)
        for i in 3..<12 {
            #expect(abs(px[i] + 1.0078431) < 1e-6, "value \(i) is \(px[i])")
        }
    }

    @Test func theTokenCountsAreThoseOfLlamaCpp() {
        let sizes: [(Int, Int, Int, Int, Int, Bool)] = [
            (640, 640, 640, 640, 256, false),
            (1024, 768, 1024, 768, 520, false),
            (1920, 1080, 1680, 960, 1008, true),
            (4032, 3024, 1440, 1080, 972, true),
        ]
        for (w, h, rw, rh, n, resized) in sizes {
            let s = InklingImage.size(width: w, height: h, align: 40,
                                      maxPixels: InklingViTTests.cap)
            #expect(s.w == rw && s.h == rh && s.resized == resized,
                    "\(w)x\(h) gives \(s)")
            #expect(InklingImage.tokens(width: w, height: h, align: 40,
                                        maxPixels: InklingViTTests.cap)
                    == n, "\(w)x\(h)")
        }
    }

    @Test func theMergeConcatenatesTheFourPatchesXFirst() {
        let x = (0..<8).map { i in Float(i) }
        let m = InklingViT.merged(x, embd: 1, gridW: 4, gridH: 2, merge: 2)
        #expect(m == [0, 1, 4, 5, 2, 3, 6, 7])
    }

    @Test func theClassTokenIsUnturnedAndPatchesCountFromOne() {
        let r = InklingViT.rope(gridW: 2, gridH: 2, headDim: 64,
                                theta: 10000)
        #expect(r.cos.count == 5 * 32)
        for j in 0..<32 { #expect(r.cos[j] == 1 && r.sin[j] == 0) }
        #expect(r.cos[32] == cos(Float(1)) && r.cos[32 + 16] == cos(Float(1)))
        let last = 4 * 32
        #expect(r.sin[last] == sin(Float(2)))
        #expect(r.sin[last + 16] == sin(Float(2)))
        #expect(r.sin[2 * 32] == sin(Float(2)))
        #expect(r.sin[2 * 32 + 16] == sin(Float(1)))
    }

    @Test func theTowerOfTheFileGivesOneRowPerFourPatches() throws {
        if FileManager.default.fileExists(atPath: InklingViTTests.mmproj) {
            let vit = try InklingViT(path: InklingViTTests.mmproj)
            #expect(vit.cfg.layers == 23 && vit.cfg.embd == 1024)
            #expect(vit.cfg.heads == 16 && vit.cfg.headDim == 64)
            #expect(vit.cfg.patch == 20 && vit.cfg.merge == 2)
            #expect(vit.cfg.side == 32 && vit.cfg.projDim == 2304)
            var names: [String] = []
            vit.tap = { name, _ in names.append(name) }
            let gray = InklingImage.normalized(
                [UInt8](repeating: 128, count: 40 * 80 * 3), width: 40,
                height: 80, paddedW: 40, paddedH: 80,
                mean: vit.cfg.mean, std: vit.cfg.std)
            let out = vit.forward(InklingPixels(pixels: gray, width: 40,
                                                height: 80))
            #expect(out.count == 2 * 2304)
            #expect(out.allSatisfy { v in v.isFinite })
            #expect(names.first == "patch_embd")
            #expect(names.last == "projected")
            #expect(names.contains("layer_out-22"))
        }
    }

    private static var present: Bool {
        FileManager.default.fileExists(atPath: InklingViTTests.mmproj)
    }

    private static func noise(_ w: Int, _ h: Int) -> InklingPixels {
        InklingPixels(pixels: (0..<(w * h * 3)).map { i in
            Float((i * 7919) % 255) / 127.5 - 1
        }, width: w, height: h)
    }

    @Test func theMetalTowerIsTheTowerOfTheCPU() throws {
        if InklingViTTests.present {
            let cpu = try InklingViT(path: InklingViTTests.mmproj)
            let gpu = try InklingMetalViT(path: InklingViTTests.mmproj)
            let px = InklingViTTests.noise(240, 160)
            let want = cpu.forward(px)
            let got = try gpu.forward(px)
            let d = cpu.cfg.projDim
            #expect(got.count == want.count && want.count == 24 * d)
            var least = Double.infinity
            for r in 0..<(want.count / d) {
                least = min(least, Vectors.cosine(
                    Array(got[(r * d)..<((r + 1) * d)]),
                    Array(want[(r * d)..<((r + 1) * d)])))
            }
            let whole = Vectors.cosine(got, want)
            #expect(whole > 0.999, "the whole cosine is \(whole)")
            #expect(least > 0.999, "the worst row cosine is \(least)")
        }
    }

    @Test func aCancelledTaskStopsTheTower() async {
        if InklingViTTests.present {
            let job = Task { () throws -> Int in
                let gpu = try InklingMetalViT(path: InklingViTTests.mmproj)
                withUnsafeCurrentTask { task in task?.cancel() }
                return try gpu.forward(InklingViTTests.noise(80, 80)).count
            }
            await #expect(throws: CancellationError.self) {
                try await job.value
            }
        }
    }

    @Test func aStopEndsTheTowerWithinOneLayer() throws {
        if InklingViTTests.present {
            let gpu = try InklingMetalViT(path: InklingViTTests.mmproj)
            var asked = 0
            #expect(throws: CancellationError.self) {
                try gpu.forward(InklingViTTests.noise(80, 80)) {
                    asked += 1
                    return asked == 3
                }
            }
            #expect(asked == 3)
        }
    }

    @Test func aPictureIsItsRowsBetweenTheImageMarks() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file) {
            let tok = try Tokenizer(gguf: try GGUF(path: InklingTests.file))
            let pad: Int32 = 200054
            #expect(tok.encode("<|unused_200054|>", addSpecial: true) == [pad])
            let text = try renderPrompt(
                template: try InklingTests.template(),
                messages: [AgentMessage(
                    role: "user", content: "unused",
                    contentParts: [.image, .text("What is it?")])],
                tools: [], addGenerationPrompt: true, enableThinking: false)
            let rows = 5
            let span = SoftSpan(
                placeholder: pad, ids: [Int32](repeating: pad, count: rows),
                features: [Float](repeating: 0, count: rows * 2))
            let ids = Continuation.expandSpans(
                tok.encode(text, addSpecial: true), [span])
            let want: [Int32] = [200000, 200005]
                + [Int32](repeating: pad, count: rows)
                + [200010, 200000, 200004]
            let at = ids.firstIndex(of: 200005) ?? 0
            let found = at > 0
                ? Array(ids[(at - 1)..<min(ids.count, at - 1 + want.count)])
                : []
            #expect(found == want, "the prompt is \(ids)")
            #expect(ids.filter { id in id == pad }.count == rows)
        }
    }
}
