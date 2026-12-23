import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import LLM

struct VLTowerTests {

    private func pixels(_ w: Int, _ h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h * 3)
        for i in 0 ..< out.count {
            out[i] = Float((i * 7919) % 255) / 127.5 - 1
        }
        return out
    }

    @Test func positionTableIsIdentityOnTheBakedGrid() {
        let n = 4, e = 3
        let table = (0 ..< n * n * e).map { i in Float(i) }
        #expect(QwenViT.positionTable(table, embd: e, h: n, w: n) == table)
    }

    @Test func positionTableInterpolatesWithCornersAligned() {
        let e = 1
        let table: [Float] = [0, 1, 2, 10, 11, 12, 20, 21, 22]
        let wide = QwenViT.positionTable(table, embd: e, h: 1, w: 5)
        #expect(wide == [0, 0.5, 1, 1.5, 2])
        let tall = QwenViT.positionTable(table, embd: e, h: 2, w: 3)
        #expect(tall == [0, 1, 2, 20, 21, 22])
        let dense = QwenViT.positionTable(table, embd: e, h: 5, w: 5)
        #expect(dense[12] == 11)
        #expect(dense[6] == 5.5)
    }

    @Test func mergeOrderWalksBlocksAcrossARectangle() {
        let order = TowerGrid.mergeOrderTable(h: 2, w: 4, merge: 2)
        #expect(order == [0, 1, 4, 5, 2, 3, 6, 7])
    }

    @Test func nativeSizeFollowsSmartResize() {
        let big = VisionPreprocess.nativeSize(
            width: 1000, height: 600, factor: 32,
            maxPixels: 280 * 1024, minPixels: 4 * 1024)
        #expect(big.w == 672 && big.h == 384)
        let kept = VisionPreprocess.nativeSize(
            width: 100, height: 50, factor: 32,
            maxPixels: 280 * 1024, minPixels: 4 * 1024)
        #expect(kept.w == 96 && kept.h == 64)
        let tiny = VisionPreprocess.nativeSize(
            width: 20, height: 20, factor: 32,
            maxPixels: 280 * 1024, minPixels: 4 * 1024)
        #expect(tiny.w == 64 && tiny.h == 64)
        let exact = VisionPreprocess.nativeSize(
            width: 768, height: 768, factor: 32,
            maxPixels: 576 * 1024, minPixels: 4 * 1024)
        #expect(exact.w == 768 && exact.h == 768)
    }

    @Test func aSmallQwenPictureGetsTheFloorOfTheProcessor() {
        let small = VisionPreprocess.nativeSize(
            width: 96, height: 72, factor: 32, maxPixels: 280 * 1024,
            minPixels: QwenMedia.least * 1024)
        #expect(QwenMedia.least == 64)
        #expect(small.w == 320 && small.h == 224)
        #expect(small.w * small.h / 1024 >= 64)
    }

    private static func picture(_ w: Int, _ h: Int) -> CGImage? {
        let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        ctx?.setFillColor(red: 0.8, green: 0.4, blue: 0.1, alpha: 1)
        ctx?.fill(CGRect(x: 0, y: 0, width: w, height: h))
        return ctx?.makeImage()
    }

    @Test func nativePixelsUseTheMeanAndTheStdOfTheTower() throws {
        let img = try #require(VLTowerTests.picture(64, 64))
        let rgb = try #require(Resample.bicubicRGB(img, 64, 64))
        let half = [Float](repeating: 0.5, count: 3)
        let plain = try VisionPreprocess.native(
            img, factor: 32, maxPixels: 64 * 64, minPixels: 64 * 64,
            mean: half, std: half)
        #expect(plain.w == 64 && plain.h == 64)
        #expect(plain.pixels == rgb.map { v in Float(v) / 127.5 - 1 })
        let mean: [Float] = [0.48, 0.46, 0.41]
        let std: [Float] = [0.27, 0.26, 0.28]
        let cut = try VisionPreprocess.native(
            img, factor: 32, maxPixels: 64 * 64, minPixels: 64 * 64,
            mean: mean, std: std)
        let worst = rgb.indices.map { i in
            abs(cut.pixels[i]
                - (Float(rgb[i]) / 255 - mean[i % 3]) / std[i % 3])
        }.max() ?? 1
        #expect(worst < 1e-5)
        #expect(cut.pixels != plain.pixels)
    }

    private static func mean(_ rgb: [UInt8]) -> Int {
        rgb.reduce(0) { sum, v in sum + Int(v) } / max(rgb.count, 1)
    }

    @Test func aPictureWithAClearBackgroundReachesTheTowerOverWhite()
        throws {
        let ctx = try #require(CGContext(
            data: nil, width: 64, height: 64, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(red: 0, green: 0, blue: 0, alpha: 1)
        ctx.fill(CGRect(x: 8, y: 28, width: 48, height: 8))
        let img = try #require(ctx.makeImage())
        let live = try #require(Resample.bicubicRGB(img, 64, 64))
        #expect(VLTowerTests.mean(live) > 200, "the clear part is dark")
        let buf = NSMutableData()
        let dst = try #require(CGImageDestinationCreateWithData(
            buf, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dst, img, nil)
        #expect(CGImageDestinationFinalize(dst))
        let seen = try #require(VisionPreprocess.decodeCapped(buf as Data))
        let file = try #require(Resample.bicubicRGB(seen, 64, 64))
        #expect(VLTowerTests.mean(file) > 200, "the clear part of a PNG")
        let jpeg = try #require(VisionPreprocess.jpeg(img))
        let again = try #require(VisionPreprocess.decodeCapped(jpeg))
        let replayed = try #require(Resample.bicubicRGB(again, 64, 64))
        let apart = abs(VLTowerTests.mean(replayed) - VLTowerTests.mean(live))
        #expect(apart < 4, "a replayed picture is another picture")
    }

    @Test func anOpaquePictureReachesTheTowerByteForByte() throws {
        let w = 8, h = 8
        let px = (0 ..< w * h * 4).map { i in UInt8((i * 37) % 251) }
        let bytes = try #require(CGDataProvider(data: Data(px) as CFData))
        let img = try #require(CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(
                rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: bytes, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent))
        let rgb = try #require(Resample.bicubicRGB(img, w, h))
        let want: [UInt8] = (0 ..< w * h * 3).map { i in
            px[i / 3 * 4 + i % 3]
        }
        #expect(rgb == want)
    }

    @Test func aPictureTakenSidewaysReachesTheTowerUpright() throws {
        let img = try #require(VLTowerTests.picture(8, 4))
        let buf = NSMutableData()
        let dst = try #require(CGImageDestinationCreateWithData(
            buf, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(
            dst, img, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(dst))
        let seen = try #require(VisionPreprocess.decodeCapped(buf as Data))
        #expect(seen.width == 4 && seen.height == 8)
    }

    @Test func expandSpansDropsTheTemplatesWrap() {
        let span = SoftSpan(placeholder: 9, ids: [5, 7, 9, 9, 8, 6, 7, 9, 8],
                            features: [Float](repeating: 0, count: 3),
                            wrap: (begin: 7, end: 8))
        let out = Continuation.expandSpans([1, 7, 9, 8, 2], [span])
        #expect(out == [1, 5, 7, 9, 9, 8, 6, 7, 9, 8, 2])
        let bare = SoftSpan(placeholder: 9, ids: [9, 9],
                            features: [Float](repeating: 0, count: 2))
        #expect(Continuation.expandSpans([1, 7, 9, 8, 2], [bare])
                == [1, 7, 9, 9, 8, 2])
    }

    private func divergence(_ a: [Float], _ b: [Float]) -> (Float, Float) {
        var worst: Float = 0
        var scale: Float = 0
        for i in 0 ..< min(a.count, b.count) {
            worst = max(worst, abs(a[i] - b[i]))
            scale = max(scale, abs(a[i]))
        }
        return (worst, scale)
    }

    @Test(needsQwenWeights) func aPairOfTheSameFrameIsTheStill() throws {
        let path = try #require(qwenGgufPath)
        let cpu = try QwenViT(path: path)
        let gpu = try QwenMetalViT(path: path)
        let p = cpu.cfg.patchSize
        let gh = 16, gw = 24
        let px = pixels(gw * p, gh * p)
        let still = cpu.forward(pixels: px, gridH: gh, gridW: gw)
        let pair = cpu.forward(pair: px, px, gridH: gh, gridW: gw)
        #expect(pair.count == still.count)
        let cpuGap = divergence(still, pair)
        #expect(cpuGap.0 <= cpuGap.1 * 0.001, "cpu pair vs still \(cpuGap)")
        let metal = try gpu.forward(pair: px, px, gridH: gh, gridW: gw)
        let gap = divergence(still, metal)
        #expect(gap.0 <= gap.1 * 0.02, "metal pair vs cpu still \(gap)")
    }

    @Test(needsQwenWeights) func nativeVideoTurnSeesTheDogs() async throws {
        let path = try #require(qwenGgufPath)
        let chat = try QwenMetalChat(ggufPath: path)
        let backend = chat.backend()
        let media = try #require(chat.media())
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("App/Resources/dogs-beach.mp4")
        var frames = 0
        let got = try await media.video(url: url, budget: 280) { _, _ in
            frames += 1
        }
        let span = try #require(got.spans.first)
        #expect(frames >= 4)
        #expect(span.wrap != nil)
        #expect(span.rows * 2 >= frames * 16 / 2)
        #expect(span.ids.filter { id in id == span.placeholder }.count
                == span.rows)
        let session = ChatSession(
            backend: backend, template: chat.chatTemplate,
            system: "You are a helpful assistant.",
            vocabSize: chat.tokenizer.vocabCount, presets: .greedy,
            settings: ChatSettings(maxTokens: 60))
        let ask = "What animals are in this video? Answer in one sentence."
        var answer = ""
        for await piece in session.replySoft(
            ask, parts: got.parts + [.text(ask)], spans: got.spans) {
            answer += piece
        }
        #expect(answer.lowercased().contains("dog"), "answer: \(answer)")
    }

    @Test(needsQwenWeights) func adapterReachesTheEngineLevers() async throws {
        let path = try #require(qwenGgufPath)
        let backend = try QwenMetalChat(ggufPath: path).backend()
        backend.requestStop()
        #expect(backend.shouldStop())
        await backend.reset()
        #expect(!backend.shouldStop())
        #expect(await backend.queuedCount() == 0)
        #expect(await backend.supportsSoftTokens())
        #expect(backend.drainSpecTurn() == nil)
    }

    @Test(needsQwenWeights) func nativeImageTurnSeesTheDogs() async throws {
        let path = try #require(qwenGgufPath)
        let chat = try QwenMetalChat(ggufPath: path)
        let backend = chat.backend()
        let media = try #require(chat.media())
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures/ViT-512x382.jpeg")
        let got = try media.image(try Data(contentsOf: url), budget: 280)
        let grid = try #require(got.spans.first?.grid)
        #expect(grid.w == 32 && grid.h == 24, "512x382 -> \(grid)")
        #expect(got.rows == 192)
        let session = ChatSession(
            backend: backend, template: chat.chatTemplate,
            system: "You are a helpful assistant.",
            vocabSize: chat.tokenizer.vocabCount, presets: .greedy,
            settings: ChatSettings(maxTokens: 60))
        let ask = "What animals are in this picture? Answer in one sentence."
        var answer = ""
        for await piece in session.replySoft(
            ask, parts: got.parts + [.text(ask)], spans: got.spans) {
            answer += piece
        }
        #expect(answer.lowercased().contains("dog"), "answer: \(answer)")
    }

    @Test(needsQwenWeights) func aCancelledTurnStopsTheQwenTower() async {
        let job = Task { () throws -> Int in
            let gpu = try QwenMetalViT(path: try #require(qwenGgufPath))
            let p = gpu.cfg.patchSize
            withUnsafeCurrentTask { task in task?.cancel() }
            return try gpu.forward(pixels: VLTowerTests.noise(16 * p, 16 * p),
                                   gridH: 16, gridW: 16).count
        }
        await #expect(throws: CancellationError.self) {
            try await job.value
        }
    }

    @Test(needsQwenWeights) func aStopEndsTheQwenTowerWithinOneLayer() throws {
        let gpu = try QwenMetalViT(path: try #require(qwenGgufPath))
        let p = gpu.cfg.patchSize
        var asked = 0
        #expect(throws: CancellationError.self) {
            try gpu.forward(pixels: pixels(16 * p, 16 * p), gridH: 16,
                            gridW: 16) {
                asked += 1
                return asked == 3
            }
        }
        #expect(asked == 3)
    }

    private static func noise(_ w: Int, _ h: Int) -> [Float] {
        (0 ..< w * h * 3).map { i in Float((i * 7919) % 255) / 127.5 - 1 }
    }

    private static func gemmaCut(_ chat: GemmaChat) throws
        -> (pixels: [Float], pos: [(Int, Int)]) {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures/ViT-512x382.jpeg")
        let patch = try Gemma4Patchify(chat.model)
        let img = try #require(VisionPreprocess.decodeCapped(
            try Data(contentsOf: url)))
        return try #require(patch.patches(img,
                                          budget: patch.patchBudget(70)))
    }

    @Test(needsGemmaWeights) func aCancelledTurnStopsTheGemmaTower() async {
        let job = Task { () throws -> Int in
            let chat = try GemmaChat(ggufPath: try #require(gemmaGgufPath))
            let engine = try Gemma4MetalEngine(chat.model)
            let tower = try Gemma4MetalViT(chat.model, ctx: engine.ctx)
            let cut = try VLTowerTests.gemmaCut(chat)
            withUnsafeCurrentTask { task in task?.cancel() }
            return try tower.forward(pixels: cut.pixels, pos: cut.pos).count
        }
        await #expect(throws: CancellationError.self) {
            try await job.value
        }
    }

    @Test(needsGemmaWeights) func aStopEndsTheGemmaTowerWithinOneLayer()
        throws {
        let chat = try GemmaChat(ggufPath: try #require(gemmaGgufPath))
        let engine = try Gemma4MetalEngine(chat.model)
        let tower = try Gemma4MetalViT(chat.model, ctx: engine.ctx)
        let cut = try VLTowerTests.gemmaCut(chat)
        var asked = 0
        #expect(throws: CancellationError.self) {
            try tower.forward(pixels: cut.pixels, pos: cut.pos) {
                asked += 1
                return asked == 3
            }
        }
        #expect(asked == 3)
    }

    @Test(.enabled(if: TestWeights.find("gemma-4-12B") != nil))
    func aBlockwiseEngineFitsTheWidestImageInOneChunk() throws {
        let path = try #require(TestWeights.find("gemma-4-12B"))
        let model = try Gemma4Model(path: path)
        #expect(model.cfg.blockwiseVision)
        let engine = try Gemma4MetalEngine(model)
        #expect(engine.chunkCapacity >= SoftTokens.widest,
                "an image at the XL budget cannot ride one chunk")
    }

    @Test(needsQwenWeights) func nativeGridMatchesAcrossEngines() throws {
        let path = try #require(qwenGgufPath)
        let cpu = try QwenViT(path: path)
        let gpu = try QwenMetalViT(path: path)
        let p = cpu.cfg.patchSize
        let gh = 24, gw = 40
        let px = pixels(gw * p, gh * p)
        let a = cpu.forward(pixels: px, gridH: gh, gridW: gw)
        let b = try gpu.forward(pixels: px, gridH: gh, gridW: gw)
        #expect(a.count == gh * gw / 4 * cpu.cfg.projDim)
        #expect(b.count == a.count)
        var worst: Float = 0
        var scale: Float = 0
        for i in 0 ..< a.count {
            worst = max(worst, abs(a[i] - b[i]))
            scale = max(scale, abs(a[i]))
        }
        #expect(worst <= scale * 0.02,
                "cpu and metal diverge by \(worst) at scale \(scale)")
    }
}
