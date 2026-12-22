import Foundation
import Testing
@testable import LLM

@Suite(.serialized)
struct PrewarmTests {

    static let qwen4 = TestWeights.find("Qwen4-35B-A3B")
    static let gemmas = ["gemma-4-12B", "gemma-4-E4B", "gemma-4-E2B",
                         "gemma-4-26B-A4B"]
        .compactMap { name in TestWeights.find(name) }
    static let qwenTower = qwenGgufPath ?? draftedGgufPath
    static let inkling = MetalContext.supported
        && FileManager.default.fileExists(atPath: InklingTests.file)
    static let inklingTower = MetalContext.supported
        && FileManager.default.fileExists(atPath: InklingViTTests.mmproj)

    static let qwen4Tower = qwen4.map { path in
        (try? GGUF(path: path))?.int("clip.vision.block_count") != nil
    } ?? false

    static func turn<E: Steps>(_ e: E) {
        let ids = (0 ..< 640).map { i in Int32(1000 + i % 24) }
        _ = e.extend(Array(ids[0 ..< 40]))
        _ = e.extend(Array(ids[40 ..< 43]))
        var next = e.extend(Array(ids[43...]))
        for _ in 0 ..< 24 { next = e.decode(next) }
    }

    static func lateAfterAPicture(_ path: String) throws -> Int {
        let gpu = try QwenMetalViT(path: path)
        let side = 16 * gpu.cfg.patchSize
        _ = try gpu.forward(
            pixels: MetalGolden.fill(side * side * 3, seed: 5), gridH: 16,
            gridW: 16)
        return gpu.ctx.late
    }

    @Test func aKernelNameGivesItsQuantTypeAndAFamilyKernelHasNone() {
        #expect(MetalEnc.typed("q4_k_gemv") == .q4k)
        #expect(MetalEnc.typed("q4_0_gemv_srq") == .q4_0)
        #expect(MetalEnc.typed("ptq1_0_gemm_mm64_h") == .ptq1_0)
        #expect(MetalEnc.typed("iq2_xs_gemv") == .iq2_xs)
        #expect(MetalEnc.typed("iq2_xxs_gemv") == .iq2_xxs)
        #expect(MetalEnc.typed("f16_gemv") == .f16)
        #expect(MetalEnc.typed("f16w_gemm_mm") == nil)
        #expect(MetalEnc.typed("q4_pool") == nil)
        #expect(MetalEnc.typed("moe_route") == nil)
        #expect(MetalEnc.typed("iq_gemm_mm_h") == nil)
        #expect(MetalEnc.typed("embed_batch") == nil)
    }

    @Test func aKernelNameGivesItsFamilyAndAQuantTypeIsCommon() {
        #expect(KernelFamily.of("q4_pool") == KernelFamily.qwen4)
        #expect(KernelFamily.of("moe_route") == KernelFamily.moe)
        #expect(KernelFamily.of("q4_k_gemv") == KernelFamily.common)
        #expect(KernelFamily.of("q4_0_gemm_mm_h") == KernelFamily.common)
        #expect(KernelFamily.of("ink_mix") == KernelFamily.inkling)
        #expect(KernelFamily.of("gdn_gate") == KernelFamily.gdn)
        #expect(KernelFamily.of("vit_attn") == KernelFamily.vit)
        #expect(KernelFamily.of("gemma_vit_attn") == KernelFamily.gemmaVit)
        #expect(KernelFamily.of("gemma_audio_attn")
                == KernelFamily.gemmaAudio)
        #expect(KernelFamily.of("assist_top_clusters")
                == KernelFamily.assist)
        #expect(KernelFamily.of("rope_neox") == KernelFamily.common)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aQwenTurnWithItsHeadAndLookupBuildsNoKernelLate() throws {
        let e = try QwenMetalChat(ggufPath: draftedGgufPath!).engine
        e.loadMTP(drafts: 1)
        e.loadLookup(NgramLookup(longest: 31, shortest: 16))
        PrewarmTests.turn(e)
        #expect(e.ctx.late == 0)
    }

    @Test(.enabled(if: PrewarmTests.qwen4 != nil))
    func aQwen4TurnWithItsHeadAndLookupBuildsNoKernelLate() throws {
        let e = try Qwen4MetalEngine(QwenModel(path: PrewarmTests.qwen4!))
        e.loadLookup(NgramLookup(longest: Qwen4Chat.drafts))
        PrewarmTests.turn(e)
        #expect(e.ctx.late == 0)
    }

    @Test(.enabled(if: !PrewarmTests.gemmas.isEmpty),
          arguments: PrewarmTests.gemmas)
    func aGemmaTurnWithItsHeadAndTowersBuildsNoKernelLate(
        _ path: String) throws {
        let chat = try GemmaChat(ggufPath: path)
        let e = try Gemma4MetalEngine(chat.model, drafts: 3)
        let media = Gemma4Media(chat, ctx: e.ctx)
        let picture = URL(fileURLWithPath: TestWeights.repoRoot
                          + "/LLM/fixtures/ViT-512x382.jpeg")
        PrewarmTests.turn(e)
        _ = try media.image(try Data(contentsOf: picture), budget: 70)
        if chat.model.gguf.maybe("a.blk.0.attn_q.weight") != nil {
            _ = try media.audio(MetalGolden.fill(chat.melConfig.sampleRate,
                                                 seed: 3))
        }
        #expect(e.ctx.late == 0)
    }

    @Test(.enabled(if: PrewarmTests.inkling))
    func anInklingTurnWithItsHeadAndLookupBuildsNoKernelLate() throws {
        let e = try InklingMetal(path: InklingTests.file, capacity: 1024)
        e.loadLookup(NgramLookup(longest: InklingChat.drafts))
        if InklingTests.headed {
            try e.loadHead(path: InklingTests.head, drafts: 3)
        }
        PrewarmTests.turn(e)
        #expect(e.ctx.late == 0)
    }

    @Test(.enabled(if: museGgufPath != nil))
    func aMuseTurnBuildsNoKernelLate() throws {
        let e = try MuseMetalEngine(MuseModel(path: museGgufPath!))
        PrewarmTests.turn(e)
        #expect(e.ctx.late == 0)
    }

    @Test(.enabled(if: PrewarmTests.qwenTower != nil))
    func aPictureThroughTheQwenTowerBuildsNoKernelLate() throws {
        #expect(try PrewarmTests.lateAfterAPicture(PrewarmTests.qwenTower!)
                == 0)
    }

    @Test(.enabled(if: PrewarmTests.qwen4Tower))
    func aPictureThroughTheTowerOfQwen4BuildsNoKernelLate() throws {
        #expect(try PrewarmTests.lateAfterAPicture(PrewarmTests.qwen4!) == 0)
    }

    @Test(.enabled(if: PrewarmTests.inklingTower))
    func aPictureThroughTheInklingTowerBuildsNoKernelLate() throws {
        let g = try GGUF(path: InklingViTTests.mmproj)
        let ctx = try MetalContext(g)
        let gpu = try InklingMetalViT(g, ctx: ctx)
        _ = try gpu.forward(InklingPixels(
            pixels: MetalGolden.fill(80 * 80 * 3, seed: 7), width: 80,
            height: 80))
        #expect(ctx.late == 0)
    }

    @Test(arguments: MuseMetalViTTests.files)
    func aPictureThroughTheMuseTowerBuildsNoKernelLate(_ path: String)
        throws {
        let g = try GGUF(path: path)
        let ctx = try MetalContext(g)
        let gpu = try MuseMetalViT(g, ctx: ctx)
        let frame = MuseMetalViTTests.noise(8 * 14, 4 * 14, 5)
        _ = try gpu.forward(MuseMetalViTTests.noise(34 * 14, 4 * 14, 5))
        _ = try gpu.forward(MusePicture.pair(frame, frame))
        #expect(ctx.late == 0)
    }
}
