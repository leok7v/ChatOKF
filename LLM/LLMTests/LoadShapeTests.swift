import Foundation
import Testing
@testable import LLM

struct LoadShapeTests {

    private static func path() -> String {
        FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
    }

    private static func closed(_ w: GGUFWriter,
                               _ tensors: [(String, [Int], GGUFType)])
        throws {
        for t in tensors { w.declare(t.0, dims: t.1, type: t.2) }
        w.finishHeader()
        for t in tensors {
            let bytes = t.1[1] * GGUF.rowByteCount(t.2, t.1[0])
            try [UInt8](repeating: 0, count: bytes).withUnsafeBytes { raw in
                try w.append(raw, expecting: t.0)
            }
        }
        try w.close()
    }

    @Test func aRingOfStatesRefusesAStateWithNoRegisterScan() {
        for state in [64, 128, 256] {
            #expect(Emit.ringFault(state: state) == nil, "state \(state)")
            #expect(Emit.scanKernel(state: state) != .gdnScanBatch)
        }
        #expect(Emit.scanKernel(state: 32) == .gdnScanBatch)
        let why = Emit.ringFault(state: 32)
        #expect(why?.contains("32") == true, "\(why ?? "no fault")")
    }

    private static func named(_ name: String, _ type: GGUFType,
                              _ load: () throws -> Void) {
        #expect { try load() } throws: { error in
            "\(error)".contains(name) && "\(error)".contains("\(type)")
        }
    }

    @Test func aPictureTowerWithAWeightOfATypeWithNoReaderIsRefused()
        throws {
        let at = LoadShapeTests.path()
        let w = try GGUFWriter(path: at, alignment: 32)
        for key in ["image_size", "patch_size", "embedding_length",
                    "feed_forward_length", "block_count",
                    "attention.head_count"] {
            w.meta("clip.vision." + key, .u32(4))
        }
        w.meta("clip.vision.attention.layer_norm_epsilon", .f32(1e-6))
        w.meta("clip.vision.image_mean", .f32s([0.5, 0.5, 0.5]))
        w.meta("clip.vision.image_std", .f32s([0.5, 0.5, 0.5]))
        let patch = "v.patch_embd.weight"
        try LoadShapeTests.closed(w, [("mm.0.weight", [32, 1], .f32),
                                      ("mm.2.weight", [32, 1], .f32),
                                      (patch, [32, 1], .q4_0)])
        LoadShapeTests.named(patch, .q4_0) { _ = try QwenViT(path: at) }
    }

    @Test func aTableConvolutionThatIsNotF16IsRefused() throws {
        let names = ["ple_key", "ple_value", "ple_norm_key",
                     "ple_norm_query", "ple_norm_conv", "ple_conv1d"]
        for (type, fits) in [(GGUFType.f16, true), (.f32, false)] {
            let at = LoadShapeTests.path()
            let w = try GGUFWriter(path: at, alignment: 32)
            try LoadShapeTests.closed(w, names.map { name in
                ("blk.0.\(name).weight", [32, 1],
                 name == "ple_conv1d" ? type : .f32)
            })
            let g = try GGUF(path: at)
            if fits {
                _ = try Qwen4PLE(g, 0)
            } else {
                LoadShapeTests.named("blk.0.ple_conv1d.weight", type) {
                    _ = try Qwen4PLE(g, 0)
                }
            }
        }
    }

    private static let inklingInts = [
        "embedding_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "expert_count",
        "expert_used_count", "expert_feed_forward_length", "loop.start",
        "loop.end", "loop.count", "loop.gate_rank", "attn_res.block_size",
        "attention.sliding_window", "attention.relative_length",
        "attention.relative_extent", "attention.log_scale_floor",
        "vocab_size_unpadded", "vocab_size",
    ]

    private static let inklingReals = [
        "attention.layer_norm_rms_epsilon", "attention.qk_clip",
        "attention.relative_clip", "attention.log_scale_alpha",
        "activation.situ_beta", "activation.situ_linear_beta",
    ]

    private static func inkling(taps: Int,
                                without: String = "") throws -> GGUF {
        let at = LoadShapeTests.path()
        let w = try GGUFWriter(path: at, alignment: 32)
        let a = InklingModel.architecture + "."
        w.meta("general.architecture", .string(InklingModel.architecture))
        w.meta(a + "block_count", .u32(2))
        w.meta(a + "attention.sliding_window_pattern", .i32s([0, 1]))
        w.meta(a + "shortconv.l_cache", .u32(UInt32(taps)))
        for key in inklingInts where key != without {
            w.meta(a + key, .u32(4))
        }
        for key in inklingReals where key != without {
            w.meta(a + key, .f32(1))
        }
        try LoadShapeTests.closed(w, [("token_embd.weight", [4, 1], .f32)])
        return try GGUF(path: at)
    }

    @Test func anInklingFileWithOneTapOfItsConvolutionIsRefused() throws {
        let whole = try InklingModel.config(LoadShapeTests.inkling(taps: 4))
        #expect(whole.taps == 4)
        #expect(throws: GGUFErr.self) {
            try InklingModel.config(LoadShapeTests.inkling(taps: 1))
        }
    }

    @Test(arguments: ["expert_count", "attention.qk_clip"])
    func anInklingFileWithNoKeyNamesTheKeyAndTheFile(key: String) throws {
        let g = try LoadShapeTests.inkling(taps: 4, without: key)
        var text = ""
        do {
            _ = try InklingModel.config(g)
        } catch {
            text = "\(error)"
        }
        #expect(text.contains(InklingModel.architecture + "." + key))
        #expect(text.contains(g.file), "no file name in: \(text)")
    }

    private static func head(table: GGUFType) throws -> GGUF {
        let at = LoadShapeTests.path()
        let w = try GGUFWriter(path: at, alignment: 32)
        w.meta("general.architecture", .string("inkling2_draft"))
        let layer = InklingDraftMetal.layerTensors.map { name in
            ("blk.0.\(name).weight", [4, 1], GGUFType.f32)
        }
        let rest = InklingDraftMetal.headTensors.map { name in
            (name, [32, 1], name == "markov_w1.weight" ? table : .f32)
        }
        try LoadShapeTests.closed(w, layer + rest)
        return try GGUF(path: at)
    }

    @Test func aHeadWhoseMarkovTableIsNotQ8IsRefused() throws {
        let c = InklingDraftConfig(
            nLayer: 1, nEmbd: 32, nHead: 2, nHeadKV: 1, headDim: 16, nRot: 16,
            rank: 32, block: 4, reach: 8, local: [false],
            targets: [0, 1, 2, 3], eps: 1e-6, theta: 10000, softcap: 0,
            nVocab: 8)
        let fits = { (type: GGUFType) in
            InklingDraftMetal.misfit(
                try LoadShapeTests.head(table: type), c, lead: "", drafts: 3,
                width: 32)
        }
        let good = try fits(.q8_0)
        #expect(good == nil, "\(good ?? "")")
        let wrong = try fits(.f32)
        #expect(wrong?.contains("Q8_0") == true, "\(wrong ?? "no fault")")
    }
}
