import Foundation
import Metal
import Testing
@testable import LLM

struct TensorKernelTests {

    private static func metal(_ name: String) throws -> String {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("metal/\(name)")
        return try String(contentsOf: url, encoding: .utf8)
    }

    private static func parts(_ text: String) -> [String] {
        text.components(separatedBy: "\n\n")
            .map { part in part.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { part in !part.isEmpty }
    }

    @Test func aBundleWithNoHeaderGivesNoKQuantDecoder() {
        #expect(TensorKernels.kquants(Bundle.main) == nil)
        #expect(TensorKernels.kquants(Bundle(for: MetalContext.self)) != nil)
    }

    @Test func everyDecoderIsTheBuildTimeDecoderVerbatim() throws {
        let built = try TensorKernelTests.metal("Kernels.metal")
            + TensorKernelTests.metal("PTQ1.h")
        let copies = [TensorKernels.ptq1Decoder, TensorKernels.q4Decoder,
                      TensorKernels.q2Decoder, TensorKernels.q8Decoder,
                      TensorKernels.nvfp4Decoder]
        for copy in copies {
            let found = TensorKernelTests.parts(copy)
            #expect(found.count >= 2)
            for part in found {
                #expect(built.contains(part),
                        "not in the build-time kernels: \(part.prefix(60))")
            }
        }
    }

    @Test func everyTensorTypeHasAKernelInTheSource() {
        for type in TensorKernels.types {
            let name = TensorKernels.name(type)
            #expect(name.map { n in
                TensorKernels.source.contains("GEMM_TENSOR_KERNEL(" + n + ",")
            } == true, "\(type)")
        }
        #expect(TensorKernels.name(.iq2_xxs) == nil)
        let full = TensorKernels.source(kquants: "")
        for type in TensorKernels.kquantTypes {
            let name = TensorKernels.name(type) ?? "none"
            #expect(full.contains("GEMM_TENSOR_KERNEL(" + name + ","))
        }
    }

    @Test func theTileGeometryFitsOneThreadPerChunk() {
        let chunks = TensorKernels.rows * TensorKernels.depth / 16
        #expect(chunks % (32 * TensorKernels.simdgroups) == 0)
        #expect(TensorKernels.threadgroupBytes
                == TensorKernels.rows * TensorKernels.depth * 2)
    }

    private static func gemm(_ ctx: MetalContext, _ g: GGUF, _ t: GGUFTensor,
                             _ x: [Float], n: Int) -> [Float] {
        let xb = ctx.makeF32(x)
        let ob = ctx.makeF32(n * t.dims[1])
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        MetalEnc(ctx: ctx, e: e).gemm(
            t, X: xb, out: ob, off: ctx.window(UInt64(t.base - g.map)), N: n)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        return Array(ob.f32(n * t.dims[1]))
    }

    static let widths = [33, 64, 127, 128, 129, 200, 300]

    private static func check(_ path: String, _ types: [GGUFType]) throws {
        let g = try GGUF(path: path)
        let ctx = try MetalContext(g)
        let plain = try MetalContext(g, tensor: false)
        for type in types {
            #expect(ctx.tensorTile(type) != nil
                        || !TensorKernels.wanted(ctx.device),
                    "no tensor tile for \(type) on a GPU that wants one")
        }
        for type in types where ctx.tensorTile(type) != nil {
            let found = g.tensors.values
                .filter { t in
                    t.type == type && t.dims.count >= 2 && t.dims[1] >= 130
                        && !t.name.hasPrefix("v.") && !t.name.hasPrefix("a.")
                }
                .min { a, b in a.count < b.count }
            let w = try #require(found, "no \(type) tensor in \(path)")
            let k = w.dims[0]
            let rowBytes = GGUF.rowByteCount(w.type, k)
            let x = activations(300 * k)
            for m in [w.dims[1], 130, 64, 61] {
                let t = GGUFTensor(name: w.name, dims: [k, m], type: w.type,
                                   base: w.base, byteCount: m * rowBytes)
                for n in widths {
                    let fed = Array(x.prefix(n * k))
                    let ref = matvecRows(t, fed, n: n)
                    let got = gemm(ctx, g, t, fed, n: n)
                    let old = gemm(plain, g, t, fed, n: n)
                    let cos = Vectors.cosine(ref, got)
                    #expect(cos >= 0.9999, "\(type) M \(m) N \(n): \(cos)")
                    #expect(Vectors.cosine(old, got) >= 0.9999,
                            "\(type) M \(m) N \(n) against the simdgroup tile")
                }
            }
        }
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func theTernaryTensorTileMatchesTheOracle() throws {
        try TensorKernelTests.check(draftedGgufPath!, [.ptq1_0])
    }

    @Test(needsGemmaWeights)
    func theGemmaTensorTilesMatchTheOracle() throws {
        try TensorKernelTests.check(gemmaGgufPath!, [.q4_0, .q2_0])
    }

    static func found(_ path: String) -> String? {
        let full = NSHomeDirectory() + "/huggingface.co/unsloth/" + path
        return FileManager.default.fileExists(atPath: full) ? full : nil
    }

    static let qwen35 = found("Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf")
    static let qwen4 = found(
        "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-ALL.ggxf")

    @Test(.enabled(if: TensorKernelTests.qwen35 != nil))
    func theKQuantTensorTilesMatchTheOracle() throws {
        try TensorKernelTests.check(TensorKernelTests.qwen35!,
                                    [.q4k, .q5k, .q6k])
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func theIQ4XSTensorTileMatchesTheOracle() throws {
        try TensorKernelTests.check(TensorKernelTests.qwen4!, [.iq4_xs])
    }

    @Test func aGPUBelowApple10HasNoTensorTile() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let made = TensorKernels.build(device, wanted: false,
                                       bundle: Bundle.main)
        #expect(made.isEmpty)
        if !device.supportsFamily(.apple10) {
            #expect(!TensorKernels.wanted(device))
        }
    }
}
