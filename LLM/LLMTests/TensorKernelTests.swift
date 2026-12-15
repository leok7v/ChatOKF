import Foundation
import Metal
import Testing
@testable import LLM

struct TensorKernelTests {

    private static func defined(_ name: String, _ text: String) -> Int? {
        text.components(separatedBy: "\n")
            .first { line in line.hasPrefix("#define " + name + " ") }
            .flatMap { line in
                Int(line.components(separatedBy: " ").last ?? "")
            }
    }

    @Test func aBundleWithNoLibraryGivesNoTensorKernel() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        if #available(macOS 26.0, iOS 26.0, *) {
            #expect(TensorKernels.library(device, Bundle.main) == nil)
        }
        #expect(TensorKernels.build(device, wanted: true,
                                    bundle: Bundle.main).isEmpty)
    }

    @Test func everyTensorTypeHasAKernelInTheLibrary() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        if #available(macOS 26.0, iOS 26.0, *),
           device.supportsFamily(.apple10) {
            let lib = try #require(TensorKernels.library(
                device, Bundle(for: MetalContext.self)))
            let names = Set(lib.functionNames)
            var want: Set<String> = []
            for type in TensorKernels.types + TensorKernels.kquantTypes {
                want.insert(try #require(TensorKernels.name(type)))
            }
            for type in [GGUFType.f32, .f16] {
                want.insert(try #require(TensorKernels.dense(type)))
            }
            want.formUnion(want.map { n in n + TensorKernels.narrowed })
            for type in TensorKernels.kquantTypes {
                let prefix = try #require(MetalEnc.kernelPrefix[type])
                want.insert(prefix + TensorKernels.grouped)
            }
            #expect(names == want)
        }
        #expect(TensorKernels.name(.iq2_xxs) == nil)
    }

    @Test func theTileGeometryIsTheOneOfTheKernels() throws {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("metal4/Tensor.metal")
        let text = try String(contentsOf: url, encoding: .utf8)
        let pairs = [("TILE_ROWS", TensorKernels.rows),
                     ("TILE_COLUMNS", TensorKernels.columns),
                     ("TILE_NARROW", TensorKernels.narrow),
                     ("TILE_DEPTH", TensorKernels.depth),
                     ("TILE_SIMDGROUPS", TensorKernels.simdgroups)]
        for (name, value) in pairs {
            #expect(TensorKernelTests.defined(name, text) == value, "\(name)")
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
