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
        #expect(TensorKernels.name(.q5k) == nil)
    }

    @Test func theTileGeometryFitsOneThreadPerChunk() {
        let chunks = TensorKernels.rows * TensorKernels.depth / 16
        #expect(chunks % (32 * TensorKernels.simdgroups) == 0)
        #expect(TensorKernels.threadgroupBytes
                == TensorKernels.rows * TensorKernels.depth * 2)
    }

    private static func activations(_ n: Int) -> [Float] {
        var out = [Float](repeating: 0, count: n)
        var s: UInt64 = 0x9E3779B97F4A7C15
        for i in 0 ..< n {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            out[i] = Float(Int32(truncatingIfNeeded: s >> 33)) / Float(1 << 30)
        }
        return out
    }

    private static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0 ..< min(a.count, b.count) {
            dot += Double(a[i]) * Double(b[i])
            na += Double(a[i]) * Double(a[i])
            nb += Double(b[i]) * Double(b[i])
        }
        return dot / ((na.squareRoot() * nb.squareRoot()) + 1e-30)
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

    private static func want(_ t: GGUFTensor, _ x: [Float],
                             n: Int) -> [Float] {
        let k = t.dims[0], m = t.dims[1]
        var out = [Float](repeating: 0, count: n * m)
        var one = [Float](repeating: 0, count: m)
        for r in 0 ..< n {
            GQ.matvec(t, x: Array(x[(r * k) ..< ((r + 1) * k)]), out: &one)
            for i in 0 ..< m { out[r * m + i] = one[i] }
        }
        return out
    }

    static let widths = [33, 64, 127, 128, 129, 200, 300]

    private static func check(_ path: String, _ types: [GGUFType]) throws {
        let g = try GGUF(path: path)
        let ctx = try MetalContext(g)
        let plain = try MetalContext(g, tensor: false)
        for type in types where ctx.tensorTile(type) != nil {
            let found = g.tensors.values
                .filter { t in
                    t.type == type && t.dims.count == 2 && t.dims[1] >= 130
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
                    let ref = want(t, fed, n: n)
                    let got = gemm(ctx, g, t, fed, n: n)
                    let old = gemm(plain, g, t, fed, n: n)
                    #expect(cosine(ref, got) >= 0.9999,
                            "\(type) M \(m) N \(n): \(cosine(ref, got))")
                    #expect(cosine(old, got) >= 0.9999,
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

    @Test func aGPUBelowApple10HasNoTensorTile() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let made = TensorKernels.build(device, wanted: false)
        #expect(made.isEmpty)
        if !device.supportsFamily(.apple10) {
            #expect(!TensorKernels.wanted(device))
        }
    }
}
