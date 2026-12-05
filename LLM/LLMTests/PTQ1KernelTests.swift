import Foundation
import Metal
import Testing
@testable import LLM

@Suite(.serialized, .enabled(
    if: draftedGgufPath != nil,
    Comment(rawValue: TestWeights.missing("Ternary-Bonsai-2-4B"))))
struct PTQ1KernelTests {

    private struct Bench {
        let model: QwenModel
        let ctx: MetalContext
        let w: GGUFTensor

        init() throws {
            model = try QwenModel(path: draftedGgufPath!)
            ctx = try MetalContext(model.gguf, tensor: false)
            let found = model.gguf.tensors.values
                .filter { t in
                    t.type == .ptq1_0 && t.dims.count == 2
                        && t.dims[1] >= 130
                }
                .min { a, b in a.count < b.count }
            w = try #require(found)
        }

        var rowBytes: Int { GGUF.rowByteCount(w.type, w.dims[0]) }

        func rows(_ m: Int) -> GGUFTensor {
            GGUFTensor(name: w.name, dims: [w.dims[0], m], type: w.type,
                       base: w.base, byteCount: m * rowBytes)
        }

        func off(_ t: GGUFTensor) -> WeightRef {
            ctx.window(UInt64(t.base - model.gguf.map))
        }

        func run(_ body: (MetalEnc) -> Void) {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            body(MetalEnc(ctx: ctx, e: e))
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
        }

        func gemm(_ t: GGUFTensor, _ x: [Float], n: Int) -> [Float] {
            let xb = ctx.makeF32(x)
            let ob = ctx.makeF32(n * t.dims[1])
            run { f in f.gemm(t, X: xb, out: ob, off: off(t), N: n) }
            return Array(ob.f32(n * t.dims[1]))
        }

        func want(_ t: GGUFTensor, _ x: [Float], n: Int) -> [Float] {
            let k = t.dims[0], m = t.dims[1]
            var out = [Float](repeating: 0, count: n * m)
            var one = [Float](repeating: 0, count: m)
            for r in 0 ..< n {
                GQ.matvec(t, x: Array(x[(r * k) ..< ((r + 1) * k)]),
                          out: &one)
                for i in 0 ..< m { out[r * m + i] = one[i] }
            }
            return out
        }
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

    static let widths = [1, 2, 3, 4, 5, 6, 31, 32, 33, 63, 64, 65, 128, 130]

    @Test func everyBatchWidthMatchesTheOracle() throws {
        let b = try Bench()
        let k = b.w.dims[0]
        let x = PTQ1KernelTests.activations(130 * k)
        for m in [b.w.dims[1], 130, 64, 61] {
            let t = b.rows(m)
            for n in PTQ1KernelTests.widths {
                let fed = Array(x.prefix(n * k))
                let got = b.gemm(t, fed, n: n)
                let cos = PTQ1KernelTests.cosine(b.want(t, fed, n: n), got)
                #expect(cos >= (n <= MetalEnc.narrowMax ? 0.99999 : 0.9999),
                        "\(b.w.name) M \(m) N \(n): cosine \(cos)")
            }
        }
    }

    @Test func aRowIsDequantizedExactly() throws {
        let b = try Bench()
        let k = b.w.dims[0]
        for row in [0, 1, b.w.dims[1] - 1] {
            var want = [Float](repeating: 0, count: k)
            GQ.dequantSpan(b.w, row: row, from: 0, count: k, into: &want)
            let ob = b.ctx.makeF32(k)
            b.run { f in
                f.dequantRow(weightOff: b.off(b.w) + UInt64(row * b.rowBytes),
                             out: ob, n: k, type: b.w.type)
            }
            #expect(Array(ob.f32(k)) == want, "row \(row)")
        }
    }

    @Test func aBatchOfRowsIsGatheredExactly() throws {
        let b = try Bench()
        let k = b.w.dims[0]
        let ids: [Int32] = [0, Int32(b.w.dims[1] - 1), 7, 7, 64]
        var want = [Float](repeating: 0, count: ids.count * k)
        var one = [Float](repeating: 0, count: k)
        for (i, id) in ids.enumerated() {
            GQ.dequantSpan(b.w, row: Int(id), from: 0, count: k, into: &one)
            for j in 0 ..< k { want[i * k + j] = one[j] }
        }
        let idsBuf = b.ctx.device.makeBuffer(
            bytes: ids, length: ids.count * 4, options: .storageModeShared)!
        let ob = b.ctx.makeF32(ids.count * k)
        b.run { f in
            f.embedBatch(ids: idsBuf, weightOff: b.off(b.w), out: ob,
                         nEmbd: k, N: ids.count, type: b.w.type)
        }
        #expect(Array(ob.f32(ids.count * k)) == want)
    }
}
