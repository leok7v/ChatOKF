import Accelerate
// Q2_0 block (34 bytes, 128 weights): { f16 d; u8 qs[32] }, scale FIRST;
// 2-bit codes LSB-first, weight = (code - 1) * d, the sign lives in the code.
import Foundation

enum Q2_0 {
    static let qk = 128
    static let blockBytes = 34

    static func blockBytes(_ qk: Int) -> Int { 2 + qk / 4 }

    static func dequant(_ base: UnsafeRawPointer, count n: Int,
                        qk: Int = Q2_0.qk,
                        into out: UnsafeMutablePointer<Float>) {
        let nb = n / qk
        let blockBytes = Q2_0.blockBytes(qk)
        var p = base
        var o = 0
        for _ in 0..<nb {
            let d = Float(p.loadUnaligned(as: Float16.self))
            let qs = p + 2
            for j in 0..<qk {
                let byte = qs.load(fromByteOffset: j >> 2, as: UInt8.self)
                let code = Int((byte >> UInt8((j & 3) << 1)) & 0x03)
                out[o + j] = Float(code - 1) * d
            }
            p += blockBytes
            o += qk
        }
    }

    // Per block dot = d * (lo + 2 * hi - sumy), which keeps it multiply-light.
    static func matvec(_ w: GGUFTensor, x: [Float], out: inout [Float],
                       qk: Int = Q2_0.qk) {
        let K = w.dims[0]
        let M = w.dims[1]
        precondition(K % qk == 0)
        let nblk = K / qk
        let blockBytes = Q2_0.blockBytes(qk)
        let rowBytes = nblk * blockBytes
        // Each iteration writes its own row and only reads immutable pointers,
        // which strict concurrency cannot prove for raw pointers; hence unsafe.
        x.withUnsafeBufferPointer { xb in
            out.withUnsafeMutableBufferPointer { ob in
                nonisolated(unsafe) let base = w.base
                nonisolated(unsafe) let xp = xb.baseAddress!
                nonisolated(unsafe) let op = ob.baseAddress!
                DispatchQueue.concurrentPerform(iterations: M) { m in
                    var acc: Float = 0
                    var p = base + m * rowBytes
                    var k = 0
                    for _ in 0..<nblk {
                        let d = Float(p.loadUnaligned(as: Float16.self))
                        let qs = p + 2
                        var lo: Float = 0, hi: Float = 0, sy: Float = 0
                        for j in 0..<qk {
                            let byte = qs.load(fromByteOffset: j >> 2, as: UInt8.self)
                            let code = (byte >> UInt8((j & 3) << 1)) & 0x03
                            let xv = xp[k + j]
                            sy += xv
                            if code & 1 != 0 { lo += xv }
                            if code & 2 != 0 { hi += xv }
                        }
                        acc += d * (lo + 2 * hi - sy)
                        p += blockBytes
                        k += qk
                    }
                    op[m] = acc
                }
            }
        }
    }
}

enum PTQ1_0 {
    static let qk = 128
    static let blockBytes = 28
    static let scaleOffset = 26
    static let pow3: [UInt8] = [1, 3, 9, 27, 81]

    static func trit(_ b: UInt8, _ n: Int) -> Int {
        Int((UInt16(b &* pow3[n]) * 3) >> 8)
    }

    static func place(_ e: Int) -> (byte: Int, trit: Int) {
        let out: (byte: Int, trit: Int)
        if e < 80 {
            out = (e & 15, e >> 4)
        } else if e < 120 {
            out = (16 + ((e - 80) & 7), (e - 80) >> 3)
        } else {
            out = (24 + ((e - 120) & 1), (e - 120) >> 1)
        }
        return out
    }

    static func code(_ block: UnsafeRawPointer, _ e: Int) -> Int {
        let at = place(e)
        return trit(block.load(fromByteOffset: at.byte, as: UInt8.self),
                    at.trit)
    }

    static func scale(_ block: UnsafeRawPointer) -> Float {
        Float(block.loadUnaligned(fromByteOffset: scaleOffset,
                                  as: Float16.self))
    }

    static func dequant(_ base: UnsafeRawPointer, count n: Int,
                        into out: UnsafeMutablePointer<Float>) {
        var p = base
        var o = 0
        for _ in 0..<(n / qk) {
            let d = scale(p)
            for e in 0..<qk { out[o + e] = Float(code(p, e) - 1) * d }
            p += blockBytes
            o += qk
        }
    }

    static func blockDot(_ block: UnsafeRawPointer, _ x: UnsafePointer<Float>,
                         _ k: Int) -> Float {
        var acc: Float = 0
        for e in 0..<qk { acc += Float(code(block, e) - 1) * x[k + e] }
        return acc * scale(block)
    }
}

enum Q4_1 {
    static let qk = 32
    static let blockBytes = 20

    static func dequant(_ base: UnsafeRawPointer, blocks: Int,
                        into out: UnsafeMutablePointer<Float>) {
        for b in 0..<blocks {
            let p = base + b * blockBytes
            let d = Float(p.loadUnaligned(as: Float16.self))
            let m = Float(p.loadUnaligned(fromByteOffset: 2,
                                          as: Float16.self))
            for j in 0..<16 {
                let byte = p.load(fromByteOffset: 4 + j, as: UInt8.self)
                out[b * qk + j] = Float(byte & 0x0f) * d + m
                out[b * qk + j + 16] = Float(byte >> 4) * d + m
            }
        }
    }
}

enum QB {
    static func matvec(_ w: GGUFTensor, x: [Float], out: inout [Float]) {
        GQ.matvec(w, x: x, out: &out)
    }

    static func dequant(_ w: GGUFTensor, row: Int, count n: Int,
                        into out: UnsafeMutablePointer<Float>) {
        GQ.gather(w, row: row, from: 0, count: n, into: out)
    }
}

enum Dense {
    // ggml stores [out][in] row-major; vDSP_mmul wants [in][out].
    static func transposedFloats(_ t: GGUFTensor, _ inDim: Int,
                                 _ outDim: Int) -> [Float] {
        var flat: [Float]
        switch t.type {
        case .q2_0, .q2_64, .ptq1_0, .q4_0:
            flat = [Float](repeating: 0, count: inDim * outDim)
            var row = [Float](repeating: 0, count: inDim)
            for m in 0..<outDim {
                GQ.dequantSpan(t, row: m, from: 0, count: inDim, into: &row)
                for i in 0..<inDim { flat[m * inDim + i] = row[i] }
            }
        default:
            flat = floats(t)
        }
        var out = [Float](repeating: 0, count: flat.count)
        vDSP_mtrans(flat, 1, &out, 1, vDSP_Length(inDim), vDSP_Length(outDim))
        return out
    }

    static let types: [GGUFType] = [.f32, .f16, .bf16, .q8_0]
    static let cpuTypes: [GGUFType] = types + [.q4_1]

    static func floats(_ t: GGUFTensor) -> [Float] {
        let n = t.count
        return [Float](unsafeUninitializedCapacity: n) { buf, cnt in
            switch t.type {
            case .q4_1:
                Q4_1.dequant(t.base, blocks: n / Q4_1.qk,
                             into: buf.baseAddress!)
            case .f32:
                memcpy(buf.baseAddress!, t.base, n * 4)
            case .f16:
                let src = t.base.assumingMemoryBound(to: Float16.self)
                for i in 0..<n { buf[i] = Float(src[i]) }
            case .bf16:
                let src = t.base.assumingMemoryBound(to: UInt16.self)
                for i in 0..<n {
                    buf[i] = Float(bitPattern: UInt32(src[i]) << 16)
                }
            case .q8_0:
                var p = t.base
                var o = 0
                for _ in 0..<(n / 32) {
                    let d = Float(p.loadUnaligned(as: Float16.self))
                    for j in 0..<32 {
                        let q = p.load(fromByteOffset: 2 + j, as: Int8.self)
                        buf[o + j] = d * Float(q)
                    }
                    p += 34
                    o += 32
                }
            default:
                fatalError("Dense.floats: unsupported type \(t.type) "
                    + "for \(t.name)")
            }
            cnt = n
        }
    }
}

enum F32T {
    static func array(_ t: GGUFTensor) -> [Float] {
        precondition(t.type == .f32)
        let n = t.count
        return [Float](unsafeUninitializedCapacity: n) { buf, cnt in
            memcpy(buf.baseAddress!, t.base, n * 4); cnt = n
        }
    }
    static func ptr(_ t: GGUFTensor) -> UnsafePointer<Float> {
        precondition(t.type == .f32)
        return t.base.assumingMemoryBound(to: Float.self)
    }
}
