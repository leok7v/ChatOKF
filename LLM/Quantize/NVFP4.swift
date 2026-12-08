import Foundation

enum NVFP4 {
    static let qk = 64
    static let sub = 16
    static let blockBytes = 36

    static let values: [Float] = [
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    ]

    static let scales: [Float] = (0..<256).map { x in NVFP4.scale(x) }

    static func scale(_ x: Int) -> Float {
        let exp = (x >> 3) & 0xF
        let man = Float(x & 0x7)
        var out: Float = 0
        if x != 0 && x != 0x7F {
            let raw = exp == 0 ? scalbnf(man, -9)
                               : scalbnf(1 + man / 8, Int32(exp - 7))
            out = raw * 0.5
        }
        return out
    }

    static func dequant(_ base: UnsafeRawPointer, count n: Int,
                        into out: UnsafeMutablePointer<Float>) {
        var p = base
        var o = 0
        for _ in 0..<(n / qk) {
            for s in 0..<(qk / sub) {
                let d = scales[Int(p.load(fromByteOffset: s, as: UInt8.self))]
                for j in 0..<(sub / 2) {
                    let b = p.load(fromByteOffset: 4 + s * (sub / 2) + j,
                                   as: UInt8.self)
                    out[o + s * sub + j] = values[Int(b & 0x0F)] * d
                    out[o + s * sub + j + sub / 2] = values[Int(b >> 4)] * d
                }
            }
            p += blockBytes
            o += qk
        }
    }

    @inline(__always)
    static func blockDot(_ p: UnsafeRawPointer, _ x: UnsafePointer<Float>,
                         _ k: Int) -> Float {
        var acc: Float = 0
        for s in 0..<(qk / sub) {
            let d = scales[Int(p.load(fromByteOffset: s, as: UInt8.self))]
            var part: Float = 0
            for j in 0..<(sub / 2) {
                let b = p.load(fromByteOffset: 4 + s * (sub / 2) + j,
                               as: UInt8.self)
                part += values[Int(b & 0x0F)] * x[k + s * sub + j]
                part += values[Int(b >> 4)] * x[k + s * sub + j + sub / 2]
            }
            acc += part * d
        }
        return acc
    }
}
