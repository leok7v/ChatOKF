import Accelerate
import Foundation

package enum Vectors {

    static func softmaxRows(_ x: inout [Float], _ n: Int) {
        x.withUnsafeMutableBufferPointer { xp in
            for r in 0..<n {
                let row = xp.baseAddress! + r * n
                var mx: Float = 0
                var sum: Float = 0
                vDSP_maxv(row, 1, &mx, vDSP_Length(n))
                mx = -mx
                vDSP_vsadd(row, 1, &mx, row, 1, vDSP_Length(n))
                var cnt = Int32(n)
                vvexpf(row, row, &cnt)
                vDSP_sve(row, 1, &sum, vDSP_Length(n))
                var inv = 1 / sum
                vDSP_vsmul(row, 1, &inv, row, 1, vDSP_Length(n))
            }
        }
    }

    package static func argmax(_ v: [Float]) -> Int {
        v.withUnsafeBufferPointer { b in
            b.baseAddress.map { p in argmax(p, b.count) } ?? 0
        }
    }

    package static func argmax(_ v: UnsafePointer<Float>, _ n: Int) -> Int {
        var bi = 0
        var bv = -Float.greatestFiniteMagnitude
        for i in 0..<n where v[i] > bv {
            bv = v[i]
            bi = i
        }
        return bi
    }

    package static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<min(a.count, b.count) {
            dot += Double(a[i]) * Double(b[i])
            na += Double(a[i]) * Double(a[i])
            nb += Double(b[i]) * Double(b[i])
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-30)
    }
}
