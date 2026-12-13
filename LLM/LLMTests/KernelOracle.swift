import Foundation
@testable import LLM

func activations(_ n: Int) -> [Float] {
    var out = [Float](repeating: 0, count: n)
    var s: UInt64 = 0x9E3779B97F4A7C15
    for i in 0 ..< n {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        out[i] = Float(Int32(truncatingIfNeeded: s >> 33)) / Float(1 << 30)
    }
    return out
}

func matvecRows(_ t: GGUFTensor, _ x: [Float], n: Int) -> [Float] {
    let k = t.dims[0], m = t.dims[1]
    var out = [Float](repeating: 0, count: n * m)
    var one = [Float](repeating: 0, count: m)
    for r in 0 ..< n {
        GQ.matvec(t, x: Array(x[(r * k) ..< ((r + 1) * k)]), out: &one)
        for i in 0 ..< m { out[r * m + i] = one[i] }
    }
    return out
}
