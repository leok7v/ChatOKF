import Foundation
import Metal

enum Skips {
    static let named: Set<String> = Set(
        (Flags.value("skip") ?? "").split(separator: ",").map(String.init))

    static func runs(_ group: String) -> Bool { !named.contains(group) }
}

enum GateCurve { case silu, sigmoid }

struct RecurrentShape {
    let convDim: Int
    let dConv: Int
    let keyDim: Int
    let valueDim: Int
    let values: Int
    let keys: Int
    let state: Int
    let eps: Float
}

struct RecurrentWeights {
    let qkv: GGUFTensor
    let z: GGUFTensor
    let beta: GGUFTensor
    let alpha: GGUFTensor
    let dt: GGUFTensor
    let a: GGUFTensor
    let conv: GGUFTensor
    let norm: GGUFTensor
}

struct AttendShape {
    let headDim: Int
    let heads: Int
    let kvHeads: Int
    let scale: Float
    let gated: Int
    let window: Int
}

struct AttendRows {
    let q: MTLBuffer
    let gate: MTLBuffer
    let out: MTLBuffer
}

struct PickedKeys {
    let cells: MTLBuffer
    let count: MTLBuffer
    let stride: Int
}

enum Mixers {

    static func attend(_ f: MetalEnc, _ pool: MetalKVPool, _ s: AttendShape,
                       _ b: AttendRows, basePos: Int, N: Int,
                       blocks: MTLBuffer? = nil, keys: PickedKeys? = nil,
                       picked: AttnPicked? = nil) {
        let kvDim = s.headDim * s.kvHeads
        let lo = s.window == 0 ? 0 : max(0, basePos - s.window + 1)
        let pages = pool.pages(rows: lo, basePos + N - 1)
        let narrow = N <= MetalEnc.narrowMax && blocks == nil
        let on = Skips.runs("attn")
        if on, narrow, let keys {
            f.attnList(q: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                       pages: pages, gate: b.gate, out: b.out,
                       cells: keys.cells, count: keys.count, hd: s.headDim,
                       nH: s.heads, nKV: s.kvHeads, kvDim: kvDim, P: pool.P,
                       scale: s.scale, stride: keys.stride, N: N)
        } else if on && narrow {
            f.attnRows(qN: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                       pages: pages, gateN: b.gate, outN: b.out,
                       hd: s.headDim, nH: s.heads, nKV: s.kvHeads,
                       kvDim: kvDim, P: pool.P, scale: s.scale,
                       basePos: basePos, N: N, gated: s.gated,
                       window: s.window)
        } else if on {
            f.attnBatch(qN: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                        pages: pages, gateN: b.gate, outN: b.out,
                        hd: s.headDim, nH: s.heads, nKV: s.kvHeads,
                        kvDim: kvDim, P: pool.P, scale: s.scale,
                        basePos: basePos, N: N, gated: s.gated,
                        window: s.window, blocks: blocks, picked: picked)
        }
    }
}
