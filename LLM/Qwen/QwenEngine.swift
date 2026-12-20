import Foundation

package final class QwenEngine {
    let model: QwenModel
    let cfg: QwenConfig
    var gdn: [Int: GDNState] = [:]
    var kvc: [Int: KVCache] = [:]
    package private(set) var pos = 0
    package var sampler: Sampler?

    package init(_ model: QwenModel) {
        self.model = model
        cfg = model.cfg
        for il in 0..<cfg.nLayer {
            if cfg.isRecurrent(il) { gdn[il] = GDNState(cfg) } else { kvc[il] = KVCache(cfg) }
        }
    }

    package func reset() {
        pos = 0
        for il in 0..<cfg.nLayer {
            if cfg.isRecurrent(il) { gdn[il] = GDNState(cfg) } else { kvc[il] = KVCache(cfg) }
        }
    }

    // Prefill onto the CURRENT state; no reset.
    package func extend(_ ids: [Int32]) -> Int32 {
        var hidden = [Float]()
        for id in ids { hidden = forward(token: Int(id), pos: pos); pos += 1 }
        return sampled(logits(hidden))
    }

    package func decode(_ token: Int32) -> Int32 {
        let hidden = forward(token: Int(token), pos: pos)
        pos += 1
        return sampled(logits(hidden))
    }

    package struct Bookmark: @unchecked Sendable {
        let pos: Int
        let gdn: [Int: (conv: [Float], rec: [Float])]
        let kv: [Int: KVCache.Snapshot]
    }

    package func bookmark() -> Bookmark {
        var g: [Int: (conv: [Float], rec: [Float])] = [:]
        for (il, s) in gdn { g[il] = (s.conv, s.rec) }
        var k: [Int: KVCache.Snapshot] = [:]
        for (il, c) in kvc { k[il] = c.snapshot() }
        return Bookmark(pos: pos, gdn: g, kv: k)
    }

    package func restore(_ b: Bookmark) {
        pos = b.pos
        for (il, s) in b.gdn { gdn[il]!.conv = s.conv; gdn[il]!.rec = s.rec }
        for (il, s) in b.kv { kvc[il]!.restore(s) }
    }

    private var slots = Slots<Bookmark>()

    package func mark() -> Int { slots.put(bookmark()) }

    package func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }

    package func hold(_ kept: [Int]) { slots.keep(kept) }

    package func restorable(_ slot: Int) -> Bool { slots.get(slot) != nil }

    package func drop(_ slot: Int) { slots.drop(slot) }

    func embed(_ token: Int) -> [Float] {
        var out = [Float](repeating: 0, count: cfg.nEmbd)
        out.withUnsafeMutableBufferPointer { ob in
            QB.dequant(model.tokEmbd, row: token, count: cfg.nEmbd,
                       into: ob.baseAddress!)
        }
        Hadamard.gathered(&out, model.tokEmbd, model.hadamard)
        return out
    }

    func ffn(_ x: [Float], _ L: QwenLayer) -> [Float] {
        let fold = model.hadamard
        var gate = [Float](repeating: 0, count: cfg.nFF)
        var up = [Float](repeating: 0, count: cfg.nFF)
        QB.matvec(L.ffnGate, x: Hadamard.input(x, L.ffnGate, fold), out: &gate)
        QB.matvec(L.ffnUp, x: Hadamard.input(x, L.ffnUp, fold), out: &up)
        for i in 0..<cfg.nFF { gate[i] = silu(gate[i]) * up[i] }
        var out = [Float](repeating: 0, count: cfg.nEmbd)
        QB.matvec(L.ffnDown, x: Hadamard.input(gate, L.ffnDown, fold),
                  out: &out)
        return out
    }

    // Logits are computed separately, only for the tokens that get sampled.
    @discardableResult
    package func forward(token: Int, pos: Int,
                         tap: ((String, Int, [Float]) -> Void)? = nil)
        -> [Float] {
        var x = embed(token)
        tap?("embed", -1, x)
        for il in 0..<cfg.nLayer {
            let L = model.layers[il]
            let normed = Kern.rmsnorm(x, F32T.ptr(L.attnNorm), cfg.eps)
            tap?("attn_norm", il, normed)
            let attn: [Float]
            if L.recurrent {
                attn = GDN.step(normed, L, gdn[il]!, cfg, model.hadamard)
            } else {
                attn = Attn.step(normed, L, kvc[il]!, pos: pos, cfg,
                                 model.hadamard)
            }
            tap?("attn_out", il, attn)
            for i in 0..<cfg.nEmbd { x[i] += attn[i] }
            let ffnRes = x
            let postNormed = Kern.rmsnorm(x, F32T.ptr(L.attnPostNorm), cfg.eps)
            let f = ffn(postNormed, L)
            x = ffnRes
            for i in 0..<cfg.nEmbd { x[i] += f[i] }
            tap?("l_out", il, x)
        }
        return Kern.rmsnorm(x, F32T.ptr(model.outputNorm), cfg.eps)
    }

    package func logits(_ hidden: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: cfg.nVocab)
        QB.matvec(model.output,
                  x: Hadamard.input(hidden, model.output, model.hadamard),
                  out: &out)
        return out
    }

}

extension QwenEngine: Loom {}
