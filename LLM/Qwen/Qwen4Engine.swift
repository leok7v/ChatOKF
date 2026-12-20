import Foundation

package final class Qwen4Engine {
    let model: QwenModel
    let cfg: QwenConfig
    let shape: Qwen4Shape
    let w: Qwen4Weights
    var gdn: [Int: GDNState] = [:]
    var kvc: [Int: KVCache] = [:]
    var history: [Float] = []
    var prev: [Int32] = []
    var index: [Int: Qwen4Math.IndexCache] = [:]
    package private(set) var pos = 0
    package var sampler: Sampler?
    var tapLayers: [Int] = []
    var taps: [Float] = []

    package init(_ model: QwenModel) {
        self.model = model
        cfg = model.cfg
        shape = model.cfg.q4!
        w = model.q4!
        reset()
    }

    package func reset() {
        pos = 0
        prev = []
        for il in 0..<cfg.nLayer {
            if cfg.isRecurrent(il) {
                gdn[il] = GDNState(cfg)
            } else {
                kvc[il] = KVCache(cfg)
                index[il] = Qwen4Math.IndexCache()
            }
        }
        let cols = shape.ple?.history ?? 0
        history = [Float](repeating: 0,
                          count: cols * shape.streams * cfg.nEmbd)
    }

    package func extend(_ ids: [Int32]) -> Int32 {
        var hidden = [Float]()
        for id in ids { hidden = step(id) }
        return sampled(logits(hidden))
    }

    package func decode(_ token: Int32) -> Int32 {
        sampled(logits(step(token)))
    }

    func step(_ token: Int32,
              tap: ((String, Int, [Float]) -> Void)? = nil) -> [Float] {
        let out = forward(token: token, pos: pos, tap: tap)
        pos += 1
        prev = Array((prev + [token]).suffix(max(1, shape.ple?.gram ?? 1)))
        return out
    }

    func embed(_ token: Int32) -> [Float] {
        var out = [Float](repeating: 0, count: cfg.nEmbd)
        out.withUnsafeMutableBufferPointer { ob in
            QB.dequant(model.tokEmbd, row: Int(token), count: cfg.nEmbd,
                       into: ob.baseAddress!)
        }
        return out
    }

    private func pleInput(_ token: Int32, _ p: PLEShape) -> [Float] {
        Qwen4Math.pleEmbed(Qwen4Math.pleRows(token, prev: prev, p),
                           w.table!, width: p.width)
    }

    func forward(token: Int32, pos: Int,
                 tap: ((String, Int, [Float]) -> Void)? = nil) -> [Float] {
        let n = cfg.nEmbd, hc = shape.streams, eps = cfg.eps
        let x = embed(token)
        tap?("model.input_embed", -1, x)
        var r = [Float]()
        for _ in 0..<hc { r += x }
        taps = []
        for il in 0..<cfg.nLayer {
            let L = w.layers[il]
            if tapLayers.contains(il) {
                for i in 0..<n {
                    var acc: Float = 0
                    for st in 0..<hc { acc += r[st * n + i] }
                    taps.append(acc / Float(hc))
                }
            }
            if let ple = L.ple, let p = shape.ple {
                Qwen4Math.ple(&r, ple, Qwen4Math.PLEInput(
                    emb: pleInput(token, p), streams: hc, n: n, eps: eps,
                    dilation: p.gram), history: &history)
                tap?("ple", il, r)
            }
            let am = Qwen4Math.mix(r, L.attnMix, streams: hc, n: n, eps: eps)
            tap?("hc_mixed_attn", il, am.cur)
            let a = mixer(am.cur, L, il, pos: pos)
            tap?(L.gdn != nil ? "linear_attn_out" : "attn_output", il, a)
            Qwen4Math.combine(&r, a, am.inject)
            let fm = Qwen4Math.mix(r, L.ffnMix, streams: hc, n: n, eps: eps)
            tap?("hc_mixed_ffn", il, fm.cur)
            let f = Qwen4Math.moe(fm.cur, L.moe, used: shape.used)
            tap?("ffn_out", il, f)
            Qwen4Math.combine(&r, f, fm.inject)
            tap?("l_last", il, r)
        }
        let head = Qwen4Math.mix(r, w.head, streams: hc, n: n, eps: eps)
        tap?("result_norm", -1, head.cur)
        return head.cur
    }

    private func mixer(_ x: [Float], _ L: Qwen4Layer, _ il: Int,
                       pos: Int) -> [Float] {
        var out: [Float] = []
        if let g = L.gdn {
            let qkvz = Qwen4Math.matvec(g.qkvz, x)
            let ba = Qwen4Math.matvec(g.betaAlpha, x)
            let nV = cfg.nVHead
            let o = GDN.core(GDN.Mix(qkv: Array(qkvz[0..<cfg.convDim]),
                                     z: Array(qkvz[cfg.convDim...]),
                                     beta: Array(ba[0..<nV]),
                                     alpha: Array(ba[nV...])),
                             g.tail, gdn[il]!, cfg, gate: sigmoidf)
            out = Qwen4Math.matvec(g.out, o)
        } else if let a = L.attn, let ix = L.indexer {
            let cells = Qwen4Math.index(x, ix, &index[il]!, indexShape,
                                        pos: pos)
            out = Attn.step(x, a, kvc[il]!, pos: pos, cfg, cells: cells)
        }
        return out
    }

    private var indexShape: Qwen4Math.IndexShape {
        Qwen4Math.IndexShape(pool: shape.pool,
                             top: shape.indexTop / shape.pool,
                             heads: shape.indexHeads, dim: shape.indexDim,
                             nRot: cfg.nRot, base: cfg.ropeBase, eps: cfg.eps)
    }

    package func logits(_ hidden: [Float]) -> [Float] {
        Qwen4Math.matvec(model.output, hidden)
    }

    package struct Bookmark: @unchecked Sendable {
        let pos: Int
        let gdn: [Int: (conv: [Float], rec: [Float])]
        let kv: [Int: KVCache.Snapshot]
        let history: [Float]
        let prev: [Int32]
        let index: [Int: Qwen4Math.IndexCache]
    }

    package func bookmark() -> Bookmark {
        var g: [Int: (conv: [Float], rec: [Float])] = [:]
        for (il, s) in gdn { g[il] = (s.conv, s.rec) }
        var k: [Int: KVCache.Snapshot] = [:]
        for (il, c) in kvc { k[il] = c.snapshot() }
        return Bookmark(pos: pos, gdn: g, kv: k, history: history,
                        prev: prev, index: index)
    }

    package func restore(_ b: Bookmark) {
        pos = b.pos
        history = b.history
        prev = b.prev
        index = b.index
        for (il, s) in b.gdn {
            gdn[il]!.conv = s.conv
            gdn[il]!.rec = s.rec
        }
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
}

extension Qwen4Engine: Loom {}
