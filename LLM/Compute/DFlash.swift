import Foundation

struct DraftLayer {
    let attnNorm, wq, wk, wv, wo, qNorm, kNorm: GGUFTensor
    let attnBase, attnProj, ffnNorm, gate, up, down, ffnBase, ffnProj:
        GGUFTensor

    init(_ g: GGUF, _ il: Int) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("dflash.blk.\(il).\(s)")
        }
        attnNorm = try t("attn_norm.weight"); wq = try t("attn_q.weight")
        wk = try t("attn_k.weight"); wv = try t("attn_v.weight")
        wo = try t("attn_output.weight"); qNorm = try t("attn_q_norm.weight")
        kNorm = try t("attn_k_norm.weight")
        attnBase = try t("attn_conv_base")
        attnProj = try t("attn_conv_proj.weight")
        ffnNorm = try t("ffn_norm.weight")
        gate = try t("ffn_gate.weight"); up = try t("ffn_up.weight")
        down = try t("ffn_down.weight"); ffnBase = try t("ffn_conv_base")
        ffnProj = try t("ffn_conv_proj.weight")
    }
}

package struct DraftShape {
    let layers, embd, heads, kv, hd, block, kernel, group, rank, top,
        window: Int
    let base, eps: Float
    let targets: [Int]
    let mask: Int32
    let causal: Bool

    init?(_ g: GGUF) throws {
        let k = { (s: String) in g.int("dflash." + s) }
        if let n = k("block_count"), let t = g.ints("dflash.target_layers") {
            let need = { (s: String) in
                try HeaderKey.need(g, "dflash." + s)
            }
            layers = n
            embd = try need("embedding_length")
            heads = try need("attention.head_count")
            kv = try need("attention.head_count_kv")
            hd = try need("attention.key_length")
            block = try need("block_size")
            kernel = try need("conv_kernel_size")
            group = try need("conv_group_size")
            rank = try need("selector_rank")
            top = try need("selector_top_k")
            window = k("attention.sliding_window") ?? 0
            base = Float(g.double("dflash.rope.freq_base") ?? 0)
            eps = Float(g.double("dflash.attention.layer_norm_rms_epsilon")
                        ?? 1e-6)
            targets = t
            mask = Int32(g.int("tokenizer.ggml.mask_token_id") ?? 0)
            causal = g.bool("dflash.attention.causal") ?? false
        } else {
            return nil
        }
    }
}

final class DFlash {
    let s: DraftShape
    let layers: [DraftLayer]
    let fc, encNorm, outNorm, selHidden, selPrev, selNext: GGUFTensor
    let embed, head: GGUFTensor
    var keys: [[[Float]]]
    var values: [[[Float]]]

    init(_ g: GGUF, _ s: DraftShape, embed: GGUFTensor, head: GGUFTensor)
        throws {
        self.s = s
        layers = try (0..<s.layers).map { il in try DraftLayer(g, il) }
        fc = try g.tensor("dflash.fc.weight")
        encNorm = try g.tensor("dflash.enc.output_norm.weight")
        outNorm = try g.tensor("dflash.output_norm.weight")
        selHidden = try g.tensor("dflash.selector_hidden.weight")
        selPrev = try g.tensor("dflash.selector_predecessor.weight")
        selNext = try g.tensor("dflash.selector_successor.weight")
        self.embed = embed
        self.head = head
        keys = Array(repeating: [], count: s.layers)
        values = Array(repeating: [], count: s.layers)
    }

    static func product(_ w: GGUFTensor, _ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: w.dims[1])
        QB.matvec(w, x: x, out: &out)
        return out
    }

    private func feed(_ x: [Float], _ L: DraftLayer) -> [Float] {
        var h = DFlash.product(L.gate, x)
        let up = DFlash.product(L.up, x)
        for i in 0..<h.count { h[i] = silu(h[i]) * up[i] }
        return DFlash.product(L.down, h)
    }

    private func norm(_ x: [Float], _ w: GGUFTensor, rows: Int) -> [Float] {
        var out = x
        Kern.rmsnormRows(&out, d: x.count / rows, rows: rows,
                         w: F32T.ptr(w), eps: s.eps)
        return out
    }

    func inject(_ features: [Float], pos: Int) {
        let g = norm(DFlash.product(fc, features), encNorm, rows: 1)
        for (il, L) in layers.enumerated() {
            var k = norm(DFlash.product(L.wk, g), L.kNorm, rows: s.kv)
            Kern.ropeNeox(&k, headDim: s.hd, nHead: s.kv, nRot: s.hd,
                          base: s.base, pos: pos)
            keys[il].append(k)
            values[il].append(DFlash.product(L.wv, g))
        }
    }

    func conv(_ x: [[Float]], _ dyn: [[Float]], _ base: GGUFTensor,
              side: Int) -> [[Float]] {
        let n = s.embd, groups = n / s.group, kn = s.kernel
        let b = F32T.ptr(base)
        return x.indices.map { p in
            (0..<n).map { c in
                var acc: Float = 0
                for tap in 0..<min(kn, x.count) where p - tap >= 0 {
                    let w = dyn[p][side * kn * groups + tap * groups
                                   + c / s.group]
                        + b[side * kn * n + tap * n + c]
                    acc += w * x[p - tap][c]
                }
                return acc
            }
        }
    }

    static func span(row: Int, rows: Int, stored: Int, window: Int,
                     causal: Bool) -> Range<Int> {
        let seen = stored + row + 1
        let from = window == 0 ? 0 : max(0, seen - window)
        return from ..< (causal ? seen : stored + rows)
    }

    private func attend(_ q: [Float], _ ks: ArraySlice<[Float]>,
                        _ vs: ArraySlice<[Float]>) -> [Float] {
        let group = s.heads / s.kv
        var out = [Float](repeating: 0, count: s.heads * s.hd)
        let scale = 1 / Float(s.hd).squareRoot()
        for h in 0..<s.heads {
            let kvh = h / group
            var sc = ks.map { k in
                (0..<s.hd).reduce(Float(0)) { acc, i in
                    acc + q[h * s.hd + i] * k[kvh * s.hd + i]
                } * scale
            }
            Kern.softmaxInPlace(&sc, sc.count)
            for (j, v) in vs.enumerated() {
                for i in 0..<s.hd {
                    out[h * s.hd + i] += sc[j] * v[kvh * s.hd + i]
                }
            }
        }
        return out
    }

    func block(_ anchor: Int32, pos0: Int, rows: Int) -> [[Float]] {
        let ids = [anchor] + [Int32](repeating: s.mask, count: rows - 1)
        var x: [[Float]] = ids.map { id in
            var row = [Float](repeating: 0, count: s.embd)
            row.withUnsafeMutableBufferPointer { b in
                QB.dequant(embed, row: Int(id), count: s.embd,
                           into: b.baseAddress!)
            }
            return row
        }
        for (il, L) in layers.enumerated() {
            let nn = x.map { r in norm(r, L.attnNorm, rows: 1) }
            let dyn = nn.map { r in DFlash.product(L.attnProj, r) }
            let cin = conv(nn, dyn, L.attnBase, side: 0)
            var bk: [[Float]] = [], bv: [[Float]] = [], bq: [[Float]] = []
            for (p, r) in cin.enumerated() {
                var q = norm(DFlash.product(L.wq, r), L.qNorm, rows: s.heads)
                var k = norm(DFlash.product(L.wk, r), L.kNorm, rows: s.kv)
                Kern.ropeNeox(&q, headDim: s.hd, nHead: s.heads, nRot: s.hd,
                              base: s.base, pos: pos0 + p)
                Kern.ropeNeox(&k, headDim: s.hd, nHead: s.kv, nRot: s.hd,
                              base: s.base, pos: pos0 + p)
                bq.append(q)
                bk.append(k)
                bv.append(DFlash.product(L.wv, r))
            }
            let allK = keys[il] + bk, allV = values[il] + bv
            let att = bq.indices.map { p in
                let r = DFlash.span(
                    row: p, rows: bq.count, stored: keys[il].count,
                    window: s.window, causal: s.causal)
                return DFlash.product(L.wo, attend(bq[p], allK[r], allV[r]))
            }
            let aout = conv(att, dyn, L.attnBase, side: 1)
            let fin = x.indices.map { p in
                zip(aout[p], x[p]).map { a, b in a + b }
            }
            let mm = fin.map { r in norm(r, L.ffnNorm, rows: 1) }
            let fd = mm.map { r in DFlash.product(L.ffnProj, r) }
            let fcin = conv(mm, fd, L.ffnBase, side: 0)
            let ff = fcin.map { r in feed(r, L) }
            let fout = conv(ff, fd, L.ffnBase, side: 1)
            x = x.indices.map { p in zip(fout[p], fin[p]).map { a, b in a + b } }
        }
        return x.map { r in norm(r, outNorm, rows: 1) }
    }

    func draft(_ anchor: Int32, pos0: Int, rows: Int) -> [Int32] {
        let h = block(anchor, pos0: pos0, rows: rows)
        let logits = h.flatMap { r in DFlash.product(head, r) }
        let gates = h.flatMap { r in DFlash.product(selHidden, r) }
        return logits.withUnsafeBufferPointer { lp in
            gates.withUnsafeBufferPointer { gp in
                DFlash.walk(anchor, s, rows: rows, logits: lp.baseAddress!,
                            gates: gp.baseAddress!, vocab: head.dims[1],
                            prev: selPrev, next: selNext)
            }
        }
    }

    private static func row(_ t: GGUFTensor, _ id: Int, _ n: Int)
        -> [Float] {
        var out = [Float](repeating: 0, count: n)
        out.withUnsafeMutableBufferPointer { b in
            QB.dequant(t, row: id, count: n, into: b.baseAddress!)
        }
        return out
    }

    static func top(_ row: UnsafePointer<Float>, _ n: Int, _ k: Int)
        -> [Int] {
        var pick = [Int](repeating: 0, count: k)
        var value = [Float](repeating: -.infinity, count: k)
        var have = 0
        for c in 0..<n {
            let v = row[c]
            if have < k || v > value[k - 1] {
                var at = min(have, k - 1)
                while at > 0 && value[at - 1] < v {
                    pick[at] = pick[at - 1]
                    value[at] = value[at - 1]
                    at -= 1
                }
                pick[at] = c
                value[at] = v
                have = min(have + 1, k)
            }
        }
        return pick
    }

    static func walk(_ anchor: Int32, _ s: DraftShape, rows: Int,
                     logits: UnsafePointer<Float>,
                     gates: UnsafePointer<Float>, vocab: Int,
                     prev: GGUFTensor, next: GGUFTensor,
                     floor: Float = 0) -> [Int32] {
        var out: [Int32] = []
        var prevIds: [Int] = [Int(anchor)]
        var pick = 0
        var i = 1
        while i < rows {
            let lg = logits + i * vocab
            let gate = gates + i * s.rank
            let cand = top(lg, vocab, s.top)
            let pred = row(prev, prevIds[min(pick, prevIds.count - 1)],
                           s.rank)
            let cond = (0..<s.rank).map { j in pred[j] * gate[j] }
            let scores = cand.map { c in
                zip(row(next, c, s.rank), cond).reduce(Float(0)) { acc, ab in
                    acc + ab.0 * ab.1
                } + lg[c]
            }
            pick = scores.indices.max { a, b in scores[a] < scores[b] } ?? 0
            let total = scores.reduce(Float(0)) { acc, v in
                acc + expf(v - scores[pick])
            }
            if 1 / total >= floor {
                out.append(Int32(cand[pick]))
                prevIds = cand
                i += 1
            } else {
                i = rows
            }
        }
        return out
    }
}
