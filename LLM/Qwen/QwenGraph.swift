import Foundation
import Metal

enum QwenSlot {
    static let x = 0, normed = 1, contrib = 2, qkv = 3, z = 4
    static let betaPre = 5, alphaPre = 6, beta = 7, g = 8, convOut = 9
    static let o = 10, qFull = 11, q = 12, gate = 13, k1 = 14, v1 = 15
    static let attnOut = 16, ffnGate = 17, ffnUp = 18, rot = 19, oRot = 20
    static let pos3 = 21, logits = 22, ids = 23, wide = 24, pick = 25
    static let count = 26
}

struct QwenRegime {
    let one: Bool
    let picture: Bool
    let ringed: Bool
    let head: Bool
    var all = false
    var embed = false

    static let keys = 64

    init(one: Bool, picture: Bool, ringed: Bool, head: Bool,
         all: Bool = false, embed: Bool = false) {
        self.one = one
        self.picture = picture
        self.ringed = ringed
        self.head = head
        self.all = all
        self.embed = embed
    }

    init(key: Int) {
        self.init(one: key & 1 != 0, picture: key & 2 != 0,
                  ringed: key & 4 != 0, head: key & 8 != 0,
                  all: key & 16 != 0, embed: key & 32 != 0)
    }

    var key: Int {
        (one ? 1 : 0) | (picture ? 2 : 0) | (ringed ? 4 : 0) | (head ? 8 : 0)
            | (all ? 16 : 0) | (embed ? 32 : 0)
    }
}

struct QwenParts {
    let model: QwenModel
    let fold: FoldBuffers?
    let conv: [Int: MTLBuffer]
    let rec: [Int: MTLBuffer]
    let pools: [Int: MetalKVPool]
    let sums: [String: MTLBuffer]
    let outers: [String: MTLBuffer]
    var ffn = Skips.runs("ffn")
}

struct QwenFed {
    let slot: Int
    let rotated: Bool
}

struct QwenBuilder {
    let p: QwenParts
    let regime: QwenRegime
    var g = Graph()
    var w: Wires

    private var cfg: QwenConfig { p.model.cfg }
    private var rows: Val { regime.one ? .k(1) : .rows(1) }
    private var ring: RingVals { regime.ringed ? .live : .inPlace }

    static func build(_ parts: QwenParts, _ regime: QwenRegime,
                      _ wires: inout Wires) -> Graph {
        var b = QwenBuilder(p: parts, regime: regime, w: wires)
        b.chunk()
        wires = b.w
        return b.g
    }

    private func width(_ slot: Int) -> Int {
        let c = cfg
        let heads = c.headDim * c.nHead, kv = c.headDim * c.nHeadKV
        let wide: [Int] = [
            c.nEmbd, c.nEmbd, c.nEmbd, c.convDim, c.valueDim, c.nVHead,
            c.nVHead, c.nVHead, c.nVHead, c.convDim, c.valueDim, 2 * heads,
            heads, heads, kv, kv, heads, c.nFF, c.nFF, c.nEmbd,
            max(c.valueDim, 1), 3, c.nVocab,
        ]
        return wide[slot]
    }

    private func s(_ slot: Int) -> Operand {
        Operand(slot: slot, len: rows.times(width(slot) * 4))
    }

    mutating func rotated(_ t: GGUFTensor, x: Operand, into out: Int,
                          count: Val) -> Operand {
        var fed = x
        if let fb = p.fold, let turn = fb.fold.transform(t) {
            var src = x
            if let grouping = turn.grouping {
                Emit.hadamardGroup(&g, x: x, out: s(out), rows: count,
                                   grouping)
                src = s(out)
            }
            Emit.hadamard(&g, &w, x: src, out: s(out),
                          signs: fb.signs[t.dims[0]]!, K: t.dims[0],
                          rows: count, block: turn.block, inverse: false)
            fed = s(out)
        }
        return fed
    }

    private func fusedSigns(_ t: GGUFTensor, add: Bool) -> MTLBuffer? {
        var out: MTLBuffer? = nil
        if let fb = p.fold, let turn = fb.fold.transform(t),
           turn.grouping == nil,
           MetalEnc.fusesHadamard(block: turn.block, K: t.dims[0]),
           Skips.runs("norm"), !add || Skips.runs("glue") {
            out = fb.signs[t.dims[0]]
        }
        return out
    }

    private mutating func normInto(r: Int?, norm: GGUFTensor,
                                   for t: GGUFTensor) -> QwenFed {
        let c = cfg
        let x = s(QwenSlot.x), y = s(QwenSlot.normed)
        var fed = QwenFed(slot: QwenSlot.normed, rotated: false)
        if let signs = fusedSigns(t, add: r != nil) {
            Emit.rmsnormHadamard(&g, &w, x: x, r: r.map { slot in s(slot) },
                                 norm: norm, y: y, rot: s(QwenSlot.rot),
                                 signs: signs, n: t.dims[0], rows: rows,
                                 eps: c.eps)
            fed = QwenFed(slot: QwenSlot.rot, rotated: true)
        } else if let r {
            addNorm(x: x, r: s(r), y: y, norm: norm)
        } else if Skips.runs("norm") {
            Emit.rmsnormBatch(&g, &w, x: x, norm: norm, y: y, n: c.nEmbd,
                              rows: rows, eps: c.eps)
        }
        return fed
    }

    private mutating func addNorm(x: Operand, r: Operand, y: Operand,
                                  norm: GGUFTensor) {
        let c = cfg
        let normed = Skips.runs("norm")
        let glued = Skips.runs("glue")
        if normed && glued {
            Emit.addRmsnormBatch(&g, &w, x: x, r: r, norm: norm, y: y,
                                 n: c.nEmbd, rows: rows, eps: c.eps)
        } else {
            if glued {
                g.kernel(.addInplace, [x, r], [rows.times(c.nEmbd)],
                         grid: rows.times(c.nEmbd))
            }
            if normed {
                Emit.rmsnormBatch(&g, &w, x: x, norm: norm, y: y,
                                  n: c.nEmbd, rows: rows, eps: c.eps)
            }
        }
    }

    private mutating func input(_ fed: QwenFed, _ t: GGUFTensor,
                                into out: Int) -> Operand {
        fed.rotated ? s(fed.slot)
                    : rotated(t, x: s(fed.slot), into: out, count: rows)
    }

    private func firstRotated(_ il: Int) -> GGUFTensor {
        var out = p.model.output
        if il < cfg.nLayer {
            let L = p.model.layers[il]
            out = L.recurrent ? L.wqkv! : L.wq!
        }
        return out
    }

    private func nextNorm(_ il: Int) -> GGUFTensor {
        il + 1 < cfg.nLayer ? p.model.layers[il + 1].attnNorm
                            : p.model.outputNorm
    }

    private mutating func tally(_ il: Int, _ site: String, _ src: Int,
                                _ n: Int) {
        let key = "l\(il).\(site)"
        if regime.one, let dst = p.sums[key] {
            g.kernel(.accumSq, [w.whole(dst), s(src)], [.k(n)], grid: .k(n))
        }
        if regime.one, let h = p.outers[key] {
            g.outer(h: w.whole(h), src: s(src), n: n)
        }
    }

    private mutating func chunk() {
        let c = cfg
        let first = c.nLayer > 0 ? p.model.layers[0].attnNorm
                                 : p.model.outputNorm
        if regime.embed { embedded() }
        var fed = normInto(r: nil, norm: first, for: firstRotated(0))
        for il in 0 ..< c.nLayer {
            g.mark(il)
            fed = layer(il, fed)
        }
        g.mark(c.nLayer)
        if regime.head && regime.all {
            heads(fed)
        } else if regime.head {
            head(fed)
        }
    }

    private mutating func embedded() {
        let c = cfg
        let x = s(QwenSlot.x)
        g.embed(w.weight(p.model.tokEmbd),
                ids: Operand(slot: QwenSlot.ids, len: rows.times(4)), out: x,
                width: c.nEmbd)
        if let fb = p.fold,
           let turn = fb.fold.inverseTransform(p.model.tokEmbd) {
            Emit.hadamard(&g, &w, x: x, out: x, signs: fb.signs[c.nEmbd]!,
                          K: c.nEmbd, rows: rows, block: turn.block,
                          inverse: true)
        }
    }

    private mutating func heads(_ fed: QwenFed) {
        let c = cfg
        let x = input(fed, p.model.output, into: QwenSlot.rot)
        let wide = Operand(slot: QwenSlot.wide, len: rows.times(c.nVocab * 4))
        g.gemm(w.weight(p.model.output), x: x, out: wide, n: rows)
        g.kernel(.argmaxRows,
                 [wide, Operand(slot: QwenSlot.pick, len: rows.times(4))],
                 [.k(c.nVocab)], grid: rows)
    }

    private mutating func head(_ fed: QwenFed) {
        let c = cfg
        let last = Val(b: -c.nEmbd * 4, a: c.nEmbd * 4, v: GraphVar.rows)
        var x = Operand(slot: fed.rotated ? QwenSlot.rot : QwenSlot.normed,
                        off: last, len: .k(c.nEmbd * 4))
        if !fed.rotated {
            x = rotated(p.model.output, x: x, into: QwenSlot.rot,
                        count: .k(1))
        }
        g.gemm(w.weight(p.model.output), x: x,
               out: Operand(slot: QwenSlot.logits, len: .k(c.nVocab * 4)),
               n: .k(1))
    }

    private mutating func layer(_ il: Int, _ fed: QwenFed) -> QwenFed {
        let c = cfg
        let L = p.model.layers[il]
        tally(il, "in", QwenSlot.normed, c.nEmbd)
        if L.recurrent {
            recurrent(L, il, fed)
        } else {
            attention(L, il, fed)
        }
        let mid = normInto(r: QwenSlot.contrib, norm: L.attnPostNorm,
                           for: L.ffnGate)
        tally(il, "post", QwenSlot.normed, c.nEmbd)
        if p.ffn {
            feedForward(L, il, mid)
        } else {
            Emit.zeroed(&g, s(QwenSlot.contrib), count: rows.times(c.nEmbd))
        }
        return normInto(r: QwenSlot.contrib, norm: nextNorm(il),
                        for: firstRotated(il + 1))
    }

    private mutating func feedForward(_ L: QwenLayer, _ il: Int,
                                      _ mid: QwenFed) {
        let c = cfg
        let x = input(mid, L.ffnGate, into: QwenSlot.rot)
        let gate = s(QwenSlot.ffnGate), up = s(QwenSlot.ffnUp)
        g.open()
        g.gemm(w.weight(L.ffnGate), x: x, out: gate, n: rows)
        g.gemm(w.weight(L.ffnUp), x: x, out: up, n: rows)
        g.shut()
        if Skips.runs("glue") {
            g.kernel(.siluMul, [gate, up], [rows.times(c.nFF)],
                     grid: rows.times(c.nFF))
        }
        tally(il, "ffn_down", QwenSlot.ffnGate, c.nFF)
        _ = rotated(L.ffnDown, x: gate, into: QwenSlot.ffnGate, count: rows)
        g.gemm(w.weight(L.ffnDown), x: gate, out: s(QwenSlot.contrib),
               n: rows)
    }

    private mutating func recurrent(_ L: QwenLayer, _ il: Int,
                                    _ fed: QwenFed) {
        let x = Skips.runs("proj") ? input(fed, L.wqkv!, into: QwenSlot.rot)
                                   : s(QwenSlot.rot)
        let spans = RecurrentSpans(
            x: x, gated: s(QwenSlot.normed), qkv: s(QwenSlot.qkv),
            z: s(QwenSlot.z), betaPre: s(QwenSlot.betaPre),
            alphaPre: s(QwenSlot.alphaPre), beta: s(QwenSlot.beta),
            g: s(QwenSlot.g), convOut: s(QwenSlot.convOut),
            o: s(QwenSlot.o), conv: w.whole(p.conv[il]!),
            rec: w.whole(p.rec[il]!))
        Emit.recurrent(
            &g, &w, RecurrentWeights(
                qkv: L.wqkv!, z: L.wqkvGate!, beta: L.ssmBeta!,
                alpha: L.ssmAlpha!, dt: L.ssmDt!, a: L.ssmA!,
                conv: L.ssmConv1d!, norm: L.ssmNorm!),
            cfg.recurrent, spans, rows: rows, one: regime.one, ring: ring)
        tally(il, "ssm_out", QwenSlot.o, cfg.valueDim)
        let turned = rotated(L.ssmOut!, x: s(QwenSlot.o), into: QwenSlot.oRot,
                             count: rows)
        g.gemm(w.weight(L.ssmOut!), x: turned, out: s(QwenSlot.contrib),
               n: rows)
    }

    private mutating func attention(_ L: QwenLayer, _ il: Int,
                                    _ fed: QwenFed) {
        let c = cfg
        let x = input(fed, L.wq!, into: QwenSlot.rot)
        let q = s(QwenSlot.q), k = s(QwenSlot.k1), v = s(QwenSlot.v1)
        g.open()
        g.gemm(w.weight(L.wq!), x: x,
               out: c.dense ? q : s(QwenSlot.qFull), n: rows)
        g.gemm(w.weight(L.wk!), x: x, out: k, n: rows)
        g.gemm(w.weight(L.wv!), x: x, out: v, n: rows)
        g.shut()
        if !c.dense { split() }
        if Skips.runs("norm") {
            g.open()
            Emit.rmsnormRows(&g, &w, x: q, d: c.headDim,
                             rows: rows.times(c.nHead), norm: L.qNorm!,
                             eps: c.eps)
            Emit.rmsnormRows(&g, &w, x: k, d: c.headDim,
                             rows: rows.times(c.nHeadKV), norm: L.kNorm!,
                             eps: c.eps)
            g.shut()
        }
        g.open()
        rope(q, heads: c.nHead)
        rope(k, heads: c.nHeadKV)
        g.shut()
        let pool = w.pool(p.pools[il]!)
        g.append(pool: pool, k: k, v: v, kvDim: c.headDim * c.nHeadKV)
        let out = s(QwenSlot.attnOut)
        g.attend(pool: pool, c.attend, q: q, gate: s(QwenSlot.gate),
                 out: out)
        tally(il, "attn_out", QwenSlot.attnOut, c.headDim * c.nHead)
        _ = rotated(L.wo!, x: out, into: QwenSlot.attnOut, count: rows)
        g.gemm(w.weight(L.wo!), x: out, out: s(QwenSlot.contrib), n: rows)
    }

    private mutating func split() {
        let c = cfg
        let bound = [s(QwenSlot.qFull), s(QwenSlot.q), s(QwenSlot.gate)]
        let shape: [Val] = [.k(c.headDim), .k(c.nHead)]
        if regime.one {
            g.kernel(.splitQGate, bound, shape,
                     grid: .k(c.headDim * c.nHead))
        } else {
            g.kernel(.splitQGateBatch, bound, shape + [rows],
                     grid: rows.times(c.headDim * c.nHead))
        }
    }

    private mutating func rope(_ x: Operand, heads: Int) {
        let c = cfg
        Emit.rope(&g, x: x, pos3: regime.picture ? s(QwenSlot.pos3) : nil,
                  one: regime.one, rows: rows, headDim: c.headDim,
                  heads: heads, nRot: c.nRot, base: c.ropeBase)
    }
}
