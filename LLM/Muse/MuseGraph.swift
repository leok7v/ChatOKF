import Foundation
import Metal

enum MuseSlot: Int, GraphSlot {
    case x = 0, normed, contrib, q, k, v, gate, attnOut, ffnGate, ffnUp
    case wide
    static let parts = 2
}

struct MuseRegime {
    let one: Bool
    var all = false
    var thin = false

    var key: Int { (one ? 1 : 0) | (all ? 2 : 0) | (thin ? 4 : 0) }

    static func of(rows: Int, all: Bool) -> MuseRegime {
        MuseRegime(one: rows == 1, all: all,
                   thin: all && rows > MetalEnc.narrowMax
                       && rows <= TensorKernels.narrow)
    }
}

struct MuseParts {
    let model: MuseModel
    let pools: [Int: MetalKVPool]
    let logits: MTLBuffer
    let taps: [Int]
    let feats: MTLBuffer?
}

struct MuseBuilder {
    let p: MuseParts
    let all: Bool
    let thin: Int
    var sheet: Sheet

    static func build(_ parts: MuseParts, _ regime: MuseRegime,
                      _ wires: inout Wires) -> Graph {
        var b = MuseBuilder(
            p: parts, all: regime.all,
            thin: regime.thin ? TensorKernels.narrow : 0,
            sheet: Sheet(rows: regime.one ? .k(1) : .rows(1), w: wires))
        b.chunk()
        wires = b.sheet.w
        return b.sheet.g
    }

    static func norms(_ c: MuseConfig) -> [String] {
        let leaves = ["attn_norm", "post_attention_norm", "ffn_norm",
                      "post_ffw_norm", "attn_q_norm", "attn_k_norm"]
        return ["output_norm.weight"] + (0 ..< c.nLayer).flatMap { il in
            leaves.map { leaf in "blk.\(il).\(leaf).weight" }
        }
    }

    private var cfg: MuseConfig { p.model.cfg }

    private func at(_ slot: MuseSlot, _ width: Int) -> Operand {
        sheet.span(slot.rawValue, width)
    }

    private func norm(_ il: Int, _ leaf: String) -> GGUFTensor {
        p.model.gguf.known(il < cfg.nLayer ? "blk.\(il).\(leaf).weight"
                                           : "output_norm.weight")
    }

    private mutating func product(_ t: GGUFTensor, from x: MuseSlot,
                                  to y: MuseSlot) {
        sheet.g.gemm(sheet.w.weight(t), x: at(x, t.dims[0]),
                     out: at(y, t.dims[1]), n: sheet.rows, thin: thin)
    }

    private mutating func chunk() {
        let c = cfg, rows = sheet.rows
        let x = at(.x, c.nEmbd)
        var last = rows.times(c.nEmbd * 4)
        last.b -= c.nEmbd * 4
        sheet.g.kernel(.rmsnormRowsNoweight, [x],
                       [.k(0), .k(c.nEmbd), .k(0), .f(c.eps)], grid: rows)
        Emit.rmsnormBatch(&sheet.g, &sheet.w, x: x,
                          norm: norm(0, "attn_norm"),
                          y: at(.normed, c.nEmbd), n: c.nEmbd, rows: rows,
                          eps: c.eps)
        for il in 0 ..< c.nLayer {
            sheet.g.mark(MuseSlot.parts * il)
            if let k = p.taps.firstIndex(of: il), let feats = p.feats {
                tap(k, into: feats)
            }
            attention(il)
            residual(after: norm(il, "post_attention_norm"),
                     before: norm(il, "ffn_norm"))
            sheet.g.mark(MuseSlot.parts * il + 1)
            feedForward(il)
            residual(after: norm(il, "post_ffw_norm"),
                     before: norm(il + 1, "attn_norm"))
        }
        sheet.g.mark(MuseSlot.parts * c.nLayer)
        head(Operand(slot: MuseSlot.normed.rawValue, off: last,
                     len: .k(c.nEmbd * 4)),
             out: sheet.w.whole(p.logits), n: .k(1))
        sheet.g.mark(MuseSlot.parts * c.nLayer + 1)
        if all {
            head(at(.normed, c.nEmbd), out: at(.wide, c.nVocab), n: rows,
                 thin: thin)
        }
        sheet.g.mark(MuseSlot.parts * c.nLayer + 2)
    }

    private mutating func tap(_ k: Int, into feats: MTLBuffer) {
        let n = cfg.nEmbd
        let count = sheet.rows.times(n)
        sheet.g.kernel(.q4Mean, [at(.x, n), sheet.w.whole(feats)],
                       [.k(n), .k(1), .k(n * p.taps.count), .k(k * n),
                        count], grid: count)
    }

    private mutating func head(_ x: Operand, out: Operand, n: Val,
                               thin: Int = 0) {
        let c = cfg
        let count = n.times(c.nVocab)
        sheet.g.gemm(sheet.w.weight(p.model.output), x: x, out: out, n: n,
                     thin: thin)
        sheet.g.kernel(.scaleInplace, [out], [count, .f(c.logitScale)],
                       grid: count)
        Emit.softcap(&sheet.g, out, count: count, cap: c.softcap)
    }

    private mutating func residual(after post: GGUFTensor,
                                   before pre: GGUFTensor) {
        let c = cfg
        let contrib = at(.contrib, c.nEmbd)
        Emit.rmsnormRows(&sheet.g, &sheet.w, x: contrib, d: c.nEmbd,
                         rows: sheet.rows, norm: post,
                         eps: MuseConfig.postEps)
        Emit.addRmsnormBatch(&sheet.g, &sheet.w, x: at(.x, c.nEmbd),
                             r: contrib, norm: pre, y: at(.normed, c.nEmbd),
                             n: c.nEmbd, rows: sheet.rows, eps: c.eps)
    }

    private mutating func turned(_ x: Operand, heads: Int) {
        let c = cfg
        sheet.g.kernel(.ropeNorm, [x],
                       [.k(c.headDim), .k(heads), .k(c.rotated),
                        .f(c.ropeBase), .of(GraphVar.base), sheet.rows],
                       grid: sheet.rows.times(heads * c.headDim / 2))
    }

    private mutating func headNorm(_ x: Operand, heads: Int,
                                   _ weight: GGUFTensor) {
        Emit.rmsnormRows(&sheet.g, &sheet.w, x: x, d: cfg.headDim,
                         rows: sheet.rows.times(heads), norm: weight,
                         eps: cfg.eps)
    }

    private mutating func attention(_ il: Int) {
        let c = cfg
        let L = p.model.layers[il]
        let wide = c.nHead * c.headDim
        let q = at(.q, wide), k = at(.k, c.kvDim)
        sheet.g.open()
        product(L.wq, from: .normed, to: .q)
        product(L.wk, from: .normed, to: .k)
        product(L.wv, from: .normed, to: .v)
        product(L.gate, from: .normed, to: .gate)
        sheet.g.shut()
        sheet.g.open()
        headNorm(q, heads: c.nHead, norm(il, "attn_q_norm"))
        headNorm(k, heads: c.nHeadKV, norm(il, "attn_k_norm"))
        sheet.g.shut()
        if c.windowed[il] {
            sheet.g.open()
            turned(q, heads: c.nHead)
            turned(k, heads: c.nHeadKV)
            sheet.g.shut()
        }
        let pool = sheet.w.pool(p.pools[il]!)
        sheet.g.append(pool: pool, k: k, v: at(.v, c.kvDim), kvDim: c.kvDim)
        sheet.g.attend(
            pool: pool,
            AttendShape(headDim: c.headDim, heads: c.nHead,
                        kvHeads: c.nHeadKV,
                        scale: 1 / Float(c.headDim).squareRoot(), gated: 1,
                        window: c.windowed[il] ? c.window : 0),
            q: q, gate: at(.gate, wide), out: at(.attnOut, wide))
        product(L.wo, from: .attnOut, to: .contrib)
    }

    private mutating func feedForward(_ il: Int) {
        let L = p.model.layers[il]
        let count = sheet.rows.times(cfg.nFF)
        sheet.g.open()
        product(L.ffnGate, from: .normed, to: .ffnGate)
        product(L.ffnUp, from: .normed, to: .ffnUp)
        sheet.g.shut()
        sheet.g.kernel(.siluMul, [at(.ffnGate, cfg.nFF), at(.ffnUp, cfg.nFF)],
                       [count], grid: count)
        product(L.ffnDown, from: .ffnGate, to: .contrib)
    }
}
