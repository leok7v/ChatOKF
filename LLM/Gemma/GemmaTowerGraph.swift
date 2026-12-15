import Foundation
import Metal

enum GemmaTowerSlot {
    static let cos = GemmaSlot.count, sin = cos + 1, mask = cos + 2
    static let wide = GemmaSlot.count, glu = wide + 1, attn = wide + 2
    static let count = GemmaSlot.count + 3

    static func table(_ held: [Int: MTLBuffer]) -> [MTLBuffer] {
        (0 ..< count).map { slot in held[slot] ?? held[GemmaSlot.x]! }
    }
}

struct GemmaTower {
    let model: Gemma4Model
    let srqs: [String: SRQ]
    let width: Int
    let activation: GemmaActivation

    func builder(_ wires: Wires) -> GemmaBuilder {
        GemmaBuilder(p: GemmaParts(model: model, pools: [:], srqs: srqs),
                     regime: GemmaRegime(one: false, blocked: false),
                     width: width, activation: activation, w: wires)
    }

    func listed(_ ctx: MetalContext, layers: Int,
                _ layer: (inout GemmaBuilder, Int) -> Void) -> TowerGraph {
        var b = builder(Wires(ctx: ctx, scratch: GemmaTowerSlot.count))
        for il in 0 ..< layers {
            b.g.mark(il)
            layer(&b, il)
        }
        b.g.mark(layers)
        return TowerGraph(ctx, b.g, b.w, width: width)
    }

    static func add(_ b: inout GemmaBuilder, _ y: Int) {
        let n = b.rows.times(b.width)
        b.g.kernel(.addInplace, [b.s(GemmaSlot.x, b.width), b.s(y, b.width)],
                   [n], grid: n)
    }
}

enum GemmaVisionLayer {

    static func add(_ b: inout GemmaBuilder, _ c: Gemma4VisionConfig,
                    _ il: Int) {
        b.batchNorm(named(b, il, "ln1"), from: GemmaSlot.x,
                    to: GemmaSlot.normed)
        attention(&b, c, il)
        residual(&b, named(b, il, "post_attn_norm"))
        b.batchNorm(named(b, il, "ln2"), from: GemmaSlot.x,
                    to: GemmaSlot.normed)
        b.mlp(gate: named(b, il, "ffn_gate"), up: named(b, il, "ffn_up"),
              down: named(b, il, "ffn_down"), nFF: c.ff)
        residual(&b, named(b, il, "post_ffn_norm"))
    }

    private static func named(_ b: GemmaBuilder, _ il: Int,
                              _ tag: String) -> GGUFTensor {
        b.named("v.blk.\(il).\(tag).weight")
    }

    private static func residual(_ b: inout GemmaBuilder,
                                 _ norm: GGUFTensor) {
        b.batchNorm(norm, from: GemmaSlot.contrib, to: GemmaSlot.normed)
        GemmaTower.add(&b, GemmaSlot.normed)
    }

    private static func attention(_ b: inout GemmaBuilder,
                                  _ c: Gemma4VisionConfig, _ il: Int) {
        let hd = c.headDim, heads = c.heads
        precondition(hd <= 256,
                     "gemma_vit_attn: acc[8] caps head dim at 256, got \(hd)")
        let normed = b.s(GemmaSlot.normed, b.width)
        let q = b.s(GemmaSlot.q, heads * hd)
        let k = b.s(GemmaSlot.k, heads * hd)
        let v = b.s(GemmaSlot.v, heads * hd)
        let out = b.s(GemmaSlot.attnOut, heads * hd)
        b.linear(named(b, il, "attn_q"), x: normed, out: GemmaSlot.q)
        b.linear(named(b, il, "attn_k"), x: normed, out: GemmaSlot.k)
        b.linear(named(b, il, "attn_v"), x: normed, out: GemmaSlot.v)
        b.rowNorm(q, d: hd, heads: heads, weight: named(b, il, "attn_q_norm"))
        b.rowNorm(k, d: hd, heads: heads, weight: named(b, il, "attn_k_norm"))
        b.rowNorm(v, d: hd, heads: heads, weight: nil)
        rope(&b, q, hd: hd, heads: heads)
        rope(&b, k, hd: hd, heads: heads)
        b.g.kernel(.gemmaVitAttn, [q, k, v, b.s(GemmaTowerSlot.mask, 1), out],
                   [b.rows, .k(hd), .k(heads)], grid: b.rows.times(heads),
                   tgmem: (hd * 4 + 15) & ~15)
        b.linear(named(b, il, "attn_out"), x: out, out: GemmaSlot.contrib)
    }

    private static func rope(_ b: inout GemmaBuilder, _ x: Operand, hd: Int,
                             heads: Int) {
        b.g.kernel(.gemmaVitRope,
                   [x, b.s(GemmaTowerSlot.cos, hd),
                    b.s(GemmaTowerSlot.sin, hd)],
                   [.k(heads * hd), .k(0), .k(hd), .k(heads), b.rows],
                   grid: b.rows.times(heads * (hd / 2)))
    }
}

struct GemmaAudioLayer {
    let c: Gemma4AudioConfig
    let keyScale: Float
    let relKey: [MTLBuffer]
    let qScale: [MTLBuffer]
    let dwWeight: [MTLBuffer]

    func add(_ b: inout GemmaBuilder, _ il: Int) {
        feedForward(&b, il, "ffw1")
        pre(&b, il, "norm_pre_attn")
        attention(&b, il)
        post(&b, il, "norm_post_attn", GemmaTowerSlot.attn)
        GemmaTower.add(&b, GemmaTowerSlot.attn)
        lightConv(&b, il)
        feedForward(&b, il, "ffw2")
        post(&b, il, "norm_out", GemmaSlot.x)
    }

    private func named(_ b: GemmaBuilder, _ il: Int,
                       _ tag: String) -> GGUFTensor {
        b.named("a.blk.\(il).\(tag).weight")
    }

    private func norm(_ b: GemmaBuilder, _ il: Int,
                      _ tag: String) -> GGUFTensor {
        let t = named(b, il, tag)
        precondition(t.type == .f32,
                     "audio norm \(t.name) is \(t.type), expected f32")
        return t
    }

    private func pre(_ b: inout GemmaBuilder, _ il: Int, _ tag: String) {
        Emit.rmsnormBatch(&b.g, &b.w, x: b.s(GemmaSlot.x, c.embd),
                          norm: norm(b, il, tag),
                          y: b.s(GemmaSlot.normed, c.embd), n: c.embd,
                          rows: b.rows, eps: c.eps)
    }

    private func post(_ b: inout GemmaBuilder, _ il: Int, _ tag: String,
                      _ slot: Int) {
        Emit.rmsnormRows(&b.g, &b.w, x: b.s(slot, c.embd), d: c.embd,
                         rows: b.rows, norm: norm(b, il, tag), eps: c.eps)
    }

    private func activate(_ b: inout GemmaBuilder, _ slot: Int, _ width: Int) {
        let n = b.rows.times(width)
        b.g.kernel(b.activation == .geluTanh ? .geluTanh : .siluInplace,
                   [b.s(slot, width)], [n], grid: n)
    }

    private func feedForward(_ b: inout GemmaBuilder, _ il: Int,
                             _ tag: String) {
        let n = b.rows.times(c.embd)
        pre(&b, il, "\(tag)_norm")
        b.linear(named(b, il, "\(tag)_up"), x: b.s(GemmaSlot.normed, c.embd),
                 out: GemmaSlot.ffnGate)
        activate(&b, GemmaSlot.ffnGate, c.ff)
        b.linear(named(b, il, "\(tag)_down"), x: b.s(GemmaSlot.ffnGate, c.ff),
                 out: GemmaSlot.contrib)
        post(&b, il, "\(tag)_post_norm", GemmaSlot.contrib)
        b.g.kernel(.fmaInplace,
                   [b.s(GemmaSlot.x, c.embd), b.s(GemmaSlot.contrib, c.embd)],
                   [n, .f(c.residualWeight)], grid: n)
    }

    private func attention(_ b: inout GemmaBuilder, _ il: Int) {
        precondition(c.context <= 32,
                     "gemma_audio_attn stages one window's scores in a "
                     + "32-slot thread array")
        let e = c.embd, n = b.rows.times(e)
        let normed = b.s(GemmaSlot.normed, e), q = b.s(GemmaSlot.q, e)
        let k = b.s(GemmaSlot.k, e), out = b.s(GemmaSlot.attnOut, e)
        b.linear(named(b, il, "attn_q"), x: normed, out: GemmaSlot.q)
        b.linear(named(b, il, "attn_k"), x: normed, out: GemmaSlot.k)
        b.linear(named(b, il, "attn_v"), x: normed, out: GemmaSlot.v)
        b.g.kernel(.scaleHeadDims, [q, b.w.whole(qScale[il])],
                   [b.rows, .k(e), .k(c.headDim)], grid: n)
        b.g.kernel(.scaleInplace, [k], [n, .f(keyScale)], grid: n)
        b.g.kernel(.gemmaAudioAttn,
                   [q, k, b.s(GemmaSlot.v, e), b.w.whole(relKey[il]), out],
                   [b.rows, .k(e), .k(c.heads), .k(c.headDim), .k(c.chunk),
                    .k(c.context), .k(c.pastHorizon), .f(c.logitCap)],
                   grid: b.rows.times(c.heads))
        b.linear(named(b, il, "attn_out"), x: out, out: GemmaTowerSlot.attn)
    }

    private func lightConv(_ b: inout GemmaBuilder, _ il: Int) {
        let e = c.embd, n = b.rows.times(e)
        let glu = b.s(GemmaTowerSlot.glu, e)
        let conv = b.s(GemmaSlot.contrib, e)
        pre(&b, il, "lconv_norm")
        b.linear(named(b, il, "lconv_start"), x: b.s(GemmaSlot.normed, e),
                 out: GemmaTowerSlot.wide)
        b.g.kernel(.gluRows, [b.s(GemmaTowerSlot.wide, 2 * e), glu],
                   [b.rows, .k(e)], grid: n)
        b.g.kernel(.depthwiseCausal, [glu, b.w.whole(dwWeight[il]), conv],
                   [b.rows, .k(e), .k(c.convKernel)], grid: n)
        post(&b, il, "lconv_conv_norm", GemmaSlot.contrib)
        activate(&b, GemmaSlot.contrib, e)
        b.linear(named(b, il, "lconv_end"), x: conv, out: GemmaSlot.attnOut)
        GemmaTower.add(&b, GemmaSlot.attnOut)
    }
}
