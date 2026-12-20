import Foundation

package struct InklingConfig: Sendable {
    package let nLayer: Int
    package let nEmbd: Int
    package let nHead: Int
    package let nHeadKV: Int
    package let headDim: Int
    package let nExpert: Int
    package let nExpertUsed: Int
    package let nFFExp: Int
    package let loopStart: Int
    package let loopEnd: Int
    package let loopCount: Int
    package let gateRank: Int
    package let block: Int
    package let taps: Int
    package let window: Int
    package let nRel: Int
    package let relExtent: Int
    package let full: [Bool]
    package let eps: Float
    package let qkClip: Float
    package let relClip: Float
    package let logFloor: Float
    package let logAlpha: Float
    package let expertScale: Float
    package let situBeta: Float
    package let situLinear: Float
    package let softcap: Float
    package let nVocab: Int
    package let nVocabPadded: Int

    package var core: Int { loopEnd - loopStart }
    package var slots: Int { nLayer + (loopCount - 1) * core }
    package var kvDim: Int { nHeadKV * headDim }

    var banked: Int {
        (loopStart..<loopEnd).filter { layer in layer % block == 0 }.count - 1
    }

    func extent(_ layer: Int) -> Int { full[layer] ? relExtent : window }

    func slot(pass: Int, layer: Int) -> Int {
        pass == 0 ? layer : nLayer + (pass - 1) * core + (layer - loopStart)
    }

    func visit(_ v: Int) -> (pass: Int, layer: Int) {
        let looped = loopCount * core
        var out = (pass: 0, layer: v)
        if v >= loopStart + looped {
            out = (0, v - looped + core)
        } else if v >= loopStart {
            out = ((v - loopStart) / core, loopStart + (v - loopStart) % core)
        }
        return out
    }

    func source(of target: Int) -> Int {
        precondition(target > 0 && target <= slots,
                     "tap \(target) has no layer output before it")
        var out = -1
        if target < slots {
            let at = visit(target), before = visit(target - 1)
            let prelude = at.pass > 0 && at.layer == loopStart
            out = prelude ? loopStart - 1
                          : slot(pass: before.pass, layer: before.layer)
        }
        return out
    }
}

final class InklingModel {

    struct Layer {
        let full: Bool
        let wq: GGUFTensor
        let wk: GGUFTensor
        let wv: GGUFTensor
        let wo: GGUFTensor
        let gate: GGUFTensor
        let rel: GGUFTensor
        let sink: GGUFTensor
        let qClip: [Float]
        let relBias: [Float]
        let relClip: [Float]
        let kConv: [Float]
        let vConv: [Float]
        let postConv: [Float]
        let ffnPostConv: [Float]
        let norms: [[Float]]
        let kTaps: GGUFTensor?
        let vTaps: GGUFTensor?
        let queries: [[Float]]
        let ffnQuery: [Float]
        let ffnNorm: [Float]
        let router: GGUFTensor
        let routerBias: [Float]?
        let gateUp: GGUFTensor
        let down: GGUFTensor
        let gateUpScale: [Float]?
        let downScale: [Float]?
    }

    struct Loop {
        let messages: [[Float]]
        let down: [GGUFTensor]
        let gain: [GGUFTensor]
        let forget: [GGUFTensor]
    }

    static let architecture = "inkling2_loop"
    static let controls = ["q", "k", "v", "ffn"]

    let gguf: GGUF
    let cfg: InklingConfig
    let layers: [Layer]
    let loops: [Loop]
    let embed: GGUFTensor
    let embedNorm: [Float]
    let output: GGUFTensor
    let outputNorm: [Float]
    let outputQuery: [Float]

    init(path: String) throws {
        let g = try GGUF(path: path)
        gguf = g
        let c = try InklingModel.config(g)
        cfg = c
        embed = try g.tensor("token_embd.weight")
        embedNorm = InklingModel.floats(
            try g.tensor("token_embd_norm.weight"))
        output = try g.tensor("output.weight")
        outputNorm = InklingModel.floats(
            try g.typed(g.tensor("output_norm.weight"), [.f32]))
        outputQuery = InklingModel.floats(
            try g.typed(g.tensor("output_res_query.weight"), [.f32]))
        layers = try (0..<c.nLayer).map { i in
            try InklingModel.layer(g, c, i)
        }
        loops = try (c.loopStart..<c.loopEnd).map { i in
            try InklingModel.loop(g, c, i)
        }
    }

    private static func first(_ g: GGUF, _ key: String) -> Int? {
        g.int(key) ?? g.ints(key)?.first
    }

    static func config(_ g: GGUF) throws -> InklingConfig {
        let a = architecture + "."
        func need(_ key: String) throws -> Int {
            try HeaderKey.found(first(g, a + key), a + key, g)
        }
        func real(_ key: String) throws -> Float {
            try HeaderKey.real(g, a + key)
        }
        let pattern = g.ints(a + "attention.sliding_window_pattern") ?? []
        let layers = try need("block_count")
        if pattern.count != layers {
            throw GGUFErr.parse("the window pattern has \(pattern.count) "
                                + "entries for \(layers) layers")
        }
        let taps = try need("shortconv.l_cache")
        if taps < 2 {
            throw GGUFErr.parse("the convolution keeps \(taps) taps, and "
                                + "the engine needs 2 or more")
        }
        return InklingConfig(
            nLayer: layers,
            nEmbd: try need("embedding_length"),
            nHead: try need("attention.head_count"),
            nHeadKV: try need("attention.head_count_kv"),
            headDim: try need("attention.key_length"),
            nExpert: try need("expert_count"),
            nExpertUsed: try need("expert_used_count"),
            nFFExp: try need("expert_feed_forward_length"),
            loopStart: try need("loop.start"),
            loopEnd: try need("loop.end"),
            loopCount: try need("loop.count"),
            gateRank: try need("loop.gate_rank"),
            block: try need("attn_res.block_size"),
            taps: taps,
            window: try need("attention.sliding_window"),
            nRel: try need("attention.relative_length"),
            relExtent: try need("attention.relative_extent"),
            full: pattern.map { windowed in windowed == 0 },
            eps: try real("attention.layer_norm_rms_epsilon"),
            qkClip: try real("attention.qk_clip"),
            relClip: try real("attention.relative_clip"),
            logFloor: Float(try need("attention.log_scale_floor")),
            logAlpha: try real("attention.log_scale_alpha"),
            expertScale: Float(g.double(a + "expert_weights_scale") ?? 1),
            situBeta: try real("activation.situ_beta"),
            situLinear: try real("activation.situ_linear_beta"),
            softcap: Float(g.double(a + "final_logit_softcapping") ?? 0),
            nVocab: try need("vocab_size_unpadded"),
            nVocabPadded: try need("vocab_size"))
    }

    static func floats(_ t: GGUFTensor) -> [Float] {
        let width = t.dims[0]
        let rows = t.count / width
        var out = [Float](repeating: 0, count: t.count)
        out.withUnsafeMutableBufferPointer { b in
            for r in 0..<rows {
                GQ.gather(t, row: r, from: 0, count: width,
                          into: b.baseAddress! + r * width)
            }
        }
        return out
    }

    private static func columns(_ t: GGUFTensor) -> [[Float]] {
        let flat = floats(t)
        let width = t.dims[0]
        return (0..<(flat.count / width)).map { c in
            Array(flat[(c * width)..<((c + 1) * width)])
        }
    }

    private static func layer(_ g: GGUF, _ c: InklingConfig,
                              _ i: Int) throws -> Layer {
        func t(_ name: String) throws -> GGUFTensor {
            try g.tensor("blk.\(i).\(name).weight")
        }
        func flat(_ t: GGUFTensor) throws -> [Float] {
            floats(try g.typed(t, [.f32]))
        }
        func f(_ name: String) throws -> [Float] { try flat(t(name)) }
        func scale(_ name: String) throws -> [Float]? {
            try g.maybe("blk.\(i).\(name).scale").map(flat)
        }
        func dense(_ name: String) throws -> GGUFTensor {
            try g.typed(t(name), [.f32, .bf16])
        }
        let full = c.full[i]
        let norms = try full
            ? [f("attn_q_inp_norm"), f("attn_k_inp_norm"),
               f("attn_v_inp_norm")]
            : [f("attn_norm")]
        let query = try g.maybe("blk.\(i).attn_res_query.weight").map { q in
            try g.typed(q, [.f32])
        }
        let rise = try scale("ffn_gate_up_exps")
        let fall = try rise == nil ? scale("ffn_down_exps")
            : flat(g.tensor("blk.\(i).ffn_down_exps.scale"))
        return try Layer(
            full: full, wq: t("attn_q"), wk: t("attn_k"), wv: t("attn_v"),
            wo: t("attn_output"), gate: t("attn_gate"), rel: t("attn_rel"),
            sink: dense("attn_sink_proj"), qClip: f("attn_q_clip"),
            relBias: f("attn_rel_bias"), relClip: f("attn_rel_clip"),
            kConv: f("attn_k_conv"), vConv: f("attn_v_conv"),
            postConv: f("attn_post_conv"), ffnPostConv: f("ffn_post_conv"),
            norms: norms,
            kTaps: full ? dense("attn_k_conv_proj") : nil,
            vTaps: full ? dense("attn_v_conv_proj") : nil,
            queries: query.map { q in columns(q) } ?? [],
            ffnQuery: f("ffn_res_query"), ffnNorm: f("ffn_norm"),
            router: dense("ffn_gate_inp"),
            routerBias: g.maybe("blk.\(i).exp_probs_b.bias").map(flat),
            gateUp: t("ffn_gate_up_exps"), down: t("ffn_down_exps"),
            gateUpScale: rise, downScale: fall)
    }

    private static func loop(_ g: GGUF, _ c: InklingConfig,
                             _ i: Int) throws -> Loop {
        func t(_ name: String) throws -> GGUFTensor {
            try g.typed(g.tensor("blk.\(i).loop_\(name).weight"), [.f32])
        }
        return try Loop(
            messages: columns(t("msg_query")),
            down: controls.map { k in try t(k + "_ctrl_down") },
            gain: controls.map { k in try t(k + "_ctrl_gain") },
            forget: controls.map { k in try t(k + "_ctrl_forget") })
    }
}
