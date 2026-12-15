import Foundation

public struct InklingConfig: Sendable {
    public let nLayer: Int
    public let nEmbd: Int
    public let nHead: Int
    public let nHeadKV: Int
    public let headDim: Int
    public let nExpert: Int
    public let nExpertUsed: Int
    public let nFFExp: Int
    public let loopStart: Int
    public let loopEnd: Int
    public let loopCount: Int
    public let gateRank: Int
    public let block: Int
    public let taps: Int
    public let window: Int
    public let nRel: Int
    public let relExtent: Int
    public let full: [Bool]
    public let eps: Float
    public let qkClip: Float
    public let relClip: Float
    public let logFloor: Float
    public let logAlpha: Float
    public let expertScale: Float
    public let situBeta: Float
    public let situLinear: Float
    public let softcap: Float
    public let nVocab: Int
    public let nVocabPadded: Int

    public var core: Int { loopEnd - loopStart }
    public var slots: Int { nLayer + (loopCount - 1) * core }
    public var kvDim: Int { nHeadKV * headDim }

    var banked: Int {
        (loopStart..<loopEnd).filter { layer in layer % block == 0 }.count - 1
    }

    func extent(_ layer: Int) -> Int { full[layer] ? relExtent : window }

    func slot(pass: Int, layer: Int) -> Int {
        pass == 0 ? layer : nLayer + (pass - 1) * core + (layer - loopStart)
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
        outputNorm = InklingModel.floats(try g.tensor("output_norm.weight"))
        outputQuery = InklingModel.floats(
            try g.tensor("output_res_query.weight"))
        layers = try (0..<c.nLayer).map { i in
            try InklingModel.layer(g, c, i)
        }
        loops = try (c.loopStart..<c.loopEnd).map { i in
            try InklingModel.loop(g, c, i)
        }
    }

    public static func isInkling(path: String) -> Bool {
        var out = false
        if let g = try? GGUF(path: path) {
            out = g.string("general.architecture") == architecture
        }
        return out
    }

    private static func first(_ g: GGUF, _ key: String) -> Int? {
        g.int(key) ?? g.ints(key)?.first
    }

    static func config(_ g: GGUF) throws -> InklingConfig {
        let a = architecture + "."
        func need(_ key: String) throws -> Int {
            let v = first(g, a + key)
            if v == nil { throw GGUFErr.parse("missing \(a + key)") }
            return v!
        }
        func real(_ key: String) throws -> Float {
            let v = g.double(a + key)
            if v == nil { throw GGUFErr.parse("missing \(a + key)") }
            return Float(v!)
        }
        let pattern = g.ints(a + "attention.sliding_window_pattern") ?? []
        let layers = try need("block_count")
        if pattern.count != layers {
            throw GGUFErr.parse("the window pattern has \(pattern.count) "
                                + "entries for \(layers) layers")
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
            taps: try need("shortconv.l_cache"),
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
        func f(_ name: String) throws -> [Float] { floats(try t(name)) }
        func scale(_ name: String) -> [Float]? {
            g.maybe("blk.\(i).\(name).scale").map { s in floats(s) }
        }
        let full = c.full[i]
        let norms = try full
            ? [f("attn_q_inp_norm"), f("attn_k_inp_norm"),
               f("attn_v_inp_norm")]
            : [f("attn_norm")]
        let query = g.maybe("blk.\(i).attn_res_query.weight")
        let rise = scale("ffn_gate_up_exps")
        let fall = try rise == nil ? scale("ffn_down_exps")
            : floats(g.tensor("blk.\(i).ffn_down_exps.scale"))
        return try Layer(
            full: full, wq: t("attn_q"), wk: t("attn_k"), wv: t("attn_v"),
            wo: t("attn_output"), gate: t("attn_gate"), rel: t("attn_rel"),
            sink: t("attn_sink_proj"), qClip: f("attn_q_clip"),
            relBias: f("attn_rel_bias"), relClip: f("attn_rel_clip"),
            kConv: f("attn_k_conv"), vConv: f("attn_v_conv"),
            postConv: f("attn_post_conv"), ffnPostConv: f("ffn_post_conv"),
            norms: norms,
            kTaps: full ? t("attn_k_conv_proj") : nil,
            vTaps: full ? t("attn_v_conv_proj") : nil,
            queries: query.map { q in columns(q) } ?? [],
            ffnQuery: f("ffn_res_query"), ffnNorm: f("ffn_norm"),
            router: t("ffn_gate_inp"),
            routerBias: g.maybe("blk.\(i).exp_probs_b.bias").map { b in
                floats(b)
            },
            gateUp: t("ffn_gate_up_exps"), down: t("ffn_down_exps"),
            gateUpScale: rise, downScale: fall)
    }

    private static func loop(_ g: GGUF, _ c: InklingConfig,
                             _ i: Int) throws -> Loop {
        func t(_ name: String) throws -> GGUFTensor {
            try g.tensor("blk.\(i).loop_\(name).weight")
        }
        return try Loop(
            messages: columns(t("msg_query")),
            down: controls.map { k in try t(k + "_ctrl_down") },
            gain: controls.map { k in try t(k + "_ctrl_gain") },
            forget: controls.map { k in try t(k + "_ctrl_forget") })
    }

    static func expert(_ t: GGUFTensor, _ e: Int) -> GGUFTensor {
        let rows = t.dims[1]
        let bytes = rows * GGUF.rowByteCount(t.type, t.dims[0])
        return GGUFTensor(name: t.name, dims: [t.dims[0], rows],
                          type: t.type, base: t.base + e * bytes,
                          byteCount: bytes)
    }
}
