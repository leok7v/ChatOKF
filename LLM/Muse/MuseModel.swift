import Foundation

package struct MuseConfig: Sendable {
    package let nLayer: Int
    package let nEmbd: Int
    package let nFF: Int
    package let nHead: Int
    package let nHeadKV: Int
    package let headDim: Int
    package let nVocab: Int
    package let context: Int
    package let window: Int
    package let windowed: [Bool]
    package let rotated: Int
    package let ropeBase: Float
    package let eps: Float
    package let softcap: Float
    package let logitScale: Float

    static let postEps: Float = 1e-8

    package var kvDim: Int { nHeadKV * headDim }

    func first(key position: Int, layer: Int) -> Int {
        windowed[layer] ? max(0, position - window + 1) : 0
    }

    func row(of position: Int, layer: Int) -> Int {
        windowed[layer] ? position % window : position
    }
}

final class MuseModel {

    struct Layer {
        let attnNorm: [Float]
        let postAttnNorm: [Float]
        let ffnNorm: [Float]
        let postFfnNorm: [Float]
        let qNorm: [Float]
        let kNorm: [Float]
        let wq: GGUFTensor
        let wk: GGUFTensor
        let wv: GGUFTensor
        let gate: GGUFTensor
        let wo: GGUFTensor
        let ffnGate: GGUFTensor
        let ffnUp: GGUFTensor
        let ffnDown: GGUFTensor
    }

    static let architecture = "muse-glimmer"
    static let products: [GGUFType] = [.q4k, .q5k, .q6k, .q8_0, .f32, .f16,
                                       .bf16]

    let gguf: GGUF
    let cfg: MuseConfig
    let layers: [Layer]
    let embed: GGUFTensor
    let output: GGUFTensor
    let outputNorm: [Float]

    init(path: String) throws {
        let g = try GGUF(path: path)
        gguf = g
        embed = try MuseModel.product(g, "token_embd.weight")
        output = try MuseModel.product(g, "output.weight")
        outputNorm = try g.floats(g.tensor("output_norm.weight"))
        let count = try HeaderKey.need(g, MuseModel.key("block_count"))
        layers = try (0..<count).map { i in try MuseModel.layer(g, i) }
        cfg = try MuseModel.config(g, embed, layers)
        g.gathered(embed)
    }

    static func key(_ leaf: String) -> String { architecture + "." + leaf }

    private static func product(_ g: GGUF,
                                _ name: String) throws -> GGUFTensor {
        try g.typed(g.tensor(name), products)
    }

    private static func layer(_ g: GGUF, _ i: Int) throws -> Layer {
        func t(_ leaf: String) throws -> GGUFTensor {
            try product(g, "blk.\(i).\(leaf).weight")
        }
        func f(_ leaf: String) throws -> [Float] {
            try g.floats(g.block(i, leaf + ".weight"))
        }
        return try Layer(
            attnNorm: f("attn_norm"), postAttnNorm: f("post_attention_norm"),
            ffnNorm: f("ffn_norm"), postFfnNorm: f("post_ffw_norm"),
            qNorm: f("attn_q_norm"), kNorm: f("attn_k_norm"),
            wq: t("attn_q"), wk: t("attn_k"), wv: t("attn_v"),
            gate: t("attn_gate"), wo: t("attn_output"),
            ffnGate: t("ffn_gate"), ffnUp: t("ffn_up"),
            ffnDown: t("ffn_down"))
    }

    static func pattern(_ g: GGUF, layers: Int) throws -> [Bool] {
        let name = key("attention.sliding_window_pattern")
        var out: [Bool] = (g.ints(name) ?? []).map { v in v != 0 }
        if let every = g.int(name), every > 0 {
            out = (0..<layers).map { i in i % every < every - 1 }
        }
        if out.count != layers {
            throw GGUFErr.parse("the key \(name) of the model file "
                + "\(g.file) has \(out.count) entries for \(layers) layers")
        }
        return out
    }

    private static func fits(_ holds: Bool, _ g: GGUF,
                             _ what: String) throws {
        if !holds {
            throw GGUFErr.parse("the model file \(g.file) has " + what)
        }
    }

    private static func config(_ g: GGUF, _ embed: GGUFTensor,
                               _ layers: [Layer]) throws -> MuseConfig {
        let first = try HeaderKey.found(layers.first, key("block_count"), g)
        let headDim = first.qNorm.count
        let base = try HeaderKey.real(g, key("rope.freq_base"))
        let swa = g.double(key("rope.freq_base_swa")).map { v in Float(v) }
        let rotated = g.int(key("rope.dimension_count")) ?? headDim
        try fits(headDim > 0 && first.wq.dims[1] % headDim == 0
                     && first.wk.dims[1] % headDim == 0
                     && first.wv.dims[1] == first.wk.dims[1], g,
                 "attention widths \(first.wq.dims[1]) and "
                     + "\(first.wk.dims[1]) for a head of \(headDim)")
        try fits(rotated % 2 == 0 && rotated <= headDim, g,
                 "a rope of \(rotated) values for a head of \(headDim)")
        return MuseConfig(
            nLayer: layers.count, nEmbd: embed.dims[0],
            nFF: first.ffnGate.dims[1],
            nHead: first.wq.dims[1] / headDim,
            nHeadKV: first.wk.dims[1] / headDim, headDim: headDim,
            nVocab: embed.dims[1],
            context: try HeaderKey.need(g, key("context_length")),
            window: try HeaderKey.need(g, key("attention.sliding_window")),
            windowed: try pattern(g, layers: layers.count),
            rotated: rotated, ropeBase: swa ?? base,
            eps: try HeaderKey.real(
                g, key("attention.layer_norm_rms_epsilon")),
            softcap: Float(g.double(key("final_logit_softcapping")) ?? 0),
            logitScale: try HeaderKey.real(g, key("logit_scale")))
    }
}
