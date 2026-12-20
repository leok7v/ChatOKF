// Read straight from the GGUF metadata; names and shapes follow llama.cpp's
// qwen35 and qwen3 loaders. Nothing is keyed by model name.
import Foundation

package struct QwenConfig {
    package let nEmbd: Int
    let nFF: Int
    package let nLayer: Int
    let nHead: Int
    let nHeadKV: Int
    let headDim: Int
    let nRot: Int
    let ropeBase: Float
    let eps: Float
    package let nVocab: Int
    let fullAttnInterval: Int
    // dense: no state-space layers, no output gate, no fused q|gate projection.
    let dense: Bool

    let dState: Int
    let nKHead: Int
    let nVHead: Int
    let dInner: Int
    let dConv: Int

    let q4: Qwen4Shape?

    var keyDim: Int { dState * nKHead }
    var valueDim: Int { dState * nVHead }
    var convDim: Int { keyDim * 2 + valueDim }
    func isRecurrent(_ il: Int) -> Bool { (il + 1) % fullAttnInterval != 0 }

    var recurring: [Int] {
        (0 ..< nLayer).filter { il in isRecurrent(il) }
    }

    var recurrent: RecurrentShape {
        RecurrentShape(convDim: convDim, dConv: dConv, keyDim: keyDim,
                       valueDim: valueDim, values: nVHead, keys: nKHead,
                       state: dState, eps: eps)
    }

    var attend: AttendShape {
        AttendShape(headDim: headDim, heads: nHead, kvHeads: nHeadKV,
                    scale: 1 / Float(headDim).squareRoot(),
                    gated: dense ? 0 : 1, window: 0)
    }

    init(_ g: GGUF) throws {
        let arch = g.string("general.architecture") ?? "qwen35"
        dense = arch == "qwen3"
        let i = { (k: String) in try HeaderKey.int(g, "\(arch)." + k) }
        nEmbd = try i("embedding_length")
        nFF = g.int("\(arch).feed_forward_length") ?? 0
        q4 = try Qwen4Shape(g, arch: arch)
        let declared = try i("block_count")
        let nextn = g.int("\(arch).nextn_predict_layers") ?? 0
        let last = declared - nextn
        nLayer = nextn > 0
            && g.maybe("blk.\(last).nextn.eh_proj.weight") != nil
            ? last : declared
        nHead = try i("attention.head_count")
        nHeadKV = try i("attention.head_count_kv")
        headDim = try i("attention.key_length")
        // Dense qwen3 ships no rope.dimension_count: it rotates the whole head.
        nRot = g.int("\(arch).rope.dimension_count") ?? headDim
        ropeBase = try HeaderKey.real(g, "\(arch).rope.freq_base")
        eps = try HeaderKey.real(
            g, "\(arch).attention.layer_norm_rms_epsilon")
        nVocab = try g.tensor("token_embd.weight").dims[1]
        if dense {
            // Interval 1 makes every layer attention.
            fullAttnInterval = 1
            dState = 0; nKHead = 0; nVHead = 0; dInner = 0; dConv = 0
        } else {
            fullAttnInterval = g.int("\(arch).full_attention_interval") ?? 4
            dState = try i("ssm.state_size")
            nKHead = try i("ssm.group_count")
            nVHead = try i("ssm.time_step_rank")
            dInner = try i("ssm.inner_size")
            dConv = try i("ssm.conv_kernel")
        }
    }
}

struct QwenLayer {
    let attnNorm: GGUFTensor
    let attnPostNorm: GGUFTensor
    let ffnGate: GGUFTensor
    let ffnUp: GGUFTensor
    let ffnDown: GGUFTensor
    let recurrent: Bool

    var wqkv: GGUFTensor?
    var wqkvGate: GGUFTensor?
    var ssmConv1d: GGUFTensor?
    var ssmDt: GGUFTensor?
    var ssmA: GGUFTensor?
    var ssmBeta: GGUFTensor?
    var ssmAlpha: GGUFTensor?
    var ssmNorm: GGUFTensor?
    var ssmOut: GGUFTensor?

    var wq: GGUFTensor?
    var wk: GGUFTensor?
    var wv: GGUFTensor?
    var wo: GGUFTensor?
    var qNorm: GGUFTensor?
    var kNorm: GGUFTensor?

    init(_ g: GGUF, _ il: Int, _ cfg: QwenConfig) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("blk.\(il).\(s)")
        }
        attnNorm = try t("attn_norm.weight")
        // Dense qwen3 names the pre-FFN norm ffn_norm: same slot, other name.
        attnPostNorm = try cfg.dense ? t("ffn_norm.weight")
                                     : t("post_attention_norm.weight")
        ffnGate = try t("ffn_gate.weight")
        ffnUp = try t("ffn_up.weight")
        ffnDown = try t("ffn_down.weight")
        recurrent = cfg.isRecurrent(il)
        if recurrent {
            wqkv = try t("attn_qkv.weight")
            wqkvGate = try t("attn_gate.weight")
            ssmConv1d = try t("ssm_conv1d.weight")
            ssmDt = try t("ssm_dt.bias")
            ssmA = try t("ssm_a")
            ssmBeta = try t("ssm_beta.weight")
            ssmAlpha = try t("ssm_alpha.weight")
            ssmNorm = try t("ssm_norm.weight")
            ssmOut = try t("ssm_out.weight")
        } else {
            let a = try QwenLayer.attention(g, il)
            (wq, wk, wv, wo) = (a.wq, a.wk, a.wv, a.wo)
            (qNorm, kNorm) = (a.qNorm, a.kNorm)
        }
    }

    static func attention(_ g: GGUF, _ il: Int) throws -> AttnWeights {
        try AttnWeights(wq: g.block(il, "attn_q.weight"),
                        wk: g.block(il, "attn_k.weight"),
                        wv: g.block(il, "attn_v.weight"),
                        wo: g.block(il, "attn_output.weight"),
                        qNorm: g.block(il, "attn_q_norm.weight"),
                        kNorm: g.block(il, "attn_k_norm.weight"))
    }
}

struct QwenMTP {
    let ehProj: GGUFTensor
    let enorm: GGUFTensor
    let hnorm: GGUFTensor
    let headNorm: GGUFTensor
    let attnNorm: GGUFTensor
    let attnPostNorm: GGUFTensor
    let wq: GGUFTensor
    let wk: GGUFTensor
    let wv: GGUFTensor
    let wo: GGUFTensor
    let qNorm: GGUFTensor
    let kNorm: GGUFTensor
    let ffnGate: GGUFTensor
    let ffnUp: GGUFTensor
    let ffnDown: GGUFTensor

    init(_ g: GGUF, _ il: Int) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("blk.\(il).\(s)")
        }
        ehProj = try t("nextn.eh_proj.weight")
        enorm = try t("nextn.enorm.weight")
        hnorm = try t("nextn.hnorm.weight")
        headNorm = try t("nextn.shared_head_norm.weight")
        attnNorm = try t("attn_norm.weight")
        attnPostNorm = try t("post_attention_norm.weight")
        let a = try QwenLayer.attention(g, il)
        (wq, wk, wv, wo) = (a.wq, a.wk, a.wv, a.wo)
        (qNorm, kNorm) = (a.qNorm, a.kNorm)
        ffnGate = try t("ffn_gate.weight")
        ffnUp = try t("ffn_up.weight")
        ffnDown = try t("ffn_down.weight")
    }
}

package final class QwenModel {
    let gguf: GGUF
    package let cfg: QwenConfig
    let layers: [QwenLayer]
    let tokEmbd: GGUFTensor
    let outputNorm: GGUFTensor
    let output: GGUFTensor
    let mtp: QwenMTP?
    let hadamard: HadamardFold?
    let q4: Qwen4Weights?

    package init(path: String) throws {
        gguf = try GGUF(path: path)
        cfg = try QwenConfig(gguf)
        tokEmbd = try gguf.tensor("token_embd.weight")
        output = gguf.maybe("output.weight") ?? tokEmbd
        hadamard = try HadamardFold.read(gguf, nV: cfg.nVHead, nK: cfg.nKHead)
        let g = gguf, c = cfg
        if let shape = c.q4 {
            q4 = try Qwen4Weights(g, c, shape)
            outputNorm = try g.tensor("output_hc_norm.weight")
            layers = []
            mtp = nil
        } else {
            q4 = nil
            outputNorm = try g.tensor("output_norm.weight")
            layers = try (0..<c.nLayer).map { il in try QwenLayer(g, il, c) }
            mtp = try g.maybe("blk.\(c.nLayer).nextn.eh_proj.weight") != nil
                ? QwenMTP(g, c.nLayer) : nil
        }
        if c.q4?.ple != nil && q4?.table == nil {
            throw EngineError.missingModel(
                "the n-gram table, per_layer_token_embd.weight")
        }
    }
}
