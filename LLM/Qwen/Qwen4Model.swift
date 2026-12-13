import Foundation

public struct Qwen4Shape {
    let streams: Int
    let rank: Int
    let experts: Int
    let used: Int
    let expertFF: Int
    let sharedFF: Int
    let indexHeads: Int
    let indexDim: Int
    let indexTop: Int
    let pool: Int
    let ple: PLEShape?

    init?(_ g: GGUF, arch: String) throws {
        let key = { (k: String) in "\(arch)." + k }
        let count = g.int(key("hyper_connection.count")) ?? 0
        if count > 1 {
            let need = { (k: String) in try HeaderKey.need(g, key(k)) }
            streams = count
            rank = try need("hyper_connection.low_rank")
            experts = try need("expert_count")
            used = try need("expert_used_count")
            expertFF = try need("expert_feed_forward_length")
            sharedFF = try need("expert_shared_feed_forward_length")
            indexHeads = try need("attention.indexer.head_count")
            indexDim = try need("attention.indexer.key_length")
            indexTop = try need("attention.indexer.top_k")
            let ratios = key("attention.compress_ratios")
            pool = try HeaderKey.found(
                (g.ints(ratios) ?? []).max().flatMap { v in
                    v > 0 ? v : nil
                }, ratios)
            ple = try PLEShape(g, arch: arch)
        } else {
            return nil
        }
    }
}

public struct PLEShape {
    let layer: Int
    let gram: Int
    let perGram: Int
    let kernel: Int
    let eos: Int32
    let image: Int32
    let width: Int
    let multipliers: [UInt64]
    let offsets: [Int]
    let sizes: [Int]

    var heads: Int { (gram - 1) * perGram }
    var history: Int { (kernel - 1) * gram }

    init?(_ g: GGUF, arch: String) throws {
        let key = { (k: String) in "\(arch).ple." + k }
        let layers = g.ints(key("layers")) ?? []
        if layers.count == 1 {
            layer = layers[0]
            gram = try HeaderKey.found(
                g.int(key("ngram_size")).flatMap { v in v > 1 ? v : nil },
                key("ngram_size") + " of 2 or more")
            perGram = try HeaderKey.need(g, key("heads_per_ngram"))
            kernel = try HeaderKey.need(g, key("conv_kernel"))
            eos = Int32(g.int(key("eos_token_id")) ?? 0)
            let img = g.int(key("image_token_id")) ?? 0
            image = img != 0 ? Int32(img) : eos
            width = try HeaderKey.need(
                g, "\(arch).embedding_length_per_layer_input")
            multipliers = (g.ints(key("layer_multipliers")) ?? []).map {
                value in UInt64(bitPattern: Int64(value))
            }
            offsets = g.ints(key("head_offsets")) ?? []
            sizes = g.ints(key("head_vocab_sizes")) ?? []
        } else {
            return nil
        }
    }
}

struct Qwen4Mixer {
    let norm: GGUFTensor
    let down: GGUFTensor
    let up: GGUFTensor
    let injects: Bool

    init(_ g: GGUF, _ prefix: String) {
        norm = g.tensor(prefix + "_norm.weight")
        up = g.tensor(prefix + "_up.weight")
        let merged = g.maybe(prefix + "_down_inject.weight")
        down = merged ?? g.tensor(prefix + "_down.weight")
        injects = merged != nil
    }
}

struct Qwen4GDN {
    let qkvz: GGUFTensor
    let betaAlpha: GGUFTensor
    let tail: GDN.Tail
    let out: GGUFTensor
}

struct Qwen4Indexer {
    let q: GGUFTensor
    let k: GGUFTensor
    let qNorm: GGUFTensor
    let kNorm: GGUFTensor
}

struct Qwen4MoE {
    let router: GGUFTensor
    let gate: GGUFTensor
    let up: GGUFTensor
    let down: GGUFTensor
    let sharedGate: GGUFTensor
    let sharedUp: GGUFTensor
    let sharedDown: GGUFTensor
    let sharedRouter: GGUFTensor

    init(_ g: GGUF, _ il: Int) {
        func t(_ s: String) -> GGUFTensor { g.tensor("blk.\(il).\(s)") }
        router = t("ffn_gate_inp.weight")
        gate = t("ffn_gate_exps.weight")
        up = t("ffn_up_exps.weight")
        down = t("ffn_down_exps.weight")
        sharedGate = t("ffn_gate_shexp.weight")
        sharedUp = t("ffn_up_shexp.weight")
        sharedDown = t("ffn_down_shexp.weight")
        sharedRouter = t("ffn_gate_inp_shexp.weight")
    }

    static func slice(_ w: GGUFTensor, _ e: Int) -> GGUFTensor {
        let k = w.dims[0], m = w.dims[1]
        let bytes = GGUF.rowByteCount(w.type, k) * m
        return GGUFTensor(name: w.name, dims: [k, m], type: w.type,
                          base: w.base + e * bytes, byteCount: bytes)
    }
}

struct Qwen4PLE {
    let key: GGUFTensor
    let value: GGUFTensor
    let normKey: GGUFTensor
    let normQuery: GGUFTensor
    let normConv: GGUFTensor
    let conv: GGUFTensor

    init(_ g: GGUF, _ il: Int) {
        func t(_ s: String) -> GGUFTensor { g.tensor("blk.\(il).\(s)") }
        key = t("ple_key.weight")
        value = t("ple_value.weight")
        normKey = t("ple_norm_key.weight")
        normQuery = t("ple_norm_query.weight")
        normConv = t("ple_norm_conv.weight")
        conv = t("ple_conv1d.weight")
    }
}

struct Qwen4Layer {
    let attnMix: Qwen4Mixer
    let ffnMix: Qwen4Mixer
    let gdn: Qwen4GDN?
    let attn: AttnWeights?
    let indexer: Qwen4Indexer?
    let moe: Qwen4MoE
    let ple: Qwen4PLE?

    init(_ g: GGUF, _ il: Int, _ cfg: QwenConfig, _ shape: Qwen4Shape) {
        func t(_ s: String) -> GGUFTensor { g.tensor("blk.\(il).\(s)") }
        attnMix = Qwen4Mixer(g, "blk.\(il).hc_attn")
        ffnMix = Qwen4Mixer(g, "blk.\(il).hc_ffn")
        moe = Qwen4MoE(g, il)
        ple = shape.ple?.layer == il ? Qwen4PLE(g, il) : nil
        if cfg.isRecurrent(il) {
            gdn = Qwen4GDN(qkvz: t("attn_qkv_gate.weight"),
                           betaAlpha: t("ssm_beta_alpha.weight"),
                           tail: GDN.Tail(dt: t("ssm_dt.bias"),
                                          a: t("ssm_a"),
                                          conv: t("ssm_conv1d.weight"),
                                          norm: t("ssm_norm.weight")),
                           out: t("ssm_out.weight"))
            attn = nil
            indexer = nil
        } else {
            gdn = nil
            attn = AttnWeights(wq: t("attn_q.weight"), wk: t("attn_k.weight"),
                               wv: t("attn_v.weight"),
                               wo: t("attn_output.weight"),
                               qNorm: t("attn_q_norm.weight"),
                               kNorm: t("attn_k_norm.weight"))
            indexer = Qwen4Indexer(q: t("indexer.q_proj.weight"),
                                   k: t("indexer.k_proj.weight"),
                                   qNorm: t("indexer.q_norm.weight"),
                                   kNorm: t("indexer.k_norm.weight"))
        }
    }
}

struct Qwen4Weights {
    let layers: [Qwen4Layer]
    let head: Qwen4Mixer
    let table: GGUFTensor?

    init(_ g: GGUF, _ cfg: QwenConfig, _ shape: Qwen4Shape) {
        layers = (0..<cfg.nLayer).map { il in Qwen4Layer(g, il, cfg, shape) }
        head = Qwen4Mixer(g, "output_hc")
        table = g.maybe("per_layer_token_embd.weight")
        if let table { g.gathered(table) }
    }
}
