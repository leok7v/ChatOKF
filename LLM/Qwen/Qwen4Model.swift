import Foundation

package struct Qwen4Shape {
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
                }, ratios, g)
            ple = try PLEShape(g, arch: arch)
        } else {
            return nil
        }
    }
}

package struct PLEShape {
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
                key("ngram_size") + " of 2 or more", g)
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

    init(_ g: GGUF, _ prefix: String) throws {
        norm = try g.tensor(prefix + "_norm.weight")
        up = try g.tensor(prefix + "_up.weight")
        let merged = g.maybe(prefix + "_down_inject.weight")
        down = try merged ?? g.tensor(prefix + "_down.weight")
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

    init(_ g: GGUF, _ il: Int) throws {
        router = try g.block(il, "ffn_gate_inp.weight")
        gate = try g.block(il, "ffn_gate_exps.weight")
        up = try g.block(il, "ffn_up_exps.weight")
        down = try g.block(il, "ffn_down_exps.weight")
        sharedGate = try g.block(il, "ffn_gate_shexp.weight")
        sharedUp = try g.block(il, "ffn_up_shexp.weight")
        sharedDown = try g.block(il, "ffn_down_shexp.weight")
        sharedRouter = try g.block(il, "ffn_gate_inp_shexp.weight")
    }
}

struct Qwen4PLE {
    let key: GGUFTensor
    let value: GGUFTensor
    let normKey: GGUFTensor
    let normQuery: GGUFTensor
    let normConv: GGUFTensor
    let conv: GGUFTensor

    init(_ g: GGUF, _ il: Int) throws {
        key = try g.block(il, "ple_key.weight")
        value = try g.block(il, "ple_value.weight")
        normKey = try g.block(il, "ple_norm_key.weight")
        normQuery = try g.block(il, "ple_norm_query.weight")
        normConv = try g.block(il, "ple_norm_conv.weight")
        conv = try g.typed(g.block(il, "ple_conv1d.weight"), [.f16])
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

    init(_ g: GGUF, _ il: Int, _ shape: Qwen4Shape, recurrent: Bool)
        throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("blk.\(il).\(s)")
        }
        attnMix = try Qwen4Mixer(g, "blk.\(il).hc_attn")
        ffnMix = try Qwen4Mixer(g, "blk.\(il).hc_ffn")
        moe = try Qwen4MoE(g, il)
        ple = try shape.ple?.layer == il ? Qwen4PLE(g, il) : nil
        if recurrent {
            gdn = try Qwen4GDN(qkvz: t("attn_qkv_gate.weight"),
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
            attn = try QwenLayer.attention(g, il)
            indexer = try Qwen4Indexer(q: t("indexer.q_proj.weight"),
                                       k: t("indexer.k_proj.weight"),
                                       qNorm: t("indexer.q_norm.weight"),
                                       kNorm: t("indexer.k_norm.weight"))
        }
    }
}

struct Qwen4MTP {
    let layer: Qwen4Layer
    let enorm: GGUFTensor
    let hnorm: GGUFTensor
    let proj: GGUFTensor
    let head: Qwen4Mixer

    init?(_ g: GGUF, _ il: Int, _ shape: Qwen4Shape) throws {
        let own = "blk.\(il).nextn."
        if g.maybe(own + "eh_proj.weight") != nil {
            layer = try Qwen4Layer(g, il, shape, recurrent: false)
            enorm = try g.tensor(own + "enorm.weight")
            hnorm = try g.tensor(own + "hnorm.weight")
            proj = try g.tensor(own + "eh_proj.weight")
            head = try Qwen4Mixer(g, own + "hc_head")
        } else {
            return nil
        }
    }
}

struct Qwen4Weights {
    let layers: [Qwen4Layer]
    let head: Qwen4Mixer
    let table: GGUFTensor?

    init(_ g: GGUF, _ cfg: QwenConfig, _ shape: Qwen4Shape) throws {
        if cfg.nRot > shape.indexDim {
            throw GGUFErr.parse("the indexer of \(g.file) turns \(cfg.nRot) "
                + "values of a key of \(shape.indexDim)")
        }
        layers = try (0..<cfg.nLayer).map { il in
            try Qwen4Layer(g, il, shape, recurrent: cfg.isRecurrent(il))
        }
        head = try Qwen4Mixer(g, "output_hc")
        table = g.maybe("per_layer_token_embd.weight")
        if let table { g.gathered(table) }
    }
}
