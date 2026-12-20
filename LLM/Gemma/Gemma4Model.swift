import Foundation

func requireInt(_ g: GGUF, _ key: String, _ why: String) throws -> Int {
    try HeaderKey.found(g.int(key), "\(key); \(why)", g)
}

package struct Gemma4Config {
    package let nEmbd: Int
    package let nLayer: Int
    let nHead: Int
    let nHeadKV: Int
    let nHeadKVFull: Int
    // The full layers of a unified checkpoint have no value projection: the
    // value is the key projection's output BEFORE k_norm and rope, via v_norm.
    let kEqV: Bool
    let headDimSliding: Int
    let headDimFull: Int
    let eps: Float
    package let nVocab: Int
    let perLayerDim: Int
    package let slidingWindow: Int
    let kvSharedLayers: Int
    let logitSoftcap: Float
    let embedScale: Float
    let perLayerEmbedScale: Float
    let ropeBaseSliding: Float
    let ropeBaseFull: Float
    // `proportional` rope rotates only the first int(pf * head_dim / 2) pairs
    // and leaves the rest as identity; the pairing stays (j, j + head_dim/2).
    let rotatedPairsFull: Int
    let rotatedPairsSliding: Int
    let layerFull: [Bool]
    // One image's tokens see each other in BOTH directions, only on the SLIDING
    // layers; without it a 12B reads nonsense from an image (40 of 48 layers).
    let blockwiseVision: Bool
    // Audio is deliberately NOT a block: HF's block ids come from image and
    // video.
    let visionTokens: Set<Int32>
    let activation: GemmaActivation
    let experts: Int
    let expertsUsed: Int
    // Every multimodal position gathers THIS row, not the placeholder's.
    let padTokenId: Int

    var firstShared: Int { nLayer - kvSharedLayers }
    package var fullLayers: Int {
        layerFull.filter { full in full }.count
    }
    package var slidingLayers: Int {
        layerFull.filter { full in !full }.count
    }
    func isFull(_ il: Int) -> Bool { layerFull[il] }
    func headDim(_ il: Int) -> Int {
        isFull(il) ? headDimFull : headDimSliding
    }
    func headCountKV(_ il: Int) -> Int {
        isFull(il) ? nHeadKVFull : nHeadKV
    }
    func isShared(_ il: Int) -> Bool { il >= firstShared }
    var hasPerLayerInputs: Bool { perLayerDim > 0 }

    // The LAST non-shared layer of each type (E2B: L13 sliding, L14 full), so
    // L13 keeps an unwindowed history; only the QUERY's own block matters.

    func visionBlocks(_ ids: [Int32], from base: Int) -> [(Int, Int)] {
        var out = [(Int, Int)](repeating: (0, 0), count: ids.count)
        var i = 0
        while i < ids.count {
            var j = i
            while j < ids.count && visionTokens.contains(ids[j]) { j += 1 }
            if j > i {
                for k in i..<j { out[k] = (base + i, base + j) }
                i = j
            } else {
                i += 1
            }
        }
        return out
    }

    private static func span(_ blocks: [(Int, Int)], at i: Int) -> Int {
        let here = blocks[i]
        return here.1 > here.0 ? here.1 - here.0 : 1
    }

    // A block reads FORWARD across itself and a later chunk's keys are not yet
    // appended, so a block rides ONE chunk WHOLE; step one is unconditional.

    static func chunkLength(_ blocks: [(Int, Int)], at i: Int,
                            want: Int) -> Int {
        let limit = min(want, blocks.count - i)
        var out = span(blocks, at: i)
        while out < limit && out + span(blocks, at: i + out) <= limit {
            out += span(blocks, at: i + out)
        }
        return out
    }

    private static func sourceBidirectional(_ g: GGUF) -> String? {
        var out: String? = nil
        if let raw = g.string("gemma4.source.config_json"),
           let data = raw.data(using: .utf8),
           let root = (try? JSONSerialization.jsonObject(with: data))
               as? [String: Any],
           let text = root["text_config"] as? [String: Any] {
            out = text["use_bidirectional_attention"] as? String
        }
        return out
    }

    static let epsilon = "gemma4.attention.layer_norm_rms_epsilon"

    func sharedSource(_ il: Int) -> Int {
        var src = -1
        var i = 0
        while i < firstShared {
            if layerFull[i] == layerFull[il] { src = i }
            i += 1
        }
        return src
    }

    init(_ g: GGUF) throws {
        let i = { (k: String) in try HeaderKey.int(g, "gemma4." + k) }
        let f = { (k: String) in try HeaderKey.real(g, "gemma4." + k) }
        nEmbd = try i("embedding_length")
        nLayer = try i("block_count")
        nHead = try i("attention.head_count")
        nHeadKV = try i("attention.head_count_kv")
        // Both are absent from the mobile checkpoints, where the full layers
        // share the sliding kv-head count and every layer owns a value.
        nHeadKVFull = g.int("gemma4.attention.global_head_count_kv")
            ?? nHeadKV
        kEqV = g.bool("gemma4.attention.k_eq_v") ?? false
        // NOT READABLE BY UPSTREAM llama.cpp: key_length means the global width
        // there.
        headDimSliding = try i("attention.key_length")
        headDimFull = try i("attention.global_key_length")
        eps = try HeaderKey.real(g, Gemma4Config.epsilon)
        perLayerDim = try i("per_layer_dim")
        slidingWindow = try i("attention.sliding_window")
        kvSharedLayers = try i("attention.kv_shared_layers")
        logitSoftcap = try f("logit_softcap")
        embedScale = try f("embed_scale")
        perLayerEmbedScale = try f("per_layer_embed_scale")
        ropeBaseSliding = try f("rope.freq_base_sliding")
        ropeBaseFull = try f("rope.freq_base_full")
        let pf = Double(try f("rope.partial_factor_full"))
        rotatedPairsFull = Int(pf * Double(headDimFull) / 2)
        rotatedPairsSliding = headDimSliding / 2
        layerFull = try HeaderKey.ints(g, "gemma4.layer_types")
            .map { t in t == 1 }
        activation = try GemmaActivation.read(g, "gemma4.activation")
        experts = g.int("gemma4.expert_count") ?? 0
        expertsUsed = try experts == 0 ? 0 : i("expert_used_count")
        // The dedicated key wins; a file emitted before it existed still
        // carries its origin config.json verbatim and answers from there.
        let mode = g.string("gemma4.attention.bidirectional")
            ?? Gemma4Config.sourceBidirectional(g)
        blockwiseVision = mode == "vision"
        visionTokens = Set([g.int("gemma4.image_token_id"),
                            g.int("gemma4.video_token_id")]
            .compactMap { id in id.map { v in Int32(v) } })
        padTokenId = try requireInt(
            g, "tokenizer.ggml.padding_token_id",
            "a soft token has no per-layer row to gather without it")
        nVocab = try g.tensor("token_embd.weight").dims[1]
    }
}

// The MLP width is read from the tensor, not the config: layers 0-14 are 6144
// wide and 15-34 12288, where KV sharing starts and the QAT drops to 2 bits.
struct Gemma4Layer {
    let attnNorm: [Float]
    let postAttnNorm: [Float]
    let ffnNorm: [Float]
    let postFfnNorm: [Float]
    let perLayerPostNorm: [Float]
    let layerScalar: Float

    let wq: GGUFTensor
    let wo: GGUFTensor
    let qNorm: [Float]
    // Absent on the shared layers, where HF builds no k/v and the repack drops
    // the dead copies; `wv` is also absent wherever K IS V, per layer.
    let wk: GGUFTensor?
    let wv: GGUFTensor?
    let kNorm: [Float]?
    let nHeadKV: Int

    let ffnGate: GGUFTensor
    let ffnUp: GGUFTensor
    let ffnDown: GGUFTensor
    let nFF: Int
    let experts: Gemma4Experts?

    let perLayerGate: GGUFTensor?
    let perLayerProj: GGUFTensor?

    init(_ g: GGUF, _ il: Int, _ cfg: Gemma4Config) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("blk.\(il).\(s)")
        }
        func v(_ s: String) throws -> [Float] { try g.floats(t(s)) }
        func m(_ s: String) -> GGUFTensor? { g.maybe("blk.\(il).\(s)") }
        func per(_ s: String) throws -> GGUFTensor? {
            try cfg.hasPerLayerInputs ? t(s) : m(s)
        }
        attnNorm = try v("attn_norm.weight")
        postAttnNorm = try v("post_attn_norm.weight")
        ffnNorm = try v("ffn_norm.weight")
        postFfnNorm = try v("post_ffn_norm.weight")
        perLayerPostNorm = try per("per_layer_post_norm.weight")
            .map(g.floats) ?? []
        layerScalar = try v("layer_scalar").first ?? 1
        wq = try t("attn_q.weight")
        wo = try t("attn_output.weight")
        qNorm = try v("attn_q_norm.weight")
        let shared = cfg.isShared(il)
        wk = try shared ? nil : t("attn_k.weight")
        wv = shared ? nil : m("attn_v.weight")
        kNorm = try shared ? nil : v("attn_k_norm.weight")
        nHeadKV = wk.map { w in w.dims[1] / cfg.headDim(il) }
            ?? cfg.headCountKV(il)
        ffnGate = try t("ffn_gate.weight")
        ffnUp = try t("ffn_up.weight")
        ffnDown = try t("ffn_down.weight")
        nFF = ffnGate.dims[1]
        experts = try cfg.experts > 0 ? Gemma4Experts(g, il) : nil
        perLayerGate = try per("per_layer_gate.weight")
        perLayerProj = try per("per_layer_proj.weight")
    }
}

struct Gemma4AssistLayer {
    let attnNorm: GGUFTensor
    let postAttnNorm: GGUFTensor
    let ffnNorm: GGUFTensor
    let postFfnNorm: GGUFTensor
    let qNorm: GGUFTensor
    let layerScalar: Float
    let wq: GGUFTensor
    let wo: GGUFTensor
    let ffnGate: GGUFTensor
    let ffnUp: GGUFTensor
    let ffnDown: GGUFTensor
    let nFF: Int

    init(_ g: GGUF, _ il: Int) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("assist.blk.\(il).\(s)")
        }
        attnNorm = try t("attn_norm.weight")
        postAttnNorm = try t("post_attn_norm.weight")
        ffnNorm = try t("ffn_norm.weight")
        postFfnNorm = try t("post_ffn_norm.weight")
        qNorm = try t("attn_q_norm.weight")
        layerScalar = try g.floats(t("layer_scalar")).first ?? 1
        wq = try t("attn_q.weight")
        wo = try t("attn_output.weight")
        ffnGate = try t("ffn_gate.weight")
        ffnUp = try t("ffn_up.weight")
        ffnDown = try t("ffn_down.weight")
        nFF = ffnGate.dims[1]
    }
}

package struct Gemma4Assist {
    let nLayer: Int
    let nEmbd: Int
    let backbone: Int
    let nHead: Int
    let layerFull: [Bool]
    let layers: [Gemma4AssistLayer]
    let preProj: GGUFTensor
    let postProj: GGUFTensor
    let outputNorm: GGUFTensor
    let output: GGUFTensor
    let centroids: GGUFTensor?
    let tokenOrdering: GGUFTensor?

    var clustered: Bool { centroids != nil && tokenOrdering != nil }

    func isFull(_ il: Int) -> Bool { layerFull[il] }

    static func read(_ g: GGUF,
                     _ trunk: Gemma4Config) throws -> Gemma4Assist? {
        var out: Gemma4Assist? = nil
        let n = g.int("gemma4.assist.block_count") ?? 0
        if n > 0, g.maybe("assist.pre_proj.weight") != nil {
            out = try Gemma4Assist(g, n, trunk)
        }
        return out
    }

    private static func fits(_ holds: Bool, _ what: String) throws {
        if !holds { throw GGUFErr.parse(what) }
    }

    private init(_ g: GGUF, _ n: Int, _ trunk: Gemma4Config) throws {
        let a = "gemma4.assist."
        nLayer = n
        nEmbd = try HeaderKey.int(g, a + "embedding_length")
        backbone = try HeaderKey.int(g, a + "backbone_length")
        nHead = try HeaderKey.int(g, a + "attention.head_count")
        layerFull = try HeaderKey.ints(g, a + "layer_types")
            .map { t in t == 1 }
        layers = try (0..<n).map { il in try Gemma4AssistLayer(g, il) }
        preProj = try g.tensor("assist.pre_proj.weight")
        postProj = try g.tensor("assist.post_proj.weight")
        outputNorm = try g.tensor("assist.output_norm.weight")
        output = try g.tensor("assist.token_embd.weight")
        centroids = g.maybe("assist.centroids.weight")
        tokenOrdering = g.maybe("assist.token_ordering")
        try Gemma4Assist.fits(
            backbone == trunk.nEmbd,
            "assist head fits a \(backbone)-wide trunk, this one is "
                + "\(trunk.nEmbd)")
        try Gemma4Assist.fits(
            preProj.dims[0] == 2 * backbone,
            "assist pre_proj reads \(preProj.dims[0]), expected "
                + "\(2 * backbone)")
        try Gemma4Assist.fits(
            g.int(a + "attention.head_count_kv") == trunk.nHeadKV
                && g.int(a + "attention.global_head_count_kv")
                    == trunk.nHeadKVFull,
            "assist kv-head counts must match the trunk's: it reads the "
                + "trunk's pools")
        try Gemma4Assist.fits(
            g.int(a + "attention.key_length") == trunk.headDimSliding
                && g.int(a + "attention.global_key_length")
                    == trunk.headDimFull,
            "assist head widths must match the trunk's")
    }
}

package final class Gemma4Model {
    let gguf: GGUF
    package let cfg: Gemma4Config
    let layers: [Gemma4Layer]
    let tokEmbd: GGUFTensor
    let perLayerEmbd: GGUFTensor?
    let perLayerModelProj: GGUFTensor?
    let perLayerProjNorm: [Float]
    let outputNorm: [Float]
    let output: GGUFTensor
    let assist: Gemma4Assist?

    package init(path: String) throws {
        gguf = try GGUF(path: path)
        cfg = try Gemma4Config(gguf)
        let g = gguf, c = cfg
        func per(_ name: String) throws -> GGUFTensor? {
            try c.hasPerLayerInputs ? g.tensor(name) : g.maybe(name)
        }
        tokEmbd = try g.tensor("token_embd.weight")
        perLayerEmbd = try per("per_layer_token_embd.weight")
        perLayerModelProj = try per("per_layer_model_proj.weight")
        perLayerProjNorm = try per("per_layer_proj_norm.weight")
            .map(g.floats) ?? []
        outputNorm = try g.floats(g.tensor("output_norm.weight"))
        output = g.maybe("output.weight") ?? tokEmbd
        layers = try (0..<c.nLayer).map { il in try Gemma4Layer(g, il, c) }
        assist = try Gemma4Assist.read(g, c)
    }

    // A UNIFIED checkpoint records zero and means it: its images and audio go
    // through a projection with no encoder behind it.
    package var hasVisionTower: Bool {
        (gguf.int("gemma4.vision.block_count") ?? 0) > 0
    }
    package var hasAudioTower: Bool {
        (gguf.int("gemma4.audio.block_count") ?? 0) > 0
    }

    var hears: Bool {
        hasAudioTower || gguf.int("gemma4.audio.samples_per_token") != nil
    }

    static let architecture = "gemma4"

    package static func isGemma4(path: String) -> Bool {
        var result = false
        if let g = try? GGUF(path: path) {
            result = g.string("general.architecture") == architecture
        }
        return result
    }
}

package struct GemmaChat {
    package let model: Gemma4Model
    package let engine: Gemma4Engine
    let tokenizer: GemmaTokenizer
    package let chatTemplate: String
    package let samplingPresets: SamplingPresets

    package init(ggufPath: String) throws {
        model = try Gemma4Model(path: ggufPath)
        engine = Gemma4Engine(model)
        tokenizer = try GemmaTokenizer(gguf: model.gguf)
        chatTemplate = try HeaderKey.text(model.gguf,
                                          "tokenizer.chat_template")
        samplingPresets = try SamplingPresets.require(gguf: model.gguf,
                                                      path: ggufPath)
    }

    // eosIds is the SET: gemma stops on three ids.
    package func encode(_ text: String) -> [Int32] {
        tokenizer.encode(text, addSpecial: true)
    }
    package func decode(_ ids: [Int32]) -> String { tokenizer.decode(ids) }

    package func encodeRaw(_ text: String) -> [Int32] {
        tokenizer.encode(text, addSpecial: false)
    }
    package var eosIds: Set<Int32> { tokenizer.eosIds }
    package var vocabCount: Int { tokenizer.vocabCount }
    package var shape: ModelShape { ModelShape(gguf: model.gguf) }
    package var bosToken: String { tokenizer.bosToken }

    package func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

    package func audioWire() throws -> Gemma4AudioWire {
        try Gemma4AudioWire(model.gguf)
    }

    package func visionWire() throws -> Gemma4VisionWire {
        try Gemma4VisionWire(model.gguf)
    }

    package func videoWire() throws -> Gemma4VideoWire {
        try Gemma4VideoWire(model.gguf)
    }

    package var melConfig: Gemma4MelConfig {
        Gemma4MelConfig(model.gguf) ?? .processorDefault
    }

    package func media(ctx: MetalContext? = nil) -> Gemma4Media {
        Gemma4Media(self, ctx: ctx)
    }

    package func metalBackend() throws -> Lane {
        backend(try Gemma4MetalEngine(model))
    }

    package func backend(_ gpu: Gemma4MetalEngine) -> Lane {
        Lane(engine: gpu, tokenizer: tokenizer)
    }
}

struct GemmaMetalChat: Fronted {
    let chat: GemmaChat
    let engine: Gemma4MetalEngine

    var file: GGUF { chat.model.gguf }

    var shared: Front {
        Front(tokens: chat.tokenizer, template: chat.chatTemplate,
              presets: chat.samplingPresets, vocab: chat.vocabCount,
              shape: chat.shape)
    }

    var headCount: Int { engine.hasAssist ? engine.specN - 1 : 0 }

    func senses() -> (any Senses)? {
        engine.ctx.matrixUnits ? chat.media(ctx: engine.ctx) : nil
    }
}
