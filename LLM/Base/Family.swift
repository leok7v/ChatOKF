import Foundation

public struct Mind: Sendable {
    public let backend: Lane
    public let template: String
    public let vocab: Int
    public let presets: SamplingPresets
    public let shape: ModelShape
    public let warm: WeightWarm
    public let media: (any Senses)?
    public let drafts: Int
    public let headed: Bool
    public let cost: MemoryCost

    func capped(ram: Int, file: Int) -> Mind {
        Mind(backend: backend, template: template, vocab: vocab,
             presets: presets,
             shape: ModelShape(
                 towers: shape.towers,
                 trainedContext: cost.context(shape.trainedContext,
                                              ram: ram, file: file),
                 embedding: shape.embedding, eye: shape.eye,
                 textWeights: shape.textWeights),
             warm: warm, media: media, drafts: drafts, headed: headed,
             cost: cost)
    }
}

public enum Family {

    typealias Load = @Sendable (String) throws -> Mind

    static let loads: [String: Load] = [
        Gemma4Model.architecture: gemma,
        InklingModel.architecture: inkling,
        Qwen4Chat.architecture: qwen4,
    ]

    public static func architecture(_ path: String) -> String {
        (try? GGUF(path: path))?.string("general.architecture") ?? ""
    }

    public static func load(_ path: String) throws -> Mind {
        let mind = try (loads[architecture(path)] ?? qwen)(path)
        let file = (try? FileManager.default.attributesOfItem(
            atPath: path)[.size] as? Int) ?? 0
        return Reserve.caps ? mind.capped(
            ram: Int(ProcessInfo.processInfo.physicalMemory), file: file)
            : mind
    }

    static func gemma(_ path: String) throws -> Mind {
        try gemma(GemmaChat(ggufPath: path))
    }

    public static func gemma(_ c: GemmaChat) throws -> Mind {
        let gpu = try Gemma4MetalEngine(c.model)
        return Mind(
            backend: c.backend(gpu), template: c.chatTemplate,
            vocab: c.vocabCount, presets: c.samplingPresets, shape: c.shape,
            warm: c.weightWarm(drafting: gpu.specN > 1),
            media: gpu.ctx.matrixUnits ? c.media(ctx: gpu.ctx) : nil,
            drafts: gpu.specN, headed: false,
            cost: PagedStore.cost(gpu.stores))
    }

    static func inkling(_ path: String) throws -> Mind {
        let c = try InklingChat(ggufPath: path)
        return Mind(
            backend: c.backend(), template: c.chatTemplate,
            vocab: c.vocabCount, presets: c.samplingPresets, shape: c.shape,
            warm: c.weightWarm(drafting: c.headed), media: c.media(),
            drafts: c.drafting ? InklingChat.drafts : 0, headed: c.headed,
            cost: InklingMetal.cost(c.engine.cfg, half: InklingChat.half))
    }

    static func qwen4(_ path: String) throws -> Mind {
        let c = try Qwen4Chat(ggufPath: path)
        return Mind(
            backend: c.backend(), template: c.chatTemplate,
            vocab: c.tokenizer.vocabCount, presets: c.samplingPresets,
            shape: c.shape, warm: c.weightWarm(), media: c.media(),
            drafts: c.drafting ? Qwen4Chat.drafts : 0,
            headed: c.engine.headed,
            cost: PagedStore.cost(c.engine.stores))
    }

    static func qwen(_ path: String) throws -> Mind {
        let c = try QwenMetalChat(ggufPath: path)
        c.loadDrafters()
        let backend = c.backend()
        return Mind(
            backend: backend, template: c.chatTemplate,
            vocab: c.tokenizer.vocabCount, presets: c.samplingPresets,
            shape: c.shape,
            warm: c.weightWarm(drafting: c.engine.mtpReady),
            media: c.media(), drafts: c.mtpDrafts, headed: false,
            cost: PagedStore.cost(c.engine.stores))
    }
}
