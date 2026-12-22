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
    package let cost: MemoryCost

    init<C: Fronted>(_ c: C) throws {
        let f = c.shared, e = c.engine, head = c.headCount
        try ChatWire.check(f.template, file: c.file.file)
        backend  = Lane(engine: e, tokenizer: f.tokens)
        template = f.template
        vocab    = f.vocab
        presets  = f.presets
        shape    = f.shape
        warm     = WeightWarm(c.file, drafting: head > 0)
        drafts   = max(head, e.spool.look.lookup?.longest ?? 0)
        headed   = head > 0
        cost     = MemoryCost.of(e, weights: warm.bytes)
        media    = try c.senses()
    }
}

package enum ModelKind {
    case gemma, inkling, qwen4, qwen, muse

    package var headDrafts: Int {
        let out: Int
        switch self {
        case .gemma: out = Gemma4MetalEngine.earnedWidth
        case .inkling: out = InklingChat.headDrafts
        case .qwen4: out = Qwen4Chat.drafts
        case .qwen: out = 2
        case .muse: out = MuseMetalEngine.width
        }
        return out
    }
}

public enum Family {

    typealias Load = @Sendable (String) throws -> Mind

    static let loads: [String: Load] = [
        Gemma4Model.architecture: { path in
            try gemma(GemmaChat(ggufPath: path))
        },
        InklingModel.architecture: { path in
            try Mind(InklingChat(ggufPath: path))
        },
        Qwen4Chat.architecture: { path in
            try Mind(Qwen4Chat(ggufPath: path))
        },
        QwenMetalChat.hybrid: qwen,
        QwenMetalChat.dense: qwen,
        MuseModel.architecture: { path in
            try Mind(MuseChat(ggufPath: path))
        },
    ]

    package static func architecture(_ path: String) -> String {
        (try? GGUF(path: path))?.string("general.architecture") ?? ""
    }

    public static func load(_ path: String) throws -> Mind {
        let g = try GGUF(path: path)
        let name = try HeaderKey.text(g, "general.architecture")
        let load = loads[name]
        if load == nil { throw stranger(g, name) }
        return try load!(path)
    }

    private static func stranger(_ g: GGUF, _ name: String) -> GGUFErr {
        .parse("the model file \(g.file) has the architecture \(name), "
               + "which no engine runs")
    }

    package static func kind(_ path: String) throws -> ModelKind {
        let g = try GGUF(path: path)
        let name = try HeaderKey.text(g, "general.architecture")
        let out: ModelKind
        switch name {
        case Gemma4Model.architecture: out = .gemma
        case InklingModel.architecture: out = .inkling
        case Qwen4Chat.architecture: out = .qwen4
        case QwenMetalChat.hybrid, QwenMetalChat.dense: out = .qwen
        case MuseModel.architecture: out = .muse
        default: throw stranger(g, name)
        }
        return out
    }

    package static func presets(_ path: String) throws -> SamplingPresets {
        try SamplingPresets.require(gguf: GGUF(path: path), path: path)
    }

    package static func wire(_ path: String) throws -> WireFacts {
        let g = try GGUF(path: path)
        let tokens: any Tokenizing
        switch try kind(path) {
        case .gemma: tokens = try GemmaTokenizer(gguf: g)
        case .inkling, .qwen4, .qwen, .muse:
            tokens = try Tokenizer(gguf: g)
        }
        let template = g.string("tokenizer.chat_template") ?? ""
        return WireFacts(tokens: tokens, template: template,
                         header: ChatWire.derive(template).header)
    }

    package static func gemma(_ c: GemmaChat) throws -> Mind {
        try Mind(GemmaMetalChat(chat: c, engine: Gemma4MetalEngine(c.model)))
    }

    private static func qwen(_ path: String) throws -> Mind {
        let c = try QwenMetalChat(ggufPath: path)
        c.loadDrafters()
        return try Mind(c)
    }
}
