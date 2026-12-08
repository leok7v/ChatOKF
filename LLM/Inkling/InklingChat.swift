import Foundation

public final class InklingBackend: EngineBackend<InklingMetal, Tokenizer>,
    @unchecked Sendable {

    public override func supportsSoftTokens() async -> Bool {
        engine.ctx.matrixUnits
    }

    public override func extendSoft(_ ids: [Int32],
                                    spans: [SoftSpan]) async throws -> Int32 {
        let feed = SoftFeed(spans)
        let out = engine.extend(ids, softAt: { id in feed.row(id) })
        if engine.shouldStop() { throw EngineError.stopped }
        return out
    }
}

public struct InklingChat {
    public let engine: InklingMetal
    public let tokenizer: Tokenizer
    public let chatTemplate: String
    public let samplingPresets: SamplingPresets
    public let drafting: Bool
    public let headed: Bool

    public static let least = 8192
    public static let reserve = 8 << 30
    public static let margin = 64
    public static let drafts = 30
    public static let headDrafts = 3
    public static let headFloor: Float = 0.7
    public static let halfBelow: UInt64 = 32 << 30

    public static var half: Bool {
        ProcessInfo.processInfo.physicalMemory <= InklingChat.halfBelow
    }

    public static func room(_ path: String) throws -> Int {
        let c = try InklingModel(path: path).cfg
        let whole = (0..<c.slots).filter { slot in
            c.full[slot < c.nLayer ? slot
                : c.loopStart + (slot - c.nLayer) % c.core]
        }.count
        let each = whole * c.kvDim * 2 * (InklingChat.half ? 2 : 4)
        let file = (try? FileManager.default.attributesOfItem(
            atPath: path)[.size] as? Int) ?? 0
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        let spare = max(0, ram - file - InklingChat.reserve) / 2
        var out = InklingChat.least
        while out * 2 * each <= spare { out *= 2 }
        return out
    }

    public var vocabCount: Int { tokenizer.vocabCount }

    public var shape: ModelShape {
        let base = ModelShape(gguf: engine.model.gguf)
        return ModelShape(
            towers: base.towers,
            trainedContext: engine.capacity - InklingChat.margin,
            embedding: engine.cfg.nEmbd, eye: base.eye,
            textWeights: base.textWeights)
    }

    public func weightWarm(drafting: Bool) -> WeightWarm {
        WeightWarm(engine.model.gguf, drafting: drafting)
    }

    public init(ggufPath: String, capacity: Int? = nil) throws {
        engine = try InklingMetal(
            path: ggufPath,
            capacity: try capacity ?? InklingChat.room(ggufPath),
            half: InklingChat.half)
        let g = engine.model.gguf
        tokenizer = try Tokenizer(gguf: g)
        let template = g.string("tokenizer.chat_template")
        if template == nil {
            throw GGUFErr.parse("\(ggufPath) has no chat template")
        }
        chatTemplate = template!
        samplingPresets = SamplingPresets.require(gguf: g, path: ggufPath)
        let looks = Flags.on("lookup") && engine.ctx.inklingLookup
        if looks {
            engine.loadLookup(NgramLookup(longest: InklingChat.drafts),
                              stops: tokenizer.eosIds)
        }
        let head = Flags.on("inkling-head") && engine.ctx.inklingLookup
            ? InklingChat.head(of: ggufPath) : nil
        if let head {
            try engine.loadHead(path: head, drafts: InklingChat.headDrafts)
            engine.head?.floor = InklingChat.headFloor
            engine.narrowed = MetalEnc.narrowMax
        }
        drafting = looks || head != nil
        headed = head != nil
    }

    public static func head(of path: String) -> String? {
        InklingDraft.holdsHead(path: path) ? path : head(beside: path)
    }

    public static func head(beside path: String) -> String? {
        let dir = (path as NSString).deletingLastPathComponent
        let names = (try? FileManager.default.contentsOfDirectory(
            atPath: dir)) ?? []
        let found = names.sorted().map { name in
            (dir as NSString).appendingPathComponent(name)
        }.filter { file in
            file != path && ["gguf", "ggxf"].contains(
                (file as NSString).pathExtension)
                && InklingDraft.isDraft(path: file)
        }
        return found.first
    }

    public func backend() -> InklingBackend {
        InklingBackend(engine: engine, tokenizer: tokenizer)
    }

    public func media() -> InklingMedia? {
        let g = engine.model.gguf
        let pads = tokenizer.encode(InklingMedia.pad, addSpecial: true)
        var out: InklingMedia? = nil
        if g.string("clip.vision.projector_type") == InklingMedia.projector,
           engine.ctx.matrixUnits, pads.count == 1 {
            precondition(g.tensor("mm.2.weight").dims[1] == engine.cfg.nEmbd,
                         "the projector does not end at the text width")
            out = InklingMedia(engine: engine, pad: pads[0])
        }
        return out
    }
}
