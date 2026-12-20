import Foundation

package struct InklingChat: Fronted {
    package let engine: InklingMetal
    package let tokenizer: Tokenizer
    package let chatTemplate: String
    package let samplingPresets: SamplingPresets
    package let headed: Bool

    package static let margin = 64
    package static let drafts = 30
    package static let headDrafts = 3
    package static let headFloor: Float = 0.7
    package static let halfBelow = 32 << 30

    package static func half(ram: Int) -> Bool { ram <= InklingChat.halfBelow }

    package static var half: Bool { half(ram: Machine.memory) }

    package static func room(_ path: String) throws -> Int {
        let key = InklingModel.architecture + ".context_length"
        return try HeaderKey.need(GGUF(path: path), key) + InklingChat.margin
    }

    package var vocabCount: Int { tokenizer.vocabCount }

    package var shape: ModelShape {
        let base = ModelShape(gguf: engine.model.gguf)
        return ModelShape(
            towers: base.towers,
            trainedContext: engine.capacity - InklingChat.margin,
            embedding: engine.cfg.nEmbd, eye: base.eye,
            textWeights: base.textWeights)
    }

    package init(ggufPath: String, capacity: Int? = nil) throws {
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
        samplingPresets = try SamplingPresets.require(gguf: g,
                                                      path: ggufPath)
        let looks = Flags.on("lookup") && engine.ctx.inklingLookup
        if looks {
            engine.loadLookup(NgramLookup(longest: InklingChat.drafts),
                              stops: tokenizer.eosIds)
        }
        let head = Flags.on("inkling-head") && engine.ctx.inklingLookup
            ? InklingChat.head(of: ggufPath) : nil
        let made = engine
        headed = try head.map { file in
            try InklingChat.armed(made, head: file, own: file == ggufPath)
        } ?? false
    }

    static func armed(_ engine: InklingMetal, head file: String,
                      own: Bool) throws -> Bool {
        var out = false
        do {
            try engine.loadHead(path: file, drafts: InklingChat.headDrafts)
            engine.head?.floor = InklingChat.headFloor
            engine.narrowed = MetalEnc.narrowMax
            out = true
        } catch let error where !own {
            Diag.shared.report("[inkling] the head file \(file) beside the "
                + "model does not load, the model runs with no head: "
                + "\(error)")
        }
        return out
    }

    package static func head(of path: String) -> String? {
        InklingDraft.holdsHead(path: path) ? path : head(beside: path)
    }

    package static func head(beside path: String) -> String? {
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

    package func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

    var file: GGUF { engine.model.gguf }

    var shared: Front {
        Front(tokens: tokenizer, template: chatTemplate,
              presets: samplingPresets, vocab: vocabCount, shape: shape)
    }

    var headCount: Int { headed ? InklingChat.headDrafts : 0 }

    func senses() throws -> (any Senses)? { try media() }

    package func media() throws -> InklingMedia? {
        let g = engine.model.gguf
        let pads = tokenizer.encode(InklingMedia.pad, addSpecial: true)
        var out: InklingMedia? = nil
        if g.string("clip.vision.projector_type") == InklingMedia.projector,
           engine.ctx.matrixUnits, pads.count == 1 {
            let last = try g.tensor("mm.2.weight")
            if last.dims[1] != engine.cfg.nEmbd {
                throw GGUFErr.parse("the projector \(last.name) of \(g.file) "
                    + "does not end at the text width")
            }
            out = InklingMedia(engine: engine, pad: pads[0])
        }
        return out
    }
}
