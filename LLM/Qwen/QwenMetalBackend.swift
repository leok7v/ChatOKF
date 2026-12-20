import Foundation

package struct QwenMetalChat: QwenFronted {
    package let engine: QwenMetalEngine
    package let front: QwenFront

    package init(ggufPath: String, pageP: Int = 512) throws {
        let m = try QwenModel(path: ggufPath)
        engine = try QwenMetalEngine(m, pageP: pageP)
        front = try QwenFront(m.gguf, path: ggufPath)
        engine.visionMerge = try front.merge(engine.ctx.matrixUnits)
    }

    package var matrixUnits: Bool { engine.ctx.matrixUnits }

    // Everything in an mmproj serves the eye, so the file size IS the tower's.

    static func eye(_ mmproj: String?) -> [ModelShape.Tower] {
        var out: [ModelShape.Tower] = []
        if let mmproj,
           let size = (try? FileManager.default
               .attributesOfItem(atPath: mmproj))?[.size] as? Int {
            out.append(ModelShape.Tower(name: "vision", bytes: size))
        }
        return out
    }

    static func mmprojBeside(_ path: String) -> String? {
        let dir = (path as NSString).deletingLastPathComponent
        let names = (try? FileManager.default
            .contentsOfDirectory(atPath: dir)) ?? []
        return names
            .first { n in n.contains("mmproj")
                && (n.hasSuffix(".ggxf") || n.hasSuffix(".gguf")) }
            .map { n in dir + "/" + n }
    }

    package var mtpDrafts: Int {
        Flags.int("mtp-drafts") ?? engine.ctx.draftCount
    }

    package static let lookup = (longest: 31, shortest: 16)

    package func loadDrafters() {
        engine.loadMTP(drafts: mtpDrafts)
        if Flags.on("lookup") {
            engine.loadLookup(
                NgramLookup(longest: QwenMetalChat.lookup.longest,
                            shortest: QwenMetalChat.lookup.shortest),
                stops: tokenizer.eosIds)
        }
    }

    static let hybrid = "qwen35"
    static let dense = "qwen3"

    var file: GGUF { engine.model.gguf }

    var headCount: Int { engine.mtpReady ? mtpDrafts : 0 }

    package func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

}

package protocol QwenFronted {
    var front: QwenFront { get }
    var matrixUnits: Bool { get }
}

package extension QwenFronted {
    var tokenizer: Tokenizer { front.tokenizer }
    var chatTemplate: String { front.template }
    var samplingPresets: SamplingPresets { front.presets }
    var mmprojPath: String? { front.mmproj }
    var shape: ModelShape { front.shape }

    func media() -> QwenMedia? {
        let ids = tokenizer.encode("<|image_pad|>", addSpecial: true)
        var out: QwenMedia? = nil
        if let mmproj = mmprojPath, matrixUnits, ids.count == 1 {
            out = QwenMedia(mmproj: mmproj, tokenizer: tokenizer, pad: ids[0])
        }
        return out
    }
}

extension QwenFronted {

    var shared: Front {
        Front(tokens: tokenizer, template: chatTemplate,
              presets: samplingPresets, vocab: tokenizer.vocabCount,
              shape: shape)
    }

    func senses() -> (any Senses)? { media() }
}

extension QwenMetalChat: Fronted {}

extension Qwen4Chat: Fronted {}

package struct QwenFront {
    let tokenizer: Tokenizer
    let template: String
    let presets: SamplingPresets
    let mmproj: String?
    let shape: ModelShape

    init(_ g: GGUF, path: String) throws {
        var tok = try Tokenizer(gguf: g)
        tok.addStops(Tokenizer.stopIds(besideSet: URL(
            fileURLWithPath: path).deletingLastPathComponent()))
        tokenizer = tok
        template = g.string("tokenizer.chat_template")
            ?? QwenChat.fallbackTemplate
        presets = try SamplingPresets.require(gguf: g, path: path)
        let inside = g.int("clip.vision.block_count") != nil
        mmproj = inside ? path : QwenMetalChat.mmprojBeside(path)
        shape = ModelShape(
            gguf: g, sidecars: inside ? [] : QwenMetalChat.eye(mmproj),
            eyeFile: inside ? nil : mmproj.flatMap { p in try? GGUF(path: p) })
    }

    func merge(_ matrix: Bool) throws -> Int? {
        var out: Int? = nil
        if let mmproj, matrix {
            out = try QwenViTConfig(mmprojPath: mmproj).merge
        }
        return out
    }
}
