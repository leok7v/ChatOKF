import Foundation

public struct QwenMetalChat: QwenFronted {
    public let engine: QwenMetalEngine
    public let front: QwenFront

    public init(ggufPath: String, pageP: Int = 512) throws {
        let m = try QwenModel(path: ggufPath)
        engine = try QwenMetalEngine(m, pageP: pageP)
        front = try QwenFront(m.gguf, path: ggufPath)
        engine.visionMerge = try front.merge(engine.ctx.matrixUnits)
    }

    public var matrixUnits: Bool { engine.ctx.matrixUnits }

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

    public var mtpDrafts: Int {
        Flags.int("mtp-drafts") ?? engine.ctx.draftCount
    }

    public static let lookup = (longest: 31, shortest: 16)

    public func loadDrafters() {
        engine.loadMTP(drafts: mtpDrafts)
        if Flags.on("lookup") {
            engine.loadLookup(
                NgramLookup(longest: QwenMetalChat.lookup.longest,
                            shortest: QwenMetalChat.lookup.shortest),
                stops: tokenizer.eosIds)
        }
    }

    public func weightWarm(drafting: Bool) -> WeightWarm {
        WeightWarm(engine.model.gguf, drafting: drafting)
    }

    public func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

}

public protocol QwenFronted {
    var front: QwenFront { get }
    var matrixUnits: Bool { get }
}

public extension QwenFronted {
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

public struct QwenFront {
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
        presets = SamplingPresets.require(gguf: g, path: path)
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
