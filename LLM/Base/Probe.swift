import Foundation

public struct ProfileRow: Sendable {
    public let kernel: String
    public let tensor: String
    public let bytes: Int
    public let ms: Double
}

public typealias Tap = (String, Int, [Float]) -> Void

public protocol Profiled: Loom {
    func profiled(_ ids: [Int32]) -> [ProfileRow]
}

public protocol Tapped: Loom {
    func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float]
}

public protocol Timed: Loom {
    func drainHost() -> [String: Double]
}

protocol Copying: Steps {
    static var longest: Int { get }
    func loadLookup(_ l: NgramLookup, stops: Set<Int32>)
}

public struct Subject {
    public let lane: Lane
    public let template: String
    public let vocab: Int
    public let presets: SamplingPresets
}

public struct Drafter {
    public let head: Bool
    public let drafts: Int?
    public let file: String?
    public let longest: Int?
    public let shortest: Int?

    public init(head: Bool, drafts: Int?, file: String?, longest: Int?,
                shortest: Int?) {
        self.head = head
        self.drafts = drafts
        self.file = file
        self.longest = longest
        self.shortest = shortest
    }
}

public enum Probe {

    public static func tokenizer(_ path: String) throws -> any Tokenizing {
        let g = try GGUF(path: path)
        let out: any Tokenizing
        if Family.architecture(path) == Gemma4Model.architecture {
            out = try GemmaTokenizer(gguf: g)
        } else {
            out = try Tokenizer(gguf: g)
        }
        return out
    }

    private static func fronted(_ engine: any Loom, _ g: GGUF,
                                _ path: String) throws -> Subject {
        let tok = try Tokenizer(gguf: g)
        return Subject(lane: Lane(engine: engine, tokenizer: tok),
                       template: g.string("tokenizer.chat_template") ?? "",
                       vocab: tok.vocabCount,
                       presets: SamplingPresets.require(gguf: g, path: path))
    }

    private static func fronted(_ c: GemmaChat, _ lane: Lane) -> Subject {
        Subject(lane: lane, template: c.chatTemplate, vocab: c.vocabCount,
                presets: c.samplingPresets)
    }

    public static func reference(_ path: String) throws -> Subject {
        let out: Subject
        switch Family.architecture(path) {
        case Gemma4Model.architecture:
            let c = try GemmaChat(ggufPath: path)
            out = fronted(c, c.backend())
        case InklingModel.architecture:
            let e = try InklingEngine(path: path)
            out = try fronted(e, e.model.gguf, path)
        case Qwen4Chat.architecture:
            let m = try QwenModel(path: path)
            out = try fronted(Qwen4Engine(m), m.gguf, path)
        default:
            let c = try QwenChat(ggufPath: path)
            out = Subject(lane: c.backend(), template: c.chatTemplate,
                          vocab: c.tokenizer.vocabCount,
                          presets: c.samplingPresets)
        }
        return out
    }

    public static func drafting(_ path: String,
                                _ d: Drafter) throws -> Subject {
        let made: (subject: Subject, headed: Bool)
        switch Family.architecture(path) {
        case Gemma4Model.architecture: made = try gemma(path, d)
        case InklingModel.architecture: made = try inkling(path, d)
        case Qwen4Chat.architecture: made = try qwen4(path, d)
        default: made = try qwen(path, d)
        }
        let copies = made.subject.lane.engine as? any Copying
        if d.head && !made.headed {
            throw EngineError.missingModel("the draft head of \(path)")
        }
        if !d.head && copies == nil {
            throw EngineError.missingModel("a lookup in this engine")
        }
        if !d.head, let copies {
            arm(copies, d, stops: made.subject.lane.eosIds)
        }
        return made.subject
    }

    private static func arm<E: Copying>(_ e: E, _ d: Drafter,
                                        stops: Set<Int32>) {
        e.loadLookup(
            NgramLookup(longest: min(d.longest ?? E.longest, E.longest),
                        shortest: d.shortest
                            ?? QwenMetalChat.lookup.shortest),
            stops: stops)
    }

    private static func gemma(_ path: String, _ d: Drafter) throws
        -> (Subject, Bool) {
        let c = try GemmaChat(ggufPath: path)
        let wide = d.drafts ?? Gemma4MetalEngine.earnedWidth
        let e = try Gemma4MetalEngine(c.model, drafts: d.head ? wide : 1)
        return (fronted(c, c.backend(e)), e.hasAssist)
    }

    private static func inkling(_ path: String, _ d: Drafter) throws
        -> (Subject, Bool) {
        let e = try InklingMetal(path: path,
                                 capacity: try InklingChat.room(path),
                                 half: InklingChat.half)
        let file = d.head ? d.file ?? InklingChat.head(of: path) : nil
        if let file {
            try e.loadHead(path: file,
                           drafts: d.drafts ?? InklingChat.headDrafts)
            e.head?.floor = InklingChat.headFloor
            e.narrowed = MetalEnc.narrowMax
        }
        return (try fronted(e, e.model.gguf, path), file != nil)
    }

    private static func qwen4(_ path: String, _ d: Drafter) throws
        -> (Subject, Bool) {
        let m = try QwenModel(path: path)
        let e = try Qwen4MetalEngine(m)
        e.heads = d.head
        return (try fronted(e, m.gguf, path), e.headed)
    }

    private static func qwen(_ path: String, _ d: Drafter) throws
        -> (Subject, Bool) {
        let c = try QwenMetalChat(ggufPath: path)
        if d.head { c.engine.loadMTP(drafts: d.drafts ?? 2) }
        return (Subject(lane: c.backend(), template: c.chatTemplate,
                        vocab: c.tokenizer.vocabCount,
                        presets: c.samplingPresets), c.engine.mtpReady)
    }
}

private func walked(_ ids: [Int32],
                    _ step: (Int, Int) -> [Float]) -> [Float] {
    var hidden: [Float] = []
    for (i, id) in ids.enumerated() { hidden = step(Int(id), i) }
    return hidden
}

extension QwenEngine: Tapped {
    public func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, p in forward(token: t, pos: p, tap: tap) })
    }
}

extension Gemma4Engine: Tapped {
    public func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, p in forward(token: t, pos: p, tap: tap) })
    }
}

extension Qwen4Engine: Tapped {
    public func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, _ in step(Int32(t), tap: tap) })
    }
}

extension InklingEngine: Tapped {
    public func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        self.tap = tap
        let out = logits(walked(ids) { t, _ in forward(token: t) })
        self.tap = nil
        return out
    }
}

extension InklingMetal: Tapped {
    public func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        self.tap = tap
        for at in stride(from: 0, to: ids.count, by: width) {
            forward(tokens: ids[at ..< min(ids.count, at + width)])
        }
        let out = logits()
        self.tap = nil
        return out
    }
}

extension QwenMetalEngine: Profiled {
    public func profiled(_ ids: [Int32]) -> [ProfileRow] {
        (ids.count == 1 ? profileDecode(ids[0]) : []).map { r in
            ProfileRow(kernel: r.kernel, tensor: r.tensor, bytes: r.bytes,
                       ms: r.ms)
        }
    }
}

extension Qwen4MetalEngine: Profiled {}

extension InklingMetal: Profiled {
    public func profiled(_ ids: [Int32]) -> [ProfileRow] {
        flush()
        profile = [:]
        forward(tokens: ids[...])
        _ = logits()
        let out = (profile ?? [:]).sorted { a, b in a.key < b.key }
            .map { name, seconds in
                ProfileRow(kernel: name, tensor: "", bytes: 0,
                           ms: seconds * 1000)
            }
        profile = nil
        return out
    }
}

extension Qwen4MetalEngine: Timed {
    public func drainHost() -> [String: Double] {
        let out = hostMs
        clearHost()
        return out
    }
}

extension InklingMetal: Timed {
    public func drainHost() -> [String: Double] {
        let out = (split ?? [:]).mapValues { seconds in seconds * 1000 }
        split = [:]
        return out
    }
}

extension QwenMetalEngine: Copying {
    static var longest: Int { QwenMetalChat.lookup.longest }
}

extension Qwen4MetalEngine: Copying {
    static var longest: Int { Qwen4Chat.drafts }
}

extension InklingMetal: Copying {
    static var longest: Int { InklingChat.drafts }
}
