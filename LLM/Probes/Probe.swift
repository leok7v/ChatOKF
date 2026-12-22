import Foundation
import LLM

protocol Copying: Steps {
    static var longest: Int { get }
    func loadLookup(_ l: NgramLookup, stops: Set<Int32>)
}

package struct Subject {
    package let lane: Lane
    package let template: String
    package let vocab: Int
    package let presets: SamplingPresets
}

package struct Drafter {
    package let head: Bool
    package let drafts: Int?
    package let file: String?
    package let longest: Int?
    package let shortest: Int?

    package init(head: Bool, drafts: Int?, file: String?, longest: Int?,
                shortest: Int?) {
        self.head = head
        self.drafts = drafts
        self.file = file
        self.longest = longest
        self.shortest = shortest
    }
}

package enum Probe {

    package static func tokenizer(_ path: String) throws -> any Tokenizing {
        try Family.wire(path).tokens
    }

    private static func fronted(_ engine: any Loom,
                                _ path: String) throws -> Subject {
        let wire = try Family.wire(path)
        return Subject(lane: Lane(engine: engine, tokenizer: wire.tokens),
                       template: wire.template,
                       vocab: wire.tokens.vocabCount,
                       presets: try Family.presets(path))
    }

    private static func fronted(_ c: GemmaChat, _ lane: Lane) -> Subject {
        Subject(lane: lane, template: c.chatTemplate, vocab: c.vocabCount,
                presets: c.samplingPresets)
    }

    package static func reference(_ path: String) throws -> Subject {
        let out: Subject
        switch try Family.kind(path) {
        case .gemma:
            let c = try GemmaChat(ggufPath: path)
            out = fronted(c, c.backend())
        case .inkling:
            out = try fronted(InklingEngine(path: path), path)
        case .qwen4:
            out = try fronted(Qwen4Engine(QwenModel(path: path)), path)
        case .muse:
            out = try fronted(MuseEngine(path: path), path)
        case .qwen:
            let c = try QwenChat(ggufPath: path)
            out = Subject(lane: c.backend(), template: c.chatTemplate,
                          vocab: c.tokenizer.vocabCount,
                          presets: c.samplingPresets)
        }
        return out
    }

    package static func drafting(_ path: String,
                                _ d: Drafter) throws -> Subject {
        let made: (subject: Subject, headed: Bool)
        let kind = try Family.kind(path)
        let wide = d.drafts ?? kind.headDrafts
        switch kind {
        case .gemma: made = try gemma(path, d, wide)
        case .inkling: made = try inkling(path, d, wide)
        case .qwen4: made = try qwen4(path, d)
        case .qwen: made = try qwen(path, d, wide)
        case .muse: made = try muse(path, d, wide)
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

    private static func gemma(_ path: String, _ d: Drafter,
                              _ wide: Int) throws -> (Subject, Bool) {
        let c = try GemmaChat(ggufPath: path)
        let e = try Gemma4MetalEngine(c.model, drafts: d.head ? wide : 1)
        return (fronted(c, c.backend(e)), e.hasAssist)
    }

    private static func inkling(_ path: String, _ d: Drafter,
                                _ wide: Int) throws -> (Subject, Bool) {
        let e = try InklingMetal(path: path,
                                 capacity: try InklingChat.room(path),
                                 half: InklingChat.half)
        let file = d.head ? d.file ?? InklingChat.head(of: path) : nil
        if let file {
            try e.loadHead(path: file, drafts: wide)
            e.tune(.drafting)
        }
        return (try fronted(e, path), file != nil)
    }

    private static func muse(_ path: String, _ d: Drafter,
                             _ wide: Int) throws -> (Subject, Bool) {
        let e = try MuseMetalEngine(path: path, drafts: d.head ? wide : 0)
        return (try fronted(e, path), e.headed)
    }

    package static func drafter(_ path: String, drafts: Int?,
                                ids: (Lane) -> [Int32]) throws -> String {
        let lane = try reference(path).lane
        var out = "the CPU engine of \(path) gives no taps"
        if let trunk = lane.engine as? any Tapped {
            let head = try Family.reference(of: trunk)
            let count = drafts ?? head.size - 1
            var last: [Float] = []
            for id in ids(lane) {
                last = head.follow(id, on: trunk, behind: 0).logits
            }
            let anchor = Int32(Vectors.argmax(last))
            let drafted = head.draft(
                anchor: anchor, count: count,
                rows: drafts.map { n in n + 1 }, along: []).ids
            var greedy = [trunk.decode(anchor)]
            while greedy.count < count {
                greedy.append(trunk.decode(greedy[greedy.count - 1]))
            }
            let accepted = zip(drafted, greedy).prefix { a, b in a == b }
            out = "anchor \(anchor) greedy \(greedy) drafted \(drafted) "
                + "accepted \(accepted.count) of \(drafted.count)"
        }
        return out
    }

    private static func qwen4(_ path: String, _ d: Drafter) throws
        -> (Subject, Bool) {
        let e = try Qwen4MetalEngine(QwenModel(path: path))
        e.heads = d.head
        return (try fronted(e, path), e.headed)
    }

    private static func qwen(_ path: String, _ d: Drafter,
                             _ wide: Int) throws -> (Subject, Bool) {
        let c = try QwenMetalChat(ggufPath: path)
        if d.head { c.engine.loadMTP(drafts: wide) }
        return (Subject(lane: c.backend(), template: c.chatTemplate,
                        vocab: c.tokenizer.vocabCount,
                        presets: c.samplingPresets), c.engine.mtpReady)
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
