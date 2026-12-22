import XCTest
@testable import LLM

func fixture(_ path: String) -> URL {
    URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("fixtures/" + path)
}

func pinned(_ url: URL, _ got: String) throws -> String? {
    let old = try? String(contentsOf: url, encoding: .utf8)
    if old == nil {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try Data(got.utf8).write(to: url)
        XCTFail("WROTE \(url.path), run again to compare")
    }
    return old
}

let fixtureDay = Calendar.current.date(from: DateComponents(
    year: 2026, month: 12, day: 21, hour: 12)) ?? Date()

func firstDifference(_ got: String, _ want: String) -> String {
    let a = Array(got.utf8)
    let b = Array(want.utf8)
    var at = 0
    while at < a.count && at < b.count && a[at] == b[at] { at += 1 }
    let from = max(0, at - 40)
    let near = [a, b].map { bytes in
        String(decoding: bytes[min(from, bytes.count)
                               ..< min(bytes.count, at + 40)], as: UTF8.self)
    }
    return a == b ? "equal"
        : "at byte \(at) got [\(near[0])] and not [\(near[1])]"
}

extension ChatSession {
    init(backend: some Loom & Tokenizing, template: String, system: String,
         systemTail: String = "", vocabSize: Int,
         presets: SamplingPresets = .greedy, enableThinking: Bool = false,
         suppressReasoning: Bool = false, reasoningEffort: String? = nil,
         maxTokens: Int = .max, maxReasoning: Int = 0,
         softReasoningCap: Int = 0, overthink: Float = 0, seed: UInt64 = 0,
         runner: (any ToolRunner)? = nil,
         readGuard: (@Sendable () -> String?)? = nil,
         chatGuard: (@Sendable () -> String?)? = nil,
         shiftGuard: (@Sendable (Int) -> String?)? = nil,
         context: Int = 0, shift: ShiftMode = ChatSession.shiftKnob,
         readRate: Double = ReadBudget.defaultRate,
         conversation: UUID? = nil) {
        self.init(
            backend: Lane(engine: backend, tokenizer: backend),
            template: template, system: system, systemTail: systemTail,
            vocabSize: vocabSize, presets: presets,
            settings: ChatSettings(
                thinking: enableThinking, suppressed: suppressReasoning,
                effort: reasoningEffort, softCap: softReasoningCap,
                hardCap: maxReasoning, maxTokens: maxTokens, runner: runner,
                readRate: readRate),
            overthink: overthink, seed: seed,
            readGuard: readGuard, chatGuard: chatGuard,
            shiftGuard: shiftGuard, context: context,
            shift: shift, conversation: conversation)
    }
}

final class Tape: Loom, Tokenizing, @unchecked Sendable {
    let eosId: Int32
    var eosIds: Set<Int32> { [eosId] }
    var bosToken: String { "" }
    var vocabCount: Int { 256 }
    var softTokens: Bool { true }
    private let scripts: [[Int32]]
    private let bytesOf: [Int32: [UInt8]]
    private let commits: Int
    private var tape: [Int32] = []
    private var marked = 0
    private var round = -1
    private var cursor = 0
    private var decoding = false
    private var freshTurn = false
    private var serial = 0
    private var markSerial = -1
    private var last: Bookmark?
    private(set) var rewinds = 0
    private(set) var resets = 0
    private(set) var longest: [Int32] = []
    private var log: [String] = []
    var marks: Set<Int32> = []
    var controlIds: Set<Int32> { marks }
    var loseState = false
    var faultAt: Int? = nil
    var stopAt: Int? = nil
    var forwardOnly = false
    private(set) var decodes = 0
    private var failed = false
    private var halted = false
    var refusal: EngineError? { failed ? .stopped : nil }

    static let image: Int32 = 999
    static let audio: Int32 = 996
    static let boi: Int32 = 997
    static let eoi: Int32 = 998
    private static let junk: Int32 = 998
    private static let imEnd = "<|im_end|>"
    static let pad = [("<|image_pad|>", image)]
    static let gemma = [("<|image_pad|>", image), ("<|image|>", image)]
    static let soft = [("<|image|>", image), ("<|audio|>", audio)]
    private let markers: [(String, Int32)]

    static func chatml(picture: String = "<|image_pad|>") -> String {
        "{% for m in messages %}"
            + "<|im_start|>{{ m.role }}\n"
            + "{% if m.content is string %}{{ m.content }}{% else %}"
            + "{% for item in m.content %}"
            + "{% if item.type == 'image' %}" + picture
            + "{% elif item.type == 'text' %}{{ item.text }}{% endif %}"
            + "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
            + "{% if add_generation_prompt %}<|im_start|>assistant\n"
            + "{% endif %}"
    }

    private(set) var softCalls = 0
    private(set) var softRows = 0

    init(scripts: [[Int32]], vocab: [Int32: [UInt8]], eos: Int32 = -1,
         commits: Int = 0, markers: [(String, Int32)] = Tape.pad) {
        self.scripts = scripts
        self.bytesOf = vocab
        self.eosId = eos
        self.commits = commits
        self.markers = markers
    }

    var extendDelayMs: UInt64 = 0
    var reply: (@Sendable (String) -> [Int32])? = nil
    private var said: [Int32]? = nil

    func encode(_ text: String) -> [Int32] {
        encode(text, addSpecial: true)
    }

    private func marker(
        _ s: Substring
    ) -> (Range<Substring.Index>, Int32)? {
        var best: (Range<Substring.Index>, Int32)? = nil
        for (text, id) in markers {
            if let r = s.range(of: text),
               best == nil || r.lowerBound < best!.0.lowerBound {
                best = (r, id)
            }
        }
        return best
    }

    func encode(_ text: String, addSpecial: Bool) -> [Int32] {
        var out: [Int32] = []
        var rest = Substring(text)
        if eosId >= 0, rest.hasPrefix(Tape.imEnd) {
            out.append(eosId)
            rest = rest.dropFirst(Tape.imEnd.count)
        }
        while let hit = marker(rest) {
            out.append(contentsOf: rest[rest.startIndex ..< hit.0.lowerBound]
                .utf8.map { byte in Int32(byte) })
            out.append(hit.1)
            rest = rest[hit.0.upperBound...]
        }
        out.append(contentsOf: rest.utf8.map { byte in Int32(byte) })
        return out
    }

    func tokenBytes(_ id: Int32) -> [UInt8] {
        var out: [UInt8] = []
        if id >= 0 && id < 256 {
            out = [UInt8(id)]
        } else if let known = bytesOf[id] {
            out = known
        } else if id == Tape.junk {
            out = Array("~".utf8)
        } else if id == eosId {
            out = Array(Tape.imEnd.utf8)
        }
        return out
    }

    func decodeBytes(_ ids: [Int32]) -> [UInt8] {
        ids.flatMap { id in tokenBytes(id) }
    }

    func decode(_ ids: [Int32]) -> String { text(ids) }

    func text(_ ids: [Int32]) -> String {
        String(decoding: decodeBytes(ids), as: UTF8.self)
    }

    var kvText: String { text(tape) }

    var kvIds: [Int32] { tape }

    func drainLog() -> [String] {
        let out = log
        log = []
        return out
    }

    static func show(_ ids: [Int32]) -> String {
        var out = ""
        for id in ids {
            if id >= 0x20 && id < 0x7F && id != 0x5C && id != 0x7B {
                out.append(Character(Unicode.Scalar(UInt8(id))))
            } else if id == 0x0A {
                out += "\\n"
            } else if id >= 0 && id < 256 {
                out += String(format: "\\x%02x", id)
            } else {
                out += "{\(id)}"
            }
        }
        return out
    }

    var longestText: String { text(longest) }

    var pos: Int { tape.count }

    var position: Int { get async { tape.count } }

    private func grew() {
        if tape.count > longest.count { longest = tape }
    }

    func reset() {
        tape = []
        round += 1
        cursor = 1
        decoding = false
        freshTurn = false
        resets += 1
        log.append("reset")
    }

    var sampler: Sampler? {
        didSet {
            log.append(sampler.map { s in
                "sampler banned=\(s.banned.count) dry=\(s.dryBreakers.count) "
                    + "verbatim=\(s.verbatim) mask=\(s.logitMask != nil) "
                    + "overthink=\(s.overthinkLambda)"
            } ?? "sampler nil")
        }
    }

    private func script() -> [Int32] {
        said ?? (round >= 0 && round < scripts.count ? scripts[round] : [])
    }

    private func nextScripted() -> Int32 {
        let s = script()
        let out = cursor < s.count ? s[cursor] : eosId
        cursor += 1
        return out
    }

    func shouldStop() -> Bool { failed || halted }

    func requestStop() { halted = true }

    func extend(_ ids: [Int32]) -> Int32 {
        failed = false
        halted = false
        if extendDelayMs > 0 {
            Thread.sleep(forTimeInterval: Double(extendDelayMs) / 1000)
        }
        if freshTurn {
            round += 1
            cursor = 1
            decoding = false
            freshTurn = false
        }
        tape.append(contentsOf: ids)
        grew()
        if let reply {
            said = reply(text(tape))
            cursor = 1
            decoding = false
        }
        let s = script()
        let out = decoding ? nextScripted() : (s.isEmpty ? eosId : s[0])
        log.append("extend " + Tape.show(ids) + " -> "
                   + Tape.show([out]))
        return out
    }

    func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32 {
        softCalls += 1
        let feed = SoftFeed(soft)
        for id in ids where feed.row(id) != nil { softRows += 1 }
        return extend(ids)
    }

    private(set) var shifts = 0

    func shift(keep: Int, count: Int) -> Bool {
        tape.removeSubrange(keep ..< keep + count)
        marked = marked >= keep + count ? marked - count : marked
        shifts += 1
        log.append("shift \(keep) \(count)")
        slots.shift(keep: keep, count: count) { b in
            shifted(b, keep: keep, count: count)
        }
        return true
    }

    func shifted(_ slot: Int, keep: Int, count: Int) -> Bool {
        slots.get(slot) != nil
    }

    private func shifted(_ b: Bookmark, keep: Int,
                         count: Int) -> Bookmark? {
        var cut = b.tape
        var out: Bookmark? = nil
        if cut.count >= keep + count {
            cut.removeSubrange(keep ..< keep + count)
            out = Bookmark(
                serial: b.serial, tape: cut,
                marked: b.marked >= keep + count ? b.marked - count
                                                 : b.marked,
                mark: b.mark, fresh: b.fresh)
        }
        return out
    }

    func decode(_ token: Int32) -> Int32 {
        decodes += 1
        failed = decodes == faultAt
        halted = decodes == stopAt
        return failed ? eosId : laid(token)
    }

    private func laid(_ token: Int32) -> Int32 {
        tape.append(token)
        decoding = true
        let out = nextScripted()
        if out == eosId && commits > 0 {
            tape.append(eosId)
            for _ in 1 ..< max(commits, 1) { tape.append(Tape.junk) }
        }
        grew()
        log.append("decode " + Tape.show([token]) + " -> "
                   + Tape.show([out]))
        return out
    }

    struct Bookmark: Sendable {
        let serial: Int
        let tape: [Int32]
        let marked: Int
        let mark: Int
        let fresh: Bool
    }

    func bookmark() -> Bookmark {
        serial += 1
        let b = Bookmark(serial: serial, tape: tape, marked: marked,
                         mark: markSerial, fresh: freshTurn)
        last = b
        freshTurn = true
        log.append("save \(tape.count)")
        return b
    }

    func retain(from position: Int) {
        if let b = last {
            freshTurn = b.fresh
            markSerial = b.serial
            log.removeLast()
        }
        marked = tape.count
        log.append("mark \(marked)")
    }

    func restore(_ b: Bookmark) {
        if b.serial == markSerial {
            rewinds += 1
            tape = Array(tape.prefix(marked))
            round += 1
            cursor = 1
            decoding = false
            freshTurn = false
            log.append("rewind \(tape.count)")
        } else {
            tape = b.tape
            marked = b.marked
            markSerial = b.mark
            log.append("load \(tape.count)")
        }
    }

    private var slots = Slots<Bookmark>()

    func mark() -> Int {
        let at = tape.count
        return slots.put(bookmark(), at: at)
    }

    func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }

    func hold(_ kept: [Int]) { slots.keep(kept) }

    func restorable(_ slot: Int) -> Bool {
        slots.get(slot).map { b in
            !forwardOnly || b.tape.count <= tape.count
        } ?? false
    }

    private struct Blob: Codable { let tape: [Int32]; let marked: Int }

    private func write(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try JSONBytes.reproducible(Blob(tape: tape, marked: marked))
            .write(to: dir.appendingPathComponent("state.bin"))
    }

    func attach(_ dir: URL) throws {
        let file = dir.appendingPathComponent("state.bin")
        if let data = try? Data(contentsOf: file) {
            let b = try JSONDecoder().decode(Blob.self, from: data)
            tape = loseState ? [] : b.tape
            marked = loseState ? 0 : b.marked
            log.append("resume \(tape.count)")
        }
    }

    func flush(_ dir: URL) throws {
        freshTurn = true
        try write(dir)
        log.append("park \(tape.count)")
    }

    func export(_ dir: URL) throws {
        freshTurn = true
        try write(dir)
        log.append("precook \(tape.count)")
    }
}
