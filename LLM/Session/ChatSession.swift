import CryptoKit
import Foundation

final class GrammarGate: @unchecked Sendable {
    private let vocab: GrammarVocab
    private let structuralOnly: Bool
    var grammar: Grammar?
    // Armed IS "a live grammar exists", so no parallel flag can drift from it.
    var armed: Bool { grammar != nil }

    init(vocab: GrammarVocab, structuralOnly: Bool) {
        self.vocab = vocab
        self.structuralOnly = structuralOnly
    }

    func disarm() {
        grammar = nil
    }

    func mask(_ logits: inout [Float]) {
        if let g = grammar {
            g.maskLogits(vocab, &logits, structuralOnly: structuralOnly)
        }
    }
}

private final class Collected: @unchecked Sendable {
    private let lock = NSLock()
    private var acc = ""

    func add(_ s: String) -> Int {
        lock.lock()
        acc += s
        let n = acc.count
        lock.unlock()
        return n
    }

    var text: String {
        lock.lock()
        defer { lock.unlock() }
        return acc
    }
}

final class SeamFaults: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return n
    }

    func add(_ what: String) {
        lock.lock()
        n += 1
        lock.unlock()
        Diag.shared.report("seam: " + what)
    }
}

final class Claims: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return n
    }

    func add(_ delta: Int) {
        lock.lock()
        n += delta
        lock.unlock()
    }
}

final class TurnSignals: @unchecked Sendable {
    private let lock = NSLock()
    private var ending = false
    private var quick = false
    private var metrics = TurnMetrics(ctx: 0, thinkTokens: 0,
                                      contentTokens: 0)

    var endsThought: Bool {
        lock.lock()
        defer { lock.unlock() }
        return ending
    }

    var quickTurn: Bool {
        lock.lock()
        defer { lock.unlock() }
        return quick
    }

    var lastMetrics: TurnMetrics {
        lock.lock()
        defer { lock.unlock() }
        return metrics
    }

    func pressQuick() {
        lock.lock()
        ending = true
        quick = true
        lock.unlock()
    }

    func open() {
        lock.lock()
        ending = false
        quick = false
        lock.unlock()
    }

    func endedThought() {
        lock.lock()
        ending = false
        lock.unlock()
    }

    func publish(_ m: TurnMetrics) {
        lock.lock()
        metrics = m
        lock.unlock()
    }
}

public struct ToolRoundEvent: Sendable {
    public let round: Int
    public let name: String
    package let resolved: String?
    public let params: [ToolArg]
    public let look: ToolLook?
    public let call: RoundCall?
    public private(set) var outcome: ToolResult? = nil
    public private(set) var progress: ToolProgress? = nil

    init(_ round: Int, _ call: ToolCall, _ tool: Tool?, _ laying: RoundCall) {
        self.round = round
        self.call = tool?.policy.rounds.contains(.replayed) == true
            ? laying : nil
        name = call.functionName
        resolved = tool?.name
        params = call.params
        look = tool?.look
    }

    public var result: String? { outcome?.text }

    func ended(_ outcome: ToolResult) -> ToolRoundEvent {
        var out = self
        out.outcome = outcome
        return out
    }

    func at(_ progress: ToolProgress) -> ToolRoundEvent {
        var out = self
        out.progress = progress
        return out
    }
}

public actor ChatSession {
    private let backend: Lane
    private let template: String
    private let presets: SamplingPresets
    private let vocabSize: Int
    private let samplerSeed: UInt64
    private let overthinkTokens: Set<Int32>
    private let overthinkLambda: Float
    private let wireTokens: Set<Int32>
    private let bannedControl: Set<Int32>
    private let reasoningOpeners: Set<Int32>
    private var tools: [Tool] { current.settings.runner?.tools ?? [] }
    private var toolSpecs: [ToolSpec] { tools.map { tool in tool.spec } }
    private let conversation: UUID?
    private var turns = 0
    private var toolTurn = ToolContext()
    enum GrammarMode { case off, full, structural }
    private static let grammarMode: GrammarMode = {
        switch Flags.value("tool-grammar") {
        case "full", "1": return .full
        case "off", "0": return .off
        default: return .structural
        }
    }()
    static let digitsExempt = Flags.on("digit-exempt")
    static let budgetNote = Flags.value("reasoning-note") ?? ""
    static let dryMultiplier = Float(Flags.double("dry-multiplier") ?? 0.8)
    private var gate: GrammarGate?
    private var grammarVocab: GrammarVocab?
    private let toolDialectXML: Bool
    private let wire: ChatWire
    private let quietEffort: String?
    private let controlMarks: [UInt8: [[UInt8]]]
    private let openerId: Int32?
    static let maxReentries = 3
    static let maxInjects = maxReentries + 1
    static let nameSpan = 64
    private var logitTap: (@Sendable ([Float]) -> Void)?
    public static let stoppedAnswer = "[stopped by the user]"
    static let toolBudgetNudge =
        "You have reached the tool-call limit for this turn. Do not call any "
        + "more tools; answer the user now using the information you already "
        + "have."
    private var history: [AgentMessage]
    // Append-only mirror of the tokens in the KV up to the turn mark, so park,
    // resume and serialize can round-trip the sequence. Empty is fresh.
    private var committed: [Int32]
    private var pending: [Int32] = []
    private var systemMark = 0
    private var userMark: Mark?
    private let context: Int
    private let shiftMode: ShiftMode
    private var starts: [Start] = []

    public enum ShiftMode: String, Sendable { case exact, soft, off }

    public static let shiftKnob =
        ShiftMode(rawValue: Flags.value("shift") ?? "") ?? .exact

    struct Start: Codable {
        let at: Int
        let message: Int
        let tools: Int
    }
    private var softTurns = 0
    private var rows: [Rows] = []
    private var toolTokens = 0
    private var shed = 0

    struct Stretch: Codable {
        let at: Int
        let count: Int
        var end: Int { at + count }
    }

    struct Rows {
        let place: Stretch
        let spans: [SoftSpan]?
    }
    private var visionContext: Bool {
        softTurns > 0 || history.contains { m in m.contentParts != nil }
    }
    private var genStartsThink = false
    private var genLead = ""
    private let readGuard: (@Sendable () -> String?)?
    private let chatGuard: (@Sendable () -> String?)?
    public enum TurnOutcome: String, Sendable {
        case answered, stopped, answerless, memory
    }

    public static let memoryEnd = "memory"
    package static let contextEnd = "context"
    static let memoryEvery = 16
    static let rateEvery = 256

    struct Turn: Sendable {
        var settings: ChatSettings
        var rethink: (@Sendable (String) -> Void)?
        var metaTurn = false
        var stoppable: String? = nil
        var readFraction = 1.0
        var readStop = ""
        var turnSampler: Sampler? = nil
        var lastMetrics = TurnMetrics(ctx: 0, thinkTokens: 0,
                                      contentTokens: 0)
        var turnOutcome: TurnOutcome = .answered

        var meta: Turn {
            var out = self
            out.settings = settings.quiet
            out.rethink = nil
            out.metaTurn = true
            return out
        }

        mutating func open() {
            turnOutcome = .answered
            stoppable = nil
            readFraction = 1
            readStop = ""
        }
    }

    private let signals = TurnSignals()
    private var turn: Turn {
        didSet { signals.publish(turn.lastMetrics) }
    }
    private var aside: Turn?

    private var current: Turn {
        get { aside ?? turn }
        set {
            if aside == nil {
                turn = newValue
            } else {
                aside = newValue
            }
        }
    }

    public var turnOutcome: TurnOutcome { turn.turnOutcome }

    package var turnRolledBack: Bool { turnOutcome != .answered }
    public nonisolated var lastMetrics: TurnMetrics { signals.lastMetrics }
    private let systemStable: String
    private let systemTail: String
    private let clock: @Sendable () -> Date
    private var born: Date
    private var priming: Task<Void, Never>?
    private let shiftGuard: (@Sendable (Int) -> String?)?
    private var ceiling = 0

    public init(backend: Lane, template: String, system: String,
                systemTail: String = "", vocabSize: Int,
                presets: SamplingPresets = .greedy,
                settings: ChatSettings = ChatSettings(),
                overthink: Float = 0, seed: UInt64 = 0,
                readGuard: (@Sendable () -> String?)? = nil,
                chatGuard: (@Sendable () -> String?)? = nil,
                shiftGuard: (@Sendable (Int) -> String?)? = nil,
                breakers: Set<Int32>? = nil,
                grammarVocab: GrammarVocab? = nil, context: Int = 0,
                shift: ShiftMode = ChatSession.shiftKnob,
                conversation: UUID? = nil,
                clock: (@Sendable () -> Date)? = nil) {
        self.backend = backend
        let read = clock ?? { Flags.now() }
        self.clock = read
        self.born = read()
        self.conversation = conversation
        self.context = max(context, 0)
        self.shiftMode = shift
        self.readGuard = readGuard
        self.chatGuard = chatGuard
        self.shiftGuard = shiftGuard
        self.breakers = breakers
        self.grammarVocab = grammarVocab
        self.template = template
        let wire = ChatWire.derive(template)
        self.wire = wire
        self.openTag = Array(wire.toolCallOpen.utf8)
        self.closeTag = Array(wire.toolCallClose.utf8)
        self.thinkOpen = Array(wire.reasoningOpen.utf8)
        self.thinkClose = Array(wire.reasoningClose.utf8)
        self.toolDialectXML = template.contains("<function=")
        self.quietEffort = ChatSession.quiet(template)
        var marks: [UInt8: [[UInt8]]] = [:]
        for id in backend.controlIds {
            let spelled = backend.tokenBytes(id)
            if spelled.count > 1, let first = spelled.first {
                marks[first, default: []].append(spelled)
            }
        }
        self.controlMarks = marks.mapValues { list in
            list.sorted { a, b in a.count > b.count }
        }
        let opener = backend.encode(wire.reasoningOpen)
        self.openerId = opener.count == 1
            && backend.controlIds.contains(opener[0]) ? opener[0] : nil
        self.systemStable = system
        self.systemTail = systemTail
        self.presets = presets
        self.vocabSize = max(vocabSize, 1)
        self.turn = Turn(settings: settings)
        self.overthinkLambda = overthink
        self.samplerSeed = seed
        var markers: Set<Int32> = []
        if overthink != 0 {
            for marker in Sampler.overthinkMarkers {
                for variant in [marker, " " + marker] {
                    let ids = backend.encode(variant)
                    if ids.count == 1 { markers.insert(ids[0]) }
                }
            }
        }
        self.overthinkTokens = markers
        var specials: Set<Int32> = []
        for marker in wire.penaltyExemptCandidates {
            let ids = backend.encode(marker)
            if ids.count == 1 { specials.insert(ids[0]) }
        }
        for ch in "0123456789." where ChatSession.digitsExempt {
            let ids = backend.encode(String(ch))
            if ids.count == 1 { specials.insert(ids[0]) }
        }
        self.wireTokens = specials
        self.bannedControl = ChatSession.bannedControl(backend, template)
        var openers: Set<Int32> = []
        if wire.derivedReasoning, !wire.segmented,
           let first = backend.encode(wire.reasoningOpen).first {
            let text = String(decoding: backend.tokenBytes(first),
                              as: UTF8.self)
            if text.count >= 3, wire.reasoningOpen.hasPrefix(text) {
                openers.insert(first)
            }
        }
        self.reasoningOpeners = openers
        self.history = [AgentMessage(role: "system",
                                     content: system + systemTail)]
        self.committed = []
    }

    static func quiet(_ template: String) -> String? {
        let probe = [AgentMessage(role: "user", content: "x")]
        let plain = try? renderPrompt(
            template: template, messages: probe, tools: [],
            addGenerationPrompt: false, enableThinking: false)
        let none = try? renderPrompt(
            template: template, messages: probe, tools: [],
            addGenerationPrompt: false, enableThinking: false,
            reasoningEffort: "none")
        let heard = none.map { text in !text.isEmpty && text != plain }
        return heard == true ? "none" : nil
    }

    private func unmarked(_ b: [UInt8]) -> (kept: [UInt8], cut: Int) {
        var out: [UInt8] = []
        var cut = 0
        var i = 0
        while i < b.count {
            let found = controlMarks[b[i]]?.first { mark in
                i + mark.count <= b.count
                    && b[i ..< i + mark.count].elementsEqual(mark)
            }
            if let found {
                i += found.count
                cut += 1
            } else {
                out.append(b[i])
                i += 1
            }
        }
        return (out, cut)
    }

    private func clean(_ text: String) -> (text: String, cut: Int) {
        var pass = unmarked(Array(text.utf8))
        var cut = pass.cut
        while pass.cut > 0 {
            pass = unmarked(pass.kept)
            cut += pass.cut
        }
        return (cut > 0 ? String(decoding: pass.kept, as: UTF8.self) : text,
                cut)
    }

    func plain(_ text: String) -> String {
        let cleaned = clean(text)
        if cleaned.cut > 0 {
            Diag.shared.report("removed \(cleaned.cut) control token(s) "
                               + "from a text the model reads")
        }
        return cleaned.text
    }

    private func withoutMarks(_ message: AgentMessage) -> AgentMessage {
        var out = message
        out.content = clean(message.content).text
        out.name = message.name.map { name in clean(name).text }
        out.reasoning = message.reasoning.map { text in clean(text).text }
        out.contentParts = message.contentParts?.map { part in
            if case .text(let said) = part {
                return ContentPart.text(clean(said).text)
            }
            return part
        }
        out.toolCalls = message.toolCalls.map { call in
            AgentToolCall(
                name: clean(call.name).text,
                arguments: call.arguments.map { arg in
                    ToolArg(name: clean(arg.name).text,
                            typed: arg.typed.mapped { text in
                                clean(text).text
                            })
                })
        }
        return out
    }

    package var settings: ChatSettings { turn.settings }

    public var fresh: Bool { history.count == 1 && unanswered.isEmpty }

    @discardableResult
    public func apply(_ edit: @Sendable (inout ChatSettings) -> Void)
        -> Bool {
        let before = fresh ? precookStamp : ""
        var next = turn.settings
        edit(&next)
        if next.drafts != turn.settings.drafts {
            backend.useSpeculation(next.drafts)
        }
        turn.settings = next
        return fresh && precookStamp != before
    }

    static func bannedControl(_ backend: Lane,
                              _ template: String) -> Set<Int32> {
        let probe = [
            AgentMessage(role: "system", content: "s"),
            AgentMessage(role: "user", content: "u"),
            AgentMessage(role: "assistant", content: "a",
                         toolCalls: [AgentToolCall(
                             name: "f",
                             arguments: [ToolArg(name: "k", value: "v")])],
                         reasoning: "r"),
            AgentMessage(role: "tool", content: "t", name: "f"),
            AgentMessage(role: "user", content: "w"),
        ]
        var seen: Set<Int32> = []
        for thinking in [true, false] {
            let text = (try? renderPrompt(
                template: template, messages: probe, tools: [],
                addGenerationPrompt: true, enableThinking: thinking,
                reasoningEffort: nil, bosToken: backend.bosToken)) ?? ""
            seen.formUnion(backend.encode(text))
        }
        return backend.controlIds.subtracting(seen)
            .subtracting(backend.eosIds)
    }

    private func toolContext(_ question: String) -> ToolContext {
        var out = ToolContext()
        let sink = current.settings.trace
        turns += 1
        out.conversation = conversation
        out.turn = turns
        out.question = question
        out.budget = ReadBudget(rate: current.settings.readRate)
        out.report = { line in
            Diag.shared.report(.tools, line)
            let now = Date()
            sink?(TraceEvent(kind: .diag, t0: now, t1: now, ctx: -1,
                             tokens: 0, summary: String(line.prefix(80)),
                             text: line))
        }
        return out
    }

    package func setLogitTap(_ tap: (@Sendable ([Float]) -> Void)?) {
        logitTap = tap
    }

    package func supportsSoftTokens() async -> Bool {
        await backend.supportsSoftTokens()
    }

    private func trace(_ kind: TraceEvent.Kind, from t0: Date? = nil,
                       until t1: Date? = nil, ctx: Int = -1, tokens: Int = 0,
                       summary: String, text: String = "",
                       image: Data? = nil) {
        if let sink = current.settings.trace {
            let now = Date()
            sink(TraceEvent(kind: kind, t0: t0 ?? now, t1: t1 ?? now, ctx: ctx,
                            tokens: tokens, summary: summary, text: text,
                            image: image))
        }
    }

    public nonisolated func requestQuickAnswer() {
        signals.pressQuick()
    }

    static let quickSkip = "skipped: the user asked for the answer now. Do "
        + "not call any more tools; answer from what you already have."

    public nonisolated func requestStop() {
        backend.requestStop()
    }

    public func reset() async {
        unanswered = ""
        history = Array(history.prefix(1))
        committed = []
        pending = []
        systemMark = 0
        starts = []
        softTurns = 0
        rows = []
        toolTokens = 0
        shed = 0
        ceiling = 0
        attachmentCounts = [:]
        born = clock()
        await backend.reset()
        Diag.memory?("session reset")
        turn.lastMetrics = TurnMetrics(ctx: 0, thinkTokens: 0,
                                       contentTokens: 0)
        trace(.reset, ctx: 0, summary: "new chat")
    }

    package struct ChatContext: Sendable {
        let state: any BackendState
        let history: [AgentMessage]
        let committed: [Int32]
        let attachments: [String: Int]
        let rows: [Rows]
        let starts: [Start]
        let primed: Int
        let soft: Int
        let tools: Int
        let shed: Int
        let unanswered: String
        let born: Date
    }

    package func park() async throws -> ChatContext {
        try await toReply()
        return ChatContext(state: try await backend.saveState(),
                           history: history, committed: committed,
                           attachments: attachmentCounts, rows: rows,
                           starts: starts, primed: systemMark,
                           soft: softTurns, tools: toolTokens,
                           shed: shed, unanswered: unanswered, born: born)
    }

    package func resume(_ context: ChatContext) async throws {
        try await backend.loadState(context.state)
        history = context.history
        committed = context.committed
        pending = committed
        attachmentCounts = context.attachments
        rows = context.rows
        starts = context.starts
        systemMark = context.primed
        softTurns = context.soft
        toolTokens = context.tools
        shed = context.shed
        ceiling = 0
        unanswered = context.unanswered
        born = context.born
        try await markReply()
    }

    static let seamFaults = SeamFaults()
    package static var seamCount: Int { seamFaults.count }

    private func checkFed(_ want: [Int32], _ site: String) {
        let fed = backend.fed
        if fed != want {
            ChatSession.seamFaults.add(
                "\(site) fed \(fed.count) ids, want \(want.count)")
        }
    }

    private struct Mark {
        let state: any BackendState
        let ids: [Int32]
        let messages: Int
        let tools: Int
        let soft: Int
        let attachments: [String: Int]
        let unanswered: String
    }

    private func saveMark() async throws -> Mark {
        let ids = backend.fed
        return Mark(state: try await backend.checkpoint(), ids: ids,
                    messages: history.count, tools: toolTokens,
                    soft: softTurns, attachments: attachmentCounts,
                    unanswered: unanswered)
    }

    private func loadMark(_ mark: Mark) async throws {
        try await backend.rollback(mark.state)
    }

    private var kept: [Mark] = []

    private func declare() async {
        await backend.hold(([userMark].compactMap { m in m } + kept)
            .map { m in m.state })
    }

    private func markUser() async {
        userMark = try? await saveMark()
        await declare()
    }

    private func markReply() async throws {
        try await backend.mark()
        checkFed(committed, "mark")
    }

    private func toReply() async throws {
        pending = committed
        if backend.torn { try await restore() }
        _ = try await catchUp()
    }

    private func catchUp() async throws -> Int32 {
        var next = backend.eos
        let fed = backend.fed
        if ChatSession.common(fed, pending) < fed.count {
            try await restore()
        }
        let from = backend.fed.count
        if from < pending.count {
            next = try await again(Array(pending[from...]), at: from)
        }
        return next
    }

    private func held(_ from: Int, _ count: Int) -> [SoftSpan] {
        let met = rows.filter { r in
            r.place.at < from + count && r.place.end > from
        }
        let whole = met.allSatisfy { r in
            r.spans != nil && r.place.at >= from
                && r.place.end <= from + count
        }
        if !whole {
            Diag.shared.report("[chat] \(met.count) soft block(s) laid "
                + "again as text, the session holds no rows for them")
        }
        return whole ? met.flatMap { r in r.spans ?? [] } : []
    }

    private func again(_ ids: [Int32], at from: Int) async throws -> Int32 {
        let soft = held(from, ids.count)
        return soft.isEmpty ? try await backend.extend(ids)
            : try await backend.extendSoft(ids, spans: soft)
    }

    private func settle() async {
        await backend.settle(current.lastMetrics.stopToken)
        pending = backend.fed
    }

    static func common(_ a: [Int32], _ b: [Int32]) -> Int {
        var same = 0
        while same < a.count && same < b.count && a[same] == b[same] {
            same += 1
        }
        return same
    }

    private func restore() async throws {
        let fed = backend.fed
        let same = ChatSession.common(fed, pending)
        if !fed.isEmpty, let at = backend.markedAt, at <= same {
            try await backend.rewind()
            trace(.rewind, ctx: await backend.position,
                  summary: "rewind to turn mark")
        } else {
            let stale = await backend.position
            if stale > 0 {
                Diag.shared.report(
                    "RESET reprefill (history=\(history.count) msgs)")
                trace(.reset, ctx: 0,
                      summary: "fresh turn over stale state (\(stale) tok)")
            }
            await backend.reset()
        }
    }

    private struct ContextMeta: Codable {
        let stamp: String
        let committed: [Int32]
        let roles: [String]
        let contents: [String]
        let attachments: [String: Int]
        let bytes: Int?
        let primed: Int?
        let soft: Int?
        let tools: Int?
        let starts: [Start]?
        let places: [Stretch]?
        let unanswered: String?
        let shed: Int?
        let thoughts: [String?]?
        let born: Date?
    }

    public private(set) var lastSaved: (tokens: Int, bytes: Int)?

    public var committedCount: Int { committed.count }

    package var messageCount: Int { history.count }

    public var replayTokens: Int {
        max(0, committed.count - systemMark - toolTokens)
    }

    public var hasSoftTurns: Bool { softTurns > 0 }

    public private(set) var liveDir: URL?

    public func attach(live dir: URL) async throws {
        try await backend.attach(dir)
        liveDir = dir
    }

    public func detach() async {
        await backend.detach()
    }

    private func metaBytes(_ stamp: String) async throws -> Data {
        try JSONBytes.reproducible(ContextMeta(
            stamp: stamp, committed: committed,
            roles: history.map { m in m.role },
            contents: history.map { m in m.content },
            attachments: attachmentCounts,
            bytes: await backend.stateBytes, primed: systemMark,
            soft: softTurns, tools: toolTokens, starts: starts,
            places: rows.map { r in r.place }, unanswered: unanswered,
            shed: shed, thoughts: history.map { m in m.reasoning },
            born: born))
    }

    private static func readMeta(_ data: Data,
                                 stamp: String) -> ContextMeta? {
        let meta = try? JSONDecoder().decode(ContextMeta.self, from: data)
        return meta?.stamp == stamp ? meta : nil
    }

    private func adopt(_ meta: ContextMeta) async {
        var restored: [AgentMessage] = []
        for i in 0 ..< meta.roles.count {
            restored.append(AgentMessage(
                role: meta.roles[i], content: meta.contents[i],
                reasoning: meta.thoughts.flatMap { all in
                    i < all.count ? all[i] : nil
                }))
        }
        history = restored
        committed = meta.committed
        attachmentCounts = meta.attachments
        systemMark = meta.primed ?? 0
        softTurns = meta.soft ?? 0
        toolTokens = meta.tools ?? 0
        starts = meta.starts ?? []
        rows = (meta.places ?? []).map { p in Rows(place: p, spans: nil) }
        unanswered = meta.unanswered ?? ""
        shed = meta.shed ?? 0
        born = meta.born ?? born
        ceiling = 0
        turn.lastMetrics = TurnMetrics(ctx: await backend.position,
                                       thinkTokens: 0, contentTokens: 0)
    }

    public static func allocated(_ dir: URL) -> Int {
        let fm = FileManager.default
        let meta = try? JSONDecoder().decode(
            ContextMeta.self,
            from: Data(contentsOf: dir.appendingPathComponent("meta.json")))
        let files = (try? fm.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.totalFileAllocatedSizeKey]))
            ?? []
        let onDisk = files.reduce(0) { sum, url in
            sum + ((try? url.resourceValues(
                forKeys: [.totalFileAllocatedSizeKey]))?
                .totalFileAllocatedSize ?? 0)
        }
        return max(onDisk, meta?.bytes ?? 0)
    }

    public func allocatedLive() async -> Int {
        let onDisk = liveDir.map { dir in ChatSession.allocated(dir) } ?? 0
        return max(onDisk, await backend.stateBytes)
    }

    public func park(to dir: URL, stamp: String) async throws {
        await priming?.value
        try await saveReplyMark(to: dir, stamp: stamp)
    }

    public func resume(from dir: URL, stamp: String,
                       answers: Int? = nil) async throws -> Bool {
        let loaded = try await loadReplyMark(from: dir, stamp: stamp,
                                             answers: answers)
        if loaded {
            liveDir = dir
            lastSaved = (committed.count, ChatSession.allocated(dir))
        } else {
            await backend.detach()
        }
        return loaded
    }

    private func saveReplyMark(to dir: URL, stamp: String) async throws {
        try await toReply()
        try await backend.park(to: dir, meta: await metaBytes(stamp))
        lastSaved = (committed.count, ChatSession.allocated(dir))
    }

    private func loadReplyMark(from dir: URL, stamp: String,
                               answers: Int?) async throws -> Bool {
        let data = try await backend.resume(from: dir)
        let meta = ChatSession.readMeta(data, stamp: stamp)
        let position = await backend.position
        let answered = meta.map { m in
            (m.shed ?? 0) + m.roles.filter { role in
                role == "assistant"
            }.count
        }
        let loaded = meta?.committed.count == position
            && (answers == nil || answers == answered)
        if let meta, loaded {
            await adopt(meta)
            backend.adopt(committed)
            await backend.seed()
            pending = committed
            try await markReply()
        } else if let meta {
            Diag.shared.report("[park] the state holds \(position) tokens "
                + "and \(answered ?? 0) answers, its meta "
                + "\(meta.committed.count) tokens, the chat "
                + "\(answers ?? -1) answers")
        }
        return loaded
    }

    private func saveSystemMark(to url: URL, stamp: String) async throws {
        try await backend.precook(to: url, meta: await metaBytes(stamp))
        lastSaved = (committed.count, ChatSession.allocated(url))
    }

    private func loadSystemMark(from url: URL, stamp: String) async -> Bool {
        var loaded = false
        if let live = liveDir,
           let data = try? await backend.prime(from: url, into: live),
           let meta = ChatSession.readMeta(data, stamp: stamp) {
            await adopt(meta)
            loaded = true
        }
        return loaded
    }

    private func render(_ messages: [AgentMessage], tools: [ToolSpec] = [],
                        generation: Bool = false,
                        plain: Bool = false) -> String {
        let set = current.settings
        let thinking = plain ? false : set.thinking
        var effort = plain ? nil : set.effort
        if let quietEffort {
            effort = set.thinking ? set.effort : quietEffort
        }
        var out = rendered(messages, tools, generation, thinking, effort)
        if out.isEmpty, !thinking, effort != nil {
            out = rendered(messages, tools, generation, thinking, nil)
        }
        return out
    }

    private func rendered(_ messages: [AgentMessage], _ tools: [ToolSpec],
                          _ generation: Bool, _ thinking: Bool,
                          _ effort: String?) -> String {
        let read = controlMarks.isEmpty ? messages : messages.map { m in
            m.role == "system" ? m : withoutMarks(m)
        }
        return (try? renderPrompt(
            template: template, messages: read, tools: tools,
            addGenerationPrompt: generation, enableThinking: thinking,
            reasoningEffort: effort, bosToken: backend.bosToken,
            preserveThinking: ChatSession.preserveThinking, now: born)) ?? ""
    }

    package static var preserveThinking: Bool? {
        Flags.value("reasoning-preserve").flatMap { text in
            ["1", "on", "true", "yes"].contains(text) ? true
                : ["0", "off", "false", "no"].contains(text) ? false : nil
        }
    }

    private func leadIn() -> String {
        var out = ""
        let user = ChatSession.metaUser
        let one = render([AgentMessage(role: "user", content: user)])
        if wire.segmented, !wire.turnOpen.isEmpty,
           let at = one.range(of: wire.turnOpen + user) {
            out = String(one[..<at.lowerBound])
        }
        return out
    }

    enum Opening { case thought, answer, free }

    private func opened(_ gen: String, _ kind: Opening) -> String {
        var out = gen
        if kind == .answer && !wire.led(gen).isEmpty {
            out = String(gen.dropLast(wire.lead.count)) + wire.answerOpen
        } else if wire.segmented && gen.isEmpty {
            switch kind {
            case .thought: out = wire.header + wire.reasoningOpen
            case .answer: out = wire.header + wire.answerOpen
            case .free: out = wire.header
            }
        }
        return out
    }

    private func started(_ gen: String) {
        genStartsThink = wire.startsInReasoning(genPrompt: gen, enabled: true)
        genLead = wire.led(gen)
    }

    private var closing: String {
        wire.segmented
            ? wire.reasoningClose + wire.header + wire.answerOpen
            : wire.reasoningClose + "\n\n"
    }

    private struct Block {
        let closed: String
        let gen: String
    }

    private func block(_ messages: [AgentMessage],
                       after context: [AgentMessage]?,
                       tools: [ToolSpec] = []) -> Block {
        let head = context.map { c in render(c) } ?? ""
        let all = (context ?? []) + messages
        let shut = render(all, tools: tools)
        let full = render(all, tools: tools, generation: true)
        if full.isEmpty {
            Diag.shared.report("template rendered nothing for these variables")
        }
        if !full.hasPrefix(shut) {
            Diag.shared.report("generation prompt is not a render suffix")
        }
        var closed = shut.hasPrefix(head)
            ? String(shut.dropFirst(head.count)) : shut
        let lead = context?.isEmpty == true && head.isEmpty ? leadIn() : ""
        if !lead.isEmpty, closed.hasPrefix(lead) {
            closed = String(closed.dropFirst(lead.count))
        }
        let gen = full.hasPrefix(shut)
            ? String(full.dropFirst(shut.count)) : ""
        return Block(closed: closed, gen: gen)
    }

    private func seeded(_ gen: String) -> String {
        let thinks = current.settings.reasons
            && !current.metaTurn
        var out = opened(gen, current.metaTurn ? .answer
                                               : thinks ? .thought : .free)
        if current.metaTurn { out += ChatSession.titleSeed(out, wire) }
        out = reasoningSeed(out)
        started(out)
        return out
    }

    private func systemRenders() -> (full: String, prefix: String) {
        let probe = AgentMessage(role: "user", content: "x")
        let both = render([history[0], probe], tools: toolSpecs)
        // No tools and no reasoning, so these bytes are the user TURN alone; a
        // probe carrying either is not a suffix of `both` on Qwen3.8.
        var probeText = render([probe], plain: true)
        let lead = render([], plain: true)
        if !lead.isEmpty, probeText.hasPrefix(lead) {
            probeText = String(probeText.dropFirst(lead.count))
        }
        var full = ""
        if !both.isEmpty, !probeText.isEmpty, both.hasSuffix(probeText) {
            full = String(both.dropLast(probeText.count))
        }
        if full.isEmpty {
            Diag.shared.report("no precook prefix under this template")
        }
        var prefix = full
        if !systemTail.isEmpty,
           let at = full.range(of: systemTail, options: .backwards) {
            prefix = String(full[..<at.lowerBound])
        }
        return (full, prefix)
    }

    private static func stamp(_ s: String) -> String {
        SHA256.hash(data: Data(s.utf8))
            .map { b in String(format: "%02x", b) }.joined()
    }

    public var precookStamp: String {
        let prefix = systemRenders().prefix
        return prefix.isEmpty ? "" : ChatSession.stamp(prefix)
    }

    package func precook(to url: URL) async throws {
        let r = systemRenders()
        if committed.isEmpty && !r.prefix.isEmpty {
            let t0 = Date()
            let prefixIds = backend.encode(r.prefix)
            let fullIds = backend.encode(r.full)
            if let liveDir { try await backend.attach(liveDir) }
            await backend.reset()
            _ = try await backend.extend(prefixIds)
            committed = prefixIds
            Diag.memory?("precook before save")
            try await saveSystemMark(to: url,
                                     stamp: ChatSession.stamp(r.prefix))
            Diag.memory?("precook after save")
            if fullIds.count >= prefixIds.count,
               Array(fullIds.prefix(prefixIds.count)) == prefixIds {
                let tail = Array(fullIds[prefixIds.count...])
                if !tail.isEmpty { _ = try await backend.extend(tail) }
            } else {
                await backend.reset()
                _ = try await backend.extend(fullIds)
            }
            committed = fullIds
            pending = fullIds
            systemMark = fullIds.count
            try await markReply()
            trace(.prefill, from: t0, ctx: await backend.position,
                  tokens: fullIds.count,
                  summary: String(format: "precooked system prefix (%.1fs)",
                                  Date().timeIntervalSince(t0)))
        }
    }

    public func primeOrCook(at url: URL, resetFirst: Bool = false) {
        let running = priming
        priming = Task {
            await running?.value
            if resetFirst { await reset() }
            if await prime(from: url) == false {
                try? await precook(to: url)
            }
            if ChatSession.dryMultiplier > 0 { _ = sequenceBreakers() }
        }
    }

    private var engineUsers = 0
    private let claims = Claims()
    private var idleWaiters: [CheckedContinuation<Void, Never>] = []

    private func enterEngine() { engineUsers += 1 }

    private func enterClaimed(stopped: Bool) async -> Bool {
        await priming?.value
        enterEngine()
        claims.add(-1)
        let live = !stopped && !Task.isCancelled
        if !live { dropUnentered() }
        return live
    }

    private func dropUnentered() {
        current.open()
        signals.open()
        current.turnOutcome = .stopped
        current.lastMetrics = TurnMetrics(
            ctx: current.lastMetrics.ctx, thinkTokens: 0, contentTokens: 0,
            endReason: "cancelled")
        trace(.rewind, summary: "turn stopped before it entered the engine")
    }

    private func leaveEngine() {
        engineUsers -= 1
        if engineUsers == 0 {
            let waiting = idleWaiters
            idleWaiters = []
            for waiter in waiting { waiter.resume() }
        }
    }

    public func quiesce() async {
        backend.requestStop()
        while engineUsers > 0 || claims.count > 0 {
            await withCheckedContinuation { c in idleWaiters.append(c) }
        }
    }

    public func endPriming() async {
        backend.requestStop()
        priming?.cancel()
        await priming?.value
        priming = nil
    }

    public func awaitPriming() async {
        await priming?.value
    }

    package func prime(from url: URL) async -> Bool {
        let t0 = Date()
        let r = systemRenders()
        var ok = false
        var primed = false
        if !r.prefix.isEmpty {
            primed = await loadSystemMark(
                from: url, stamp: ChatSession.stamp(r.prefix))
            ok = primed
        }
        if ok {
            backend.adopt(committed)
            await backend.seed()
            let fullIds = backend.encode(r.full)
            let n = committed.count
            // The restored state must hold exactly the committed prefix, which
            // must open today's render; a no-op serialization fails here.
            ok = await backend.position == n && n <= fullIds.count
                && Array(fullIds.prefix(n)) == committed
            if ok, n < fullIds.count {
                ok = (try? await backend.extend(
                    Array(fullIds[n...]))) != nil
            }
            if ok {
                committed = fullIds
                pending = fullIds
                systemMark = fullIds.count
                ok = (try? await markReply()) != nil
            }
            history = [AgentMessage(role: "system",
                                    content: systemStable + systemTail)]
        }
        if primed && !ok {
            if let liveDir { try? await backend.attach(liveDir) }
            await backend.reset()
            committed = []
            pending = []
        }
        if ok {
            lastSaved = (committed.count, ChatSession.allocated(url))
            Diag.memory?("primed \(committed.count) ids from cache")
            trace(.prime, from: t0, ctx: await backend.position,
                  tokens: committed.count,
                  summary: String(format: "primed from cache (%.2fs)",
                                  Date().timeIntervalSince(t0)))
        }
        return ok
    }

    public nonisolated func reply(
        _ user: String, stoppable: String? = nil,
        onReasoning: (@Sendable (String) -> Void)? = nil,
        onTool: (@Sendable (String) -> Void)? = nil,
        onToolRound: (@Sendable (ToolRoundEvent) -> Void)? = nil,
        onRethink: (@Sendable (String) -> Void)? = nil
    ) -> AsyncStream<String> {
        let stopped = Task.isCancelled
        return AsyncStream { cont in
            self.claims.add(1)
            let task = Task {
                await self.setRethink(onRethink)
                await self.runTurn(user, stoppable: stoppable,
                                   stopped: stopped,
                                   onReasoning: onReasoning,
                                   onTool: onTool,
                                   onToolRound: onToolRound) { piece in
                    cont.yield(piece)
                }
                cont.finish()
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }

    public nonisolated func replySoft(
        _ user: String, parts: [ContentPart], spans: [SoftSpan],
        labelled: Bool = true,
        onReasoning: (@Sendable (String) -> Void)? = nil,
        onToolRound: (@Sendable (ToolRoundEvent) -> Void)? = nil,
        onRethink: (@Sendable (String) -> Void)? = nil
    ) -> AsyncStream<String> {
        let stopped = Task.isCancelled
        return AsyncStream { cont in
            self.claims.add(1)
            let task = Task {
                await self.setRethink(onRethink)
                await self.runSoftTurn(
                    user, parts: parts, spans: spans, labelled: labelled,
                    stopped: stopped,
                    onReasoning: onReasoning, onToolRound: onToolRound
                ) { piece in cont.yield(piece) }
                cont.finish()
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }

    private func setRethink(_ hook: (@Sendable (String) -> Void)?) {
        turn.rethink = hook
    }

    private func reasoningSeed(_ gen: String) -> String {
        var out = gen
        let wanted = current.settings.reasons
            && !current.metaTurn
            && wire.derivedReasoning && !wire.segmented
            && !wire.opensReasoning(gen) && !wire.closesReasoning(gen)
        if wanted { out += wire.reasoningOpen + "\n" }
        return out
    }

    static func titleSeed(_ gen: String, _ wire: ChatWire) -> String {
        var out = ""
        if !wire.closesReasoning(gen), wire.opensReasoning(gen) {
            out = wire.reasoningClose
        }
        return out + ChatSession.metaBlock
    }

    static let metaBlock = "```text\n"

    private func oneShot(_ question: QuietAsk) async -> String {
        let instruction = question.instruction
        await priming?.value
        var raw = ""
        if history.count > 1 {
            enterEngine()
            defer { leaveEngine() }
            let began = Date()
            let outer = aside
            aside = current.meta
            _ = try? await catchUp()
            await markUser()
            let opened = pending
            let messages = history.count
            let asked = await askIds(instruction)
            pending = asked.map { ids in opened + ids }
                ?? committed + relayIds(instruction)
            raw = await metaReply(stopAfter: question.characters)
            await backend.settle(current.lastMetrics.stopToken)
            let spent = current.lastMetrics
            aside = outer
            history = Array(history.prefix(messages))
            pending = asked == nil ? committed : opened
            if asked != nil, let mark = userMark {
                try? await loadMark(mark)
            }
            Diag.shared.report(.turn, String(
                format: "[quiet] %@ %@ raw=%@ think=%d content=%d in %.1fs",
                question.label, asked == nil ? "relaid" : "appended",
                raw.debugDescription, spent.thinkTokens, spent.contentTokens,
                Date().timeIntervalSince(began)))
        }
        return raw
    }

    private static let metaUser = "ZqUserZq"
    private static let metaBody = "ZqBodyZq"

    private func relayIds(_ instruction: String) -> [Int32] {
        let last = history.last.map { m in
            m.role == "assistant" ? [m] : []
        } ?? []
        let made = block(last + [AgentMessage(role: "user",
                                              content: instruction)],
                         after: [])
        return backend.encode(made.closed) + backend.encode(seeded(made.gen))
    }

    private func askIds(_ instruction: String,
                        fenced: Bool = true) async -> [Int32]? {
        var out: [Int32]? = nil
        let end = current.lastMetrics
        let position = await backend.position
        if position == end.ctx, end.endReason != "tool-call",
           !backend.torn, pending.count > committed.count {
            let probe = AgentMessage(role: "user",
                                     content: ChatSession.metaUser)
            let prior = AgentMessage(role: "assistant",
                                     content: ChatSession.metaBody)
            let ask = AgentMessage(role: "user", content: instruction)
            let asked = render([probe, prior, ask])
            let full = render([probe, prior, ask], generation: true)
            if let body = asked.range(of: ChatSession.metaBody),
               full.hasPrefix(asked) {
                var gen = opened(String(full.dropFirst(asked.count)),
                                 .answer)
                gen += ChatSession.titleSeed(gen, wire)
                if !fenced { gen.removeLast(ChatSession.metaBlock.count) }
                let laid = backend.encode(String(asked[body.upperBound...]))
                var head: [Int32]? = nil
                if end.overrun == 0 {
                    head = laid
                } else if end.overrun == 1, laid.first == end.stopToken {
                    head = Array(laid.dropFirst())
                }
                started(gen)
                out = head.map { ids in ids + backend.encode(gen) }
            }
        }
        return out
    }

    private func metaReply(stopAfter: Int) async -> String {
        await installTurnSampler(vision: visionContext)
        let collected = Collected()
        let brake = backend
        if !fits(pending.count) {
            Diag.shared.report(.turn, "[meta] skipped, no room in the "
                + "context of \(context) tokens")
        } else if let seed = try? await catchUp() {
            checkFed(pending, "meta append")
            _ = await decodeStep(seed: seed, pp: 0, tally: (0, 0),
                                 onReasoning: nil) { piece in
                if collected.add(piece) > stopAfter { brake.requestStop() }
            }
        }
        return collected.text
    }

    private func judgeIds(_ ask: String) async
        -> (ids: [Int32]?, path: String) {
        var out: (ids: [Int32]?, path: String) = (nil, "relay")
        if history.count == 1 {
            let made = block([AgentMessage(role: "user", content: ask)],
                             after: [])
            out = (backend.encode(
                made.closed + opened(made.gen, .answer)), "fresh")
        } else if pending.count > committed.count {
            out = (await askIds(ask, fenced: false), "append")
        } else {
            out.ids = relayIds(ask)
        }
        return out
    }

    private struct JudgeCost {
        var path = ""
        var kv = 0
        var caught = 0
        var caughtSeconds = 0.0
        var renderSeconds = 0.0
        var head = 0
        var headSeconds = 0.0
        var tails: [(tokens: Int, seconds: Double)] = []

        var line: String {
            let each = tails.map { tail in
                String(format: "%d in %.2fs", tail.tokens, tail.seconds)
            }.joined(separator: ", ")
            let longest = kv + head + (tails.map { t in t.tokens }.max() ?? 0)
            return String(
                format: "%@, prompt %d tok, %d in the KV, caught up %d in "
                    + "%.2fs, rendered in %.2fs, head %d in %.2fs, tails %@",
                path, longest, kv, caught, caughtSeconds, renderSeconds,
                head, headSeconds, each.isEmpty ? "none" : each)
        }
    }

    private func laidTimed(_ ids: [Int32]) async throws -> Double {
        let began = Date()
        if !ids.isEmpty { _ = try await backend.extend(ids) }
        return Date().timeIntervalSince(began)
    }

    private func judgeShares(_ laid: [[Int32]], _ wanted: [Set<Int32>],
                             _ tap: LogitTap, _ cost: JudgeCost) async throws
        -> (shares: [[Double]], cost: JudgeCost) {
        var out: (shares: [[Double]], cost: JudgeCost) = ([], cost)
        var head = laid.count > 1 ? laid[0] : []
        for ids in laid {
            head = Array(head.prefix(Judge.common(head, ids)))
        }
        out.cost.head = head.count
        out.cost.headSeconds = try await laidTimed(head)
        var rest = try await saveMark()
        let outer = kept
        kept = outer + [rest]
        await declare()
        for (index, ids) in laid.enumerated() {
            let tail = Array(ids[head.count...])
            out.cost.tails.append((tail.count, try await laidTimed(tail)))
            out.shares.append(Judge.shares(tap.logits, wanted))
            try await loadMark(rest)
            if index + 1 < laid.count {
                rest = try await saveMark()
                kept = outer + [rest]
                await declare()
            }
        }
        kept = outer
        return out
    }

    public func judge(frame: String, items: [String], options: [String],
                      label: String = "judge",
                      seed: String = "") async -> [[Double]] {
        await priming?.value
        enterEngine()
        defer { leaveEngine() }
        let began = Date()
        var out: [[Double]] = []
        var cost = JudgeCost()
        let fed = backend.fed
        _ = try? await catchUp()
        cost.caught = pending.count - ChatSession.common(fed, pending)
        cost.caughtSeconds = Date().timeIntervalSince(began)
        let position = await backend.position
        cost.kv = position
        if position > 0, let save = try? await saveMark() {
            kept = [save]
            await declare()
            let outer = aside
            var asked = current
            asked.settings.thinking = false
            aside = asked
            let rendering = Date()
            var laid: [[Int32]] = []
            for item in items {
                let ask = frame.replacingOccurrences(of: "{item}", with: item)
                let made = await judgeIds(ask)
                cost.path = made.path
                if let ids = made.ids {
                    laid.append(ids + (seed.isEmpty ? []
                                       : backend.encode(seed)))
                }
            }
            cost.renderSeconds = Date().timeIntervalSince(rendering)
            aside = outer
            if laid.count == items.count, !laid.isEmpty,
               laid.allSatisfy({ ids in fits(position + ids.count) }) {
                let helper = Judge(backend: backend, template: template,
                                   vocabSize: vocabSize)
                let wanted = options.map { option in helper.ids(option) }
                let tap = LogitTap()
                var sampler = Sampler(vocabSize: vocabSize, config: .greedy)
                sampler.logitMask = { logits in tap.keep(logits) }
                await backend.useSampler(sampler)
                let got = try? await judgeShares(laid, wanted, tap, cost)
                out = got?.shares ?? []
                cost = got?.cost ?? cost
                await backend.useSampler(current.turnSampler)
            }
            try? await loadMark(save)
            kept = []
            await declare()
        }
        Diag.shared.report(.turn, String(
            format: "[judge] %@ %d item(s) %@, %.2fs", label, items.count,
            cost.line, Date().timeIntervalSince(began)))
        return out
    }

    public func ask(_ question: QuietAsk) async -> String {
        let raw = await oneShot(question)
        var out = raw
        switch question {
        case .title:
            out = ChatSession.cleanTitle(raw)
        case .followup:
            let hint = ChatSession.cleanFollowup(raw)
            out = alreadyAsked(hint) ? "" : hint
        case .sentence, .notes:
            break
        }
        return out
    }

    private func alreadyAsked(_ hint: String) -> Bool {
        let candidate = ChatSession.bagOfWords(hint)
        var repeated = candidate.isEmpty
        for m in history where m.role == "user" && !repeated {
            let prior = ChatSession.bagOfWords(m.content)
            let union = candidate.union(prior).count
            repeated = union > 0
                && Double(candidate.intersection(prior).count)
                    / Double(union) >= ChatSession.echoOverlap
        }
        return repeated
    }

    static let echoOverlap = 0.6

    static func bagOfWords(_ s: String) -> Set<String> {
        Set(ConversationNote.wordList(s.lowercased()))
    }

    static let titleInstruction: String = {
        let text = Flags.value("title-instruction") ?? ""
        return text.isEmpty ? defaultTitleInstruction : text
    }()

    static let defaultTitleInstruction =
        "Give this conversation a title of two to four words that names "
        + "the subject it is about. Plain words on one line. Reply with "
        + "the title only."

    static func withoutMarkup(_ raw: String) -> String {
        var out = ""
        var rest = Substring(raw)
        while let lt = rest.firstIndex(of: "<") {
            let tail = rest[lt...]
            if let gt = tail.firstIndex(of: ">") {
                out += rest[..<lt]
                rest = tail[tail.index(after: gt)...]
            } else {
                out += rest
                rest = rest[rest.endIndex...]
            }
        }
        return out + rest
    }

    static func cleanTitle(_ raw: String) -> String {
        let line = ChatSession.withoutMarkup(raw)
            .split(whereSeparator: \.isNewline)
            .first.map(String.init) ?? ""
        let trimmed = line.trimmingCharacters(
            in: CharacterSet(charactersIn: " \t\"'`.*_#"))
        var body = trimmed
        if let r = body.range(of: "title:",
                              options: [.caseInsensitive, .anchored]) {
            body = String(body[r.upperBound...])
                .trimmingCharacters(in: .whitespaces)
        }
        var words: [String] = []
        var chars = 0
        for word in body.split(separator: " ").prefix(6)
        where chars + word.count <= 40 {
            words.append(String(word))
            chars += word.count + 1
        }
        let prose = words.contains { word in
            word.contains(where: { c in c.isLetter })
        }
        let deliberating = ChatSession.deliberation.contains { phrase in
            body.lowercased().contains(phrase)
        }
        let usable = prose && ConversationNote.words(body) > 1
            && !deliberating
        return usable ? words.joined(separator: " ") : ""
    }

    static let deliberation = [
        "the user wants", "the user is asking", "the user would",
        "the conversation is about", "short title for", "thinking process",
    ]

    static let followUpInstruction: String = {
        let text = Flags.value("followup-instruction") ?? ""
        return text.isEmpty ? defaultFollowUpInstruction : text
    }()

    static let defaultFollowUpInstruction =
        "Pick one specific detail from your last answer that the user would "
        + "most want to know more about, and write the question they would "
        + "type to ask about it. One sentence ending in a question mark. "
        + "Never repeat a question already asked. Output only the question."

    static let followupMin = 12
    static let followupMax = 140

    static func cleanFollowup(_ raw: String) -> String {
        let lines = ChatSession.withoutMarkup(raw)
            .split(whereSeparator: \.isNewline)
            .map { line in line.trimmingCharacters(in: .whitespaces) }
            .filter { line in !line.isEmpty }
        let asked = lines.filter { line in ConversationNote.asks(line) }
        var out = ""
        if asked.count == 1, let line = asked.first {
            out = ChatSession.oneQuestion(line)
        }
        return out
    }

    private static let assistantVoice = [
        "would you like", "do you want", "shall i", "can i help",
        "is there anything", "let me know", "should i", "like me to",
        "your last answer",
    ]

    private static func oneQuestion(_ line: String) -> String {
        var body = line
        if let mark = body.unicodeScalars.firstIndex(where: { mark in
            ConversationNote.questionMarks.contains(mark)
        }) {
            body = String(body[...mark])
        }
        if let colon = body.range(of: ": "),
           !ConversationNote.asks(String(body[..<colon.lowerBound])),
           body.distance(from: body.startIndex, to: colon.lowerBound) <= 40 {
            body = String(body[colon.upperBound...])
        }
        body = body.trimmingCharacters(
            in: CharacterSet(charactersIn: " \t\"'`*_-#>0123456789."))
        let latex = body.contains(where: { c in "{}\\".contains(c) })
        for tex in ["{", "}", "\\"] + (latex ? ["$"] : []) {
            body = body.replacingOccurrences(of: tex, with: "")
        }
        let lower = body.lowercased()
        let markup = body.contains(where: { c in "{}<>".contains(c) })
            || body.contains("**")
        let aboutTheUser = lower.hasPrefix("the user")
            || lower.hasPrefix("user ")
        let assistant = ChatSession.assistantVoice.contains { phrase in
            lower.contains(phrase)
        }
        let deliberating = ChatSession.deliberation.contains { phrase in
            lower.contains(phrase)
        }
        let usable = !aboutTheUser && !assistant && !markup && !deliberating
            && ConversationNote.endsAsked(body)
            && body.count >= ChatSession.followupMin
            && body.count <= ChatSession.followupMax
        return usable ? body : ""
    }

    private func runTurn(_ user: String, stoppable: String?,
                         stopped: Bool,
                         onReasoning: (@Sendable (String) -> Void)?,
                         onTool: (@Sendable (String) -> Void)?,
                         onToolRound: (@Sendable (ToolRoundEvent) -> Void)?,
                         _ yield: @Sendable (String) -> Void) async {
        if await enterClaimed(stopped: stopped) {
            let earlier = unanswered
            let asked = plain(ChatSession.folded(earlier, user))
            let full = await enterTurn(adding: backend.encode(
                ChatSession.folded(earlier, user)).count, asked)
            current.stoppable = stoppable.map { span in clean(span).text }
            asking = ChatSession.joined(earlier, plain(user))
            unanswered = ""
            trace(.user, ctx: await backend.position,
                  summary: String(asked.prefix(80)), text: asked)
            history.append(AgentMessage(role: "user", content: asked))
            await installTurnSampler(vision: visionContext)
            await runSeed(full: full, soft: [], onReasoning: onReasoning,
                          onTool: onTool, onToolRound: onToolRound, yield)
            await settle()
        }
        leaveEngine()
    }

    private func runSoftTurn(
        _ user: String, parts: [ContentPart], spans: [SoftSpan],
        labelled: Bool, stopped: Bool,
        onReasoning: (@Sendable (String) -> Void)?,
        onToolRound: (@Sendable (ToolRoundEvent) -> Void)?,
        _ yield: @Sendable (String) -> Void) async {
        if await enterClaimed(stopped: stopped) {
            let rows = spans.reduce(0) { sum, span in sum + span.rows }
            let earlier = unanswered
            let head = ChatSession.folded(earlier, "")
            let full = await enterTurn(
                adding: backend.encode(head + user).count + rows, user)
            softTurns += 1
            asking = ChatSession.joined(earlier, plain(user))
            unanswered = ""
            trace(.user, ctx: await backend.position,
                  summary: String(user.prefix(80))
                      + " [\(spans.count) attachment(s), \(rows) soft]",
                  text: user)
            let folding = head.isEmpty ? [] : [ContentPart.text(head)]
            let cleaned = (folding + parts).map { part in
                if case .text(let said) = part {
                    return ContentPart.text(plain(said))
                }
                return part
            }
            history.append(AgentMessage(
                role: "user", content: plain(head + user),
                contentParts: numbered(cleaned, labelled)))
            await installTurnSampler(vision: true)
            await runSeed(full: full, soft: spans, onReasoning: onReasoning,
                          onTool: nil, onToolRound: onToolRound, yield)
            await settle()
        }
        leaveEngine()
    }

    private func runSeed(
        full: String?, soft: [SoftSpan],
        onReasoning: (@Sendable (String) -> Void)?,
        onTool: (@Sendable (String) -> Void)?,
        onToolRound: (@Sendable (ToolRoundEvent) -> Void)?,
        _ yield: @Sendable (String) -> Void) async {
        if let starved = full ?? chatGuard?() {
            await starve(starved)
        } else {
            await runRounds(soft: soft, onReasoning: onReasoning,
                            onTool: onTool, onToolRound: onToolRound, yield)
        }
    }

    private func starve(_ why: String) async {
        trace(.inject, summary: "chat starved: " + why)
        current.lastMetrics = TurnMetrics(
            ctx: await backend.position, thinkTokens: 0, contentTokens: 0,
            endReason: ChatSession.memoryEnd)
        await rollbackTurn(why: .memory)
    }

    static func emptyOutcome(_ endReason: String,
                             _ readFraction: Double) -> TurnOutcome {
        let out: TurnOutcome
        if endReason == ChatSession.memoryEnd {
            out = .memory
        } else if ChatSession.userStopped(endReason) && readFraction == 1 {
            out = .stopped
        } else {
            out = .answerless
        }
        return out
    }

    private func runRounds(
        soft: [SoftSpan],
        onReasoning: (@Sendable (String) -> Void)?,
        onTool: (@Sendable (String) -> Void)?,
        onToolRound: (@Sendable (ToolRoundEvent) -> Void)?,
        _ yield: @Sendable (String) -> Void) async {
        let first = await seedOnce(soft: soft)
        if first.full {
            await starve(contextFull)
        } else if first.stopped {
            await rollbackTurn()
        } else {
            var pp = first.pp
            var tally = (think: 0, content: 0)
            var round = 0
            var pagedURL: String? = nil
            var paged = 0
            var spent: [String: ToolResult] = [:]
            var fruitless = 0
            var step = await decodeStep(seed: first.seed, pp: pp, tally: tally,
                                        onReasoning: onReasoning, yield)
            var said = step.said
            tally = (current.lastMetrics.thinkTokens,
                     current.lastMetrics.contentTokens)
            let limits = current.settings.limits
            while let call = step.pending, round < limits.rounds,
                  fruitless < limits.fruitless {
                let tool = ChatSession.resolveTool(call.functionName, tools)
                let policy = tool?.policy ?? .standard
                let replays = policy.rounds.contains(.replayed)
                let laying = roundCall(call, tool, step, said)
                let resolved = tool?.name
                let url = policy.pagedBy.flatMap { name in
                    Tools.findArg(call.params, name)
                }
                if url != nil && url == pagedURL && !replays
                    && paged < policy.limits.pages {
                    paged += 1
                } else {
                    round += 1
                    paged = 0
                }
                pagedURL = url
                onTool?(call.functionName)
                let event = ToolRoundEvent(round, call, tool, laying)
                onToolRound?(event)
                trace(.toolCall, summary: call.functionName
                          + (resolved == call.functionName || resolved == nil
                             ? "" : " -> \(resolved!)"),
                      text: wire.toolCallOpen + call.rawBlock
                          + wire.toolCallClose)
                toolLog("tool call \(round): \(call.functionName) "
                    + call.params.map { "\($0.name)=\($0.value)" }
                        .joined(separator: " ")
                    + " | raw="
                    + call.rawBlock.replacingOccurrences(of: "\n", with: "\\n"))
                let toolT0 = Date()
                let signature = ChatSession.callSignature(laying.resolved,
                                                          laying.arguments)
                var outcome: ToolResult
                if let prior = spent[signature],
                   !policy.rounds.contains(.repeats) {
                    outcome = .refused(ChatSession.repeatedCall(prior.text))
                    fruitless += 1
                    toolLog("tool call \(round): REFUSED as an exact repeat")
                } else if signals.quickTurn {
                    outcome = .refused(ChatSession.quickSkip)
                    toolLog("tool call \(round): skipped for Quick Answer")
                } else {
                    outcome = await runTool(laying, tool) { progress in
                        onToolRound?(event.at(progress))
                    }
                    let again = outcome.status == .failed
                        && spent.values.contains { prior in
                            prior.text == outcome.text
                        }
                    if again || outcome.fruitless { fruitless += 1 }
                    spent[signature] = outcome
                }
                let halted = Task.isCancelled || backend.shouldStop()
                let kept = halted && policy.rounds.contains(.keptWhenStopped)
                if kept { outcome = ChatSession.stopped(outcome) }
                let result = outcome.text
                onToolRound?(event.ended(outcome))
                trace(.toolResult, from: toolT0,
                      summary: "\(resolved ?? call.functionName) -> "
                          + "\(result.count) chars",
                      text: result)
                toolLog("tool result \(round): \(result.count) chars: "
                    + result.prefix(160))
                if halted {
                    let cont = kept ? await toolContinuation(
                        laying, result, .kept, replays: replays) : nil
                    step = await stoppedInATool(laid: cont?.laid ?? 0, tally)
                } else {
                    let cont = await toolContinuation(
                        laying, result, .live, replays: replays)
                    if cont.pp > 0 { pp = cont.pp }
                    step = await afterTool(cont, pp: pp, tally: tally,
                                           onReasoning: onReasoning, yield)
                }
                said += step.said
                tally = (current.lastMetrics.thinkTokens,
                         current.lastMetrics.contentTokens)
            }
            if let call = step.pending {
                let tool = ChatSession.resolveTool(call.functionName, tools)
                let laying = roundCall(call, tool, step, said)
                onToolRound?(ToolRoundEvent(round + 1, call, tool, laying)
                    .ended(.refused(ChatSession.toolBudgetNudge)))
                trace(.toolResult, summary: "tool budget spent -> nudge",
                      text: ChatSession.toolBudgetNudge)
                let cont = await toolContinuation(
                    laying, ChatSession.toolBudgetNudge, .live,
                    replays: tool?.policy.rounds.contains(.replayed) == true)
                if cont.pp > 0 { pp = cont.pp }
                step = await afterTool(cont, pp: pp, tally: tally,
                                       onReasoning: onReasoning, yield)
                if step.pending != nil {
                    history.append(AgentMessage(role: "assistant",
                                                content: step.preamble,
                                                reasoning: step.thought))
                }
            }
            let empty = history.last.map { last in
                last.role == "assistant" && last.content.isEmpty
            } ?? false
            if empty {
                await rollbackTurn(why: ChatSession.emptyOutcome(
                    current.lastMetrics.endReason, current.readFraction))
            }
        }
    }

    private static func stopped(_ outcome: ToolResult) -> ToolResult {
        var out = outcome
        out.status = .stopped
        if out.text.isEmpty { out.text = stoppedAnswer }
        return out
    }

    private func stoppedInATool(
        laid: Int, _ tally: (think: Int, content: Int)) async -> Step {
        current.lastMetrics = TurnMetrics(
            ctx: await backend.position, thinkTokens: tally.think,
            contentTokens: tally.content,
            endReason: Task.isCancelled ? "cancelled" : "stop")
        trace(.inject, summary: "stopped during a tool run")
        history.append(AgentMessage(
            role: "assistant",
            content: laid > 0 ? ChatSession.stoppedAnswer : ""))
        return (nil, "", 0, nil)
    }

    private typealias Step = (pending: ToolCall?, preamble: String, said: Int,
                              thought: String?)

    private typealias Continued = (seed: Int32, pp: Double, full: Bool,
                                   laid: Int)

    private enum RoundLay { case live, kept, replayed }

    private func afterTool(
        _ cont: Continued, pp: Double,
        tally: (think: Int, content: Int),
        onReasoning: (@Sendable (String) -> Void)?,
        _ yield: @Sendable (String) -> Void)
        async -> Step {
        var out: Step = (nil, "", 0, nil)
        if cont.full {
            await starve(contextFull)
        } else {
            out = await decodeStep(seed: cont.seed, pp: pp, tally: tally,
                                   onReasoning: onReasoning, yield)
        }
        return out
    }

    private func seedOnce(
        soft: [SoftSpan]
    ) async -> (seed: Int32, pp: Double, stopped: Bool, full: Bool) {
        let t0 = Date()
        var seed = backend.eos
        var added = 0
        var stopped = false
        var full = false
        do {
            let r = try await seedTurn(
                soft: soft, stoppable: soft.isEmpty ? current.stoppable : nil)
            seed = r.seed
            added = r.added
        } catch EngineError.stopped, EngineError.fault {
            stopped = true
        } catch EngineError.contextFull {
            full = true
        } catch {
            seed = backend.eos
        }
        let sec = Date().timeIntervalSince(t0)
        let pp = sec > 0 && added > 0 ? Double(added) / sec : 0
        let rate = full ? "context full" : String(format: "%.0f t/s", pp)
        trace(.prefill, from: t0,
              ctx: await backend.position, tokens: added,
              summary: stopped ? "stopped mid-prefill" : rate)
        return (seed, pp, stopped, full)
    }

    private struct Laid {
        var ids: [Int32]
        var tail = 0
        var spanStart = 0
        var soft: [SoftSpan] = []
        var chunked = true
        var reading = false
        var forced = false
    }

    private func turnMessages() -> [AgentMessage] {
        history.count == 2 ? [history[1]] : Array(history.suffix(2))
    }

    private func seedTurn(soft: [SoftSpan], stoppable: String?,
                          decoding: Bool = true) async throws
        -> (seed: Int32, added: Int, laid: Int) {
        let fresh = committed.isEmpty
        if fresh { systemMark = 0 }
        let made = fresh ? block(history, after: nil, tools: toolSpecs)
                         : block(turnMessages(), after: [])
        let gen = decoding ? backend.encode(seeded(made.gen)) : []
        var laying = Laid(ids: backend.encode(made.closed), soft: soft,
                          chunked: soft.isEmpty)
        let span = stoppable.map { text in
            text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let span, !span.isEmpty, let at = made.closed.range(of: span) {
            let read = backend.encode(String(made.closed[..<at.upperBound]))
            let tail = backend.encode(String(made.closed[at.upperBound...]))
            laying.ids = read + tail
            laying.tail = tail.count
            laying.reading = true
            laying.spanStart = backend.encode(
                String(made.closed[..<at.lowerBound])).count
        }
        if !soft.isEmpty {
            laying.ids = Continuation.expandSpans(laying.ids, soft)
        }
        let opens = userStart(made.closed, laying.ids)
        let keep = committed.count
        let fed = try await feed(
            laying, gen: gen, site: "seed",
            shown: (fresh ? "fresh (system + tools + user)"
                           : "delta (prev answer + user)",
                     made.closed + made.gen))
        if let opens {
            starts.append(Start(at: keep + opens, message: history.count - 1,
                                tools: toolTokens))
        }
        if !soft.isEmpty {
            let skip = opens ?? 0
            rows.append(Rows(
                place: Stretch(at: keep + skip, count: fed.laid - skip),
                spans: soft))
        }
        return fed
    }

    private func userStart(_ closed: String, _ ids: [Int32]) -> Int? {
        var out: Int? = nil
        if !wire.turnOpen.isEmpty,
           let at = closed.range(of: wire.turnOpen, options: .backwards) {
            let head = backend.encode(String(closed[..<at.lowerBound]))
            if ids.starts(with: head) { out = head.count }
        }
        return out
    }

    static let replyRoom = 2048

    private var room: Int { room(context) }

    private func room(_ limit: Int) -> Int {
        min(limit / 4, ChatSession.replyRoom)
    }

    private var contextFull: String {
        "the conversation reached the context of \(context) tokens"
    }

    private func fits(_ count: Int) -> Bool {
        context == 0 || count + 1 < context
    }

    public var shedCount: Int { shed }

    public func makeRoom(for text: String, beside extra: Int) async -> Int {
        await priming?.value
        enterEngine()
        defer { leaveEngine() }
        if !Task.isCancelled {
            _ = await shift(adding: backend.encode(text).count + extra)
        }
        return shed
    }

    public func roomNeeded(for text: String, beside extra: Int) -> Bool {
        let need = backend.encode(text).count + extra
        return shiftMode != .off && exchanges().count > 1
            && over(bound(adding: need), adding: need)
    }

    private func exchanges() -> [Start] {
        starts.filter { s in s.at <= committed.count }
    }

    static let ceilingRooms = 4

    private func leastCeiling(adding need: Int) -> Int {
        let prefix = exchanges().first?.at ?? pending.count
        return prefix
            + ChatSession.ceilingRooms * (need + ChatSession.replyRoom)
    }

    private func bound(adding need: Int) -> Int {
        if ceiling == 0, shiftMode != .off,
           let why = shiftGuard?(pending.count) {
            ceiling = max(pending.count, leastCeiling(adding: need))
            Diag.shared.report(.turn, "[shift] the floor sets a ceiling of "
                + "\(ceiling) tokens at \(pending.count): " + why)
        }
        return ceiling > 0 && (context == 0 || ceiling < context)
            ? ceiling : context
    }

    private func over(_ limit: Int, adding need: Int) -> Bool {
        limit > 0 && pending.count + need + room(limit) > limit
    }

    private func shift(adding need: Int) async -> String? {
        let kept = exchanges()
        let limit = bound(adding: need)
        let over = over(limit, adding: need)
        let full = over && shiftMode == .off && !kept.isEmpty
            ? contextFull : nil
        if let full {
            Diag.shared.report(.turn, "[chat] cut: " + full)
        } else if over, kept.count > 1 {
            await dropOldest(kept, need: need, limit: limit)
        }
        return full
    }

    private func dropOldest(_ kept: [Start], need: Int,
                            limit: Int) async {
        let goal = limit - limit / 4
        let spare = room(limit)
        var to = 1
        while to + 1 < kept.count
              && pending.count - (kept[to].at - kept[0].at) + need + spare
                  > goal {
            to += 1
        }
        let t0 = Date()
        let soft = await softCut(from: kept[0], to: kept[to])
        drop(from: kept[0], to: kept[to])
        if soft {
            checkSoft()
        } else {
            await relayKept()
        }
        Diag.shared.report(.turn, String(
            format: "[shift] %@ dropped %d messages, %d tokens, %d kept "
                + "of %d in %.0f ms", soft ? "soft" : "exact",
            kept[to].message - kept[0].message, kept[to].at - kept[0].at,
            committed.count, limit, Date().timeIntervalSince(t0) * 1000))
    }

    private func softCut(from first: Start, to last: Start) async -> Bool {
        var moved = false
        if shiftMode == .soft, backend.fed.starts(with: committed) {
            moved = await backend.shift(keep: first.at,
                                        count: last.at - first.at)
        }
        return moved
    }

    private func checkSoft() {
        let fed = backend.fed
        let mark = backend.markedAt
        if mark != committed.count || !fed.starts(with: committed) {
            ChatSession.seamFaults.add(
                "soft shift fed \(fed.count) ids, mark \(mark ?? -1), "
                + "committed \(committed.count)")
        }
    }

    private func drop(from first: Start, to last: Start) {
        let count = last.at - first.at
        let messages = last.message - first.message
        let tools = last.tools - first.tools
        committed.removeSubrange(first.at ..< last.at)
        shed += history[first.message ..< last.message].filter { m in
            m.role == "assistant"
        }.count
        history.removeSubrange(first.message ..< last.message)
        toolTokens -= tools
        starts = starts.filter { s in s.at >= last.at }.map { s in
            Start(at: s.at - count, message: s.message - messages,
                  tools: s.tools - tools)
        }
        rows = rows.filter { r in
            r.place.at < first.at || r.place.at >= last.at
        }.map { r in
            r.place.at < first.at ? r : Rows(
                place: Stretch(at: r.place.at - count, count: r.place.count),
                spans: r.spans)
        }
        pending = committed
        trace(.inject, summary: "context full: dropped \(messages) "
              + "messages, \(count) tokens")
    }

    private func relayKept() async {
        do {
            try await layKept()
        } catch {
            Diag.shared.report("[shift] the kept exchanges did not lay "
                               + "again: \(error)")
        }
    }

    private func layKept() async throws {
        try await restore()
        let from = backend.fed.count
        if from < committed.count {
            let ids = Array(committed[from...])
            _ = rows.isEmpty ? try await lay(ids)
                : try await again(ids, at: from)
        }
        try await markReply()
    }

    private func feed(_ laying: Laid, gen: [Int32], site: String,
                      shown: (summary: String, text: String)) async throws
        -> (seed: Int32, added: Int, laid: Int) {
        let keep = committed.count
        if !fits(keep + laying.ids.count + gen.count) {
            Diag.shared.report(.turn, "[chat] cut: the \(site) does not "
                + "fit the context of \(context) tokens")
            throw EngineError.contextFull
        }
        pending = committed + laying.ids + gen
        try await restore()
        trace(.render, tokens: laying.ids.count + gen.count,
              summary: shown.summary, text: shown.text)
        let from = backend.fed.count
        var next = backend.eos
        if from < keep {
            next = try await again(Array(pending[from ..< keep]), at: from)
        }
        let start = max(from, keep)
        var laid: [Int32] = []
        if start < keep + laying.ids.count {
            let got = try await layBlock(laying, skip: start - keep)
            next = got.next
            laid = got.laid
        }
        committed = Array(pending.prefix(start)) + laid
        try await markReply()
        pending = committed
        var seed = next
        if !gen.isEmpty {
            seed = laying.chunked && current.readFraction < 1
                ? try await lay(gen) : try await backend.extend(gen)
        }
        pending += gen
        checkFed(pending, site)
        return (seed, max(0, keep - from) + laid.count + gen.count, laid.count)
    }

    private func layBlock(_ laying: Laid, skip: Int) async throws
        -> (next: Int32, laid: [Int32]) {
        let ids = Array(laying.ids.dropFirst(skip))
        let tail = min(laying.tail, ids.count)
        var out = (next: backend.eos, laid: ids)
        if !laying.soft.isEmpty {
            out.next = try await backend.extendSoft(ids, spans: laying.soft)
        } else if laying.chunked {
            out = try await extendChunked(
                Array(ids.dropLast(tail)), tail: Array(ids.suffix(tail)),
                spanStart: max(0, laying.spanStart - skip),
                reading: laying.reading)
        } else if laying.forced {
            out.next = try await lay(ids)
        } else {
            out.next = try await backend.extend(ids)
        }
        return out
    }

    public struct ReplayTurn: Sendable {
        package let prompt: String
        package let answer: String
        package let parts: [ContentPart]
        package let spans: [SoftSpan]
        package let labelled: Bool
        package let rounds: [LaidRound]

        public init(prompt: String, answer: String, parts: [ContentPart],
                    spans: [SoftSpan], labelled: Bool,
                    rounds: [LaidRound] = []) {
            self.rounds = rounds
            self.prompt = prompt
            self.answer = answer
            self.parts = parts
            self.spans = spans
            self.labelled = labelled
        }
    }

    public func replay(_ turns: [ReplayTurn]) async throws -> Int {
        await priming?.value
        enterEngine()
        defer { leaveEngine() }
        let t0 = Date()
        var laid = 0
        var i = 0
        var refused: String? = nil
        while i < turns.count && !Task.isCancelled && refused == nil {
            let turn = turns[i]
            let need = backend.encode(turn.prompt + turn.answer).count
                + turn.spans.reduce(0) { sum, span in sum + span.rows }
            refused = await shift(adding: need) ?? chatGuard?()
            if refused == nil {
                laid += try await replayed(turn)
                i += 1
            }
        }
        if let refused {
            Diag.shared.report(.turn, "[replay] refused at turn \(i + 1) of "
                + "\(turns.count): " + refused)
            throw EngineError.contextFull
        } else if i < turns.count {
            throw CancellationError()
        }
        let ctx = await backend.position
        current.lastMetrics = TurnMetrics(ctx: ctx, thinkTokens: 0,
                                          contentTokens: 0)
        trace(.prefill, from: t0, ctx: ctx, tokens: laid,
              summary: String(format: "replayed %d turn(s) (%.1fs)",
                              turns.count, Date().timeIntervalSince(t0)))
        return laid
    }

    private func replayed(_ turn: ReplayTurn) async throws -> Int {
        let soft = !turn.spans.isEmpty
        if soft { softTurns += 1 }
        history.append(AgentMessage(
            role: "user", content: plain(turn.prompt),
            contentParts: soft ? numbered(turn.parts, turn.labelled) : nil))
        var laid = try await seedTurn(soft: turn.spans, stoppable: nil,
                                      decoding: false).laid
        for round in turn.rounds {
            laid += try await layRound(round.call, round.result, .replayed,
                                       replays: true).laid
        }
        history.append(AgentMessage(role: "assistant", content: turn.answer))
        return laid
    }

    static let prefillChunk = 1024

    static let faultStop = ""

    static func readingStopped(_ fraction: Double, _ why: String) -> String {
        var cause = "after a fault of the device"
        if why == "memory" {
            cause = "because the device ran out of memory"
        } else if why == "user" {
            cause = "by the user"
        }
        return "\n[Reading stopped \(cause) at \(Int(fraction * 100)) "
            + "percent of the attached text; answer from what was read.]\n"
    }

    private func extendChunked(_ ids: [Int32], tail: [Int32],
                               spanStart: Int, reading: Bool) async throws
        -> (next: Int32, laid: [Int32]) {
        var next = backend.eos
        var laid = ids
        if ids.count <= ChatSession.prefillChunk && !reading {
            next = try await backend.extend(ids)
        } else {
            let startCtx = await backend.position
            let total = ids.count + tail.count
            current.lastMetrics = TurnMetrics(
                ctx: startCtx, thinkTokens: 0, contentTokens: 0,
                prefillDone: 0, prefillTotal: total)
            var done = 0
            var rest = tail
            var cutAt: Int? = nil
            while done < ids.count && cutAt == nil {
                let starved = done > 0 ? readGuard?() : nil
                if done > 0 && backend.shouldStop() {
                    cutAt = done
                    current.readStop = "user"
                } else if let starved {
                    cutAt = done
                    current.readStop = "memory"
                    trace(.inject, summary: "reading starved: " + starved)
                } else {
                    let end = min(ids.count, done + ChatSession.prefillChunk)
                    let from = done
                    let chunkStart = Date()
                    do {
                        next = try await backend.extend(Array(ids[done..<end]))
                        done = end
                    } catch EngineError.stopped {
                        cutAt = await backend.position - startCtx
                        current.readStop = "user"
                    } catch EngineError.fault {
                        cutAt = await backend.position - startCtx
                        current.readStop = ChatSession.faultStop
                    }
                    let sec = Date().timeIntervalSince(chunkStart)
                    let at = cutAt ?? done
                    current.lastMetrics = TurnMetrics(
                        ctx: startCtx + at, thinkTokens: 0, contentTokens: 0,
                        pp: sec > 0 ? Double(at - from) / sec : 0,
                        prefillDone: at, prefillTotal: total)
                }
                if cutAt != nil && !reading { throw EngineError.stopped }
            }
            if let at = cutAt {
                let span = max(1, ids.count - spanStart)
                current.readFraction = min(1, Double(max(0, at - spanStart))
                                      / Double(span))
                laid = Array(ids[..<at])
                rest = backend.encode(
                    ChatSession.readingStopped(current.readFraction,
                                               current.readStop)) + tail
                trace(.inject, summary: "reading stopped at \(at) of "
                      + "\(ids.count) tokens")
            }
            if !rest.isEmpty {
                next = try await lay(rest)
                laid += rest
            }
        }
        return (next, laid)
    }

    private func lay(_ ids: [Int32]) async throws -> Int32 {
        var next = backend.eos
        var rest = ids
        while !rest.isEmpty {
            let step = try await layStep(rest)
            next = step.next
            rest = step.rest
        }
        return next
    }

    private func layStep(_ ids: [Int32]) async throws
        -> (next: Int32, rest: [Int32]) {
        let before = await backend.position
        var out = (next: backend.eos, rest: [Int32]())
        do {
            out.next = try await backend.extend(ids)
        } catch EngineError.stopped {
            let laid = await backend.position - before
            if laid <= 0 { throw EngineError.stopped }
            out.rest = Array(ids.dropFirst(laid))
        }
        return out
    }

    private var attachmentCounts: [String: Int] = [:]

    private static func noun(_ part: ContentPart) -> String? {
        switch part {
        case .image: "Picture"
        case .audio: "Audio"
        case .video: "Video"
        case .text: nil
        }
    }

    private func numbered(_ parts: [ContentPart],
                          _ labelled: Bool = true) -> [ContentPart] {
        var out: [ContentPart] = []
        for part in parts {
            if let noun = ChatSession.noun(part), labelled {
                let n = (attachmentCounts[noun] ?? 0) + 1
                attachmentCounts[noun] = n
                out.append(.text("\(noun) \(n): "))
            }
            out.append(part)
        }
        return out
    }

    static func userStopped(_ endReason: String) -> Bool {
        endReason == "cancelled" || endReason == "stop"
    }

    private func enterTurn(adding need: Int,
                           _ question: String) async -> String? {
        current.open()
        signals.open()
        toolTurn = toolContext(question)
        current.settings.runner?.beginTurn(toolTurn)
        let fed = backend.fed
        if !fed.starts(with: pending) {
            ChatSession.seamFaults.add(
                "open fed \(fed.count) ids, pending \(pending.count)")
        }
        let full = await shift(adding: need)
        await markUser()
        return full
    }

    private var unanswered = ""
    private var asking = ""

    static func joined(_ earlier: String, _ user: String) -> String {
        earlier.isEmpty ? user : earlier + "\n\n" + user
    }

    static func folded(_ earlier: String, _ user: String) -> String {
        earlier.isEmpty ? user
            : "[My earlier message, which got no answer:]\n"
                + joined(earlier, user)
    }

    private func rolledBack(to mark: Mark) async -> [Int32] {
        let held: [Int32]
        do {
            try await loadMark(mark)
            held = Array(mark.ids.prefix(backend.markedAt ?? 0))
        } catch {
            held = await backend.retreat(mark.state)
            Diag.shared.report(.turn, "[chat] the engine refused the user "
                + "mark, it holds \(backend.fed.count) of \(held.count) "
                + "tokens before the turn: \(error)")
        }
        return held
    }

    private func rollbackTurn(why: TurnOutcome = .stopped) async {
        if let mark = userMark {
            if why == .answerless, history.count > mark.messages {
                unanswered = asking
            }
            committed = await rolledBack(to: mark)
            pending = backend.fed
            history = Array(history.prefix(mark.messages))
            toolTokens = mark.tools
            softTurns = mark.soft
            rows = rows.filter { r in
                r.place.end <= committed.count
            }
            attachmentCounts = mark.attachments
            starts = starts.filter { s in s.message < history.count }
        }
        current.turnOutcome = why
        trace(.rewind, ctx: await backend.position,
              summary: "turn rollback (\(why.rawValue))")
    }

    package func takeBack() async -> Int {
        await priming?.value
        enterEngine()
        defer { leaveEngine() }
        let before = history.count
        if let mark = userMark, mark.messages <= before {
            await rollbackTurn(why: .answered)
            unanswered = mark.unanswered
        }
        return before - history.count
    }

    private static let greedyConfig: SamplerConfig = {
        var c = SamplerConfig.default
        c.temperature = 0
        return c
    }()

    private func installTurnSampler(vision: Bool) async {
        let reasons = current.settings.reasons
        var turnConfig = current.metaTurn
            ? ChatSession.greedyConfig
            : presets.select(thinking: reasons, vision: vision)
        if !turnConfig.setMask.contains(.dryMultiplier) {
            turnConfig.dryMultiplier = ChatSession.dryMultiplier
        }
        if samplerSeed != 0 { turnConfig.seed = samplerSeed }
        var sampler = Sampler(vocabSize: vocabSize, config: turnConfig)
        sampler.penaltyExempt = wireTokens
        sampler.banned = bannedControl
        if !reasons { sampler.banned.formUnion(reasoningOpeners) }
        if turnConfig.dryMultiplier > 0 {
            sampler.dryBreakers = sequenceBreakers()
        }
        if overthinkLambda != 0 && reasons && !overthinkTokens.isEmpty {
            sampler.overthinkTokens = overthinkTokens
            sampler.overthinkLambda = overthinkLambda
        }
        if let tap = logitTap {
            sampler.logitMask = { logits in tap(logits) }
        }
        current.turnSampler = sampler
        if let gate = ensureGate() { gate.disarm() }
        await backend.useSampler(sampler)
    }

    static let breakerBytes = Set("\n:\"*|".utf8)

    private var breakers: Set<Int32>?

    public static func sequenceBreakers(_ backend: Lane,
                                        vocabSize: Int) -> Set<Int32> {
        var out: Set<Int32> = []
        for id in 0 ..< Int32(vocabSize)
        where backend.tokenBytes(id).contains(where: { byte in
            ChatSession.breakerBytes.contains(byte)
        }) {
            out.insert(id)
        }
        return out
    }

    public static func grammarVocab(_ backend: Lane,
                                    vocabSize: Int,
                                    template: String) -> GrammarVocab? {
        var out: GrammarVocab? = nil
        if ChatSession.grammarMode != .off, template.contains("<function=") {
            var toks: [[UInt8]] = []
            toks.reserveCapacity(vocabSize)
            for id in 0 ..< vocabSize {
                toks.append(backend.tokenBytes(Int32(id)))
            }
            out = GrammarVocab(toks)
        }
        return out
    }

    private func sequenceBreakers() -> Set<Int32> {
        if breakers == nil {
            let began = Date()
            let out = ChatSession.sequenceBreakers(backend,
                                                   vocabSize: vocabSize)
            breakers = out
            Diag.shared.report(.perf, String(
                format: "[dry] %d sequence breakers of %d tokens in %.0f ms",
                out.count, vocabSize,
                Date().timeIntervalSince(began) * 1000))
        }
        return breakers ?? []
    }

    private func installSampler(masked: Bool, verbatim: Bool) async {
        if var sampler = current.turnSampler {
            if masked, let gate {
                sampler.logitMask = { logits in gate.mask(&logits) }
            }
            sampler.verbatim = verbatim
            await backend.useSampler(sampler)
        }
    }

    private func ensureGate() -> GrammarGate? {
        var result: GrammarGate? = nil
        if ChatSession.grammarMode != .off && toolDialectXML {
            if grammarVocab == nil {
                grammarVocab = ChatSession.grammarVocab(
                    backend, vocabSize: vocabSize, template: template)
            }
            if let vocab = grammarVocab {
                let g = gate ?? GrammarGate(
                    vocab: vocab,
                    structuralOnly: ChatSession.grammarMode == .structural)
                gate = g
                result = g
            }
        }
        return result
    }

    private func advanceGrammar(_ gate: GrammarGate, _ token: Int32,
                                _ bytes: [UInt8]) {
        if gate.armed {
            gate.grammar?.advance(backend.tokenBytes(token))
            if gate.grammar?.dead ?? true { gate.grammar = nil }
        } else if let off = stillOpen(bytes) {
            let g = Grammar.toolCall()
            g.advance(Array(bytes[off...]))
            gate.grammar = g
        }
    }

    private let openTag: [UInt8]
    private let closeTag: [UInt8]
    private let thinkOpen: [UInt8]
    private let thinkClose: [UInt8]
    // No trailing '>': a spaced "</function >" is still a complete body. A
    // repair for the Qwen XML dialect specifically, not part of any wire.
    private static let closeFn = Array("</function".utf8)

    enum LeadingThink { case pending, isThink(Int), notThink }

    static func leadingThink(_ b: [UInt8], _ open: [UInt8]) -> LeadingThink {
        var i = 0
        while i < b.count && ChatSession.isBlank(b[i]) { i += 1 }
        var j = 0
        while j < open.count && i < b.count
              && (b[i] == open[j]
                  || (j > 0 && open[j - 1] == 0x3E && ChatSession.isBlank(b[i]))) {
            if b[i] == open[j] { j += 1 }
            i += 1
        }
        let result: LeadingThink
        if j == open.count {
            result = .isThink(i)
        } else if i == b.count {
            result = .pending
        } else {
            result = .notThink
        }
        return result
    }

    private static func isBlank(_ c: UInt8) -> Bool {
        c == 0x20 || c == 0x09 || c == 0x0A || c == 0x0D
    }

    private static func partialSuffix(_ b: [UInt8], _ pat: [UInt8],
                                      _ n: Int) -> Int {
        var hold = 0
        var len = min(pat.count - 1, n)
        while hold == 0 && len > 0 {
            var j = 0
            while j < len && b[n - len + j] == pat[j] { j += 1 }
            if j == len { hold = len }
            len -= 1
        }
        return hold
    }
    private func stillOpen(_ b: [UInt8]) -> Int? {
        var result: Int? = nil
        if let open = ChatSession.lastIndex(b, openTag),
           ChatSession.index(b, closeTag, open + openTag.count) == nil {
            result = open
        }
        return result
    }

    private static func index(_ b: [UInt8], _ pat: [UInt8],
                              _ from: Int) -> Int? {
        var result: Int? = nil
        var i = max(from, 0)
        let last = b.count - pat.count
        while result == nil && i <= last {
            var j = 0
            while j < pat.count && b[i + j] == pat[j] { j += 1 }
            if j == pat.count { result = i }
            i += 1
        }
        return result
    }

    private static func lastIndex(_ b: [UInt8], _ pat: [UInt8]) -> Int? {
        var result: Int? = nil
        var i = b.count - pat.count
        while result == nil && i >= 0 {
            var j = 0
            while j < pat.count && b[i + j] == pat[j] { j += 1 }
            if j == pat.count { result = i }
            i -= 1
        }
        return result
    }

    private func decodeStep(
        seed: Int32, pp: Double, tally: (think: Int, content: Int),
        onReasoning: (@Sendable (String) -> Void)?,
        _ yield: @Sendable (String) -> Void) async -> Step {
        let offered = tools
        let toolsActive = !offered.isEmpty
        // A completed call parks the grammar in its absorbing match state;
        // armed into the next step it would disable spec decode all turn.
        if let gate, gate.armed {
            gate.disarm()
            await installSampler(masked: false, verbatim: false)
        }
        var pending: ToolCall? = nil
        let startCtx = await backend.position
        var cur = seed
        var ids: [Int32] = []
        var bytes: [UInt8] = Array(genLead.utf8)
        let led = bytes.count
        var emitted = 0
        var closeAt: Int? = nil
        let set = current.settings
        let startsInThink = set.thinking && genStartsThink
        var inThinkRegion = startsInThink
        var thinkDecided = startsInThink
        var openerPending = startsInThink
        var wsDone = !startsInThink
        var thinkSearch = 0
        var toolAt: Int? = nil
        // Outlives toolAt being cleared by the quoted-pair recovery below.
        var sawToolOpen = false
        var toolSearch = 0
        var toolCloseSearch = 0
        var toolReopenSearch = 0
        var think = 0
        var content = 0
        var undecided = 0
        var steps = 0
        var fed = startCtx
        var stop = false
        var starved: String? = nil
        var thinkRescues = 0
        var reentries = 0
        var injects = 0
        var reasoned = false
        var thoughtGap = false
        var replyGap = false
        var said: [UInt8] = []
        var thought: [UInt8] = []
        var pieceAt = 0
        var stray: Range<Int>? = nil
        var nameFrom: Int? = wire.nameLeads && !startsInThink
            && !current.metaTurn ? 0 : nil
        var controlOpens: Set<Int> = []
        let headerTag = Array(wire.header.utf8)
        let answerTag = Array(wire.answerOpen.utf8)
        let answerEnd = Array(wire.answerClose.utf8)
        let headEnd = Array(wire.headEnd.utf8)
        let g0 = Date()
        var steady: Date? = nil
        var lap = g0
        let gpu0 = backend.gpuSeconds
        current.lastMetrics = TurnMetrics(
            ctx: startCtx, thinkTokens: tally.think,
            contentTokens: tally.content, pp: pp, tg: 0,
            readFraction: current.readFraction, readStop: current.readStop)
        while !backend.eosIds.contains(cur) && !stop && !Task.isCancelled
              && !backend.shouldStop() {
            ids.append(cur)
            if cur == openerId { controlOpens.insert(bytes.count) }
            bytes.append(contentsOf: backend.tokenBytes(cur))
            let wasArmed = gate?.armed ?? false
            let wasOpen = toolAt != nil
            if toolsActive, let gate { advanceGrammar(gate, cur, bytes) }
            if !thinkDecided {
                switch ChatSession.leadingThink(bytes, thinkOpen) {
                case .isThink(let past):
                    inThinkRegion = true
                    think += undecided
                    undecided = 0
                    emitted = past
                    wsDone = false          // skip the ws after its </think>
                    thinkDecided = true
                case .notThink:
                    thinkDecided = true
                    content += undecided
                    undecided = 0
                case .pending:
                    break
                }
            }
            if openerPending {
                switch ChatSession.leadingThink(bytes, thinkOpen) {
                case .isThink(let past):
                    emitted = past
                    openerPending = false
                case .notThink:
                    openerPending = false
                case .pending:
                    break
                }
            }
            let wasReasoning = inThinkRegion && closeAt == nil
            if inThinkRegion && closeAt == nil {
                closeAt = ChatSession.index(bytes, thinkClose,
                                            thinkSearch)
                if closeAt == nil {
                    thinkSearch = max(thinkSearch,
                        bytes.count - thinkClose.count + 1)
                }
            }
            let inThink = inThinkRegion && closeAt == nil
            if !thinkDecided {
                undecided += 1
            } else if inThink {
                think += 1
            } else {
                content += 1
            }
            let n = Tokenizer.completeUTF8Count(bytes)
            if toolsActive && toolAt == nil {
                toolAt = ChatSession.index(
                    bytes, openTag, toolSearch)
                sawToolOpen = sawToolOpen || toolAt != nil
                if toolAt == nil {
                    toolSearch = max(toolSearch,
                        bytes.count - openTag.count + 1)
                }
            }
            let openHold = toolsActive && toolAt == nil
                ? ChatSession.partialSuffix(bytes, openTag, n)
                : 0
            if inThink {
                let hold = max(
                    openHold,
                    ChatSession.partialSuffix(bytes, thinkClose, n),
                    ChatSession.partialSuffix(bytes, thinkOpen, n))
                var end = min(toolAt ?? Int.max, n - hold)
                let again = openerPending
                    ? nil : ChatSession.index(bytes, thinkOpen, emitted)
                let cut = again.map { at in at < end } == true
                if let again, cut { end = again }
                if end > emitted, !openerPending {
                    thought += ChatSession.reason(
                        Array(bytes[emitted ..< end]), gap: thoughtGap,
                        onReasoning)
                    thoughtGap = false
                    reasoned = true
                    emitted = end
                }
                if let again, cut, emitted == again {
                    emitted = again + thinkOpen.count
                }
            } else if thinkDecided {
                if let at = closeAt, emitted <= at {
                    let flush = min(at, toolAt ?? Int.max)
                    if flush > emitted {
                        thought += ChatSession.reason(
                            Array(bytes[emitted ..< flush]), gap: thoughtGap,
                            onReasoning)
                        thoughtGap = false
                        reasoned = true
                    }
                    emitted = at + thinkClose.count
                }
                while !wsDone && emitted < n {
                    let b = bytes[emitted]
                    if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D {
                        emitted += 1
                    } else {
                        wsDone = true
                    }
                }
                if wsDone {
                    var hold = openHold
                    var markAt = Int.max
                    var markLen = 0
                    var mark: [UInt8] = []
                    // A close with no opener ANYWHERE this round closes
                    // nothing; a quoted pair keeps its close, one preceded it.
                    var marks = [thinkClose, thinkOpen]
                    if toolsActive {
                        if !sawToolOpen { marks.append(closeTag) }
                    } else {
                        marks.append(openTag)
                        marks.append(closeTag)
                    }
                    marks += [headerTag, answerTag, answerEnd]
                    for pat in marks where !pat.isEmpty {
                        hold = max(hold,
                                   ChatSession.partialSuffix(bytes, pat, n))
                        if let at = ChatSession.index(bytes, pat, emitted),
                           at < markAt {
                            markAt = at
                            markLen = pat.count
                            mark = pat
                        }
                    }
                    var end = min(toolAt ?? Int.max, n - hold)
                    if let from = nameFrom {
                        let named = headEnd.isEmpty ? nil
                            : ChatSession.index(bytes, headEnd, from)
                        if let open = toolAt {
                            emitted = max(emitted, open)
                            nameFrom = nil
                        } else if markAt == from {
                            nameFrom = nil
                        } else if n - from > ChatSession.nameSpan {
                            emitted = max(emitted, min(led, n))
                            nameFrom = nil
                        } else if let named, named + headEnd.count <= n {
                            emitted = max(emitted, named + headEnd.count)
                            nameFrom = nil
                        } else {
                            end = min(end, from)
                        }
                    }
                    let upto = min(end, markAt)
                    if upto > emitted {
                        let piece = Array(bytes[emitted ..< upto])
                        let blank = piece.allSatisfy { c in
                            ChatSession.isBlank(c)
                        }
                        if let gone = stray, !blank {
                            current.rethink?(String(decoding: said[gone],
                                                    as: UTF8.self))
                            said.removeSubrange(gone)
                            pieceAt -= gone.count
                            stray = nil
                        }
                        if replyGap, !blank {
                            yield("\n\n")
                            said += Array("\n\n".utf8)
                            pieceAt = said.count
                            replyGap = false
                        }
                        yield(String(decoding: piece, as: UTF8.self))
                        said += piece
                        emitted = upto
                    }
                    if markAt == emitted, markAt + markLen <= n {
                        if mark == closeTag, mark != answerEnd,
                           mark != thinkClose, !sawToolOpen {
                            Diag.shared.report("suppressed a stray close tag")
                        }
                        emitted = markAt + markLen
                        let real = openerId == nil
                            || controlOpens.contains(markAt)
                        if mark == thinkOpen, real,
                           reentries < ChatSession.maxReentries {
                            closeAt = nil
                            thinkSearch = emitted
                            inThinkRegion = true
                            wsDone = false
                            reentries += 1
                            thoughtGap = reasoned
                            replyGap = !said.isEmpty
                        } else if mark == thinkClose, !wire.segmented,
                                  said.count > pieceAt {
                            stray = pieceAt ..< said.count
                        }
                        if mark == headerTag, wire.nameLeads {
                            nameFrom = emitted
                        }
                        pieceAt = said.count
                    }
                }
            }
            steps += 1
            if steady == nil { steady = Date() }
            if steps % 8 == 0 {
                current.lastMetrics = TurnMetrics(
                    ctx: fed + 1, thinkTokens: tally.think + think,
                    contentTokens: tally.content + content, pp: pp,
                    tg: ChatSession.steadyRate(steps, steady),
                    readFraction: current.readFraction,
                    readStop: current.readStop)
            }
            if steps % ChatSession.memoryEvery == 0 { starved = chatGuard?() }
            if steps % ChatSession.rateEvery == 0 {
                Diag.shared.report(.perf, String(
                    format: "[rate] %d tokens, ctx %d: %.1f t/s over %d",
                    tally.think + tally.content + steps, fed + 1,
                    Double(ChatSession.rateEvery)
                        / max(Date().timeIntervalSince(lap), 1e-9),
                    ChatSession.rateEvery))
                lap = Date()
            }
            let thought = tally.think + think
            let softOver = set.softCap > 0 && thought >= set.softCap
                && bytes.last == 0x0A
            let looping = Continuation.isLooping(ids,
                tokenBytes: { [backend] id in backend.tokenBytes(id) })
            let loopRescue = looping && inThinkRegion && closeAt == nil
                && toolAt == nil && thinkRescues == 0
            // toolAt non-nil suppresses injection: a call is mid-flight and
            // </think> must not land inside its markup.
            let stray = set.suppressed && !wire.segmented
            let overflow = inThink && toolAt == nil
                && (signals.endsThought || stray
                    || softOver || loopRescue
                    || (set.hardCap > 0 && thought >= set.hardCap))
            if toolsActive && pending == nil, let open = toolAt {
                if toolCloseSearch < open + openTag.count {
                    toolCloseSearch = open + openTag.count
                }
                if toolReopenSearch < open + openTag.count {
                    toolReopenSearch = open + openTag.count
                }
                let at = ChatSession.index(bytes, closeTag,
                                           toolCloseSearch)
                let reopen = ChatSession.index(bytes, openTag,
                                               toolReopenSearch)
                if let reopen, at == nil || reopen < at! {
                    pending = ChatSession.parsed(Substring(String(
                        decoding: bytes[
                            (open + openTag.count) ..< reopen],
                        as: UTF8.self)), offered)
                    if pending == nil {
                        toolAt = reopen
                        toolSearch = reopen
                        toolCloseSearch = reopen + openTag.count
                        toolReopenSearch = reopen + openTag.count
                    }
                } else if let at {
                    let end = at + closeTag.count
                    pending = completedCall(String(
                        decoding: bytes[open ..< end], as: UTF8.self), offered)
                    if pending == nil {
                        toolCloseSearch = end
                        toolSearch = end
                        toolReopenSearch = end
                        toolAt = nil
                    }
                } else {
                    toolCloseSearch = max(toolCloseSearch,
                        bytes.count - closeTag.count + 1)
                    toolReopenSearch = max(toolReopenSearch,
                        bytes.count - openTag.count + 1)
                }
            }
            let armed = gate?.armed ?? false
            let draftEnded = wasReasoning && closeAt != nil
            if armed != wasArmed || (toolAt != nil) != wasOpen || draftEnded {
                await installSampler(masked: armed, verbatim: toolAt != nil)
            }
            let openRunaway = runsAway(bytes, toolAt, offered)
            stop = content >= set.maxTokens
                || (context > 0 && fed + 1 >= context)
                || (looping && !loopRescue)
                || pending != nil
                || openRunaway
                || starved != nil
            if overflow && !stop && injects < ChatSession.maxInjects {
                if await backend.queuedCount() > 0 {
                    // Spec-committed tokens the transcript has not seen yet:
                    // </think> injected now would land after them; drain first.
                    cur = (try? await backend.decode(cur)) ?? backend.eos
                    fed += 1
                } else {
                    signals.endedThought()
                    injects += 1
                    if loopRescue { thinkRescues = 1 }
                    // The injected close marker is found next pass, and the
                    // whitespace skip eats its newlines, so none of it streams.
                    let close = backend.encode(
                        (stray ? "" : ChatSession.budgetNote) + closing)
                    ids.append(contentsOf: close)
                    for id in close {
                        bytes.append(contentsOf: backend.tokenBytes(id))
                    }
                    trace(.close,
                          summary: "</think> injected (think \(think))")
                    await backend.settle(cur)
                    fed = await backend.position
                    cur = (try? await backend.extend(close)) ?? backend.eos
                    fed += close.count
                }
            } else if !stop {
                cur = (try? await backend.decode(cur)) ?? backend.eos
                fed += 1
                if backend.eosIds.contains(cur), inThinkRegion,
                   closeAt == nil, !backend.shouldStop(),
                   toolAt == nil, thinkRescues == 0,
                   await backend.queuedCount() == 0 {
                    thinkRescues = 1
                    let close = backend.encode(closing)
                    ids.append(contentsOf: close)
                    for id in close {
                        bytes.append(contentsOf: backend.tokenBytes(id))
                    }
                    trace(.close,
                          summary: "</think> injected (eos inside think)")
                    cur = (try? await backend.extend(close)) ?? backend.eos
                    fed += close.count
                }
            }
        }
        await backend.dropQueued()
        if pending == nil, backend.eosIds.contains(cur), !Task.isCancelled,
           !backend.shouldStop(), let open = toolAt,
           ChatSession.index(bytes, ChatSession.closeFn, open) != nil {
            pending = ChatSession.parsed(Substring(String(
                decoding: bytes[(open + openTag.count)...],
                as: UTF8.self)), offered)
            if pending != nil {
                toolLog("eos-cut call rescued (body complete)")
            }
        }
        let whole = Tokenizer.completeUTF8Count(bytes)
        let held = headEnd.isEmpty ? whole : nameFrom ?? whole
        let readable = min(toolAt ?? whole, held, whole)
        if pending == nil, emitted < readable, thinkDecided,
           closeAt != nil || !inThinkRegion {
            var tail = String(decoding: bytes[emitted ..< readable],
                              as: UTF8.self)
            for marker in [wire.reasoningOpen, wire.reasoningClose,
                           wire.header, wire.answerOpen, wire.answerClose]
            where !marker.isEmpty {
                tail = tail.replacingOccurrences(of: marker, with: "")
            }
            if !strippedOfToolBlocks(tail).isEmpty {
                yield(tail)
                said += Array(tail.utf8)
                emitted = readable
            }
        }

        let reason: String
        if pending != nil {
            reason = "tool-call"
        } else if Task.isCancelled {
            reason = "cancelled"
        } else if backend.shouldStop() {
            reason = "stop"
        } else if backend.eosIds.contains(cur) {
            reason = "eos"
        } else if let starved {
            reason = ChatSession.memoryEnd
            trace(.inject, summary: "chat starved: " + starved)
        } else if content >= set.maxTokens {
            reason = "max-tokens"
        } else if context > 0 && fed + 1 >= context {
            reason = ChatSession.contextEnd
        } else if runsAway(bytes, toolAt, offered) {
            reason = "tool-runaway"
        } else {
            reason = "loop-breaker"
        }
        toolLog("decode end: \(reason) after \(steps) tokens "
            + "(think \(think), content \(content))")
        var preamble = ""
        var committedAnswer: String? = nil
        if pending == nil {
            // An opener that never resolved must not enter history as prose; a
            // quoted pair the recovery released has already cleared toolAt.
            var answer = String(decoding: said, as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if strippedOfToolBlocks(answer).isEmpty {
                answer = ""
            } else {
                for pat in [wire.toolCallOpen, wire.toolCallClose]
                where !pat.isEmpty && answer.contains(pat) {
                    Diag.shared.report(
                        "stripped stray tool markup from an answer")
                    answer = answer.replacingOccurrences(of: pat, with: "")
                }
                answer = answer.trimmingCharacters(
                    in: .whitespacesAndNewlines)
            }
            history.append(AgentMessage(role: "assistant", content: answer,
                                        reasoning: ChatSession.kept(thought)))
            committedAnswer = answer
        } else {
            preamble = String(decoding: said, as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let ctx = await backend.position
        let tg = ChatSession.steadyRate(steps, steady)
        let gpuSec = backend.gpuSeconds - gpu0
        let tgGPU = gpuSec > 0 ? Double(steps) / gpuSec : 0
        current.lastMetrics = TurnMetrics(
            ctx: ctx, thinkTokens: tally.think + think,
            contentTokens: tally.content + content, pp: pp, tg: tg,
            tgGPU: tgGPU, endReason: reason, overrun: ctx - fed,
            stopToken: cur, readFraction: current.readFraction,
            readStop: current.readStop)
        trace(.decode, from: g0, ctx: ctx, tokens: steps,
              summary: reason + String(format:
                  " (think %d, content %d, tg %.1f t/s)", think, content, tg),
              text: backend.text(ids))
        if let committedAnswer {
            trace(.answer, tokens: content,
                  summary: "\(committedAnswer.count) chars",
                  text: committedAnswer)
        }
        return (pending, preamble, said.count, ChatSession.kept(thought))
    }

    static func steadyRate(_ steps: Int, _ since: Date?) -> Double {
        var out = 0.0
        if let since, steps > 1 {
            let sec = Date().timeIntervalSince(since)
            if sec > 0 { out = Double(steps - 1) / sec }
        }
        return out
    }

    private func completedCall(_ text: String,
                               _ offered: [Tool]) -> ToolCall? {
        var result: ToolCall? = nil
        if let body = Tools.findToolCall(in: text, from: 0,
                                         open: wire.toolCallOpen,
                                         close: wire.toolCallClose) {
            result = ChatSession.parsed(text[body], offered)
        }
        return result
    }

    private static func parsed(_ body: Substring,
                               _ offered: [Tool]) -> ToolCall? {
        var result = Tools.parse(body)
        if let name = result?.functionName,
           let most = resolveTool(name, offered)?.policy.limits.parameters,
           most != CallLimits().parameters {
            result = Tools.parse(body, parameters: most)
        }
        return result
    }

    private func runsAway(_ bytes: [UInt8], _ toolAt: Int?,
                          _ offered: [Tool]) -> Bool {
        var out = false
        if let toolAt {
            let grown = bytes.count - toolAt
            let least = offered.reduce(CallLimits().bytes) { n, t in
                min(n, t.policy.limits.bytes)
            }
            if grown > least {
                let from = toolAt + openTag.count
                let head = bytes[from...].prefix(ChatSession.nameSpan * 4)
                let name = Tools.openName(String(decoding: head,
                                                 as: UTF8.self))
                let tool = name.flatMap { n in
                    ChatSession.resolveTool(n, offered)
                }
                out = grown > (tool?.policy ?? .standard).limits.bytes
            }
        }
        return out
    }

    private func toolLog(_ s: String) {
        Diag.shared.report(.tools, s)
    }

    private func sanitizedArgs(_ call: ToolCall,
                               _ tool: Tool?) -> [ToolArg] {
        let types = tool.map { found in
            Tools.parameterTypes(found.spec.parametersJSON)
        }
        let typed = tool?.policy.typed == true
        var out: [ToolArg] = []
        for arg in call.params
        where typed ? arg.typed != .null : !arg.value.isEmpty {
            let value = typed ? arg.typed : .string(arg.value)
            if let types {
                if let canon = Tools.canonicalArgName(arg.name,
                                                      Set(types.keys)),
                   !out.contains(where: { a in a.name == canon }) {
                    out.append(ToolArg(name: canon, typed: typed
                        ? value.read(as: types[canon] ?? "") : value))
                }
            } else {
                out.append(ToolArg(name: arg.name, typed: value))
            }
        }
        return out
    }

    static func callSignature(_ name: String, _ args: [ToolArg]) -> String {
        name + "\u{1}" + args.map { a in a.name + "=" + a.value }
            .sorted().joined(separator: "\u{1}")
    }

    static func repeatedCall(_ prior: String) -> String {
        "You already made this exact call. It returned: \(prior)\n"
            + "Do NOT repeat it. Change the arguments, use a different tool, "
            + "or answer the user now from what you already have."
    }

    private func runTool(_ call: RoundCall,
                         _ tool: Tool?,
                         progress: @escaping @Sendable (ToolProgress) -> Void)
        async -> ToolResult {
        var result = ToolResult.failed("no tool runner")
        if let runner = current.settings.runner {
            if let tool {
                var given = toolTurn
                given.progress = progress
                result = await runner.execute(tool.name, call.arguments,
                                              given)
            } else {
                let names = toolSpecs.map { spec in spec.name }
                result = .failed("no tool named "
                    + "'\(call.emitted)'. Available tools: "
                    + "\(names.joined(separator: ", ")). If none of them "
                    + "fit, answer the user directly from your own "
                    + "knowledge.")
            }
        }
        return result
    }

    static func resolveTool(_ name: String, _ available: [Tool]) -> Tool? {
        let lower = name.lowercased()
        var result = available.first { tool in tool.name == name }
            ?? available.first { tool in tool.aliases.contains(lower) }
        if result == nil {
            let near = available.map { tool in
                (tool, editDistance(lower, tool.name.lowercased()))
            }.min { a, b in a.1 < b.1 }
            if let near, near.1 <= max(1, name.count / 4) { result = near.0 }
        }
        return result
    }

    static func editDistance(_ a: String, _ b: String) -> Int {
        let x = Array(a), y = Array(b)
        var result: Int
        if x.isEmpty {
            result = y.count
        } else if y.isEmpty {
            result = x.count
        } else {
            var prev = Array(0 ... y.count)
            var cur = [Int](repeating: 0, count: y.count + 1)
            for i in 1 ... x.count {
                cur[0] = i
                for j in 1 ... y.count {
                    let cost = x[i - 1] == y[j - 1] ? 0 : 1
                    cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                                 prev[j - 1] + cost)
                }
                swap(&prev, &cur)
            }
            result = prev[y.count]
        }
        return result
    }

    static let toolCut = "\n[The result was cut here, the context of the "
        + "conversation is almost full. Answer from this part.]"
    static let toolRefused = ToolStatus.failure(
        "the result does not fit in what is left of the context of this "
            + "conversation. Do not call more tools. Answer the user from "
            + "what you already have.")

    private func trimmed(_ result: String, by over: Int) -> String {
        let ids = backend.encode(result)
        let keep = ids.count - over
            - backend.encode(ChatSession.toolCut).count
        return keep > 0
            ? backend.text(Array(ids.prefix(keep))) + ChatSession.toolCut
            : ChatSession.toolRefused
    }

    private static func reason(_ piece: [UInt8], gap: Bool,
                               _ onReasoning: (@Sendable (String) -> Void)?)
        -> [UInt8] {
        let out = (gap ? Array("\n\n".utf8) : []) + piece
        if gap { onReasoning?("\n\n") }
        onReasoning?(String(decoding: piece, as: UTF8.self))
        return out
    }

    private static func kept(_ thought: [UInt8]) -> String? {
        let text = String(decoding: thought, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }

    private func roundCall(_ call: ToolCall, _ tool: Tool?,
                           _ step: Step, _ said: Int) -> RoundCall {
        RoundCall(preamble: step.preamble, emitted: call.functionName,
                  resolved: tool?.name ?? call.functionName,
                  arguments: sanitizedArgs(call, tool), said: said,
                  thought: step.thought)
    }

    private func toolRound(_ call: RoundCall,
                           _ result: String) -> [AgentMessage] {
        [
            AgentMessage(role: "assistant", content: call.preamble,
                         toolCalls: [AgentToolCall(
                             name: call.emitted, arguments: call.arguments)],
                         reasoning: call.thought),
            AgentMessage(role: "tool", content: result, name: call.resolved),
        ]
    }

    private func toolContinuation(_ call: RoundCall, _ result: String,
                                  _ how: RoundLay,
                                  replays: Bool) async -> Continued {
        var out: Continued = (backend.eos, 0, false, 0)
        do {
            out = try await layRound(call, result, how, replays: replays)
        } catch EngineError.contextFull {
            out.full = true
        } catch {
            Diag.shared.report(.turn, "[chat] a tool round was not laid: "
                + "\(error)")
        }
        return out
    }

    private func layRound(_ call: RoundCall, _ result: String,
                          _ how: RoundLay,
                          replays: Bool) async throws -> Continued {
        let user = history.last { m in m.role == "user" }
            ?? AgentMessage(role: "user", content: "")
        let whole = plain(result)
        var made = block(toolRound(call, whole), after: [user])
        let genText = seeded(made.gen)
        let gen = backend.encode(genText)
        var closed = backend.encode(made.closed)
        let over = context == 0 ? 0
            : committed.count + closed.count + gen.count + room - context
        if over > 0 {
            made = block(toolRound(call, trimmed(whole, by: over)),
                         after: [user])
            closed = backend.encode(made.closed)
            trace(.inject, summary: "tool result cut, \(over) tokens "
                  + "over the context")
        }
        let t0 = Date()
        let opens = how == .live
        let fed = try await feed(
            Laid(ids: closed, chunked: false, forced: how == .kept),
            gen: opens ? gen : [], site: "tool round",
            shown: ("tool continuation (call + response)",
                    made.closed + (opens ? genText : "")))
        if !replays { toolTokens += fed.laid }
        let sec = Date().timeIntervalSince(t0)
        let total = fed.laid + (opens ? gen.count : 0)
        let pp = sec > 0 ? Double(total) / sec : 0
        trace(.prefill, from: t0, ctx: await backend.position,
              tokens: total, summary: String(format: "%.0f t/s", pp))
        return (fed.seed, pp, false, fed.laid)
    }

    private func strippedOfToolBlocks(_ s: String) -> String {
        var out = s
        while let open = out.range(of: wire.toolCallOpen),
              let close = out.range(
                  of: wire.toolCallClose,
                  range: open.upperBound ..< out.endIndex) {
            out.removeSubrange(open.lowerBound ..< close.upperBound)
        }
        return out.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
