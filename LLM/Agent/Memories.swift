import Foundation
import Observation

@MainActor @Observable public final class Memories: PageShelf {

    public struct Recall: Sendable {
        public let ids: [String]
        public let block: String
        public let standout: Float
        public let tokens: Int
        public let seconds: Double
        public let searchSeconds: Double
    }

    public static let folder = Flags.value("memories-folder")
        ?? "memories.noindex"
    static let enabledKey = "totalRecall"
    static let backupKey = "backupMemories"
    static let bytesPerToken = 3.5
    static let recallLimit = Flags.int("recall-notes") ?? 3
    static let bodyCap = 600
    public static var supported: Bool { true }

    public static let defaultRoot: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true)) ?? fm.temporaryDirectory
        return support.appendingPathComponent(folder, isDirectory: true)
    }()

    nonisolated public static let budgetSeconds: Double =
        Flags.double("recall-budget") ?? 5

    package let root: URL

    public var enabled: Bool {
        didSet {
            UserDefaults.standard.set(enabled, forKey: Memories.enabledKey)
        }
    }

    public var backup: Bool {
        didSet {
            UserDefaults.standard.set(backup, forKey: Memories.backupKey)
            Memories.exclude(root, !backup)
        }
    }

    let owner: MemoryStore
    private var opening: Task<Void, Never>?
    private var erasing: Task<Void, Never>?
    private var forgotten: Set<String> = []
    var concepts: [String: Concept] = [:]
    private var floor: Float = 0

    public private(set) var isOpen = false
    public private(set) var missRatio: Float = 0
    public internal(set) var list: [MemoryRow] = []
    public internal(set) var trashed: [MemoryRow] = []
    public private(set) var revision = 0

    public init(root: URL = Memories.defaultRoot) {
        let d = UserDefaults.standard
        self.root = root
        owner = MemoryStore(root: root)
        enabled = d.object(forKey: Memories.enabledKey) as? Bool ?? true
        backup = d.bool(forKey: Memories.backupKey)
    }

    public var active: Bool {
        Memories.supported && enabled && Flags.on("memories")
    }

    package var count: Int { list.count }

    public func open(encoder: String? = nil) {
        if !isOpen, opening == nil, active {
            let excluded = !backup
            let owner = self.owner
            let erased = erasing
            opening = Task(priority: .utility) { [weak self] in
                await erased?.value
                let opened = await owner.open(excludedFromBackup: excluded,
                                              encoder: encoder)
                if let self, let opened, !Task.isCancelled {
                    self.isOpen = true
                    self.adopt(opened.snapshot)
                    Task(priority: .utility) { await Memories.build(owner) }
                    Diag.shared.report(.load, String(
                        format: "[memories] %d concepts, re-embedded %d, "
                            + "%.2fs at %@", opened.snapshot.concepts.count,
                        opened.embedded, opened.seconds, owner.root.path))
                }
                if !Task.isCancelled { self?.opening = nil }
            }
        }
    }

    nonisolated static func build(_ owner: MemoryStore) async {
        let t0 = Date()
        await owner.pruneTokens()
        var left = await owner.buildTokens()
        while left > 0 && !Task.isCancelled {
            await Task.yield()
            left = await owner.buildTokens()
        }
        Diag.shared.report(.load, String(
            format: "[memories] token states built in %.1fs",
            Date().timeIntervalSince(t0)))
    }

    public func awaitOpen() async {
        open()
        await opening?.value
    }

    private var adopted = 0

    func adopt(_ snapshot: MemorySnapshot?) {
        if isOpen, let snapshot, snapshot.serial > adopted {
            apply(snapshot)
        }
    }

    private func apply(_ snapshot: MemorySnapshot) {
        adopted = snapshot.serial
        list = snapshot.list
        trashed = snapshot.trashed
        floor = snapshot.floor
        forgotten = snapshot.forgotten
        concepts = [:]
        for concept in snapshot.concepts { concepts[concept.id] = concept }
        revision += 1
    }

    nonisolated static func exclude(_ root: URL, _ on: Bool) {
        var values = URLResourceValues()
        values.isExcludedFromBackup = on
        var url = root
        try? url.setResourceValues(values)
    }

    private func close() {
        opening?.cancel()
        opening = nil
        isOpen = false
        apply(MemorySnapshot.empty)
    }

    package func reopen() {
        close()
        open()
    }

    public func forgetAll(chats: [UUID]) {
        close()
        let owner = self.owner
        let before = erasing
        erasing = Task {
            await before?.value
            await owner.erase(chats: chats)
        }
    }

    public static func erase() {
        try? FileManager.default.removeItem(at: defaultRoot)
    }

    nonisolated static let tokenRecall = Flags.on("recall-tokens")

    static func line(_ concept: Concept,
                     window: (from: Int, to: Int)? = nil,
                     latest: Bool = false) -> String {
        concept.type == ConversationNote.type
            ? Memories.episode(concept, latest: latest)
            : Memories.headed(concept, window: window)
    }

    static func episode(_ concept: Concept, latest: Bool,
                        now: Date = Flags.now()) -> String {
        let bytes = Array(ConversationNote.summary(concept.body).utf8)
        let end = Memories.boundary(bytes, Memories.bodyCap)
        let when = Memories.stamp(concept, now) ?? concept.title
        return "- " + when + (latest ? " (latest)" : "") + ": "
            + String(decoding: bytes[..<end], as: UTF8.self)
            + (end < bytes.count ? " ..." : "") + "\n"
    }

    static func shown(_ concept: Concept, _ window: (from: Int, to: Int)?)
        -> (text: String, cut: Bool) {
        let bytes = Array(concept.body.utf8)
        let span = window ?? (0, Memories.bodyCap)
        let end = Memories.boundary(bytes, span.to)
        return (String(decoding: bytes[span.from..<end], as: UTF8.self),
                end < bytes.count)
    }

    static func headed(_ concept: Concept,
                       window: (from: Int, to: Int)?) -> String {
        var out = "- " + concept.title + Memories.dated(concept)
        if concept.description.lowercased().hasPrefix(Memories.opening) {
            out = "- " + concept.description + Memories.dated(concept)
        } else if !concept.description.isEmpty {
            out += ": " + concept.description
        }
        if !concept.body.isEmpty {
            let shown = Memories.shown(concept, window)
            out += "\n  " + ((window?.from ?? 0) > 0 ? "... " : "")
                + shown.text.replacingOccurrences(of: "\n", with: " ")
            if shown.cut { out += " ..." }
        }
        return out + "\n"
    }

    nonisolated static func boundary(_ bytes: [UInt8], _ at: Int) -> Int {
        var end = min(at, bytes.count)
        while end > 0 && end < bytes.count && bytes[end] & 0xC0 == 0x80 {
            end -= 1
        }
        return end
    }

    nonisolated static let tokenFloor =
        Float(Flags.double("recall-floor") ?? 0.35)

    private var cut: Float {
        Memories.tokenRecall ? Memories.tokenFloor : floor
    }

    public func recall(_ question: String, also: [String], pp: Double,
                       excluding given: Set<String>) async -> Recall? {
        var out: Recall? = nil
        let read = given.union(seenIds)
        missRatio = 0
        if isOpen, !concepts.isEmpty {
            let queries = [question] + also.filter { text in
                !text.isEmpty
            } + Memories.clauses(question)
            let ticket = owner.searches.take()
            let found = await owner.search(
                ticket, queries, filter: Memories.riding,
                limit: Memories.recallLimit + read.count,
                tokens: Memories.tokenRecall)
            if let found {
                out = await recalled(found, about: question, pp: pp,
                                     excluding: read)
            } else {
                Diag.shared.report(.turn, "[recall] superseded")
            }
        } else if !isOpen, active {
            Diag.shared.report(.turn, "[recall] the store is not open yet")
            open()
        }
        return out
    }

    private func recalled(_ result: SearchResult, about question: String,
                          pp: Double,
                          excluding read: Set<String>) async -> Recall? {
        var out: Recall? = nil
        let searched = result.embedSeconds + result.scanSeconds
            + result.literalSeconds
        let fresh = Memories.factsFirst(Memories.freshestFirst(
            result.hits.filter { hit in
                !read.contains(hit.concept.id) && hit.relevance >= cut
            })).prefix(Memories.recallLimit)
        if !fresh.isEmpty {
            var notes = fresh.map { hit in hit.concept }
            var windows: [String: (from: Int, to: Int)] = [:]
            for note in notes {
                windows[note.id] = await owner.window(
                    note.id, about: question, limit: Memories.bodyCap)
            }
            var made = Memories.recall(of: notes, standout: result.standout,
                                       searched: searched, pp: pp,
                                       windows: windows)
            while made.seconds > Memories.budgetSeconds, notes.count > 1 {
                notes.removeLast()
                made = Memories.recall(of: notes, standout: result.standout,
                                       searched: searched, pp: pp,
                                       windows: windows)
            }
            out = made
        } else {
            let unread = result.hits.first { hit in
                !read.contains(hit.concept.id)
            }
            missRatio = cut > 0 ? (unread?.relevance ?? 0) / cut : 0
            Diag.shared.report(.turn, String(
                format: "[recall] nothing: top unread %.3f of %.3f, "
                    + "standout %.1f, %d of %d concepts fit, "
                    + "searched %.2fs",
                unread?.relevance ?? 0, cut, result.standout, fresh.count,
                concepts.count, searched))
        }
        return out
    }

    nonisolated static let riding = Filter(
        without: [MemoryStore.documentType])
    nonisolated static let judged = Filter(
        without: [MemoryStore.documentType, ConversationNote.legacyType])

    nonisolated static let recalledChats = 1

    nonisolated static func factsFirst(_ hits: [Hit]) -> [Hit] {
        let facts = hits.filter { hit in
            hit.concept.type != ConversationNote.legacyType
        }
        let chats = hits.filter { hit in
            hit.concept.type == ConversationNote.legacyType
        }
        return facts + chats.prefix(Memories.recalledChats)
    }

    nonisolated static let recencyMargin: Float = 0.03

    nonisolated static func freshestFirst(_ hits: [Hit]) -> [Hit] {
        let top = hits.map { hit in hit.relevance }.max() ?? 0
        let close = hits.filter { hit in
            hit.relevance >= top - Memories.recencyMargin
        }
        let rest = hits.filter { hit in
            hit.relevance < top - Memories.recencyMargin
        }
        let dated = close.sorted { left, right in
            let l = Memories.currentAt(left.concept) ?? .distantPast
            let r = Memories.currentAt(right.concept) ?? .distantPast
            let ordered: Bool
            if l != r {
                ordered = l > r
            } else if left.relevance != right.relevance {
                ordered = left.relevance > right.relevance
            } else {
                ordered = left.concept.id < right.concept.id
            }
            return ordered
        }
        return dated + rest
    }

    static let heading = "Notes from my earlier chats with you (in these "
        + "notes \"the user\" is me, the person writing to you), with the "
        + "date each came up, newest first. When two notes disagree, the "
        + "latest one is current. Use what bears on my message:\n"

    nonisolated static func madeAt(_ concept: Concept) -> Date? {
        Memories.createdAt(concept) ?? concept.generatedAt
            ?? MemoryStore.fetchedAt(concept)
    }

    nonisolated static func currentAt(_ concept: Concept) -> Date? {
        Memories.changedAt(concept) ?? Memories.madeAt(concept)
    }

    static func newestFirst(_ notes: [Concept]) -> [Concept] {
        notes.sorted { left, right in
            (Memories.currentAt(left) ?? .distantPast)
                > (Memories.currentAt(right) ?? .distantPast)
        }
    }

    public static func recall(of notes: [Concept], standout: Float = 0,
                              searched: Double = 0, pp: Double,
                              block given: String = "",
                              windows: [String: (from: Int, to: Int)] = [:])
        -> Recall {
        var block = given
        if block.isEmpty {
            block = Memories.heading
            let ordered = Memories.newestFirst(notes)
            for (at, note) in ordered.enumerated() {
                block += Memories.line(note, window: windows[note.id],
                                       latest: at == 0 && ordered.count > 1)
            }
            block += "\n"
        }
        let tokens = Int(Double(block.utf8.count) / Memories.bytesPerToken)
        return Recall(
            ids: notes.map { note in note.id }, block: block,
            standout: standout, tokens: tokens,
            seconds: pp > 0 ? Double(tokens) / pp : 0,
            searchSeconds: searched)
    }

    public static let aboutFrame = "Read the message below. Is the person "
        + "asking what you remember or know about them, or about your "
        + "earlier conversations with them? Answer with one word, yes or no."
        + "\n\nMessage:\n{item}"
    public static let helpsFrame = "Below are a note saved from an earlier "
        + "chat with a person, and a new message from that person. Would "
        + "knowing the note help you give a better answer to the message? "
        + "Answer with one word, yes or no.\n\n{item}"
    static let listedFacts = 10
    static let listedChats = 6

    public func listing(pp: Double) -> Recall? {
        let rows = list.compactMap { row in concepts[row.id] }
        let facts = rows.filter { note in
            !ConversationNote.isChat(note)
                && !MemoryStore.sourced.contains(note.type)
        }
        let chats = rows.filter { note in ConversationNote.isChat(note) }
        var block = "Everything you remember about me from our earlier "
            + "chats (in these notes \"the user\" is me, the person writing "
            + "to you):\n"
        if !facts.isEmpty { block += "What I told you about myself:\n" }
        for note in facts.prefix(Memories.listedFacts) {
            block += "- " + (note.description.isEmpty
                ? note.title : note.description) + Memories.dated(note) + "\n"
        }
        if !chats.isEmpty { block += "Our earlier conversations:\n" }
        for note in chats.prefix(Memories.listedChats) {
            block += "- " + note.title + Memories.dated(note) + ": "
                + note.description + "\n"
        }
        let shown = Array(facts.prefix(Memories.listedFacts))
            + Array(chats.prefix(Memories.listedChats))
        var out: Recall? = nil
        if !shown.isEmpty {
            out = Memories.recall(of: shown, pp: pp, block: block + "\n")
        }
        return out
    }

    public func candidates(_ question: String, excluding given: Set<String>,
                           limit: Int) async -> [Concept] {
        var out: [Concept] = []
        let read = given.union(seenIds)
        if isOpen, !concepts.isEmpty {
            let ticket = owner.searches.take()
            let found = await owner.search(ticket, [question],
                                           filter: Memories.judged,
                                           limit: limit + read.count)
            out = Array((found?.hits ?? []).map { hit in hit.concept }
                .filter { note in !read.contains(note.id) }.prefix(limit))
        }
        return out
    }

    public struct Remembered: Identifiable, Sendable {
        public let id: String
        public let title: String
    }

    static let opening = "the user"

    nonisolated static let selfWords: Set<String> = [
        "i", "my", "me", "mine", "myself", "we", "our", "us", "remember",
        "\u{044F}", "\u{043C}\u{0435}\u{043D}\u{044F}",
        "\u{043C}\u{043D}\u{0435}", "\u{043C}\u{043E}\u{0439}",
        "\u{043C}\u{043E}\u{044F}", "\u{043C}\u{043E}\u{0451}",
        "\u{043C}\u{043E}\u{0435}", "\u{043C}\u{043E}\u{0438}",
        "\u{043C}\u{044B}", "\u{043D}\u{0430}\u{0441}",
        "\u{043D}\u{0430}\u{0448}",
        "\u{0437}\u{0430}\u{043F}\u{043E}\u{043C}\u{043D}\u{0438}",
        "ich", "mein", "meine", "mich", "mir", "wir", "unser",
        "yo", "mi", "mis", "nosotros", "je", "mon", "ma", "mes", "moi",
        "nous", "\u{6211}", "\u{6211}\u{4EEC}", "\u{6211}\u{5011}",
        "\u{79C1}", "\u{50D5}", "\u{4FFA}",
    ]

    nonisolated public static func mentionsSelf(_ said: String) -> Bool {
        said.lowercased().split(whereSeparator: { c in !c.isLetter })
            .flatMap { run in ConversationNote.wordList(String(run)) }
            .contains { word in Memories.selfWords.contains(word) }
    }

    nonisolated static let clauseWords = 3
    nonisolated static let clauseLimit = 3

    nonisolated static func clauses(_ question: String) -> [String] {
        let parts = question
            .replacingOccurrences(of: " and ", with: ",")
            .split(whereSeparator: { c in ConversationNote.endsClause(c) })
            .map { part in part.trimmingCharacters(in: .whitespaces) }
            .filter { part in
                ConversationNote.words(part) >= Memories.clauseWords
            }
        return parts.count > 1
            ? Array(parts.prefix(Memories.clauseLimit)) : []
    }

    package private(set) var seenIds: Set<String> = []
    package private(set) var noted: [Remembered] = []

    public func forgetSeen() {
        seenIds = []
        noted = []
    }

    private func saw(_ id: String) {
        let source = concepts[id].flatMap { page in
            MemoryStore.resource(page)
        }
        let same = concepts.values.filter { other in
            source != nil && MemoryStore.resource(other) == source
        }
        seenIds.formUnion([id] + same.map { other in other.id })
    }

    public func takeNoted() -> [Remembered] {
        let out = noted
        noted = []
        return out
    }

    public func lines(of note: ConversationNote, from session: ChatSession,
                      brief: Bool) async -> [ConversationNote.Line] {
        var out: [ConversationNote.Line] = []
        let id = ConversationNote.id(note.conversation)
        if forgotten.contains(id) {
            Diag.shared.report(.turn, "[episode] " + id + " was forgotten, "
                               + "no note turn runs")
        } else if brief {
            let body = concepts[id]?.body
            let old = ConversationNote.stored(body ?? "")
            let fresh = BriefNote.fresh(note.asked, beside: old)
            let shares = fresh.isEmpty ? [] : await session.judge(
                frame: BriefNote.frame, items: fresh.map { l in l.text },
                options: BriefNote.options, label: "episode")
            out = old + BriefNote.told(fresh, shares)
        } else {
            out = ConversationNote.parsed(
                await session.ask(.notes(ConversationNote.instruction)))
        }
        return out
    }

    public func keep(_ note: ConversationNote,
                     _ lines: [ConversationNote.Line], title: String,
                     recalled: Set<String> = []) async -> Bool {
        var kept: MemorySnapshot? = nil
        if isOpen {
            kept = await owner.keep(note, lines, title: title,
                                    recalled: recalled, by: modelName)
            adopt(kept)
        }
        return kept != nil
    }

    nonisolated static func generatedLine(_ by: String) -> String {
        "generated: { by: " + by + ", at: "
            + Store.iso.string(from: Flags.now()) + " }"
    }

    nonisolated static let changedKey = "changed:"
    nonisolated static let createdKey = "created:"

    nonisolated static func createdLines(_ existing: Concept?) -> [String] {
        let kept = existing?.extraFrontmatter.contains { line in
            line.hasPrefix(Memories.createdKey)
        } ?? false
        let at = existing?.generatedAt ?? Flags.now()
        return kept || existing == nil ? []
            : [Memories.createdKey + " " + Store.iso.string(from: at)]
    }

    nonisolated static func createdAt(_ concept: Concept) -> Date? {
        concept.extraFrontmatter.first { line in
            line.hasPrefix(Memories.createdKey)
        }.flatMap { line in
            Store.iso.date(from: String(line.dropFirst(
                Memories.createdKey.count))
                .trimmingCharacters(in: .whitespaces))
        }
    }

    nonisolated static func changedLine() -> String {
        Memories.changedKey + " " + Store.iso.string(from: Flags.now())
    }

    nonisolated static func changedAt(_ concept: Concept) -> Date? {
        concept.extraFrontmatter.last { line in
            line.hasPrefix(Memories.changedKey)
        }.flatMap { line in
            Store.iso.date(from: String(line.dropFirst(
                Memories.changedKey.count))
                .trimmingCharacters(in: .whitespaces))
        }
    }

    nonisolated static func day(_ at: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "d MMMM yyyy"
        return f.string(from: at)
    }

    nonisolated static func stamp(_ concept: Concept,
                                  _ now: Date) -> String? {
        let changed = Memories.changedAt(concept)
        return Memories.madeAt(concept).map { made in
            var out = Memories.day(made) + ", " + Memories.ago(made, now)
            if let changed,
               Memories.ago(changed, now) != Memories.ago(made, now) {
                out += "; changed " + Memories.day(changed) + ", "
                    + Memories.ago(changed, now)
            }
            return out
        }
    }

    nonisolated static func dated(_ concept: Concept,
                                  now: Date = Flags.now()) -> String {
        Memories.stamp(concept, now).map { when in
            " (noted " + when + ")"
        } ?? ""
    }

    nonisolated static func ago(_ then: Date, _ now: Date) -> String {
        let calendar = Calendar.current
        let days = calendar.dateComponents(
            [.day], from: calendar.startOfDay(for: then),
            to: calendar.startOfDay(for: now)).day ?? 0
        let out: String
        if days <= 0 {
            out = "today"
        } else if days == 1 {
            out = "yesterday"
        } else {
            out = "\(days) days ago"
        }
        return out
    }

    public var modelName = "model"

    nonisolated func beginTurn() {
        let owner = self.owner
        Task { await owner.beginTurn() }
    }

    public func page(_ id: String, limit: Int) async -> ToolResult? {
        let kept = isOpen ? await owner.page(id, limit: limit) : nil
        if kept != nil { saw(id) }
        return kept.map { text in ToolResult(text) }
    }

    public func keepPage(_ note: ToolNote) async -> Bool {
        let kept = isOpen ? await owner.keepPage(note) : nil
        adopt(kept)
        if kept != nil { saw(note.id) }
        return kept != nil
    }

    public func rank(_ query: String, _ texts: [String]) async -> [Float] {
        isOpen ? await owner.scores(query, texts) : []
    }

    public func keepPicture(names: [String], stamp: String,
                            caption: String, answer: String) async {
        if isOpen {
            adopt(await owner.keepPicture(names: names, stamp: stamp,
                                          caption: caption, answer: answer))
            if let first = names.first {
                saw(MemoryStore.pictureId(first, stamp))
            }
        }
    }

    package func importMarkdown(from dir: String) async -> Int {
        var count = 0
        if isOpen {
            let got = await owner.importMarkdown(from: dir)
            adopt(got.snapshot)
            count = got.count
        }
        return count
    }

    public func keepDocument(name: String, text: String) async {
        if isOpen {
            adopt(await owner.keepDocument(name: name, text: text))
        }
    }

    public static let captionInstruction = "Describe the picture in this "
        + "conversation in one sentence of about 25 words: what it shows, "
        + "any text in it, and what it seems to be for. Write only that "
        + "sentence."

    func tool(_ name: String, _ args: [ToolArg],
              _ budget: ReadBudget) async -> ToolResult {
        let ticket = name == MemoryTools.search ? owner.searches.take() : 0
        let reply = await owner.tool(name, args, ticket: ticket,
                                     by: modelName, budget)
        seenIds.formUnion(reply.seen)
        if let note = reply.noted {
            noted.removeAll { seen in seen.id == note.id }
            noted.append(note)
        }
        adopt(reply.snapshot)
        return ToolResult(reply.text, status: reply.status)
    }

    nonisolated static func searchText(_ store: Store, _ result: SearchResult,
                                       _ shown: [Hit]) -> String {
        var out = ""
        if shown.isEmpty {
            out = "none of the user's notes is about this; answer from your "
                + "own knowledge\n"
        } else {
            for hit in shown { out += StoreText.line(store, hit) }
            let hidden = result.hits.count - shown.count
            if hidden > 0 {
                out += "\(hidden) other note(s) came up and none is about "
                    + "this\n"
            }
        }
        return out
    }
}
