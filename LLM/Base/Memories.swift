import Foundation
import Observation

@MainActor @Observable public final class Memories {

    public struct Recall: Sendable {
        public let ids: [String]
        public let block: String
        public let standout: Float
        public let tokens: Int
        public let seconds: Double
        public let searchSeconds: Double
    }

    public struct Note {
        public let id: String
        public let title: String
        public let text: String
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

    public let root: URL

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

    public var count: Int { list.count }

    public func open(encoder: String? = nil) {
        if !isOpen, opening == nil, active {
            let excluded = !backup
            let owner = self.owner
            opening = Task(priority: .utility) { [weak self] in
                let opened = await owner.open(excludedFromBackup: excluded,
                                              encoder: encoder)
                if let self, let opened, !Task.isCancelled {
                    self.adopt(opened.snapshot)
                    self.isOpen = true
                    Task(priority: .utility) { await Memories.build(owner) }
                    ReadBudget.shared.ranker = { query, texts in
                        await owner.scores(query, texts)
                    }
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
        if let snapshot, snapshot.serial > adopted { apply(snapshot) }
    }

    private func apply(_ snapshot: MemorySnapshot) {
        adopted = snapshot.serial
        list = snapshot.list
        trashed = snapshot.trashed
        floor = snapshot.floor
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
        ReadBudget.shared.ranker = nil
        apply(MemorySnapshot.empty)
    }

    public func reopen() {
        close()
        open()
    }

    public func forgetAll() {
        close()
        let owner = self.owner
        Task { await owner.erase() }
    }

    public static func erase() {
        try? FileManager.default.removeItem(at: defaultRoot)
    }

    public func map() async -> String {
        await owner.map()
    }

    nonisolated static let datedBlock = Flags.on("memory-dated")
    nonisolated static let tokenRecall = Flags.on("recall-tokens")
    nonisolated static let meaningGround = Flags.on("ground-meaning")

    static func line(_ concept: Concept,
                     window: (from: Int, to: Int)? = nil) -> String {
        Memories.datedBlock && concept.body.hasPrefix("- ")
            ? Memories.lined(concept, window: window)
            : Memories.headed(concept, window: window)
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

    static func lined(_ concept: Concept, window: (from: Int, to: Int)?,
                      now: Date = Flags.now()) -> String {
        Memories.shown(concept, window).text.components(separatedBy: "\n")
            .filter { line in line.hasPrefix("- ") }
            .map { line in Memories.aged(line, now) + "\n" }.joined()
    }

    static func aged(_ line: String, _ now: Date) -> String {
        let day = String(line.dropFirst(2).prefix(10))
        return Flags.day(day).map { at in
            "- " + day + ", " + Memories.ago(at, now) + ": "
                + String(line.dropFirst(14))
        } ?? line
    }

    nonisolated static func boundary(_ bytes: [UInt8], _ at: Int) -> Int {
        var end = min(at, bytes.count)
        while end > 0 && end < bytes.count && bytes[end] & 0xC0 == 0x80 {
            end -= 1
        }
        return end
    }

    func relevant(_ hit: Hit) -> Bool {
        hit.relevance >= floor
    }

    nonisolated static let tokenFloor =
        Float(Flags.double("recall-floor") ?? 0.35)

    private var cut: Float {
        Memories.tokenRecall ? Memories.tokenFloor : floor
    }

    public func recall(_ question: String, also: [String], pp: Double,
                       excluding read: Set<String>) async -> Recall? {
        var out: Recall? = nil
        missRatio = 0
        if isOpen, !concepts.isEmpty {
            let queries = [question] + also.filter { text in
                !text.isEmpty
            } + Memories.clauses(question)
            let ticket = owner.searches.take()
            let found = await owner.search(
                ticket, queries, limit: Memories.recallLimit + read.count,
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
                !read.contains(hit.concept.id)
                    && hit.relevance >= cut
                    && Memories.recalls(hit.concept)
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

    static func recalls(_ concept: Concept) -> Bool {
        concept.type != MemoryStore.documentType
    }

    nonisolated static let recalledChats = 1

    nonisolated static func factsFirst(_ hits: [Hit]) -> [Hit] {
        let facts = hits.filter { hit in
            hit.concept.type != ConversationNote.type
        }
        let chats = hits.filter { hit in
            hit.concept.type == ConversationNote.type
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
            let l = left.concept.generatedAt ?? .distantPast
            let r = right.concept.generatedAt ?? .distantPast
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

    static let heading = "What you remember about me from our earlier "
        + "chats (in these notes \"the user\" is me, the person "
        + "writing to you); use what bears on my message:\n"

    public static func recall(of notes: [Concept], standout: Float = 0,
                              searched: Double = 0, pp: Double,
                              block given: String = "",
                              windows: [String: (from: Int, to: Int)] = [:])
        -> Recall {
        var block = given
        if block.isEmpty {
            block = Memories.heading
            for note in notes {
                block += Memories.line(note, window: windows[note.id])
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
            note.type != ConversationNote.type
        }
        let chats = rows.filter { note in
            note.type == ConversationNote.type
        }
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

    public func candidates(_ question: String, excluding read: Set<String>,
                           limit: Int) async -> [Concept] {
        var out: [Concept] = []
        if isOpen, !concepts.isEmpty {
            let ticket = owner.searches.take()
            let found = await owner.search(ticket, [question],
                                           limit: limit + read.count)
            out = Array((found?.hits ?? []).map { hit in hit.concept }
                .filter { note in
                    !read.contains(note.id)
                        && note.type != ConversationNote.type
                        && Memories.recalls(note)
                }.prefix(limit))
        }
        return out
    }

    public func note(_ id: String) -> Note? {
        var out: Note? = nil
        if let concept = concepts[id] {
            var text = "My note \"" + concept.title + "\""
            if !concept.description.isEmpty {
                text += ": " + concept.description
            }
            text += "\n\n" + concept.body
            out = Note(id: concept.id, title: concept.title, text: text)
        }
        return out
    }

    public struct Draft: Sendable {
        public let area: String
        public let title: String
        public let description: String
        public let isPrivate: Bool

        public init(area: String = "", title: String, description: String,
                    isPrivate: Bool = false) {
            self.area = area
            self.title = title
            self.description = description
            self.isPrivate = isPrivate
        }
    }

    public struct Remembered: Identifiable, Sendable {
        public let id: String
        public let title: String
    }

    public static let extractionInstruction =
        "From the user's LAST message only, list the durable facts the "
        + "user stated about themselves: preferences, possessions, people, "
        + "pets, places, plans, habits, health or money facts that will "
        + "still be true in six months. Only what the user said, never what "
        + "the assistant supplied, and never a question they asked, a "
        + "lookup, a calculation, a what-if, a story or small talk. If "
        + "there is nothing, reply NONE. Otherwise write one short sentence "
        + "per fact, three at most, each on its own line, and begin every "
        + "sentence with the words The user."

    nonisolated static let lines = Flags.on("memory-lines")

    static let linesInstruction =
        "From the user's LAST message only, list what the user stated "
        + "about themselves: facts about them, their people, pets, places "
        + "and things, their plans and habits, what they did or what "
        + "happened to them, and a change of something they told before. "
        + "Only what the user said, never what the assistant supplied, and "
        + "never a question they asked, a lookup, a calculation, a what-if "
        + "or small talk. If there is nothing, reply NONE. Otherwise write "
        + "one short sentence per item, five at most, each on its own line, "
        + "and begin every sentence with the words The user. Write no "
        + "date: the app adds the date."

    static var draftLimit: Int { Memories.lines ? 5 : 3 }
    static let opening = "the user"
    static let titleWords = 5
    static let trailing: Set<String> = [
        "and", "or", "is", "are", "was", "a", "an", "the", "who", "that",
        "which", "in", "at", "of", "to", "with", "as", "for", "on", "has",
    ]

    nonisolated static func leading(_ text: String,
                                    sentences: Int) -> String {
        var ends = 0
        var cut = text.endIndex
        var i = text.startIndex
        while i < text.endIndex && ends < sentences {
            let next = text.index(after: i)
            let closes = ".!?".contains(text[i])
                && (next == text.endIndex || text[next].isWhitespace)
            if closes {
                ends += 1
                cut = next
            }
            i = next
        }
        return String(text[..<(ends == sentences ? cut : text.endIndex)])
    }

    static func title(of sentence: String) -> String {
        var words = sentence.split(separator: " ").map { word in
            word.trimmingCharacters(in: .punctuationCharacters)
        }.filter { word in !word.isEmpty }
        words = Array(words.prefix(Memories.titleWords))
        while let last = words.last,
              Memories.trailing.contains(last.lowercased()) {
            words.removeLast()
        }
        let joined = words.joined(separator: " ")
        return joined.prefix(1).uppercased() + joined.dropFirst()
    }

    static func subject(_ fact: String, name: String) -> String {
        let lower = fact.lowercased()
        let called = name.lowercased()
        var out = ""
        if lower.hasPrefix(Memories.opening) {
            out = Memories.opening
        } else if !called.isEmpty, lower.hasPrefix(called) {
            out = called
        }
        return out
    }

    static let marker = CharacterSet(charactersIn: " \t-*`\"0123456789.)")

    static func unmarked(_ line: String) -> String {
        let head = line.unicodeScalars.prefix { scalar in
            Memories.marker.contains(scalar)
        }
        return String(String.UnicodeScalarView(
            line.unicodeScalars.dropFirst(head.count)))
            .trimmingCharacters(in: CharacterSet(charactersIn: " \t`\""))
    }

    public static func parseDrafts(_ raw: String,
                                   name: String = "") -> [Draft] {
        var out: [Draft] = []
        for line in raw.components(separatedBy: "\n")
        where out.count < Memories.draftLimit {
            let fact = Memories.leading(Memories.unmarked(line), sentences: 1)
            let subject = Memories.subject(fact, name: name)
            let rest = String(fact.dropFirst(subject.count))
            let said = rest.hasPrefix("'s") || rest.hasPrefix("\u{2019}s")
                ? String(rest.dropFirst(2)) : rest
            let title = Memories.title(of: said)
            if !subject.isEmpty, !title.isEmpty {
                out.append(Draft(title: title, description: fact))
            }
        }
        return out
    }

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
        "nous",
    ]

    nonisolated public static func mentionsSelf(_ said: String) -> Bool {
        said.lowercased().split(whereSeparator: { c in !c.isLetter })
            .contains { word in Memories.selfWords.contains(String(word)) }
    }

    nonisolated public static func speaksOfSelf(_ said: String) -> Bool {
        let lower = said.lowercased()
        let tokens = lower.split(whereSeparator: { c in !c.isLetter })
        let foreign = lower.unicodeScalars.contains { s in
            s.properties.isAlphabetic && s.value > 0x052F
        }
        let stated = lower.trimmingCharacters(in: .whitespacesAndNewlines)
        let asking = stated.hasSuffix("?")
            && Memories.leading(stated, sentences: 1) == stated
        return !asking && (foreign || tokens.contains { word in
            Memories.selfWords.contains(String(word))
        })
    }

    nonisolated static let askings = [
        "wants to", "would like", "asked", "is asking", "is interested",
        "is considering", "is curious", "wonders", "prefers to be called",
        "needs to know",
    ]

    nonisolated static func numbers(_ text: String) -> Set<String> {
        Set(text.split(whereSeparator: { c in !c.isNumber })
            .map(String.init))
    }

    nonisolated static let clauseWords = 3
    nonisolated static let clauseLimit = 3

    nonisolated static func clauses(_ question: String) -> [String] {
        let parts = question
            .replacingOccurrences(of: " and ", with: ",")
            .split(whereSeparator: { c in ",;?.!".contains(c) })
            .map { part in part.trimmingCharacters(in: .whitespaces) }
            .filter { part in
                part.split(separator: " ").count >= Memories.clauseWords
            }
        return parts.count > 1
            ? Array(parts.prefix(Memories.clauseLimit)) : []
    }

    public struct Coverage {
        public let covered: Bool
        public let known: [(id: String, title: String)]
        public let seconds: Double
    }

    public func coverage(_ text: String) async -> Coverage {
        var covered = false
        var known: [(id: String, title: String)] = []
        let began = Date()
        if isOpen, !concepts.isEmpty {
            let ticket = owner.searches.take()
            let found = await owner.search(ticket, [text],
                                           limit: Memories.recallLimit)
            if let found {
                let facts = found.hits.filter { hit in
                    hit.concept.type != ConversationNote.type
                }
                covered = facts.first.map { top in relevant(top) } ?? false
                known = facts.filter { hit in relevant(hit) }
                    .map { hit in (hit.concept.id, hit.concept.title) }
            } else {
                Diag.shared.report(.turn, "[extract] coverage superseded")
            }
        }
        return Coverage(covered: covered, known: known,
                        seconds: Date().timeIntervalSince(began))
    }

    static let quotedLimit = 600

    public static func extractionInstruction(
        known: [(id: String, title: String)], said: String = "") -> String {
        var out = Memories.lines ? linesInstruction : extractionInstruction
        if !said.isEmpty {
            out = "The user's last message was:\n\"\"\"\n"
                + String(said.prefix(Memories.quotedLimit))
                + "\n\"\"\"\n" + out
        }
        if !known.isEmpty {
            out += "\nAlready on file: " + known.map { note in note.title }
                .joined(separator: "; ") + (Memories.lines
                    ? ". Leave out a fact that one of them already states, "
                        + "and keep each new event and each change."
                    : ". Leave out a fact one of them already covers.")
        }
        return out
    }

    public private(set) var seenIds: Set<String> = []
    public private(set) var noted: [Remembered] = []

    public func forgetSeen() {
        seenIds = []
        noted = []
    }

    public func takeNoted() -> [Remembered] {
        let out = noted
        noted = []
        return out
    }

    nonisolated static let generic: Set<String> = [
        "about", "after", "again", "always", "another", "because", "before",
        "being", "between", "could", "every", "known", "might", "never",
        "often", "other", "should", "since", "still", "their", "there",
        "these", "things", "those", "through", "under", "until", "usually",
        "where", "which", "while", "would",
    ]

    nonisolated static func words(_ text: String) -> [String] {
        text.lowercased()
            .split(whereSeparator: { c in !c.isLetter && !c.isNumber })
            .map(String.init)
            .filter { word in
                (word.count >= 5 && !Memories.generic.contains(word))
                    || (word.count == 4 && word.allSatisfy { c in c.isNumber })
            }
    }

    nonisolated static let stem = 5
    nonisolated static let nearDays = 62.0

    nonisolated static func undated(_ text: String,
                                    now: Date = Flags.now()) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.isLenient = false
        let shapes = ["MMMM d, yyyy", "MMMM d yyyy", "d MMMM yyyy", "MMMM d",
                      "d MMMM"]
        var out = text
        let pattern = "(?:[A-Z][a-z]+ \\d{1,2}(?:st|nd|rd|th)?,? \\d{4})"
            + "|(?:\\d{1,2} [A-Z][a-z]+ \\d{4})"
            + "|(?:[A-Z][a-z]+ \\d{1,2}(?:st|nd|rd|th)?)"
            + "|(?:\\d{1,2} [A-Z][a-z]+)"
        let found = (try? NSRegularExpression(pattern: pattern))?
            .matches(in: text, range: NSRange(text.startIndex..., in: text))
            ?? []
        for match in found.reversed() {
            if let range = Range(match.range, in: text) {
                let shown = String(text[range])
                    .replacingOccurrences(of: "st,", with: ",")
                    .replacingOccurrences(of: "nd,", with: ",")
                    .replacingOccurrences(of: "rd,", with: ",")
                    .replacingOccurrences(of: "th,", with: ",")
                let near = shapes.contains { shape in
                    f.dateFormat = shape
                    return f.date(from: shown).map { day in
                        Memories.near(day, shape, now)
                    } ?? false
                }
                if near, let cut = Range(match.range, in: out) {
                    out.replaceSubrange(cut, with: "a date")
                }
            }
        }
        return out
    }

    nonisolated static func near(_ day: Date, _ shape: String,
                                 _ now: Date) -> Bool {
        var at = day
        if !shape.contains("yyyy") {
            let year = Calendar.current.component(.year, from: now)
            at = Calendar.current.date(bySetting: .year, value: year,
                                       of: day) ?? day
        }
        return abs(at.timeIntervalSince(now)) <= Memories.nearDays * 86400
    }

    nonisolated static func grounded(_ draft: Draft, in said: String)
        -> Bool {
        let heard = Set(Memories.words(said).map { word in
            String(word.prefix(Memories.stem))
        })
        let claimed = Memories.words(draft.title + " " + draft.description)
        let spoken = claimed.filter { word in
            heard.contains(String(word.prefix(Memories.stem)))
        }
        let stated = draft.description.lowercased()
        let asking = Memories.askings.contains { phrase in
            stated.contains(phrase)
        }
        let counted = Memories.numbers(Memories.undated(draft.description))
            .isSubset(of: Memories.numbers(said))
        return !claimed.isEmpty && spoken.count * 2 >= claimed.count
            && !asking && counted
    }

    public func remember(_ drafts: [Draft], said: String,
                         source: UUID?, excluding seen: Set<String>)
        async -> [Remembered] {
        var out: [Remembered] = []
        if isOpen {
            let got = await owner.remember(
                drafts, said: said, source: source,
                excluding: seen.union(seenIds), by: modelName)
            adopt(got.snapshot)
            out = got.kept
        }
        return out
    }

    public struct Extracted: Sendable {
        public var kept: [Remembered] = []
        public var drafts = 0
        public var raw = ""
        public var skipped = ""
        public var searched = 0.0

        public var line: String {
            let head = String(raw.prefix(240))
                .replacingOccurrences(of: "\n", with: " | ")
            return skipped.isEmpty
                ? String(format: "[extract] %d draft(s), searched %.2fs, "
                    + "kept %@; raw: %@", drafts, searched,
                    kept.map { note in note.id }.joined(separator: " "), head)
                : "[extract] skipped: " + skipped
        }
    }

    public func extract(said: String, exchange: String, name: String,
                        source: UUID?, excluding seen: Set<String>,
                        ask: (String) async -> String) async -> Extracted {
        var out = Extracted()
        if !Memories.speaksOfSelf(said) {
            out.skipped = "the user said nothing about themselves"
        } else {
            let coverage = await coverage(exchange)
            out.searched = coverage.seconds
            if coverage.covered && !Memories.lines {
                out.skipped = "covered by " + coverage.known.map { note in
                    note.id
                }.joined(separator: " ")
            } else {
                out.raw = await ask(Memories.extractionInstruction(
                    known: coverage.known, said: said))
                let drafts = Memories.parseDrafts(out.raw, name: name)
                out.drafts = drafts.count
                out.kept = await remember(drafts, said: said, source: source,
                                          excluding: seen)
            }
        }
        return out
    }

    public func keep(_ note: ConversationNote, title: String,
                     concluded: String) async {
        if isOpen {
            adopt(await owner.keep(note, title: title, concluded: concluded,
                                   by: modelName))
        }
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

    nonisolated static func dated(_ concept: Concept,
                                  now: Date = Flags.now()) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "d MMMM yyyy"
        let made = Memories.createdAt(concept) ?? concept.generatedAt
            ?? MemoryStore.fetchedAt(concept)
        let changed = Memories.changedAt(concept)
        var out = ""
        if let made {
            out = " (noted " + f.string(from: made) + ", "
                + Memories.ago(made, now)
            if let changed,
               Memories.ago(changed, now) != Memories.ago(made, now) {
                out += "; changed " + f.string(from: changed) + ", "
                    + Memories.ago(changed, now)
            }
            out += ")"
        }
        return out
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

    func page(_ name: String, _ args: [ToolArg]) async -> String? {
        var out: String? = nil
        if isOpen { out = await owner.page(name, args) }
        return out
    }

    func keepPage(_ name: String, _ args: [ToolArg], text: String,
                  body: String) async -> String {
        var out = text
        if isOpen, let kept = await owner.keepPage(name, args, text: text,
                                                   body: body) {
            adopt(kept)
            if let id = MemoryTools.pageId(name, args) {
                out += "\n[kept as note " + id + "]"
            }
        }
        return out
    }

    public func keepPicture(names: [String], stamp: String,
                            caption: String, answer: String) async {
        if isOpen {
            adopt(await owner.keepPicture(names: names, stamp: stamp,
                                          caption: caption, answer: answer))
        }
    }

    public func importMarkdown(from dir: String) async -> Int {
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

    func tool(_ name: String, _ args: [ToolArg]) async -> String {
        let ticket = name == MemoryTools.search ? owner.searches.take() : 0
        let reply = await owner.tool(name, args, ticket: ticket,
                                     by: modelName)
        seenIds.formUnion(reply.seen)
        if let note = reply.noted {
            noted.removeAll { seen in seen.id == note.id }
            noted.append(note)
        }
        adopt(reply.snapshot)
        return reply.text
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
