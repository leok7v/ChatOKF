import Foundation

public final class Supersedable: @unchecked Sendable {
    private let lock = NSLock()
    private var issued = 0

    public init() {}

    public func take() -> Int {
        lock.lock()
        issued += 1
        let ticket = issued
        lock.unlock()
        return ticket
    }

    public func current(_ ticket: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ticket == issued
    }
}

struct MemorySnapshot: Sendable {
    let serial: Int
    let concepts: [Concept]
    let list: [MemoryRow]
    let trashed: [MemoryRow]
    let floor: Float
    let forgotten: Set<String>

    static let empty = MemorySnapshot(serial: 0, concepts: [], list: [],
                                      trashed: [], floor: 0, forgotten: [])
}

actor MemoryStore {

    struct Opened: Sendable {
        let snapshot: MemorySnapshot
        let embedded: Int
        let seconds: Double
    }

    struct ToolReply: Sendable {
        var text: String
        var status = ToolStatus.done
        var seen: [String] = []
        var noted: Memories.Remembered? = nil
        var snapshot: MemorySnapshot? = nil

        static func failed(_ text: String) -> ToolReply {
            ToolReply(text: ToolStatus.failure(text), status: .failed)
        }
    }

    let root: URL
    nonisolated let searches = Supersedable()
    private var embedder: Embedder?
    private(set) var store: Store?
    var forgotten: [String: Date] = [:]
    private var written: Set<String> = []

    init(root: URL) {
        self.root = root
    }

    func open(excludedFromBackup: Bool, encoder: String? = nil) -> Opened? {
        var out: Opened? = nil
        if embedder == nil, let path = encoder ?? EncoderPack.path {
            embedder = ModernBertEmbedder.load(ggufPath: path)
        }
        if embedder == nil {
            Diag.shared.report(.load, "[memories] not open: no encoder on "
                               + "disk yet")
        }
        if let embedder {
            try? FileManager.default.createDirectory(
                at: root, withIntermediateDirectories: true)
            Memories.exclude(root, excludedFromBackup)
            sweepSidecars(keeping: [
                Store.sidecarName(for: embedder.name),
                Store.paragraphSidecarName(for: embedder.name),
                Store.tokenFolderName(for: embedder.name)])
            let t0 = Date()
            let loaded = Store(root: root, embedder: embedder)
            loaded.keepsTokens = Memories.tokenRecall
            loaded.unheld = [MemoryStore.pageType, MemoryStore.documentType]
            loaded.load()
            store = loaded
            forgotten = readForgotten()
            purgeExpired()
            unpage(loaded)
            retireOldPages(loaded)
            out = Opened(snapshot: snapshot(), embedded: loaded.embeddedCount,
                         seconds: Date().timeIntervalSince(t0))
        }
        return out
    }

    private func unpage(_ store: Store) {
        let pages = store.concepts.filter { concept in
            concept.type == MemoryStore.pageType
        }
        for page in pages {
            let clean = MemoryTools.unpaged(page.body)
            if clean != page.body, (try? store.write(
                id: page.id, type: page.type, title: page.title,
                description: page.description, tags: page.tags,
                body: clean, status: page.status,
                staleAfter: page.staleAfter)) != nil {
                store.reload(id: page.id)
                Diag.shared.report(.load, "[memories] unpaged " + page.id)
            }
        }
    }

    private func sweepSidecars(keeping names: Set<String>) {
        let fm = FileManager.default
        let found = (try? fm.contentsOfDirectory(atPath: root.path)) ?? []
        for file in found
        where file.hasPrefix(Store.sidecarPrefix) && !names.contains(file) {
            try? fm.removeItem(at: root.appendingPathComponent(file))
            Diag.shared.report(.load, "[memories] removed " + file)
        }
    }

    static let tokenBatch = 64

    func pruneTokens() {
        if let store, store.keepsTokens { store.pruneTokens() }
    }

    func buildTokens() -> Int {
        var left = 0
        if let store, store.keepsTokens {
            left = store.buildTokens(limit: MemoryStore.tokenBatch)
        }
        return left
    }

    func erase(chats saved: [UUID]) {
        let fm = FileManager.default
        let area = ConversationNote.area + "/"
        let files = (try? fm.contentsOfDirectory(
            atPath: root.appendingPathComponent(area).path)) ?? []
        let chats = saved.map { chat in ConversationNote.id(chat) }
            + Array(readForgotten().keys) + Array(written)
            + readTrash().map { entry in entry.id }
            + files.filter { name in name.hasSuffix(".md") }.map { name in
                area + String(name.dropLast(3))
            }
        store = nil
        try? fm.removeItem(at: root)
        forgotten = [:]
        written = []
        forget(chats)
    }

    func snapshot() -> MemorySnapshot {
        snapshot(trashed: readTrash())
    }

    private var snapshots = 0

    func snapshot(trashed: [TrashedMemory]) -> MemorySnapshot {
        let concepts = store?.concepts ?? []
        snapshots += 1
        return MemorySnapshot(
            serial: snapshots,
            concepts: concepts,
            list: concepts.map { concept in MemoryStore.row(concept) }
                .sorted { a, b in a.updated > b.updated },
            trashed: trashed
                .sorted { a, b in a.trashedAt > b.trashedAt }
                .map { entry in MemoryStore.row(entry) },
            floor: embedder?.relevanceFloor ?? 0,
            forgotten: Set(forgotten.keys))
    }

    func window(_ id: String, about: String, limit: Int)
        -> (from: Int, to: Int)? {
        var out: (from: Int, to: Int)? = nil
        if let store, let concept = store.concept(id) {
            out = store.window(concept, about: about, limit: limit)
        }
        return out
    }

    func search(_ ticket: Int, _ queries: [String],
                filter: Filter = Filter(), limit: Int,
                tokens: Bool = false) -> SearchResult? {
        var out: SearchResult? = nil
        if let store, searches.current(ticket) {
            out = tokens
                ? store.tokenSearch(queries[0], filter: filter, limit: limit)
                : store.search(queries, filter: filter, limit: limit)
        }
        return out
    }

    static func localDay(_ at: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone.current
        f.dateFormat = "yyyy-MM-dd"
        return f.string(from: at)
    }

    func liken(_ lines: [String], to question: String) -> [ToldLine] {
        var out: [ToldLine] = []
        if let store {
            let asked = store.queryTokens(question)
            out = lines.map { line in
                ToldLine(text: line,
                         score: store.maxSim(asked, store.lineTokens(line)))
            }
        }
        return out
    }

    func scores(_ query: String, _ texts: [String]) -> [Float] {
        var out: [Float] = []
        if let embedder {
            let asked = embedder.embedQuery(query)
            out = texts.map { text in
                let vector = embedder.embedPassage(text)
                var score: Float = 0
                for i in 0..<min(asked.count, vector.count) {
                    score += asked[i] * vector[i]
                }
                return score
            }
        }
        return out
    }

    private func heard(_ store: Store, _ recalled: Set<String>) -> [[Float]] {
        let texts = recalled.compactMap { id in store.concept(id) }
            .flatMap { note in
                [note.description] + note.body.components(separatedBy: "\n")
                    .map { line in
                        ConversationNote.written(line)?.text ?? line
                    }
            }.filter { text in !text.isEmpty }
        return texts.compactMap { text in embedder?.embedPassage(text) }
    }

    private func echo(_ text: String, _ heard: [[Float]]) -> Float {
        let said = embedder?.embedPassage(text) ?? []
        return heard.map { vector in
            zip(said, vector).reduce(Float(0)) { sum, pair in
                sum + pair.0 * pair.1
            }
        }.max() ?? 0
    }

    private func echoes(_ text: String, _ heard: [[Float]],
                        _ said: [[Float]]) -> Bool {
        let recalled = echo(text, heard)
        let own = echo(text, said)
        Diag.shared.report(.turn, String(
            format: "[episode] recalled %.3f said %.3f %@", recalled, own,
            String(text.prefix(60))))
        return recalled > own
    }

    static let piecesHeard = 32

    func unechoed(_ lines: [ConversationNote.Line], said: [String],
                  recalled: Set<String>) -> [ConversationNote.Line] {
        var out = lines
        let repeatable = lines.contains { line in
            ConversationNote.echoable(line) && !said.contains(line.text)
        }
        if let store, !recalled.isEmpty, repeatable {
            let vectors = heard(store, recalled)
            let own = said.flatMap { text in ConversationNote.pieces(text) }
                .suffix(MemoryStore.piecesHeard).compactMap { text in
                    embedder?.embedPassage(text)
                }
            out = lines.filter { line in
                !ConversationNote.echoable(line)
                    || !echoes(line.text, vectors, own)
            }
        }
        return out
    }

    func keep(_ note: ConversationNote, _ given: [ConversationNote.Line],
              title: String, recalled: Set<String>,
              by model: String) -> MemorySnapshot? {
        var out: MemorySnapshot? = nil
        let id = note.id
        let barred = ConversationNote.barred(id, Set(forgotten.keys))
        let lines = barred ? []
            : unechoed(given, said: note.asked, recalled: recalled)
        written.insert(id)
        if barred {
            Diag.shared.report(.turn, "[episode] " + id + " was forgotten, "
                               + "the chat writes no note")
        } else if lines.count < given.count {
            Diag.shared.report(.turn, String(
                format: "[episode] %@ dropped %d line(s) that echo a "
                    + "recalled note", id, given.count - lines.count))
        }
        if let store, ConversationNote.informs(lines) {
            let fresh = store.concept(id) == nil
            let head = [Memories.generatedLine(model), "sources:",
                        "  - resource: " + MemoryStore.sourceMark
                            + note.conversation.uuidString]
            let wrote = try? store.write(
                id: id, type: ConversationNote.type,
                title: ConversationNote.titled(lines, or: title),
                description: ConversationNote.described(lines),
                tags: [ConversationNote.tag],
                body: ConversationNote.body(lines), status: "",
                adding: (fresh ? head : []) + [Memories.changedLine()],
                dropping: ["changed"])
            if wrote != nil {
                store.reload(id: id)
                if store.keepsTokens, let kept = store.concept(id) {
                    _ = store.noteTokens(kept)
                }
                out = snapshot()
            }
        }
        return out
    }

    func tool(_ name: String, _ args: [ToolArg], ticket: Int,
              by model: String, _ budget: ReadBudget) -> ToolReply {
        var out = ToolReply.failed("memories are not open")
        if let store {
            switch name {
            case MemoryTools.search:
                out = searchTool(store, args, ticket: ticket)
            case MemoryTools.grep:
                out = grepTool(store, args)
            case MemoryTools.read:
                out = readTool(store, args, budget)
            case MemoryTools.create, MemoryTools.update:
                out = save(store, name == MemoryTools.update, args, by: model)
            case MemoryTools.forget:
                out = retire(store, MemoryTools.arg(args, "id") ?? "")
            default:
                out = .failed("no tool named " + name)
            }
        }
        return out
    }

    static let searchLines = 8
    static let searchHits = 8
    static let searchMost = 2 * searchHits

    static func searchLimit(_ asked: String?) -> Int {
        min(max(1, Int(asked ?? "") ?? searchHits), searchMost)
    }

    private func searchTool(_ store: Store, _ args: [ToolArg],
                            ticket: Int) -> ToolReply {
        let queries = [MemoryTools.arg(args, "query") ?? ""]
            + MemoryTools.list(MemoryTools.arg(args, "also"), ";")
        let filter = Filter(area: MemoryTools.arg(args, "area") ?? "")
        let limit = MemoryStore.searchLimit(MemoryTools.arg(args, "limit"))
        var out = ToolReply.failed(MemoryTools.search + " needs a query")
        if !queries[0].isEmpty {
            if let found = search(ticket, queries, filter: filter,
                                  limit: limit) {
                let shown = found.hits.filter { hit in store.relevant(hit) }
                var text = Memories.searchText(store, found, shown)
                let terms = NoteFind.contentTerms(queries[0])
                if !terms.isEmpty {
                    text += "lines anywhere in the notes that hold the words "
                        + "of the question:\n"
                        + NoteFind.lines(terms, asked: queries[0],
                                         limit: MemoryStore.searchLines,
                                         in: store.concepts)
                }
                out = ToolReply(text: text)
            } else {
                out = .failed("the search was superseded")
            }
        }
        return out
    }

    private func grepTool(_ store: Store, _ args: [ToolArg]) -> ToolReply {
        let asked = MemoryTools.arg(args, "words") ?? ""
        let limit = min(NoteFind.lineLimit, max(1, Int(
            MemoryTools.arg(args, "limit") ?? "") ?? NoteFind.lineLimit))
        let terms = NoteFind.terms(asked)
        var out = ToolReply.failed(MemoryTools.grep
                                   + " needs one or more words")
        if !terms.isEmpty {
            out = ToolReply(text: NoteFind.lines(terms, asked: asked,
                                                 limit: limit,
                                                 in: store.concepts))
        }
        return out
    }

    private var readEnds: [String: Int] = [:]

    func beginTurn() {
        readEnds = [:]
    }

    private func resolve(_ store: Store, _ asked: String)
        -> (id: String, line: Int?) {
        var id = asked
        var glued: Int? = nil
        if store.concept(id) == nil, let colon = id.lastIndex(of: ":"),
           let n = Int(id[id.index(after: colon)...]) {
            glued = n
            id = String(id[..<colon])
        }
        if store.concept(id) == nil {
            let leaf = (id as NSString).lastPathComponent.lowercased()
            let same = store.concepts.filter { concept in
                (concept.id as NSString).lastPathComponent.lowercased()
                    == leaf
            }
            if same.count == 1 { id = same[0].id }
        }
        return (id, glued)
    }

    private func readTool(_ store: Store, _ args: [ToolArg],
                          _ budget: ReadBudget) -> ToolReply {
        let found = resolve(store, MemoryTools.arg(args, "id") ?? "")
        var out = ToolReply.failed("no such note: " + found.id
                                   + "; ids are exactly as "
                                   + MemoryTools.grep + " and "
                                   + MemoryTools.search + " print them")
        if let concept = store.concept(found.id) {
            let count = Int(MemoryTools.arg(args, "lines") ?? "")
                ?? NoteFind.readLines
            let about = MemoryTools.arg(args, "about") ?? ""
            var start = found.line
                ?? Int(MemoryTools.arg(args, "line") ?? "") ?? 1
            if !about.isEmpty, found.line == nil,
               MemoryTools.arg(args, "line") == nil {
                let span = store.window(concept, about: about, limit: 1)
                start = NoteFind.lineOf(concept, byteOffset: span.from)
            }
            let key = concept.id + "#" + about + "#" + String(start)
            if let last = readEnds[key] { start = last + 1 }
            let read = NoteFind.read(
                concept, from: start, count: count,
                limit: max(ReadBudget.leastRead,
                           min(budget.articleChars, budget.room)),
                more: MemoryTools.read)
            budget.charge(read.text.count)
            readEnds[key] = read.end
            out = ToolReply(text: read.text, seen: [concept.id])
        }
        return out
    }

    static let pageType = "Page"
    static let pictureType = "Picture"
    static let documentType = "Document"
    static let sourced: Set<String> = [pageType, pictureType, documentType]
    static let fetchedKey = "fetched:"
    static let freshDays = 7.0
    static let descriptionLimit = 200

    static func fetchedAt(_ concept: Concept) -> Date? {
        var out: Date? = nil
        for line in concept.extraFrontmatter
        where line.hasPrefix(MemoryStore.fetchedKey) {
            out = Store.iso.date(from: String(line.dropFirst(
                MemoryStore.fetchedKey.count))
                .trimmingCharacters(in: .whitespaces))
        }
        return out
    }

    func page(_ id: String, limit: Int) -> String? {
        var out: String? = nil
        if let store, let concept = store.concept(id),
           !MemoryTools.pageFailed(concept.body),
           let at = MemoryStore.fetchedAt(concept),
           Flags.now().timeIntervalSince(at)
               < MemoryStore.freshDays * 86400 {
            let day = MemoryStore.localDay(at)
            out = "From the user's notes, fetched on \(day) (note \(id)):"
                + "\n" + Tools.deliverText(concept.body, limit, 0) + "\n"
        }
        return out
    }

    static func pictureId(_ name: String, _ stamp: String) -> String {
        "pictures/" + NoteFind.slug(name) + "-" + stamp
    }

    static func resource(_ concept: Concept) -> String? {
        concept.type != pageType ? nil : concept.extraFrontmatter
            .first { line in line.contains("- resource: ") }?
            .trimmingCharacters(in: .whitespaces)
    }

    static func outdated(_ concepts: [Concept], now: Date) -> [String] {
        let pages = concepts.filter { c in resource(c) != nil }
        let newest = Dictionary(grouping: pages) { c in resource(c) ?? "" }
            .mapValues { same in
                same.compactMap { c in fetchedAt(c) }.max() ?? .distantPast
            }
        return pages.filter { page in
            let at = fetchedAt(page) ?? .distantPast
            return now.timeIntervalSince(at) >= freshDays * 86400
                && at < newest[resource(page) ?? ""] ?? .distantPast
        }.map { page in page.id }
    }

    private func retireOldPages(_ store: Store) {
        for id in MemoryStore.outdated(store.concepts, now: Flags.now()) {
            _ = trash(id)
        }
    }

    static let stamps = ["fetched", "sources"]

    private func stamped(_ source: String) -> [String] {
        [MemoryStore.fetchedKey + " " + Store.iso.string(from: Flags.now()),
         "sources:", "  - resource: " + source]
    }

    func keepPage(_ note: ToolNote) -> MemorySnapshot? {
        var out: MemorySnapshot? = nil
        if let store {
            let lines = note.body.components(separatedBy: "\n")
            let wrote = try? store.write(
                id: note.id, type: MemoryStore.pageType, title: note.title,
                description: NoteFind.cut(
                    lines.dropFirst().joined(separator: "\n"),
                    limit: MemoryStore.descriptionLimit),
                tags: ["pages"], body: note.body,
                adding: stamped(note.source), dropping: MemoryStore.stamps)
            if wrote != nil {
                store.reload(id: note.id)
                retireOldPages(store)
                out = snapshot()
                Diag.shared.report(.turn, "[notes] kept page " + note.id)
            }
        }
        return out
    }

    func keepPicture(names: [String], stamp: String, caption: String,
                     answer: String) -> MemorySnapshot? {
        var out: MemorySnapshot? = nil
        if let store, !caption.isEmpty, let first = names.first {
            let id = MemoryStore.pictureId(first, stamp)
            let body = "Picture " + names.joined(separator: ", ") + "\n\n"
                + caption + "\n\nWhat was said about it:\n" + answer
            let wrote = try? store.write(
                id: id, type: MemoryStore.pictureType, title: first,
                description: NoteFind.cut(
                    caption, limit: MemoryStore.descriptionLimit),
                tags: ["pictures"], body: body,
                adding: stamped("picture:" + first),
                dropping: MemoryStore.stamps)
            if wrote != nil {
                store.reload(id: id)
                out = snapshot()
                Diag.shared.report(.turn, "[notes] kept picture " + id)
            }
        }
        return out
    }

    func importMarkdown(from dir: String) -> (count: Int,
                                               snapshot: MemorySnapshot?) {
        let fm = FileManager.default
        let names = ((try? fm.contentsOfDirectory(atPath: dir)) ?? [])
            .filter { name in name.hasSuffix(".md") }.sorted()
        var count = 0
        for name in names {
            let path = dir + "/" + name
            if let text = try? String(contentsOfFile: path, encoding: .utf8),
               keepDocument(name: String(name.dropLast(3)),
                            text: NoteFind.shaped(text)) != nil {
                count += 1
            }
        }
        return (count, count > 0 ? snapshot() : nil)
    }

    func keepDocument(name: String, text: String) -> MemorySnapshot? {
        var out: MemorySnapshot? = nil
        if let store, !text.isEmpty {
            let id = "docs/" + NoteFind.slug(name)
            var lines = text.components(separatedBy: "\n")
            if lines.first?.trimmingCharacters(in: .whitespaces) == "---",
               let end = lines.dropFirst().firstIndex(where: { line in
                   line.trimmingCharacters(in: .whitespaces) == "---"
               }) {
                lines = Array(lines[(end + 1)...])
            }
            let first = lines.first { line in
                let t = line.trimmingCharacters(in: .whitespaces)
                return !t.isEmpty && !t.hasPrefix("#") && !t.hasPrefix("<!--")
                    && !t.hasPrefix(">") && !t.hasPrefix("*")
                    && !t.hasPrefix("|")
            } ?? ""
            let wrote = try? store.write(
                id: id, type: MemoryStore.documentType, title: name,
                description: NoteFind.cut(
                    first, limit: MemoryStore.descriptionLimit),
                tags: ["docs"], body: text,
                adding: stamped("document:" + name),
                dropping: MemoryStore.stamps)
            if wrote != nil {
                store.reload(id: id)
                out = snapshot()
                Diag.shared.report(.turn, "[notes] kept document " + id
                    + " (\(text.utf8.count) bytes)")
            }
        }
        return out
    }

    private func save(_ store: Store, _ existing: Bool, _ args: [ToolArg],
                      by model: String) -> ToolReply {
        let id = MemoryTools.arg(args, "id") ?? ""
        let found = store.concept(id) != nil
        var out = ToolReply(text: "")
        if !MemoryTools.validId(id) {
            out = .failed("the id needs an area word, a slash and a short "
                + "dashed name. If the user did not ask you to remember "
                + "this, do not save it: answer the user instead.")
        } else if found && !existing {
            out.text = id + " already exists; use " + MemoryTools.update
                + " to replace it"
        } else if !found && existing {
            out.text = "no such note: " + id + "; use " + MemoryTools.create
                + " to add it"
        } else {
            let type = MemoryTools.arg(args, "type") ?? "Note"
            let title = MemoryTools.arg(args, "title") ?? id
            let description = MemoryTools.arg(args, "description") ?? ""
            let tags = MemoryTools.list(MemoryTools.arg(args, "tags"), ",")
            let same = found ? nil : store.duplicate(
                title: title, description: description, tags: tags,
                type: type)
            if let same {
                out.text = id + " restates " + same.id + " ("
                    + (store.concept(same.id)?.title ?? "") + "); "
                    + MemoryTools.read + " it, and " + MemoryTools.update
                    + " it only if this adds something new\n"
            } else {
                do {
                    _ = try store.write(
                        id: id, type: type, title: title,
                        description: description, tags: tags,
                        body: MemoryTools.arg(args, "body") ?? "", status: "",
                        adding: [Memories.generatedLine(model),
                                 Memories.changedLine()]
                            + Memories.createdLines(store.concept(id)),
                        dropping: found ? ["generated", "verified", "changed"]
                                        : [])
                    store.reload(id: id)
                    out = ToolReply(
                        text: StoreText.saved(store, id: id, existed: found),
                        seen: [id],
                        noted: Memories.Remembered(id: id, title: title),
                        snapshot: snapshot())
                } catch {
                    out = .failed("write failed: \(error)")
                }
            }
        }
        return out
    }

    private func retire(_ store: Store, _ id: String) -> ToolReply {
        var out = ToolReply(text: "")
        do {
            let referrers = try store.deprecate(id: id)
            store.reload(id: id)
            out = ToolReply(text: StoreText.retired(store, id: id,
                                                    referrers: referrers),
                            snapshot: snapshot())
        } catch {
            out.text = "\(error)"
        }
        return out
    }
}
