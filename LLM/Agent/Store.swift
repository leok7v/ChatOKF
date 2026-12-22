import Accelerate
import Foundation

package protocol Embedder: AnyObject {
    var dim: Int { get }
    var name: String { get }
    var queryPrefix: String { get }
    var passagePrefix: String { get }
    var relevanceFloor: Float { get }
    var reranks: Bool { get }
    var duplicateAt: Float { get }
    var mergeAt: Float { get }
    var relateAt: Float { get }
    var clusterAt: Float { get }
    func embed(_ text: String) -> [Float]
    func states(_ text: String) -> [Float]
    func pooled(_ states: [Float]) -> [Float]
    func tokens(_ text: String) -> [Int32]
}

package extension Embedder {
    func embedQuery(_ text: String) -> [Float] {
        embed(queryPrefix + text)
    }

    func embedPassage(_ text: String) -> [Float] {
        embed(passagePrefix + text)
    }
}

package enum Trust: String, Sendable {
    case unverified
    case unconfirmed
    case machine
    case human
}

public struct Concept: Sendable {
    public var id: String
    package var path: URL
    package var type: String
    public var title: String
    public var description: String
    package var tags: [String]
    package var status: String
    package var staleAfter: Date?
    package var generatedBy: String
    package var verifiers: [String]
    package var generatedAt: Date? = nil
    package var extraFrontmatter: [String]
    package var body: String
    package var links: [String]
    package var backlinks: [String] = []
    package var hash: UInt64
    package var vector: [Float] = []
    package var bodyVector: [Float] = []
    package var paragraphVectors: [[Float]] = []

    package var trust: Trust {
        var result = Trust.unverified
        if !verifiers.isEmpty {
            result = .machine
            for actor in verifiers where actor.hasPrefix("human:") {
                result = .human
            }
        } else if !generatedBy.isEmpty
                    && !generatedBy.hasPrefix("human:") {
            result = .unconfirmed
        }
        return result
    }

    package var passage: String {
        Concept.passage(title: title, description: description, tags: tags,
                        type: type)
    }

    package static func passage(title: String, description: String,
                               tags: [String], type: String) -> String {
        var out = title
        if !description.isEmpty { out += ". " + description }
        if !tags.isEmpty {
            out += " [" + tags.joined(separator: ", ") + "]"
        }
        if !type.isEmpty { out += " (" + type + ")" }
        return out
    }

    package var bodyPassage: String { String(body.prefix(2000)) }

    package var isDeprecated: Bool { status == "deprecated" }

    package var isStale: Bool {
        var result = false
        if let deadline = staleAfter { result = Date() >= deadline }
        return result
    }
}

package struct Hit: Sendable {
    package let concept: Concept
    package let score: Float
    package let relevance: Float
    package let terms: [String]
}

package struct RemovedLink: Sendable {
    package let referrer: String
    package let markup: String
    package let label: String

    package init(referrer: String, markup: String, label: String) {
        self.referrer = referrer
        self.markup = markup
        self.label = label
    }
}

package struct WriteReport {
    package let url: URL
    package let candidates: [String]
    package let strayArea: String
}

package struct Paragraph {
    package let from: Int
    package let to: Int
    package let text: String
}

package struct Filter: Sendable {
    package var type: String = ""
    package var tags: [String] = []
    package var area: String = ""
    package var deprecated: Bool = false
    package var without: [String] = []

    package init(type: String = "", tags: [String] = [], area: String = "",
                deprecated: Bool = false, without: [String] = []) {
        self.type = type
        self.tags = tags
        self.area = area
        self.deprecated = deprecated
        self.without = without
    }

    package var isEmpty: Bool {
        type.isEmpty && tags.isEmpty && area.isEmpty && without.isEmpty
    }

    package func admits(_ concept: Concept) -> Bool {
        let live = deprecated || !concept.isDeprecated
        let typed = !without.contains(concept.type) && (type.isEmpty
            || concept.type.lowercased() == type.lowercased())
        let placed = area.isEmpty || concept.id.hasPrefix(area + "/")
        var tagged = true
        for tag in tags where !concept.tags.contains(tag) {
            tagged = false
        }
        return live && typed && placed && tagged
    }
}

package struct SearchResult: Sendable {
    package let hits: [Hit]
    package let embedSeconds: Double
    package let scanSeconds: Double
    package let literalSeconds: Double
    package let standout: Float
}

struct Parsed {
    var fields: [String: String] = [:]
    var lists: [String: [String]] = [:]
    var unknown: [String] = []
    var body: String = ""
}

enum Frontmatter {

    static let known: Set<String> = ["type", "title", "description",
                                     "tags", "status", "stale_after"]

    static func unquote(_ text: String) -> String {
        var out = text
        let quoted = out.count >= 2
            && ((out.hasPrefix("\"") && out.hasSuffix("\""))
                || (out.hasPrefix("'") && out.hasSuffix("'")))
        if quoted { out = String(out.dropFirst().dropLast()) }
        return out
    }

    static let escapes: [(plain: Unicode.Scalar, letter: Unicode.Scalar)] = [
        ("\\", "\\"), ("\"", "\""), ("\n", "n"), ("\r", "r"), ("\t", "t"),
    ]

    static func written(_ value: String) -> String {
        let flat = value.split(separator: " ").joined(separator: " ")
        let opens = value.first.map { c in "\"'[".contains(c) } ?? false
        let plain = flat == value && !opens && !value.contains { c in
            c.isNewline || c == "\t"
        }
        var out = String.UnicodeScalarView()
        for scalar in value.unicodeScalars {
            let escape = escapes.first { known in known.plain == scalar }
            if let escape {
                out.append("\\")
                out.append(escape.letter)
            } else {
                out.append(scalar)
            }
        }
        return plain ? value : "\"" + String(out) + "\""
    }

    static func read(_ raw: String) -> String {
        var out = String.UnicodeScalarView()
        var escaped = false
        for scalar in raw.unicodeScalars.dropFirst().dropLast() {
            let escape = escapes.first { known in known.letter == scalar }
            if escaped {
                if escape == nil { out.append("\\") }
                out.append(escape?.plain ?? scalar)
                escaped = false
            } else if scalar == "\\" {
                escaped = true
            } else {
                out.append(scalar)
            }
        }
        if escaped { out.append("\\") }
        let quoted = raw.unicodeScalars.count >= 2 && raw.hasPrefix("\"")
            && raw.hasSuffix("\"")
        return quoted ? String(out) : unquote(raw)
    }

    private static func values(_ text: String, of key: String) -> [String] {
        var out: [String] = []
        var rest = Substring(text)
        while let found = rest.range(of: key + ":") {
            let head = rest[rest.startIndex..<found.lowerBound].last
            let standalone = head == nil || !(head!.isLetter
                || head! == "-" || head! == "_")
            let after = rest[found.upperBound...]
            let actor = unquote(String(after.prefix { character in
                character != "," && character != "}"
            }).trimmingCharacters(in: .whitespaces))
            if standalone && !actor.isEmpty { out.append(actor) }
            rest = after
        }
        return out
    }

    private static func fields(_ lines: [String], under key: String,
                               of field: String) -> [String] {
        var out: [String] = []
        var inside = false
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let indented = line.hasPrefix(" ") || line.hasPrefix("\t")
            if !indented { inside = trimmed.hasPrefix(key + ":") }
            if inside { out += values(trimmed, of: field) }
        }
        return out
    }

    static func actors(_ lines: [String], under key: String) -> [String] {
        fields(lines, under: key, of: "by")
    }

    static func stamps(_ lines: [String], under key: String) -> [Date] {
        fields(lines, under: key, of: "at").compactMap { text in
            Store.iso.date(from: text)
        }
    }

    static func dropping(_ lines: [String], keys: [String]) -> [String] {
        var out: [String] = []
        var inside = false
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let indented = line.hasPrefix(" ") || line.hasPrefix("\t")
            if !indented {
                inside = keys.contains { key in trimmed.hasPrefix(key + ":") }
            }
            if !inside { out.append(line) }
        }
        return out
    }

    private static func closingIndex(_ lines: [String]) -> Int {
        var found = -1
        if lines.first?.trimmingCharacters(in: .whitespaces) == "---" {
            var i = 1
            while i < lines.count && found < 0 {
                if lines[i].hasPrefix("---"), lines[i].trimmingCharacters(
                    in: .whitespaces) == "---" {
                    found = i
                }
                i += 1
            }
        }
        return found
    }

    private static func splitList(_ text: String) -> [String] {
        let inner = String(text.dropFirst().dropLast())
        return inner.components(separatedBy: ",")
            .map { item in
                read(item.trimmingCharacters(in: .whitespaces))
            }
            .filter { item in !item.isEmpty }
    }

    private static func absorb(_ line: String, _ key: inout String,
                               _ out: inout Parsed) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        let indented = line.hasPrefix(" ") || line.hasPrefix("\t")
        let listItem = indented && trimmed.hasPrefix("- ")
            && out.fields[key] == nil
        let colon = trimmed.firstIndex(of: ":")
        if listItem && !key.isEmpty {
            let item = String(trimmed.dropFirst(2))
                .trimmingCharacters(in: .whitespaces)
            if known.contains(key) {
                out.lists[key, default: []].append(read(item))
            } else {
                out.unknown.append(line)
            }
        } else if indented && !key.isEmpty {
            if known.contains(key) {
                let prior = out.fields[key] ?? ""
                out.fields[key] = prior.isEmpty
                    ? trimmed : prior + " " + trimmed
            } else {
                out.unknown.append(line)
            }
        } else if let colon = colon {
            key = String(trimmed[trimmed.startIndex..<colon])
                .trimmingCharacters(in: .whitespaces)
            let rest = String(trimmed[trimmed.index(after: colon)...])
                .trimmingCharacters(in: .whitespaces)
            if !known.contains(key) {
                out.unknown.append(line)
            } else if rest.hasPrefix("[") && rest.hasSuffix("]") {
                out.lists[key] = splitList(rest)
            } else if !rest.isEmpty {
                out.fields[key] = read(rest)
            }
        } else {
            out.unknown.append(line)
        }
    }

    static func parse(_ text: String) -> Parsed {
        var out = Parsed()
        let lines = text.components(separatedBy: "\n")
        let end = closingIndex(lines)
        if end < 0 {
            out.body = text
        } else {
            var key = ""
            for i in 1..<end {
                if !lines[i].trimmingCharacters(in: .whitespaces).isEmpty {
                    absorb(lines[i], &key, &out)
                }
            }
            out.body = lines[(end + 1)...].joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return out
    }

    private static func wrap(_ key: String, _ value: String) -> String {
        let limit = 72
        let safe = written(value)
        var out = key + ":" + (safe == value ? "" : " " + safe)
        var column = out.count
        let words = safe == value ? value.split(separator: " ") : []
        for (at, word) in words.enumerated() {
            if column + 1 + word.count > limit && at > 0 {
                out += "\n  " + word
                column = 2 + word.count
            } else {
                out += " " + word
                column += 1 + word.count
            }
        }
        return out + "\n"
    }

    static func emit(_ concept: Concept) -> String {
        var out = "---\ntype: " + written(concept.type) + "\n"
        if !concept.title.isEmpty {
            out += wrap("title", concept.title)
        }
        if !concept.description.isEmpty {
            out += wrap("description", concept.description)
        }
        if !concept.tags.isEmpty {
            out += "tags: [" + concept.tags.map { tag in written(tag) }
                .joined(separator: ", ") + "]\n"
        }
        if !concept.status.isEmpty {
            out += "status: " + written(concept.status) + "\n"
        }
        if let deadline = concept.staleAfter {
            out += "stale_after: " + Store.iso.string(from: deadline) + "\n"
        }
        for line in concept.extraFrontmatter { out += line + "\n" }
        out += "---\n\n" + concept.body + "\n"
        return out
    }
}

package final class Store {

    nonisolated(unsafe) package static let iso: ISO8601DateFormatter = {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        return formatter
    }()

    static let linkPattern = try! NSRegularExpression(
        pattern: "\\[[^\\]]*\\]\\(([^)\\s]+\\.md)\\)", options: [])

    static let reserved: Set<String> = ["index", "log"]

    package let root: URL
    private let embedder: Embedder
    private let sidecar: URL
    package private(set) var concepts: [Concept] = []
    package private(set) var byId: [String: Int] = [:]
    package private(set) var embeddedCount = 0
    package private(set) var encodedCount = 0
    package private(set) var loadSeconds = 0.0
    private var anyPostings: [String: [Int]] = [:]
    private var headPostings: [String: Set<Int>] = [:]

    package static let sidecarPrefix = ".okf-vectors-"

    package static func sidecarName(for embedder: String) -> String {
        Store.sidecarPrefix + embedder + ".bin"
    }

    package static func paragraphSidecarName(for embedder: String) -> String {
        Store.sidecarPrefix + embedder + "-paragraphs.bin"
    }

    private let paragraphSidecar: URL

    package init(root: URL, embedder: Embedder) {
        self.root = root
        self.embedder = embedder
        sidecar = root.appendingPathComponent(
            Store.sidecarName(for: embedder.name))
        paragraphSidecar = root.appendingPathComponent(
            Store.paragraphSidecarName(for: embedder.name))
    }

    package func concept(_ id: String) -> Concept? {
        var result: Concept? = nil
        if let index = byId[id] { result = concepts[index] }
        return result
    }

    private func isConcept(_ id: String) -> Bool {
        let leaf = (id as NSString).lastPathComponent
        return !Store.reserved.contains(leaf)
    }

    private func conceptId(_ url: URL) -> String {
        let base = root.resolvingSymlinksInPath().path
        var path = url.resolvingSymlinksInPath().path
        if path.hasPrefix(base) {
            path = String(path.dropFirst(base.count))
        }
        while path.hasPrefix("/") { path = String(path.dropFirst()) }
        if path.hasSuffix(".md") { path = String(path.dropLast(3)) }
        return path
    }

    private func markdownFiles() -> [URL] {
        var out: [URL] = []
        let manager = FileManager.default
        let walker = manager.enumerator(
            at: root, includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles])
        if let walker = walker {
            for case let url as URL in walker {
                if url.pathExtension == "md" { out.append(url) }
            }
        }
        return out.sorted { left, right in left.path < right.path }
    }

    static func resolve(_ target: String, from id: String) -> String {
        var out = String(target.dropLast(3))
        let directory = (id as NSString).deletingLastPathComponent
        if out.hasPrefix("/") {
            out = String(out.dropFirst())
        } else if out.hasPrefix("./") || !out.contains("/") {
            let leaf = out.hasPrefix("./") ? String(out.dropFirst(2)) : out
            out = directory.isEmpty ? leaf : directory + "/" + leaf
        }
        return out
    }

    static func parseLinks(_ body: String, from id: String) -> [String] {
        let range = NSRange(body.startIndex..<body.endIndex, in: body)
        let matches = linkPattern.matches(in: body, options: [],
                                          range: range)
        var out: [String] = []
        var seen = Set<String>()
        for match in matches {
            if let span = Range(match.range(at: 1), in: body) {
                let target = resolve(String(body[span]), from: id)
                if !seen.contains(target) {
                    seen.insert(target)
                    out.append(target)
                }
            }
        }
        return out
    }

    private func parse(_ text: String, id: String, path: URL,
                       hash: UInt64) -> Concept {
        let parsed = Frontmatter.parse(text)
        var stale: Date? = nil
        if let raw = parsed.fields["stale_after"] {
            stale = Store.iso.date(from: raw)
        }
        return Concept(
            id: id, path: path,
            type: parsed.fields["type"] ?? "Concept",
            title: parsed.fields["title"] ?? id,
            description: parsed.fields["description"] ?? "",
            tags: parsed.lists["tags"] ?? [],
            status: parsed.fields["status"] ?? "",
            staleAfter: stale,
            generatedBy: Frontmatter.actors(parsed.unknown,
                                            under: "generated").first ?? "",
            verifiers: Frontmatter.actors(parsed.unknown,
                                          under: "verified"),
            generatedAt: Frontmatter.stamps(parsed.unknown,
                                            under: "generated").first,
            extraFrontmatter: parsed.unknown,
            body: parsed.body,
            links: Store.parseLinks(parsed.body, from: id),
            hash: hash)
    }

    private func embedded(_ concept: Concept,
                          _ cache: [String: CacheEntry],
                          _ parts: [String: ParagraphEntry]) -> Concept {
        var out = concept
        var fresh = false
        let hit = cache[concept.id]
        if let hit = hit, hit.hash == concept.hash,
           hit.vectors.count == embedder.dim * 2 {
            out.vector = Array(hit.vectors[0..<embedder.dim])
            out.bodyVector = Array(hit.vectors[embedder.dim...])
        } else {
            out.vector = passageVectors[concept.passage]
                ?? embedder.embedPassage(concept.passage)
            out.bodyVector = concept.body.isEmpty
                ? out.vector : embedder.embedPassage(concept.bodyPassage)
            fresh = true
        }
        if let kept = parts[concept.id], kept.hash == concept.hash {
            out.paragraphVectors = kept.vectors
        } else {
            out.paragraphVectors = Store.scoredParagraphs(concept.body)
                .map { text in embedder.embedPassage(text) }
            fresh = true
        }
        if fresh { embeddedCount += 1 }
        return out
    }

    static let paragraphsScored = 16
    static let paragraphMinBytes = 80

    static func scoredParagraphs(_ body: String) -> [String] {
        let parts = Store.paragraphs(body)
        var out: [String] = []
        if parts.count > 1 {
            out = Array(parts.filter { part in
                part.to - part.from >= Store.paragraphMinBytes
            }.prefix(Store.paragraphsScored).map { part in part.text })
        }
        return out
    }

    static let passagesKept = 8

    private var passageVectors: [String: [Float]] = [:]

    private func passageVector(_ passage: String) -> [Float] {
        var out = passageVectors[passage]
        if out == nil {
            if passageVectors.count >= Store.passagesKept {
                passageVectors = [:]
            }
            let fresh = embedder.embedPassage(passage)
            passageVectors[passage] = fresh
            out = fresh
        }
        return out ?? []
    }

    private func deriveBacklinks() {
        for i in concepts.indices { concepts[i].backlinks = [] }
        for i in concepts.indices {
            for target in concepts[i].links {
                if let j = byId[target], j != i {
                    concepts[j].backlinks.append(concepts[i].id)
                }
            }
        }
        for i in concepts.indices {
            concepts[i].backlinks = Array(Set(concepts[i].backlinks))
                .sorted()
        }
    }

    package func load() {
        let started = Date()
        let cache = readCache()
        let parts = readParagraphCache()
        concepts = []
        byId = [:]
        embeddedCount = 0
        for url in markdownFiles() {
            let data = try? Data(contentsOf: url)
            let id = conceptId(url)
            if let data = data, isConcept(id) {
                let text = String(decoding: data, as: UTF8.self)
                let parsed = parse(text, id: id, path: url,
                                   hash: fnv1a(data))
                byId[id] = concepts.count
                concepts.append(embedded(parsed, cache, parts))
            }
        }
        deriveBacklinks()
        buildPostings()
        writeCache()
        writeParagraphCache()
        loadSeconds = Date().timeIntervalSince(started)
    }

    package func reload(id: String) {
        let started = Date()
        let url = root.appendingPathComponent(id + ".md")
        let data = try? Data(contentsOf: url)
        var kept: [String: CacheEntry] = [:]
        var keptParts: [String: ParagraphEntry] = [:]
        embeddedCount = 0
        if let index = byId[id] {
            let old = concepts[index]
            kept[id] = CacheEntry(hash: old.hash,
                                  vectors: old.vector + old.bodyVector)
            keptParts[id] = ParagraphEntry(hash: old.hash,
                                           vectors: old.paragraphVectors)
            drop(old.hash)
            unpost(index)
            concepts.remove(at: index)
        }
        if let data, isConcept(id) {
            let text = String(decoding: data, as: UTF8.self)
            let fresh = embedded(parse(text, id: id, path: url,
                                       hash: fnv1a(data)), kept, keptParts)
            let at = concepts.firstIndex { concept in
                concept.id + ".md" > id + ".md"
            } ?? concepts.count
            concepts.insert(fresh, at: at)
            post(at)
        }
        byId = [:]
        for (index, concept) in concepts.enumerated() {
            byId[concept.id] = index
        }
        deriveBacklinks()
        if embeddedCount > 0 {
            writeCache()
            writeParagraphCache()
        }
        loadSeconds = Date().timeIntervalSince(started)
    }

    static let distinctiveAt = 3

    static let literalFloor = 2

    static let stopWords: Set<String> = [
        "the", "and", "for", "with", "that", "this", "from", "what",
        "when", "where", "which", "who", "how", "why", "into", "than",
        "then", "they", "them", "their", "there", "here", "have", "has",
        "had", "was", "were", "been", "being", "are", "not", "but",
        "all", "any", "some", "such", "only", "very", "just", "also",
        "can", "could", "should", "would", "will", "does", "did", "out",
        "over", "under", "about", "one", "two", "you", "your", "our",
        "his", "her", "its", "get", "got", "use", "used", "make", "made",
        "like", "does", "doing", "each", "own", "off", "per", "via"]

    static func words(_ text: String) -> [String] {
        var out: [String] = []
        var current = ""
        for character in text.lowercased() {
            if character.isLetter || character.isNumber {
                current.append(character)
            } else {
                if current.count >= 3 { out.append(current) }
                current = ""
            }
        }
        if current.count >= 3 { out.append(current) }
        return out
    }

    private static func words(of concept: Concept)
        -> (head: Set<String>, all: Set<String>) {
        let head = Set(Store.words(concept.title + " "
            + concept.description + " "
            + concept.tags.joined(separator: " ")))
        return (head, head.union(Store.words(concept.body)))
    }

    private func buildPostings() {
        anyPostings = [:]
        headPostings = [:]
        for (index, concept) in concepts.enumerated() {
            let words = Store.words(of: concept)
            for word in words.head {
                headPostings[word, default: []].insert(index)
            }
            for word in words.all {
                anyPostings[word, default: []].append(index)
            }
        }
    }

    private func shiftPostings(from index: Int, by delta: Int) {
        for (word, holders) in anyPostings {
            anyPostings[word] = holders.map { held in
                held >= index ? held + delta : held
            }
        }
        for (word, holders) in headPostings {
            headPostings[word] = Set(holders.map { held in
                held >= index ? held + delta : held
            })
        }
    }

    private func post(_ index: Int) {
        shiftPostings(from: index, by: 1)
        let words = Store.words(of: concepts[index])
        for word in words.head {
            headPostings[word, default: []].insert(index)
        }
        for word in words.all {
            var holders = anyPostings[word] ?? []
            let at = holders.firstIndex { held in held > index }
                ?? holders.count
            holders.insert(index, at: at)
            anyPostings[word] = holders
        }
    }

    private func unpost(_ index: Int) {
        let words = Store.words(of: concepts[index])
        for word in words.head {
            headPostings[word]?.remove(index)
            if headPostings[word]?.isEmpty == true { headPostings[word] = nil }
        }
        for word in words.all {
            anyPostings[word]?.removeAll { held in held == index }
            if anyPostings[word]?.isEmpty == true { anyPostings[word] = nil }
        }
        shiftPostings(from: index + 1, by: -1)
    }

    package func literalRanking(_ query: String)
        -> [(index: Int, weight: Int, terms: [String])] {
        var weights: [Int: Int] = [:]
        var matched: [Int: [String]] = [:]
        for word in Set(Store.words(query)) {
            let holders = anyPostings[word] ?? []
            let rare = !holders.isEmpty
                && holders.count <= Store.distinctiveAt
                && !Store.stopWords.contains(word)
            if rare {
                for index in holders {
                    let inHead = headPostings[word]?.contains(index) == true
                    weights[index, default: 0] += inHead ? 3 : 1
                    matched[index, default: []].append(word)
                }
            }
        }
        let ranked = weights.filter { entry in
            entry.value >= Store.literalFloor
        }.sorted { left, right in
            left.value != right.value
                ? left.value > right.value : left.key < right.key
        }
        return ranked.map { entry in
            (entry.key, entry.value, (matched[entry.key] ?? []).sorted())
        }
    }

    static let fusionK: Float = 10

    private static func fuse(_ rankings: [[Int]]) -> [Int: Float] {
        var out: [Int: Float] = [:]
        for ranking in rankings {
            for (rank, index) in ranking.enumerated() {
                out[index, default: 0] += 1 / (fusionK + Float(rank))
            }
        }
        return out
    }

    private func denseRanking(_ vector: [Float], _ retired: Bool)
        -> [(index: Int, score: Float)] {
        var scored: [(index: Int, score: Float)] = []
        scored.reserveCapacity(concepts.count)
        let width = embedder.dim
        vector.withUnsafeBufferPointer { query in
            let base = query.baseAddress!
            for i in concepts.indices
                where retired || !concepts[i].isDeprecated {
                let abstract = Store.dot(base, concepts[i].vector, width)
                let body = Store.dot(base, concepts[i].bodyVector, width)
                var parts: Float = -1
                for part in concepts[i].paragraphVectors {
                    parts = max(parts, Store.dot(base, part, width))
                }
                scored.append((i, max(abstract, body * Store.bodyDiscount,
                                      parts * Store.paragraphDiscount)))
            }
        }
        scored.sort { left, right in
            (-left.score, left.index) < (-right.score, right.index)
        }
        return scored
    }

    package func search(_ queries: [String], filter: Filter,
                       limit: Int) -> SearchResult {
        let started = Date()
        var rankings: [[Int]] = []
        var best: [Int: Float] = [:]
        var standout: Float = 0
        var asked: [[Float]] = []
        for query in queries {
            let states = embedder.states(embedder.queryPrefix + query)
            asked.append(unitTokens(states, after: embedder.queryPrefix,
                                    of: query))
            let dense = denseRanking(embedder.pooled(states), filter.deprecated)
            rankings.append(dense.map { entry in entry.index })
            for entry in dense where entry.score > best[entry.index] ?? -1 {
                best[entry.index] = entry.score
            }
            standout = max(standout, Store.standout(
                dense.map { entry in entry.score }))
        }
        let embedded = Date()
        var terms: [Int: Set<String>] = [:]
        for query in queries {
            let literal = literalRanking(query).filter { entry in
                filter.deprecated || !concepts[entry.index].isDeprecated
            }
            rankings.append(literal.map { entry in entry.index })
            for entry in literal {
                terms[entry.index, default: []].formUnion(entry.terms)
            }
        }
        let done = Date()
        let fused = Store.fuse(rankings)
        let order = fused.sorted { left, right in
            left.value != right.value
                ? left.value > right.value : left.key < right.key
        }
        let admitted = order.filter { entry in
            filter.admits(concepts[entry.key])
        }
        let hits = rerank(asked, admitted.prefix(limit).map { entry in
            Hit(concept: concepts[entry.key],
                score: best[entry.key] ?? 0, relevance: 0,
                terms: (terms[entry.key] ?? []).sorted())
        })
        return SearchResult(
            hits: hits,
            embedSeconds: embedded.timeIntervalSince(started),
            scanSeconds: done.timeIntervalSince(embedded),
            literalSeconds: Date().timeIntervalSince(done),
            standout: standout)
    }

    static let bodyDiscount: Float = 0.95
    static let paragraphDiscount: Float = 0.85
    static let relevanceChars = 600

    private func tokenStates(_ prefix: String, _ text: String) -> [Float] {
        unitTokens(embedder.states(prefix + text), after: prefix, of: text)
    }

    private func leadCount(_ prefix: String, _ text: String) -> Int {
        let lead = embedder.tokens(prefix).dropLast()
        let whole = embedder.tokens(prefix + text)
        var skip = 0
        while skip < lead.count && skip < whole.count
              && lead[skip] == whole[skip] {
            skip += 1
        }
        return skip
    }

    private func unitTokens(_ states: [Float], after prefix: String,
                            of text: String) -> [Float] {
        let width = embedder.dim
        let skip = leadCount(prefix, text)
        let kept = max(0, states.count / width - skip - 1)
        var out = Array(states[(skip * width)..<((skip + kept) * width)])
        for t in 0..<kept {
            var square: Float = 0
            for d in 0..<width {
                square += out[t * width + d] * out[t * width + d]
            }
            let inverse = square > 0 ? 1 / square.squareRoot() : 0
            for d in 0..<width { out[t * width + d] *= inverse }
        }
        return out
    }

    package func maxSim(_ query: [Float], _ document: [Float]) -> Float {
        let width = embedder.dim
        let asked = query.count / width
        let given = document.count / width
        var grid = [Float](repeating: 0, count: max(asked * given, 1))
        var total: Float = 0
        if asked > 0 && given > 0 {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        __LAPACK_int(asked), __LAPACK_int(given),
                        __LAPACK_int(width), 1, query, __LAPACK_int(width),
                        document, __LAPACK_int(width), 0, &grid,
                        __LAPACK_int(given))
            grid.withUnsafeBufferPointer { all in
                for row in 0..<asked {
                    var best: Float = 0
                    vDSP_maxv(all.baseAddress! + row * given, 1, &best,
                              vDSP_Length(given))
                    total += best
                }
            }
        }
        return asked > 0 && given > 0 ? total / Float(asked) : 0
    }

    private struct Held {
        let states: [Float]
        var used: Int
    }

    static let stateShare = 64

    private var noteStates: [UInt64: Held] = [:]
    package private(set) var heldBytes = 0
    package var stateBudget = Machine.memory / Store.stateShare
    package var unheld: Set<String> = []
    package var keepsTokens = false

    private func drop(_ hash: UInt64) {
        if let had = noteStates.removeValue(forKey: hash) {
            heldBytes -= had.states.count * MemoryLayout<Float>.stride
        }
    }

    private func shed() {
        let oldest = noteStates.sorted { left, right in
            (left.value.used, left.key) < (right.value.used, right.key)
        }
        var at = 0
        while heldBytes > stateBudget - stateBudget / 4 && at < oldest.count {
            drop(oldest[at].key)
            at += 1
        }
    }

    private func hold(_ key: UInt64, _ states: [Float], kept: Bool) {
        let bytes = states.count * MemoryLayout<Float>.stride
        encodedUses += 1
        if noteStates[key] != nil {
            noteStates[key]?.used = encodedUses
        } else if kept && bytes <= stateBudget {
            noteStates[key] = Held(states: states, used: encodedUses)
            heldBytes += bytes
            if heldBytes > stateBudget { shed() }
        }
    }

    package static func tokenFolderName(for embedder: String) -> String {
        Store.sidecarPrefix + embedder + "-titled-tokens"
    }

    private var tokenFolder: URL {
        root.appendingPathComponent(
            Store.tokenFolderName(for: embedder.name), isDirectory: true)
    }

    private func tokenFile(_ hash: UInt64) -> URL {
        tokenFolder.appendingPathComponent(String(hash, radix: 16) + ".f16")
    }

    static func halves(_ data: Data, width: Int) -> [Float]? {
        let row = width * MemoryLayout<Float16>.stride
        return data.isEmpty || data.count % row != 0 ? nil
            : data.withUnsafeBytes { raw in
                raw.bindMemory(to: Float16.self).map { half in Float(half) }
            }
    }

    static func halfData(_ states: [Float]) -> Data {
        let halves = states.map { value in Float16(value) }
        return halves.withUnsafeBytes { raw in Data(raw) }
    }

    package func noteTokens(_ concept: Concept) -> [Float] {
        let known = noteStates[concept.hash]?.states
            ?? (try? Data(contentsOf: tokenFile(concept.hash)))
                .flatMap { data in Store.halves(data, width: embedder.dim) }
        let states = known ?? tokenStates(embedder.passagePrefix,
                                          Store.tokenText(concept))
        if known == nil && keepsTokens {
            try? FileManager.default.createDirectory(
                at: tokenFolder, withIntermediateDirectories: true)
            try? Store.halfData(states).write(to: tokenFile(concept.hash),
                                              options: .atomic)
        }
        hold(concept.hash, states, kept: !unheld.contains(concept.type))
        return states
    }

    package func pruneTokens() {
        let live = Set(concepts.map { concept in
            String(concept.hash, radix: 16) + ".f16"
        })
        let found = (try? FileManager.default.contentsOfDirectory(
            atPath: tokenFolder.path)) ?? []
        for name in found where !live.contains(name) {
            try? FileManager.default.removeItem(
                at: tokenFolder.appendingPathComponent(name))
        }
    }

    package func buildTokens(limit: Int = Int.max) -> Int {
        let found = Set((try? FileManager.default.contentsOfDirectory(
            atPath: tokenFolder.path)) ?? [])
        let missing = concepts.filter { concept in
            !found.contains(String(concept.hash, radix: 16) + ".f16")
        }
        for concept in missing.prefix(limit) { _ = noteTokens(concept) }
        return max(0, missing.count - limit)
    }

    package func lineTokens(_ text: String) -> [Float] {
        let key = fnv1a(Data(text.utf8))
        let states = noteStates[key]?.states
            ?? tokenStates(embedder.passagePrefix, text)
        hold(key, states, kept: true)
        return states
    }

    package func queryTokens(_ text: String) -> [Float] {
        tokenStates(embedder.queryPrefix, text)
    }

    package static func tokenText(_ concept: Concept) -> String {
        [concept.title, concept.description, concept.body].filter { part in
            !part.isEmpty
        }.joined(separator: "\n")
    }

    package func tokenSearch(_ query: String, filter: Filter,
                            limit: Int) -> SearchResult {
        let started = Date()
        let asked = queryTokens(query)
        let hits = concepts.filter { concept in filter.admits(concept) }
            .map { concept in
                Hit(concept: concept, score: 0,
                    relevance: maxSim(asked, noteTokens(concept)), terms: [])
            }.sorted { left, right in
                (-left.relevance, left.concept.id)
                    < (-right.relevance, right.concept.id)
            }
        return SearchResult(
            hits: Array(hits.prefix(limit)),
            embedSeconds: Date().timeIntervalSince(started), scanSeconds: 0,
            literalSeconds: 0, standout: 0)
    }

    private struct Encoded {
        let hash: UInt64
        let abstract: [Float]
        let body: [Float]
        var used: Int
    }

    static let encodedKept = 32

    private var encodedHits: [String: Encoded] = [:]
    private var encodedUses = 0

    private func encoded(_ concept: Concept) -> Encoded {
        encodedUses += 1
        var fresh: Encoded
        if let known = encodedHits[concept.id], known.hash == concept.hash {
            fresh = known
        } else {
            if encodedHits.count >= Store.encodedKept,
               let oldest = encodedHits.min(by: { a, b in
                   a.value.used < b.value.used
               }) {
                encodedHits[oldest.key] = nil
            }
            encodedCount += 1
            fresh = Encoded(
                hash: concept.hash,
                abstract: tokenStates(embedder.passagePrefix, concept.passage),
                body: concept.body.isEmpty
                    ? [] : tokenStates(embedder.passagePrefix,
                                       String(concept.body.prefix(
                                           Store.relevanceChars))),
                used: 0)
        }
        fresh.used = encodedUses
        encodedHits[concept.id] = fresh
        return fresh
    }

    package var encodedBytes: Int {
        encodedHits.values.reduce(0) { sum, hit in
            sum + (hit.abstract.count + hit.body.count) * 4
        }
    }

    private func relevance(_ concept: Concept,
                           _ queries: [[Float]]) -> Float {
        let hit = encoded(concept)
        var out: Float = 0
        for query in queries {
            let scored = max(maxSim(query, hit.abstract),
                             maxSim(query, hit.body) * Store.bodyDiscount)
            if scored > out { out = scored }
        }
        return out
    }

    private func rerank(_ asked: [[Float]], _ hits: [Hit]) -> [Hit] {
        var out = hits.map { hit in
            Hit(concept: hit.concept, score: hit.score,
                relevance: hit.score, terms: hit.terms)
        }
        if embedder.reranks {
            let scored = hits.enumerated().map { rank, hit in
                (rank, Hit(concept: hit.concept, score: hit.score,
                           relevance: relevance(hit.concept, asked),
                           terms: hit.terms))
            }
            out = scored.sorted { left, right in
                (-left.1.relevance, left.0) < (-right.1.relevance, right.0)
            }.map { entry in entry.1 }
        }
        return out
    }

    package func relevant(_ hit: Hit) -> Bool {
        hit.relevance >= embedder.relevanceFloor
    }

    static func standout(_ scores: [Float]) -> Float {
        var result: Float = 0
        if scores.count > 2 {
            var total: Float = 0
            for score in scores { total += score }
            let mean = total / Float(scores.count)
            var sumSquares: Float = 0
            for score in scores {
                sumSquares += (score - mean) * (score - mean)
            }
            let deviation = (sumSquares / Float(scores.count)).squareRoot()
            if deviation > 0 {
                result = (scores[0] - mean) / deviation
            }
        }
        return result
    }

    private static func dot(_ query: UnsafePointer<Float>,
                            _ vector: [Float], _ width: Int) -> Float {
        var total: Float = -1
        if vector.count == width {
            vector.withUnsafeBufferPointer { stored in
                total = Store.dot(query, stored.baseAddress!, width)
            }
        }
        return total
    }

    private static func dot(_ left: UnsafePointer<Float>,
                            _ right: UnsafePointer<Float>,
                            _ width: Int) -> Float {
        var total: Float = 0
        for i in 0..<width { total += left[i] * right[i] }
        return total
    }

    private func similarity(_ left: Int, _ right: Int) -> Float {
        var total: Float = 0
        let a = concepts[left].vector
        let b = concepts[right].vector
        if a.count == b.count {
            for i in 0..<a.count { total += a[i] * b[i] }
        }
        return total
    }

    package static func area(of id: String) -> String {
        var out = "."
        if let slash = id.firstIndex(of: "/") {
            out = String(id[id.startIndex..<slash])
        }
        return out
    }

    package func neighbours(of id: String, limit: Int) -> [String] {
        var out: [String] = []
        if let index = byId[id] {
            let already = Set(concepts[index].links
                + concepts[index].backlinks + [id])
            var scored: [(index: Int, score: Float)] = []
            for other in concepts.indices where other != index {
                if !already.contains(concepts[other].id) {
                    scored.append((other, similarity(index, other)))
                }
            }
            scored.sort { left, right in
                (-left.score, left.index) < (-right.score, right.index)
            }
            out = scored.prefix(limit).map { entry in
                concepts[entry.index].id
            }
        }
        return out
    }

    package func nearest(title: String, description: String, tags: [String],
                        type: String, limit: Int)
        -> [(id: String, score: Float)] {
        let vector = passageVector(Concept.passage(
            title: title, description: description, tags: tags, type: type))
        var scored: [(index: Int, score: Float)] = []
        let width = embedder.dim
        vector.withUnsafeBufferPointer { passage in
            let base = passage.baseAddress!
            for i in concepts.indices where !concepts[i].isDeprecated {
                scored.append((i, Store.dot(base, concepts[i].vector, width)))
            }
        }
        scored.sort { left, right in
            (-left.score, left.index) < (-right.score, right.index)
        }
        return scored.prefix(limit).map { entry in
            (concepts[entry.index].id, entry.score)
        }
    }

    static let duplicateWords = 6

    package func duplicate(title: String, description: String, tags: [String],
                          type: String) -> (id: String, score: Float)? {
        var out: (id: String, score: Float)? = nil
        let top = nearest(title: title, description: description,
                          tags: tags, type: type, limit: 1).first
        let words = literalRanking(title + " " + description).first
        if let top, let words, top.score >= embedder.duplicateAt,
           words.weight >= Store.duplicateWords,
           concepts[words.index].id == top.id {
            out = top
        }
        return out
    }

    package func report(for id: String) -> WriteReport? {
        var result: WriteReport? = nil
        if let concept = concept(id) {
            let candidates = neighbours(of: id, limit: 5)
            var tally: [String: Int] = [:]
            for candidate in candidates {
                tally[Store.area(of: candidate), default: 0] += 1
            }
            let leader = tally.sorted { left, right in
                (-left.value, left.key) < (-right.value, right.key)
            }.first
            var stray = ""
            if let leader = leader, leader.value >= 3,
               leader.key != Store.area(of: id) {
                stray = leader.key
            }
            result = WriteReport(url: concept.path,
                                 candidates: candidates,
                                 strayArea: stray)
        }
        return result
    }

    static func paragraphs(_ body: String) -> [Paragraph] {
        var out: [Paragraph] = []
        let bytes = Array(body.utf8)
        var start = 0
        var index = 0
        while index <= bytes.count {
            let split = index + 1 < bytes.count
                && bytes[index] == 10 && bytes[index + 1] == 10
            if split || index == bytes.count {
                if index > start {
                    out.append(Paragraph(
                        from: start, to: index,
                        text: String(decoding: bytes[start..<index],
                                     as: UTF8.self)))
                }
                start = index + 2
                index += 2
            } else {
                index += 1
            }
        }
        return out
    }

    private struct Windowed {
        let hash: UInt64
        let vectors: [[Float]]
        var used: Int
    }

    private var windowedHits: [String: Windowed] = [:]
    package private(set) var windowedCount = 0

    private func paragraphVectors(_ concept: Concept,
                                  _ parts: [Paragraph]) -> [[Float]] {
        encodedUses += 1
        var fresh: Windowed
        if let known = windowedHits[concept.id], known.hash == concept.hash {
            fresh = known
        } else {
            if windowedHits.count >= Store.encodedKept,
               let oldest = windowedHits.min(by: { a, b in
                   a.value.used < b.value.used
               }) {
                windowedHits[oldest.key] = nil
            }
            windowedCount += 1
            fresh = Windowed(
                hash: concept.hash,
                vectors: parts.map { part in embedder.embedPassage(part.text) },
                used: 0)
        }
        fresh.used = encodedUses
        windowedHits[concept.id] = fresh
        return fresh.vectors
    }

    package func window(_ concept: Concept, about: String, limit: Int)
        -> (from: Int, to: Int) {
        let parts = Store.paragraphs(concept.body)
        var from = 0
        var to = min(concept.body.utf8.count, limit)
        if parts.count > 1 && limit > 0 {
            let query = embedder.embedQuery(about)
            let vectors = paragraphVectors(concept, parts)
            var best = 0
            var bestScore = -Float.greatestFiniteMagnitude
            for (index, vector) in vectors.enumerated() {
                var total: Float = 0
                for i in 0..<min(query.count, vector.count) {
                    total += query[i] * vector[i]
                }
                if total > bestScore {
                    bestScore = total
                    best = index
                }
            }
            var low = best
            var high = best
            var size = parts[best].to - parts[best].from
            var growing = true
            while growing {
                let takeLow = low > 0
                    && (high == parts.count - 1
                        || parts[low - 1].to - parts[low - 1].from
                            <= parts[high + 1].to - parts[high + 1].from)
                let nextSize = takeLow && low > 0
                    ? parts[low - 1].to - parts[low - 1].from
                    : (high < parts.count - 1
                        ? parts[high + 1].to - parts[high + 1].from : 0)
                if (low > 0 || high < parts.count - 1)
                    && size + nextSize + 2 <= limit {
                    if takeLow { low -= 1 } else { high += 1 }
                    size += nextSize + 2
                } else {
                    growing = false
                }
            }
            from = parts[low].from
            to = Memories.boundary(Array(concept.body.utf8),
                                   min(parts[high].to, from + limit))
        }
        return (from, to)
    }

    package func write(id: String, type: String, title: String,
                      description: String, tags: [String], body: String,
                      status: String = "", staleAfter: Date? = nil,
                      adding lines: [String] = [],
                      dropping keys: [String] = []) throws -> URL {
        let url = root.appendingPathComponent(id + ".md")
        var extra: [String] = []
        if let existing = try? String(contentsOf: url, encoding: .utf8) {
            extra = Frontmatter.dropping(Frontmatter.parse(existing).unknown,
                                         keys: keys)
        }
        extra += lines
        let concept = Concept(
            id: id, path: url, type: type, title: title,
            description: description, tags: tags, status: status,
            staleAfter: staleAfter,
            generatedBy: Frontmatter.actors(extra,
                                            under: "generated").first ?? "",
            verifiers: Frontmatter.actors(extra, under: "verified"),
            generatedAt: Frontmatter.stamps(extra, under: "generated").first,
            extraFrontmatter: extra, body: body,
            links: [], hash: 0)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let existed = self.concept(id) != nil
        try Frontmatter.emit(concept).write(to: url, atomically: true,
                                            encoding: .utf8)
        log(existed ? .update : .creation, id: id, title: title)
        return url
    }

    package func deprecate(id: String) throws -> [String] {
        var referrers: [String] = []
        if var target = concept(id) {
            referrers = target.backlinks
            target.status = "deprecated"
            try Frontmatter.emit(target).write(
                to: target.path, atomically: true, encoding: .utf8)
            log(.deprecation, id: id, title: target.title)
        } else {
            throw StoreError.noSuchConcept(id)
        }
        return referrers
    }

    package func unlink(_ id: String) throws -> [RemovedLink] {
        var out: [RemovedLink] = []
        if let target = concept(id) {
            for referrer in target.backlinks {
                if var source = concept(referrer) {
                    let cut = Store.collapse(source.body, to: id,
                                             from: referrer)
                    if !cut.removed.isEmpty {
                        source.body = cut.body
                        source.links = Store.parseLinks(cut.body,
                                                        from: referrer)
                        try Frontmatter.emit(source).write(
                            to: source.path, atomically: true,
                            encoding: .utf8)
                        out += cut.removed.map { link in
                            RemovedLink(referrer: referrer,
                                        markup: link.markup,
                                        label: link.label)
                        }
                    }
                }
            }
        } else {
            throw StoreError.noSuchConcept(id)
        }
        return out
    }

    package func relink(_ removed: [RemovedLink]) {
        var byReferrer: [String: [RemovedLink]] = [:]
        for link in removed {
            byReferrer[link.referrer, default: []].append(link)
        }
        for (referrer, links) in byReferrer {
            if var source = concept(referrer) {
                var body = source.body
                for link in links
                where !link.label.isEmpty && !body.contains(link.markup) {
                    if let at = body.range(of: link.label) {
                        body.replaceSubrange(at, with: link.markup)
                    }
                }
                if body != source.body {
                    source.body = body
                    source.links = Store.parseLinks(body, from: referrer)
                    try? Frontmatter.emit(source).write(
                        to: source.path, atomically: true, encoding: .utf8)
                }
            }
        }
    }

    static func collapse(_ body: String, to id: String, from referrer: String)
        -> (body: String, removed: [(markup: String, label: String)]) {
        let range = NSRange(body.startIndex..<body.endIndex, in: body)
        let matches = linkPattern.matches(in: body, options: [], range: range)
        var out = ""
        var removed: [(markup: String, label: String)] = []
        var cursor = body.startIndex
        for match in matches {
            let whole = Range(match.range, in: body)
            let target = Range(match.range(at: 1), in: body)
            if let whole, let target,
               Store.resolve(String(body[target]), from: referrer) == id {
                let markup = String(body[whole])
                let label = Store.linkLabel(markup)
                out += String(body[cursor..<whole.lowerBound]) + label
                cursor = whole.upperBound
                removed.append((markup, label))
            }
        }
        return (out + String(body[cursor...]), removed)
    }

    static func linkLabel(_ markup: String) -> String {
        var out = markup
        if markup.hasPrefix("["), let close = markup.firstIndex(of: "]") {
            out = String(
                markup[markup.index(after: markup.startIndex)..<close])
        }
        return out
    }

    enum Change: String {
        case creation = "Creation"
        case update = "Update"
        case deprecation = "Deprecation"
    }

    func log(_ kind: Change, id: String, title: String) {
        let url = root.appendingPathComponent("log.md")
        let today = String(Store.iso.string(from: Date()).prefix(10))
        let heading = "## " + today
        let label = title.isEmpty ? id : title
        let entry = "* **" + kind.rawValue + "**: ["
            + label + "](/" + id + ".md)"
        var lines = ((try? String(contentsOf: url, encoding: .utf8))
            ?? "# Update Log (UTC)\n").components(separatedBy: "\n")
        if lines.first?.hasPrefix("# ") != true {
            lines.insert("# Update Log (UTC)", at: 0)
        }
        var at = 1
        while at < lines.count && !lines[at].hasPrefix("## ") { at += 1 }
        if at >= lines.count || lines[at] != heading {
            lines.insert(contentsOf: ["", heading], at: 1)
            at = 2
        }
        lines.insert(entry, at: at + 1)
        let text = lines.joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines) + "\n"
        try? text.write(to: url, atomically: true, encoding: .utf8)
    }

    static func unlogged(_ lines: [String], _ ids: [String]) -> [String] {
        let ends = ids.map { id in "](/" + id + ".md)" }
        let kept = lines.filter { line in
            !ends.contains { end in line.hasSuffix(end) }
        }
        var out: [String] = []
        for (at, line) in kept.enumerated() {
            let next = kept[(at + 1)...].first { later in
                later.hasPrefix("## ") || later.hasPrefix("* ")
            }
            let bare = line.hasPrefix("## ") && next?.hasPrefix("* ") != true
            let doubled = line.isEmpty && out.last?.isEmpty == true
            if !bare && !doubled { out.append(line) }
        }
        return out
    }

    package static func unlog(_ ids: [String], at root: URL) {
        let url = root.appendingPathComponent("log.md")
        if let text = try? String(contentsOf: url, encoding: .utf8) {
            let lines = text.components(separatedBy: "\n")
            let kept = Store.unlogged(lines, ids)
            if kept.count != lines.count {
                let left = kept.joined(separator: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines) + "\n"
                try? left.write(to: url, atomically: true, encoding: .utf8)
            }
        }
    }

    struct CacheEntry {
        let hash: UInt64
        let vectors: [Float]
    }

    private static let magic: UInt32 = 0x5646_4B4F

    private func readCache() -> [String: CacheEntry] {
        var out: [String: CacheEntry] = [:]
        let width = embedder.dim * 2
        let data = try? Data(contentsOf: sidecar)
        if let data = data, data.count >= 12 {
            var cursor = ByteReader(data: data)
            let header = cursor.u32() == Store.magic
                && Int(cursor.u32()) == width
            let count = Int(cursor.u32())
            var i = 0
            while header && i < count && cursor.has(12) {
                let hash = cursor.u64()
                let length = Int(cursor.u32())
                if cursor.has(length + width * 4) {
                    let id = cursor.string(length)
                    out[id] = CacheEntry(hash: hash,
                                         vectors: cursor.floats(width))
                    i += 1
                } else {
                    i = count
                }
            }
        }
        return out
    }

    private func writeCache() {
        var cache: [String: CacheEntry] = [:]
        for concept in concepts {
            cache[concept.id] = CacheEntry(
                hash: concept.hash,
                vectors: concept.vector + concept.bodyVector)
        }
        var data = Data()
        appendLE(&data, Store.magic)
        appendLE(&data, UInt32(embedder.dim * 2))
        appendLE(&data, UInt32(cache.count))
        for (id, entry) in cache.sorted(by: { left, right in
            left.key < right.key
        }) {
            appendLE(&data, entry.hash)
            let bytes = Array(id.utf8)
            appendLE(&data, UInt32(bytes.count))
            data.append(contentsOf: bytes)
            for value in entry.vectors { appendLE(&data, value) }
        }
        try? data.write(to: sidecar)
    }

    struct ParagraphEntry {
        let hash: UInt64
        let vectors: [[Float]]
    }

    private static let paragraphMagic: UInt32 = 0x5046_4B4F

    private static func paragraphEntry(_ cursor: inout ByteReader,
                                       width: Int)
        -> (id: String, entry: ParagraphEntry)? {
        var out: (id: String, entry: ParagraphEntry)? = nil
        if cursor.has(12) {
            let hash = cursor.u64()
            let length = Int(cursor.u32())
            if cursor.has(length + 4) {
                let id = cursor.string(length)
                let parts = Int(cursor.u32())
                if cursor.has(parts * width * 4) {
                    var vectors: [[Float]] = []
                    for _ in 0..<parts { vectors.append(cursor.floats(width)) }
                    out = (id, ParagraphEntry(hash: hash, vectors: vectors))
                }
            }
        }
        return out
    }

    private func readParagraphCache() -> [String: ParagraphEntry] {
        var out: [String: ParagraphEntry] = [:]
        let width = embedder.dim
        let data = try? Data(contentsOf: paragraphSidecar)
        if let data = data, data.count >= 12 {
            var cursor = ByteReader(data: data)
            let header = cursor.u32() == Store.paragraphMagic
                && Int(cursor.u32()) == width
            let count = Int(cursor.u32())
            var i = 0
            while header && i < count,
                  let read = Store.paragraphEntry(&cursor, width: width) {
                out[read.id] = read.entry
                i += 1
            }
        }
        return out
    }

    private func writeParagraphCache() {
        var data = Data()
        appendLE(&data, Store.paragraphMagic)
        appendLE(&data, UInt32(embedder.dim))
        appendLE(&data, UInt32(concepts.count))
        for concept in concepts.sorted(by: { left, right in
            left.id < right.id
        }) {
            appendLE(&data, concept.hash)
            let bytes = Array(concept.id.utf8)
            appendLE(&data, UInt32(bytes.count))
            data.append(contentsOf: bytes)
            appendLE(&data, UInt32(concept.paragraphVectors.count))
            for vector in concept.paragraphVectors {
                for value in vector { appendLE(&data, value) }
            }
        }
        try? data.write(to: paragraphSidecar)
    }
}

package enum StoreError: Error, CustomStringConvertible {
    case noSuchConcept(String)

    package var description: String {
        var out = ""
        switch self {
        case let .noSuchConcept(id): out = "no such concept: " + id
        }
        return out
    }
}

struct ByteReader {
    let data: Data
    var offset = 0

    func has(_ count: Int) -> Bool { offset + count <= data.count }

    mutating func u32() -> UInt32 {
        let value = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        }
        offset += 4
        return value
    }

    mutating func u64() -> UInt64 {
        let value = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: offset, as: UInt64.self)
        }
        offset += 8
        return value
    }

    mutating func string(_ count: Int) -> String {
        let start = data.startIndex + offset
        let out = String(decoding: data[start..<(start + count)],
                         as: UTF8.self)
        offset += count
        return out
    }

    mutating func floats(_ count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                out[i] = raw.loadUnaligned(
                    fromByteOffset: offset + i * 4, as: Float.self)
            }
        }
        offset += count * 4
        return out
    }
}

func appendLE<T>(_ data: inout Data, _ value: T) {
    var copy = value
    withUnsafeBytes(of: &copy) { bytes in
        data.append(contentsOf: bytes)
    }
}

func fnv1a(_ data: Data) -> UInt64 {
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325
    data.withUnsafeBytes { raw in
        for byte in raw {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01b3
        }
    }
    return hash
}
