import XCTest
@testable import LLM

private final class ZeroEmbedder: Embedder {
    let dim = 4
    let name = "zero"
    let queryPrefix = ""
    let passagePrefix = ""
    let relevanceFloor: Float = 0
    let reranks = true
    let duplicateAt: Float = 0.90
    let mergeAt: Float = 0.85
    let relateAt: Float = 0.60
    let clusterAt: Float = 0.55
    func embed(_ text: String) -> [Float] { [1, 0, 0, 0] }
    func states(_ text: String) -> [Float] { [1, 0, 0, 0] }
    func pooled(_ states: [Float]) -> [Float] { [1, 0, 0, 0] }
    func tokens(_ text: String) -> [Int32] { [0, 1] }
}

private final class WordEmbedder: Embedder {
    let dim = 10
    let name = "words"
    let queryPrefix = ""
    let passagePrefix = ""
    let relevanceFloor: Float = 0
    let reranks = false
    let duplicateAt: Float = 2
    let mergeAt: Float = 2
    let relateAt: Float = 2
    let clusterAt: Float = 2

    func tokens(_ text: String) -> [Int32] {
        let words = text.lowercased().split(whereSeparator: { c in
            !c.isLetter && !c.isNumber
        })
        return [0] + words.map { word in
            Int32(fnv1a(Data(word.utf8)) % 1000) + 2
        } + [1]
    }

    func states(_ text: String) -> [Float] {
        tokens(text).flatMap { id in
            (0..<dim).map { bit in
                Float((Int(id) >> bit) & 1) + (bit == 0 ? 0.5 : 0)
            }
        }
    }

    func pooled(_ states: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: dim)
        for (at, value) in states.enumerated() { out[at % dim] += value }
        let length = out.reduce(Float(0)) { sum, value in
            sum + value * value
        }.squareRoot()
        return out.map { value in length > 0 ? value / length : 0 }
    }

    func embed(_ text: String) -> [Float] { pooled(states(text)) }
}

final class StoreReferenceTests: XCTestCase {

    private func ranked(_ store: Store) -> [String] {
        store.tokenSearch("the cat number 150 eats fish", filter: Filter(),
                          limit: 5).hits.map { hit in
            hit.concept.id + String(format: " %.4f", hit.relevance)
        }
    }

    func testTheStatesOfTwoHundredNotesStayUnderTheBound() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "okf-held-" + UUID().uuidString, isDirectory: true)
        let free = Store(root: root, embedder: WordEmbedder())
        for n in 0..<200 {
            _ = try free.write(
                id: "chat/n\(n)", type: n % 4 == 0 ? "Page" : "Episode",
                title: "Note \(n)", description: "about subject \(n)",
                tags: [], body: "facts: the cat number \(n) eats fish"
                    + String(repeating: " and sleeps", count: n % 7))
        }
        free.load()
        let wanted = ranked(free)
        let one = free.noteTokens(free.concepts[0]).count
            * MemoryLayout<Float>.stride
        XCTAssertGreaterThan(free.heldBytes, 100 * one,
                             "with no bound the states of each note stay")
        let bound = Store(root: root, embedder: WordEmbedder())
        bound.stateBudget = 10 * one
        bound.load()
        XCTAssertEqual(ranked(bound), wanted)
        XCTAssertEqual(ranked(bound), wanted)
        XCTAssertGreaterThan(bound.heldBytes, 0)
        XCTAssertLessThanOrEqual(bound.heldBytes, bound.stateBudget)
        let passing = Store(root: root, embedder: WordEmbedder())
        passing.unheld = ["Page", "Episode"]
        passing.load()
        XCTAssertEqual(ranked(passing), wanted)
        XCTAssertEqual(passing.heldBytes, 0,
                       "the states of a page outlive the recall")
        try? fm.removeItem(at: root)
    }

    func testTheStatesOfTheLinesOfAChatStayUnderTheBound() {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("okf-lines-" + UUID().uuidString,
                                    isDirectory: true)
        let lines = (0..<200).map { n in "My cat number \(n) eats fish." }
        let free = Store(root: root, embedder: WordEmbedder())
        let made = lines.map { line in free.lineTokens(line) }
        let one = made[0].count * MemoryLayout<Float>.stride
        let bound = Store(root: root, embedder: WordEmbedder())
        bound.stateBudget = 10 * one
        for line in lines { _ = bound.lineTokens(line) }
        XCTAssertGreaterThan(bound.heldBytes, 0,
                             "the states of a line are not counted")
        XCTAssertLessThanOrEqual(bound.heldBytes, bound.stateBudget)
        XCTAssertEqual(bound.lineTokens(lines[0]), made[0],
                       "a line that left the store is not made again")
    }

    func testFrontmatterValuesReadBackEqual() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "okf-front-" + UUID().uuidString, isDirectory: true)
        let store = Store(root: root, embedder: ZeroEmbedder())
        let values = [
            "Re: the plan: part 2", "\"Quoted\" at both \"ends\"",
            "one line\nand a second line", "above\n---\nbelow", "---",
            String(repeating: "word ", count: 13) + "- a dash after the wrap",
            "[not a list]", "'single'", "two  spaces", " a space at each end ",
            "a back\\slash and a \"quote\" inside", "status: deprecated",
            "\"a back\\slash\tin quotes\"\r\nand a second line",
        ]
        for (n, value) in values.enumerated() {
            _ = try store.write(id: "a/n\(n)", type: "Note", title: value,
                                description: value, tags: ["t"],
                                body: "Body.")
        }
        store.load()
        XCTAssertEqual(store.concepts.count, values.count)
        for (n, value) in values.enumerated() {
            let got = store.concept("a/n\(n)")
            XCTAssertEqual(got?.title, value)
            XCTAssertEqual(got?.description, value)
            XCTAssertEqual(got?.body, "Body.", value)
            XCTAssertEqual(got?.tags, ["t"], value)
            XCTAssertEqual(got?.isDeprecated, false, value)
        }
        try? fm.removeItem(at: root)
    }

    func testAKeptNoteHasOneFetchedLineAfterASecondWrite() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "okf-stamp-" + UUID().uuidString, isDirectory: true)
        let store = Store(root: root, embedder: ZeroEmbedder())
        for day in ["2026-12-01", "2026-12-08"] {
            _ = try store.write(
                id: "docs/lease", type: "Document", title: "Lease",
                description: "", tags: [], body: "Body.",
                adding: ["fetched: " + day + "T00:00:00Z", "sources:",
                         "  - resource: document:Lease"],
                dropping: MemoryStore.stamps)
        }
        store.load()
        XCTAssertEqual(store.concept("docs/lease")?.extraFrontmatter, [
            "fetched: 2026-12-08T00:00:00Z", "sources:",
            "  - resource: document:Lease"])
        try? fm.removeItem(at: root)
    }

    static let fixture = URL(fileURLWithPath: TestWeights.repoRoot)
        .appendingPathComponent("LLM/LLMTests/okf-data", isDirectory: true)
    static let sidecar = ".okf-vectors-" + ModernBertEmbedder.modelName
        + ".bin"

    private func embedder() throws -> ModernBertEmbedder {
        guard !TestWeights.skipped else {
            throw XCTSkip("CHATOKF_SKIP_WEIGHTS: embedder ladders skipped")
        }
        guard let loaded = ModernBertEmbedder.load(ggufPath: try EncoderTests
            .cloned(EncoderTests.a25mRepo, EncoderTests.a25mFile)) else {
            throw XCTSkip("not a ModernBERT GGUF: " + EncoderTests.a25mFile)
        }
        return loaded
    }

    private func copyOfData(cold: Bool) throws -> URL {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "okf-" + UUID().uuidString, isDirectory: true)
        try fm.copyItem(at: StoreReferenceTests.fixture, to: root)
        if cold {
            try? fm.removeItem(at: root.appendingPathComponent(
                StoreReferenceTests.sidecar))
        }
        return root
    }

    func testColdBuildEmbedsEveryConcept() throws {
        let e = try embedder()
        let root = try copyOfData(cold: true)
        let began = Date()
        let store = Store(root: root, embedder: e)
        store.load()
        XCTAssertEqual(store.concepts.count, 157)
        XCTAssertEqual(store.embeddedCount, 157)
        print(String(format: "[store] cold load of %d concepts in %.1fs",
                     store.concepts.count, Date().timeIntervalSince(began)))
        try? FileManager.default.removeItem(at: root)
    }

    func testWarmSidecarLoadsWithoutEmbedding() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        let store = Store(root: root, embedder: e)
        store.load()
        XCTAssertEqual(store.concepts.count, 157)
        XCTAssertEqual(store.embeddedCount, 0,
                       "the fixture's sidecar must load")
        let found = store.search(["Deco X55"], filter: Filter(), limit: 3)
            .hits.map { hit in hit.concept.id }
        XCTAssertTrue(found.contains("tech/wifi-mesh"), "\(found)")
        try? FileManager.default.removeItem(at: root)
    }

    private func timed(_ store: Store, _ queries: [String])
        -> (hits: [(String, Float)], seconds: Double) {
        let began = Date()
        let result = store.search(queries, filter: Filter(), limit: 8)
        return (result.hits.map { hit in (hit.concept.id, hit.relevance) },
                Date().timeIntervalSince(began))
    }

    func testASecondSearchEncodesNoConceptAgain() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        let store = Store(root: root, embedder: e)
        store.load()
        let queries = ["why does my basement smell musty in the summer",
                       "mold in the cellar"]
        let cold = timed(store, queries)
        let encodedOnce = store.encodedCount
        let warm = timed(store, queries)
        XCTAssertEqual(encodedOnce, e.reranks ? 8 : 0)
        XCTAssertEqual(store.encodedCount, encodedOnce,
                       "a second search re-encodes nothing")
        XCTAssertEqual(warm.hits.map { hit in hit.0 },
                       cold.hits.map { hit in hit.0 })
        XCTAssertEqual(warm.hits.map { hit in hit.1 },
                       cold.hits.map { hit in hit.1 })
        let again = store.search(["Deco X55"], filter: Filter(), limit: 8)
        XCTAssertEqual(again.hits.count, 8)
        XCTAssertLessThanOrEqual(store.encodedCount, encodedOnce + 8)
        print(String(format: "[store] search of 8: cold %.2fs, warm %.2fs, "
                         + "%d concepts encoded, %d KB held",
                     cold.seconds, warm.seconds, store.encodedCount,
                     store.encodedBytes >> 10))
        try? FileManager.default.removeItem(at: root)
    }

    private func found(_ store: Store, _ query: String) -> [String] {
        store.search([query], filter: Filter(), limit: 8).hits.map { hit in
            StoreText.line(store, hit)
        }
    }

    private func assertSameState(_ live: Store, _ full: Store,
                                 _ queries: [String], line: UInt = #line) {
        XCTAssertEqual(live.concepts.map { c in c.id },
                       full.concepts.map { c in c.id }, line: line)
        XCTAssertEqual(live.byId, full.byId, line: line)
        for (a, b) in zip(live.concepts, full.concepts) {
            XCTAssertEqual(a.hash, b.hash, a.id, line: line)
            XCTAssertEqual(a.links, b.links, a.id, line: line)
            XCTAssertEqual(a.backlinks, b.backlinks, a.id, line: line)
            XCTAssertEqual(a.vector, b.vector, a.id, line: line)
            XCTAssertEqual(a.bodyVector, b.bodyVector, a.id, line: line)
        }
        for query in queries {
            let mine = live.literalRanking(query).map { e in
                "\(e.index) \(e.weight) \(e.terms)"
            }
            let theirs = full.literalRanking(query).map { e in
                "\(e.index) \(e.weight) \(e.terms)"
            }
            XCTAssertEqual(mine, theirs, query, line: line)
            XCTAssertEqual(found(live, query), found(full, query), query,
                           line: line)
        }
    }

    private func fullyLoaded(_ root: URL, _ e: Embedder)
        -> (store: Store, seconds: Double) {
        let began = Date()
        let store = Store(root: root, embedder: e)
        store.load()
        return (store, Date().timeIntervalSince(began))
    }

    func testReloadOfOneFileMatchesAFullLoad() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        let live = Store(root: root, embedder: e)
        live.load()
        let probe = "garden/aa-probe"
        let queries = ["basil compost probe", "Probe note",
                       "why does my basement smell musty in the summer"]
        _ = try live.write(
            id: probe, type: "Note", title: "Probe note",
            description: "A probe that sorts first in its area.",
            tags: ["probe"],
            body: "A probe body about [basil](/garden/basil.md) and compost.")
        let began = Date()
        live.reload(id: probe)
        let reloadSeconds = Date().timeIntervalSince(began)
        XCTAssertEqual(live.embeddedCount, 1)
        XCTAssertEqual(live.concept(probe)?.links, ["garden/basil"])
        let again = Date()
        live.reload(id: probe)
        let unchangedSeconds = Date().timeIntervalSince(again)
        XCTAssertEqual(live.embeddedCount, 0)
        let created = fullyLoaded(root, e)
        assertSameState(live, created.store, queries)
        _ = try live.deprecate(id: probe)
        live.reload(id: probe)
        XCTAssertEqual(live.embeddedCount, 1)
        assertSameState(live, fullyLoaded(root, e).store, queries)
        try FileManager.default.removeItem(
            at: root.appendingPathComponent(probe + ".md"))
        live.reload(id: probe)
        XCTAssertEqual(live.embeddedCount, 0)
        XCTAssertNil(live.concept(probe))
        assertSameState(live, fullyLoaded(root, e).store, queries)
        print(String(format: "[store] one note: reload %.3fs embedding, "
                         + "%.3fs unchanged, full load %.3fs over %d concepts",
                     reloadSeconds, unchangedSeconds, created.seconds,
                     live.concepts.count))
        try? FileManager.default.removeItem(at: root)
    }

    func testPrefixTokensLeadTheWholeSequence() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        let store = Store(root: root, embedder: e)
        store.load()
        var texts = ["why does my basement smell musty in the summer",
                     "Deco X55", "herbs", "mold in the cellar"]
            .map { text in (e.queryPrefix, text) }
        for concept in store.concepts {
            texts.append((e.passagePrefix, concept.passage))
            texts.append((e.passagePrefix,
                          String(concept.body.prefix(Store.relevanceChars))))
        }
        var drifted: [String] = []
        for (prefix, text) in texts {
            let lead = Array(e.tokens(prefix).dropLast())
            let whole = e.tokens(prefix + text)
            if Array(whole.prefix(lead.count)) != lead {
                drifted.append(prefix + text.prefix(40))
            }
        }
        print("[store] prefix drift in \(drifted.count) of \(texts.count): "
              + drifted.prefix(5).joined(separator: " | "))
        XCTAssertEqual(drifted.count, 0)
        try? FileManager.default.removeItem(at: root)
    }

    func testTheParagraphSidecarRoundTripsAndScoresTheBody() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        try? FileManager.default.removeItem(at: root.appendingPathComponent(
            Store.paragraphSidecarName(for: e.name)))
        let cold = Store(root: root, embedder: e)
        cold.load()
        let long = cold.concepts.filter { c in c.paragraphVectors.count > 1 }
        XCTAssertGreaterThan(long.count, 0)
        XCTAssertGreaterThan(cold.embeddedCount, 0)
        XCTAssertEqual(Store.scoredParagraphs("one paragraph only").count, 0)
        let warm = Store(root: root, embedder: e)
        warm.load()
        XCTAssertEqual(warm.embeddedCount, 0, "the paragraph sidecar loads")
        for (a, b) in zip(cold.concepts, warm.concepts) {
            XCTAssertEqual(a.paragraphVectors, b.paragraphVectors, a.id)
        }
        print("[store] \(long.count) of \(cold.concepts.count) concepts carry "
              + "paragraph vectors, \(cold.embeddedCount) embedded cold")
        try? FileManager.default.removeItem(at: root)
    }

    func testASecondReadEmbedsNoParagraphAgain() throws {
        let e = try embedder()
        let root = try copyOfData(cold: false)
        let store = Store(root: root, embedder: e)
        store.load()
        let concept = try XCTUnwrap(store.concept("house/basement-humidity"))
        let about = "what makes it worse in July"
        let began = Date()
        let first = store.window(concept, about: about, limit: 400)
        let cold = Date().timeIntervalSince(began)
        let again = Date()
        let second = store.window(concept, about: about, limit: 400)
        let warm = Date().timeIntervalSince(again)
        XCTAssertEqual(store.windowedCount, 1)
        XCTAssertEqual(first.from, second.from)
        XCTAssertEqual(first.to, second.to)
        _ = store.window(concept, about: "dehumidifier", limit: 400)
        XCTAssertEqual(store.windowedCount, 1,
                       "a second question re-embeds no paragraph")
        print(String(format: "[store] window: cold %.3fs, warm %.3fs",
                     cold, warm))
        try? FileManager.default.removeItem(at: root)
    }
}
