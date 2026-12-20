import XCTest
@testable import LLM

@MainActor final class RecallTests: XCTestCase {

    struct Planted {
        let id: String
        let title: String
        let description: String
        let body: String
        var at = "2026-11-07T00:00:00Z"
    }

    static let basilParagraphs = [
        "The box is a terracotta trough on the kitchen sill, forty "
            + "centimetres long, with three plants bought as seedlings at the "
            + "market in May.",
        "Watering is every second morning in summer and once a week once "
            + "the heating comes on, always from below so the stems stay dry.",
        "The leaves go into pesto on Sundays and onto tomatoes most other "
            + "days, picked from the top so the plant branches instead of "
            + "bolting.",
        "Aphids showed up once in August and a rinse under the tap took "
            + "care of them, with no soap and no spray.",
        "The pot sits on a saucer of gravel so the roots never stand in "
            + "water, and the saucer gets emptied after every watering.",
        "To keep it alive over the winter, cut the flower spikes as soon as "
            + "they show, move the box off the cold sill at night, and give "
            + "it a lamp for four hours on dark days.",
    ]

    static let neighbours = [
        Planted(id: "house/radon", title: "The radon test",
                description: "The basement test read 2.1 picocuries per "
                    + "litre in March.",
                body: "A charcoal kit from the hardware store, left on the "
                    + "workbench for four days with the windows shut."),
        Planted(id: "tech/mesh", title: "The mesh wifi",
                description: "Three Deco X55 units, one per floor, wired "
                    + "back to the router.",
                body: "The attic one drops out when the microwave runs."),
    ]

    static let basil = Planted(
        id: "garden/basil", title: "Basil in the window box",
        description: "The basil on the kitchen sill, and what it needs "
            + "through the year.",
        body: basilParagraphs.joined(separator: "\n\n"))

    static let twins = [
        Planted(id: "garden/basil-a", title: "Basil over the winter",
                description: "What the basil on the sill needs to live "
                    + "through the cold months.",
                body: "A lamp for four hours on dark days.",
                at: "2026-01-10T09:00:00Z"),
        Planted(id: "garden/basil-b", title: "Basil over the winter",
                description: "What the basil on the sill needs to live "
                    + "through the cold months.",
                body: "A lamp for four hours on dark days.",
                at: "2026-11-01T09:00:00Z"),
    ]

    private func plant(_ notes: [Planted]) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("recall-" + UUID().uuidString,
                                    isDirectory: true)
        for note in notes {
            let url = root.appendingPathComponent(note.id + ".md")
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let text = "---\ntype: Note\ntitle: " + note.title
                + "\ndescription: " + note.description
                + "\ntags: [" + Store.area(of: note.id) + "]\n"
                + "generated: { by: test, at: " + note.at + " }\n---\n\n"
                + note.body + "\n"
            try text.write(to: url, atomically: true, encoding: .utf8)
        }
        return root
    }

    private func opened(_ notes: [Planted]) async throws
        -> (memories: Memories, root: URL) {
        let weights = try EncoderTests.cloned(EncoderTests.a25mRepo,
                                              EncoderTests.a25mFile)
        let root = try plant(notes)
        let memories = Memories(root: root)
        memories.open(encoder: weights)
        await memories.awaitOpen()
        XCTAssertTrue(memories.isOpen)
        return (memories, root)
    }

    func testRecallCarriesTheParagraphThatAnswers() async throws {
        let store = try await opened([RecallTests.basil]
                                     + RecallTests.neighbours)
        let recall = await store.memories.recall(
            "how do I keep basil alive over the winter", also: [],
            pp: 100, excluding: [])
        let block = recall?.block ?? ""
        XCTAssertEqual(recall?.ids.first, "garden/basil")
        XCTAssertTrue(block.contains("cut the flower spikes"), block)
        XCTAssertFalse(block.contains("terracotta trough"), block)
        XCTAssertTrue(block.contains("\n  ... "), block)
        print("[recall] window block:\n" + block)
        try? FileManager.default.removeItem(at: store.root)
    }

    func testAKeptPageLosesThePagingFooterAndServesAWindow() async throws {
        let url = "https://example.com/river"
        let id = Tools.pageId(url)
        let page = String(repeating: "The river runs north. ", count: 900)
        let stale = page + "\n...[truncated: bytes 0-500 of 722 shown; "
            + "re-call with offset=500 for more]"
        XCTAssertEqual(MemoryTools.unpaged(stale), page)
        XCTAssertEqual(MemoryTools.unpaged(page), page)
        let root = try plant([])
        let file = root.appendingPathComponent(id + ".md")
        try FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try ("---\ntype: Page\ntitle: River\ndescription: A river.\n"
            + "tags: [pages]\nfetched: " + Store.iso.string(from: Date())
            + "\n---\n\n" + stale + "\n")
            .write(to: file, atomically: true, encoding: .utf8)
        let weights = try EncoderTests.cloned(EncoderTests.a25mRepo,
                                              EncoderTests.a25mFile)
        let memories = Memories(root: root)
        memories.open(encoder: weights)
        await memories.awaitOpen()
        let kept = try XCTUnwrap(memories.concepts[id])
        XCTAssertFalse(kept.body.contains("truncated"), kept.body)
        WebStub.serve(["*": WebStub.Page(body: "<p>from the web</p>")])
        let got = await ToolSet.standard(
            network: true, with: [NoteTools(memories: memories)]).execute(
                "fetch_url", [ToolArg(name: "url", value: url)])
        XCTAssertEqual(WebStub.close(), [])
        let served = got.text
        XCTAssertTrue(served.contains("re-call with offset=")
                      || served.contains("Re-call with offset="), served)
        XCTAssertLessThan(served.utf8.count, page.utf8.count)
        try? FileManager.default.removeItem(at: root)
    }

    func testAPageReadInTheChatIsNotRecalledInItAgain() async throws {
        let store = try await opened(RecallTests.neighbours)
        let ask = "how do I keep basil alive over the winter"
        for stamp in ["a", "b"] {
            let kept = await store.memories.keepPage(ToolNote(
                id: "pages/basil-" + stamp, title: "Basil",
                source: "https://example.com/basil",
                body: "Basil\nTo keep basil alive over the winter, cut the "
                    + "flower spikes and give it a lamp."))
            XCTAssertTrue(kept)
        }
        let same = await store.memories.recall(ask, also: [], pp: 100,
                                               excluding: [])
        XCTAssertFalse((same?.ids ?? []).contains { id in
            id.hasPrefix("pages/")
        }, "\(same?.ids ?? [])")
        store.memories.forgetSeen()
        let next = await store.memories.recall(ask, also: [], pp: 100,
                                               excluding: [])
        XCTAssertEqual(next?.ids.first?.hasPrefix("pages/basil-"), true)
        _ = await store.memories.page("pages/basil-a", limit: 200)
        let served = await store.memories.recall(ask, also: [], pp: 100,
                                                 excluding: [])
        XCTAssertFalse((served?.ids ?? []).contains { id in
            id.hasPrefix("pages/")
        }, "\(served?.ids ?? [])")
        try? FileManager.default.removeItem(at: store.root)
    }

    private func page(_ id: String, _ source: String,
                      daysAgo: Double) -> Concept {
        let at = Date().addingTimeInterval(-daysAgo * 86400)
        return Concept(
            id: id, path: URL(fileURLWithPath: "/" + id + ".md"),
            type: MemoryStore.pageType, title: id, description: "", tags: [],
            status: "", staleAfter: nil, generatedBy: "", verifiers: [],
            extraFrontmatter: ["fetched: " + Store.iso.string(from: at),
                               "sources:", "  - resource: " + source],
            body: "", links: [], hash: 0)
    }

    func testAnOldPageGoesOnlyWhenANewerCopyOfItExists() {
        let old = page("pages/energy", "wikipedia:Dark Energy", daysAgo: 27)
        let new = page("pages/energy-1", "wikipedia:Dark Energy", daysAgo: 0)
        let cut = page("pages/energy-2", "wikipedia:Dark Energy", daysAgo: 1)
        let lone = page("pages/lone", "https://example.com", daysAgo: 90)
        XCTAssertEqual(MemoryStore.outdated([old, new, cut, lone],
                                            now: Date()), ["pages/energy"])
        XCTAssertEqual(MemoryStore.outdated([old, lone], now: Date()), [])
    }

    func testAWindowOverOneLongParagraphKeepsTheCap() async throws {
        let long = String(repeating: "To keep the basil alive over the "
            + "winter, cut the flower spikes and give it a lamp. ", count: 30)
        let note = Planted(
            id: "garden/basil", title: "Basil in the window box",
            description: "The basil on the kitchen sill, and what it needs "
                + "through the year.",
            body: "The box is a terracotta trough on the sill.\n\n" + long)
        let store = try await opened([note] + RecallTests.neighbours)
        let recall = await store.memories.recall(
            "how do I keep basil alive over the winter", also: [],
            pp: 100, excluding: [])
        let block = recall?.block ?? ""
        XCTAssertEqual(recall?.ids.first, "garden/basil")
        let shown = block.components(separatedBy: "\n")
            .filter { line in line.hasPrefix("  ") }
            .map { line in line.utf8.count }
        XCTAssertFalse(shown.isEmpty, block)
        XCTAssertLessThanOrEqual(shown.max() ?? 0, Memories.bodyCap + 16,
                                 "a window ran past the cap: \(shown)")
        try? FileManager.default.removeItem(at: store.root)
    }

    func testLineWindowsTheBodyOnUTF8Boundaries() {
        let body = String(repeating: "\u{65E5}", count: 10)
        let concept = Concept(
            id: "a/b", path: URL(fileURLWithPath: "/a/b.md"), type: "Note",
            title: "T", description: "", tags: [], status: "",
            staleAfter: nil, generatedBy: "", verifiers: [],
            extraFrontmatter: [], body: body, links: [], hash: 0)
        let cut = Memories.line(concept, window: (from: 3, to: 10))
        XCTAssertEqual(cut, "- T\n  ... \u{65E5}\u{65E5} ...\n")
        let whole = Memories.line(concept, window: nil)
        XCTAssertEqual(whole, "- T\n  " + body + "\n")
    }

    func testTheNewerOfTwoRestatedNotesRidesFirst() async throws {
        let store = try await opened(RecallTests.twins
                                     + RecallTests.neighbours)
        let recall = await store.memories.recall(
            "how do I keep basil alive over the winter", also: [],
            pp: 100, excluding: [])
        XCTAssertEqual(Array((recall?.ids ?? []).prefix(2)),
                       ["garden/basil-b", "garden/basil-a"])
        print("[recall] order: " + (recall?.ids ?? []).joined(separator: " "))
        try? FileManager.default.removeItem(at: store.root)
    }

    private func hit(_ id: String, _ relevance: Float, _ at: String,
                     type: String = "Note") -> Hit {
        Hit(concept: Concept(
                id: id, path: URL(fileURLWithPath: "/" + id + ".md"),
                type: type, title: id, description: "", tags: [],
                status: "", staleAfter: nil, generatedBy: "", verifiers: [],
                generatedAt: Store.iso.date(from: at), extraFrontmatter: [],
                body: "", links: [], hash: 0),
            score: relevance, relevance: relevance, terms: [])
    }

    func testTheMarginBoundsTheRecencyPass() {
        let hits = [hit("a", 0.70, "2026-01-01T00:00:00Z"),
                    hit("b", 0.69, "2026-06-01T00:00:00Z"),
                    hit("c", 0.60, "2026-10-01T00:00:00Z")]
        XCTAssertEqual(Memories.freshestFirst(hits).map { h in h.concept.id },
                       ["b", "a", "c"])
        let undated = [hit("a", 0.70, ""), hit("b", 0.69, "")]
        XCTAssertEqual(Memories.freshestFirst(undated)
                           .map { h in h.concept.id }, ["a", "b"])
        XCTAssertEqual(Memories.freshestFirst([]).count, 0)
    }

    func testAnEpisodeRidesWithTheFactsAndAnOldConversationNoteAfter() {
        let chat = ConversationNote.legacyType
        let hits = [hit("chat/a", 0.90, "", type: chat),
                    hit("chat/b", 0.85, "", type: chat),
                    hit("chat/c", 0.80, "", type: ConversationNote.type),
                    hit("money/fund", 0.60, ""),
                    hit("pets/pickle", 0.40, "")]
        XCTAssertEqual(Memories.factsFirst(hits).map { h in h.concept.id },
                       ["chat/c", "money/fund", "pets/pickle", "chat/a"])
    }
}
