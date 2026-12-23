import XCTest
@testable import Chat
@testable import ChatOKF
@testable import LLM

@MainActor final class MemoriesTests: XCTestCase {

    private func temporaryRoot() -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("memories-" + UUID().uuidString,
                                    isDirectory: true)
        try? FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        return root
    }

    private func encoder() throws -> ModernBertEmbedder {
        guard let path = EncoderPack.path,
              let embedder = ModernBertEmbedder.load(ggufPath: path) else {
            throw XCTSkip("no encoder pack in the app container")
        }
        return embedder
    }

    private func seeded() throws -> Memories {
        let embedder = try encoder()
        let root = temporaryRoot()
        let store = Store(root: root, embedder: embedder)
        _ = try store.write(
            id: "house/basement-humidity", type: "Problem",
            title: "Basement humidity and the musty smell",
            description: "Sixty-five percent relative humidity in summer, "
                + "above the mold threshold, and the grading is part of it.",
            tags: ["house"], body: "The hygrometer reads 62 to 68 percent "
                + "from June through September.")
        _ = try store.write(
            id: "garden/basil", type: "Note", title: "Growing basil",
            description: "Basil hates cold, bolts the moment it flowers, "
                + "and wants pinching every week.",
            tags: ["garden"], body: "Pinch above a leaf pair.")
        _ = try store.write(
            id: "tech/wifi-mesh", type: "Note", title: "The mesh wifi setup",
            description: "Three TP-Link Deco X55 units wired back to the "
                + "router.", tags: ["tech"], body: "One per floor.")
        _ = try store.write(
            id: "person/pet-name", type: "Note", title: "The dog Biscuit",
            description: "My dog is called Biscuit.",
            tags: ["person"], body: "A beagle, three years old.")
        let memories = Memories(root: root)
        memories.enabled = true
        return memories
    }

    static let foreign = [
        "Which block gives the most fruit per tree, and what makes that "
            + "surprising?",
        "explain dark matter and dark energy",
        "what is the name of the tallest mountain",
        "who was the user of the first telephone",
    ]

    func testAForeignQuestionRecallsNothingOnASmallStore() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        for question in MemoriesTests.foreign {
            let got = await memories.recall(question, also: [], pp: 400,
                                      excluding: [])
            XCTAssertNil(got, question + " -> " + (got?.block ?? ""))
        }
        let dog = await memories.recall("what is my dog called", also: [],
                                  pp: 400, excluding: [])
        XCTAssertEqual(dog?.ids, ["person/pet-name"])
        XCTAssertTrue(dog?.block.contains("Biscuit") == true, dog?.block ?? "")
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testRecallFindsTheNoteAndSkipsWhatWasRead() async throws {
        let memories = try seeded()
        let cold = await memories.recall("basil", also: [], pp: 400,
                                         excluding: [])
        XCTAssertNil(cold)
        await memories.awaitOpen()
        XCTAssertTrue(memories.isOpen)
        let first = await memories.recall("why does my basement smell musty",
                                    also: [], pp: 400, excluding: [])
        XCTAssertEqual(first?.ids.first, "house/basement-humidity")
        XCTAssertTrue(first?.block.contains("musty smell") == true)
        XCTAssertGreaterThan(first?.tokens ?? 0, 20)
        let again = await memories.recall("why does my basement smell musty",
                                    also: [], pp: 400,
                                    excluding: ["house/basement-humidity",
                                                "garden/basil",
                                                "tech/wifi-mesh"])
        XCTAssertNil(again)
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testAVerbatimModelNumberRecallsOnASmallStore() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        let hit = await memories.recall("Deco X55", also: [], pp: 400,
                                  excluding: [])
        XCTAssertEqual(hit?.ids, ["tech/wifi-mesh"])
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testTheListingNamesAnEpisodeAmongTheConversations() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        let note = ConversationNote(conversation: UUID(), title: "Greeting",
                                    asked: ["Hi there"], concludes: true)
        let kept = await memories.keep(note, ConversationNote.parsed(
            "title: A walk with Biscuit\nasked: where to walk the dog\n"
            + "facts: walks Biscuit by the river"), title: "Greeting")
        XCTAssertTrue(kept)
        let listed = memories.listing(pp: 400)
        XCTAssertEqual(listed?.ids.count, 5)
        XCTAssertTrue(listed?.block.contains("Our earlier conversations:\n"
                                            + "- A walk with Biscuit") == true,
                      listed?.block ?? "")
        let near = await memories.candidates("hello", excluding: [], limit: 9)
        XCTAssertEqual(near.count, 5)
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testADocumentTakesNoPlaceOfTheRecall() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        let care = "What is my dog called? My dog is called Biscuit. "
            + String(repeating: "A dog needs a walk, water and a name. ",
                     count: 20)
        for part in 1...3 {
            await memories.keepDocument(name: "Dog care part \(part)",
                                        text: care)
        }
        let dog = await memories.recall("what is my dog called", also: [],
                                        pp: 400, excluding: [])
        XCTAssertEqual(dog?.ids, ["person/pet-name"],
                       dog?.block ?? "three documents took the three places")
        let near = await memories.candidates("what is my dog called",
                                             excluding: [], limit: 4)
        XCTAssertEqual(near.count, 4)
        XCTAssertFalse(near.contains { note in note.id.hasPrefix("docs/") })
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testTheListingHoldsNoPageNoPictureAndNoDocument() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        await memories.keepDocument(name: "Lease contract",
                                    text: "The lease runs to June.")
        await memories.keepPicture(names: ["beach.jpg"], stamp: "0001",
                                   caption: "A beach at dusk.",
                                   answer: "It is a beach.")
        let url = "https://example.com/river"
        let kept = await memories.keepPage(ToolNote(
            id: "pages/river", title: url, source: url,
            body: "River\nThe river runs north."))
        XCTAssertTrue(kept)
        XCTAssertEqual(memories.list.count, 7)
        let listed = memories.listing(pp: 400)
        let block = listed?.block ?? ""
        XCTAssertEqual(listed?.ids.count, 4, block)
        for kept in ["lease runs", "beach at dusk", "river runs"] {
            XCTAssertFalse(block.contains(kept), block)
        }
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testJudgeCutsFallBackWhenMalformed() {
        XCTAssertEqual(Session.cuts("0.2,0.65"), [0.2, 0.65])
        XCTAssertEqual(Session.cuts("0.2"), [0.3, 0.6])
        XCTAssertEqual(Session.cuts(""), [0.3, 0.6])
        XCTAssertEqual(Session.yes([0.3, 0.1]), 0.75, accuracy: 1e-9)
        XCTAssertEqual(Session.yes([]), 0)
    }

    private func car(_ root: URL, _ embedder: ModernBertEmbedder) throws
        -> (note: Concept, made: [Float]) {
        let store = Store(root: root, embedder: embedder)
        _ = try store.write(id: "home/car", type: "Note", title: "Car",
                            description: "The user drives a 2014 Civic.",
                            tags: ["home"], body: "")
        store.load()
        store.keepsTokens = true
        let note = try XCTUnwrap(store.concept("home/car"))
        return (note, store.noteTokens(note))
    }

    func testTokenStatesAreKeptPerNoteAndPrunedWhenStale() throws {
        let embedder = try encoder()
        let root = temporaryRoot()
        let made = try car(root, embedder).made
        let folder = root.appendingPathComponent(
            Store.tokenFolderName(for: embedder.name))
        let stale = folder.appendingPathComponent("deadbeef.f16")
        try Data([0, 0]).write(to: stale)
        let again = Store(root: root, embedder: embedder)
        again.load()
        again.keepsTokens = true
        again.pruneTokens()
        XCTAssertEqual(again.buildTokens(limit: 1), 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path))
        let read = again.noteTokens(try XCTUnwrap(again.concept("home/car")))
        XCTAssertEqual(read.count, made.count)
        let worst = zip(read, made).map { pair in abs(pair.0 - pair.1) }.max()
        XCTAssertLessThan(worst ?? 1, 0.01)
        try? FileManager.default.removeItem(at: root)
    }

    func testABrokenTokenFileIsMadeAgain() throws {
        let embedder = try encoder()
        let root = temporaryRoot()
        let (note, made) = try car(root, embedder)
        let file = root.appendingPathComponent(
            Store.tokenFolderName(for: embedder.name))
            .appendingPathComponent(String(note.hash, radix: 16) + ".f16")
        let whole = try Data(contentsOf: file)
        for size in [0, 2, whole.count - 1] {
            try whole.prefix(size).write(to: file)
            let again = Store(root: root, embedder: embedder)
            again.load()
            again.keepsTokens = true
            XCTAssertEqual(again.noteTokens(note).count, made.count,
                           "a file of \(size) bytes was taken")
            XCTAssertEqual(try Data(contentsOf: file), whole)
        }
        try? FileManager.default.removeItem(at: root)
    }

    func testANoteInFlightDoesNotComeBackAfterForgetAll() async throws {
        let memories = try seeded()
        await memories.awaitOpen()
        let note = ConversationNote(conversation: UUID(), title: "Dog",
                                    asked: ["Where do I walk the dog?"],
                                    concludes: true)
        let keep = Task {
            await memories.keep(note, ConversationNote.parsed(
                "title: A walk with Biscuit\nfacts: walks Biscuit daily"),
                title: "Dog")
        }
        await Task.yield()
        memories.forgetAll(chats: [])
        _ = await keep.value
        XCTAssertTrue(memories.list.isEmpty, "an erased note is shown")
        XCTAssertNil(memories.note(detail: "person/pet-name"))
    }

    func testSwitchOffRecallsNothing() async throws {
        let memories = try seeded()
        memories.enabled = false
        await memories.awaitOpen()
        XCTAssertFalse(memories.isOpen)
        let off = await memories.recall("basil", also: [], pp: 400,
                                        excluding: [])
        XCTAssertNil(off)
        memories.enabled = true
        try? FileManager.default.removeItem(at: memories.root)
    }
}

@MainActor final class MemoryToolsTests: XCTestCase {

    private func opened() async throws -> Memories {
        guard let path = EncoderPack.path,
              let embedder = ModernBertEmbedder.load(ggufPath: path) else {
            throw XCTSkip("no encoder pack in the app container")
        }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("memtools-" + UUID().uuidString,
                                    isDirectory: true)
        let store = Store(root: root, embedder: embedder)
        _ = try store.write(id: "tech/wifi-mesh", type: "Note",
                            title: "The mesh wifi setup",
                            description: "Three TP-Link Deco X55 units wired "
                                + "back to the router.",
                            tags: ["tech"], body: "One per floor.")
        let memories = Memories(root: root)
        memories.enabled = true
        await memories.awaitOpen()
        return memories
    }

    private func called(_ m: Memories, _ name: String,
                        _ args: [ToolArg]) async -> String {
        await NoteTools(memories: m).execute(name, args).text
    }

    func testSearchReadCreateUpdateForget() async throws {
        let m = try await opened()
        let found = await called(m,
            MemoryTools.search, [ToolArg(name: "query", value: "Deco X55")])
        XCTAssertTrue(found.contains("tech/wifi-mesh"), found)
        XCTAssertFalse(found.contains("[unrelated]"), found)
        XCTAssertFalse(found.contains("none is about"), found)
        let foreign = await called(m,MemoryTools.search, [
            ToolArg(name: "query",
                    value: "explain dark matter and dark energy")])
        XCTAssertTrue(foreign.hasPrefix("none of the user's notes"), foreign)
        XCTAssertFalse(foreign.contains("wifi"), foreign)
        let read = await called(m,
            MemoryTools.read, [ToolArg(name: "id", value: "tech/wifi-mesh")])
        XCTAssertTrue(read.contains("One per floor."), read)
        let dup = await called(m,MemoryTools.create, [
            ToolArg(name: "id", value: "tech/wifi-mesh"),
            ToolArg(name: "type", value: "Note"),
            ToolArg(name: "title", value: "x"),
            ToolArg(name: "description", value: "y"),
            ToolArg(name: "body", value: "z")])
        XCTAssertTrue(dup.contains("already exists"), dup)
        let made = await called(m,MemoryTools.create, [
            ToolArg(name: "id", value: "garden/basil"),
            ToolArg(name: "type", value: "Note"),
            ToolArg(name: "title", value: "Growing basil"),
            ToolArg(name: "description", value: "Basil hates cold."),
            ToolArg(name: "tags", value: "garden, private"),
            ToolArg(name: "body", value: "Pinch weekly.")])
        XCTAssertTrue(made.contains("created garden/basil"), made)
        XCTAssertFalse(made.contains("draft"), made)
        let text = try String(contentsOf: m.root.appendingPathComponent(
            "garden/basil.md"), encoding: .utf8)
        XCTAssertFalse(text.contains("status: draft"), text)
        XCTAssertTrue(text.contains("generated: { by: model"), text)
        XCTAssertTrue(text.contains("tags: [garden, private]"), text)
        XCTAssertEqual(m.takeNoted().map { note in note.id },
                       ["garden/basil"])
        XCTAssertTrue(m.takeNoted().isEmpty)
        let restated = await called(m,MemoryTools.create, [
            ToolArg(name: "id", value: "tech/mesh-network"),
            ToolArg(name: "type", value: "Note"),
            ToolArg(name: "title", value: "Home mesh network"),
            ToolArg(name: "description", value: "Three TP-Link Deco X55 "
                    + "units wired back to the router."),
            ToolArg(name: "body", value: "One per floor.")])
        XCTAssertTrue(restated.contains("restates tech/wifi-mesh"), restated)
        XCTAssertNil(m.note(detail: "tech/mesh-network"))
        let gone = await called(m,
            MemoryTools.forget, [ToolArg(name: "id", value: "garden/basil")])
        XCTAssertTrue(gone.contains("retired garden/basil"), gone)
        let missing = await called(m,MemoryTools.update, [
            ToolArg(name: "id", value: "nope/never"),
            ToolArg(name: "type", value: "Note"),
            ToolArg(name: "title", value: "x"),
            ToolArg(name: "description", value: "y"),
            ToolArg(name: "body", value: "z")])
        XCTAssertTrue(missing.contains("no such note"), missing)
        try? FileManager.default.removeItem(at: m.root)
    }

    func testAReadOfALargeNoteStaysInsideTheReadingBudget() async throws {
        let m = try await opened()
        let most = ReadBudget().articleChars + 400
        await m.keepDocument(name: "Lease", text: String(
            repeating: "The lease runs to the end of June. ", count: 6000))
        let wide = await called(m,
            MemoryTools.read, [ToolArg(name: "id", value: "docs/lease")])
        XCTAssertLessThanOrEqual(wide.count, most, "one line of 210 KB")
        await m.keepDocument(name: "Rules", text: (1...5000).map { n in
            "Line \(n) of the long list of rules."
        }.joined(separator: "\n"))
        let tall = await called(m,MemoryTools.read, [
            ToolArg(name: "id", value: "docs/rules"),
            ToolArg(name: "lines", value: "100000")])
        XCTAssertLessThanOrEqual(tall.count, most, "5000 lines in one call")
        XCTAssertTrue(tall.contains(MemoryTools.read + " docs/rules line="),
                      String(tall.suffix(200)))
        try? FileManager.default.removeItem(at: m.root)
    }

    func testNoToolThatWritesIsOfferedUnlessAsked() async throws {
        let m = try await opened()
        let reads = NoteTools(memories: m, writes: false).tools
        XCTAssertEqual(reads.map { tool in tool.name },
                       [MemoryTools.search, MemoryTools.grep,
                        MemoryTools.read])
        let all = NoteTools(memories: m).tools
        XCTAssertEqual(all.map { tool in tool.name }, MemoryTools.names)
        XCTAssertFalse(Models.offersNoteTools)
        try? FileManager.default.removeItem(at: m.root)
    }

    func testUpdateReplacesTheNoteInPlace() async throws {
        let m = try await opened()
        let path = m.root.appendingPathComponent("tech/wifi-mesh.md")
        let updated = await called(m,MemoryTools.update, [
            ToolArg(name: "id", value: "tech/wifi-mesh"),
            ToolArg(name: "type", value: "Note"),
            ToolArg(name: "title", value: "The mesh wifi setup"),
            ToolArg(name: "description", value: "Four Deco X55 units."),
            ToolArg(name: "body", value: "One per floor and one in the "
                    + "garage.")])
        XCTAssertTrue(updated.contains("updated tech/wifi-mesh"), updated)
        let text = try String(contentsOf: path, encoding: .utf8)
        XCTAssertFalse(text.contains("status: draft"), text)
        XCTAssertFalse(text.contains("verified:"), text)
        XCTAssertEqual(text.components(separatedBy: "generated:").count, 2)
        XCTAssertTrue(text.contains("generated: { by: model"), text)
        XCTAssertTrue(text.contains("Four Deco X55 units."), text)
        XCTAssertEqual(m.takeNoted().map { note in note.id },
                       ["tech/wifi-mesh"])
        XCTAssertNotNil(m.note(detail: "tech/wifi-mesh"))
        try? FileManager.default.removeItem(at: m.root)
    }
}

@MainActor final class MemoryTrashTests: XCTestCase {

    private let source = UUID()

    private func opened() async throws -> Memories {
        guard let path = EncoderPack.path,
              let embedder = ModernBertEmbedder.load(ggufPath: path) else {
            throw XCTSkip("no encoder pack in the app container")
        }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("memtrash-" + UUID().uuidString,
                                    isDirectory: true)
        let store = Store(root: root, embedder: embedder)
        _ = try store.write(
            id: "tech/wifi-mesh", type: "Note", title: "The mesh wifi setup",
            description: "Three TP-Link Deco X55 units.", tags: ["tech"],
            body: "One per floor.",
            adding: ["sources:",
                     "  - resource: chatokf://conversation/"
                         + source.uuidString])
        _ = try store.write(
            id: "house/wiring", type: "Note", title: "The house wiring",
            description: "Cat6 to every floor.", tags: ["house", "private"],
            body: "The run feeds [the mesh setup](/tech/wifi-mesh.md) "
                + "upstairs.")
        let memories = Memories(root: root)
        memories.enabled = true
        await memories.awaitOpen()
        return memories
    }

    func testTrashCollapsesTheLinkAndRestorePutsItBack() async throws {
        let m = try await opened()
        let wiring = m.root.appendingPathComponent("house/wiring.md")
        XCTAssertEqual(m.list.count, 2)
        XCTAssertEqual(m.note(detail: "house/wiring")?.links,
                       ["tech/wifi-mesh"])
        await m.trash("tech/wifi-mesh")
        XCTAssertEqual(m.list.map { row in row.id }, ["house/wiring"])
        XCTAssertEqual(m.trashed.map { row in row.id }, ["tech/wifi-mesh"])
        XCTAssertNil(m.note(detail: "tech/wifi-mesh"))
        let gone = await m.recall("Deco X55", also: [], pp: 400,
                                  excluding: [])
        XCTAssertFalse(gone?.ids.contains("tech/wifi-mesh") ?? false)
        var text = try String(contentsOf: wiring, encoding: .utf8)
        XCTAssertTrue(text.contains("feeds the mesh setup upstairs."), text)
        XCTAssertFalse(text.contains("wifi-mesh.md"), text)
        XCTAssertEqual(m.note(detail: "house/wiring")?.links, [])
        await m.restore("tech/wifi-mesh")
        XCTAssertEqual(m.trashed.count, 0)
        XCTAssertNotNil(m.note(detail: "tech/wifi-mesh"))
        text = try String(contentsOf: wiring, encoding: .utf8)
        XCTAssertTrue(
            text.contains("[the mesh setup](/tech/wifi-mesh.md)"), text)
        XCTAssertEqual(m.note(detail: "house/wiring")?.links,
                       ["tech/wifi-mesh"])
        try? FileManager.default.removeItem(at: m.root)
    }

    func testDeleteForeverAndEmptyTrashLeaveNoFile() async throws {
        let m = try await opened()
        await m.trash("tech/wifi-mesh")
        let kept = m.root.appendingPathComponent(
            Memories.trashFolder + "/tech/wifi-mesh.md")
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path))
        await m.deleteForever("tech/wifi-mesh")
        XCTAssertFalse(FileManager.default.fileExists(atPath: kept.path))
        XCTAssertEqual(m.trashed.count, 0)
        await m.trash("house/wiring")
        XCTAssertEqual(m.trashed.count, 1)
        await m.emptyTrash()
        XCTAssertEqual(m.trashed.count, 0)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: m.root.appendingPathComponent(
                Memories.trashFolder).path))
        XCTAssertTrue(m.list.isEmpty)
        try? FileManager.default.removeItem(at: m.root)
    }

    func testARestoreReplacesAFileThatTookTheId() async throws {
        let m = try await opened()
        let fm = FileManager.default
        let live = m.root.appendingPathComponent("tech/wifi-mesh.md")
        let kept = m.root.appendingPathComponent(
            Memories.trashFolder + "/tech/wifi-mesh.md")
        await m.trash("tech/wifi-mesh")
        try fm.createDirectory(at: live.deletingLastPathComponent(),
                               withIntermediateDirectories: true)
        try "---\ntype: Note\ntitle: Another mesh\n---\n\nTwo units.\n"
            .write(to: live, atomically: true, encoding: .utf8)
        await m.restore("tech/wifi-mesh")
        XCTAssertEqual(m.trashed.count, 0)
        XCTAssertFalse(fm.fileExists(atPath: kept.path),
                       "the trashed file stays with no entry that names it")
        XCTAssertEqual(m.note(detail: "tech/wifi-mesh")?.body,
                       "One per floor.")
        try? fm.removeItem(at: m.root)
    }

    func testADeleteErasesTheTitleFromTheLog() async throws {
        let m = try await opened()
        let log = m.root.appendingPathComponent("log.md")
        var text = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(text.contains("The mesh wifi setup"), text)
        await m.trash("tech/wifi-mesh")
        await m.deleteForever("tech/wifi-mesh")
        text = try String(contentsOf: log, encoding: .utf8)
        XCTAssertFalse(text.contains("mesh wifi"), text)
        XCTAssertTrue(text.contains("The house wiring"), text)
        await m.trash("house/wiring")
        await m.emptyTrash()
        text = try String(contentsOf: log, encoding: .utf8)
        XCTAssertFalse(text.contains("house wiring"), text)
        try? FileManager.default.removeItem(at: m.root)
    }

    func testRowsCarryTheAreaThePrivateTagAndTheSourceChat() async throws {
        let m = try await opened()
        let wiring = m.list.first { row in row.id == "house/wiring" }
        let mesh = m.list.first { row in row.id == "tech/wifi-mesh" }
        XCTAssertEqual(wiring?.area, "house")
        XCTAssertEqual(wiring?.isPrivate, true)
        XCTAssertEqual(mesh?.isPrivate, false)
        XCTAssertEqual(mesh?.source, source)
        XCTAssertNil(wiring?.source)
        XCTAssertEqual(m.notes(from: source).map { row in row.id },
                       ["tech/wifi-mesh"])
        XCTAssertEqual(m.notes(from: UUID()).count, 0)
        try? FileManager.default.removeItem(at: m.root)
    }

    func testTrashSurvivesAReopenAndAreasGroupEveryNote() async throws {
        let m = try await opened()
        await m.trash("tech/wifi-mesh")
        m.reopen()
        await m.awaitOpen()
        XCTAssertEqual(m.trashed.map { row in row.id }, ["tech/wifi-mesh"])
        XCTAssertEqual(m.list.map { row in row.id }, ["house/wiring"])
        let areas = Sidebar.byArea(m.list).map { group in group.area }
        XCTAssertEqual(areas, ["house"])
        XCTAssertEqual(Sidebar.areaTitle("house"), "House")
        XCTAssertEqual(Sidebar.areaTitle("."), "Loose")
        try? FileManager.default.removeItem(at: m.root)
    }

    func testSearchRanksTheTitleOverTheDescription() async throws {
        let m = try await opened()
        XCTAssertTrue(MemorySearch.active("mesh"))
        XCTAssertFalse(MemorySearch.active("m"))
        XCTAssertEqual(MemorySearch.rank(m.list, "mesh").map { r in r.id },
                       ["tech/wifi-mesh"])
        XCTAssertEqual(MemorySearch.rank(m.list, "cat6").map { r in r.id },
                       ["house/wiring"])
        XCTAssertEqual(MemorySearch.rank(m.list, "private").map { r in r.id },
                       ["house/wiring"])
        XCTAssertTrue(MemorySearch.rank(m.list, "zzzz").isEmpty)
        try? FileManager.default.removeItem(at: m.root)
    }
}

@MainActor final class EpisodeTests: XCTestCase {

    static let clean = """
        title: Nadia makes pancakes without buttermilk for Owen
        asked: How to replace buttermilk with milk and bottled lemon juice
        decided: Use 2 tablespoons of lemon juice in 2 cups of 2% milk
        done: Nadia made pancakes for the family
        people: Owen Brandt, her boyfriend
        things: bottled lemon juice
        numbers: 2 cups of buttermilk
        cue: Nadia is out of buttermilk again
        """

    static let messy = """
        Sure! Here is the note:

        **Title:** Car repair at the shop: the Honda Civic
        - Asked : what the brake noise means
        * DECIDED: take the car in on Friday
          1. planned:   repair on 2026-03-06, as said "Friday"
        done:
        cues: the brakes squeak again
        Some trailing sentence with no label.
        \u{2022} Numbers: about 128,000 miles
        ```
        """

    func testAnEpisodeKeepsEachLabelledLineAndDropsTheCue() {
        let lines = ConversationNote.parsed(EpisodeTests.clean)
        XCTAssertEqual(lines.map { line in line.label },
                       ["title", "asked", "decided", "done", "people",
                        "things", "numbers"])
        XCTAssertEqual(lines[2].text,
                       "Use 2 tablespoons of lemon juice in 2 cups of 2% milk")
        XCTAssertEqual(ConversationNote.titled(lines, or: "x"),
                       "Nadia makes pancakes without buttermilk for Owen")
        XCTAssertTrue(ConversationNote.informs(lines))
    }

    func testAMessyAnswerKeepsItsLabelsInAnyCaseAndMarkup() {
        let lines = ConversationNote.parsed(EpisodeTests.messy)
        XCTAssertEqual(ConversationNote.body(lines), """
            title: Car repair at the shop: the Honda Civic
            asked: what the brake noise means
            decided: take the car in on Friday
            planned: repair on 2026-03-06, as said "Friday"
            numbers: about 128,000 miles
            """)
    }

    func testFillerAndBareRolesAreDropped() {
        let lines = ConversationNote.parsed("""
            title: A question about tides
            asked: why the tide is high twice a day
            decided: None
            planned: no specific plans
            people: User, Assistant
            numbers: not mentioned
            things: N/A
            """)
        XCTAssertEqual(lines.map { line in line.label }, ["title", "asked"])
        XCTAssertFalse(ConversationNote.informs(lines),
                       "a note of a bare question is not kept")
        let looked = ConversationNote.parsed(
            "title: Tides\nasked: why\ndecided: the notes do not say\n"
            + "done: the assistant searched the notes")
        XCTAssertFalse(ConversationNote.informs(looked),
                       "what was decided or done alone is not kept")
        let named = ConversationNote.parsed("people: the user and Owen")
        XCTAssertEqual(named.count, 1)
    }

    func testAnEpisodeInRussianKeepsItsText() {
        let said = "\u{041D}\u{0430}\u{0434}\u{044F} \u{0441}\u{043F}\u{0435}"
            + "\u{043A}\u{043B}\u{0430} \u{0431}\u{043B}\u{0438}\u{043D}"
            + "\u{044B}"
        let lines = ConversationNote.parsed("title: " + said + "\nfacts: "
                                            + said)
        XCTAssertEqual(lines.map { line in line.text }, [said, said])
        XCTAssertTrue(ConversationNote.informs(lines))
    }

    private func local(day: Int, hour: Int) -> Date {
        Calendar.current.date(from: DateComponents(
            year: 2026, month: 11, day: day, hour: hour))!
    }

    func testARecalledNoteSaysWhenItWasNotedAndChanged() {
        let iso = ISO8601DateFormatter()
        let made = local(day: 3, hour: 8)
        let changed = local(day: 20, hour: 8)
        let now = local(day: 29, hour: 18)
        let note = Concept(
            id: "home/sourdough", path: URL(fileURLWithPath: "/x.md"),
            type: "Note", title: "Sourdough starter",
            description: "The user keeps a sourdough starter.", tags: [],
            status: "", staleAfter: nil, generatedBy: "m", verifiers: [],
            generatedAt: made,
            extraFrontmatter: ["changed: " + iso.string(from: changed)],
            body: "", links: [], hash: 0)
        XCTAssertEqual(Memories.dated(note, now: now),
                       " (noted 3 November 2026, 26 days ago; changed "
                       + "20 November 2026, 9 days ago)")
        XCTAssertEqual(Memories.ago(now, now), "today")
        XCTAssertTrue(Flags.todayLine(now).hasPrefix("[Sunday, "
                                                     + "29 November 2026"))
    }

    private func episode(_ id: String, day: Int, changed: Int? = nil,
                         _ body: String) -> Concept {
        let stamp = changed.map { later in
            "changed: " + Store.iso.string(from: local(day: later, hour: 8))
        }
        return Concept(
            id: id, path: URL(fileURLWithPath: "/" + id + ".md"),
            type: ConversationNote.type, title: "Garlic",
            description: "", tags: [], status: "", staleAfter: nil,
            generatedBy: "m", verifiers: [],
            generatedAt: local(day: day, hour: 8),
            extraFrontmatter: stamp.map { line in [line] } ?? [],
            body: body, links: [], hash: 0)
    }

    func testTheLatestNoteIsTheOneThatChangedLast() {
        let corrected = episode(
            "chat/aaaa0000", day: 3, changed: 28,
            "title: The car is a Civic\nfacts: sold the Golf for a Civic")
        let between = episode(
            "chat/bbbb0000", day: 26,
            "title: The car is a Golf\nfacts: drives a Golf")
        let block = Memories.recall(of: [between, corrected], pp: 400).block
        let first = block.range(of: "The car is a Civic")?.lowerBound
        let second = block.range(of: "The car is a Golf")?.lowerBound
        XCTAssertLessThan(first ?? block.endIndex, second ?? block.startIndex,
                          "the note that changed last rides first: " + block)
        XCTAssertTrue(block.contains("(latest): The car is a Civic"), block)
        XCTAssertTrue(Memories.episode(corrected, latest: true,
                                       now: local(day: 29, hour: 18))
            .hasPrefix("- 3 November 2026, 26 days ago; changed "
                       + "28 November 2026, yesterday (latest): "))
        let hits = [between, corrected].map { note in
            Hit(concept: note, score: 0.5, relevance: 0.5, terms: [])
        }
        XCTAssertEqual(Memories.freshestFirst(hits).first?.concept.id,
                       corrected.id)
    }

    func testAQuestionWithNoSpacesIsSplitIntoItsClauses() {
        XCTAssertEqual(
            Memories.clauses("\u{6211}\u{7684}\u{732B}\u{53EB}\u{4EC0}\u{4E48}"
                + "\u{540D}\u{5B57}\u{FF0C}\u{6211}\u{505A}\u{4EC0}\u{4E48}"
                + "\u{5DE5}\u{4F5C}\u{FF1F}"),
            ["\u{6211}\u{7684}\u{732B}\u{53EB}\u{4EC0}\u{4E48}\u{540D}"
                + "\u{5B57}",
             "\u{6211}\u{505A}\u{4EC0}\u{4E48}\u{5DE5}\u{4F5C}"])
    }

    func testAnEpisodeRidesWithItsDayAndAgeAndTheNewestIsMarked() {
        let older = episode(
            "chat/aaaa0000", day: 3,
            "title: Planting garlic\ndone: planted three rows\n"
                + "things: a hoe")
        let newer = episode("chat/bbbb0000", day: 26,
                            "title: Garlic sprouts\ndone: the garlic came up.")
        let now = local(day: 29, hour: 18)
        XCTAssertEqual(Memories.episode(older, latest: false, now: now),
                       "- 3 November 2026, 26 days ago: Planting garlic. "
                       + "planted three rows.\n")
        let block = Memories.recall(of: [older, newer], pp: 400).block
        let first = block.range(of: "Garlic sprouts")?.lowerBound
        let second = block.range(of: "Planting garlic")?.lowerBound
        XCTAssertNotNil(first)
        XCTAssertLessThan(first ?? block.endIndex, second ?? block.startIndex,
                          "newest first")
        XCTAssertTrue(block.contains("ago (latest): Garlic sprouts"), block)
    }

    func testAQuestionIsSplitIntoItsClauses() {
        XCTAssertEqual(MemoryTools.slug("User's cat", words: 6), "users-cat")
        XCTAssertEqual(
            Memories.clauses("What is my cat called, and what do I do for "
                             + "a living?"),
            ["What is my cat called", "what do I do for a living"])
        XCTAssertEqual(Memories.clauses("What is my cat called?"), [])
    }

}

@MainActor final class ConversationNoteTests: XCTestCase {

    func testAPromptWithNoSpacesCounts() {
        let said = ["\u{6211}\u{7684}\u{72D7}\u{53EB}\u{5C0F}\u{767D}"
                        + "\u{FF0C}\u{6628}\u{5929}\u{751F}\u{75C5}"
                        + "\u{4E86}",
                    "\u{59B9}\u{306F}\u{6771}\u{4EAC}\u{3067}\u{50CD}"
                        + "\u{3044}\u{3066}\u{3044}\u{307E}\u{3059}"]
        XCTAssertEqual(ConversationNote.asked(said, samples: []), said)
        XCTAssertEqual(ConversationNote.asked(["\u{4F60}\u{597D}"],
                                              samples: []), [],
                       "a greeting of one word counts for nothing")
    }

    func testALongPromptCountsAndIsCutInPieces() {
        let long = String(repeating: "word ", count: 100) + "end"
        let asked = ConversationNote.asked([long], samples: [])
        XCTAssertEqual(asked, [long])
        let pieces = ConversationNote.pieces(long)
        XCTAssertEqual(pieces.count, 3)
        XCTAssertEqual(pieces.joined(separator: " "), long)
        XCTAssertTrue(pieces.allSatisfy { piece in
            piece.count <= ConversationNote.pieceLimit
        })
        XCTAssertEqual(ConversationNote.pieces("How are you?"),
                       ["How are you?"])
    }

    func testOnlyRealPromptsAreKept() {
        let sample = "Tell me a story about this picture"
        let asked = ConversationNote.asked(
            ["Hi there.", "What should  I cook\ntonight?", sample,
             "How long do I roast a chicken?"], samples: [sample])
        XCTAssertEqual(asked, ["What should I cook tonight?",
                               "How long do I roast a chicken?"])
        let many = (1...20).map { n in "question number \(n) please" }
        XCTAssertEqual(ConversationNote.asked(many, samples: []).count, 12)
        XCTAssertEqual(ConversationNote.asked(many, samples: []).last,
                       "question number 20 please")
    }

    func testAPromptWithNoSpacesIsCutInPieces() {
        let long = String(
            repeating: "\u{6211}\u{5728}\u{94F6}\u{884C}\u{5DE5}\u{4F5C}"
                + "\u{FF0C}\u{5DF2}\u{7ECF}\u{4E94}\u{5E74}\u{4E86}\u{3002}",
            count: 80)
        let pieces = ConversationNote.pieces(long)
        XCTAssertEqual(pieces.joined(), long)
        XCTAssertGreaterThan(pieces.count, 5, "1040 characters in one piece")
        XCTAssertTrue(pieces.allSatisfy { piece in
            piece.count <= ConversationNote.pieceLimit
        })
    }

    func testWordsAndQuestionMarksFollowTheRulesOfUnicode() {
        let bank = "\u{94F6}\u{884C}"
        let work = "\u{5DE5}\u{4F5C}"
        XCTAssertEqual(ConversationNote.wordList(bank + work), [bank, work])
        XCTAssertEqual(ConversationNote.wordList("How are you?"),
                       ["How", "are", "you"])
        XCTAssertEqual(ConversationNote.words(
            "\u{91CF}\u{5B50}\u{8BA1}\u{7B97}\u{5165}\u{95E8}"), 3)
        for mark in ["?", "\u{FF1F}", "\u{061F}", "\u{037E}"] {
            XCTAssertTrue(ConversationNote.asks(bank + mark + " " + work))
            XCTAssertTrue(ConversationNote.endsAsked(bank + mark))
        }
        XCTAssertFalse(ConversationNote.asks("one; two."))
        XCTAssertFalse(ConversationNote.endsAsked("is it? yes."))
    }

    private func opened() async throws -> Memories {
        guard EncoderPack.onDisk else {
            throw XCTSkip("no encoder pack in the app container")
        }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("episode-" + UUID().uuidString,
                                    isDirectory: true)
        let memories = Memories(root: root)
        memories.enabled = true
        await memories.awaitOpen()
        return memories
    }

    private func roast(_ chat: UUID = UUID()) -> ConversationNote {
        ConversationNote(
            conversation: chat, title: "Roast chicken",
            asked: ["How long do I roast a chicken?"], concludes: true)
    }

    private static let roasted = ConversationNote.parsed(
        "title: Roasting a chicken for Sunday\n"
        + "asked: how long to roast a chicken\n"
        + "numbers: 90 minutes at 200 degrees")

    func testATrashedEpisodeIsNotWrittenAgainUntilItIsRestored()
        async throws {
        let memories = try await opened()
        let note = roast()
        let id = ConversationNote.id(note.conversation)
        let lines = ConversationNoteTests.roasted
        let first = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertTrue(first)
        await memories.trash(id)
        let again = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertFalse(again, "the next turn wrote a trashed note again")
        XCTAssertTrue(memories.list.isEmpty)
        XCTAssertEqual(memories.trashed.map { row in row.id }, [id])
        await memories.restore(id)
        XCTAssertEqual(memories.list.map { row in row.id }, [id])
        let later = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertTrue(later, "a restored note takes the next turn")
        await memories.trash(id)
        await memories.deleteForever(id)
        let erased = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertFalse(erased, "a chat wrote its erased note again")
        XCTAssertTrue(memories.list.isEmpty)
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testADeletedChatTakesTheNoteOfEachPartWithIt() async throws {
        let memories = try await opened()
        let chat = UUID()
        let other = roast()
        let lines = ConversationNoteTests.roasted
        let ids = (1 ... 3).map { part in
            ConversationNote.id(chat, part: part)
        }
        for part in 1 ... 3 {
            _ = await memories.keep(ConversationNote(
                conversation: chat, title: "Roast chicken",
                asked: ["How long do I roast a chicken?"], concludes: true,
                part: part), lines, title: "Roast chicken")
        }
        _ = await memories.keep(other, lines, title: "Roast chicken")
        let session = Session(modelName: "parts-test", systemPrompt: "",
                              memories: memories)
        let written = memories.list.map { row in row.id }.sorted()
        await session.trashed(chat)
        let left = memories.list.map { row in row.id }
        let binned = memories.trashed.map { row in row.id }.sorted()
        await session.restored(chat)
        let back = memories.list.map { row in row.id }.sorted()
        await session.trashed(chat)
        await session.deleted(chat)
        let gone = ids.filter { id in
            FileManager.default.fileExists(atPath: memories.root
                .appendingPathComponent(Memories.trashFolder)
                .appendingPathComponent(id + ".md").path)
        }
        XCTAssertEqual(written, (ids + [other.id]).sorted())
        XCTAssertEqual(left, [other.id], "a part of a trashed chat stayed")
        XCTAssertEqual(binned, ids)
        XCTAssertEqual(back, written)
        XCTAssertTrue(memories.trashed.isEmpty)
        XCTAssertEqual(memories.list.map { row in row.id }, [other.id])
        XCTAssertEqual(gone, [])
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testAChatFromBeforeForgetEverythingWritesNoNote() async throws {
        let memories = try await opened()
        let note = roast()
        let lines = ConversationNoteTests.roasted
        let first = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertTrue(first)
        memories.forgetAll(chats: [])
        await memories.awaitOpen()
        XCTAssertTrue(memories.isOpen)
        XCTAssertTrue(memories.list.isEmpty)
        let again = await memories.keep(note, lines, title: "Roast chicken")
        XCTAssertFalse(again, "the open chat wrote its content from before")
        XCTAssertTrue(memories.list.isEmpty)
        let fresh = await memories.keep(roast(), lines, title: "Roast")
        XCTAssertTrue(fresh, "a chat from after the forget keeps its note")
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testALaterPartOfAForgottenChatWritesNoNote() async throws {
        let memories = try await opened()
        let chat = UUID()
        let head = ConversationNote.id(chat)
        let lines = ConversationNoteTests.roasted
        memories.forgetAll(chats: [chat])
        await memories.awaitOpen()
        let later = ConversationNote(
            conversation: chat, title: "Roast chicken",
            asked: ["How long do I roast a chicken?"], concludes: true,
            part: 2)
        let kept = await memories.keep(later, lines, title: "Roast chicken")
        XCTAssertFalse(kept, "part 2 of a forgotten chat wrote a note")
        XCTAssertTrue(memories.list.isEmpty)
        XCTAssertTrue(ConversationNote.barred(head + "-3", [head]))
        XCTAssertFalse(ConversationNote.barred(head + "-3", [head + "-2"]))
        XCTAssertFalse(ConversationNote.barred(
            ConversationNote.id(UUID(), part: 2), [head]))
        try? FileManager.default.removeItem(at: memories.root)
    }

    func testASavedChatThatNeverHadANoteWritesNoneAfterForgetEverything()
        async throws {
        let first = try await opened()
        let note = roast()
        let lines = ConversationNoteTests.roasted
        first.forgetAll(chats: [note.conversation])
        await first.awaitOpen()
        let relaunched = Memories(root: first.root)
        relaunched.enabled = true
        await relaunched.awaitOpen()
        let resumed = await relaunched.keep(note, lines, title: "Roast")
        XCTAssertFalse(resumed, "a chat from before wrote its old content")
        XCTAssertTrue(relaunched.list.isEmpty)
        let fresh = await relaunched.keep(roast(), lines, title: "Roast")
        XCTAssertTrue(fresh, "a chat from after the forget keeps its note")
        try? FileManager.default.removeItem(at: first.root)
    }

    func testTheEpisodeIsRewrittenInPlaceAndRecalledFromOtherChats()
        async throws {
        let memories = try await opened()
        let root = memories.root
        let chat = UUID()
        let id = ConversationNote.id(chat)
        let note = roast(chat)
        let bare = await memories.keep(note, ConversationNote.parsed(
            "title: Roast chicken\nasked: how long to roast a chicken"),
            title: "Roast chicken")
        XCTAssertFalse(bare, "a bare question writes no note")
        XCTAssertTrue(memories.list.isEmpty)
        let first = await memories.keep(note, ConversationNote.parsed(
            "title: Roasting a chicken for Sunday\n"
            + "asked: how long to roast a chicken\n"
            + "numbers: 90 minutes at 200 degrees"), title: "Roast chicken")
        XCTAssertTrue(first)
        XCTAssertEqual(memories.list.map { row in row.id }, [id])
        XCTAssertEqual(memories.list.first?.source, chat)
        _ = await memories.keep(note, ConversationNote.parsed(
            "title: Roasting a chicken for Sunday\n"
            + "asked: how long to roast a chicken\n"
            + "numbers: 90 minutes at 200 degrees\n"
            + "done: rested it for ten minutes"), title: "Roast chicken")
        XCTAssertEqual(memories.list.count, 1, "one note per conversation")
        let text = try String(
            contentsOf: root.appendingPathComponent(id + ".md"),
            encoding: .utf8)
        XCTAssertTrue(text.contains("type: Episode"), text)
        XCTAssertTrue(text.contains("title: Roasting a chicken for Sunday"),
                      text)
        XCTAssertTrue(text.contains("done: rested it for ten minutes"), text)
        XCTAssertEqual(text.components(separatedBy: "generated:").count, 2)
        let elsewhere = await memories.recall(
            "how long to roast a chicken", also: [], pp: 400, excluding: [])
        XCTAssertEqual(elsewhere?.ids, [id])
        XCTAssertTrue(elsewhere?.block.contains(
            ", today: Roasting a chicken for Sunday.") == true,
            elsewhere?.block ?? "")
        let within = await memories.recall(
            "how long to roast a chicken", also: [], pp: 400, excluding: [id])
        XCTAssertNil(within)
        let other = ConversationNote(
            conversation: UUID(), title: "Chicken again",
            asked: ["How long was that chicken?"], concludes: true)
        let echo = await memories.keep(other, ConversationNote.parsed(
            "title: Chicken roasting time\n"
            + "asked: how long was the chicken\n"
            + "numbers: 90 minutes at 200 degrees"), title: "Chicken again",
            recalled: [id])
        XCTAssertFalse(echo, "a line copied from a recalled note is no news")
        XCTAssertEqual(memories.list.count, 1)
        await memories.trash(id)
        XCTAssertTrue(memories.list.isEmpty)
        try? FileManager.default.removeItem(at: root)
    }
}
