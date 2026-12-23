import XCTest
@testable import Chat

final class ParkingTests: XCTestCase {

    func testRefusalNamesTheRuleThatFailed() {
        let budget = ParkBudget(free: 100 << 30, ram: 24 << 30)
        XCTAssertNil(budget.refusal(for: 3 << 30))
        let tight = ParkBudget(free: 4 << 30, ram: 24 << 30)
        XCTAssertTrue(tight.refusal(for: 2 << 30)!.contains("free on disk"))
        let phone = ParkBudget(free: 100 << 30, ram: 8 << 30)
        XCTAssertNil(phone.refusal(for: 1 << 30))
        XCTAssertTrue(phone.refusal(for: 1300 << 20)!.contains("memory"))
    }

    func testTheKnobDropsOnlyAQuickTextReplay() {
        XCTAssertEqual(Session.parkRefusal(
            committed: 0, attached: true, resumable: true, soft: false,
            replaySeconds: 1, budget: nil), "nothing committed")
        XCTAssertEqual(Session.parkRefusal(
            committed: 900, attached: true, resumable: true, soft: false,
            replaySeconds: 6, budget: nil), "replays in 6s")
        XCTAssertNil(Session.parkRefusal(
            committed: 900, attached: true, resumable: false, soft: false,
            replaySeconds: 6, budget: nil))
        XCTAssertNil(Session.parkRefusal(
            committed: 900, attached: true, resumable: true, soft: true,
            replaySeconds: 6, budget: nil))
        XCTAssertNil(Session.parkRefusal(
            committed: 3000, attached: true, resumable: true, soft: false,
            replaySeconds: 18, budget: nil))
        XCTAssertEqual(Session.parkRefusal(
            committed: 3000, attached: true, resumable: true, soft: false,
            replaySeconds: 18, budget: "over a quarter"), "over a quarter")
    }

    func testAParkKeepsItsOwnTargetAsTheListingSpellsIt() throws {
        let fm = FileManager.default
        let top = fm.temporaryDirectory.appendingPathComponent(
            "parking-" + UUID().uuidString, isDirectory: true)
        let real = top.appendingPathComponent("real", isDirectory: true)
        try fm.createDirectory(
            at: real.appendingPathComponent("parked", isDirectory: true),
            withIntermediateDirectories: true)
        let link = top.appendingPathComponent("link")
        try fm.createSymbolicLink(atPath: link.path,
                                  withDestinationPath: real.path)
        let base = link.appendingPathComponent("parked", isDirectory: true)
        let mine = base.appendingPathComponent(
            UUID().uuidString + ".model.rev", isDirectory: true)
        let other = base.appendingPathComponent(
            UUID().uuidString + ".model.rev", isDirectory: true)
        try fm.createDirectory(at: mine, withIntermediateDirectories: true)
        try fm.createDirectory(at: other, withIntermediateDirectories: true)
        let found = try fm.contentsOfDirectory(
            at: base, includingPropertiesForKeys: [.isDirectoryKey])
        XCTAssertFalse(found.contains(mine))
        let dropped = Session.strangers(found, keeping: [mine, mine])
        XCTAssertEqual(dropped.map { url in url.lastPathComponent },
                       [other.lastPathComponent])
        XCTAssertEqual(Session.strangers(found, keeping: [mine, nil]).count,
                       1)
        try fm.removeItem(at: top)
    }

    @MainActor func testNoResumeIsPlannedWithNoModelLoaded() async throws {
        let session = Session(modelName: "park-test", systemPrompt: "")
        let id = UUID()
        let state = Session.parkURL(id, "park-test")
        try FileManager.default.createDirectory(
            at: state, withIntermediateDirectories: true)
        let plan = await session.resumePlan(id, [])
        if case .parked = plan {
            XCTFail("a resume is planned and no model can take it")
        }
        let resumed = await session.resumeParked(
            id, [], Session.SessionConfig(
                thinking: false, reasoningEffortRaw: "medium",
                reasoningEffortSlot: 1, thinkTokenCap: 200)) { _ in }
        XCTAssertEqual(resumed, .unavailable)
        XCTAssertTrue(FileManager.default.fileExists(atPath: state.path),
                      "a good state was deleted for want of a model")
        try? FileManager.default.removeItem(at: state)
    }

    @MainActor func testAnErasedModelLeavesNoStateOfItsChats() throws {
        let fm = FileManager.default
        let name = "erase-test"
        let live = Session.liveDir(name)
        let parked = Session.parkURL(UUID(), name)
        let other = Session.parkURL(UUID(), "erase-test-2")
        for dir in [live, parked, other] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        Session.erase(name)
        XCTAssertFalse(fm.fileExists(atPath: live.path),
                       "the live state of an erased model stays on disk")
        XCTAssertFalse(fm.fileExists(atPath: parked.path))
        XCTAssertTrue(fm.fileExists(atPath: other.path),
                      "the state of another model was erased")
        try fm.removeItem(at: other)
    }

    @MainActor func testARemovalThatStopsEarlyLeavesTheWeights() throws {
        let fm = FileManager.default
        let name = "erase-step-test"
        let weights = Bundle.modelStore().appendingPathComponent(name)
        let live = Session.liveDir(name)
        let cook = Session.precookDir.appendingPathComponent(
            name + ".local.0123456789abcdef", isDirectory: true)
        for dir in [weights, live, cook] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        let parked = Session.parkURL(UUID(), name)
        try fm.createDirectory(at: parked, withIntermediateDirectories: true)
        Session.eraseTraces(of: name)
        XCTAssertTrue(fm.fileExists(atPath: weights.path),
                      "the weights went before the cooks and the states")
        XCTAssertFalse(fm.fileExists(atPath: live.path))
        XCTAssertFalse(fm.fileExists(atPath: parked.path))
        XCTAssertFalse(fm.fileExists(atPath: cook.path))
        try fm.createDirectory(at: live, withIntermediateDirectories: true)
        Session.erase(name)
        XCTAssertFalse(fm.fileExists(atPath: weights.path))
        XCTAssertFalse(fm.fileExists(atPath: live.path),
                       "a second removal left a state of the model")
    }

    func testAParkKeepsTheConversationBeingOpened() {
        let base = URL(fileURLWithPath: "/tmp/parked", isDirectory: true)
        let leaving = base.appendingPathComponent("A.model.rev")
        let opening = base.appendingPathComponent("B.model.rev")
        let other = base.appendingPathComponent("C.model.rev")
        let found = [leaving, opening, other]
        XCTAssertEqual(Session.parkDrops(found, parking: leaving, live: nil,
                                         opening: opening, resumable: false),
                       [other])
        XCTAssertEqual(Session.parkDrops(found, parking: leaving, live: nil,
                                         opening: nil, resumable: false),
                       [opening, other])
        XCTAssertEqual(Session.parkDrops(found, parking: leaving, live: nil,
                                         opening: opening, resumable: true),
                       [])
    }
}
