import XCTest
@testable import Chat
@testable import ChatOKF
@testable import LLM

@MainActor final class DownloadsTests: XCTestCase {

    func testTheCardsAreBonsaiLargestFirstThenGemma() {
        let offered = ["gemma-4-E4B", "Ternary-Bonsai-2-2B",
                       "Ternary-Bonsai-2-9B", "gemma-4-12B",
                       "Ternary-Bonsai-2.5-27B"]
        XCTAssertEqual(Models.cards(offered), [
            "Ternary-Bonsai-2.5-27B", "Ternary-Bonsai-2-9B",
            "Ternary-Bonsai-2-2B", "gemma-4-12B", "gemma-4-E4B"])
    }

    func testARetiredModelHasACardOnlyWhileItIsInUse() {
        let offered = ["Ternary-Bonsai-2-2B", "Ternary-Bonsai-1.7B"]
        XCTAssertEqual(Models.cards(offered), ["Ternary-Bonsai-2-2B"])
        XCTAssertEqual(Models.cards(offered, using: "Ternary-Bonsai-1.7B"),
                       ["Ternary-Bonsai-2-2B", "Ternary-Bonsai-1.7B"])
    }

    private let e2 = "gemma-4-E2B"
    private let e4 = "gemma-4-E4B"
    private let b2 = "Ternary-Bonsai-2-2B"

    func testAModelOnDiskThatNeedsMoreMemoryIsHidden() {
        let offer = Models.offer(gb: 4, phone: true, trials: false,
                                 held: [e2, e4])
        XCTAssertEqual(offer.listed, [b2, e2])
        XCTAssertEqual(offer.hidden, [e4], "Storage has no row to remove")
        XCTAssertEqual(offer.held, [e4, e2])
        XCTAssertEqual(offer.tier, [b2, e2])
        XCTAssertFalse(Models.cards(offer.listed).contains(e4))
        XCTAssertTrue(Models.beyond(offer.listed).contains(e4))
    }

    func testTheExperimentalFeaturesShowSuchAModelWithAWarning() {
        let offer = Models.offer(gb: 4, phone: true, trials: true,
                                 held: [e2, e4])
        XCTAssertEqual(offer.listed, [b2, e4, e2])
        XCTAssertEqual(offer.hidden, [])
        XCTAssertEqual(Models.cards(offer.listed), [b2, e4, e2])
        XCTAssertEqual(Models.caution(e4, gb: 4, phone: true),
                       Models.oversize)
        XCTAssertNil(Models.caution(e2, gb: 4, phone: true))
        XCTAssertNil(Models.caution(e4, gb: 7, phone: true))
        XCTAssertEqual(Models.fitting(offer.listed, gb: 4, phone: true),
                       [b2, e2], "a launch loads the model again")
    }

    func testAnOlderDownloadAndARetiredModelStayListed() {
        let old = "Ternary-Bonsai-1.7B"
        let offer = Models.offer(gb: 7, phone: true, trials: false,
                                 held: [e2, b2, old])
        XCTAssertEqual(offer.hidden, [])
        XCTAssertTrue(Set(offer.listed).isSuperset(of: [e2, b2, old]))
        XCTAssertEqual(Models.offer(gb: 3, phone: true, trials: false,
                                    held: [old]).hidden, [])
    }

    func testAMacHidesAModelBelowItsMemoryAndAPruneKeepsTheFile() {
        let q4 = "Qwen4-35B-A3B", old = "Ternary-Bonsai-2-27B"
        let small = Models.offer(gb: 16, phone: false, trials: false,
                                 held: [q4, e2])
        XCTAssertEqual(small.hidden, [q4])
        XCTAssertTrue(small.listed.contains(e2))
        let large = Models.offer(gb: 48, phone: false, trials: false,
                                 held: [q4, old])
        XCTAssertEqual(large.hidden, [])
        XCTAssertTrue(large.listed.contains(old), "a file on disk is hidden")
        let kept = Set(small.listed).union(small.held)
        XCTAssertEqual(Session.unavailable([q4, "stray"], offered: kept,
                                           keeping: []), ["stray"])
    }

    func testTheModelsBeyondThisDeviceRunSmallestFirst() {
        let beyond = Models.beyond(["Ternary-Bonsai-2-2B", "gemma-4-E2B"])
        let sizes = beyond.map { name in
            ModelCatalog.source(name)?.bytes ?? 0
        }
        XCTAssertFalse(beyond.isEmpty)
        XCTAssertEqual(sizes, sizes.sorted())
        XCTAssertFalse(beyond.contains("Ternary-Bonsai-2-2B"))
        XCTAssertTrue(beyond.contains("Ternary-Bonsai-2.5-27B"))
    }

    func testEveryShownModelHasItsOwnLine() {
        let lines = Models.shown.map { name in Models.blurb(name) }
        XCTAssertEqual(Set(lines).count, Models.shown.count)
        XCTAssertFalse(lines.contains(Models.blurb("Ternary-Bonsai-1.7B")))
    }

    func testABackgroundPieceBelongsToOneFile() {
        let root = FileManager.default.urls(
            for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let four = root.appendingPathComponent("models/a/four.ggxf.part")
        let nine = root.appendingPathComponent("models/b/nine.ggxf.part")
        let piece = Relay.stamp(HubFetch.piece(four, 33_554_432))
        XCTAssertTrue(Relay.owns(piece, four))
        XCTAssertFalse(Relay.owns(piece, nine),
                       "a piece of one model counted for the other")
        XCTAssertFalse(Relay.owns(nil, four))
        XCTAssertEqual(Relay.offset(piece), 33_554_432)
    }

    func testACancelDropsTheUnfinishedFilesAndKeepsTheRest() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory
            .appendingPathComponent("cancel-" + UUID().uuidString)
        let old = root.appendingPathComponent("old")
        let new = root.appendingPathComponent("new")
        try fm.createDirectory(at: old, withIntermediateDirectories: true)
        try fm.createDirectory(at: new, withIntermediateDirectories: true)
        let kept = old.appendingPathComponent("m.ggxf")
        let names = ["m.ggxf.part", "m.ggxf.part.have",
                     "m.ggxf.part.33554432"]
        fm.createFile(atPath: kept.path, contents: Data([1]))
        for name in names {
            fm.createFile(atPath: new.appendingPathComponent(name).path,
                          contents: Data([1]))
        }
        XCTAssertEqual(HubFetch.unfinished(root), names.count)
        XCTAssertTrue(fm.fileExists(atPath: kept.path),
                      "a cancel erased a finished model")
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: new.path), [])
        try? fm.removeItem(at: root)
    }

    private func wait(_ done: @MainActor () -> Bool) async {
        let deadline = Date().addingTimeInterval(5)
        while !done() && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
    }

    func testTheClockRestartsWithNothingDownloadingAndWithOne() async {
        let downloads = Downloads()
        downloads.restartClock()
        XCTAssertFalse(downloads.active)
        let (landed, dropped) = (Calls(), Calls())
        downloads.begin("clock-test", total: 100, fetch: { report in
            report(HubFetch.Status(file: "f", done: 10, total: 100))
            try? await Task.sleep(for: .milliseconds(300))
            report(HubFetch.Status(file: "f", done: 60, total: 100))
            while landed.count == 0 {
                try? await Task.sleep(for: .milliseconds(5))
            }
            return nil
        }, discard: { dropped.bump() }, onEnd: { _, _, _ in })
        await wait { downloads.timeLeft("clock-test") != nil }
        XCTAssertNotNil(downloads.timeLeft("clock-test"))
        downloads.restartClock()
        XCTAssertNil(downloads.timeLeft("clock-test"),
                     "the clock kept the share of before the restart")
        landed.bump()
        await wait { !downloads.active }
        XCTAssertFalse(downloads.active)
        XCTAssertEqual(dropped.count, 0, "a finished download was discarded")
    }

    func testARunningDownloadIsStoredUntilItEnds() async {
        let suite = "downloads-" + UUID().uuidString
        let defaults = UserDefaults(suiteName: suite)!
        let downloads = Downloads(defaults: defaults)
        let landed = Calls()
        downloads.begin("stored-test", total: 1, fetch: { _ in
            while landed.count == 0 {
                try? await Task.sleep(for: .milliseconds(5))
            }
            return nil
        }, discard: {}, onEnd: { _, _, _ in })
        XCTAssertEqual(Downloads(defaults: defaults).stored, ["stored-test"],
                       "a second launch does not see the download")
        landed.bump()
        await wait { !downloads.active }
        XCTAssertEqual(Downloads(defaults: defaults).stored, [])
        defaults.removePersistentDomain(forName: suite)
    }

    func testACancelledDownloadRunsUntilItsUnfinishedFilesAreGone() async {
        let downloads = Downloads()
        let (dropping, dropped, ended) = (Calls(), Calls(), Calls())
        downloads.begin("cancel-test", total: 1, fetch: { _ in
            while !Task.isCancelled { await Task.yield() }
            return "cancelled"
        }, discard: {
            dropping.bump()
            while dropped.count == 0 { await Task.yield() }
        }, onEnd: { _, _, cancelled in
            if cancelled { ended.bump() }
        })
        downloads.cancel("cancel-test")
        await wait { dropping.count > 0 }
        XCTAssertEqual(dropping.count, 1, "a cancel kept the unfinished files")
        XCTAssertTrue(downloads.running("cancel-test"),
                      "a new download can start under the discard")
        XCTAssertEqual(ended.count, 0)
        dropped.bump()
        await wait { !downloads.active }
        XCTAssertEqual(ended.count, 1)
        XCTAssertNil(downloads.failures["cancel-test"])
    }

    func testAPruneKeepsTheModelToLoadAndEachRunningDownload() {
        let found = ["offered", "loading", "running", "stray"]
        XCTAssertEqual(Session.unavailable(
            found, offered: ["offered"], keeping: ["loading", "running"]),
            ["stray"])
        XCTAssertEqual(Session.unavailable(
            found, offered: ["offered"], keeping: []),
            ["loading", "running", "stray"])
        XCTAssertEqual(Session.unavailable(found, offered: [], keeping: []),
                       [])
    }

    func testTheTimeLeftIsSaidInSecondsThenMinutes() {
        XCTAssertEqual(Downloads.left(12), "about 12 seconds left")
        XCTAssertEqual(Downloads.left(60), "about 1 minute left")
        XCTAssertEqual(Downloads.left(200), "about 3 minutes left")
    }

    func testAChoiceOfTheModelInUseIsNoChoice() {
        let model = ChatModel()
        XCTAssertEqual(model.selectedModel, model.modelName)
        model.choose(model.modelName)
        XCTAssertNil(model.chosenModel)
        model.choose("no-such-model")
        XCTAssertNil(model.chosenModel, "a model not on disk was chosen")
    }

}
