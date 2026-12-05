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

    func testTheClockRestartsWithNothingDownloadingAndWithOne() {
        let downloads = Downloads()
        downloads.restartClock()
        XCTAssertFalse(downloads.active)
        let model = ChatModel()
        downloads.start("Ternary-Bonsai-2-2B", with: model.session) {
            _, _, _ in
        }
        downloads.restartClock()
        XCTAssertNil(downloads.timeLeft("Ternary-Bonsai-2-2B"))
        downloads.cancel("Ternary-Bonsai-2-2B")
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
