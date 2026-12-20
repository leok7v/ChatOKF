import XCTest

@MainActor final class PanelTests: XCTestCase {

    private let app = XCUIApplication()

    override func setUp() async throws {
        continueAfterFailure = false
    }

    private func launch(_ steps: [String]) {
        app.launchArguments = ["--model", "Ternary-Bonsai-2-2B",
                               "--web-tape", "qa.json", "--seed", "1",
                               "--diagnostics"]
            + steps.flatMap { step in ["--prompt", step] }
        app.launch()
    }

    private func photo(_ name: String) {
        let kept = XCTAttachment(screenshot: app.screenshot())
        kept.name = name
        kept.lifetime = .keepAlways
        add(kept)
    }

    private func closes(_ name: String, _ button: XCUIElement,
                        seconds: TimeInterval = 60) {
        XCTAssertTrue(button.waitForExistence(timeout: seconds),
                      name + ": no button closes it")
        photo(name)
        let screen = app.windows.firstMatch.frame
        XCTAssertTrue(button.isHittable, name + ": the button is covered")
        XCTAssertTrue(screen.contains(button.frame),
                      name + ": \(button.frame) is outside \(screen)")
        button.tap()
        XCTAssertTrue(button.waitForNonExistence(timeout: 10),
                      name + ": a tap did not close it")
    }

    func testThePanelOfAToolResultCloses() {
        launch(["new", "Look up Dark Matter with wikipedia_query and say in "
                + "one sentence what it is."])
        let row = app.staticTexts.matching(NSPredicate(
            format: "label == 'Simple Wikipedia' OR label == 'Wikipedia'"))
            .firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 240), "no tool ran")
        let done = app.staticTexts.matching(NSPredicate(
            format: "label CONTAINS 'Swipe right'")).firstMatch
        _ = done.waitForExistence(timeout: 180)
        if !row.isHittable { app.swipeDown() }
        row.tap()
        closes("tool result", app.buttons["Close"])
    }

    func testEachPaneOfSettingsCloses() {
        for pane in ["models", "intelligence", "privacy", "voice", "storage",
                     "misc"] {
            launch(["settings:" + pane])
            closes("settings " + pane, app.buttons["Done"])
        }
    }

    func testAMemoryNoteCloses() {
        launch(["sidebar", "memories", "note"])
        closes("memory note", app.buttons["Close"])
    }
}
