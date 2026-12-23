import XCTest
@testable import LLM

final class CommandArgsTests: XCTestCase {

    private func line(_ w: String...) -> CommandArgs {
        CommandArgs(["chatokf-cli"] + w)
    }

    func testAValueIsTakenOutOfTheLeftovers() {
        let a = line("model.ggxf", "--system", "be brief", "hello")
        XCTAssertEqual(a.value("--system"), "be brief")
        XCTAssertEqual(a.rest, ["model.ggxf", "hello"])
        XCTAssertEqual(a.turns, ["hello"])
    }

    // The whole point: what a mode consumed decides the leftovers, so a turn
    // is never a flag's argument read twice.
    func testLeftoversFollowWhatWasActuallyRead() {
        let a = line("model.ggxf", "--image", "cat.jpg", "describe it")
        XCTAssertEqual(a.turns, ["cat.jpg", "describe it"])
        XCTAssertEqual(a.value("--image"), "cat.jpg")
        XCTAssertEqual(a.turns, ["describe it"])
    }

    func testABareFlagIsNeverATurn() {
        let a = line("model.ggxf", "--think", "why is the sky blue")
        XCTAssertTrue(a.flag("--think"))
        XCTAssertFalse(a.flag("--cpu"))
        XCTAssertEqual(a.turns, ["why is the sky blue"])
    }

    func testSeveralValuesForOneFlag() {
        let a = line("--splice", "base", "donor", "leaf", "out", "x")
        XCTAssertEqual(a.values("--splice", 4),
                       ["base", "donor", "leaf", "out"])
        XCTAssertEqual(a.rest, ["x"])
    }

    func testAFlagMissingItsValuesReadsNothing() {
        let a = line("--splice", "base", "donor")
        XCTAssertEqual(a.values("--splice", 4), [])
        XCTAssertEqual(a.value("--absent"), nil)
    }

    // A malformed number must not eat the word after it, or the turn goes
    // missing and the mode runs on a default.
    func testAnUnparseableNumberLeavesItsWordAlone() {
        let a = line("model.ggxf", "-n", "lots", "hello")
        XCTAssertNil(a.int("-n"))
        XCTAssertEqual(a.turns, ["-n", "lots", "hello"])
        let b = line("model.ggxf", "-n", "64", "hello")
        XCTAssertEqual(b.int("-n"), 64)
        XCTAssertEqual(b.turns, ["hello"])
    }

    func testAtPathIsResolvedWhereverItIsRead() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ca-\(UUID().uuidString).txt")
        try "from a file".write(to: url, atomically: true, encoding: .utf8)
        let a = line("model.ggxf", "--system", "@" + url.path)
        XCTAssertEqual(a.text("--system"), "from a file")
        let b = line("model.ggxf", "@" + url.path)
        XCTAssertEqual(b.turns, ["from a file"])
        try? FileManager.default.removeItem(at: url)
    }

    func testAMissingFileIsLeftAsTheWordItWas() {
        let a = line("model.ggxf", "--system", "@/no/such/file")
        XCTAssertEqual(a.text("--system"), "@/no/such/file")
    }

    func testEveryWordAfterAFlag() {
        let a = line("model.ggxf", "--tok", "one", "two", "three")
        XCTAssertEqual(a.rest(after: "--tok"), ["one", "two", "three"])
        XCTAssertEqual(a.rest, ["model.ggxf"])
    }

    func testTheModelPathIsTheFirstLeftoverAndNotATurn() {
        let a = line("model.ggxf", "hello", "again")
        XCTAssertEqual(a.rest.first, "model.ggxf")
        XCTAssertEqual(a.turns, ["hello", "again"])
    }

    func testTheKnobsOfTheProbesAreInTheRegistry() {
        let valued = Set(Flags.registry.filter { k in k.takesValue }
            .map { k in k.name })
        let plain = Set(Flags.registry.filter { k in !k.takesValue }
            .map { k in k.name })
        XCTAssertTrue(valued.isSuperset(of: ["q4-floor", "rounds"]),
                      "a value after a space reads as 1")
        XCTAssertTrue(plain.isSuperset(of: ["q4-loop", "wide-experts"]))
    }

    func testTheWordsOfTheDateLineAndOfTheClockToolAreKnobs() throws {
        let at = try XCTUnwrap(Flags.day("2026-11-03T08:30"))
        let date = "Tuesday, 3 November 2026, 8:30 AM"
        XCTAssertEqual(Flags.todayLine(at), "[\(date)]")
        XCTAssertEqual(Flags.todayLine(at, words: "It is {date}."),
                       "It is \(date).")
        XCTAssertEqual(Flags.todayLine(at, words: ""), "")
        XCTAssertEqual(Flags.todayLine(at, words: "0"), "",
                       "--no-today-line gave a line")
        XCTAssertEqual(Tools.getCurrentTimeSpec.description,
                       "Returns the current date and time. Use for any "
                           + "'what is the date / time / today / now' "
                           + "question.")
    }

    func testTheClockToolReadsTheDayOfTheKnobToday() throws {
        let at = try XCTUnwrap(Flags.day("2026-11-03T08:30"))
        Flags.moveToday(to: at)
        let told = Tools.getCurrentTime()
        Flags.moveToday(to: Date())
        XCTAssertTrue(told.hasPrefix("Tue Nov 03 08:30:"), told)
        XCTAssertTrue(told.contains(" 2026 "), told)
    }

    func testAnOldProbeFlagRunsTheSharedProbeOrNamesIt() {
        let a = CommandArgs(expanded(["x", "m.ggxf", "--mtp-bench", "hi"]))
        XCTAssertTrue(a.flag("--draft-check"))
        XCTAssertEqual(a.value("--with"), "head")
        XCTAssertEqual(a.turns, ["hi"])
        XCTAssertEqual(refusals(["m.ggxf", "--q4-park"]),
                       ["--q4-park is now --park\n"])
        XCTAssertTrue(Set(aliases.keys).isDisjoint(with: retired.keys))
    }

    func testAScratchNameGivesItsProcessBack() {
        for kind in scratchKinds {
            XCTAssertEqual(scratchOwner(scratchName(kind, 4077, UUID())), 4077)
        }
    }

    func testANameOfAnotherFormHasNoOwner() {
        let id = "5E0A3F2C-9B1D-4C7E-8A6F-0D1E2F3A4B5C"
        let others = ["chatokf-live-\(id)",
                      "chatokf-live-12345678-9012-4C7E-8A6F-0D1E2F3A4B5C",
                      "chatokf-live-077-\(id)", "chatokf-live-+77-\(id)",
                      "chatokf-live-0-\(id)", "chatokf-live--77-\(id)",
                      "chatokf-live-77-\(id.lowercased())",
                      "chatokf-live-77-\(id).bak", "chatokf-live-77-",
                      "chatokf-live-99999999999-\(id)",
                      "my-chatokf-live-77-\(id)", "kvpool-77-\(id)",
                      "chatokf-live", ""]
        for name in others { XCTAssertNil(scratchOwner(name), name) }
    }

    func testOnlyTheFoldersOfTheChosenProcessAreTaken() {
        let dead = scratchName("chatokf-live", 11, UUID())
        let gone = scratchName("park-gate", 11, UUID())
        let live = scratchName("chatokf-live", 12, UUID())
        let names = [live, dead, "chatokf-live-\(UUID().uuidString)", gone]
        XCTAssertEqual(scratchOwned(names) { pid in pid != 12 }, [dead, gone])
        XCTAssertTrue(processLives(getpid()))
        XCTAssertTrue(processLives(1), "a process of another user lives")
    }
}
