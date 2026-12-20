import XCTest
@testable import LLM

final class SoundTapeTests: XCTestCase {

    func testAClosedTapeLeavesTheMicrophoneAlone() {
        let tape = SoundTape()
        XCTAssertNil(tape.block(100))
        tape.open()
        tape.close()
        XCTAssertNil(tape.block(100))
    }

    func testTheTapeGivesEachSampleOnceAndThenAQuietRoom() throws {
        let tape = SoundTape()
        let spoken = (0 ..< 150).map { i in Float(i + 1) }
        tape.say(spoken)
        let first = try XCTUnwrap(tape.block(100))
        let second = try XCTUnwrap(tape.block(100))
        XCTAssertEqual(first + second[0 ..< 50], spoken)
        XCTAssertEqual(second.count, 100)
        let rest = second[50...]
        XCTAssertTrue(rest.allSatisfy { s in abs(s) <= SoundTape.room })
        XCTAssertTrue(rest.contains { s in s != 0 })
    }
}
