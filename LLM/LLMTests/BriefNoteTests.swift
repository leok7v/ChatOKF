import XCTest
@testable import LLM

final class BriefNoteTests: XCTestCase {

    private let aggie = "My sister Aggie works at Clay Street."
    private let move = "Ich ziehe am 1. M\u{E4}rz nach Leipzig."

    private func fact(_ text: String) -> ConversationNote.Line {
        ConversationNote.Line(label: "facts", text: text)
    }

    func testTheNewestMessagesAreReadAndAnOlderOneIsNot() {
        let lines = BriefNote.fresh(["Hello there you", aggie, move],
                                    beside: [])
        XCTAssertEqual(lines, [fact(aggie), fact(move)])
    }

    func testAMessageOfTheStoredNoteIsNotReadAgain() {
        let starred = "**" + aggie + "**"
        let old = ConversationNote.parsed(ConversationNote.body(
            BriefNote.fresh([starred], beside: [])))
        XCTAssertEqual(old, [fact(aggie)])
        XCTAssertEqual(BriefNote.fresh([starred, move], beside: old),
                       [fact(move)])
    }

    func testALongMessageIsCutToTheLimitOfALine() {
        let long = String(repeating: "a", count: BriefNote.lineLimit + 50)
        XCTAssertEqual(BriefNote.fresh([long], beside: []).first?.text.count,
                       BriefNote.lineLimit)
    }

    func testOnlyAMessageAtTheFloorIsKept() {
        let both = [fact(aggie), fact(move)]
        XCTAssertEqual(BriefNote.told(both, [[BriefNote.floor, 0.5],
                                             [BriefNote.floor - 0.01, 0.6]]),
                       [fact(aggie)])
    }

    func testAJudgeWithNoAnswerKeepsNothing() {
        XCTAssertEqual(BriefNote.told([fact(aggie)], []), [])
        XCTAssertEqual(BriefNote.told([fact(aggie)], [[]]), [])
    }

    func testANoteWithNoTitleIsDescribedByItsFirstFact() {
        XCTAssertEqual(ConversationNote.described([fact(aggie), fact(move)]),
                       aggie)
    }
}
