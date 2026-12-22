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
        let old = ConversationNote.stored(ConversationNote.body(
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

    func testAMessageThatReadsAsFillerIsStillAMessage() {
        let plans = "No plans this weekend, my mother is visiting from Kyiv."
        let salary = "My salary was discussed with HR, they offered 90k."
        let lines = BriefNote.fresh([plans, salary], beside: [])
        XCTAssertEqual(lines, [fact(plans), fact(salary)])
        let body = ConversationNote.body([fact(plans), fact(salary)])
        let shown = ConversationNote.summary(body)
        XCTAssertTrue(shown.contains("Kyiv") && shown.contains("90k"), shown)
        let old = ConversationNote.stored(body)
        XCTAssertEqual(old, [fact(plans), fact(salary)])
        XCTAssertEqual(BriefNote.fresh([plans, salary], beside: old), [],
                       "a stored message is judged again at each turn")
        XCTAssertEqual(ConversationNote.parsed("planned: no specific plans"),
                       [], "the answer of a model still loses its filler")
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

    private func judged(_ log: [String], _ word: String) -> Int {
        log.filter { line in
            line.hasPrefix("extend") && line.contains(word)
        }.count
    }

    private func note(_ chat: UUID, _ asked: [String],
                      part: Int = 1) -> ConversationNote {
        ConversationNote(conversation: chat, title: "", asked: asked,
                         concludes: true, part: part)
    }

    @MainActor func testAMessageOfTheUserIsJudgedOneTime() async {
        let tape = Tape(scripts: [], vocab: [:])
        tape.reply = { _ in "Ok.".utf8.map { byte in Int32(byte) } }
        let session = ChatSession(backend: tape, template: Tape.chatml(),
                                  system: "You are a bot.", vocabSize: 256)
        for await _ in session.reply("Hello there.") {}
        let memories = Memories(
            root: FileManager.default.temporaryDirectory
                .appendingPathComponent("brief-" + UUID().uuidString,
                                        isDirectory: true))
        let chat = UUID()
        let sea = "Why is the sea salty?"
        let planes = "How do planes stay up?"
        let moon = "How deep is Lake Baikal?"
        _ = tape.drainLog()
        _ = await memories.lines(of: note(chat, [sea]), from: session,
                                 brief: true)
        let first = tape.drainLog()
        _ = await memories.lines(of: note(chat, [sea, planes]),
                                 from: session, brief: true)
        let second = tape.drainLog()
        let sealed = ConversationNote.id(chat)
        memories.concepts[sealed] = Concept(
            id: sealed, path: URL(fileURLWithPath: "/" + sealed + ".md"),
            type: ConversationNote.type, title: "", description: "",
            tags: [], status: "", staleAfter: nil, generatedBy: "m",
            verifiers: [], extraFrontmatter: [], body: "facts: " + move,
            links: [], hash: 0)
        _ = await memories.lines(of: note(chat, [move, moon], part: 2),
                                 from: session, brief: true)
        let third = tape.drainLog()
        XCTAssertEqual(judged(first, "sea salty"), 1)
        XCTAssertEqual(judged(second, "sea salty"), 0,
                       "a message that the judge refused is judged again")
        XCTAssertEqual(judged(second, "planes"), 1)
        XCTAssertEqual(judged(third, "Leipzig"), 0,
                       "a message of the note of a part that left is "
                           + "judged again")
        XCTAssertEqual(judged(third, "Baikal"), 1)
    }

    func testANoteWithNoTitleIsDescribedByItsFirstFact() {
        XCTAssertEqual(ConversationNote.described([fact(aggie), fact(move)]),
                       aggie)
    }
}
