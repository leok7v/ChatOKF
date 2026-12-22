import Foundation
import Testing
@testable import LLM

struct ChatWindowTests {

    private static func chat(_ turns: [(String, String)]) -> ChatWindow {
        var out = ChatWindow()
        for (said, answer) in turns {
            out.hear(said)
            out.answer(answer)
        }
        return out
    }

    @Test func aSlideMovesTheDroppedTurnsToThePastAndStartsAPart() {
        var chat = ChatWindowTests.chat([
            ("My dog is a beagle.", "Nice."), ("Why is the sea salty?", "Salt."),
            ("I live in Riga.", "Good.")])
        let slid1 = chat.slide(to: 0)
        #expect(!slid1)
        #expect(chat.told(early: false).isEmpty)
        #expect(chat.told(early: true)
            == ["My dog is a beagle.", "Why is the sea salty?"])
        let slid2 = chat.slide(to: 2)
        #expect(slid2)
        #expect(chat.part == 2)
        #expect(chat.said == ["I live in Riga."])
        #expect(chat.past.map { turn in turn.answer } == ["Nice.", "Salt."])
        #expect(chat.past.allSatisfy { turn in turn.part == 1 })
        let slid3 = chat.slide(to: 2)
        #expect(!slid3)
    }

    @Test func theLinesHoldEachMessageButTheNewestAndAPersonalOneIsMarked() {
        var chat = ChatWindowTests.chat([
            ("Can my beagle eat cheese?", ""), ("Why is the sea salty?", ""),
            ("\u{6211}\u{4F4F}\u{5728}\u{6B66}\u{6C49}\u{3002}", ""),
            ("I live in Riga.", ""), ("I live in Riga.", ""),
            ("Where do I live?", "")])
        chat.mark("Can my beagle eat cheese?", 0.5)
        let slid4 = chat.slide(to: 3)
        #expect(slid4)
        #expect(chat.told(early: false) == [
            "Can my beagle eat cheese?", "Why is the sea salty?",
            "\u{6211}\u{4F4F}\u{5728}\u{6B66}\u{6C49}\u{3002}",
            "I live in Riga."])
        #expect(chat.personal(early: false) == ["Can my beagle eat cheese?"])
    }

    @Test func aDroppedTurnGivesItsRecalledNotesBack() {
        var chat = ChatWindow()
        chat.hear("My dog is a beagle.")
        chat.give(["chat/a"])
        chat.hear("I live in Riga.")
        chat.give(["chat/b"])
        #expect(chat.recalled == ["chat/a", "chat/b"])
        let slid5 = chat.slide(to: 1)
        #expect(slid5)
        #expect(chat.recalled == ["chat/b"])
    }

    @Test func aShortMessageStaysWholeAndALongOneIsCutAtItsSentences() {
        let short = "My landlord is called Mr. Petrakis.\nHe is kind."
        #expect(ChatWindow.passages(short)
            == ["My landlord is called Mr. Petrakis. He is kind."])
        let long = String(repeating: "We walked along the river. ", count: 12)
        #expect(ChatWindow.passages(long).count == 12)
    }

    @Test func aTurnWithNoTextOfTheUserGivesNoLine() {
        var chat = ChatWindowTests.chat([
            ("", "I heard you."), ("I live in Riga.", "Good."),
            ("Where do I live?", "")])
        #expect(ChatWindow.passages("").isEmpty)
        #expect(ChatWindow.passages(" \n").isEmpty)
        #expect(chat.told(early: true) == ["I live in Riga."])
        let slid = chat.slide(to: 1)
        #expect(slid)
        #expect(chat.told(early: true, live: false).isEmpty)
    }

    @Test func theLeanLinesAreOfDroppedTurnsOnly() {
        var chat = ChatWindowTests.chat([
            ("My dog is a beagle.", "Nice."), ("I live in Riga.", "Good."),
            ("My car is a Saab.", "Fine."), ("Where do I live?", "")])
        #expect(chat.told(early: true, live: false).isEmpty)
        let slid = chat.slide(to: 2)
        #expect(slid)
        #expect(chat.told(early: true, live: false)
            == ["My dog is a beagle.", "I live in Riga."])
        #expect(chat.told(early: true)
            == ["My dog is a beagle.", "I live in Riga.",
                "My car is a Saab."])
    }

    @MainActor @Test func theToldLinesAreCappedAfterTheKin() {
        let scored: [(at: Int, score: Float)] = [
            (0, 0.5), (1, 0.9), (2, 0.4), (3, 0.7), (4, 0.7)]
        #expect(Memories.capped(scored, limit: 1) == [1])
        #expect(Memories.capped(scored, limit: 3) == [1, 3, 4])
        #expect(Memories.capped(scored, limit: 7) == [0, 1, 2, 3, 4])
        #expect(Memories.capped(scored, limit: 0).isEmpty)
    }

    @MainActor @Test func oneLineRidesUnderTheShortHeading() {
        let dog = ToldLine(text: "My dog is a beagle.", score: 1)
        let home = ToldLine(text: "I live in Riga.", score: 1)
        #expect(Memories.block([]) == "")
        #expect(Memories.block([dog]) == "Earlier in this chat I told you, "
            + "in my own words:\n- My dog is a beagle.\n\n")
        #expect(Memories.block([dog, home]) == Memories.toldHeading
            + "- My dog is a beagle.\n- I live in Riga.\n\n")
    }

    @Test func aWindowFromATranscriptAndAShedEqualsTheSlidOne() {
        let turns = [("My dog is a beagle.", "Nice."),
                     ("I live in Riga.", "Good."),
                     ("My car is a Saab.", "Fine.")]
        var live = ChatWindowTests.chat(turns)
        let slid = live.slide(to: 2)
        let back = ChatWindow.rebuilt(
            turns.map { said, answer in (said: said, answer: answer) },
            shed: 2, part: 1)
        #expect(slid)
        #expect(back.said == live.said)
        #expect(back.past.map { turn in turn.said }
            == live.past.map { turn in turn.said })
        #expect(back.past.map { turn in turn.answer } == ["Nice.", "Good."])
        #expect(back.part == live.part)
        #expect(ChatWindow.rebuilt([], shed: 0, part: 4).part == 4)
    }

    @Test func aMessageWithNoAnswerLeavesTheWindow() {
        var chat = ChatWindowTests.chat([("My dog is a beagle.", "Nice.")])
        chat.unhear()
        #expect(chat.said == ["My dog is a beagle."])
        chat.hear("I live in Riga.")
        chat.unhear()
        #expect(chat.said == ["My dog is a beagle."])
    }

    @Test func thePartOfANoteIsInItsId() {
        let id = UUID()
        let first = ConversationNote.id(id)
        #expect(ConversationNote.id(id, part: 1) == first)
        #expect(ConversationNote.id(id, part: 3) == first + "-3")
    }
}
