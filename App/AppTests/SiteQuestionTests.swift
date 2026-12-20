import XCTest
@testable import ChatOKF
import Chat
import LLM

@MainActor final class SiteQuestionTests: XCTestCase {

    private func asked(_ question: SiteQuestion, _ site: String)
        async -> Task<SiteAnswer, Never> {
        let task = Task { @MainActor in
            await question.answer(for: site, page: "https://" + site + "/a")
        }
        let deadline = Date().addingTimeInterval(5)
        while question.site != site && Date() < deadline {
            await Task.yield()
        }
        return task
    }

    func testEachButtonGivesItsAnswerAndTakesTheQuestionDown() async {
        for answer in SiteAnswer.allCases {
            let question = SiteQuestion()
            let task = await asked(question, "example.com")
            XCTAssertEqual(question.site, "example.com")
            XCTAssertEqual(question.page, "https://example.com/a")
            question.press(answer)
            let got = await task.value
            XCTAssertEqual(got, answer)
            XCTAssertNil(question.site)
        }
    }

    func testEachScriptedAnswerIsPressedWithNoPerson() async {
        for answer in SiteAnswer.allCases {
            let question = SiteQuestion()
            question.handsFree = { true }
            question.script(step: answer.rawValue)
            let got = await question.answer(for: "example.com", page: "")
            XCTAssertEqual(got, answer)
            XCTAssertNil(question.site)
        }
    }

    func testAStopDeniesItsOwnQuestionAndNotTheNextOne() async {
        let question = SiteQuestion()
        let first = await asked(question, "one.com")
        first.cancel()
        let got = await first.value
        XCTAssertEqual(got, .deny)
        XCTAssertNil(question.site)
        let second = await asked(question, "two.com")
        for _ in 0 ..< 50 { await Task.yield() }
        XCTAssertEqual(question.site, "two.com",
                       "the stop of the first question answered the second")
        question.press(.once)
        let next = await second.value
        XCTAssertEqual(next, .once)
    }

    func testALatePressOfAScriptDoesNotAnswerTheNextQuestion() async {
        let question = SiteQuestion()
        question.script(step: "once")
        let first = await asked(question, "one.com")
        first.cancel()
        _ = await first.value
        try? await Task.sleep(for: .seconds(SiteQuestion.scriptedDelay / 2))
        question.script(step: "deny")
        let got = await question.answer(for: "two.com", page: "")
        XCTAssertEqual(got, .deny)
    }

    func testAnAddressIsTypedOnlyWhenTheUserWroteItAndNotTheModel() async {
        let model = ChatModel()
        model.messages = [
            Message(fromUser: true, text: "Read example.com please"),
            Message(fromUser: false, text: "See https://evil.com/a")]
        let mine = await model.siteQuestion.typed("https://example.com/")
        let more = await model.siteQuestion.typed("https://example.com/b")
        let its = await model.siteQuestion.typed("https://evil.com/a")
        XCTAssertEqual([mine, more, its], [true, false, false])
    }

    func testTextOfANoteIsCargoAndALinkThatAToolReturnedIsNot() async {
        let model = ChatModel()
        var first = Message(fromUser: true, text: "hi")
        first.prompt = "[Notes: my sister Nadia lives in Hilo]\n\nhi"
        let link = "https://a.com/my-sister-nadia-lives-in-hilo"
        var reply = Message(fromUser: false, text: "hello")
        reply.toolRounds = [ToolRound(
            id: 0, emitted: "web_search", label: "", symbol: "", args: "",
            result: "1. see " + link)]
        model.messages = [first, reply,
                          Message(fromUser: true, text: "and the news?")]
        let made = await model.siteQuestion
            .cargo(of: "https://a.com/?q=my+sister+Nadia+lives")
        let seen = await model.siteQuestion.cargo(of: link)
        XCTAssertEqual(made, "my sister nadia lives")
        XCTAssertNil(seen)
    }

    func testAVoiceConversationDeniesWithNoQuestion() async {
        let question = SiteQuestion()
        question.handsFree = { true }
        let got = await question.answer(for: "example.com", page: "")
        XCTAssertEqual(got, .deny)
        XCTAssertNil(question.site)
    }
}
