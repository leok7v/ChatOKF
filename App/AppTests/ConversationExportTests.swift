import Chat
import MD
import XCTest
@testable import ChatOKF

final class ConversationExportTests: XCTestCase {

    private func blocks(_ texts: [String]) -> [Markdown.Block] {
        let messages = texts.enumerated().map { pair in
            Message(fromUser: pair.offset % 2 == 0, text: pair.element)
        }
        return ConversationExport.document(messages: messages).items
            .map { item in item.block }
    }

    private func paragraph(_ block: Markdown.Block?) -> AttributedString {
        var out = AttributedString()
        if case .paragraph(let text)? = block { out = text }
        return out
    }

    func testAnAnswerStoppedInsideABlockDoesNotTakeTheNextMessage() {
        for open in ["```swift\nlet x", "$$\nx^2", "<!-- a note",
                     "<!DOCTYPE html>\n<html>\n<body>"] {
            let got = blocks(["first", open, "next"])
            XCTAssertEqual(String(paragraph(got.last).characters), "next",
                           open)
            XCTAssertEqual(String(paragraph(got.dropLast().last).characters),
                           "You", open)
        }
        XCTAssertTrue(blocks(["first", "```swift\nlet x", "next"])
            .contains(.code(language: "swift", text: "let x")))
    }

    func testADefinitionOfOneMessageDoesNotResolveAnother() {
        let got = blocks(["See [a][1].\n\n[1]: https://a.org", "ok",
                          "And [b][1] here."])
        XCTAssertEqual(String(paragraph(got.last).characters),
                       "And [b][1] here.")
        XCTAssertFalse(paragraph(got.last).runs.contains { run in
            run.link != nil
        })
        XCTAssertTrue(got.contains { block in
            paragraph(block).runs.contains { run in
                run.link?.absoluteString == "https://a.org"
            }
        })
    }

    func testTheItemsOfAJoinedDocumentAreNumberedInOrder() {
        let messages = [Message(fromUser: true, text: "a\n\nb"),
                        Message(fromUser: false, text: "c")]
        let ids = ConversationExport.document(messages: messages).items
            .map { item in item.id }
        XCTAssertEqual(ids, Array(0..<ids.count))
    }
}
