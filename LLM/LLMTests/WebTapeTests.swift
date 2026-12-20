import XCTest
@testable import LLM

final class WebTapeTests: XCTestCase {

    private let replies = [
        WebTape.Reply(holds: ["parallel.ai", "web_fetch", "https://x.com/a"],
                      body: "the post"),
        WebTape.Reply(holds: ["wikipedia.org", "Dark Matter"],
                      body: "the article"),
        WebTape.Reply(holds: ["example.com"], status: 503, body: "down"),
    ]

    func testAReplyIsFoundByAllItsPartsInAnEscapedRequest() {
        let post = "https://search.parallel.ai/mcp {\"name\":\"web_fetch\","
            + "\"urls\":[\"https:\\/\\/x.com\\/a\"]}"
        let wiki = "https://simple.wikipedia.org/w/api.php?gsrsearch="
            + "dark%20matter"
        XCTAssertEqual(WebTape.reply(to: post, from: replies)?.body,
                       "the post")
        XCTAssertEqual(WebTape.reply(to: wiki, from: replies)?.body,
                       "the article")
        XCTAssertNil(WebTape.reply(to: "https://en.wikipedia.org/w/api.php",
                                   from: replies))
    }

    func testThePlayedTapeAnswersAPostAndAMissIsNotFound() async throws {
        WebTape.serve(replies)
        defer { WebTape.stop() }
        var ask = URLRequest(url: try XCTUnwrap(
            URL(string: "https://search.parallel.ai/mcp")))
        ask.httpMethod = "POST"
        ask.httpBody = Data("web_fetch https://x.com/a".utf8)
        let (data, _) = try await URLSession.shared.data(for: ask)
        XCTAssertEqual(String(decoding: data, as: UTF8.self), "the post")
        for (url, status) in [("https://example.com/b", 503),
                              ("https://other.org/", 404)] {
            let (_, response) = try await URLSession.shared.data(
                from: try XCTUnwrap(URL(string: url)))
            XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, status)
        }
    }

    func testACutNetworkGivesTheErrorOfADeviceWithNoNetwork() async throws {
        WebTape.cut()
        defer { WebTape.stop() }
        let url = try XCTUnwrap(URL(string: "https://example.com/a"))
        do {
            _ = try await URLSession.shared.data(from: url)
            XCTFail("a request passed a cut network")
        } catch {
            XCTAssertEqual((error as? URLError)?.code, .notConnectedToInternet)
        }
    }
}
