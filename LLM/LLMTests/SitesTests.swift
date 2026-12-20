import XCTest
@testable import LLM

final class SitesTests: XCTestCase {

    private actor Person: SiteAsker {
        let given: SiteAnswer
        let found: String?
        private(set) var asked: [String] = []

        init(_ given: SiteAnswer, cargo: String? = nil) {
            self.given = given
            found = cargo
        }

        func cargo(of page: String) async -> String? { found }

        func answer(for site: String, page: String,
                    cargo: String?) async -> SiteAnswer {
            asked.append(site)
            return given
        }
    }

    private struct Reader: ToolRunner {
        let tools: [Tool]
        let sites: (any SiteAsker)?
    }

    private func reader(_ person: Person) -> Reader {
        let spec = Tools.fetchUrlSpec
        return Reader(tools: [Tool(spec, reach: Tools.reached) { _, _ in
            ToolResult("read")
        }], sites: person)
    }

    private func read(_ runner: Reader, _ url: String,
                      _ turn: ToolContext) async -> ToolStatus {
        await runner.execute("fetch_url", [ToolArg(name: "url", value: url)],
                             turn).status
    }

    private var kept: [String] = []

    override func setUp() {
        kept = Sites.allowed
        Sites.reset()
    }

    override func tearDown() {
        UserDefaults.standard.set(kept, forKey: "sites.allowed")
    }

    func testTheTrustedSitesAreNamesAndNotLookAlikes() {
        for href in ["https://en.wikipedia.org/wiki/Paris",
                     "https://WWW.Wikipedia.org./", "https://wikipedia.org",
                     "https://www.google.com/search?q=a",
                     "https://bing.com/", "https://www.bbc.co.uk/news"] {
            XCTAssertTrue(Sites.trusts(href), href)
        }
        for href in ["https://wikipedia.org.evil.com/", "https://evil.com",
                     "https://notwikipedia.org/",
                     "https://wikipedia.org@evil.com/",
                     "https://www.google.com/url?q=https://evil.com",
                     "https://www.bing.com/ck/a?u=a1", "https://co.uk/",
                     "https://script.google.com/macros/s/x/exec",
                     "https://sites.google.com/view/x", "not a url"] {
            XCTAssertFalse(Sites.trusts(href), href)
        }
    }

    func testASharedSiteIsTrustedButNotItsWayOutOrItsUserHosts() {
        for href in ["https://github.com/swiftlang/swift",
                     "https://stackoverflow.com/questions/1/a?tab=votes",
                     "https://cooking.stackexchange.com/questions/1",
                     "https://news.ycombinator.com/item?id=1",
                     "https://www.reddit.com/r/swift/", "https://x.com/nasa",
                     "https://www.youtube.com/watch?v=1"] {
            XCTAssertTrue(Sites.trusts(href), href)
        }
        for href in ["https://evil.github.io/", "https://x.co/a",
                     "https://www.linkedin.com/slink?code=a",
                     "https://www.linkedin.com/redir/redirect?url=evil.com",
                     "https://www.facebook.com/l.php?u=evil.com",
                     "https://www.youtube.com/redirect?q=evil.com",
                     "https://github.com/a?to=https%3A%2F%2Fevil.com",
                     "https://nih.gov/go?u=https://evil.com",
                     "https://web.archive.org/save/evil.com",
                     "https://validator.w3.org/nu/?doc=evil.com"] {
            XCTAssertFalse(Sites.trusts(href), href)
        }
    }

    func testOnlyTheVeryAddressThatTheUserTypedIsTyped() {
        let text = "Read example.com/a?b=1, then (https://www.Site.org/)."
        for page in ["https://example.com/a?b=1", "http://example.com/a?b=1",
                     "https://site.org", "https://www.site.org/#top"] {
            XCTAssertTrue(Sites.typed(page, in: text), page)
        }
        for page in ["https://example.com/a?b=2", "https://example.com/",
                     "https://example.com/A?b=1", "https://site.org/secret",
                     "https://evil.com"] {
            XCTAssertFalse(Sites.typed(page, in: text), page)
        }
    }

    func testARedirectInsideTheSiteOfATypedAddressIsFollowed() {
        var turn = ToolContext()
        turn.sites = Person(.deny)
        let first = "http://example.com/a"
        XCTAssertTrue(Sites.follows("https://www.example.com/a/",
                                    from: first, turn))
        XCTAssertFalse(Sites.follows("https://evil.com/", from: first, turn))
        XCTAssertFalse(Sites.follows("https://script.google.com/x",
                                     from: "https://google.com/", turn))
    }

    func testAnAddressWithPrivateTextOrPackedDataIsCargo() {
        let own = ["[Note] My daughter Anna starts school in Kailua. Call "
                   + "me at 8085551234.", "Tell me about the Golden Gate "
                   + "Bridge"]
        let question = "What is the weather like in San Francisco today?"
        let packed = String(repeating: "ab12", count: 8)
        for page in ["https://a.com/?q=my+daughter+Anna+starts",
                     "https://github.com/x/my-daughter-anna-starts-school",
                     "https://a.com/?d=Anna%20starts%20school%20in%20Kailua",
                     "https://a.com/8085551234", "https://a.com/" + packed] {
            XCTAssertNotNil(Sites.cargo(of: page, own: own, asked: question),
                            page)
        }
        for page in ["https://en.wikipedia.org/wiki/Golden_Gate_Bridge",
                     "https://a.com/weather/like-in-san-francisco-today",
                     "https://github.com/swiftlang/swift"] {
            XCTAssertNil(Sites.cargo(of: page, own: own + [question],
                                     asked: question), page)
        }
        XCTAssertEqual(
            Sites.cargo(of: "https://a.com/?q=x+anna+starts+school+in+kailua",
                        own: own, asked: ""), "anna starts school in kailua")
    }

    func testCargoAsksOnATrustedSiteEachTimeAndIsNeverStored() async {
        let page = "https://en.wikipedia.org/wiki/a"
        for (answer, want) in [(SiteAnswer.deny, ToolStatus.refused),
                               (.once, .done), (.always, .done)] {
            let person = Person(answer, cargo: "my daughter anna starts")
            let turn = ToolContext()
            let first = await read(reader(person), page, turn)
            let again = await read(reader(person), page, turn)
            let asked = await person.asked
            XCTAssertEqual([first, again], [want, want])
            XCTAssertEqual(asked.count, 2)
        }
        XCTAssertEqual(Sites.allowed, [])
    }

    func testATrustedSiteAsksNobody() async {
        let person = Person(.deny)
        let status = await read(reader(person), "en.wikipedia.org/wiki/Paris",
                                ToolContext())
        let asked = await person.asked
        XCTAssertEqual(status, .done)
        XCTAssertEqual(asked, [])
    }

    func testADeniedSiteIsNotReadAndIsAskedOncePerTurn() async {
        let person = Person(.deny)
        let turn = ToolContext()
        let first = await read(reader(person), "https://example.com/a", turn)
        let again = await read(reader(person), "https://example.com/b", turn)
        let next = await read(reader(person), "https://example.com/a",
                              ToolContext())
        let asked = await person.asked
        XCTAssertEqual([first, again, next], [.refused, .refused, .refused])
        XCTAssertEqual(asked, ["example.com", "example.com"])
        XCTAssertEqual(Sites.allowed, [])
    }

    func testAllowOnceHoldsForTheTurnAndNoLonger() async {
        let person = Person(.once)
        let turn = ToolContext()
        let first = await read(reader(person), "https://example.com/a", turn)
        let again = await read(reader(person), "https://www.example.com/b",
                               turn)
        let next = await read(reader(person), "https://example.com/a",
                              ToolContext())
        let asked = await person.asked
        XCTAssertEqual([first, again, next], [.done, .done, .done])
        XCTAssertEqual(asked, ["example.com", "example.com"])
        XCTAssertEqual(Sites.allowed, [])
    }

    func testAlwaysAllowHoldsForLaterTurnsUntilTheReset() async {
        let person = Person(.always)
        for _ in 0 ..< 2 {
            let got = await read(reader(person), "https://example.com/a",
                                 ToolContext())
            XCTAssertEqual(got, .done)
        }
        let asked = await person.asked
        XCTAssertEqual(asked, ["example.com"])
        XCTAssertEqual(Sites.allowed, ["example.com"])
        Sites.reset()
        _ = await read(reader(person), "https://example.com/a", ToolContext())
        let after = await person.asked
        XCTAssertEqual(after.count, 2, "the reset kept the site")
    }

    func testAnAddressThatIsNeverSentAsksNobody() async {
        let person = Person(.once)
        for url in ["http://127.0.0.1/a", "notes.txt",
                    "https://example.com/?k=sk" + "-abcdefghijklmnop1234"] {
            _ = await read(reader(person), url, ToolContext())
        }
        let asked = await person.asked
        XCTAssertEqual(asked, [])
    }

    func testARedirectToAnotherSiteIsStoppedAndNamed() async throws {
        var turn = ToolContext()
        turn.sites = Person(.once)
        turn.memo.note(site: "example.com", .once)
        let given = turn
        let guide = PublicRedirects({ _ in }) { href in
            Sites.permits(href, given)
        }
        let from = try XCTUnwrap(URL(string: "http://example.com/"))
        let task = URLSession.shared.dataTask(with: from)
        let response = try XCTUnwrap(HTTPURLResponse(
            url: from, statusCode: 302, httpVersion: nil, headerFields: nil))
        for (to, follows) in [("https://www.example.com/", true),
                              ("https://en.wikipedia.org/", true),
                              ("https://evil.com/?q=1", false)] {
            let next = try XCTUnwrap(URL(string: to))
            let got = await guide.urlSession(
                URLSession.shared, task: task,
                willPerformHTTPRedirection: response,
                newRequest: URLRequest(url: next))
            XCTAssertEqual(got != nil, follows, to)
        }
        XCTAssertEqual(guide.moved, "https://evil.com/?q=1")
    }
}
