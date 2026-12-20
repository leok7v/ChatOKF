import XCTest
@testable import MD

final class HtmlTests: XCTestCase {

    private func paragraph(_ md: String) -> AttributedString? {
        var out: AttributedString? = nil
        if case .paragraph(let a) = Markdown.parse(md).items.first?.block {
            out = a
        }
        return out
    }

    private func text(_ a: AttributedString) -> String {
        String(a.characters)
    }

    func testABreakIsALineSeparatorInsideItsParagraph() throws {
        let a = try XCTUnwrap(paragraph(
            "First<br>second<br/>third<br />fourth."))
        XCTAssertEqual(text(a),
                       "First\u{2028}second\u{2028}third\u{2028}fourth.")
        let hard = try XCTUnwrap(paragraph("one  \ntwo"))
        XCTAssertEqual(text(hard), "one\u{2028}two")
        XCTAssertEqual(Markdown.parse("First<br>second").items.count, 1)
    }

    func testSmallPrintIsARunAttribute() throws {
        let a = try XCTUnwrap(paragraph(
            "Text with <small>small print</small> after."))
        XCTAssertEqual(text(a), "Text with small print after.")
        let small = a.runs.filter { run in run[SmallAttribute.self] == true }
        XCTAssertEqual(small.count, 1)
        XCTAssertEqual(String(a[small[0].range].characters), "small print")
    }

    func testAnEntityDecodesAndAnUnknownTagStaysLiteral() throws {
        let a = try XCTUnwrap(paragraph(
            "An &nbsp; entity, &amp; and an <unknown attr=\"x\">tag</unknown>."))
        XCTAssertEqual(text(a),
            "An \u{00A0} entity, & and an <unknown attr=\"x\">tag</unknown>.")
    }

    func testSynonymsBecomeTheirMarkdown() throws {
        let a = try XCTUnwrap(paragraph(
            "Bold <b>b</b>, <em>em</em>, <s>s</s>, <kbd>Cmd</kbd> and "
            + "<a href=\"https://example.com/a\">to a</a>."))
        XCTAssertEqual(text(a), "Bold b, em, s, Cmd and to a.")
        var seen: Set<String> = []
        for run in a.runs {
            let intent = run.inlinePresentationIntent ?? []
            let piece = String(a[run.range].characters)
            if intent.contains(.stronglyEmphasized), piece == "b" {
                seen.insert("b")
            }
            if intent.contains(.emphasized), piece == "em" { seen.insert("em") }
            if intent.contains(.strikethrough), piece == "s" { seen.insert("s") }
            if intent.contains(.code), piece == "Cmd" { seen.insert("kbd") }
            if run.link?.absoluteString == "https://example.com/a",
               piece == "to a" {
                seen.insert("a")
            }
        }
        XCTAssertEqual(seen, ["b", "em", "s", "kbd", "a"])
    }

    func testATagInsideCodeStaysAsTyped() throws {
        let a = try XCTUnwrap(paragraph("`<br>` and `<sup>x</sup>` stay."))
        XCTAssertEqual(text(a), "<br> and <sup>x</sup> stay.")
        XCTAssertFalse(a.runs.contains { run in
            run[ScriptAttribute.self] != nil
        })
    }

    func testACommentIsDropped() throws {
        let inline = try XCTUnwrap(paragraph("Before <!-- gone --> after."))
        XCTAssertFalse(text(inline).contains("<!--"))
        XCTAssertTrue(text(inline).hasPrefix("Before"))
        let blocks = Markdown.parse("<!-- a block comment\nthat spans lines "
                                    + "-->\n\nStill here.").items
        XCTAssertEqual(blocks.count, 1)
        XCTAssertEqual(blocks.first.flatMap { item in
            if case .paragraph(let a) = item.block { return text(a) }
            return nil
        }, "Still here.")
    }

    func testAnImageTagIsAnImageBlock() throws {
        let doc = Markdown.parse("<img src=\"https://example.com/logo.png\" "
                                 + "alt=\"Logo\" width=\"128\" height=\"64\">")
        if case .image(let alt, let url, let w, let h) = doc.items.first?.block {
            XCTAssertEqual(alt, "Logo")
            XCTAssertEqual(url.absoluteString, "https://example.com/logo.png")
            XCTAssertEqual(w, 128)
            XCTAssertEqual(h, 64)
        } else {
            XCTFail("an <img> alone on its line is an image block")
        }
    }

    func testAnEscapedPipeIsACellCharacterAndCopiesBackEscaped() throws {
        let doc = Markdown.parse("| a | b |\n|---|:-:|\n| x \\| y | z<br>w |")
        guard case .table(let headers, let rows, let aligns)
            = doc.items.first?.block else {
            return XCTFail("expected a table")
        }
        XCTAssertEqual(headers, ["a", "b"])
        XCTAssertEqual(rows, [["x | y", "z<br>w"]])
        let cell = try XCTUnwrap(paragraph("z<br>w"))
        XCTAssertEqual(text(cell), "z\u{2028}w")
        let copied = TableMetrics.serializeMonospaced(
            headers: headers, rows: rows, alignments: aligns)
        XCTAssertTrue(copied.contains("x \\| y"))
        XCTAssertTrue(copied.contains("| ------ | :----: |"), copied)
        let again = Markdown.parse(copied)
        XCTAssertEqual(again.items.first?.block, doc.items.first?.block)
    }

    func testExportsSpellTheBreakAndTheSmallPrint() {
        let doc = Markdown.parse("one<br>two with <small>small</small> and "
                                 + "<u>under</u>.")
        let html = Markdown.html(doc, title: "t")
        XCTAssertTrue(html.contains("one<br>two"))
        XCTAssertTrue(html.contains("<small>small</small>"))
        XCTAssertTrue(html.contains("<u>under</u>"))
        XCTAssertEqual(Markdown.plainText(doc),
                       "one  \ntwo with small and under.\n")
    }

    func testThePlainExportKeepsALinkTargetAndBlankCodeLines() {
        func plain(_ md: String) -> String {
            Markdown.plainText(Markdown.parse(md))
        }
        XCTAssertEqual(plain("See [the docs](https://x.org/d) and "
                             + "<https://y.org>."),
                       "See the docs (https://x.org/d) and https://y.org.\n")
        XCTAssertEqual(plain("**[bold *link*](https://x.org)** end"),
                       "bold link (https://x.org) end\n")
        XCTAssertEqual(plain("- a\n\n  ```\n  l1\n\n  l2\n  ```"),
                       "\u{2022} a\n  l1\n  \n  l2\n")
        XCTAssertEqual(plain("- a\n\n  b\n- c"), "\u{2022} a\n  b\n\u{2022} c\n")
    }

    func testInlineTagsCloseInTheReverseOrderOfTheirOpening() {
        let doc = Markdown.parse("***both*** and **[link](https://e.com/)** "
                                 + "and H<sub>2</sub>O")
        let html = Markdown.html(doc, title: "t")
        XCTAssertTrue(html.contains("<strong><em>both</em></strong>"), html)
        XCTAssertTrue(html.contains("<a href=\"https://e.com/\"><strong>"
                                    + "link</strong></a>"), html)
        XCTAssertTrue(html.contains("H<sub>2</sub>O"), html)
    }

    func testATableAndADisplayCopyAsRichHtmlAndCodeDoesNot() throws {
        let source = "| Planet | Notes |\n|---|---|\n| Earth | home<br>third |"
        let table = AtomicRun(id: "t", range: NSRange(location: 0, length: 0),
                              copy: source,
                              kind: AtomicKind.table.rawValue)
        let html = try XCTUnwrap(richCopy(table))
        XCTAssertTrue(html.contains("<table"), html)
        XCTAssertTrue(html.contains("home<br>third"), html)
        XCTAssertFalse(html.contains("| Planet"), html)
        XCTAssertTrue(html.contains("<table width=\"100%\""), html)
        XCTAssertTrue(html.contains("font-family:-apple-system"), html)
        XCTAssertEqual(plainCopy(table), """
            | Planet | Notes |
            | ------ | ----- |
            | Earth  | home  |
            |        | third |

            """)
        let math = AtomicRun(id: "m", range: NSRange(location: 0, length: 0),
                             copy: "E = mc^2", kind: AtomicKind.math.rawValue)
        XCTAssertNotNil(richCopy(math))
        let code = AtomicRun(id: "c", range: NSRange(location: 0, length: 0),
                             copy: "print(1)", kind: AtomicKind.code.rawValue)
        XCTAssertNil(richCopy(code))
    }

    func testASmallTableGivesItsSpareWidthToTheLastColumn() throws {
        let shares = try XCTUnwrap(TableMetrics.trailingShares(
            naturals: [60, 120], width: 1000, budget: 97.6))
        XCTAssertEqual(shares[0], 60 * TableMetrics.trailingAir / 10,
                       accuracy: 0.001)
        XCTAssertEqual(shares[0] + shares[1], 97.6, accuracy: 0.001)
        XCTAssertNil(TableMetrics.trailingShares(
            naturals: [600, 600], width: 1000, budget: 97.6))
        XCTAssertNil(TableMetrics.trailingShares(
            naturals: [60], width: 1000, budget: 97.6))
    }

    func testACreditIsALinkInTheHtmlAndOnEveryPdfPage() throws {
        let credit = Markdown.Credit(
            text: "Built with Chat\u{1D52}\u{1D4F}F",
            url: try XCTUnwrap(URL(string: "https://leok7v.github.io/ChatOKF/")))
        let doc = Markdown.parse("A line.")
        let html = Markdown.html(doc, title: "t", credit: credit)
        XCTAssertTrue(html.contains("<a href=\"https://leok7v.github.io/"
                                    + "ChatOKF/\">Built with Chat"))
        XCTAssertFalse(Markdown.html(doc, title: "t").contains("Built with"))
        let pdf = try XCTUnwrap(MarkdownPDF.data(doc, title: "t",
                                                 credit: credit))
        let raw = String(decoding: pdf, as: UTF8.self)
        XCTAssertTrue(raw.contains("leok7v.github.io/ChatOKF"))
        let plain = try XCTUnwrap(MarkdownPDF.data(doc, title: "t"))
        XCTAssertFalse(String(decoding: plain, as: UTF8.self)
            .contains("leok7v.github.io"))
    }

    static let page = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width">
        <title>1 Minute Timer</title>
        <style>
          * { margin: 0; }
          body { font-family: system-ui; text-align: center; }
          #display { font-size: 96px; margin: 20px 0; }
          button { font-size: 20px; padding: 10px 24px; }
        </style>
        </head>
        <body>
        <h1>1 Minute Timer</h1>
        <div id="display">01:00</div>
        <button id="start">Start</button>

        <script>
          let secondsLeft = 60;
          function render() {
            const m = String(Math.floor(secondsLeft / 60)).padStart(2, '0');
            const s = String(secondsLeft % 60).padStart(2, '0');
            display.textContent = m + ':' + s;
          }
        </script>
        </body>
        </html>
        """

    static let reply = "Sure, here is a page that counts down a minute.\n\n"
        + page + "\n\nLet me fix that carefully."

    func testAnUnfencedPageIsOneHtmlCodeBlock() {
        let code = Markdown.Block.code(language: "html", text: Self.page)
        for md in [Self.reply, "Here it is:\n" + Self.page + "\n"] {
            let got = Markdown.parse(md).items.map { item in item.block }
            var codes: [Markdown.Block] = []
            for block in got {
                if case .code = block { codes.append(block) }
            }
            XCTAssertEqual(codes, [code], md)
            XCTAssertEqual(got.dropFirst().first, code, md)
        }
        let after = Markdown.parse(Self.reply).items.last?.block
        if case .paragraph(let a)? = after {
            XCTAssertEqual(text(a), "Let me fix that carefully.")
        } else {
            XCTFail("the prose after </html> is a paragraph again")
        }
    }

    func testAFenceAndAnInlineTagStayAsTheyWere() throws {
        let fenced = "```html\n<html>\n  <p>x</p>\n</html>\n```"
        let got = Markdown.parse("Some <b>bold</b> prose.\n\n" + fenced)
            .items.map { item in item.block }
        XCTAssertEqual(got.count, 2)
        XCTAssertEqual(got.last, .code(language: "html",
                                       text: "<html>\n  <p>x</p>\n</html>"))
        let a = try XCTUnwrap(paragraph("Some <b>bold</b> prose."))
        XCTAssertEqual(text(a), "Some bold prose.")
        XCTAssertTrue(a.runs.contains { run in
            run.inlinePresentationIntent?.contains(.stronglyEmphasized)
                == true && String(a[run.range].characters) == "bold"
        })
        XCTAssertNotNil(paragraph("The <html> tag is the root."))
    }

}
