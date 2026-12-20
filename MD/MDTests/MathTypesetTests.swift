import XCTest
@testable import MD

// The typesetting path, from the markdown a model emits to a laid-out
// formula; fontIsBundled is the one a Mac cannot fail on its own.
@MainActor
final class MathTypesetTests: XCTestCase {

    func testFontIsBundled() {
        let dir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Resources")
        let url = Res.url("STIXTwoMath", "otf", dev: dir)
        XCTAssertNotNil(url, "the math font is not found by the resource "
                             + "seam, so iOS has no MATH-table font at all")
    }

    func testDisplayBecomesItsOwnBlock() {
        let doc = Markdown.parse("before\n\n$$\nx^2 + y^2 = z^2\n$$\n\nafter")
        let maths = doc.items.compactMap { item -> String? in
            if case .math(let tex) = item.block { return tex }
            return nil
        }
        XCTAssertEqual(maths, ["x^2 + y^2 = z^2"])
        XCTAssertEqual(doc.items.count, 3)
    }

    func testOneLineDisplayIsAlsoABlock() {
        let doc = Markdown.parse("$$ E = mc^2 $$")
        XCTAssertEqual(doc.items.count, 1)
        if case .math(let tex) = doc.items[0].block {
            XCTAssertEqual(tex, "E = mc^2")
        } else {
            XCTFail("expected a math block, got \(doc.items[0].block)")
        }
    }

    // Math off means the dollars are literal text, so nothing may open a
    // display and swallow the rest of the document.
    func testMathOffLeavesTheDollarsAlone() {
        let doc = Markdown.parse("$$ E = mc^2 $$", math: false)
        XCTAssertEqual(doc.items.count, 1)
        if case .math = doc.items[0].block {
            XCTFail("a display was opened with math disabled")
        }
    }

    func testEngineLaysOutAFormula() throws {
        let layout = try XCTUnwrap(TeX.layout("\\frac{a}{b}", size: 20),
                                   "the engine refused an ordinary fraction")
        XCTAssertGreaterThan(layout.width, 0)
        XCTAssertGreaterThan(layout.height, 0)
    }

    func testTwoHundredNestedBracesThrowRatherThanCrash() {
        let deep = String(repeating: "{", count: 200) + "x"
            + String(repeating: "}", count: 200)
        XCTAssertThrowsError(try Parser.parse(deep))
        XCTAssertNil(TeX.layout(deep, size: 20))
        XCTAssertFalse(TeX.parses(deep))
    }

    func testDeepScriptsAndRadicalsThrowToo() {
        let scripts = String(repeating: "x^{", count: 200) + "x"
            + String(repeating: "}", count: 200)
        XCTAssertThrowsError(try Parser.parse(scripts))
        let radicals = String(repeating: "\\sqrt", count: 200) + "x"
        XCTAssertThrowsError(try Parser.parse(radicals))
        let fractions = String(repeating: "\\frac{a}{", count: 200) + "x"
            + String(repeating: "}", count: 200)
        XCTAssertThrowsError(try Parser.parse(fractions))
    }

    func testAHugeLengthOrSizeIsBoundedOrRefused() {
        let nines = String(repeating: "9", count: 400)
        let deep = String(repeating: "\\frac{a}{", count: 200) + "x"
            + String(repeating: "}", count: 200)
        let sources = ["a\\kern{99999999999999999999pt}b",
                       "\\rule{1e30pt}{1pt}",
                       "\\rule{99999999999pt}{99999999999pt}",
                       "a\\hspace{\(nines)em}b", "a\\\\[\(nines)pt]b", deep]
        let sizes: [CGFloat] = [22, 1e30, .infinity, .nan, -4]
        for tex in sources {
            for size in sizes {
                let layout = TeX.layout(tex, size: size)
                let extent = max(layout?.width ?? 0, layout?.height ?? 0)
                XCTAssertFalse(extent > KaTeX.maxExtent,
                               "\(tex.prefix(24)) at \(size): \(extent)")
                _ = layout?.cgImage(scale: 3, padding: 4)
            }
        }
        for side in [CGFloat(2e20), .infinity, .nan, -1, 20000] {
            let pixels = MathLayout.rasterSize(CGSize(width: side,
                                                      height: 10))
            XCTAssertEqual(pixels.width, 0, "\(side)")
        }
        XCTAssertEqual(MathLayout.rasterSize(
            CGSize(width: 99.2, height: 10)).width, 100)
        XCTAssertNil(TeX.layout("x", size: 1e30))
        XCTAssertNotNil(TeX.layout("a\\kern{12pt}b\\rule{1em}{0.5pt}",
                                   size: 22))
    }

    func testAHugeImageSideIsClamped() throws {
        let nines = String(repeating: "9", count: 30)
        let url = try XCTUnwrap(URL(string: "https://e.com/p.png"))
        for md in ["![p](https://e.com/p.png){width=\(nines) height=\(nines)}",
                   "<img src=\"https://e.com/p.png\" width=\"\(nines)\">"] {
            let doc = Markdown.parse(md)
            var side: CGFloat = -1
            if case .image(_, _, let w, _)? = doc.items.first?.block {
                side = w ?? -1
            }
            XCTAssertEqual(side, Markdown.maxImageSide, md)
            if side <= Markdown.maxImageSide {
                let png = Data([0x89, 0x50, 0x4E, 0x47])
                XCTAssertTrue(Markdown.html(doc, title: "t",
                                            images: [url: png])
                                  .contains("width:16384px"), md)
            }
        }
    }

    func testThirtyNestedBracesStillParse() {
        let nested = String(repeating: "{", count: 30) + "x"
            + String(repeating: "}", count: 30)
        XCTAssertNoThrow(try Parser.parse(nested))
        XCTAssertNotNil(TeX.layout(nested, size: 20))
    }

    // A refusal must fall back rather than vanish: the Unicode spelling is
    // readable where an empty box is not.
    func testAnUnknownMacroStillReads() {
        XCTAssertNil(TeX.layout("\\notarealmacro{x}", size: 20))
        let spelled = String(TeX.render("\\alpha + \\beta").characters)
        XCTAssertEqual(spelled, "\u{03B1} + \u{03B2}")
    }

    // The control-word boundary. Without it a token map substitution fires
    // inside a longer command and the fallback text reads as gibberish.
    func testASubstitutionStopsAtTheWordBoundary() {
        let spelled = String(TeX.render("\\newcommand").characters)
        XCTAssertFalse(spelled.contains("\u{2260}"),
                       "\\ne matched inside \\newcommand: \(spelled)")
    }

    // Rows and columns without an environment around them.
    func testRowsWithoutAnEnvironment() throws {
        let rows = try XCTUnwrap(TeX.layout("a \\\\ b", size: 20))
        let one = try XCTUnwrap(TeX.layout("a", size: 20))
        XCTAssertGreaterThan(rows.height, one.height)
        XCTAssertNotNil(TeX.layout("x &= 1 \\\\ y &= 2", size: 20))
    }

    // A paragraph that is nothing but TeX becomes a display, so it is
    // typeset rather than read out as a wall of backslashes.
    func testBareTeXParagraphBecomesADisplay() {
        let doc = Markdown.parse("\\frac{a}{b} + \\sqrt{c}")
        XCTAssertEqual(doc.items.count, 1)
        if case .math(let tex) = doc.items[0].block {
            XCTAssertEqual(tex, "\\frac{a}{b} + \\sqrt{c}")
        } else {
            XCTFail("expected a math block, got \(doc.items[0].block)")
        }
    }

    // The test has to be strict enough that prose can never pass it.
    func testProseMentioningAMacroStaysProse() {
        for source in ["\\alpha is the first letter",
                       "\\frac is how you write a fraction",
                       "\\\\server\\share\\path",
                       "just ordinary words"] {
            let doc = Markdown.parse(source)
            if case .math = doc.items[0].block {
                XCTFail("typeset prose: \(source)")
            }
        }
    }

    // A command that expands to NOTHING is matched whatever its case, or
    // \RIGHT for \right leaves RIGHT shouted mid-formula.
    func testAMiscasedNoOpCommandStillVanishes() {
        for source in [#"\left(\sum_i a_i\right)"#,
                       #"\LEFT(\sum_i a_i\RIGHT)"#,
                       #"\Left(\sum_i a_i\Right)"#] {
            let out = String(TeX.render(source).characters)
            XCTAssertFalse(out.lowercased().contains("right"), out)
            XCTAssertFalse(out.lowercased().contains("left"), out)
            XCTAssertTrue(out.contains("\u{2211}"), out)
        }
    }

    // Case folding is ONLY for the no-ops.
    func testAMiscasedRealCommandIsNotFolded() {
        let out = String(TeX.render(#"\ALPHA + \beta"#).characters)
        XCTAssertFalse(out.contains("\u{03B1}"), out)
        XCTAssertFalse(out.contains("\\"), out)
        XCTAssertTrue(out.contains("\u{03B2}"), out)
    }

    func testScriptTagsBecomeRunsAndUnicode() {
        let doc = Markdown.parse("m<sup>2</sup> and H<sub>2</sub>O")
        guard case .paragraph(let attr) = doc.items[0].block else {
            return XCTFail("expected a paragraph")
        }
        let levels = attr.runs.compactMap { run in run[ScriptAttribute.self] }
        XCTAssertEqual(levels, [1, -1])
        XCTAssertEqual(TeX.unicodeScript("2", superscript: true), "\u{00B2}")
        XCTAssertEqual(TeX.unicodeScript("2", superscript: false), "\u{2082}")
    }

    // Every character or none: a half-mapped run reads as a typo.
    func testAnUnmappableScriptFallsBackWhole() {
        XCTAssertEqual(TeX.unicodeScript("qq", superscript: true), "(qq)")
    }

    // Nesting unwinds inside out, and a raw cell is what the table measurers
    // see, so this is the form a column width is computed against.
    func testNestedScriptTagsUnwind() {
        XCTAssertEqual(TeX.scriptsToUnicode("m<sub>DO<sub>2</sub></sub>"),
                       "m(DO\u{2082})")
    }

    func testPlainExportSpendsUnicodeForScripts() {
        let doc = Markdown.parse("m<sup>2</sup>")
        let out = Markdown.plainText(doc)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(out, "m\u{00B2}")
    }

    func testHtmlExportGivesTheTagBack() {
        let doc = Markdown.parse("m<sup>2</sup>")
        let out = Markdown.html(doc, title: "t")
        XCTAssertTrue(out.contains("<sup>2</sup>"), out)
    }

    // A display survives the exports too, in the spelling each medium wants.
    func testExportsCarryTheDisplay() {
        let doc = Markdown.parse("$$ E = mc^2 $$")
        XCTAssertTrue(Markdown.plainText(doc).contains("$$"),
                      Markdown.plainText(doc))
        XCTAssertTrue(Markdown.html(doc, title: "t").contains("mc"),
                      Markdown.html(doc, title: "t"))
    }
}
