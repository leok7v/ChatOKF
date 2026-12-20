import XCTest
@testable import MD

// Dollar amounts in prose are not inline math; the sentence is verbatim
// from a Qwen3.5-4B transcript.
final class CurrencyTests: XCTestCase {

    private func texts(_ s: String) -> [String] {
        TeX.split(s).compactMap { seg in
            if case let .text(t) = seg { return t }
            return nil
        }
    }

    private func maths(_ s: String) -> [String] {
        TeX.split(s).compactMap { seg in
            if case let .math(m, _) = seg { return m }
            return nil
        }
    }

    func testAPriceIsNotAFormula() {
        let s = "The bat costs $1.10 and the ball costs $0.05."
        XCTAssertEqual(maths(s), [])
        XCTAssertEqual(texts(s).joined(), s)
    }

    func testTwoPricesDoNotPairIntoOneSpan() {
        let s = "The total is $1.10, and the bat costs $1 more than the ball."
        XCTAssertEqual(maths(s), [])
        XCTAssertEqual(texts(s).joined(), s)
    }

    func testRealInlineMathStillParses() {
        XCTAssertEqual(maths("The sum is $b + (1 + b) = 1.10$ exactly."),
                       ["b + (1 + b) = 1.10"])
        XCTAssertEqual(maths("so $2b + 1 = 1.10$."), ["2b + 1 = 1.10"])
        XCTAssertEqual(maths("let $x$ be free"), ["x"])
    }

    // The whole transcript line: currency and algebra interleaved.
    func testMixedProseKeepsMoneyAndTypesetsAlgebra() {
        let s = "The total cost is $1.10, and the bat costs $1 more than "
            + "the ball. Then the bat = $1 + b$. The sum is "
            + "$b + (1 + b) = 1.10$. So $2b + 1 = 1.10$. Subtract 1: "
            + "$2b = 0.10$. Divide by 2: $b = 0.05$. The ball costs $0.05."
        XCTAssertEqual(maths(s), ["1 + b", "b + (1 + b) = 1.10",
                                  "2b + 1 = 1.10", "2b = 0.10", "b = 0.05"])
        let joined = texts(s).joined()
        XCTAssertTrue(joined.contains("$1.10, and the bat costs $1 more"),
                      "money lost its sign: \(joined)")
        XCTAssertTrue(joined.hasSuffix("The ball costs $0.05."),
                      "trailing amount lost its sign: \(joined)")
    }

    // A span opened by a space is prose ("cost $ 5"), and an escaped \$
    // was already literal before this rule.
    func testSpacedAndEscapedDollarsStayText() {
        XCTAssertEqual(maths("cost $ 5 $ each"), [])
        XCTAssertEqual(texts("a \\$5 bill").joined(), "a $5 bill")
    }

    func testDisplayMathIsUntouched() {
        XCTAssertEqual(maths("see $$x^2$$ here"), ["x^2"])
    }

    func testDollarsInsideACodeTagStayCode() {
        let cases: [(String, String, [String])] = [
            ("Set <code>$PATH</code> and <code>$HOME</code> ok",
             "Set $PATH and $HOME ok", ["$PATH", "$HOME"]),
            ("Use <code>$HOME$</code> now", "Use $HOME$ now", ["$HOME$"]),
            ("Press <kbd>$</kbd> then <kbd>$</kbd>", "Press $ then $",
             ["$", "$"]),
        ]
        for (md, shown, codes) in cases {
            let a = Markdown.inline(md)
            XCTAssertEqual(String(a.characters), shown)
            let got = a.runs.filter { run in
                run.inlinePresentationIntent?.contains(.code) == true
            }.map { run in String(a[run.range].characters) }
            XCTAssertEqual(got, codes, md)
        }
    }

    func testAPriceLegendIsNotADisplay() {
        let legends = [
            "$ - cheap\n$$ - moderate\n$$$ - expensive",
            "$ - cheap\n\n$$ - moderate\n\n$$$ - expensive",
            "- $ - cheap\n- $$ - moderate\n- $$$ - expensive",
        ]
        for md in legends {
            let plain = Markdown.plainText(Markdown.parse(md))
            XCTAssertTrue(plain.contains("$$ - moderate"), plain)
            XCTAssertTrue(plain.contains("$$$ - expensive"), plain)
        }
        let open = Markdown.parse("Prices:\n\n$$ and up\n\nMore text.\n\n# H")
        XCTAssertEqual(open.items.count, 4)
        XCTAssertEqual(Markdown.parse("$$ E = mc^2").items.first?.block,
                       .math("E = mc^2"))
        XCTAssertEqual(Markdown.parse("$$\nspeed = x\n$$").items.first?.block,
                       .math("speed = x"))
    }

    func testAnUnclosedDollarStaysText() {
        let s = "it costs $5"
        XCTAssertEqual(maths(s), [])
        XCTAssertEqual(texts(s).joined(), s)
    }
}
