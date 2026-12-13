import CoreText
import ImageIO
import XCTest
@testable import MD

@MainActor
final class KaTeXRoundTripTests: XCTestCase {

    static let size: CGFloat = 40

    static let story: [(name: String, tex: String)] = [
        ("euler-identity", "e^{i\\pi} + 1 = 0"),
        ("euler-formula", "e^{ix} = \\cos x + i \\sin x"),
        ("euler-unit", "i^2 = -1"),
        ("euler-series", "e^{x} = \\sum_{n=0}^{\\infty} \\frac{x^n}{n!}"),
        ("euler-limit",
         "e = \\lim_{n \\to \\infty} \\left( 1 + \\frac{1}{n} \\right)^n"),
        ("euler-fraction",
         "e = 2 + \\frac{1}{1 + \\frac{1}{2 + \\frac{1}{1 + \\cdots}}}"),
        ("euler-cosine", "\\cos x = \\frac{e^{ix} + e^{-ix}}{2}"),
        ("euler-modulus",
         "\\forall x \\in \\mathbb{R} : \\left| e^{ix} \\right| = "
         + "\\sqrt{\\cos^2 x + \\sin^2 x} = 1"),
        ("euler-braces",
         "e^{i\\pi} = \\underbrace{\\cos \\pi}_{-1} + "
         + "i \\underbrace{\\sin \\pi}_{0}"),
        ("euler-steps",
         "\\begin{aligned} e^{i\\pi} &= \\cos \\pi + i \\sin \\pi "
         + "\\\\ &= -1 \\end{aligned}"),
        ("euler-moivre",
         "\\left( \\cos x + i \\sin x \\right)^n = "
         + "\\cos nx + i \\sin nx"),
        ("euler-rotation",
         "\\begin{pmatrix} \\cos \\theta & -\\sin \\theta \\\\ "
         + "\\sin \\theta & \\cos \\theta \\end{pmatrix}"),
        ("euler-roots", "\\sum_{k=0}^{n-1} e^{2 \\pi i k / n} = 0"),
        ("euler-root-cases",
         "z^n = 1 \\iff z = e^{2 \\pi i k / n}, \\quad "
         + "k = 0, 1, \\ldots, n - 1"),
        ("euler-fourier",
         "\\hat{f}(\\xi) = \\int_{-\\infty}^{\\infty} f(x) "
         + "e^{-2 \\pi i x \\xi} \\, dx"),
        ("euler-basel",
         "\\sum_{n=1}^{\\infty} \\frac{1}{n^2} = \\frac{\\pi^2}{6}"),
        ("euler-product",
         "\\zeta(s) = \\sum_{n=1}^{\\infty} \\frac{1}{n^s} = "
         + "\\prod_{p \\text{ prime}} \\frac{1}{1 - p^{-s}}"),
        ("euler-stirling",
         "n! \\approx \\sqrt{2 \\pi n} "
         + "\\left( \\frac{n}{e} \\right)^n"),
        ("euler-binomial",
         "(1 + x)^n = \\sum_{k=0}^{n} \\binom{n}{k} x^k"),
        ("euler-sign",
         "\\operatorname{sgn} x = \\begin{cases} 1 & x > 0 \\\\ "
         + "0 & x = 0 \\\\ -1 & x < 0 \\end{cases}"),
        ("euler-boxed", "\\boxed{e^{i\\pi} + 1 = 0}"),
        ("euler-underline", "\\underline{e^{i\\pi} = -1}"),
    ]

    static var corpus: [(name: String, tex: String)] {
        KaTeXGoldenTests.corpus + story
    }

    private func folder() throws -> String {
        try XCTUnwrap(ProcessInfo.processInfo.environment["KATEX_RT_DIR"])
    }

    private func rows(_ file: String) -> [[Substring]] {
        let text = (try? String(contentsOfFile: file, encoding: .utf8)) ?? ""
        return text.split(separator: "\n").map { row in
            row.split(separator: "\t", omittingEmptySubsequences: false)
        }
    }

    private func picture(_ tex: String, to path: String) {
        let white = CGColor(red: 1, green: 1, blue: 1, alpha: 1)
        let black = CGColor(red: 0, green: 0, blue: 0, alpha: 1)
        let url = URL(fileURLWithPath: path) as CFURL
        if let layout = TeX.layout(tex, size: KaTeXRoundTripTests.size),
           let cg = layout.cgImage(scale: 2, padding: 24, background: white,
                                   color: black),
           let dst = CGImageDestinationCreateWithURL(
               url, "public.png" as CFString, 1, nil) {
            CGImageDestinationAddImage(dst, cg, nil)
            CGImageDestinationFinalize(dst)
        }
    }

    func testRenderTheCorpusAndTheAnswers() throws {
        let env = ProcessInfo.processInfo.environment
        try XCTSkipIf(env["KATEX_RT_DIR"] == nil,
                      "set KATEX_RT_DIR to run the experiment")
        let dir = try folder()
        let corpus = KaTeXRoundTripTests.corpus
        for entry in corpus {
            picture(entry.tex, to: dir + "/" + entry.name + ".png")
        }
        try corpus.map { e in e.name + "\t" + e.tex }
            .joined(separator: "\n")
            .write(toFile: dir + "/corpus.tsv", atomically: true,
                   encoding: .utf8)
        for c in rows(dir + "/answers.tsv") where c.count >= 3 {
            let to = dir + "/rec-" + c[0]
            try FileManager.default.createDirectory(
                atPath: to, withIntermediateDirectories: true)
            picture(String(c[2]), to: to + "/" + c[1] + ".png")
        }
    }

    static func level(_ asked: String, _ answer: String) -> String {
        let was = KaTeXGoldenTests.record("f", asked).dropLast()
        let ran = KaTeXGoldenTests.record("f", answer)
        let got = ran.dropLast()
        let shape = { (lines: ArraySlice<String>) in
            lines.dropFirst().map { l in
                l.split(separator: " ").prefix(2).joined(separator: " ")
            }
        }
        var out = "refused"
        if ran.first != "f REFUSED" {
            out = shape(was) == shape(got) ? "glyphs" : "differs"
            if KaTeXGoldenTests.drift(was.joined(separator: "\n"),
                                      got.joined(separator: "\n")).isEmpty {
                out = "exact"
            }
        }
        return out
    }

    func testScoreTheAnswers() throws {
        let env = ProcessInfo.processInfo.environment
        try XCTSkipIf(env["KATEX_RT_DIR"] == nil,
                      "set KATEX_RT_DIR to run the experiment")
        let dir = try folder()
        let asked = Dictionary(
            uniqueKeysWithValues: KaTeXRoundTripTests.corpus.map { e in
                (e.name, e.tex)
            })
        var out: [String] = []
        for c in rows(dir + "/answers.tsv") where c.count >= 3 {
            if let tex = asked[String(c[1])] {
                let level = KaTeXRoundTripTests.level(tex, String(c[2]))
                out.append("\(c[0])\t\(c[1])\t\(level)\t\(c[2])")
            }
        }
        try out.joined(separator: "\n").write(
            toFile: dir + "/results.tsv", atomically: true, encoding: .utf8)
    }

    func testTheLevelsOfAnAnswer() {
        typealias T = KaTeXRoundTripTests
        XCTAssertEqual(T.level("\\frac{a}{b}", "\\frac{a}{b}"), "exact")
        XCTAssertEqual(T.level("\\frac{a}{b}", "{a \\over b}"), "exact")
        XCTAssertEqual(T.level("a + b", "a+b"), "exact")
        XCTAssertEqual(T.level("\\frac{a}{b}", "a/b"), "differs")
        XCTAssertEqual(T.level("\\frac{a}{b}", "\\llllll"), "refused")
        XCTAssertEqual(T.level("a + b", "a \\ny b"), "refused")
    }

    func testEachFormulaOfTheStoryLaysOut() {
        let refused = KaTeXRoundTripTests.story.filter { entry in
            TeX.layout(entry.tex, size: 20) == nil
        }
        XCTAssertEqual(refused.map { one in one.name }, [])
        let names = KaTeXRoundTripTests.corpus.map { one in one.name }
        XCTAssertEqual(Set(names).count, names.count)
    }
}
