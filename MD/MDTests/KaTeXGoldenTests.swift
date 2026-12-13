import CoreText
import XCTest
@testable import MD

@MainActor
final class KaTeXGoldenTests: XCTestCase {

    // Chosen to reach every builder with its own layout rule at least once,
    // plus the shapes that arrive from real documents.
    static let corpus: [(name: String, tex: String)] = [
        ("plain", "a + b = c"),
        ("frac", "\\frac{a}{b}"),
        ("nested-frac", "\\frac{\\frac{a}{b}}{\\frac{c}{d}}"),
        ("sqrt", "\\sqrt{x}"),
        ("root", "\\sqrt[3]{x}"),
        ("sup", "x^2"),
        ("sub", "x_i"),
        ("supsub", "x_i^2"),
        ("deep-script", "e^{x^{y^{z}}}"),
        ("sum", "\\sum_{i=1}^{n} i"),
        ("int", "\\int_0^\\infty e^{-x} dx"),
        ("prod", "\\prod_{k=1}^{n} k"),
        ("lim", "\\lim_{x \\to 0} \\frac{\\sin x}{x}"),
        ("delims", "\\left( \\frac{a}{b} \\right)"),
        ("big-delims", "\\left[ \\sum_{i=1}^{n} x_i \\right]"),
        ("braces", "\\left\\{ x : x > 0 \\right\\}"),
        ("greek", "\\alpha \\beta \\gamma \\Delta \\Omega"),
        ("operators", "a \\times b \\div c \\pm d \\cdot e"),
        ("relations", "a \\le b \\ge c \\neq d \\approx e"),
        ("accents", "\\hat{x} \\bar{y} \\vec{z} \\dot{w}"),
        ("text", "\\text{if } x > 0 \\text{ then}"),
        ("mathbb", "\\mathbb{R} \\mathbb{N} \\mathbb{Z}"),
        ("mathcal", "\\mathcal{L} \\mathcal{F}"),
        ("matrix", "\\begin{matrix} a & b \\\\ c & d \\end{matrix}"),
        ("pmatrix", "\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}"),
        ("aligned", "\\begin{aligned} x &= 1 \\\\ y &= 2 \\end{aligned}"),
        ("under-over", "\\underline{x + y} \\overline{z}"),
        ("brace-limits",
         "\\overbrace{a + b}^{n} + \\underbrace{c + d}_{m}"),
        ("stacks", "\\overset{?}{=} \\underset{x}{\\max} \\stackrel{def}{=}"),
        ("boxed", "\\boxed{E = mc^2}"),
        ("phantoms",
         "a \\phantom{bb} c \\hphantom{x} d \\vphantom{\\frac{a}{b}} e"),
        ("colour", "\\color{red} x + \\textcolor{#0000ff}{y}"),
        ("extensible", "A \\xrightarrow{f} B \\xleftarrow[g]{h} C"),
        ("middle", "\\left( a \\middle| b \\right)"),
        ("struck", "a \\not= b \\cancel{x + y}"),
        ("rule-smash", "\\rule{1em}{0.5pt} \\smash{y} \\smash[t]{z}"),
        ("cases", "\\begin{cases} a & x > 0 \\\\ b & x \\le 0 \\end{cases}"),
        ("binom", "\\binom{n}{k}"),
        ("overline", "\\overline{a + b}"),
        ("underline", "\\underline{a + b}"),
        ("stacked", "\\frac{\\sum_{i} x_i}{\\sqrt{n}}"),
        ("quadratic", "x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}"),
        ("implicit-rows", "a \\\\ b \\\\ c"),
        ("implicit-align", "x &= 1 \\\\ y &= 2"),
        ("spacing", "a \\, b \\; c \\quad d \\qquad e"),
        ("styles", "\\displaystyle \\frac{a}{b} \\textstyle \\frac{c}{d}"),
        ("array-spec",
         "\\begin{array}{lcr} a & b & c \\\\ dd & ee & ff \\end{array}"),
        ("operatorname", "\\operatorname*{arg\\,max}_x f(x)"),
        ("delimiter-sizes", "\\big( \\Big( \\bigg( \\Bigg("),
        ("angles", "\\left< x \\right>"),
        ("logic", "P \\iff Q \\land R \\lor S \\implies T"),
        ("modular", "a \\bmod b \\quad x \\equiv 1 \\pmod{n}"),
        ("infix", "{a \\over b} + {n \\choose k}"),
        ("long-brace",
         "\\overbrace{a+b+c+d+e+f+g+h+i+j+k+l+m}^{n}"),
        ("long-arrow", "A \\xrightarrow[\\text{a long label}]{f} B"),
        ("cjk-text", "\\text{\u{4E2D}\u{6587}} = x"),
    ]

    static var goldenURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("katex-golden.txt")
    }

    static let tolerance = 0.01
    static let textTolerance = 0.05
    static let inkTolerance = 0.10

    static func f(_ v: CGFloat) -> String {
        String(format: "%.4f", abs(v) < 0.00005 ? 0 : v)
    }

    static func hex(_ color: CGColor?) -> String {
        let c = color?.components ?? []
        return c.count < 3 ? "-" : c.prefix(3).map { v in
            String(format: "%02x", Int((v * 255).rounded()))
        }.joined()
    }

    static func drawn(_ box: Box, x: CGFloat, y: CGFloat, ink: CGColor?,
                      font: MathFontFile, into out: inout [String]) {
        let color = box.color ?? ink
        let at = f(x) + " " + f(y)
        switch box.kind {
        case .glyph(let g, let size):
            let name = CTFontCopyNameForGlyph(font.ctFont(size), g)
                as String? ?? "gid\(g)"
            out.append("  g \(name) \(hex(color)) \(f(size)) \(at)")
        case .line(let line):
            let w = CTLineGetTypographicBounds(line, nil, nil, nil)
            out.append("  t \(CTLineGetGlyphCount(line)) \(hex(color)) "
                       + at + " " + f(CGFloat(w)))
        case .rule:
            out.append("  r \(hex(color)) \(f(x)) \(f(y - box.depth)) "
                       + f(box.width) + " " + f(box.height + box.depth))
        case .diagonal:
            out.append("  d \(hex(color)) \(f(x)) \(f(y - box.depth)) "
                       + f(box.width) + " " + f(box.height + box.depth)
                       + " " + f(box.stroke))
        case .list:
            break
        }
        for (child, dx, dy) in box.children {
            drawn(child, x: x + dx, y: y + dy, ink: color, font: font,
                  into: &out)
        }
    }

    static func marked(_ image: CGImage) -> Int {
        var out = 0
        if let data = image.dataProvider?.data as Data? {
            let row = image.bytesPerRow
            for y in 0..<image.height {
                for x in 0..<image.width where data[y * row + x * 4 + 3] > 0 {
                    out += 1
                }
            }
        }
        return out
    }

    static func inked(_ image: CGImage) -> String {
        "  ink \(image.width) \(image.height) "
            + f(CGFloat(marked(image))
                / CGFloat(max(1, image.width * image.height)))
    }

    static func record(_ name: String, _ tex: String) -> [String] {
        var out = [name + " REFUSED"]
        if let layout = TeX.layout(tex, size: 20) {
            out = ["\(name) \(f(layout.width)) \(f(layout.ascent)) "
                   + "\(f(layout.descent)) \(f(layout.bodyOrigin))"]
            MathFontFile.lock.lock()
            drawn(layout.box, x: 0, y: 0, ink: nil, font: layout.font,
                  into: &out)
            MathFontFile.lock.unlock()
            let image = layout.cgImage(scale: 2, padding: 8,
                                       background: nil, color: nil)
            out.append(image.map { cg in inked(cg) } ?? "  ink none")
        }
        return out
    }

    static func current() -> String {
        corpus.flatMap { entry in record(entry.name, entry.tex) }
            .joined(separator: "\n") + "\n"
    }

    static func allowed(_ kind: Substring, _ field: Int,
                        _ pinned: Double) -> Double {
        var out = tolerance
        if kind == "t" { out = textTolerance }
        if kind == "ink" {
            out = field == 3 ? max(0.002, pinned * inkTolerance) : 1
        }
        return out
    }

    static func differs(_ pinned: Substring, _ ran: Substring) -> String? {
        let was = pinned.split(separator: " ")
        let now = ran.split(separator: " ")
        var out: String? = was.count == now.count ? nil : "another shape"
        for (i, pair) in zip(was, now).enumerated() where out == nil {
            if let a = Double(pair.0), let b = Double(pair.1) {
                if abs(a - b) > allowed(was[0], i, a) {
                    out = String(format: "field %d moved by %.4f", i, b - a)
                }
            } else if pair.0 != pair.1 {
                out = "\(pair.0) became \(pair.1)"
            }
        }
        return out
    }

    static func drift(_ golden: String, _ now: String) -> [String] {
        let was = golden.split(separator: "\n")
        let ran = now.split(separator: "\n")
        var out: [String] = was.count == ran.count ? []
            : ["\(was.count) lines pinned, \(ran.count) ran"]
        var formula = Substring("")
        for (a, b) in zip(was, ran) {
            if !a.hasPrefix(" ") { formula = a.split(separator: " ")[0] }
            if let why = differs(a, b) {
                out.append("\(formula): \(why)\n  pin: \(a)\n  run: \(b)")
            }
        }
        return out
    }

    func testLayoutIsUnchanged() throws {
        let now = Self.current()
        let golden = try? String(contentsOf: Self.goldenURL, encoding: .utf8)
        let updating = ProcessInfo.processInfo
            .environment["KATEX_GOLDEN_UPDATE"] != nil
        if updating || golden == nil {
            try now.write(to: Self.goldenURL, atomically: true,
                          encoding: .utf8)
            XCTAssertTrue(updating, "WROTE a missing baseline, run again")
        } else {
            let moved = Self.drift(golden!, now)
            XCTAssertTrue(moved.isEmpty, "KaTeX draws \(moved.count) "
                          + "item(s) another way:\n"
                          + moved.prefix(40).joined(separator: "\n"))
        }
    }

    func testAMovedGlyphIsNamedAndASmallDriftPasses() {
        let pin = "frac 17.7667 22.3800 13.0400 0.0000\n"
            + "  g a - 14.0000 4.6100 12.3000\n  ink 68 103 0.0400\n"
        let near = pin.replacingOccurrences(of: "12.3000", with: "12.3050")
            .replacingOccurrences(of: "0.0400", with: "0.0430")
        let far = pin.replacingOccurrences(of: "12.3000", with: "12.7200")
        let other = pin.replacingOccurrences(of: "g a ", with: "g b ")
        XCTAssertEqual(Self.drift(pin, near), [])
        XCTAssertEqual(Self.drift(pin, far).count, 1)
        XCTAssertTrue(Self.drift(pin, far)[0].contains("moved by 0.4200"))
        XCTAssertTrue(Self.drift(pin, other)[0].contains("a became b"))
    }

    private func measured(_ tex: String,
                          display: Bool = true) throws -> MathLayout {
        try XCTUnwrap(TeX.layout(tex, size: 20, display: display), tex)
    }

    private static func rules(in box: Box) -> [Box] {
        var found: [Box] = []
        if case .rule = box.kind { found.append(box) }
        for child in box.children { found += rules(in: child.box) }
        return found
    }

    func testTextIsUprightAndOverlineIsARule() throws {
        XCTAssertEqual(try measured("\\text{ab}").width,
                       try measured("\\mathrm{ab}").width, accuracy: 0.01)
        let base = try measured("abc").width
        let bars = Self.rules(in: try measured("\\overline{abc}").box)
        XCTAssertTrue(bars.contains { bar in bar.width >= base - 0.01 })
    }

    func testArraysReadTheirSpecAndDropATrailingRow() throws {
        XCTAssertEqual(
            try measured("\\begin{array}{cc} a & b \\end{array}").width,
            try measured("\\begin{matrix} a & b \\end{matrix}").width,
            accuracy: 0.01)
        XCTAssertEqual(try measured("a \\\\ b \\\\").height,
                       try measured("a \\\\ b").height, accuracy: 0.01)
        XCTAssertEqual(
            try measured("\\begin{array}{c} a \\\\ \\hline b \\\\ " +
                         "\\hline \\end{array}").height,
            try measured("\\begin{array}{c} a \\\\ b \\end{array}").height,
            accuracy: 0.01)
        XCTAssertEqual(
            try measured("\\begin{matrix} a \\\\ b \\\\ \\end{matrix}")
                .height,
            try measured("\\begin{matrix} a \\\\ b \\end{matrix}").height,
            accuracy: 0.01)
    }

    func testLimitsDelimitersAndOperatorNames() throws {
        XCTAssertGreaterThan(
            try measured("\\int\\limits_0^1 x", display: false).height,
            try measured("\\int_0^1 x", display: false).height)
        XCTAssertNotNil(TeX.layout("\\sqrt[{n}]{x}", size: 20))
        XCTAssertEqual(try measured("\\left< x \\right>").width,
                       try measured("\\left\\langle x \\right\\rangle").width,
                       accuracy: 0.01)
        XCTAssertGreaterThan(try measured("\\operatorname*{max}_x y").height,
                             try measured("\\operatorname{max}_x y").height)
        XCTAssertGreaterThan(try measured("\\Bigg(").height,
                             try measured("\\bigg(").height)
    }

    func testModTakesItsWideSpaceInADisplayOnly() throws {
        let mu: CGFloat = 20.0 / 18
        XCTAssertEqual(
            try measured("a \\mod b").width
                - measured("a \\mod b", display: false).width,
            6 * mu, accuracy: 0.01)
        XCTAssertEqual(
            try measured("x \\pmod{n}").width
                - measured("x \\pmod{n}", display: false).width,
            10 * mu, accuracy: 0.01)
    }

    func testAlignedBinariesCjkTextAndUnclosedOptions() throws {
        XCTAssertEqual(
            try measured("\\begin{aligned} a &+ b \\end{aligned}").width,
            try measured("\\begin{aligned} a &{}+ b \\end{aligned}").width,
            accuracy: 0.01)
        let cjk = try measured("\\text{\u{4E2D}\u{6587}}")
        var lines = 0
        func walk(_ box: Box) {
            if case .line = box.kind { lines += 1 }
            for child in box.children { walk(child.box) }
        }
        walk(cjk.box)
        XCTAssertEqual(lines, 2)
        let long = String(repeating: "\\smash[x ", count: 6000)
        let started = ContinuousClock.now
        _ = TeX.layout(long, size: 20)
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(2))
        let unclosed = String(repeating: "a \\\\[", count: 3000)
        let start = ContinuousClock.now
        _ = TeX.layout(unclosed, size: 20)
        XCTAssertLessThan(ContinuousClock.now - start, .seconds(2))
    }

    private func ink(_ tex: String) throws -> Int {
        let image = try XCTUnwrap(measured(tex).cgImage(
            scale: 2, padding: 8, background: nil, color: nil))
        return Self.marked(image)
    }

    func testAGlyphAfterSystemTextIsDrawnInItsPlace() throws {
        let both = try ink("\\text{\u{4E2D}}x")
        let apart = try ink("\\text{\u{4E2D}}") + ink("x")
        XCTAssertEqual(Double(both), Double(apart),
                       accuracy: Double(apart) / 20)
    }

    func testCommonCommandsAreAccepted() {
        let commands = [
            "\\iff", "\\land", "\\lor", "a \\bmod b", "\\pmod{n}",
            "f\\colon A", "\\Longrightarrow", "\\gets", "\\leqslant",
            "\\overrightarrow{AB}", "\\dbinom{n}{k}", "\\texttt{x}",
            "\\mathbin{\\#}", "{a \\over b}",
            "\\begin{array}{c} a \\\\ \\hline b \\end{array}",
            "\\begin{equation} x \\end{equation}",
            "\\begin{smallmatrix} a \\end{smallmatrix}",
            "\\begin{Vmatrix} a \\end{Vmatrix}",
            "\\begin{dcases} a & b \\end{dcases}",
            "a \\mod b", "P \\rightleftarrows Q",
            "\\text{if } x \\textgreater 0",
        ]
        let refused = commands.filter { tex in
            TeX.layout(tex, size: 20) == nil
        }
        XCTAssertEqual(refused, [])
    }

    func testALongBraceStretchesPastTheWidestGlyph() throws {
        let body = "a+b+c+d+e+f+g+h+i+j+k+l+m+n+o+p"
        let brace = try measured("\\overbrace{" + body + "}")
        let base = try measured(body)
        var widest: CGFloat = 0
        func walk(_ box: Box, _ lifted: Bool) {
            if lifted, box.width > widest, box.children.count > 1 {
                widest = box.width
            }
            for child in box.children { walk(child.box, child.dy > 0) }
        }
        walk(brace.box, false)
        XCTAssertGreaterThanOrEqual(widest, base.width - 1)
    }

    func testNestedArrowsLayOutInLinearTime() {
        var tex = "x"
        for _ in 0..<24 { tex = "\\xrightarrow[u]{" + tex + "}" }
        let start = ContinuousClock.now
        XCTAssertNotNil(TeX.layout(tex, size: 20))
        XCTAssertLessThan(ContinuousClock.now - start, .seconds(1))
    }

    func testTheFallbackSpellsNoTeX() {
        let spelled = String(TeX.render("e^\\pi \\mathrm{d}x \\foo{y}",
                                        display: false).characters)
        XCTAssertFalse(spelled.contains("\\"), spelled)
        XCTAssertTrue(spelled.contains("dx"), spelled)
    }

    // A refused entry records REFUSED and still gates, but a corpus that
    // is mostly refusals gates nothing, so the count is asserted.
    func testCorpusActuallyTypesets() {
        let refused = Self.corpus.filter { entry in
            TeX.layout(entry.tex, size: 20) == nil
        }
        XCTAssertLessThanOrEqual(
            refused.count, 2,
            "the gate is mostly refusals, so it gates almost nothing: "
            + refused.map { one in one.name }.joined(separator: ", "))
    }
}
