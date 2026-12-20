import Foundation

extension Tools {

    private static let paragraphBreak = Array("\n\n".utf8)
    private static let sentenceBreak = Array(". ".utf8)
    private static let wordBreak = Array(" ".utf8)
    private static let whitespace: Set<UInt8> = [9, 10, 11, 12, 13, 32]

    static func clampText(_ text: String, _ limit: Int) -> String {
        let b = Array(text.utf8)
        var start = 0
        var end = b.count
        if scalars(b, start, end) > limit {
            var cut = cutBack(b, start, end, paragraphBreak, keep: 0, limit)
            end = cut.end
            if !cut.fits {
                let lead = leadingBlanks(b, start, end)
                cut = cutBack(b, lead, end, sentenceBreak, keep: 1, limit)
                if cut.found { start = lead }
                end = cut.end
            }
            if !cut.fits {
                cut = cutBack(b, start, end, wordBreak, keep: 0, limit)
                end = cut.end
            }
            if !cut.fits { end = scalarEnd(b, start, limit) }
        }
        return String(decoding: b[trimmed(b, start, end)], as: UTF8.self)
    }

    private static func cutBack(_ b: [UInt8], _ start: Int, _ end: Int,
                                _ sep: [UInt8], keep: Int, _ limit: Int)
        -> (end: Int, found: Bool, fits: Bool) {
        var chars = scalars(b, start, end)
        var bound = end
        var fits = false
        var i = end - 1
        while !fits && i >= start {
            if (b[i] & 0xC0) != 0x80 { chars -= 1 }
            if i + sep.count <= bound && startsAt(b, i, sep) {
                bound = i + keep
                fits = chars + keep <= limit
            }
            i -= 1
        }
        return (bound, bound < end, fits)
    }

    private static func scalars(_ b: [UInt8], _ start: Int,
                                _ end: Int) -> Int {
        var n = 0
        var i = start
        while i < end {
            if (b[i] & 0xC0) != 0x80 { n += 1 }
            i += 1
        }
        return n
    }

    private static func scalarEnd(_ b: [UInt8], _ start: Int,
                                  _ limit: Int) -> Int {
        var i = start
        var taken = 0
        while i < b.count && (taken < limit || (b[i] & 0xC0) == 0x80) {
            if (b[i] & 0xC0) != 0x80 { taken += 1 }
            i += 1
        }
        return i
    }

    private static func leadingBlanks(_ b: [UInt8], _ start: Int,
                                      _ end: Int) -> Int {
        var i = start
        while i < end && (b[i] == space || b[i] == tab) { i += 1 }
        return i
    }

    private static func trimmed(_ b: [UInt8], _ start: Int,
                                _ end: Int) -> Range<Int> {
        var lo = start
        var hi = end
        while lo < hi && whitespace.contains(b[lo]) { lo += 1 }
        while hi > lo && whitespace.contains(b[hi - 1]) { hi -= 1 }
        return lo..<hi
    }

    private static let lt = UInt8(ascii: "<")
    private static let gt = UInt8(ascii: ">")
    private static let amp = UInt8(ascii: "&")
    private static let hash = UInt8(ascii: "#")
    private static let semicolon = UInt8(ascii: ";")
    private static let slash = UInt8(ascii: "/")
    private static let space = UInt8(ascii: " ")
    private static let tab = UInt8(ascii: "\t")
    private static let cr = UInt8(ascii: "\r")
    private static let newline = UInt8(ascii: "\n")
    private static let equals = UInt8(ascii: "=")
    private static let quote = UInt8(ascii: "\"")
    private static let apostrophe = UInt8(ascii: "'")
    private static let gtBytes = [gt]
    private static let closeOpen = Array("</".utf8)
    private static let commentOpen = Array("<!--".utf8)
    private static let commentClose = Array("-->".utf8)
    private static let mainTag = Array("main".utf8)
    private static let articleTag = Array("article".utf8)
    private static let tagDelims: Set<UInt8> = [gt, space, slash, tab,
                                                 newline, cr]
    private static let attrDelims = tagDelims.union([equals])

    static func htmlToText(_ html: String) -> String {
        htmlToText(Array(html.utf8))
    }

    static func htmlToText(_ html: [UInt8]) -> String {
        collapseWhitespace(htmlStripped(mainContent(html)))
    }

    private static func htmlStripped(_ b: [UInt8]) -> [UInt8] {
        var raw: [UInt8] = []
        raw.reserveCapacity(b.count)
        var p = 0
        let n = b.count
        while p < n {
            let c = b[p]
            if c == amp {
                if let dec = decodeEntity(b, p) {
                    raw.append(contentsOf: dec.text)
                    p += dec.consumed
                } else {
                    raw.append(c)
                    p += 1
                }
            } else if c != lt {
                raw.append(c)
                p += 1
            } else {
                p = consumeTag(b, p, &raw)
            }
        }
        return raw
    }

    private static func consumeTag(_ b: [UInt8], _ p: Int,
                                   _ raw: inout [UInt8]) -> Int {
        let n = b.count
        var next = n
        if ciStarts(b, p, commentOpen) {
            next = find(b, commentClose, p + 4).map { e in e + 3 } ?? n
        } else {
            let closing = p + 1 < n && b[p + 1] == slash
            let nameAt = closing ? p + 2 : p + 1
            let end = tagEnd(b, p)
            let drop = closing ? nil : droppedTag(b, nameAt, end)
            if let drop {
                next = skipElement(b, end, drop, &raw)
            } else {
                if isBlockTag(b, nameAt) { raw.append(newline) }
                next = min(end + 1, n)
            }
        }
        return next
    }

    private static func tagEnd(_ b: [UInt8], _ p: Int) -> Int {
        var i = p + 1
        while i < b.count && b[i] != gt {
            i = b[i] == equals ? valueEnd(b, i + 1) : i + 1
        }
        return i
    }

    private static func valueEnd(_ b: [UInt8], _ from: Int) -> Int {
        let i = blanksEnd(b, from, b.count)
        var result = i
        if i < b.count && (b[i] == quote || b[i] == apostrophe),
           let close = find(b, [b[i]], i + 1) {
            result = close + 1
        }
        return result
    }

    private static let dropTags: Set<[UInt8]> = Set([
        "script", "style", "nav", "header", "footer", "aside", "form",
        "math", "template", "dialog", "noscript",
    ].map { tag in Array(tag.utf8) })

    private static let inlineDropTags: Set<[UInt8]> = Set([
        "button", "svg", "select", "iframe",
    ].map { tag in Array(tag.utf8) })

    private static let rawTextTags: Set<[UInt8]> = [
        Array("script".utf8), Array("style".utf8),
    ]

    private static let voidTags: Set<[UInt8]> = Set([
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "source", "track", "wbr",
    ].map { tag in Array(tag.utf8) })

    private static let clutterRoles: Set<[UInt8]> = Set([
        "navigation", "banner", "contentinfo", "complementary", "search",
        "menu", "menubar", "toolbar", "dialog", "alertdialog",
    ].map { role in Array(role.utf8) })

    private static let clutterClasses: Set<[UInt8]> = Set([
        "navbox", "vertical-navbox", "navbar", "mw-editsection",
        "catlinks", "printfooter", "noprint", "metadata", "mw-jump-link",
    ].map { name in Array(name.utf8) })

    private static let hiddenAttr = Array("hidden".utf8)
    private static let roleAttr = Array("role".utf8)
    private static let classAttr = Array("class".utf8)

    private static func droppedTag(_ b: [UInt8], _ at: Int,
                                   _ end: Int) -> [UInt8]? {
        var nameEnd = at
        while nameEnd < end && !tagDelims.contains(b[nameEnd]) {
            nameEnd += 1
        }
        let name = b[at..<nameEnd].map { c in lower(c) }
        let named = dropTags.contains(name) || inlineDropTags.contains(name)
        let marked = !named && !name.isEmpty && !voidTags.contains(name)
            && clutterAttributes(b, nameEnd, end)
        return named || marked ? name : nil
    }

    private static func clutterAttributes(_ b: [UInt8], _ from: Int,
                                          _ end: Int) -> Bool {
        var found = false
        var i = from
        while !found && i < end {
            let attr = attribute(b, i, end)
            found = clutterAttribute(b, attr.name, attr.value)
            i = attr.next
        }
        return found
    }

    private static func attribute(_ b: [UInt8], _ from: Int, _ end: Int)
        -> (name: Range<Int>, value: Range<Int>, next: Int) {
        var i = from
        while i < end && (whitespace.contains(b[i]) || b[i] == slash) {
            i += 1
        }
        let start = i
        while i < end && !attrDelims.contains(b[i]) { i += 1 }
        let name = start..<i
        i = blanksEnd(b, i, end)
        var value = i..<i
        if i < end && b[i] == equals {
            let parsed = attributeValue(b, i + 1, end)
            value = parsed.value
            i = parsed.next
        }
        return (name, value, max(i, from + 1))
    }

    private static func attributeValue(_ b: [UInt8], _ from: Int,
                                       _ end: Int)
        -> (value: Range<Int>, next: Int) {
        let i = blanksEnd(b, from, end)
        let quoted = i < end && (b[i] == quote || b[i] == apostrophe)
        let begin = quoted ? i + 1 : i
        var j = begin
        while j < end && (quoted ? b[j] != b[i]
                                 : !whitespace.contains(b[j])) {
            j += 1
        }
        return (begin..<j, quoted ? min(j + 1, end) : j)
    }

    private static func blanksEnd(_ b: [UInt8], _ from: Int,
                                  _ end: Int) -> Int {
        var i = from
        while i < end && whitespace.contains(b[i]) { i += 1 }
        return i
    }

    private static func clutterAttribute(_ b: [UInt8], _ name: Range<Int>,
                                         _ value: Range<Int>) -> Bool {
        let key = b[name].map { c in lower(c) }
        var result = false
        if key == hiddenAttr {
            result = true
        } else if key == roleAttr {
            result = clutterRoles.contains(b[value].map { c in lower(c) })
        } else if key == classAttr {
            result = b[value].split { c in whitespace.contains(c) }
                .contains { word in clutterClasses.contains(Array(word)) }
        }
        return result
    }

    private static func tagAt(_ b: [UInt8], _ at: Int,
                              _ tag: [UInt8]) -> Bool {
        let after = at + tag.count
        return ciStarts(b, at, tag) && after < b.count
            && tagDelims.contains(b[after])
    }

    private static func skipElement(_ b: [UInt8], _ end: Int,
                                    _ tag: [UInt8],
                                    _ raw: inout [UInt8]) -> Int {
        var next = b.count
        if end < b.count && b[end - 1] == slash {
            next = end + 1
        } else if let e = closeOf(b, end + 1, tag) {
            next = find(b, gtBytes, e).map { g in g + 1 } ?? b.count
        } else if !dropTags.contains(tag) && !inlineDropTags.contains(tag) {
            next = min(end + 1, b.count)
        }
        let breaks = dropTags.contains(tag) || blockTags.contains(tag)
        raw.append(breaks ? newline : space)
        return next
    }

    private static func closeOf(_ b: [UInt8], _ from: Int,
                                _ tag: [UInt8]) -> Int? {
        var close = nextTag(b, from, closeOpen, tag)
        var open = rawTextTags.contains(tag)
            ? nil : nextTag(b, from, [lt], tag)
        var depth = 0
        while let c = close, depth > 0 || (open.map { o in o < c } ?? false) {
            if let o = open, o < c {
                depth += 1
                open = nextTag(b, o + 1, [lt], tag)
            } else {
                depth -= 1
                close = nextTag(b, c + 1, closeOpen, tag)
            }
        }
        return close
    }

    private static func nextTag(_ b: [UInt8], _ from: Int,
                                _ opener: [UInt8], _ tag: [UInt8]) -> Int? {
        var at = find(b, opener + tag, from, ci: true)
        while let a = at, !tagAt(b, a + opener.count, tag) {
            at = find(b, opener + tag, a + 1, ci: true)
        }
        return at
    }

    private static func mainContent(_ b: [UInt8]) -> [UInt8] {
        let inner = elementInner(b, mainTag) ?? elementInner(b, articleTag)
        return inner ?? b
    }

    private static func elementInner(_ b: [UInt8],
                                     _ tag: [UInt8]) -> [UInt8]? {
        var result: [UInt8]? = nil
        let open = [lt] + tag
        if let start = find(b, open, 0, ci: true) {
            let after = start + open.count
            if after < b.count && tagDelims.contains(b[after]),
               let close = find(b, gtBytes, after),
               let end = lastFind(b, closeOpen + tag, close + 1, ci: true) {
                result = Array(b[(close + 1)..<end])
            }
        }
        return result
    }

    private static func lastFind(_ b: [UInt8], _ needle: [UInt8],
                                 _ from: Int, ci: Bool = false) -> Int? {
        var result: Int? = nil
        var i = b.count - needle.count
        while result == nil && i >= from {
            let same = prefixed(b, i, needle, { x, y in byteEq(x, y, ci) })
            if same { result = i }
            i -= 1
        }
        return result
    }

    private static let blockTags = [
        "p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "table", "section", "article", "header", "footer",
        "blockquote", "pre", "hr",
    ].map { tag in Array(tag.utf8) }

    private static func isBlockTag(_ b: [UInt8], _ at: Int) -> Bool {
        blockTags.contains { tag in tagAt(b, at, tag) }
    }

    private static let entitySpan = 12

    private static func entityEnd(_ b: [UInt8], _ p: Int) -> Int? {
        var result: Int? = nil
        var i = p + 2
        let last = min(b.count - 1, p + entitySpan)
        while result == nil && i <= last {
            if b[i] == semicolon { result = i }
            i += 1
        }
        return result
    }

    private static func decodeEntity(_ b: [UInt8], _ p: Int)
        -> (text: [UInt8], consumed: Int)? {
        var result: (text: [UInt8], consumed: Int)? = nil
        if let semi = entityEnd(b, p) {
            if b[p + 1] == hash {
                result = decodeNumericEntity(b, p, semi)
            } else if let cp = namedEntities[Array(b[(p + 1)..<semi])] {
                result = (utf8Bytes(cp), semi - p + 1)
            }
        }
        return result
    }

    private static func decodeNumericEntity(_ b: [UInt8], _ p: Int,
                                            _ semi: Int)
        -> (text: [UInt8], consumed: Int)? {
        let hex = p + 2 < b.count
            && (b[p + 2] == UInt8(ascii: "x") || b[p + 2] == UInt8(ascii: "X"))
        let from = hex ? p + 3 : p + 2
        var result: (text: [UInt8], consumed: Int)? = nil
        if let cp = parseCodepoint(b, from, semi, hex), cp != 0 {
            result = (utf8Bytes(cp), semi - p + 1)
        }
        return result
    }

    private static func parseCodepoint(_ b: [UInt8], _ from: Int,
                                       _ to: Int, _ hex: Bool) -> UInt32? {
        var cp: UInt32? = from < to ? 0 : nil
        let base: UInt32 = hex ? 16 : 10
        var q = from
        while q < to {
            if let acc = cp {
                let d = digitValue(b[q], hex)
                cp = d >= 0 ? acc &* base &+ UInt32(d) : nil
            }
            q += 1
        }
        return cp
    }

    static func digitValue(_ c: UInt8, _ hex: Bool) -> Int {
        var result = -1
        if c >= 48 && c <= 57 {
            result = Int(c - 48)
        } else if hex && c >= 97 && c <= 102 {
            result = Int(c - 97 + 10)
        } else if hex && c >= 65 && c <= 70 {
            result = Int(c - 65 + 10)
        }
        return result
    }

    private static let namedEntities: [[UInt8]: UInt32] = [
        "amp": 0x26, "lt": 0x3c, "gt": 0x3e, "quot": 0x22, "apos": 0x27,
        "nbsp": 0x20, "copy": 0xa9, "reg": 0xae, "mdash": 0x2014,
        "ndash": 0x2013, "hellip": 0x2026, "rsquo": 0x2019,
        "lsquo": 0x2018, "ldquo": 0x201c, "rdquo": 0x201d,
        "trade": 0x2122, "deg": 0xb0,
    ].reduce(into: [:]) { table, entry in
        table[Array(entry.key.utf8)] = entry.value
    }

    private static func utf8Bytes(_ cp: UInt32) -> [UInt8] {
        Unicode.Scalar(cp).map { s in Array(String(s).utf8) } ?? []
    }

    private static func collapseWhitespace(_ raw: [UInt8]) -> String {
        var clean: [UInt8] = []
        clean.reserveCapacity(raw.count)
        var nl = 0
        var sp = false
        for c in raw {
            if c == newline {
                nl += 1
                sp = false
            } else if c == space || c == tab || c == cr {
                sp = true
            } else {
                if !clean.isEmpty {
                    if nl >= 2 {
                        clean.append(contentsOf: paragraphBreak)
                    } else if nl == 1 {
                        clean.append(newline)
                    } else if sp {
                        clean.append(space)
                    }
                }
                nl = 0
                sp = false
                clean.append(c)
            }
        }
        return String(decoding: clean, as: UTF8.self)
    }

    private static func ciStarts(_ b: [UInt8], _ at: Int,
                                 _ kw: [UInt8]) -> Bool {
        prefixed(b, at, kw) { x, y in lower(x) == y }
    }

    private static func lower(_ c: UInt8) -> UInt8 {
        c >= 65 && c <= 90 ? c + 32 : c
    }

    private static func find(_ b: [UInt8], _ needle: [UInt8],
                             _ from: Int, ci: Bool = false) -> Int? {
        firstMatch(b, needle, from) { x, y in byteEq(x, y, ci) }
    }

    private static func byteEq(_ a: UInt8, _ b: UInt8, _ ci: Bool) -> Bool {
        ci ? lower(a) == lower(b) : a == b
    }
}
