import Foundation

// Round-trips a document back to Markdown-ish plain text. Adapted from
// md.too `src/PlainExport.swift`, operating on the block model.
extension Markdown {
    public static func plainText(_ document: Document) -> String {
        PlainExport.render(document.items.map { item in item.block })
    }
}

enum PlainExport {

    static func render(_ blocks: [Markdown.Block]) -> String {
        var out = ""
        for (i, b) in blocks.enumerated() {
            out += renderBlock(b)
            if i < blocks.count - 1 { out += "\n" }
        }
        return out
    }

    private static func renderBlock(_ block: Markdown.Block) -> String {
        let result: String
        switch block {
            case .heading(let level, let text):
                result = String(repeating: "#", count: level)
                    + " \(plain(text))\n"
            case .paragraph(let text):
                result = "\(plain(text))\n"
            case .code(_, let text):
                result = text + "\n"
            case .quote(let inner):
                result = quote(inner)
            case .list(let items, _):
                result = renderList(items)
            case .table(let h, let rows, let alignments):
                result = TableMetrics.serializeMonospaced(
                    headers: h, rows: rows, alignments: alignments)
            case .math(let tex):
                // The source, not the rendering, so a display pastes back
                // as the markdown it was written in.
                result = "$$\n\(tex)\n$$\n"
            case .rule:
                result = "---\n"
            case .image(let alt, let url, _, _):
                result = "![\(alt)](\(url.absoluteString))\n"
        }
        return result
    }

    private static func quote(_ inner: [Markdown.Block]) -> String {
        let body = render(inner)
        let lines = body.split(separator: "\n",
                               omittingEmptySubsequences: false)
        return lines.map { line in "> \(line)" }.joined(separator: "\n")
            + "\n"
    }

    private static func renderList(_ items: [Markdown.ListItem]) -> String {
        var out = ""
        for item in items {
            var mark = item.marker
            if let c = item.checked { mark = c ? "[x]" : "[ ]" }
            let lines = itemLines(item.blocks)
            if let first = lines.first {
                out += "\(mark) \(first)\n"
                for rest in lines.dropFirst() {
                    out += "  \(rest)\n"
                }
            }
        }
        return out
    }

    private static func itemLines(_ blocks: [Markdown.Block]) -> [String] {
        var lines: [String] = []
        for block in blocks {
            var own = renderBlock(block)
                .split(separator: "\n", omittingEmptySubsequences: false)
                .map(String.init)
            if own.last?.isEmpty == true { own.removeLast() }
            if case .code = block {
                lines += own
            } else {
                lines += own.filter { line in !line.isEmpty }
            }
        }
        return lines
    }

    private static func target(_ link: URL?, after label: String) -> String {
        var result = ""
        if let link, link.absoluteString != label {
            result = " (" + link.absoluteString + ")"
        }
        return result
    }

    // Plain text has no baseline to offset, so a script run spends the
    // Unicode the TeX renderer already keeps tables of.
    private static func plain(_ a: AttributedString) -> String {
        var out = ""
        var link: URL? = nil
        var label = ""
        for run in a.runs {
            if run.link != link {
                out += target(link, after: label)
                link = run.link
                label = ""
            }
            var segment = String(a[run.range].characters)
            if let level = run[ScriptAttribute.self] {
                segment = TeX.unicodeScript(segment, superscript: level > 0)
            }
            out += segment
            label += segment
        }
        out += target(link, after: label)
        return out.replacingOccurrences(
            of: "[ \t]*" + Markdown.lineBreak + "[ \t]*", with: "  \n",
            options: .regularExpression)
    }
}
