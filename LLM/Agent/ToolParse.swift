import Foundation

extension Tools {

    package static func findToolCall(
        in stream: String, from: Int,
        open openTag: String = "<tool_call>",
        close closeTag: String = "</tool_call>"
    ) -> Range<String.Index>? {
        var result: Range<String.Index>? = nil
        let start = stream.index(stream.startIndex, offsetBy: from,
                                 limitedBy: stream.endIndex)
        if let start {
            let tail = start..<stream.endIndex
            if let open = stream.range(of: openTag, range: tail),
               let close = stream.range(
                    of: closeTag,
                    range: open.upperBound..<stream.endIndex) {
                result = open.upperBound..<close.lowerBound
            }
        }
        return result
    }

    package static func parse(
        _ block: Substring,
        parameters most: Int = CallLimits().parameters
    ) -> ToolCall? {
        let cs = Array(block)
        var result: ToolCall? = nil
        if firstNonSpace(cs) == "{" {
            result = parseJSON(block)
        } else if let gemma = parseGemma(block, most) {
            result = gemma
        } else if let invoke = parseInvoke(String(block), most) {
            result = invoke
        } else if let fn = functionName(cs) {
            result = ToolCall(functionName: fn.name,
                              params: foldArgPairs(params(cs, fn.next, most)),
                              rawBlock: String(block))
        }
        return result
    }

    static func openName(_ body: String) -> String? {
        var out: String? = nil
        if let key = body.range(of: "\"name\""),
           firstNonSpace(Array(body)) == "{" {
            let parts = body[key.upperBound...].split(
                separator: "\"", maxSplits: 2,
                omittingEmptySubsequences: false)
            if parts.count == 3 { out = String(parts[1]) }
        } else {
            out = parse(Substring(body))?.functionName
        }
        return out
    }

    private static let invokeOpener = "invoke name=\""

    static func parseInvoke(_ text: String, _ most: Int) -> ToolCall? {
        var result: ToolCall? = nil
        if let head = text.range(of: invokeOpener),
           let lt = text[..<head.lowerBound].lastIndex(of: "<"),
           let end = text.range(of: "\">",
                                range: head.upperBound ..< text.endIndex) {
            let space = String(text[text.index(after: lt)
                                    ..< head.lowerBound])
            let name = String(text[head.upperBound ..< end.lowerBound])
            let plain = !space.contains { c in
                c == ">" || c == "<" || blanks.contains(c)
            }
            if plain, !name.isEmpty {
                result = ToolCall(
                    functionName: name,
                    params: invokeArgs(text[end.upperBound...], space, most),
                    rawBlock: text)
            }
        }
        return result
    }

    private static func invokeArgs(_ body: Substring, _ space: String,
                                   _ most: Int) -> [ToolArg] {
        let open = "<" + space + "parameter name=\""
        let shut = "</" + space + "parameter>"
        var out: [ToolArg] = []
        var rest = body
        while out.count < most, let at = rest.range(of: open),
              let end = rest.range(of: "\">",
                                   range: at.upperBound ..< rest.endIndex),
              let close = rest.range(
                  of: shut, range: end.upperBound ..< rest.endIndex) {
            out.append(ToolArg(
                name: String(rest[at.upperBound ..< end.lowerBound]),
                value: String(rest[end.upperBound ..< close.lowerBound])))
            rest = rest[close.upperBound...]
        }
        return out
    }

    static let gemmaQuote = Array("<|\"|>")
    private static let gemmaOpener = "call:"

    static func parseGemma(_ block: Substring, _ most: Int) -> ToolCall? {
        let s = block.trimmingCharacters(in: .whitespacesAndNewlines)
        var result: ToolCall? = nil
        if s.hasPrefix(gemmaOpener) {
            let rest = s.dropFirst(gemmaOpener.count)
            var name = String(rest)
            var args: [ToolArg] = []
            if let brace = rest.firstIndex(of: "{") {
                name = String(rest[..<brace])
                var body = rest[rest.index(after: brace)...]
                if body.hasSuffix("}") { body = body.dropLast() }
                args = gemmaArgs(Array(body), most)
            }
            name = name.trimmingCharacters(in: .whitespacesAndNewlines)
            if !name.isEmpty {
                result = ToolCall(functionName: name, params: args,
                                  rawBlock: String(block))
            }
        }
        return result
    }

    static func gemmaArgs(_ c: [Character], _ most: Int) -> [ToolArg] {
        var out: [ToolArg] = []
        var depth = 0
        var quoted = false
        var key: String? = nil
        var buf = ""
        var i = 0
        func flush() {
            let n = (key ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if key != nil && !n.isEmpty && out.count < most {
                out.append(ToolArg(name: n, value: buf))
            }
            key = nil
            buf = ""
        }
        while i < c.count {
            var step = 1
            if startsAt(c, i, gemmaQuote) {
                quoted = !quoted
                step = gemmaQuote.count
            } else if quoted {
                buf.append(c[i])
            } else if c[i] == "{" || c[i] == "[" {
                depth += 1
                buf.append(c[i])
            } else if c[i] == "}" || c[i] == "]" {
                depth -= 1
                buf.append(c[i])
            } else if c[i] == ":" && depth == 0 && key == nil {
                key = buf
                buf = ""
            } else if c[i] == "," && depth == 0 {
                flush()
            } else {
                buf.append(c[i])
            }
            i += step
        }
        flush()
        return out
    }

    static let lineEnds: Set<Character> = ["\n", "\r", "\r\n"]
    static let blanks: Set<Character> = lineEnds.union([" ", "\t"])

    private static func firstNonSpace(_ cs: [Character]) -> Character? {
        var result: Character? = nil
        var i = 0
        while result == nil && i < cs.count {
            if !blanks.contains(cs[i]) { result = cs[i] }
            i += 1
        }
        return result
    }

    static func parseJSON(_ block: Substring) -> ToolCall? {
        var result: ToolCall? = nil
        if let obj = try? JSONSerialization.jsonObject(
               with: Data(block.utf8)) as? [String: Any],
           let name = obj["name"] as? String, !name.isEmpty {
            result = ToolCall(functionName: name,
                              params: jsonArgs(obj["arguments"]
                                               ?? obj["args"]),
                              rawBlock: String(block))
        }
        return result
    }

    static func jsonArgs(_ value: Any?) -> [ToolArg] {
        var dict = value as? [String: Any]
        if dict == nil, let s = value as? String {
            dict = (try? JSONSerialization.jsonObject(
                with: Data(s.utf8))) as? [String: Any]
        }
        return (dict ?? [:]).sorted { a, b in a.key < b.key }
            .map { name, v in ToolArg(name: name, typed: JSONValue(v)) }
    }

    static func foldArgPairs(_ args: [ToolArg]) -> [ToolArg] {
        var out: [ToolArg] = []
        var pendingKey: String? = nil
        for arg in args {
            if arg.name == "arg_key" {
                pendingKey = arg.value
            } else if arg.name == "arg_value", let key = pendingKey {
                out.append(ToolArg(name: key, value: arg.value))
                pendingKey = nil
            } else {
                out.append(arg)
            }
        }
        return out
    }

    private static func functionName(_ cs: [Character])
        -> (name: String, next: Int)? {
        var result: (name: String, next: Int)? = nil
        var i = 0
        while result == nil && i < cs.count {
            if cs[i] == "<" {
                var j = i + 1
                while j < cs.count && blanks.contains(cs[j]) { j += 1 }
                var s: Int? = nil
                for opener in ["function=", "fuction="] where s == nil {
                    if ciStarts(cs, j, Array(opener)) {
                        s = j + opener.count
                    }
                }
                if let s, let close = find(cs, [">"], s) {
                    var e = close
                    while e > s && (cs[e - 1] == "/" || cs[e - 1] == " ") {
                        e -= 1
                    }
                    result = (String(cs[s ..< e]), close + 1)
                }
            }
            i += 1
        }
        return result
    }

    private static func params(_ cs: [Character], _ from: Int,
                               _ most: Int) -> [ToolArg] {
        var out: [ToolArg] = []
        var p = from
        let n = cs.count
        while p < n && out.count < most {
            if let lt = find(cs, ["<"], p),
               let gt = find(cs, [">"], lt) {
                let tag = Array(cs[(lt + 1)..<gt])
                if isStructuralTag(tag) {
                    p = gt + 1
                } else {
                    let parsed = parseParam(cs, tag, gt)
                    if let arg = parsed.arg { out.append(arg) }
                    p = parsed.next
                }
            } else {
                p = n
            }
        }
        return out
    }

    private static func isStructuralTag(_ tag: [Character]) -> Bool {
        tag.isEmpty || tag[0] == "/"
            || startsAt(tag, 0, Array("function"))
            || startsAt(tag, 0, Array("fuction"))
            || startsAt(tag, 0, Array("tool_call"))
    }

    private static func parseParam(_ cs: [Character], _ tag: [Character],
                                   _ gt: Int) -> (arg: ToolArg?, next: Int) {
        var key = tag
        let prefix = Array("parameter=")
        if startsAt(key, 0, prefix) { key = Array(key[prefix.count...]) }
        var result: (arg: ToolArg?, next: Int)
        if let eq = key.firstIndex(of: "=") {
            let name = String(key[..<eq])
            let value = unquote(String(key[(eq + 1)...]))
            let arg = name.isEmpty
                ? nil : ToolArg(name: name, value: value)
            result = (arg, gt + 1)
        } else {
            result = bareParam(cs, key, gt)
        }
        return result
    }

    private static func bareParam(_ cs: [Character], _ key: [Character],
                                  _ gt: Int) -> (arg: ToolArg?, next: Int) {
        let n = cs.count
        var vstart = gt + 1
        if vstart < n && lineEnds.contains(cs[vstart]) { vstart += 1 }
        let closeKey = Array("</") + key + Array(">")
        let close = find(cs, closeKey, vstart)
            ?? find(cs, Array("</parameter>"), vstart)
        let vend = close ?? find(cs, ["<"], vstart) ?? n
        var ve = vend
        while ve > vstart && (lineEnds.contains(cs[ve - 1])
                              || cs[ve - 1] == " ") {
            ve -= 1
        }
        let name = String(key)
        let arg = name.isEmpty
            ? nil : ToolArg(name: name, value: String(cs[vstart..<ve]))
        var p = vend
        if p < n && cs[p] == "<" {
            if let cgt = find(cs, [">"], p), p + 1 < n && cs[p + 1] == "/" {
                p = cgt + 1
            }
        }
        return (arg, p)
    }

    static func unquote(_ s: String) -> String {
        let c = Array(s)
        var result = s
        let quoted = c.count >= 2 && (c[0] == "\"" || c[0] == "'")
            && c[c.count - 1] == c[0]
        if quoted { result = String(c[1..<(c.count - 1)]) }
        return result
    }

    static func prefixed<E>(_ b: [E], _ at: Int, _ prefix: [E],
                            _ same: (E, E) -> Bool) -> Bool {
        var j = 0
        while j < prefix.count && at + j < b.count
            && same(b[at + j], prefix[j]) {
            j += 1
        }
        return j == prefix.count
    }

    static func firstMatch<E>(_ b: [E], _ needle: [E], _ from: Int,
                              _ same: (E, E) -> Bool) -> Int? {
        var result: Int? = nil
        var i = max(from, 0)
        let last = b.count - needle.count
        while result == nil && i <= last {
            if prefixed(b, i, needle, same) { result = i }
            i += 1
        }
        return result
    }

    static func startsAt<E: Equatable>(_ b: [E], _ at: Int,
                                       _ prefix: [E]) -> Bool {
        prefixed(b, at, prefix) { x, y in x == y }
    }

    private static func ciStarts(_ cs: [Character], _ at: Int,
                                 _ kw: [Character]) -> Bool {
        prefixed(cs, at, kw) { x, y in lower(x) == y }
    }

    private static func lower(_ c: Character) -> Character {
        var result = c
        if c >= "A" && c <= "Z", let a = c.asciiValue {
            result = Character(Unicode.Scalar(a + 32))
        }
        return result
    }

    private static func find(_ cs: [Character], _ needle: [Character],
                             _ from: Int) -> Int? {
        firstMatch(cs, needle, from) { x, y in x == y }
    }
}
