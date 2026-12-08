import Foundation

public struct ToolSpec: Sendable {
    public let name: String
    public let description: String
    public let parametersJSON: String

    public init(name: String, description: String,
                parametersJSON: String) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }
}

public struct ToolArg: Sendable {
    public let name: String
    public let value: String

    public init(name: String, value: String) {
        self.name = name
        self.value = value
    }
}

public struct ToolCall: Sendable {
    public var functionName: String
    public var params: [ToolArg]
    public var rawBlock: String

    public init(functionName: String, params: [ToolArg],
                rawBlock: String) {
        self.functionName = functionName
        self.params = params
        self.rawBlock = rawBlock
    }
}

public protocol ToolRunner: Sendable {
    var tools: [ToolSpec] { get }
    func execute(_ name: String, _ args: [ToolArg]) async -> String
    func beginTurn()
}

public extension ToolRunner {
    func beginTurn() {}
}

public final class TurnMemo: @unchecked Sendable {
    static let maxPages = 4
    static let maxPageBytes = 2 << 20

    private let lock = NSLock()
    private var titles: [String: String] = [:]
    private var pages: [(url: String, text: String)] = []
    private var slices: Set<String> = []
    private var query = ""

    public init() {}

    public func reset() {
        lock.lock()
        titles.removeAll()
        pages.removeAll()
        slices.removeAll()
        query = ""
        lock.unlock()
    }

    func title(for key: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return titles[key]
    }

    func note(_ key: String, _ title: String) {
        lock.lock()
        titles[key] = title
        lock.unlock()
    }

    func noteQuery(_ q: String) {
        lock.lock()
        query = q
        lock.unlock()
    }

    var lastQuery: String {
        lock.lock()
        defer { lock.unlock() }
        return query
    }

    func page(for url: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return pages.first { entry in entry.url == url }?.text
    }

    func notePage(_ url: String, _ text: String) {
        lock.lock()
        pages.removeAll { entry in entry.url == url }
        pages.append((url, text))
        var total = pages.reduce(0) { sum, entry in
            sum + entry.text.utf8.count
        }
        while pages.count > TurnMemo.maxPages
            || (total > TurnMemo.maxPageBytes && pages.count > 1) {
            total -= pages[0].text.utf8.count
            pages.removeFirst()
        }
        lock.unlock()
    }

    func sliceDelivered(_ url: String, _ offset: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return slices.contains("\(url)#\(offset)")
    }

    func noteSlice(_ url: String, _ offset: Int) {
        lock.lock()
        slices.insert("\(url)#\(offset)")
        lock.unlock()
    }
}

public struct SafeToolRunner: ToolRunner {
    let network: Bool
    let calculator = Calculator()
    let memo = TurnMemo()

    public init(network: Bool = true) {
        self.network = network
    }

    public var tools: [ToolSpec] {
        var t = [Tools.getCurrentTimeSpec, Tools.calculatorSpec]
        if network {
            if SearchProvider.any { t.append(Tools.webSearchSpec) }
            t.append(Tools.wikipediaSpec)
            t.append(Tools.fetchUrlSpec)
            t.append(Tools.getNewsSpec)
            t.append(Tools.getWeatherSpec)
        }
        return t
    }

    public func execute(_ name: String,
                        _ args: [ToolArg]) async -> String {
        let webOff = !network && Tools.networkTools.contains(name)
        let searchOff = name == "web_search" && !SearchProvider.any
        let result: String
        if webOff {
            result = "error: \(name) is disabled; web access is off"
        } else if searchOff {
            result = "error: web_search is disabled; no search provider "
                + "is switched on"
        } else if name == "calculator" {
            let expr = args.first { arg in arg.name == "expression" }?.value
            result = await calculator.evaluate(expr ?? "")
        } else {
            result = await Tools.executeSafe(name, args, memo: memo)
        }
        return result
    }

    public func beginTurn() {
        memo.reset()
        ReadBudget.shared.beginTurn()
    }
}

public enum Tools {
    private static let maxParams = 8

    private static let diagSinkLock = NSLock()
    nonisolated(unsafe) private static var diagSinkBox:
        (@Sendable (String) -> Void)?

    public static func setDiagSink(_ sink: (@Sendable (String) -> Void)?) {
        diagSinkLock.lock()
        diagSinkBox = sink
        diagSinkLock.unlock()
    }

    static func diag(_ s: String) {
        Diag.shared.report(.tools, s)
        diagSinkLock.lock()
        let sink = diagSinkBox
        diagSinkLock.unlock()
        sink?(s)
    }

    public static func parameterNames(_ parametersJSON: String)
        -> Set<String> {
        var out: Set<String> = []
        if let obj = try? JSONSerialization.jsonObject(
               with: Data(parametersJSON.utf8)) as? [String: Any],
           let props = obj["properties"] as? [String: Any] {
            out = Set(props.keys)
        }
        return out
    }

    public static func canonicalArgName(_ name: String,
                                        _ known: Set<String>) -> String? {
        var result: String? = known.contains(name) ? name : nil
        var k = 0
        while result == nil && k < argAliases.count {
            if argAliases[k].alias == name
                && known.contains(argAliases[k].canon) {
                result = argAliases[k].canon
            }
            k += 1
        }
        return result
    }

    static let getCurrentTimeSpec = ToolSpec(
        name: "get_current_time",
        description: "Returns the current date and time. Use for any "
            + "'what is the date / time / today / now' question.",
        parametersJSON:
            "{\"type\":\"object\",\"properties\":{},\"required\":[]}")

    static let calculatorSpec = ToolSpec(
        name: "calculator",
        description: "Evaluate a math expression and return the number. Use it "
            + "for ANY arithmetic instead of computing by hand. Supports "
            + "+ - * / ^, parentheses, the constants pi/e/tau/i, and functions "
            + "sin cos tan asin acos atan exp ln log log2 sqrt cbrt abs floor "
            + "ceil round min max pow mod hypot atan2 (ln = natural log, log = "
            + "base 10, log(x,b) = base b, round(x,n) = n decimals). Function "
            + "arguments go in "
            + "parentheses separated by commas: pow(1.05, 22). Names are not "
            + "case-sensitive. Complex numbers work: i is the "
            + "imaginary unit, e.g. 'exp(i*pi)' -> -1, 'i^i', 'sqrt(-1)' -> i, "
            + "'ln(-1)'; abs = modulus, plus re im conj arg. Has variable "
            + "memory: send 'x = 5' to store x, then reuse it ('x * 3'), or "
            + "update it ('x = x + 1'). Write multiplication explicitly: "
            + "'2 * x', never '2x'. Send plain numbers: no $ signs, no "
            + "thousands separators. It EVALUATES, it does not solve: send "
            + "'(1.10 - 1) / 2', not 'b + (b + 1) = 1.10'. Send ONE "
            + "expression, not a list of equations.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"expression\":{\"type\":\"string\",\"description\":\"A math "
            + "expression or an assignment, e.g. 'x = 5' or 'sqrt(x) * pi'. "
            + "Multiplication must be explicit: '2 * x', not '2x'. No $ "
            + "signs.\"}},"
            + "\"required\":[\"expression\"]}")

    static let networkTools: Set<String> = [
        "web_search", "wikipedia_query", "fetch_url", "get_news",
        "get_weather",
    ]

    static let webSearchSpec = ToolSpec(
        name: "web_search",
        description: "Search the web; returns ranked results with short "
            + "snippets. Snippets are not enough to answer from: after a "
            + "search, pass the URL of the best one or two results to "
            + "fetch_url and answer from the page text. Use it for current "
            + "events, prices, and facts you are unsure of; for an "
            + "encyclopedic question (people, places, science, history, "
            + "definitions) use wikipedia_query first.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"query\":{\"type\":\"string\"}},"
            + "\"required\":[\"query\"]}")

    static let wikipediaSpec = ToolSpec(
        name: "wikipedia_query",
        description: "Look a topic up in Wikipedia and get the article's "
            + "text (people, places, science, history, definitions). Use "
            + "it FIRST for an encyclopedic question, before web_search. "
            + "`simple` true (the default) reads Simple English Wikipedia: "
            + "a short article in plain words, enough for a definition or "
            + "an overview and quick to read; false reads the English "
            + "Wikipedia: the full article, for detail or a topic Simple "
            + "English does not cover. Name the topic as a short phrase, "
            + "e.g. 'dark matter'. A long article comes back as its lead "
            + "and the sections that fit this device, with the sections "
            + "left out named at the end; pass `section` to read one of "
            + "those whole.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"query\":{\"type\":\"string\",\"description\":\"The topic, "
            + "a short phrase.\"},"
            + "\"simple\":{\"type\":\"boolean\",\"description\":\"true for "
            + "Simple English Wikipedia (short, plain, fast), false for "
            + "the full English article. Default true.\"},"
            + "\"section\":{\"type\":\"string\",\"description\":\"A section "
            + "name from the list at the end of an earlier result, to read "
            + "that section whole.\"}},"
            + "\"required\":[\"query\"]}")

    static let fetchUrlSpec = ToolSpec(
        name: "fetch_url",
        description: "Read a web page at an http(s):// URL (a bare domain "
            + "like example.com also works). Give an `objective`, one line "
            + "saying what you want from the page, and you get the parts "
            + "about it; without one you get the page's readable text from "
            + "the top, markup removed. Capped to `limit` bytes, by default "
            + "what this device reads in a few seconds; use `offset` to "
            + "page through long content.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"url\":{\"type\":\"string\",\"description\":\"Full "
            + "http(s):// URL or a bare domain.\"},"
            + "\"objective\":{\"type\":\"string\",\"description\":\"What "
            + "you want from the page, in one line.\"},"
            + "\"limit\":{\"type\":\"integer\",\"description\":\"Max "
            + "bytes to return; the default fits this device\"},"
            + "\"offset\":{\"type\":\"integer\",\"description\":\"Byte "
            + "offset for paging (default 0)\"}},"
            + "\"required\":[\"url\"]}")

    static let getNewsSpec = ToolSpec(
        name: "get_news",
        description: "Get today's top news headlines (current events, 'in the "
            + "news', what's happening now). Use this FIRST for any 'what is in "
            + "the news / latest headlines / current events' question, before "
            + "web_search. Call with NO arguments for general / top news; pass a "
            + "topic ONLY to narrow to a specific subject (e.g. 'science'). Do "
            + "not pass a filler topic like 'general', 'today', or 'news'.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"topic\":{\"type\":\"string\",\"description\":\"Optional "
            + "keyword to filter the headlines, e.g. 'science'.\"}},"
            + "\"required\":[]}")

    static let getWeatherSpec = ToolSpec(
        name: "get_weather",
        description: "Get current weather plus a multi-day forecast (today and "
            + "the next few days). The location is OPTIONAL: when the user does "
            + "not name a place (e.g. 'weather here', 'my weather', 'weather "
            + "tomorrow'), call this with NO arguments -- it resolves the "
            + "caller's own location automatically. NEVER ask the user where "
            + "they are. Pass `location` only when they name a specific city.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"location\":{\"type\":\"string\",\"description\":\"City or "
            + "place, e.g. 'Tokyo' or 'Paris, France'. Omit for the caller's "
            + "own location.\"}},\"required\":[]}")

    public static func findToolCall(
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

    public static func parse(_ block: Substring) -> ToolCall? {
        let cs = Array(block)
        var result: ToolCall? = nil
        if firstNonSpace(cs) == "{" {
            result = parseJSON(block)
        } else if let gemma = parseGemma(block) {
            result = gemma
        } else if let fn = functionName(cs) {
            result = ToolCall(functionName: fn.name,
                              params: foldArgPairs(params(cs, fn.next)),
                              rawBlock: String(block))
        }
        return result
    }

    static let gemmaQuote = Array("<|\"|>")
    private static let gemmaOpener = "call:"

    static func parseGemma(_ block: Substring) -> ToolCall? {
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
                args = gemmaArgs(Array(body))
            }
            name = name.trimmingCharacters(in: .whitespacesAndNewlines)
            if !name.isEmpty {
                result = ToolCall(functionName: name, params: args,
                                  rawBlock: String(block))
            }
        }
        return result
    }

    static func gemmaArgs(_ c: [Character]) -> [ToolArg] {
        var out: [ToolArg] = []
        var depth = 0
        var quoted = false
        var key: String? = nil
        var buf = ""
        var i = 0
        func flush() {
            let n = (key ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if key != nil && !n.isEmpty && out.count < maxParams {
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

    private static func firstNonSpace(_ cs: [Character]) -> Character? {
        let ws: Set<Character> = [" ", "\t", "\n", "\r"]
        var result: Character? = nil
        var i = 0
        while result == nil && i < cs.count {
            if !ws.contains(cs[i]) { result = cs[i] }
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
        var out: [ToolArg] = []
        for (name, v) in dict ?? [:] {
            out.append(ToolArg(name: name, value: jsonScalar(v)))
        }
        return out
    }

    static func jsonScalar(_ v: Any) -> String {
        var result = ""
        if let s = v as? String {
            result = s
        } else if let n = v as? NSNumber {
            result = numberString(n)
        } else if let data = try? JSONSerialization.data(withJSONObject: v),
                  let s = String(data: data, encoding: .utf8) {
            result = s
        }
        return result
    }

    private static func numberString(_ n: NSNumber) -> String {
        var result: String
        if CFGetTypeID(n) == CFBooleanGetTypeID() {
            result = n.boolValue ? "true" : "false"
        } else {
            let d = n.doubleValue
            result = d == d.rounded() && abs(d) < 1e15
                ? String(n.int64Value) : "\(d)"
        }
        return result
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
        let ws: Set<Character> = [" ", "\t", "\n", "\r"]
        var result: (name: String, next: Int)? = nil
        var i = 0
        while result == nil && i < cs.count {
            if cs[i] == "<" {
                var j = i + 1
                while j < cs.count && ws.contains(cs[j]) { j += 1 }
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

    private static func params(_ cs: [Character],
                               _ from: Int) -> [ToolArg] {
        var out: [ToolArg] = []
        var p = from
        let n = cs.count
        while p < n && out.count < maxParams {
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
            || starts(tag, Array("function"))
            || starts(tag, Array("fuction"))
            || starts(tag, Array("tool_call"))
    }

    private static func parseParam(_ cs: [Character], _ tag: [Character],
                                   _ gt: Int) -> (arg: ToolArg?, next: Int) {
        var key = tag
        let prefix = Array("parameter=")
        if starts(key, prefix) { key = Array(key[prefix.count...]) }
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
        if vstart < n && cs[vstart] == "\n" { vstart += 1 }
        let closeKey = Array("</") + key + Array(">")
        let close = find(cs, closeKey, vstart)
            ?? find(cs, Array("</parameter>"), vstart)
        let vend = close ?? find(cs, ["<"], vstart) ?? n
        var ve = vend
        while ve > vstart && (cs[ve - 1] == "\n" || cs[ve - 1] == " ") {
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

    private static func unquote(_ s: String) -> String {
        let c = Array(s)
        var result = s
        let quoted = c.count >= 2 && (c[0] == "\"" || c[0] == "'")
            && c[c.count - 1] == c[0]
        if quoted { result = String(c[1..<(c.count - 1)]) }
        return result
    }

    public static func pathEscapesWorkdir(_ path: String) -> Bool {
        var result = false
        if path.isEmpty {
            result = false
        } else if path.hasPrefix("~") {
            result = true
        } else {
            let wd = FileManager.default.currentDirectoryPath
            let cand = path.hasPrefix("/") ? path : wd + "/" + path
            let norm = lexnormAbs(cand)
            let inside = norm == wd || norm.hasPrefix(wd + "/")
            result = !inside
        }
        return result
    }

    private static func lexnormAbs(_ p: String) -> String {
        var comps: [Substring] = []
        for seg in p.split(separator: "/") {
            if seg == "." {
            } else if seg == ".." {
                if !comps.isEmpty { comps.removeLast() }
            } else {
                comps.append(seg)
            }
        }
        return comps.isEmpty ? "/" : "/" + comps.joined(separator: "/")
    }

    public static func outboundSecret(_ s: String) -> String? {
        let b = Array(s.utf8)
        var result: String? = nil
        if s.contains("PRIVATE KEY-----") {
            result = "a private key"
        } else {
            result = tokenSecret(b) ?? entropySecret(b)
        }
        return result
    }

    private static let secretPrefixes: [[UInt8]] = [
        Array("sk-".utf8), Array("ghp_".utf8), Array("gho_".utf8),
        Array("ghs_".utf8), Array("github_pat_".utf8),
        Array("xoxb-".utf8), Array("xoxp-".utf8), Array("AKIA".utf8),
    ]
    private static let idsetBytes = Set(Array(
        ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            + "0123456789_-").utf8))
    private static let b64Bytes = Set(Array(
        ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            + "0123456789+/=").utf8))

    private static func tokenSecret(_ b: [UInt8]) -> String? {
        var result: String? = nil
        var p = 0
        while result == nil && p < b.count {
            var k = 0
            while result == nil && k < secretPrefixes.count {
                let pat = secretPrefixes[k]
                if matches(b, p, pat)
                    && runLen(b, p + pat.count, idsetBytes) >= 16 {
                    result = "an API key or access token"
                }
                k += 1
            }
            p += 1
        }
        return result
    }

    private static func entropySecret(_ b: [UInt8]) -> String? {
        var result: String? = nil
        var p = 0
        while result == nil && p < b.count {
            let n = runLen(b, p, b64Bytes)
            if n >= 40 { result = "a long high-entropy token" }
            p += n > 0 ? n : 1
        }
        return result
    }

    private static func runLen(_ b: [UInt8], _ from: Int,
                               _ set: Set<UInt8>) -> Int {
        var n = 0
        while from + n < b.count && set.contains(b[from + n]) { n += 1 }
        return n
    }

    private static func matches(_ b: [UInt8], _ at: Int,
                                _ pat: [UInt8]) -> Bool {
        var j = 0
        while j < pat.count && at + j < b.count && b[at + j] == pat[j] {
            j += 1
        }
        return j == pat.count
    }

    public static func sanitize(_ name: String,
                                _ args: [ToolArg]) -> String? {
        var result: String? = nil
        if name == "execute_shell_command" || name == "exec_shell_command" {
            if let cmd = findArg(args, "command") {
                result = shellCommandEscapes(cmd)
            }
        } else if name == "web_search" {
            if let what = outboundSecret(findArg(args, "query") ?? "") {
                result = outboundMessage(what)
            }
        } else if name == "fetch_url" || name == "read_file"
            || name == "view_text_file" {
            result = sanitizeSource(name, args)
        } else if let path = findArg(args, "path"),
            pathEscapesWorkdir(path) {
            result = pathOutsideMessage(path)
        }
        return result
    }

    private static func sanitizeSource(_ name: String,
                                       _ args: [ToolArg]) -> String? {
        let argName = name == "fetch_url" ? "url" : "path"
        var result: String? = nil
        if let arg = findArg(args, argName) {
            switch resolveSource(arg) {
            case .url(let href):
                if let what = outboundSecret(href) {
                    result = outboundMessage(what)
                }
            case .file(let path):
                if pathEscapesWorkdir(path) {
                    result = pathOutsideMessage(path)
                }
            case .unknown:
                result = nil
            }
        }
        return result
    }

    private static func outboundMessage(_ what: String) -> String {
        "outbound request appears to contain \(what); not sending it"
    }

    private static func pathOutsideMessage(_ path: String) -> String {
        "path '\(path)' is outside the working directory; "
            + "use a path under '.'"
    }

    private enum Source {
        case url(String)
        case file(String)
        case unknown
    }

    private static func resolveSource(_ arg: String) -> Source {
        var result: Source = .unknown
        if arg.isEmpty {
            result = .unknown
        } else if arg.hasPrefix("http://") || arg.hasPrefix("https://") {
            result = .url(arg)
        } else if arg.hasPrefix("file://") {
            result = .file(String(arg.dropFirst(7)))
        } else if arg.hasPrefix("/") || arg.hasPrefix("~")
            || arg.hasPrefix("./") || arg.hasPrefix("../") {
            result = .file(arg)
        } else if isDomainShaped(arg) {
            result = .url("https://" + arg)
        } else {
            result = .unknown
        }
        return result
    }

    private static let commonTLDs: Set<String> = [
        "com", "net", "org", "io", "dev", "ai", "gov", "edu", "co",
        "app", "xyz", "info", "biz", "me", "us", "uk", "de", "fr", "jp",
        "cn", "ca", "au", "in", "br", "ru", "nl", "it", "es", "se", "no",
        "ch", "eu", "tv", "gg", "sh", "to", "ly", "cc", "tech", "online",
    ]

    private static func isDomainShaped(_ arg: String) -> Bool {
        let host = String(arg.prefix(while: { c in c != "/" }))
        let bare = String(host.prefix(while: { c in c != ":" }))
        var result = false
        if let dot = bare.lastIndex(of: "."), bare.first != "." {
            let tld = bare[bare.index(after: dot)...]
            result = !tld.isEmpty
                && commonTLDs.contains(tld.lowercased())
        }
        return result
    }

    private static func shellCommandEscapes(_ cmd: String) -> String? {
        let seps: Set<Character> = [";", "|", "&", "(", ")", "<", ">"]
        let cs = Array(cmd)
        let n = cs.count
        var result: String? = nil
        var i = 0
        while result == nil && i < n {
            while i < n && (cs[i].isWhitespace || seps.contains(cs[i])) {
                i += 1
            }
            if i < n {
                let start = i
                while i < n && !cs[i].isWhitespace
                    && !seps.contains(cs[i]) {
                    i += 1
                }
                let tok = unquote(String(cs[start..<i]))
                if shellTokenEscapes(tok) {
                    result = "command references '\(tok)', outside the "
                        + "working directory"
                }
            }
        }
        return result
    }

    private static let shellRoots = [
        "/Users", "/home", "/etc", "/var", "/root", "/private",
        "/System", "/Library", "/Volumes",
    ]

    private static func shellTokenEscapes(_ t: String) -> Bool {
        let c = Array(t)
        var result = false
        if c.first == "~" {
            result = true
        } else if t == ".." || t.hasPrefix("../") {
            result = true
        } else if c.first != "/" {
            result = false
        } else if c.count == 1 {
            result = true
        } else {
            result = shellRoots.contains(where: { root in
                t == root || t.hasPrefix(root + "/")
            })
        }
        return result
    }

    private static let argAliases: [(canon: String, alias: String)] = [
        ("content", "pcontent"), ("content", "text"),
        ("content", "body"), ("content", "data"),
        ("content", "file_content"),
        ("path", "file"), ("path", "filename"), ("path", "filepath"),
        ("path", "file_path"), ("path", "filimame"),
        ("pattern", "regex"), ("pattern", "query"), ("pattern", "search"),
        ("command", "cmd"), ("command", "cmdline"),
        ("diff", "patch"), ("changes", "edits"),
        ("query", "q"), ("url", "link"), ("url", "u"),
        ("count", "limit"), ("count", "n"),
    ]

    private static func firstValue(_ args: [ToolArg],
                                   _ name: String) -> String? {
        var result: String? = nil
        var i = 0
        while result == nil && i < args.count {
            if args[i].name == name { result = args[i].value }
            i += 1
        }
        return result
    }

    private static func findArg(_ args: [ToolArg],
                                _ name: String) -> String? {
        var result = firstValue(args, name)
        var k = 0
        while result == nil && k < argAliases.count {
            if argAliases[k].canon == name {
                result = firstValue(args, argAliases[k].alias)
            }
            k += 1
        }
        return result
    }

    static func executeSafe(_ name: String, _ args: [ToolArg],
                            memo: TurnMemo? = nil) async -> String {
        let result: String
        switch name {
        case "get_current_time", "get_datetime":
            result = await getCurrentTime()
        case "web_search":
            result = await runWebsearch(args, memo: memo)
        case "wikipedia_query":
            result = await runWikipedia(args, memo: memo)
        case "fetch_url":
            result = await runFetch(args, memo: memo)
        case "get_news":
            result = await runNews(args)
        case "get_weather":
            result = await runWeather(args)
        default:
            result = "error: tool \(name) unavailable in this environment"
        }
        return result
    }

    public static func getCurrentTime() async -> String {
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "EEE MMM dd HH:mm:ss yyyy zzz"
        return fmt.string(from: Date())
    }

    private static func runWebsearch(_ args: [ToolArg],
                                     memo: TurnMemo? = nil) async -> String {
        var result = "error: missing 'query' argument"
        if let query = findArg(args, "query"), !query.isEmpty {
            memo?.noteQuery(query)
            result = await websearch(query, count: 5)
        }
        return result
    }

    private static func runFetch(_ args: [ToolArg],
                                 memo: TurnMemo? = nil) async -> String {
        var result = "error: missing 'url' argument"
        let budget = ReadBudget.shared
        if let url = findArg(args, "url"), !url.isEmpty {
            if budget.exhausted {
                diag("fetch_url \(url): the turn's reading budget is spent")
                result = Tools.enoughRead
            } else {
                let limStr = findArg(args, "limit") ?? firstValue(args, "cap")
                let asked = limStr.flatMap { s in Int(s) } ?? 0
                let limit = asked <= 0 ? min(budget.articleChars, budget.room)
                                       : min(asked, budget.room)
                let offset = findArg(args, "offset")
                    .flatMap { s in Int(s) } ?? 0
                let objective = firstValue(args, "objective")
                    ?? memo?.lastQuery ?? ""
                result = await fetch(url, limit: limit, offset: offset,
                                     memo: memo, objective: objective)
                budget.charge(result.count)
            }
        }
        return result
    }

    static let enoughRead = "That is enough reading for this answer. Do "
        + "not call another read tool; answer the user now from what you "
        + "have read."

    public static func fruitless(_ result: String) -> Bool {
        result.hasPrefix(Tools.enoughRead)
            || (result.hasPrefix("Article \"")
                && result.contains("already retrieved"))
            || result.hasPrefix("This exact page")
            || result.hasPrefix("No web results")
    }

    // Mwmbl indexes no search operators: a site:/inurl:/intitle:/filetype:
    // term matches nothing and empties the whole result set.
    static func stripOperators(_ query: String) -> String {
        var words: [String] = []
        for word in query.split(separator: " ") {
            let lower = word.lowercased()
            let op = ["site:", "inurl:", "intitle:", "filetype:"]
                .contains { prefix in lower.hasPrefix(prefix) }
            if !op { words.append(String(word)) }
        }
        let cleaned = unquote(words.joined(separator: " "))
            .trimmingCharacters(in: .whitespaces)
        return cleaned.isEmpty ? query : cleaned
    }

    public static func websearch(_ query: String,
                                 count: Int) async -> String {
        var result = "error: missing 'query' argument"
        if !query.isEmpty {
            let raw = query
            let query = stripOperators(raw)
            if query != raw {
                diag("web_search searching \"\(query)\" "
                    + "(operators stripped from \"\(raw)\")")
            }
            var topk = count
            if topk < 1 { topk = 5 }
            if topk > 20 { topk = 20 }
            result = await WebSearch.run(query, count: topk)
        }
        return result
    }

    public static func fetch(_ url: String, limit: Int, offset: Int,
                             memo: TurnMemo? = nil,
                             objective: String = "") async -> String {
        var result = "error: missing 'url' argument"
        if !url.isEmpty {
            var lim = limit
            if lim == 0 { lim = 16_384 }
            switch resolveSource(url) {
            case .url(let href):
                result = await fetchURL(href, lim, offset, memo, objective)
            case .file, .unknown:
                result = "error: '\(url)' is not a web address. A picture, "
                    + "video or sound clip the user attached is already in "
                    + "this conversation, encoded for you: describe it from "
                    + "what you see and hear, and do not ask for a link."
            }
        }
        return result
    }

    private static func fetchURL(_ href: String, _ limit: Int,
                                 _ offset: Int, _ memo: TurnMemo?,
                                 _ objective: String) async -> String {
        var result = "error: fetch failed (network error)"
        if memo?.sliceDelivered(href, offset) == true {
            // Slices note only on successful delivery, so a failed fetch stays
            // retryable.
            diag("fetch_url repeat \(href) offset=\(offset) grounded")
            result = "This exact page (offset \(offset)) was already "
                + "fetched in this turn; its text is above. Do not fetch "
                + "it again: continue from a different offset, fetch a "
                + "DIFFERENT page, or give your final answer now."
        } else if let cached = memo?.page(for: href) {
            memo?.noteSlice(href, offset)
            result = deliverText(cached, limit, offset)
        } else if let url = URL(string: href) {
            var text = await distilled(href, objective)
            if text == nil {
                var req = URLRequest(url: url)
                req.setValue("Mozilla/5.0 (compatible; chatokf-agent/1.0)",
                             forHTTPHeaderField: "User-Agent")
                text = await body(req).map { page in htmlToText(page) }
            }
            if let text {
                memo?.notePage(href, text)
                memo?.noteSlice(href, offset)
                result = deliverText(text, limit, offset)
            }
        }
        return result
    }

    private static func distilled(_ href: String,
                                  _ objective: String) async -> String? {
        var out: String? = nil
        if !objective.isEmpty && SearchProvider.parallel.on {
            out = await ParallelSearch.shared.fetch(href, objective: objective)
            if let out {
                diag("fetch_url parallel \(href) -> \(out.utf8.count) chars "
                    + "for \"\(objective)\"")
            }
        }
        return out
    }

    static let maxBodyBytes = 4 << 20

    private static func body(_ req: URLRequest) async -> [UInt8]? {
        var out: [UInt8]? = nil
        do {
            let (stream, _) = try await URLSession.shared.bytes(for: req)
            var bytes: [UInt8] = []
            var it = stream.makeAsyncIterator()
            while bytes.count < maxBodyBytes, let byte = try await it.next() {
                bytes.append(byte)
            }
            out = bytes
        } catch {
            diag("fetch_url \(req.url?.absoluteString ?? "") transport "
                + "error: " + error.localizedDescription)
        }
        return out
    }

    static func deliverText(_ text: String, _ limit: Int,
                            _ offset: Int) -> String {
        let b = Array(text.utf8)
        let tlen = b.count
        let start = max(offset, 0)
        var result = ""
        if tlen == 0 {
            result = "(empty)"
        } else if start >= tlen {
            result = "(offset \(start) is beyond the end; "
                + "\(tlen) bytes total)"
        } else {
            let avail = tlen - start
            var want = limit < 0 ? avail : min(limit, avail)
            if start + want < tlen {
                while want > 0 && (b[start + want] & 0xC0) == 0x80 {
                    want -= 1
                }
            }
            var out = String(
                decoding: b[start..<(start + want)], as: UTF8.self)
            if start + want < tlen {
                let next = start + want
                let more = want > 0 ? (tlen - next + want - 1) / want : 1
                out += more > 2
                    ? "\n...[truncated: bytes \(start)-\(next) of \(tlen) "
                        + "shown; ~\(more) more calls of this size remain. "
                        + "Re-call with offset=\(next) ONLY if you truly "
                        + "need more of this page; do not read whole long "
                        + "pages]"
                    : "\n...[truncated: bytes \(start)-\(next) of \(tlen) "
                        + "shown; re-call with offset=\(next) for more]"
            }
            result = out
        }
        return result
    }

    private static func runWikipedia(_ args: [ToolArg],
                                     memo: TurnMemo? = nil) async -> String {
        var result = "error: missing 'query' argument"
        if let query = findArg(args, "query"), !query.isEmpty {
            let simple = firstValue(args, "simple")
                .map { s in Flags.truthy(s) && s.lowercased() != "false" }
                ?? true
            result = await wikipediaQuery(
                query, simple: simple,
                section: firstValue(args, "section") ?? "", memo: memo)
        }
        return result
    }

    struct WikiPage {
        let title: String
        let text: String
        let links: [String]
    }

    struct WikiSection {
        let title: String
        let level: Int
        let body: String
    }

    static let skippedSections: Set<String> = [
        "see also", "references", "external links", "further reading",
        "notes", "bibliography", "sources", "footnotes", "citations",
        "gallery", "notes and references", "references and notes",
        "related pages", "other websites",
    ]

    static func heading(_ line: String) -> (title: String, level: Int)? {
        var out: (title: String, level: Int)? = nil
        let t = line.trimmingCharacters(in: .whitespaces)
        let opening = t.prefix(while: { c in c == "=" }).count
        if opening >= 2, t.count > opening * 2,
           t.hasSuffix(String(repeating: "=", count: opening)) {
            let inner = t.dropFirst(opening).dropLast(opening)
                .trimmingCharacters(in: .whitespaces)
            if !inner.isEmpty, !inner.hasPrefix("=") {
                out = (inner, opening)
            }
        }
        return out
    }

    static func sections(_ text: String)
        -> (lead: String, sections: [WikiSection]) {
        var lead: [String] = []
        var out: [WikiSection] = []
        var current: (title: String, level: Int)? = nil
        var body: [String] = []
        var skipping = 0
        func close() {
            if let current, skipping == 0 {
                let joined = body.joined(separator: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !joined.isEmpty {
                    out.append(WikiSection(title: current.title,
                                           level: current.level,
                                           body: joined))
                }
            }
            body = []
        }
        for line in text.components(separatedBy: "\n") {
            if let found = heading(line) {
                close()
                if skipping > 0, found.level <= skipping { skipping = 0 }
                if skipping == 0,
                   skippedSections.contains(found.title.lowercased()) {
                    skipping = found.level
                }
                current = found
            } else if current == nil {
                lead.append(line)
            } else {
                body.append(line)
            }
        }
        close()
        return (lead.joined(separator: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines), out)
    }

    struct Composed {
        let text: String
        let shown: [String]
        let omitted: [WikiSection]
    }

    static let rankedChars = 400
    static let namedOmitted = 15
    static let namedFloor = 5
    static let charsPerName = 400

    static func kilo(_ n: Int) -> String {
        n < 1000 ? "\(n)" : String(format: "%.1fK", Double(n) / 1000)
    }

    static func headed(_ section: WikiSection) -> String {
        let marks = String(repeating: "=", count: section.level)
        return marks + " " + section.title + " " + marks + "\n" + section.body
    }

    static func oneSection(_ name: String, _ parts: [WikiSection],
                           budget: Int) -> Composed? {
        let wanted = name.lowercased()
        let found = parts.first { s in s.title.lowercased() == wanted }
            ?? parts.first { s in s.title.lowercased().hasPrefix(wanted) }
        return found.map { found in
            Composed(text: clampText(headed(found), budget),
                     shown: [found.title], omitted: [])
        }
    }

    static func noSection(_ name: String) -> String {
        "No section named \"" + name + "\", so the article follows.\n\n"
    }

    static func composed(_ text: String, query: String, section: String,
                         budget: Int, ranker: ReadBudget.Ranker?)
        async -> Composed {
        let split = sections(text)
        let one = section.isEmpty
            ? nil : oneSection(section, split.sections, budget: budget)
        var out: Composed
        if let one {
            out = one
        } else if !section.isEmpty {
            let note = noSection(section)
            let whole = await composed(text, query: query, section: "",
                                       budget: budget - note.count,
                                       ranker: ranker)
            out = Composed(text: note + whole.text, shown: whole.shown,
                           omitted: whole.omitted)
        } else {
            let whole = ([split.lead] + split.sections.map { s in headed(s) })
                .joined(separator: "\n\n")
            if whole.count <= budget {
                out = Composed(text: whole,
                               shown: split.sections.map { s in s.title },
                               omitted: [])
            } else {
                out = await picked(split.lead, split.sections, query: query,
                                   budget: budget, ranker: ranker)
            }
        }
        return out
    }

    private static func picked(_ lead: String, _ parts: [WikiSection],
                               query: String, budget: Int,
                               ranker: ReadBudget.Ranker?) async -> Composed {
        let head = clampText(lead, budget)
        var room = budget - head.count
        var scores = [Float](repeating: 0, count: parts.count)
        if let ranker, room > 0, !parts.isEmpty {
            let got = await ranker(query, parts.map { s in
                s.title + ": " + String(s.body.prefix(rankedChars))
            })
            if got.count == parts.count { scores = got }
        }
        let order = parts.indices.sorted { a, b in
            scores[a] != scores[b] ? scores[a] > scores[b] : a < b
        }
        var chosen: [Int: String] = [:]
        for i in order {
            let whole = headed(parts[i])
            if chosen.isEmpty, room > ReadBudget.leastRead {
                let cut = clampText(whole, room - 2)
                chosen[i] = cut
                room -= cut.count + 2
            } else if whole.count + 2 <= room {
                chosen[i] = whole
                room -= whole.count + 2
            }
        }
        var text = head
        var omitted: [WikiSection] = []
        for (i, part) in parts.enumerated() {
            if let kept = chosen[i] {
                text += "\n\n" + kept
            } else {
                omitted.append(part)
            }
        }
        if !omitted.isEmpty {
            let names = max(namedFloor,
                            min(namedOmitted, budget / charsPerName))
            let named = omitted.prefix(names).map { s in
                s.title + " (" + kilo(s.body.count) + ")"
            }
            text += "\n\nSections not shown: " + named.joined(separator: "; ")
            if omitted.count > names {
                text += "; and \(omitted.count - names) more"
            }
            text += ". Pass section with one of these names to read it whole."
        }
        return Composed(text: text,
                        shown: chosen.keys.sorted()
                            .map { i in parts[i].title },
                        omitted: omitted)
    }

    static let relatedCap = 5

    public static func wikipediaQuery(_ query: String, simple: Bool,
                                      section: String = "",
                                      memo: TurnMemo? = nil) async -> String {
        let wiki = simple ? "Simple English Wikipedia" : "Wikipedia"
        let budget = ReadBudget.shared
        var result = "error: Wikipedia lookup failed (network error)"
        if budget.exhausted {
            diag("wikipedia_query \"\(query)\": the turn's reading budget "
                + "is spent")
            result = Tools.enoughRead
        } else {
            do {
                if let page = try await wikipediaPage(query, simple: simple) {
                    result = await served(page, wiki: wiki, query: query,
                                          simple: simple, section: section,
                                          memo: memo)
                } else {
                    diag("wikipedia_query \(simple ? "simple" : "en") "
                        + "\"\(query)\": no article")
                    result = "No \(wiki) article matches \"\(query)\". "
                        + (simple ? "Try again with simple set to false, or "
                                  : "Try a shorter topic name, or ")
                        + "web_search, or answer from your own knowledge."
                }
            } catch {
                diag("wikipedia_query \"\(query)\" transport error: "
                    + error.localizedDescription)
            }
        }
        return result
    }

    private static func served(_ page: WikiPage, wiki: String,
                               query: String, simple: Bool, section: String,
                               memo: TurnMemo?) async -> String {
        let budget = ReadBudget.shared
        let key = (simple ? "simple:" : "en:") + page.title
            + (section.isEmpty ? "" : "#" + section.lowercased())
        var result: String
        if let dup = memo?.title(for: key) {
            diag("wikipedia_query dedupe \"\(dup)\"")
            result = "Article \"\(dup)\" was already retrieved in this "
                + "turn; its text is above. Do not request it again: use "
                + "it, query a DIFFERENT topic, or give your final answer "
                + "now."
        } else {
            let chars = min(budget.articleChars, budget.room)
            let asked = budget.question.isEmpty ? query : budget.question
            let made = await composed(page.text, query: asked,
                                      section: section, budget: chars,
                                      ranker: budget.ranker)
            memo?.note(key, page.title)
            budget.charge(made.text.count)
            diag("wikipedia_query \(simple ? "simple" : "en") "
                + "\"\(query)\" -> \"\(page.title)\" \(page.text.count) "
                + "chars, \(made.text.count) kept of \(chars), "
                + "\(made.shown.count) section(s) shown, "
                + "\(made.omitted.count) left out, \(budget.room) left in "
                + "the turn: " + made.shown.prefix(6).joined(separator: "; "))
            result = "\(wiki) -- article \"\(page.title)\":\n" + made.text
            let related = relatedIn(made.text, links: page.links,
                                    cap: relatedCap)
            if !related.isEmpty, budget.room > 0 {
                result += "\n\nRelated articles: "
                    + related.joined(separator: "; ")
            }
        }
        return result
    }

    static func wikipediaPage(_ query: String,
                              simple: Bool) async throws -> WikiPage? {
        var comps = URLComponents(string: "https://"
            + (simple ? "simple" : "en") + ".wikipedia.org/w/api.php")
        comps?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "generator", value: "search"),
            URLQueryItem(name: "gsrsearch", value: query),
            URLQueryItem(name: "gsrlimit", value: "1"),
            URLQueryItem(name: "prop", value: "extracts|links"),
            URLQueryItem(name: "explaintext", value: "1"),
            URLQueryItem(name: "redirects", value: "1"),
            URLQueryItem(name: "plnamespace", value: "0"),
            URLQueryItem(name: "pllimit", value: "max"),
            URLQueryItem(name: "format", value: "json"),
        ]
        var out: WikiPage? = nil
        if let url = comps?.url {
            var req = URLRequest(url: url)
            req.setValue("Mozilla/5.0 (compatible; chatokf-agent/1.0)",
                         forHTTPHeaderField: "User-Agent")
            let (data, _) = try await URLSession.shared.data(for: req)
            out = wikiPage(data)
        }
        return out
    }

    static func wikiPage(_ data: Data) -> WikiPage? {
        var out: WikiPage? = nil
        let obj = try? JSONSerialization.jsonObject(with: data)
        if let root = obj as? [String: Any],
           let query = root["query"] as? [String: Any],
           let pages = query["pages"] as? [String: Any],
           let page = pages.values.first as? [String: Any],
           let title = page["title"] as? String,
           let extract = page["extract"] as? String, !extract.isEmpty {
            let links = (page["links"] as? [[String: Any]] ?? [])
                .compactMap { link in link["title"] as? String }
            out = WikiPage(title: title, text: extract, links: links)
        }
        return out
    }

    static func relatedIn(_ body: String, links: [String],
                          cap: Int = 25) -> [String] {
        let hay = body.lowercased()
        var out: [String] = []
        for title in links where out.count < cap {
            let numeric = title.allSatisfy { c in c.isNumber }
            if title.count >= 3, !numeric,
               hay.contains(title.lowercased()) {
                out.append(title)
            }
        }
        return out
    }

    private static func runNews(_ args: [ToolArg]) async -> String {
        await news(findArg(args, "topic"))
    }

    public static func news(_ topic: String?) async -> String {
        var result = "error: news request failed"
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.timeZone = TimeZone(identifier: "UTC")
        fmt.dateFormat = "yyyy/MM/dd"
        let day = fmt.string(from: Date())
        let base = "https://en.wikipedia.org/api/rest_v1/feed/featured/"
        if let url = URL(string: base + day) {
            var req = URLRequest(url: url)
            req.setValue("Mozilla/5.0 (compatible; chatokf-agent/1.0)",
                         forHTTPHeaderField: "User-Agent")
            let fetched = try? await URLSession.shared.data(for: req)
            if let (data, _) = fetched {
                result = newsFormat(data, topic)
            }
        }
        return result
    }

    private static func newsFormat(_ data: Data, _ topic: String?) -> String {
        var result = "(no current headlines)"
        let obj = try? JSONSerialization.jsonObject(with: data)
        if let root = obj as? [String: Any],
           let items = root["news"] as? [[String: Any]] {
            let want = topic?.lowercased()
            var all: [String] = []
            var hits: [String] = []
            for item in items {
                let story = htmlToText(item["story"] as? String ?? "")
                    .replacingOccurrences(of: "\n", with: " ")
                if !story.isEmpty {
                    all.append("- " + story)
                    if let want, !want.isEmpty,
                       story.lowercased().contains(want) {
                        hits.append("- " + story)
                    }
                }
            }
            let filtered = want == nil || want!.isEmpty
            if !filtered && !hits.isEmpty {
                result = "In the news (Wikipedia):\n"
                    + hits.joined(separator: "\n")
            } else if !filtered && !all.isEmpty {
                result = "No headline specifically about \"\(topic!)\"; "
                    + "today's top stories:\n" + all.joined(separator: "\n")
            } else if !all.isEmpty {
                result = "In the news (Wikipedia):\n"
                    + all.joined(separator: "\n")
            }
        }
        return result
    }

    private static func runWeather(_ args: [ToolArg]) async -> String {
        await weather(findArg(args, "location") ?? "")
    }

    public static func weather(_ location: String) async -> String {
        var coord: String? = nil
        var place: String? = nil
        if isLatLon(location) {
            coord = location
        } else if location.isEmpty {
            let ip = await ipInfo()
            coord = ip?.coord; place = ip?.city
        } else {
            let geo = await geocode(location)
            coord = geo?.coord; place = geo?.place
        }
        var result: String? = nil
        if let coord {
            result = await weatherNWS(coord)
            if result == nil { result = await weatherOpenMeteo(coord, place) }
        }
        let what = location.isEmpty ? "your location" : location
        return result ?? "error: could not get weather for \(what)"
    }

    static func isLatLon(_ s: String) -> Bool {
        let parts = s.split(separator: ",")
        var result = false
        if parts.count == 2, let lat = Double(parts[0]),
           let lon = Double(parts[1]) {
            result = lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180
        }
        return result
    }

    private static func ipInfo() async -> (coord: String, city: String?)? {
        var result: (String, String?)? = nil
        if let url = URL(string: "https://ipinfo.io/json") {
            let fetched = try? await URLSession.shared.data(from: url)
            if let (data, _) = fetched,
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let loc = obj["loc"] as? String, isLatLon(loc) {
                result = (loc, obj["city"] as? String)
            }
        }
        return result
    }

    private static func geocode(_ name: String)
        async -> (coord: String, place: String)? {
        var result: (String, String)? = nil
        let enc = name.addingPercentEncoding(
            withAllowedCharacters: .urlQueryAllowed) ?? name
        let url = "https://geocoding-api.open-meteo.com/v1/search?name="
            + "\(enc)&count=1"
        if let u = URL(string: url),
           let (data, _) = try? await URLSession.shared.data(from: u),
           let obj = try? JSONSerialization.jsonObject(with: data)
               as? [String: Any],
           let r = (obj["results"] as? [[String: Any]])?.first,
           let lat = r["latitude"] as? Double,
           let lon = r["longitude"] as? Double {
            let nm = r["name"] as? String ?? name
            let country = r["country"] as? String ?? ""
            let place = country.isEmpty ? nm : "\(nm), \(country)"
            result = (String(format: "%.4f,%.4f", lat, lon), place)
        }
        return result
    }

    // NWS requires a contact User-Agent. It names the PUBLIC repo so the
    // contact resolves for whoever reads a log at the other end.
    static let nwsAgent =
        "(github.com/leok7v/ChatOKF, leo.kuznetsov@gmail.com)"

    public static func weatherNWS(_ coord: String) async -> String? {
        var result: String? = nil
        let pts = "https://api.weather.gov/points/\(nwsRound(coord))"
        if let (props, _) = await nwsJSON(pts),
           let furl = props["forecast"] as? String,
           let (fprops, _) = await nwsJSON(furl),
           let periods = fprops["periods"] as? [[String: Any]], !periods.isEmpty {
            var parts: [String] = []
            for p in periods.prefix(6) {
                let name = p["name"] as? String ?? "?"
                let temp = p["temperature"] as? Int ?? 0
                let unit = p["temperatureUnit"] as? String ?? "F"
                let sf = p["shortForecast"] as? String ?? ""
                parts.append("\(name): \(temp)\(unit) \(sf)")
            }
            result = "Weather forecast for \(nwsPlace(props)): "
                + parts.joined(separator: "; ")
        }
        return result
    }

    private static func nwsJSON(_ url: String) async
        -> (props: [String: Any], relative: [String: Any]?)? {
        var result: (props: [String: Any], relative: [String: Any]?)? = nil
        if let u = URL(string: url) {
            var req = URLRequest(url: u)
            req.setValue(nwsAgent, forHTTPHeaderField: "User-Agent")
            let fetched = try? await URLSession.shared.data(for: req)
            if let (data, resp) = fetched,
               (resp as? HTTPURLResponse)?.statusCode == 200,
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let props = obj["properties"] as? [String: Any] {
                result = (props, nil)
            }
        }
        return result
    }

    private static func nwsPlace(_ props: [String: Any]) -> String {
        var result = "your area"
        if let rel = (props["relativeLocation"] as? [String: Any])?["properties"]
            as? [String: Any], let city = rel["city"] as? String {
            let state = rel["state"] as? String ?? ""
            result = state.isEmpty ? city : "\(city), \(state)"
        }
        return result
    }

    // NWS 301-redirects when a coordinate carries more than 4 decimal places.
    private static func nwsRound(_ coord: String) -> String {
        let parts = coord.split(separator: ",")
        var result = coord
        if parts.count == 2, let a = Double(parts[0]), let b = Double(parts[1]) {
            result = String(format: "%.4f,%.4f", a, b)
        }
        return result
    }

    // Attribution rides in the output, per Open-Meteo's CC BY 4.0 licence.
    static func weatherOpenMeteo(_ coord: String, _ place: String?)
        async -> String? {
        var result: String? = nil
        let parts = coord.split(separator: ",")
        if parts.count == 2 {
            let url = "https://api.open-meteo.com/v1/forecast?latitude="
                + "\(parts[0])&longitude=\(parts[1])&current=temperature_2m,"
                + "apparent_temperature,relative_humidity_2m,weather_code,"
                + "wind_speed_10m&daily=temperature_2m_max,temperature_2m_min,"
                + "weather_code&timezone=auto&forecast_days=4"
            if let u = URL(string: url),
               let (data, _) = try? await URLSession.shared.data(from: u),
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let cur = obj["current"] as? [String: Any] {
                result = openMeteoFormat(cur, obj["daily"] as? [String: Any],
                                         place ?? "your area")
            }
        }
        return result
    }

    private static func openMeteoFormat(_ cur: [String: Any],
                                        _ daily: [String: Any]?,
                                        _ place: String) -> String {
        let t = cur["temperature_2m"] as? Double ?? 0
        let feels = cur["apparent_temperature"] as? Double ?? t
        let hum = cur["relative_humidity_2m"] as? Int ?? 0
        let wind = cur["wind_speed_10m"] as? Double ?? 0
        let cond = wmoText(cur["weather_code"] as? Int ?? 0)
        var line = "Weather now in \(place): \(cond), \(cf(t)) "
            + "(feels \(cf(feels))), humidity \(hum)%, wind \(Int(wind)) km/h"
        if let daily, let hi = daily["temperature_2m_max"] as? [Double],
           let lo = daily["temperature_2m_min"] as? [Double],
           let codes = daily["weather_code"] as? [Int] {
            let labels = ["today", "tomorrow"]
            var parts: [String] = []
            var i = 0
            while i < hi.count && i < lo.count && i < codes.count && i < 3 {
                let label = i < labels.count ? labels[i] : "day \(i + 1)"
                parts.append("\(label) \(cfRange(lo[i], hi[i])) "
                    + wmoText(codes[i]))
                i += 1
            }
            if !parts.isEmpty { line += ". Forecast: " + parts.joined(
                separator: "; ") }
        }
        return line + " (Weather data by Open-Meteo.com)"
    }

    private static func cf(_ c: Double) -> String {
        String(format: "%.0fC/%.0fF", c, c * 9 / 5 + 32)
    }
    private static func cfRange(_ loC: Double, _ hiC: Double) -> String {
        String(format: "%.0f-%.0fC (%.0f-%.0fF)",
               loC, hiC, loC * 9 / 5 + 32, hiC * 9 / 5 + 32)
    }

    private static let wmoCodes: [Int: String] = [
        0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
        61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
        67: "Freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow",
        77: "Snow grains", 80: "Light showers", 81: "Showers",
        82: "Violent showers", 85: "Snow showers", 86: "Snow showers",
        95: "Thunderstorm", 96: "Thunderstorm with hail",
        99: "Thunderstorm with hail",
    ]
    private static func wmoText(_ code: Int) -> String {
        wmoCodes[code] ?? "code \(code)"
    }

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
            var j = 0
            while j < needle.count && byteEq(b[i + j], needle[j], ci) {
                j += 1
            }
            if j == needle.count { result = i }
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

    private static func digitValue(_ c: UInt8, _ hex: Bool) -> Int {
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

    private static func startsAt(_ b: [UInt8], _ at: Int,
                                 _ prefix: [UInt8]) -> Bool {
        var j = 0
        while j < prefix.count && at + j < b.count
            && b[at + j] == prefix[j] {
            j += 1
        }
        return j == prefix.count
    }

    private static func ciStarts(_ b: [UInt8], _ at: Int,
                                 _ kw: [UInt8]) -> Bool {
        var j = 0
        while j < kw.count && at + j < b.count
            && lower(b[at + j]) == kw[j] {
            j += 1
        }
        return j == kw.count
    }

    private static func lower(_ c: UInt8) -> UInt8 {
        c >= 65 && c <= 90 ? c + 32 : c
    }

    private static func find(_ b: [UInt8], _ needle: [UInt8],
                             _ from: Int, ci: Bool = false) -> Int? {
        var result: Int? = nil
        var i = max(from, 0)
        let last = b.count - needle.count
        while result == nil && i <= last {
            var j = 0
            while j < needle.count && byteEq(b[i + j], needle[j], ci) {
                j += 1
            }
            if j == needle.count { result = i }
            i += 1
        }
        return result
    }

    private static func byteEq(_ a: UInt8, _ b: UInt8, _ ci: Bool) -> Bool {
        ci ? lower(a) == lower(b) : a == b
    }

    private static func starts(_ cs: [Character],
                               _ prefix: [Character]) -> Bool {
        var j = 0
        while j < prefix.count && j < cs.count && cs[j] == prefix[j] {
            j += 1
        }
        return j == prefix.count
    }

    private static func startsAt(_ cs: [Character], _ at: Int,
                                 _ prefix: [Character]) -> Bool {
        var j = 0
        while j < prefix.count && at + j < cs.count
            && cs[at + j] == prefix[j] {
            j += 1
        }
        return j == prefix.count
    }

    private static func ciStarts(_ cs: [Character], _ at: Int,
                                 _ kw: [Character]) -> Bool {
        var j = 0
        while j < kw.count && at + j < cs.count
            && lower(cs[at + j]) == kw[j] {
            j += 1
        }
        return j == kw.count
    }

    private static func lower(_ c: Character) -> Character {
        var result = c
        if c >= "A" && c <= "Z", let a = c.asciiValue {
            result = Character(Unicode.Scalar(a + 32))
        }
        return result
    }

    private static func find(_ cs: [Character], _ needle: [Character],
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

    private static func charEq(_ a: Character, _ b: Character,
                               _ ci: Bool) -> Bool {
        ci ? lower(a) == lower(b) : a == b
    }
}
