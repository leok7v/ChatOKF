import Foundation

extension Tools {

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

    static func exact(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    static func pageId(_ url: String, cut: String? = nil) -> String {
        let bare = url.replacingOccurrences(of: "https://", with: "")
            .replacingOccurrences(of: "http://", with: "")
            .replacingOccurrences(of: "www.", with: "")
        let aim = cut.map { text in "\n" + exact(text) } ?? ""
        return "pages/" + NoteFind.slug(bare) + "-"
            + NoteFind.stamp(Data((url + aim).utf8))
    }

    static func lookup(_ ids: [String], _ args: [ToolArg],
                       _ turn: ToolContext) -> PageLookup {
        let whole = (Int(firstValue(args, "offset") ?? "0") ?? 0) == 0
            && (firstValue(args, "section") ?? "").isEmpty
        let asked = Int(firstValue(args, "limit") ?? "") ?? 0
        return PageLookup(
            ids: whole ? ids : [],
            limit: asked > 0 ? max(asked, leastRead)
                             : turn.budget.articleChars)
    }

    @Sendable static func keptPage(_ args: [ToolArg],
                                   _ turn: ToolContext) -> PageLookup {
        let asked = objective(args, turn.memo)
        let cut = SearchProvider.parallel.on && !asked.isEmpty
        let ids = findArg(args, "url").map { url in
            (cut ? [pageId(url, cut: asked)] : []) + [pageId(url)]
        }
        return lookup(ids ?? [], args, turn)
    }

    @Sendable static func reached(_ args: [ToolArg],
                                  _ turn: ToolContext) -> String? {
        let asked = findArg(args, "url").flatMap { url in resolveSource(url) }
        return asked.flatMap { href in
            let unsent = local(href) || urlSecret(href) != nil
                || URL(string: href) == nil || turn.budget.exhausted
                || turn.memo.held(href, for: objective(args, turn.memo)) != nil
            return unsent ? nil : href
        }
    }

    static func runWebsearch(_ args: [ToolArg],
                             _ turn: ToolContext) async -> ToolResult {
        let query = findArg(args, "query") ?? ""
        let out: ToolResult
        if let secret = outboundSecret(query) {
            out = unsent(secret)
        } else {
            if !query.isEmpty { turn.memo.noteQuery(query) }
            out = await websearch(query, count: 5, turn)
        }
        return out
    }

    static func runFetch(_ args: [ToolArg],
                         _ turn: ToolContext) async -> ToolResult {
        let url = findArg(args, "url") ?? ""
        let secret = resolveSource(url).flatMap { href in urlSecret(href) }
        let budget = turn.budget
        let out: ToolResult
        if let secret {
            out = unsent(secret)
        } else if url.isEmpty {
            out = .failed("error: missing 'url' argument")
        } else if budget.exhausted {
            turn.report("fetch_url \(url): the turn's reading budget is "
                        + "spent")
            out = enoughRead
        } else {
            let limStr = findArg(args, "limit") ?? firstValue(args, "cap")
            let asked = limStr.flatMap { s in Int(s) } ?? 0
            let limit = asked <= 0 ? min(budget.articleChars, budget.room)
                                   : min(max(asked, leastRead), budget.room)
            let offset = findArg(args, "offset")
                .flatMap { s in Int(s) } ?? 0
            out = await fetch(url, limit: limit, offset: offset, turn,
                              objective: aim(args, turn.memo, url, offset))
            if out.status == .done { budget.charge(out.text.count) }
        }
        return out
    }

    private static func aim(_ args: [ToolArg], _ memo: TurnMemo,
                            _ url: String, _ offset: Int) -> String {
        let paged = offset > 0 && firstValue(args, "objective") == nil
        let cut = paged
            ? resolveSource(url).flatMap { href in memo.cut(for: href) }
            : nil
        return cut ?? objective(args, memo)
    }

    static func objective(_ args: [ToolArg], _ memo: TurnMemo) -> String {
        firstValue(args, "objective") ?? memo.lastQuery
    }

    static let enoughRead = ToolResult.refused(
        "That is enough reading for this answer. Do "
            + "not call another read tool; answer the user now from what you "
            + "have read.", fruitless: true)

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

    package static func websearch(_ query: String, count: Int,
                                 _ turn: ToolContext = ToolContext())
        async -> ToolResult {
        var result = ToolResult.failed("error: missing 'query' argument")
        if !query.isEmpty {
            let raw = query
            let query = stripOperators(raw)
            if query != raw {
                turn.report("web_search searching \"\(query)\" "
                    + "(operators stripped from \"\(raw)\")")
            }
            var topk = count
            if topk < 1 { topk = 5 }
            if topk > 20 { topk = 20 }
            result = await WebSearch.run(query, count: topk, turn.report)
        }
        return result
    }

    package static func fetch(_ url: String, limit: Int, offset: Int,
                             _ turn: ToolContext = ToolContext(),
                             objective: String = "") async -> ToolResult {
        var result = ToolResult.failed("error: missing 'url' argument")
        if !url.isEmpty {
            var lim = limit
            if lim == 0 { lim = 16_384 }
            let href = resolveSource(url)
            if let href, local(href) {
                result = .failed("error: '\(url)' is an address of this "
                    + "device or of its local network. fetch_url reads the "
                    + "public web only.")
            } else if let href {
                result = await fetchURL(href, as: url, lim, offset, turn,
                                        objective)
            } else {
                result = .failed("error: '\(url)' is not a web address. A "
                    + "picture, video or sound clip the user attached is "
                    + "already in this conversation, encoded for you: "
                    + "describe it from what you see and hear, and do not ask "
                    + "for a link.")
            }
        }
        return result
    }

    private static func fetchURL(_ href: String, as url: String,
                                 _ limit: Int, _ offset: Int,
                                 _ turn: ToolContext,
                                 _ objective: String) async -> ToolResult {
        let memo = turn.memo
        var result = ToolResult.failed("error: fetch failed (network error)")
        if memo.sliceDelivered(href, offset, for: objective) {
            turn.report("fetch_url repeat \(href) offset=\(offset) grounded")
            result = .refused("This exact page (offset \(offset)) was already "
                + "fetched in this turn; its text is above. Do not fetch "
                + "it again: continue from a different offset, fetch a "
                + "DIFFERENT page, or give your final answer now.",
                fruitless: true)
        } else if let cached = memo.held(href, for: objective) {
            result = page(cached.text, cut: cached.cut, href, url, limit,
                          offset, memo)
        } else if let address = URL(string: href) {
            var text = await distilled(href, objective, turn)
            let cut = text == nil ? nil : objective
            if text == nil {
                var req = URLRequest(url: address)
                req.setValue(agent, forHTTPHeaderField: "User-Agent")
                let got = await body(req, turn)
                if let got, succeeded(got.status) {
                    text = htmlToText(got.bytes)
                } else if let moved = got?.moved {
                    result = .failed("error: the page moved to \(moved), "
                        + "which is on another site. To read it, call "
                        + "fetch_url with that address.")
                } else if let got {
                    turn.report("fetch_url \(href) -> HTTP \(got.status)")
                    result = .failed("error: fetch failed "
                                     + "(HTTP \(got.status))")
                }
            }
            if let text {
                memo.notePage(href, text, cut: cut)
                result = page(text, cut: cut, href, url, limit, offset, memo)
            }
        }
        return result
    }

    private static func page(_ text: String, cut: String?, _ href: String,
                             _ url: String, _ limit: Int, _ offset: Int,
                             _ memo: TurnMemo) -> ToolResult {
        memo.noteSlice(href, offset, cut: cut)
        let got = delivered(text, limit, offset)
        let note = offset == 0
            ? ToolNote(id: pageId(url, cut: cut), title: url, source: url,
                       body: text)
            : nil
        return ToolResult(got.text, next: got.next.map { at in "\(at)" },
                          note: note)
    }

    static let agent = "Mozilla/5.0 (compatible; chatokf-agent/1.0)"

    static func succeeded(_ status: Int) -> Bool {
        (200 ... 299).contains(status)
    }

    static func status(_ response: URLResponse) -> Int {
        (response as? HTTPURLResponse)?.statusCode ?? 200
    }

    private static func distilled(_ href: String, _ objective: String,
                                  _ turn: ToolContext) async -> String? {
        var out: String? = nil
        if !objective.isEmpty && SearchProvider.parallel.on {
            out = await ParallelSearch.shared.fetch(
                href, objective: objective, turn.report)
            if let out {
                turn.report("fetch_url parallel \(href) -> "
                    + "\(out.utf8.count) chars for \"\(objective)\"")
            }
        }
        return out
    }

    static let leastRead = 1000
    static let maxBodyBytes = 4 << 20

    private static func body(_ req: URLRequest, _ turn: ToolContext)
        async -> (bytes: [UInt8], status: Int, moved: String?)? {
        var out: (bytes: [UInt8], status: Int, moved: String?)? = nil
        do {
            let first = req.url?.absoluteString ?? ""
            let guide = PublicRedirects(turn.report) { href in
                Sites.follows(href, from: first, turn)
            }
            let (stream, response) = try await URLSession.shared.bytes(
                for: req, delegate: guide)
            let code = status(response)
            var bytes: [UInt8] = []
            var it = stream.makeAsyncIterator()
            while succeeded(code), bytes.count < maxBodyBytes,
                  let byte = try await it.next() {
                bytes.append(byte)
            }
            out = (bytes, code, guide.moved)
        } catch {
            turn.report("fetch_url \(req.url?.absoluteString ?? "") "
                + "transport error: " + error.localizedDescription)
        }
        return out
    }

    static func deliverText(_ text: String, _ limit: Int,
                            _ offset: Int) -> String {
        delivered(text, limit, offset).text
    }

    static func delivered(_ text: String, _ limit: Int,
                          _ offset: Int) -> (text: String, next: Int?) {
        let b = Array(text.utf8)
        let tlen = b.count
        let start = max(offset, 0)
        var result: (text: String, next: Int?) = ("", nil)
        if tlen == 0 {
            result.text = "(empty)"
        } else if start >= tlen {
            result.text = "(offset \(start) is beyond the end; "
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
                result.next = next
            }
            result.text = out
        }
        return result
    }
}
