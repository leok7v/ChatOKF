import Foundation

extension Tools {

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

    static let wikis = (simple: "Simple English Wikipedia",
                        english: "Wikipedia")

    static func articleId(_ query: String, simple: Bool) -> String {
        let edition = simple ? "simple:" : "en:"
        return "pages/wiki-" + NoteFind.slug(query) + "-"
            + NoteFind.stamp(Data((edition + exact(query)).utf8))
    }

    @Sendable static func keptArticle(_ args: [ToolArg],
                                      _ turn: ToolContext) -> PageLookup {
        let id = findArg(args, "query").map { query in
            articleId(query, simple: isOn(args, "simple"))
        }
        return lookup(id.map { one in [one] } ?? [], args, turn)
    }

    static func runWikipedia(_ args: [ToolArg],
                             _ turn: ToolContext) async -> ToolResult {
        var result = ToolResult.failed("error: missing 'query' argument")
        if let query = findArg(args, "query"), !query.isEmpty {
            result = await wikipediaQuery(
                query, simple: isOn(args, "simple"),
                section: firstValue(args, "section") ?? "", turn)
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

    typealias Ranker = @Sendable (String, [String]) async -> [Float]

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
                         budget: Int, ranker: Ranker?) async -> Composed {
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
                               ranker: Ranker?) async -> Composed {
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

    package static func wikipediaQuery(_ query: String, simple: Bool,
                                      section: String = "",
                                      _ turn: ToolContext = ToolContext())
        async -> ToolResult {
        let wiki = simple ? wikis.simple : wikis.english
        var result = ToolResult.failed(
            "error: Wikipedia lookup failed (network error)")
        if turn.budget.exhausted {
            turn.report("wikipedia_query \"\(query)\": the turn's reading "
                        + "budget is spent")
            result = enoughRead
        } else {
            do {
                let got = try await wikipediaPage(query, simple: simple)
                if !succeeded(got.status) {
                    turn.report("wikipedia_query \"\(query)\" -> "
                                + "HTTP \(got.status)")
                    result = .failed("error: Wikipedia lookup failed "
                                     + "(HTTP \(got.status))")
                } else if let page = got.page {
                    result = await article(page, wiki: wiki, query: query,
                                           simple: simple, section: section,
                                           turn)
                } else {
                    turn.report("wikipedia_query \(simple ? "simple" : "en") "
                        + "\"\(query)\": no article")
                    result = ToolResult(
                        "No \(wiki) article matches \"\(query)\". "
                        + (simple ? "Try again with simple set to false, or "
                                  : "Try a shorter topic name, or ")
                        + "web_search, or answer from your own knowledge.")
                }
            } catch {
                turn.report("wikipedia_query \"\(query)\" transport error: "
                    + error.localizedDescription)
            }
        }
        return result
    }

    private static func ranker(_ shelf: (any PageShelf)?) -> Ranker? {
        var out: Ranker? = nil
        if let shelf {
            out = { query, texts in await shelf.rank(query, texts) }
        }
        return out
    }

    private static func article(_ page: WikiPage, wiki: String,
                                query: String, simple: Bool, section: String,
                                _ turn: ToolContext) async -> ToolResult {
        let budget = turn.budget
        let key = (simple ? "simple:" : "en:") + page.title
            + (section.isEmpty ? "" : "#" + section.lowercased())
        var result: ToolResult
        if let dup = turn.memo.title(for: key) {
            turn.report("wikipedia_query dedupe \"\(dup)\"")
            result = .refused("Article \"\(dup)\" was already retrieved in "
                + "this turn; its text is above. Do not request it again: use "
                + "it, query a DIFFERENT topic, or give your final answer "
                + "now.", fruitless: true)
        } else {
            let chars = min(budget.articleChars, budget.room)
            let asked = turn.question.isEmpty ? query : turn.question
            let made = await composed(
                page.text, query: asked, section: section, budget: chars,
                ranker: ranker(turn.shelf))
            turn.memo.note(key, page.title)
            budget.charge(made.text.count)
            let shown = made.shown.prefix(6).joined(separator: "; ")
            let edition = simple ? "simple" : "en"
            turn.report("""
                wikipedia_query \(edition) "\(query)" -> "\(page.title)" \
                \(page.text.count) chars, \(made.text.count) kept of \
                \(chars), \(made.shown.count) section(s) shown, \
                \(made.omitted.count) left out, \(budget.room) left in the \
                turn: \(shown)
                """)
            var text = "\(wiki) -- article \"\(page.title)\":\n" + made.text
            let related = relatedIn(made.text, links: page.links,
                                    cap: relatedCap)
            if !related.isEmpty, budget.room > 0 {
                text += "\n\nRelated articles: "
                    + related.joined(separator: "; ")
            }
            result = ToolResult(text)
            if section.isEmpty {
                result.note = ToolNote(
                    id: articleId(query, simple: simple), title: page.title,
                    source: "wikipedia:" + query, body: text)
            }
        }
        return result
    }

    static func wikipediaPage(_ query: String, simple: Bool)
        async throws -> (page: WikiPage?, status: Int) {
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
        var out: (page: WikiPage?, status: Int) = (nil, 200)
        if let url = comps?.url {
            var req = URLRequest(url: url)
            req.setValue(agent, forHTTPHeaderField: "User-Agent")
            let (data, response) = try await URLSession.shared.data(for: req)
            out = (wikiPage(data), status(response))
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

    package static func news(_ topic: String?) async -> ToolResult {
        var result = ToolResult.failed("error: news request failed")
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.timeZone = TimeZone(identifier: "UTC")
        fmt.dateFormat = "yyyy/MM/dd"
        let day = fmt.string(from: Date())
        let base = "https://en.wikipedia.org/api/rest_v1/feed/featured/"
        if let url = URL(string: base + day) {
            var req = URLRequest(url: url)
            req.setValue(agent, forHTTPHeaderField: "User-Agent")
            let fetched = try? await URLSession.shared.data(for: req)
            if let (data, response) = fetched, succeeded(status(response)) {
                result = ToolResult(newsFormat(data, topic))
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
}
