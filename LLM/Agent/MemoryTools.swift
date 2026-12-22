import Foundation

public struct NoteTools: ToolRunner {
    let memories: Memories
    let writes: Bool

    public init(memories: Memories, writes: Bool = true) {
        self.memories = memories
        self.writes = writes
    }

    public var shelf: (any PageShelf)? { memories }

    public func prose(network: Bool) -> String {
        "The user keeps their own notes, among them the pages, "
            + "documents and pictures they showed you. The ones that fit "
            + "a message arrive with it; " + MemoryTools.search
            + " finds the rest by meaning and " + MemoryTools.grep
            + " finds the lines that hold given words. What the user "
            + "asks you to remember is saved after your reply, so just "
            + "confirm it."
    }

    public var tools: [Tool] {
        MemoryTools.specs.filter { spec in
            writes || !MemoryTools.writeNames.contains(spec.name)
        }.map { spec in tool(spec) }
    }

    private func tool(_ spec: ToolSpec) -> Tool {
        let memories = memories
        return Tool(spec, look: MemoryTools.looks[spec.name]) { args, turn in
            await memories.tool(spec.name, args, turn.budget)
        }
    }

    public func beginTurn(_ context: ToolContext) { memories.beginTurn() }
}

package enum MemoryTools {

    package static let search = "search_notes"
    package static let grep = "grep_notes"
    package static let read = "read_note"
    package static let create = "create_note"
    package static let update = "update_note"
    package static let forget = "forget_note"

    package static let names = [search, grep, read, create, update, forget]

    static let writeNames: Set<String> = [create, update, forget]

    static let specs: [ToolSpec] = [
        ToolSpec(
            name: search,
            description: "Search the user's notes by meaning; returns id, "
                + "title and description of every note that is about the "
                + "question, then the lines anywhere in the notes that hold "
                + "the words of the question. Ask a full question, not a "
                + "keyword. For an exact word, number or phrase use "
                + grep + " instead. Use what comes back only when it "
                + "answers the user's latest message; when it says no note "
                + "is about this, answer from your own knowledge and say the "
                + "notes do not cover it. Put rephrasings in `also` rather "
                + "than searching again; narrow with `area` only when the "
                + "user names one.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"query\":{\"type\":\"string\"},"
                + "\"also\":{\"type\":\"string\",\"description\":\"Other "
                + "phrasings, separated by ;\"},"
                + "\"area\":{\"type\":\"string\"},"
                + "\"limit\":{\"type\":\"integer\"}},"
                + "\"required\":[\"query\"]}"),
        ToolSpec(
            name: grep,
            description: "Find the places in the user's notes where ALL the "
                + "given words occur close together, in any order, any "
                + "letter case. Put a phrase in double quotes to match it "
                + "exactly. End a word with * to match every word that "
                + "starts so (contract* finds contraction and contractions). "
                + "Not a regex. Returns note id, line number and the line; "
                + "then " + read + " that note from that line to see the "
                + "context.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"words\":{\"type\":\"string\",\"description\":\"The words "
                + "every place must hold, e.g. rule contractions\"},"
                + "\"limit\":{\"type\":\"integer\"}},"
                + "\"required\":[\"words\"]}"),
        ToolSpec(
            name: read,
            description: "Read one of the user's notes by id, 40 numbered "
                + "lines at a time. Pass `line` to start at a line number "
                + "from a " + grep + " hit (start a little before it), or "
                + "`about` to start where the note answers a question. "
                + "`lines` changes how many lines come back; the same read "
                + "again continues where the last one ended.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"id\":{\"type\":\"string\"},"
                + "\"line\":{\"type\":\"integer\"},"
                + "\"lines\":{\"type\":\"integer\"},"
                + "\"about\":{\"type\":\"string\"}},"
                + "\"required\":[\"id\"]}"),
        ToolSpec(
            name: create,
            description: "Record something NEW and durable about the user, "
                + "only when they ask you to remember it; having read a "
                + "document or a page is not such an ask. Fails if the id "
                + "exists or the note restates one on file, so " + search
                + " first and use " + update + " when the subject is "
                + "already covered. Ids are area/name, e.g. garden/tomatoes. "
                + "Tag medical, financial or address facts `private`.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"id\":{\"type\":\"string\"},"
                + "\"type\":{\"type\":\"string\"},"
                + "\"title\":{\"type\":\"string\"},"
                + "\"description\":{\"type\":\"string\",\"description\":"
                + "\"One sentence; this is what search matches on.\"},"
                + "\"tags\":{\"type\":\"string\"},"
                + "\"body\":{\"type\":\"string\"}},"
                + "\"required\":[\"id\",\"type\",\"title\",\"description\","
                + "\"body\"]}"),
        ToolSpec(
            name: update,
            description: "REPLACE one of the user's notes whole, only when "
                + "they ask. Fails if the id does not exist. " + read
                + " it first and carry forward everything worth keeping, "
                + "including its links, because nothing you omit survives.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"id\":{\"type\":\"string\"},"
                + "\"type\":{\"type\":\"string\"},"
                + "\"title\":{\"type\":\"string\"},"
                + "\"description\":{\"type\":\"string\"},"
                + "\"tags\":{\"type\":\"string\"},"
                + "\"body\":{\"type\":\"string\"}},"
                + "\"required\":[\"id\",\"type\",\"title\",\"description\","
                + "\"body\"]}"),
        ToolSpec(
            name: forget,
            description: "Retire one of the user's notes: it leaves search "
                + "but its links still resolve. Only when the user says it "
                + "is obsolete, never to tidy up.",
            parametersJSON: "{\"type\":\"object\",\"properties\":{"
                + "\"id\":{\"type\":\"string\"}},\"required\":[\"id\"]}"),
    ]

    static let looks: [String: ToolLook] = [
        search: ToolLook(label: "Note Search", symbol: "brain"),
        grep: ToolLook(label: "Note Grep", symbol: "text.magnifyingglass"),
        read: ToolLook(label: "Note Read", symbol: "text.book.closed"),
        create: ToolLook(label: "Remember", symbol: "square.and.pencil"),
        update: ToolLook(label: "Update Note", symbol: "square.and.pencil"),
        forget: ToolLook(label: "Forget", symbol: "eraser"),
    ]

    static func arg(_ args: [ToolArg], _ name: String) -> String? {
        Tools.findArg(args, name)
    }

    static func list(_ text: String?, _ separator: Character) -> [String] {
        (text ?? "").split(separator: separator)
            .map { part in part.trimmingCharacters(in: .whitespaces) }
            .filter { part in !part.isEmpty }
    }

    static func slug(_ text: String, words: Int) -> String {
        text.lowercased().filter { c in c != "'" && c != "\u{2019}" }
            .split(whereSeparator: { c in !c.isLetter && !c.isNumber })
            .prefix(words).joined(separator: "-")
    }

    static func validId(_ id: String) -> Bool {
        let parts = id.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy { part in
            !part.isEmpty && part.allSatisfy { c in
                c.isLetter || c.isNumber || c == "-" || c == "_"
            }
        }
    }

    static let pagingMark = "\n...[truncated: bytes "

    static func unpaged(_ text: String) -> String {
        var out = text
        let tail = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if tail.hasSuffix("]"),
           let mark = text.range(of: MemoryTools.pagingMark,
                                 options: .backwards) {
            out = String(text[..<mark.lowerBound])
        }
        return out
    }

    private static let failures = [
        ToolStatus.mark, "That is enough reading for this answer.",
        "This exact page", "No web results", "No section named \"",
        "No Simple English Wikipedia article matches \"",
        "No Wikipedia article matches \"",
    ]

    private static func failure(_ text: String) -> Bool {
        failures.contains { mark in text.hasPrefix(mark) }
            || (text.hasPrefix("Article \"")
                && text.contains("already retrieved"))
    }

    static func pageFailed(_ body: String) -> Bool {
        let lines = body.split(separator: "\n", maxSplits: 1,
                               omittingEmptySubsequences: false)
        let headed = lines.count == 2 && lines[0].contains(" -- article \"")
        return failure(body) || (headed && failure(String(lines[1])))
    }
}
