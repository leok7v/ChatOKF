import Foundation

public struct ConversationNote: Sendable {

    public struct Line: Sendable, Equatable {
        package let label: String
        package let text: String

        package init(label: String, text: String) {
            self.label = label
            self.text = text
        }
    }

    public let conversation: UUID
    public let title: String
    public let asked: [String]
    public let concludes: Bool
    public let part: Int

    package init(conversation: UUID, title: String, asked: [String],
                concludes: Bool, part: Int = 1) {
        self.conversation = conversation
        self.title = title
        self.asked = asked
        self.concludes = concludes
        self.part = part
    }

    public var id: String { ConversationNote.id(conversation, part: part) }

    package static let area = "chat"
    package static let type = "Episode"
    package static let legacyType = "Conversation"
    static let tag = "conversation"
    static let pieceLimit = 200
    static let promptWords = 3
    static let promptCount = 12
    static let describedLimit = 220

    static let shortId = 8

    public static func id(_ conversation: UUID, part: Int = 1) -> String {
        area + "/"
            + String(conversation.uuidString.lowercased().prefix(shortId))
            + (part > 1 ? "-\(part)" : "")
    }

    package static func head(_ id: String) -> String {
        String(id.prefix(area.count + 1 + shortId))
    }

    package static func parts(of conversation: UUID,
                              in ids: some Sequence<String>) -> [String] {
        let first = id(conversation)
        return ids.filter { id in head(id) == first }.sorted()
    }

    package static func barred(_ id: String, _ marks: Set<String>) -> Bool {
        marks.contains(id) || marks.contains(head(id))
    }

    package static func isChat(_ concept: Concept) -> Bool {
        concept.type == type || concept.type == legacyType
    }

    package static func asked(_ prompts: [String],
                             samples: Set<String>) -> [String] {
        let kept = prompts.map { prompt in
            prompt.split(whereSeparator: { c in c.isWhitespace })
                .joined(separator: " ")
        }.filter { prompt in
            !samples.contains(prompt)
                && words(prompt) >= promptWords
        }
        return Array(kept.suffix(promptCount))
    }

    public static func made(_ conversation: UUID, title: String,
                            said: [String], last: String?,
                            samples: Set<String> = [],
                            writes: Bool = true,
                            part: Int = 1) -> ConversationNote? {
        let kept = asked(said, samples: samples)
        let counts = last.map { text in
            asked([text], samples: []) == kept.suffix(1)
        } ?? true
        return kept.isEmpty ? nil : ConversationNote(
            conversation: conversation, title: title, asked: kept,
            concludes: writes && counts, part: part)
    }

    static func wordRanges(_ text: String) -> [Range<String.Index>] {
        var out: [Range<String.Index>] = []
        text.enumerateSubstrings(
            in: text.startIndex...,
            options: [.byWords, .substringNotRequired]) { _, range, _, _ in
            out.append(range)
        }
        return out
    }

    static func wordList(_ text: String) -> [String] {
        wordRanges(text).map { range in String(text[range]) }
    }

    static func words(_ text: String) -> Int {
        wordRanges(text).count
    }

    static let questionMarks: Set<Unicode.Scalar> = [
        "?", "\u{FF1F}", "\u{061F}", "\u{037E}", "\u{055E}", "\u{1367}",
    ]
    static let clauseMarks: Set<Unicode.Scalar> = questionMarks.union([
        ",", ";", ".", "!", "\u{FF0C}", "\u{3002}", "\u{FF01}", "\u{FF1B}",
        "\u{3001}", "\u{060C}", "\u{061B}",
    ])

    static func asks(_ text: String) -> Bool {
        text.unicodeScalars.contains { mark in questionMarks.contains(mark) }
    }

    static func endsAsked(_ text: String) -> Bool {
        text.unicodeScalars.last.map { mark in
            questionMarks.contains(mark)
        } ?? false
    }

    static func endsClause(_ mark: Character) -> Bool {
        mark.unicodeScalars.count == 1
            && clauseMarks.contains(mark.unicodeScalars.first!)
    }

    private static func trimmed(_ text: Substring) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func pieces(_ prompt: String) -> [String] {
        let starts = wordRanges(prompt).map { range in range.lowerBound }
        var out: [String] = []
        var from = prompt.startIndex
        var end = prompt.startIndex
        for at in starts.indices {
            let next = at + 1 < starts.count ? starts[at + 1]
                                             : prompt.endIndex
            if trimmed(prompt[from..<next]).count > pieceLimit && end > from {
                out.append(trimmed(prompt[from..<end]))
                from = end
            }
            end = next
        }
        let last = trimmed(prompt[from...])
        return last.isEmpty ? out : out + [last]
    }

    package static let labels = ["title", "asked", "facts", "decided", "done",
                                "planned", "people", "things", "numbers"]
    static let shown: Set<String> = ["title", "asked", "facts", "decided",
                                     "done", "planned", "numbers", "people"]
    static let shownLines = 12

    package static let instruction = "Write an episode note about this "
        + "conversation. Write it in the language of the conversation. "
        + "Write only lines in this exact format, nothing else:\n\n"
        + "title: <5 to 9 words that name the subject, with names>\n"
        + "asked: <what the user asked or wanted> (1 to 2 lines)\n"
        + "facts: <a fact the user stated about their life, people, pets, "
        + "home, work, health or money, with names and numbers> "
        + "(0 or more lines)\n"
        + "decided: <what was decided> (0 or more lines)\n"
        + "done: <what the user did or what happened> (0 or more lines)\n"
        + "planned: <what is planned, with its date as said> "
        + "(0 or more lines)\n"
        + "people: <a name and its role> (0 or more lines)\n"
        + "things: <an object, pet, product or place> (0 or more lines)\n"
        + "numbers: <an amount, date or size, as said> (0 or more lines)\n\n"
        + "Write only what the conversation says. Do not invent. Leave out "
        + "the notes from earlier chats that came with a message, leave out "
        + "what the assistant did, looked up or could not find, leave out "
        + "the date and time of the chat, and leave out a label that has "
        + "nothing. One item per line, each line "
        + "starts with its label."

    static let pattern = try! NSRegularExpression(
        pattern: "^[\\s\\-*+>#\u{2022}\\d.)]*[*_]*\\s*("
            + labels.joined(separator: "|")
            + ")s?\\s*[*_]*\\s*:\\s*[*_]*\\s*(.*?)\\s*$",
        options: [.caseInsensitive])

    static let filler = try! NSRegularExpression(
        pattern: "^(none|n/?a|nothing|-+)\\b[^a-z]*($|mentioned|specified"
            + "|stated)|^no (specific |future |other |further |concrete "
            + "|new )*(plans?|people|persons?|names?|decisions?|numbers?"
            + "|amounts?|dates?)\\b|\\b(was|were) (not )?(mentioned"
            + "|specified|stated|discussed)\\b|\\bnot (mentioned|specified"
            + "|stated|discussed)\\b",
        options: [.caseInsensitive])

    static let roles = try! NSRegularExpression(
        pattern: "^((the )?(user|assistant)( \\([^)]*\\))?[,;]? *(and )?)+$",
        options: [.caseInsensitive])

    static func found(_ regex: NSRegularExpression, _ text: String) -> Bool {
        regex.firstMatch(in: text, range: NSRange(
            text.startIndex..., in: text)) != nil
    }

    private static func said(_ text: String) -> String {
        text.trimmingCharacters(in: CharacterSet(charactersIn: " *_."))
    }

    static func written(_ line: String) -> Line? {
        var out: Line? = nil
        let ns = line as NSString
        if let match = pattern.firstMatch(
            in: line, range: NSRange(location: 0, length: ns.length)) {
            let label = ns.substring(with: match.range(at: 1)).lowercased()
            let text = ns.substring(with: match.range(at: 2))
                .trimmingCharacters(in: CharacterSet(charactersIn: " *_"))
            if !said(text).isEmpty { out = Line(label: label, text: text) }
        }
        return out
    }

    static func labelled(_ line: String) -> Line? {
        written(line).flatMap { answer in
            let onlyRoles = answer.label == "people"
                && found(roles, said(answer.text))
            return found(filler, said(answer.text)) || onlyRoles
                ? nil : answer
        }
    }

    package static func parsed(_ raw: String) -> [Line] {
        raw.components(separatedBy: .newlines).compactMap { line in
            labelled(line)
        }
    }

    package static func stored(_ body: String) -> [Line] {
        body.components(separatedBy: .newlines).compactMap { line in
            written(line)
        }
    }

    static let content: Set<String> = ["facts", "planned", "people",
                                       "things", "numbers"]
    static let framing: Set<String> = ["title", "asked"]

    package static func informs(_ lines: [Line]) -> Bool {
        lines.contains { line in content.contains(line.label) }
    }

    static func echoable(_ line: Line) -> Bool {
        !framing.contains(line.label)
    }

    static func first(_ lines: [Line], _ label: String) -> String? {
        lines.first { line in line.label == label }?.text
    }

    package static func titled(_ lines: [Line], or given: String) -> String {
        first(lines, "title") ?? given
    }

    package static func described(_ lines: [Line]) -> String {
        let asked = lines.filter { line in line.label == "asked" }
            .map { line in line.text }.joined(separator: " ")
        let other = first(lines, "title") ?? first(lines, "facts") ?? ""
        return String((asked.isEmpty ? other : asked).prefix(describedLimit))
    }

    package static func body(_ lines: [Line]) -> String {
        lines.map { line in line.label + ": " + line.text }
            .joined(separator: "\n")
    }

    static func summary(_ body: String) -> String {
        stored(body).filter { line in shown.contains(line.label) }
            .prefix(shownLines)
            .map { line in
                line.text.trimmingCharacters(
                    in: CharacterSet(charactersIn: ". ")) + "."
            }.joined(separator: " ")
    }
}
