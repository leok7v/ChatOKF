import Foundation

public struct ConversationNote: Sendable {

    public struct Line: Sendable, Equatable {
        public let label: String
        public let text: String

        public init(label: String, text: String) {
            self.label = label
            self.text = text
        }
    }

    public let conversation: UUID
    public let title: String
    public let asked: [String]
    public let concludes: Bool

    public init(conversation: UUID, title: String, asked: [String],
                concludes: Bool) {
        self.conversation = conversation
        self.title = title
        self.asked = asked
        self.concludes = concludes
    }

    public static let area = "chat"
    public static let type = "Episode"
    public static let legacyType = "Conversation"
    static let tag = "conversation"
    static let pieceLimit = 200
    static let promptWords = 3
    static let promptCount = 12
    static let describedLimit = 220

    public static func id(_ conversation: UUID) -> String {
        area + "/" + String(conversation.uuidString.lowercased().prefix(8))
    }

    public static func isChat(_ concept: Concept) -> Bool {
        concept.type == type || concept.type == legacyType
    }

    public static func asked(_ prompts: [String],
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

    static func words(_ text: String) -> Int {
        var count = 0
        text.enumerateSubstrings(in: text.startIndex...,
                                 options: .byWords) { _, _, _, _ in
            count += 1
        }
        return count
    }

    static func pieces(_ prompt: String) -> [String] {
        var out: [String] = []
        for word in prompt.split(separator: " ") {
            if let last = out.last,
               last.count + 1 + word.count <= pieceLimit {
                out[out.count - 1] = last + " " + word
            } else {
                out.append(String(word))
            }
        }
        return out
    }

    public static let labels = ["title", "asked", "facts", "decided", "done",
                                "planned", "people", "things", "numbers"]
    static let shown: Set<String> = ["title", "asked", "facts", "decided",
                                     "done", "planned", "numbers", "people"]
    static let shownLines = 12

    public static let instruction = "Write an episode note about this "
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

    static func labelled(_ line: String) -> Line? {
        var out: Line? = nil
        let ns = line as NSString
        if let match = pattern.firstMatch(
            in: line, range: NSRange(location: 0, length: ns.length)) {
            let label = ns.substring(with: match.range(at: 1)).lowercased()
            let text = ns.substring(with: match.range(at: 2))
                .trimmingCharacters(in: CharacterSet(charactersIn: " *_"))
            let said = text.trimmingCharacters(
                in: CharacterSet(charactersIn: " *_."))
            let onlyRoles = label == "people" && found(roles, said)
            if !said.isEmpty, !found(filler, said), !onlyRoles {
                out = Line(label: label, text: text)
            }
        }
        return out
    }

    public static func parsed(_ raw: String) -> [Line] {
        raw.components(separatedBy: .newlines).compactMap { line in
            labelled(line)
        }
    }

    static let content: Set<String> = ["facts", "planned", "people",
                                       "things", "numbers"]
    static let framing: Set<String> = ["title", "asked"]

    public static func informs(_ lines: [Line]) -> Bool {
        lines.contains { line in content.contains(line.label) }
    }

    static func echoable(_ line: Line) -> Bool {
        !framing.contains(line.label)
    }

    static func first(_ lines: [Line], _ label: String) -> String? {
        lines.first { line in line.label == label }?.text
    }

    public static func titled(_ lines: [Line], or given: String) -> String {
        first(lines, "title") ?? given
    }

    public static func described(_ lines: [Line]) -> String {
        let asked = lines.filter { line in line.label == "asked" }
            .map { line in line.text }.joined(separator: " ")
        let other = first(lines, "title") ?? first(lines, "facts") ?? ""
        return String((asked.isEmpty ? other : asked).prefix(describedLimit))
    }

    public static func body(_ lines: [Line]) -> String {
        lines.map { line in line.label + ": " + line.text }
            .joined(separator: "\n")
    }

    static func summary(_ body: String) -> String {
        parsed(body).filter { line in shown.contains(line.label) }
            .prefix(shownLines)
            .map { line in
                line.text.trimmingCharacters(
                    in: CharacterSet(charactersIn: ". ")) + "."
            }.joined(separator: " ")
    }
}
