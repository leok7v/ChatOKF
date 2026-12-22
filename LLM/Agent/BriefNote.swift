import Foundation

enum BriefNote {

    static let floor = 0.14
    static let asideFloor = 0.08
    static let newest = 2
    static let lineLimit = 600
    static let options = ["yes", "no"]

    static let question = "Read each message. Did its writer state a fact "
        + "about their own life, work, health, plans, family, friends or "
        + "pets? A task, a question or thanks is no such fact."

    static let examples: [(message: String, answer: String)] = [
        ("I moved to Boston in May.", "yes"),
        ("Write a story about a king.", "no"),
        ("My brother is a carpenter, what can he build for me?", "yes"),
        ("Make it shorter.", "no"),
        ("Mein Vater hatte gestern eine Operation. Was darf er essen?",
         "yes"),
        ("When is my birthday?", "no"),
        ("I have two meetings tomorrow and my car broke down, so I am "
            + "stressed. Where do I start?", "yes"),
        ("Thank you, great answer.", "no"),
        ("Why do cats purr?", "no"),
        ("\u{6211}\u{5728}\u{94F6}\u{884C}\u{5DE5}\u{4F5C}\u{3002}", "yes"),
        ("\u{8BF7}\u{628A}\u{5B83}\u{7FFB}\u{8BD1}\u{6210}\u{82F1}\u{6587}"
            + "\u{3002}", "no"),
        ("\u{041C}\u{044B} \u{043A}\u{0443}\u{043F}\u{0438}\u{043B}\u{0438} "
            + "\u{0434}\u{043E}\u{043C} \u{0432} "
            + "\u{0421}\u{0430}\u{043C}\u{0430}\u{0440}\u{0435}.", "yes"),
        ("\u{0421}\u{043A}\u{043E}\u{043B}\u{044C}\u{043A}\u{043E} "
            + "\u{043F}\u{043B}\u{0430}\u{043D}\u{0435}\u{0442} \u{0432} "
            + "\u{0421}\u{043E}\u{043B}\u{043D}\u{0435}\u{0447}\u{043D}"
            + "\u{043E}\u{0439} \u{0441}\u{0438}\u{0441}\u{0442}\u{0435}"
            + "\u{043C}\u{0435}?", "no"),
        ("We visit Rome with our kids next week. What can we see?", "yes"),
        ("The Moon is smaller than the Earth. Explain why.", "no"),
        ("What is the name of my dog?", "no"),
    ]

    static let frame = question + "\n\n" + examples.map { example in
        "Message: " + example.message + "\nAnswer: " + example.answer + "\n\n"
    }.joined() + "Message: {item}\nAnswer:"

    static func fresh(_ asked: [String], beside old: [ConversationNote.Line],
                      refused: Set<String> = [])
        -> [ConversationNote.Line] {
        asked.suffix(newest).compactMap { text in
            ConversationNote.written("facts: " + text.prefix(lineLimit))
        }.filter { line in
            !old.contains(line) && !refused.contains(line.text)
        }
    }

    static func refused(_ lines: [ConversationNote.Line],
                        _ shares: [[Double]],
                        floor: Double = floor) -> [String] {
        zip(lines, shares).filter { _, share in
            share.first.map { yes in yes < floor } ?? false
        }.map { line, _ in line.text }
    }

    static func told(_ lines: [ConversationNote.Line], _ shares: [[Double]],
                     floor: Double = floor) -> [ConversationNote.Line] {
        zip(lines, shares).filter { _, share in
            share.first.map { yes in yes >= floor } ?? false
        }.map { line, _ in line }
    }
}
