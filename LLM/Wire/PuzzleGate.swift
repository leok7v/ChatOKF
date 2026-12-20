import Foundation

package struct Puzzle: Sendable {
    package let category: String
    package let prompt: String
    package let accept: [String]

    package init(category: String, prompt: String, accept: [String]) {
        self.category = category
        self.prompt = prompt
        self.accept = accept
    }
}

package enum PuzzleVerdict: String, Sendable, Codable {
    case pass = "PASS"
    case fail = "FAIL"
    case incomplete = "INCM"
}

package struct PuzzleRun: Sendable, Codable {
    package var category = ""
    package var prompt = ""
    package var verdict = PuzzleVerdict.incomplete
    package var seconds = 0
    package var reasoning = ""
    package var content = ""

    package init() {}
}

package enum PuzzleGate {

    // Only the tail of the answer: a long deliberation contains the trap
    // answer, every discarded candidate and the phrase "no, wait".
    static let window = 300

    package static let puzzles: [Puzzle] = [
        Puzzle(category: "trap",
               prompt: "A bat and a ball cost 1.10 dollars in total. The bat "
                   + "costs 1.00 dollar more than the ball. How much does "
                   + "the ball cost?",
               accept: [#"0\.05"#, #"\b5 cents"#, "five cents"]),
        Puzzle(category: "trap",
               prompt: "If 5 machines take 5 minutes to make 5 widgets, how "
                   + "long would 100 machines take to make 100 widgets?",
               accept: [#"\b5 minutes"#, #"\bfive minutes"#]),
        Puzzle(category: "trap",
               prompt: "A lily patch doubles in size every day and covers "
                   + "the whole lake on day 48. On which day does it cover "
                   + "half the lake?",
               accept: [#"\b47\b"#, "forty[- ]seven"]),
        Puzzle(category: "trap",
               prompt: "Sally has 3 brothers. Each brother has 2 sisters. "
                   + "How many sisters does Sally have?",
               accept: [#"\bone\b"#, #"\b1\b"#]),
        Puzzle(category: "trap",
               prompt: "In a race you overtake the person in second place. "
                   + "What place are you in now?",
               accept: ["second", #"\b2nd"#]),
        Puzzle(category: "zebra",
               prompt: "Anna, Ben and Carl each drink one of tea, milk, "
                   + "juice. Anna does not drink tea. Ben drinks neither tea "
                   + "nor juice. What does Carl drink?",
               accept: [#"\btea\b"#]),
    ]

    // Markdown emphasis is stripped: a literal "1 sister" misses "**1**
    // sister".
    package static func normalize(_ text: String) -> String {
        let stripped = text.filter { c in !"*_`$".contains(c) }
        return stripped.split(whereSeparator: { c in c.isWhitespace })
            .joined(separator: " ").lowercased()
    }

    package static func verdict(_ puzzle: Puzzle,
                               content: String) -> PuzzleVerdict {
        let answer = normalize(content)
        let tail = String(answer.suffix(window))
        var out = PuzzleVerdict.incomplete
        if !tail.isEmpty {
            out = puzzle.accept.contains { pattern in
                matches(pattern, tail)
            } ? .pass : .fail
        }
        return out
    }

    package static func matches(_ pattern: String, _ text: String) -> Bool {
        var found = false
        if let re = try? NSRegularExpression(pattern: pattern) {
            found = re.firstMatch(in: text,
                                  range: NSRange(text.startIndex...,
                                                 in: text)) != nil
        }
        return found
    }

    package static func score(_ runs: [PuzzleRun]) -> (Int, Int) {
        let passed = runs.filter { r in r.verdict == .pass }.count
        let stalled = runs.filter { r in r.verdict == .incomplete }.count
        return (passed, stalled)
    }
}
