import Foundation

package struct ToldLine: Sendable {
    package let text: String
    package let score: Float
}

package struct PastTurn: Sendable, Codable {
    package let part: Int
    package let said: String
    package let answer: String
}

package struct ChatWindow: Sendable, Codable {

    private struct Turn: Sendable, Codable {
        let said: String
        var answer = ""
        var given: Set<String> = []
    }

    package private(set) var part = 1
    package private(set) var past: [PastTurn] = []
    private var turns: [Turn] = []
    package private(set) var own: [String: Double] = [:]
    private var shed = 0

    package init() {}

    package var said: [String] { turns.map { turn in turn.said } }

    package var recalled: Set<String> {
        turns.reduce(into: []) { all, turn in all.formUnion(turn.given) }
    }

    package mutating func mark(_ line: String, _ odds: Double) {
        own[line] = odds
    }

    package func personal(early: Bool, live: Bool = true) -> [String] {
        told(early: early, live: live).filter { line in own[line] != nil }
    }

    package func told(early: Bool, live: Bool = true) -> [String] {
        var seen: Set<String> = []
        let gone = past.map { turn in turn.said }
        let here = live && (early || !past.isEmpty)
            ? Array(said.dropLast()) : []
        return (gone + here).flatMap { text in ChatWindow.passages(text) }
            .filter { line in seen.insert(line).inserted }
    }

    package mutating func hear(_ prompt: String) {
        turns.append(Turn(said: prompt))
    }

    package mutating func unhear() {
        if let last = turns.last, last.answer.isEmpty { turns.removeLast() }
    }

    package static func rebuilt(_ said: [(said: String, answer: String)],
                                shed: Int, part: Int) -> ChatWindow {
        var out = ChatWindow()
        for turn in said {
            out.hear(turn.said)
            out.answer(turn.answer)
        }
        _ = out.slide(to: shed)
        out.part = max(out.part, part)
        return out
    }

    package mutating func answer(_ text: String) {
        if !turns.isEmpty { turns[turns.count - 1].answer = text }
    }

    package mutating func give(_ ids: [String]) {
        if !turns.isEmpty { turns[turns.count - 1].given.formUnion(ids) }
    }

    package mutating func slide(to total: Int) -> Bool {
        let gone = min(max(0, total - shed), turns.count)
        shed = max(shed, total)
        if gone > 0 {
            past += turns.prefix(gone).map { turn in
                PastTurn(part: part, said: turn.said, answer: turn.answer)
            }
            turns.removeFirst(gone)
            part += 1
        }
        return gone > 0
    }

    static let passageLimit = 240

    package static func passages(_ text: String) -> [String] {
        let whole = flat(text)
        let short = whole.isEmpty ? [] : [whole]
        return whole.count <= passageLimit ? short : sentences(text)
    }

    static func flat(_ text: String, limit: Int = Int.max) -> String {
        let whole = text.filter { c in !"*`#".contains(c) }
            .split(whereSeparator: { c in c.isWhitespace })
            .joined(separator: " ")
        return cut(whole, limit)
    }

    static func plain(_ text: String, limit: Int) -> String {
        cut(text.split(whereSeparator: { c in c.isNewline })
            .map { line in flat(String(line)) }
            .filter { line in !line.isEmpty }.joined(separator: "\n"), limit)
    }

    private static func cut(_ text: String, _ limit: Int) -> String {
        text.count > limit ? text.prefix(limit) + " ..." : text
    }

    private static func sentences(_ text: String) -> [String] {
        var out: [String] = []
        text.enumerateSubstrings(
            in: text.startIndex..., options: .bySentences) { part, _, _, _ in
            let line = flat(part ?? "")
            if ConversationNote.words(line) > 1 { out.append(line) }
        }
        return out
    }
}
