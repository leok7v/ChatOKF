import Foundation
import LLM

struct ProbeQuestion: Decodable {
    let id: String
    let date: String
    let asked: String
}

enum RecallProbe {
    static let kept = 10

    static func day(_ at: Date?) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone.current
        f.dateFormat = "yyyy-MM-dd"
        return at.map { when in f.string(from: when) } ?? ""
    }

    static func seen(_ note: Concept, by date: String) -> String? {
        let lines = note.body.components(separatedBy: "\n").filter { line in
            !line.hasPrefix("- 20") || String(line.dropFirst(2).prefix(10))
                <= date
        }
        var seen = note
        seen.body = lines.joined(separator: "\n")
        return RecallProbe.day(note.generatedAt) <= date
            ? Store.tokenText(seen) : nil
    }

    static func questions(_ path: String) -> [ProbeQuestion] {
        let text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        return text.split(separator: "\n").compactMap { line in
            try? JSONDecoder().decode(ProbeQuestion.self, from: Data(line.utf8))
        }
    }

    static func ranked(_ store: Store, _ notes: [Concept],
                       _ asked: ProbeQuestion) -> [String: Any] {
        let query = store.queryTokens(asked.asked)
        let scored = notes.compactMap { note in
            RecallProbe.seen(note, by: asked.date).map { text in
                (id: note.id,
                 score: store.maxSim(query, store.passageTokens(text)))
            }
        }
        let top = scored.sorted { left, right in
            left.score != right.score
                ? left.score > right.score : left.id < right.id
        }.prefix(RecallProbe.kept)
        return ["id": asked.id, "top": top.map { hit in hit.id },
                "scores": top.map { hit in Double(hit.score) }]
    }

    static func searched(_ store: Store, _ asked: ProbeQuestion)
        -> [String: Any] {
        let hits = store.search([asked.asked], filter: Filter(type: "Note"),
                                limit: RecallProbe.kept).hits
        return ["id": asked.id, "top": hits.map { hit in hit.concept.id },
                "scores": hits.map { hit in Double(hit.relevance) }]
    }
}

@MainActor func runRecallProbe(_ args: CommandArgs) {
    let root = args.value("--recall-probe") ?? ""
    let asked = RecallProbe.questions(args.value("--questions") ?? "")
    let out = URL(fileURLWithPath: args.value("--out") ?? "probe.jsonl")
    var rows = ""
    if let path = EncoderPack.path,
       let embedder = ModernBertEmbedder.load(ggufPath: path) {
        let store = Store(root: URL(fileURLWithPath: root), embedder: embedder)
        store.load()
        let notes = store.concepts.filter { note in note.type == "Note" }
        let t0 = Date()
        let app = args.value("--probe-search") == "app"
        for question in asked {
            let row = app ? RecallProbe.searched(store, question)
                : RecallProbe.ranked(store, notes, question)
            if let data = try? JSONSerialization.data(withJSONObject: row) {
                rows += String(decoding: data, as: UTF8.self) + "\n"
            }
        }
        err(String(format: "[probe] %d question(s) over %d note(s) in %.1fs\n",
                   asked.count, notes.count, Date().timeIntervalSince(t0)))
        let whole = notes.map { note in
            ([note.description, note.body]).joined(separator: "\n")
        }
        let tokens = whole.reduce(0) { sum, text in
            sum + embedder.tokens(embedder.passagePrefix + text).count
        }
        err("[probe] \(notes.count) note(s), \(tokens) token(s), width "
            + "\(embedder.dim)\n")
    } else {
        err("[probe] no encoder; pass --encoder-folder\n")
    }
    try? rows.write(to: out, atomically: true, encoding: .utf8)
    exit(rows.isEmpty ? 2 : 0)
}
