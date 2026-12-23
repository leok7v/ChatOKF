import Foundation

public enum TypedTurn {

    public static func preface(first: Bool, model: String,
                               about: String = "",
                               turned: String = "") -> String {
        let today = dateLine(ModelTraits.of(model).dateFrom)
        let said = (first ? [today, about] : [turned])
            .filter { line in !line.isEmpty }
        return said.isEmpty ? "" : said.joined(separator: " ") + "\n\n"
    }

    static func dateLine(_ from: ModelTraits.DateFrom) -> String {
        let out: String
        switch from {
        case .line: out = Flags.todayLine()
        case .clock: out = ""
        }
        return out
    }

    public static func text(_ prompt: String, preface: String = "",
                            block: String = "") -> String {
        preface + block + prompt
    }
}
