import Foundation

public enum TypedTurn {

    public static func preface(first: Bool, about: String = "",
                               turned: String = "") -> String {
        let said = (first ? [Flags.todayLine(), about] : [turned])
            .filter { line in !line.isEmpty }
        return said.isEmpty ? "" : said.joined(separator: " ") + "\n\n"
    }

    public static func text(_ prompt: String, preface: String = "",
                            block: String = "") -> String {
        preface + block + prompt
    }
}
