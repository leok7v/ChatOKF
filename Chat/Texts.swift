import Foundation

public enum Texts {

    public static func text(_ name: String, trimmed: Bool = true) -> String {
        let tongue = Bundle.main.preferredLocalizations.first ?? "en"
        let raw = file(name + "." + tongue) ?? file(name) ?? ""
        return trimmed ? raw.trimmingCharacters(in: .whitespacesAndNewlines)
                       : raw
    }

    public static func file(_ resource: String) -> String? {
        Bundle.main.url(forResource: resource, withExtension: "txt")
            .flatMap { url in try? String(contentsOf: url, encoding: .utf8) }
    }

}
