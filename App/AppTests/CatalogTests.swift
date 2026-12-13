import Chat
import Foundation
import TTS
import XCTest

final class CatalogTests: XCTestCase {

    private static let languages = Speech.languages.subtracting(["na"])

    private static func catalog(_ name: String) throws -> [String: Any] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(name)
        let json = try JSONSerialization.jsonObject(
            with: Data(contentsOf: url))
        let root = json as? [String: Any] ?? [:]
        return root["strings"] as? [String: Any] ?? [:]
    }

    private static func localizations(_ entry: Any) -> [String: Any] {
        let fields = entry as? [String: Any] ?? [:]
        return fields["localizations"] as? [String: Any] ?? [:]
    }

    private static func unitValue(_ unit: Any?) -> String? {
        let fields = unit as? [String: Any] ?? [:]
        let string = fields["stringUnit"] as? [String: Any] ?? [:]
        return string["value"] as? String
    }

    private static func values(_ localization: Any?) -> [String] {
        let fields = localization as? [String: Any] ?? [:]
        let variations = fields["variations"] as? [String: Any] ?? [:]
        let plural = variations["plural"] as? [String: Any] ?? [:]
        let single = unitValue(localization).map { value in [value] } ?? []
        let forms = plural.values.compactMap { form in unitValue(form) }
        return (single + forms).filter { value in !value.isEmpty }
    }

    private static func placeholders(_ text: String) -> [String] {
        let pattern = "%%|%(?:([0-9]+)\\$)?([-+ #0']*[0-9]*" +
            "(?:\\.[0-9]+)?(?:hh|h|ll|l|q|z|t|j|L)?" +
            "[@dDiuUxXoOfFeEgGcCsSpaA])"
        let regex = try? NSRegularExpression(pattern: pattern)
        let whole = NSRange(text.startIndex..., in: text)
        let matches = regex?.matches(in: text, range: whole) ?? []
        var found: [String] = []
        var next = 1
        for match in matches {
            let spec = Range(match.range(at: 2), in: text)
            let position = Range(match.range(at: 1), in: text)
            if let spec {
                let index = position.flatMap { r in Int(text[r]) } ?? next
                found.append("\(index):\(text[spec])")
                next += 1
            } else {
                found.append("0:%")
            }
        }
        return found.sorted()
    }

    private static func lacking(_ strings: [String: Any],
                                _ wanted: Set<String>) -> [String] {
        strings.keys.sorted().flatMap { key in
            let given = localizations(strings[key] as Any)
            return wanted.sorted().filter { lang in
                values(given[lang]).isEmpty
            }.map { lang in "\(lang): \(key)" }
        }
    }

    func testEveryKeyHasATranslationInEveryLanguageOfTheVoice() throws {
        let strings = try Self.catalog("Localizable.xcstrings")
        let missing = Self.lacking(strings,
                                   Self.languages.subtracting(["en"]))
        XCTAssertGreaterThan(strings.count, 500)
        XCTAssertEqual(Array(missing.prefix(20)), [],
                       "\(missing.count) translations missing")
    }

    func testEveryTranslationKeepsThePlaceholdersOfItsKey() throws {
        let strings = try Self.catalog("Localizable.xcstrings")
        let wrong = strings.keys.sorted().flatMap { key in
            let want = Self.placeholders(key)
            return Self.localizations(strings[key] as Any)
                .sorted { a, b in a.key < b.key }
                .flatMap { lang, given in
                    Self.values(given).filter { value in
                        Self.placeholders(value) != want
                    }.map { value in "\(lang): \(key) -> \(value)" }
                }
        }
        XCTAssertEqual(Array(wrong.prefix(20)), [],
                       "\(wrong.count) translations break a placeholder")
    }

    func testThePlaceholderReaderSeesPositionsAndPercent() {
        XCTAssertEqual(Self.placeholders("%@ of %.1f, %lld%%"),
                       ["0:%", "1:@", "2:.1f", "3:lld"])
        XCTAssertEqual(Self.placeholders("%3$lld%% %2$.1f %1$@"),
                       Self.placeholders("%@ of %.1f, %lld%%"))
        XCTAssertNotEqual(Self.placeholders("%1$lld"),
                          Self.placeholders("%@"))
    }

    func testTheInfoPlistCatalogCoversEveryLanguage() throws {
        let strings = try Self.catalog("InfoPlist.xcstrings")
        let missing = Self.lacking(strings, Self.languages)
        XCTAssertNotNil(strings["NSMicrophoneUsageDescription"])
        XCTAssertNotNil(strings["CFBundleDisplayName"])
        XCTAssertEqual(missing, [])
    }

    func testTheBuiltAppShowsTheCatalogInEveryLanguage() throws {
        let strings = try Self.catalog("Localizable.xcstrings")
        let built = Set(Bundle.main.localizations)
        let others = Self.languages.subtracting(["en"]).sorted()
        let wrong = others.flatMap { lang in
            let path = Bundle.main.path(forResource: lang, ofType: "lproj")
            let bundle = path.flatMap { p in Bundle(path: p) }
            return strings.keys.sorted().compactMap { key in
                let want = Self.unitValue(
                    Self.localizations(strings[key] as Any)[lang])
                let got = bundle?.localizedString(forKey: key, value: "\u{0}",
                                                  table: nil)
                return want == nil || got == want ? nil : "\(lang): \(key)"
            }
        }
        XCTAssertEqual(Self.languages.subtracting(built), [])
        XCTAssertEqual(Array(wrong.prefix(20)), [],
                       "\(wrong.count) built texts differ from the catalog")
    }

    private static func localizedTexts() -> [String] {
        let urls = Bundle.main.urls(forResourcesWithExtension: "txt",
                                    subdirectory: nil) ?? []
        let names = urls.compactMap { url in
            let parts = url.deletingPathExtension().lastPathComponent
                .split(separator: ".")
            return parts.count > 1 ? String(parts[0]) : nil
        }
        return Set(names).sorted()
    }

    private static func frame(_ phrase: String) -> [Character] {
        [phrase.first, phrase.last].compactMap { edge in edge }
            .filter { edge in
                !edge.isLetter && !edge.isNumber && !edge.isPunctuation
            }
    }

    private static func misshapen(_ name: String,
                                  _ lang: String) -> [String] {
        let want = Whimsical.phrases(Texts.file(name) ?? "")
        let got = Whimsical.phrases(Texts.file(name + "." + lang) ?? "")
        let count = got.count == want.count ? [] :
            ["\(lang) \(name): \(got.count) items, want \(want.count)"]
        let frames = zip(want, got).enumerated().compactMap { index, pair in
            frame(pair.0) == frame(pair.1) ? nil :
                "\(lang) \(name):\(index + 1): \(pair.1)"
        }
        return count + frames
    }

    func testEveryLanguageOfTheVoiceHasEachTextInTheShapeOfTheEnglish() {
        let names = Self.localizedTexts()
        let others = Self.languages.subtracting(["en"]).sorted()
        let wrong = names.flatMap { name in
            others.flatMap { lang in Self.misshapen(name, lang) }
        }
        XCTAssertGreaterThanOrEqual(names.count, 20)
        XCTAssertEqual(Array(wrong.prefix(20)), [],
                       "\(wrong.count) texts differ from the English shape")
    }

}
