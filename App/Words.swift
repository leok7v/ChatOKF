import Foundation

enum Words {

    static var language: String {
        Bundle.main.preferredLocalizations.first ?? "en"
    }

    static func say(_ english: String) -> String {
        Bundle.main.localizedString(forKey: english, value: english,
                                    table: nil)
    }

    static func say(_ format: String, _ args: CVarArg...) -> String {
        let localized = say(format)
        return withVaList(args) { list in
            NSString(format: localized, locale: Locale.current,
                     arguments: list) as String
        }
    }

}
