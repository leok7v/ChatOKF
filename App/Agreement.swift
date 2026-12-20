import Foundation

enum Agreement: CaseIterable {

    case eula, disclaimer, gemma

    private var key: String {
        let out: String
        switch self {
        case .eula: out = "eulaAccepted.2026-09-12"
        case .disclaimer: out = "disclaimerAccepted"
        case .gemma: out = "gemmaTermsAccepted"
        }
        return out
    }

    static var stored: Set<Agreement> {
        Set(allCases.filter { one in
            UserDefaults.standard.bool(forKey: one.key)
        })
    }

    func store() { UserDefaults.standard.set(true, forKey: key) }

}
