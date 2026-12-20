import Foundation

public enum SiteAnswer: String, CaseIterable, Sendable {
    case deny, once, always
}

public protocol SiteAsker: Sendable {
    func answer(for site: String, page: String,
                cargo: String?) async -> SiteAnswer
    func typed(_ page: String) async -> Bool
    func cargo(of page: String) async -> String?
}

public extension SiteAsker {
    func typed(_ page: String) async -> Bool { false }
    func cargo(of page: String) async -> String? { nil }
}

package struct FixedAnswer: SiteAsker {
    let given: SiteAnswer

    package init(_ given: SiteAnswer) { self.given = given }

    package func answer(for site: String, page: String,
                        cargo: String?) async -> SiteAnswer { given }
}

public enum Sites {

    private static let key = "sites.allowed"

    public static var allowed: [String] {
        UserDefaults.standard.stringArray(forKey: key) ?? []
    }

    public static func reset() {
        UserDefaults.standard.removeObject(forKey: key)
    }

    private static func allow(_ site: String) {
        let kept = allowed.filter { name in name != site }
        UserDefaults.standard.set(kept + [site], forKey: key)
    }

    public static var scripted: SiteAnswer? {
        let given = Flags.value("site-answer") ?? ""
        return given.isEmpty ? nil : SiteAnswer(rawValue: given) ?? .deny
    }

    public static var fixed: (any SiteAsker)? {
        scripted.map { given in FixedAnswer(given) }
    }

    static func name(_ host: String) -> String {
        var out = host.lowercased()
        while out.hasSuffix(".") { out.removeLast() }
        return out.hasPrefix("www.") ? String(out.dropFirst(4)) : out
    }

    static func site(_ href: String) -> String? {
        URL(string: href)?.host.map { host in name(host) }
    }

    static let published: [String] = [
        "wikipedia.org", "wikimedia.org", "wiktionary.org", "wikidata.org",
        "britannica.com", "merriam-webster.com", "arxiv.org", "nature.com",
        "science.org", "nasa.gov", "noaa.gov", "weather.gov", "nih.gov",
        "cdc.gov", "fda.gov", "usgs.gov", "nist.gov", "loc.gov",
        "census.gov", "who.int", "un.org", "europa.eu", "worldbank.org",
        "mayoclinic.org", "bbc.com", "bbc.co.uk", "reuters.com",
        "apnews.com", "npr.org", "nytimes.com", "theguardian.com",
        "developer.apple.com", "support.apple.com", "learn.microsoft.com",
        "developer.android.com", "developer.mozilla.org", "swift.org",
        "python.org", "rust-lang.org", "go.dev", "nodejs.org",
        "kotlinlang.org", "postgresql.org", "sqlite.org", "gnu.org",
        "rfc-editor.org", "ietf.org",
    ]

    static let shared: Set<String> = [
        "stackoverflow.com", "stackexchange.com", "superuser.com",
        "serverfault.com", "askubuntu.com", "mathoverflow.net",
        "github.com", "gist.github.com", "raw.githubusercontent.com",
        "gitlab.com", "pypi.org", "npmjs.com", "crates.io", "docs.rs",
        "pkg.go.dev", "huggingface.co", "news.ycombinator.com",
        "ycombinator.com", "openstreetmap.org", "imdb.com", "reddit.com",
        "old.reddit.com", "youtube.com", "medium.com", "quora.com",
        "linkedin.com", "x.com", "twitter.com", "facebook.com",
        "instagram.com", "threads.com", "bsky.app",
    ]

    static let engines: Set<String> = [
        "google.com", "bing.com", "duckduckgo.com",
    ]

    private static let enginePlaces: Set<String> = [
        "", "search", "html", "news", "maps",
    ]

    private static let forwards: Set<String> = [
        "redirect", "redir", "slink", "safety", "l.php", "flx", "share",
        "sharer", "sharer.php", "login", "signin", "logout", "oauth", "l",
    ]

    private static func covers(_ name: String, _ site: String) -> Bool {
        site == name || site.hasSuffix("." + name)
    }

    private static func place(_ href: String) -> String {
        let path = URL(string: href)?.path ?? ""
        return path.split(separator: "/").first.map(String.init) ?? ""
    }

    private static func carries(_ href: String) -> Bool {
        let tail = href.drop { c in c != "?" }
        let plain = String(tail).removingPercentEncoding ?? String(tail)
        return plain.contains("://") || plain.contains("%3A%2F%2F")
    }

    static func trusts(_ href: String) -> Bool {
        var out = false
        if let site = site(href), !carries(href) {
            let place = place(href).lowercased()
            out = published.contains { name in covers(name, site) }
                || ((shared.contains(site)
                     || covers("stackexchange.com", site))
                    && !forwards.contains(place))
                || (engines.contains(site) && enginePlaces.contains(place))
        }
        return out
    }

    public static func bare(_ address: String) -> String {
        var rest = Substring(address)
        for scheme in ["https://", "http://"]
        where rest.lowercased().hasPrefix(scheme) {
            rest = rest.dropFirst(scheme.count)
        }
        rest = rest.prefix { c in c != "#" }
        let host = rest.prefix { c in c != "/" && c != "?" }
        var out = name(String(host)) + rest.dropFirst(host.count)
        while out.hasSuffix("/") { out.removeLast() }
        return out
    }

    public static func typed(_ page: String, in text: String) -> Bool {
        let edges = CharacterSet(charactersIn: "<>()[]{}\"'`,;:!?.")
        let wanted = bare(page)
        return text.components(separatedBy: .whitespacesAndNewlines)
            .contains { word in
                bare(word.trimmingCharacters(in: edges)) == wanted
            }
    }

    static func permits(_ href: String, _ turn: ToolContext) -> Bool {
        let names = allowed + turn.memo.openSites
        let site = site(href) ?? ""
        return turn.sites == nil || trusts(href)
            || names.contains { name in covers(name, site) }
    }

    static func follows(_ href: String, from first: String,
                        _ turn: ToolContext) -> Bool {
        let home = site(first) ?? ""
        return permits(href, turn)
            || (!home.isEmpty && covers(home, site(href) ?? "")
                && !trusts(first))
    }

    private static let runWords = 4
    private static let runLetters = 12
    private static let packedRun = 32
    private static let longQuery = 200
    private static let longNumber = 6

    private static func words(_ text: String) -> [String] {
        text.lowercased().split { c in !c.isLetter && !c.isNumber }
            .map(String.init)
    }

    private static func lined(_ texts: [String]) -> String {
        texts.map { text in
            " " + words(text).joined(separator: " ") + " "
        }.joined(separator: "\n")
    }

    private static func told(_ run: ArraySlice<String>, _ own: String,
                             _ asked: String) -> Bool {
        let phrase = " " + run.joined(separator: " ") + " "
        return own.contains(phrase) && !asked.contains(phrase)
    }

    private static func phrase(_ sent: [String], _ own: String,
                               _ asked: String) -> String? {
        let first = sent.indices.dropLast(runWords - 1).first { at in
            let run = sent[at ..< at + runWords]
            return run.joined().count >= runLetters && told(run, own, asked)
        }
        return first.map { at in
            var end = at + runWords
            while end < sent.count, told(sent[at ... end], own, asked) {
                end += 1
            }
            return sent[at ..< end].joined(separator: " ")
        }
    }

    public static func cargo(of page: String, own texts: [String],
                             asked question: String) -> String? {
        let plain = page.replacingOccurrences(of: "+", with: " ")
        let sent = words(plain.removingPercentEncoding ?? plain)
        let own = lined(texts)
        let asked = lined([question])
        let number = sent.first { word in
            word.count >= longNumber && word.allSatisfy(\.isNumber)
                && told([word], own, asked)
        }
        let packed = sent.first { word in word.count >= packedRun }
        let query = page.drop { c in c != "?" }
        return phrase(sent, own, asked) ?? number ?? packed
            ?? (query.count > longQuery ? String(query) : nil)
    }

    static func asks(_ href: String, _ turn: ToolContext) async -> Bool {
        var out = permits(href, turn)
        if let asker = turn.sites, let site = site(href) {
            if await asker.typed(href) {
                turn.report("[site] \(site): typed by the user")
                out = true
            } else if let cargo = await asker.cargo(of: href) {
                out = await asker.answer(for: site, page: href,
                                         cargo: cargo) != .deny
                turn.report("[site] \(site): the address carries text, "
                            + (out ? "sent" : "denied"))
            } else if !out, !turn.memo.refused(site) {
                out = await answered(asker, site, href, turn)
            }
        }
        return out
    }

    private static func answered(_ asker: any SiteAsker, _ site: String,
                                 _ href: String,
                                 _ turn: ToolContext) async -> Bool {
        let answer = await asker.answer(for: site, page: href, cargo: nil)
        turn.memo.note(site: site, answer)
        if answer == .always { allow(site) }
        turn.report("[site] \(site): " + answer.rawValue)
        return answer != .deny
    }

    static func withheld(_ site: String) -> ToolResult {
        .refused("The app may not read \(site) without the permission of the "
                 + "user, and the user did not give it. Do not call for "
                 + "\(site) again in this answer. Use another source, or "
                 + "answer from what you have.")
    }
}
