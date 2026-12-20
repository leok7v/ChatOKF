import Foundation

package final class TurnMemo: @unchecked Sendable {
    static let maxPages = 4
    static let maxPageBytes = 2 << 20

    private let lock = NSLock()
    private var titles: [String: String] = [:]
    private var pages: [(url: String, text: String, cut: String?)] = []
    private var slices: Set<String> = []
    private var query = ""
    private var sites: [String: SiteAnswer] = [:]

    package init() {}

    var openSites: [String] {
        lock.withLock {
            sites.filter { entry in entry.value != .deny }.map(\.key)
        }
    }

    func refused(_ site: String) -> Bool {
        lock.withLock { sites[site] == .deny }
    }

    func note(site: String, _ answer: SiteAnswer) {
        lock.withLock { sites[site] = answer }
    }

    func title(for key: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return titles[key]
    }

    func note(_ key: String, _ title: String) {
        lock.lock()
        titles[key] = title
        lock.unlock()
    }

    func noteQuery(_ q: String) {
        lock.lock()
        query = q
        lock.unlock()
    }

    var lastQuery: String {
        lock.lock()
        defer { lock.unlock() }
        return query
    }

    private static func same(_ a: String?, _ b: String?) -> Bool {
        a.map { text in Tools.exact(text) }
            == b.map { text in Tools.exact(text) }
    }

    func held(_ url: String,
              for objective: String) -> (text: String, cut: String?)? {
        lock.lock()
        defer { lock.unlock() }
        let of = pages.filter { entry in entry.url == url }
        let found = of.first { entry in TurnMemo.same(entry.cut, objective) }
            ?? of.first { entry in entry.cut == nil }
        return found.map { entry in (entry.text, entry.cut) }
    }

    func page(for url: String, objective: String = "") -> String? {
        held(url, for: objective)?.text
    }

    func cut(for url: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return pages.last { entry in entry.url == url }?.cut
    }

    func notePage(_ url: String, _ text: String, cut: String? = nil) {
        lock.lock()
        pages.removeAll { entry in
            entry.url == url && TurnMemo.same(entry.cut, cut)
        }
        pages.append((url, text, cut))
        var total = pages.reduce(0) { sum, entry in
            sum + entry.text.utf8.count
        }
        while pages.count > TurnMemo.maxPages
            || (total > TurnMemo.maxPageBytes && pages.count > 1) {
            total -= pages[0].text.utf8.count
            pages.removeFirst()
        }
        lock.unlock()
    }

    private static func slice(_ url: String, _ offset: Int,
                              _ cut: String?) -> String {
        "\(url)#\(offset)"
            + (cut.map { text in "\n" + Tools.exact(text) } ?? "")
    }

    func sliceDelivered(_ url: String, _ offset: Int,
                        for objective: String = "") -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return slices.contains(TurnMemo.slice(url, offset, nil))
            || slices.contains(TurnMemo.slice(url, offset, objective))
    }

    func noteSlice(_ url: String, _ offset: Int, cut: String? = nil) {
        lock.lock()
        slices.insert(TurnMemo.slice(url, offset, cut))
        lock.unlock()
    }
}
