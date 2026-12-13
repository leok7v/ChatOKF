import Chat
import Foundation
import LLM

@MainActor @Observable final class Downloads {

    struct Item: Equatable {
        var done: Int64 = 0
        var total: Int64
        var base: Int64 = -1
        var began = Date()
    }

    private(set) var items: [String: Item] = [:]
    private(set) var failures: [String: String] = [:]
    @ObservationIgnored private var tasks: [String: Task<Void, Never>] = [:]
    @ObservationIgnored private let defaults: UserDefaults

    static let key = "downloads.running"

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    var stored: [String] {
        defaults.stringArray(forKey: Downloads.key) ?? []
    }

    func store(_ name: String, running: Bool) {
        let rest = stored.filter { other in other != name }
        defaults.set(running ? rest + [name] : rest, forKey: Downloads.key)
    }

    var active: Bool { !items.isEmpty }

    var fraction: Double {
        let done = items.values.reduce(Int64(0)) { sum, item in
            sum + item.done
        }
        let total = items.values.reduce(Int64(0)) { sum, item in
            sum + item.total
        }
        return total > 0 ? Double(done) / Double(total) : 0
    }

    func running(_ name: String) -> Bool { items[name] != nil }

    func fraction(_ name: String) -> Double {
        items[name].map { item in
            item.total > 0 ? Double(item.done) / Double(item.total) : 0
        } ?? 0
    }

    func counter(_ name: String) -> String {
        items[name].map { item in
            Words.say("%@ of %@ GB",
                      String(format: "%.1f",
                             Double(item.done) / 1_000_000_000),
                      String(format: "%.1f",
                             Double(item.total) / 1_000_000_000))
        } ?? ""
    }

    func timeLeft(_ name: String) -> String? {
        var out: String? = nil
        if let item = items[name], item.base >= 0 {
            let had = item.base
            let span = item.total - had
            let fresh = item.done - had
            let share = span > 0 ? Double(fresh) / Double(span) : 0
            if share > 0.02 {
                let elapsed = Date().timeIntervalSince(item.began)
                out = Downloads.left(elapsed * (1 - share) / share)
            }
        }
        return out
    }

    static func left(_ seconds: Double) -> String {
        let s = max(1, Int(seconds.rounded()))
        let m = Int((Double(s) / 60).rounded())
        return s < 60 ? Words.say("about %lld seconds left", s)
            : m == 1 ? Words.say("about 1 minute left")
            : Words.say("about %lld minutes left", m)
    }

    typealias Fetch = @Sendable (
        @escaping @Sendable (HubFetch.Status) -> Void) async -> String?

    func start(_ name: String, with session: Session,
               onEnd: @escaping @MainActor (String, String?, Bool) -> Void) {
        if let src = ModelCatalog.source(name) {
            begin(name, total: src.bytes, fetch: { report in
                await session.fetch(name: name, onProgress: report)
            }, discard: {
                await HubFetch.discard(
                    partials: Bundle.modelStore()
                        .appendingPathComponent(name),
                    background: isOS)
            }, onEnd: onEnd)
        }
    }

    func begin(_ name: String, total: Int64, fetch: @escaping Fetch,
               discard: @escaping @Sendable () async -> Void,
               onEnd: @escaping @MainActor (String, String?, Bool) -> Void) {
        if items[name] == nil {
            failures[name] = nil
            items[name] = Item(total: total)
            store(name, running: true)
            let pace = Paced(milliseconds: 200)
            tasks[name] = Task { @MainActor in
                let failure = await fetch { s in
                    if pace.due(final: s.done >= s.total) {
                        Task { @MainActor in self.observe(name, s) }
                    }
                }
                let cancelled = Task.isCancelled
                if cancelled { await Task { await discard() }.value }
                self.items[name] = nil
                self.tasks[name] = nil
                self.store(name, running: false)
                if !cancelled {
                    self.failures[name] = failure.map { f in Words.say(f) }
                }
                onEnd(name, failure, cancelled)
            }
        }
    }

    func restartClock() {
        let now = Date()
        items = items.mapValues { item in
            var fresh = item
            fresh.base = item.done
            fresh.began = now
            return fresh
        }
    }

    func cancel(_ name: String) {
        store(name, running: false)
        tasks[name]?.cancel()
    }

    func forget(_ name: String) {
        failures[name] = nil
    }

    private func observe(_ name: String, _ s: HubFetch.Status) {
        if var item = items[name] {
            if item.base < 0 { item.base = s.done }
            item.done = s.done
            item.total = max(item.total, s.total)
            items[name] = item
        }
    }

}
