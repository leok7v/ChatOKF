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

    func start(_ name: String, with session: Session,
               onEnd: @escaping @MainActor (String, String?, Bool) -> Void) {
        if items[name] == nil, let src = ModelCatalog.source(name) {
            failures[name] = nil
            items[name] = Item(total: src.bytes)
            let pace = Paced(milliseconds: 200)
            tasks[name] = Task { @MainActor in
                let failure = await session.fetch(name: name) { s in
                    if pace.due(final: s.done >= s.total) {
                        Task { @MainActor in self.observe(name, s) }
                    }
                }
                let cancelled = Task.isCancelled
                self.items[name] = nil
                self.tasks[name] = nil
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
