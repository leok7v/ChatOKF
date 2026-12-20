import Foundation

package final class NgramLookup {
    package let match: Int
    package let longest: Int
    package let shortest: Int
    private var table: [Int32]
    private var used = 0
    private var added = 0
    private var low = 0
    private var resting = 0
    package private(set) var current: Int

    static let empty: Int32 = -1

    package init(match: Int = 24, longest: Int = 32, shortest: Int = 16,
                slots: Int = 4 * 1024 * 1024) {
        self.match = match
        self.longest = longest
        self.shortest = min(shortest, longest)
        current = longest
        table = [Int32](repeating: NgramLookup.empty, count: slots)
    }

    static let rest = 256

    private var narrowest: Int { max(1, min(8, longest / 2)) }

    package func reset() {
        table = [Int32](repeating: NgramLookup.empty, count: table.count)
        used = 0
        added = 0
        low = 0
        resting = 0
        current = longest
    }

    package func rebase(keeping count: Int) {
        added = min(added, max(0, count - match))
    }

    private func slot(_ window: ArraySlice<Int32>) -> Int {
        var h: UInt64 = 0
        for t in window {
            h = h &* 6364136223846793005 &+ UInt64(UInt32(bitPattern: t))
        }
        return Int(h % UInt64(table.count))
    }

    package func learn(_ history: [Int32]) {
        let n = match
        if history.count < added { added = 0 }
        if history.count > n && history.count - n > added {
            var i = added
            while i + n < history.count {
                let at = slot(history[i ..< i + n])
                if table[at] == NgramLookup.empty { used += 1 }
                table[at] = history[i + n]
                i += 1
            }
            added = history.count - n
        }
        if used * 4 > table.count { reset() }
    }

    package func draft(_ history: [Int32], next token: Int32) -> [Int32] {
        var out: [Int32] = []
        if resting > 0 {
            resting -= 1
        } else if history.count + 1 >= match {
            var window = Array(history.suffix(match - 1)) + [token]
            var going = true
            while going && out.count < longest {
                let found = table[slot(window[...])]
                going = found != NgramLookup.empty
                if going {
                    out.append(found)
                    window.removeFirst()
                    window.append(found)
                }
            }
        }
        return out.count >= shortest ? Array(out.prefix(current)) : []
    }

    package func accepted(_ count: Int, of drafted: Int) {
        if drafted > 0 {
            current = count >= drafted
                ? min(longest, current * 2) : max(narrowest, current / 2)
            low = count * 4 < drafted ? low + 1 : 0
            if low >= 5 {
                resting = NgramLookup.rest
                low = 0
            }
        }
    }
}

struct LookupState {
    var lookup: NgramLookup?
    var stops: Set<Int32> = []
    var history: [Int32] = []
    var base = 0

    var end: Int { base + history.count }
}

enum Lookup {

    static func load(_ s: inout LookupState, _ l: NgramLookup,
                     stops: Set<Int32>, at pos: Int) {
        s.lookup = l
        s.stops = stops
        clear(&s, at: pos)
    }

    static func clear(_ s: inout LookupState, at pos: Int) {
        s.history.removeAll()
        s.base = pos
        s.lookup?.reset()
    }

    static func seed(_ s: inout LookupState, _ ids: [Int32], at pos: Int) {
        let held = ids.prefix(pos)
        if s.lookup != nil, s.end != pos || s.base > pos - held.count {
            s.lookup?.reset()
            s.history = Array(held)
            s.base = pos - held.count
        }
    }

    static func fed<S: Sequence>(_ s: inout LookupState, _ tokens: S,
                                 at pos: Int) where S.Element == Int32 {
        if s.lookup != nil {
            if s.end != pos { clear(&s, at: pos) }
            s.history.append(contentsOf: tokens)
        }
    }

    static func rewind(_ s: inout LookupState, to pos: Int) {
        if pos < s.base || pos > s.end {
            clear(&s, at: pos)
        } else {
            s.history.removeLast(s.end - pos)
            s.lookup?.rebase(keeping: s.history.count)
        }
    }

    static func draft(_ s: inout LookupState, next token: Int32,
                      at pos: Int) -> [Int32] {
        var out: [Int32] = []
        if let l = s.lookup, s.end == pos {
            l.learn(s.history)
            let whole = l.draft(s.history, next: token)
            let cut = whole.prefix { t in !s.stops.contains(t) }
            out = cut.count == whole.count || cut.count >= l.shortest
                ? Array(cut) : []
        }
        return out
    }
}
