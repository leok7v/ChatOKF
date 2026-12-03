import Foundation

public final class NgramLookup {
    public let match: Int
    public let longest: Int
    public let shortest: Int
    private var table: [Int32]
    private var used = 0
    private var added = 0
    private var low = 0
    private var resting = 0
    public private(set) var current: Int

    static let empty: Int32 = -1

    public init(match: Int = 24, longest: Int = 32, shortest: Int = 16,
                slots: Int = 4 * 1024 * 1024) {
        self.match = match
        self.longest = longest
        self.shortest = min(shortest, longest)
        current = longest
        table = [Int32](repeating: NgramLookup.empty, count: slots)
    }

    static let rest = 256

    public func reset() {
        table = [Int32](repeating: NgramLookup.empty, count: table.count)
        used = 0
        added = 0
        low = 0
        resting = 0
        current = longest
    }

    public func rebase(keeping count: Int) {
        added = min(added, max(0, count - match))
    }

    private func slot(_ window: ArraySlice<Int32>) -> Int {
        var h: UInt64 = 0
        for t in window {
            h = h &* 6364136223846793005 &+ UInt64(UInt32(bitPattern: t))
        }
        return Int(h % UInt64(table.count))
    }

    public func learn(_ history: [Int32]) {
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

    public func draft(_ history: [Int32], next token: Int32) -> [Int32] {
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

    public func accepted(_ count: Int, of drafted: Int) {
        if drafted > 0 {
            current = count >= drafted
                ? min(longest, current * 2) : max(8, current / 2)
            low = count * 4 < drafted ? low + 1 : 0
            if low >= 5 {
                resting = NgramLookup.rest
                low = 0
            }
        }
    }
}
