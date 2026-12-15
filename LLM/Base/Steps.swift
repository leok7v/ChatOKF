import Foundation

public enum Recovery: Sendable { case marks, marksWhenHot }

public enum Dropped: Sendable { case kept, cleared, torn }

public struct Spool {
    var queue: [Int32] = []
    var taken = 0
    var drafting = true
    var failed = false
    var headTurn = SpecTurn()
    var lookTurn = SpecTurn()
    var look = LookupState()

    public init() {}
}

public protocol Steps: Loom {
    var spool: Spool { get set }
    var span: Int { get }
    var least: Int { get }
    var room: Int { get }
    var recovery: Recovery { get }
    var fuses: Bool { get }
    func resume()
    func admit(_ rows: Int) -> Bool
    func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool
    func lay(_ ids: [Int32], at i: Int, most: Int,
             row: (Int, Int32) -> [Float]?) -> Int
    func read() -> [Float]?
    func close(_ laid: ArraySlice<Int32>, at position: Int)
    func single(_ token: Int32) -> [Float]?
    func draft(_ token: Int32) -> [Int32]
    func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]?
    func picked(_ row: Int) -> Int32
    func keep(_ rows: Int) -> Bool
    func retract(queued: Int, taken: Int) -> Dropped
    func pick(_ logits: [Float]) -> Int32
    func fail()
}

public extension Steps {
    var least: Int { 1 }
    var room: Int { .max }
    var fuses: Bool { false }
    func admit(_ rows: Int) -> Bool { true }
    func close(_ laid: ArraySlice<Int32>, at position: Int) {}
    func draft(_ token: Int32) -> [Int32] { [] }
    func pick(_ logits: [Float]) -> Int32 { sampled(logits) }
    func fail() { requestStop() }

    var refusal: EngineError? { spool.failed ? .stopped : nil }

    func extend(_ ids: [Int32]) -> Int32 {
        Feed.run(self, ids, soft: []) { _ in nil }
    }

    func extend(_ ids: [Int32], softAt: (Int32) -> [Float]?) -> Int32 {
        Feed.run(self, ids, soft: [], softAt)
    }

    func decode(_ token: Int32) -> Int32 { Draw.decode(self, token) }

    var queued: Int { max(spool.queue.count - 1, 0) }

    func dropQueued() { Draw.drop(self) }

    func seedLookup(_ ids: [Int32]) {
        Lookup.seed(&spool.look, ids, at: pos)
    }

    func setSpeculation(_ on: Bool) { spool.drafting = on }

    func drainSpecTurn() -> SpecTurn? {
        var both = spool.headTurn
        both.add(spool.lookTurn)
        spool.headTurn = SpecTurn()
        spool.lookTurn = SpecTurn()
        return both.drain()
    }
}

public enum Feed {

    public static func run<E: Steps>(_ e: E, _ ids: [Int32],
                                     soft: [SoftSpan],
                                     _ softAt: (Int32) -> [Float]?) -> Int32 {
        e.resume()
        let before = e.pos
        Diag.memory?("prefill start \(ids.count) ids at pos \(before)")
        e.spool.queue = []
        e.spool.failed = false
        let open = e.begin(ids, soft: soft)
        var asked: [[Float]?] = []
        let row = { (k: Int, id: Int32) -> [Float]? in
            while asked.count <= k { asked.append(softAt(id)) }
            return asked[k]
        }
        var width = GPUGate.shared.chunkCap(e.span)
        var i = 0
        var failed = false
        while open && i < ids.count && !e.shouldStop() && !failed {
            let placed = laid(e, ids, at: i, width: &width, row)
            failed = placed == nil
            i += placed ?? 0
        }
        Diag.memory?("prefill done at pos \(e.pos)")
        Lookup.fed(&e.spool.look, ids.prefix(max(0, e.pos - before)),
                   at: before)
        e.close(ids.prefix(max(0, e.pos - before)), at: before)
        let whole = i == ids.count && !ids.isEmpty
        let last = whole ? e.read() : nil
        if failed || (whole && last == nil) { e.requestStop() }
        return last.map { logits in e.pick(logits) } ?? 0
    }

    static func laid<E: Steps>(_ e: E, _ ids: [Int32], at i: Int,
                               width: inout Int,
                               _ row: (Int, Int32) -> [Float]?) -> Int? {
        let mark = e.mark()
        var placed = 0
        var attempt = 0
        while placed == 0 && attempt <= GPUGate.retries && !e.shouldStop() {
            if attempt > 0 {
                e.back(mark)
                GPUGate.shared.backoff(attempt - 1)
                width = max(e.least, width / 4)
            }
            placed = e.lay(ids, at: i, most: width, row: row)
            attempt += 1
        }
        let failed = attempt > 0 && placed == 0
        if failed { e.back(mark) }
        e.drop(mark)
        return failed ? nil : placed
    }
}

public enum Draw {

    public static func decode<E: Steps>(_ e: E, _ token: Int32) -> Int32 {
        var out: Int32? = nil
        var attempt = 0
        var done = false
        e.spool.failed = false
        while !done {
            let hot = e.recovery == .marksWhenHot && GPUGate.shared.hot
            let marks = e.spool.queue.isEmpty && (e.recovery == .marks || hot)
            let mark = marks ? e.mark() : nil
            out = once(e, token)
            if let mark, out == nil { e.back(mark) }
            if let mark { e.drop(mark) }
            let again = out == nil && attempt < GPUGate.retries
                && mark != nil && !e.spool.failed
            if again {
                GPUGate.shared.backoff(attempt)
                attempt += 1
            }
            done = !again
        }
        e.spool.failed = out == nil
        if out == nil { e.fail() }
        return out ?? 0
    }

    public static func drop<E: Steps>(_ e: E) {
        let left = e.retract(queued: e.spool.queue.count,
                             taken: e.spool.taken)
        if left != .kept { e.spool.queue = [] }
        if left == .torn { e.spool.failed = true }
    }

    static func once<E: Steps>(_ e: E, _ token: Int32) -> Int32? {
        var out: Int32? = 0
        if e.sampler?.logitMask != nil, !e.spool.queue.isEmpty { drop(e) }
        let queued = !e.spool.queue.isEmpty
        let open = e.admit(queued ? 0 : 1)
        if e.spool.failed {
            out = nil
        } else if queued {
            out = e.spool.queue.removeFirst()
            e.spool.taken += 1
        } else if open {
            out = fresh(e, token)
        }
        return out
    }

    static func fresh<E: Steps>(_ e: E, _ token: Int32) -> Int32? {
        let can = e.spool.drafting && e.sampler?.logitMask == nil
        let p0 = e.pos
        var drafts: [Int32] = []
        if can, let l = e.spool.look.lookup, l.longest + 1 < e.room {
            drafts = Lookup.draft(&e.spool.look, next: token, at: p0)
        }
        let looked = !drafts.isEmpty
        if can && !looked {
            let stops = e.spool.look.stops
            drafts = Array(e.draft(token).prefix { t in !stops.contains(t) })
        }
        var out: Int32? = nil
        if !drafts.isEmpty || (can && e.fuses) {
            out = cycle(e, token, drafts, looked: looked, at: p0)
        } else if let logits = e.single(token) {
            Lookup.fed(&e.spool.look, [token], at: p0)
            out = e.pick(logits)
        }
        return out
    }

    static func cycle<E: Steps>(_ e: E, _ token: Int32, _ given: [Int32],
                                looked: Bool, at p0: Int) -> Int32? {
        var out: Int32? = nil
        if let drafts = e.verify(token, given) {
            let (accepted, bonus) = Drafts.scan(drafts) { k in e.picked(k) }
            if e.keep(accepted + 1) {
                Lookup.fed(&e.spool.look,
                           ([token] + drafts).prefix(accepted + 1), at: p0)
                count(e, drafts.count, accepted, looked: looked)
                e.spool.queue = Array(drafts.prefix(accepted)) + [bonus]
                e.spool.taken = 1
                out = e.spool.queue.removeFirst()
            } else {
                e.spool.failed = true
            }
        }
        return out
    }

    private static func count<E: Steps>(_ e: E, _ drafted: Int,
                                        _ accepted: Int, looked: Bool) {
        if looked {
            e.spool.look.lookup?.accepted(accepted, of: drafted)
            e.spool.lookTurn.add(drafted: drafted, accepted: accepted)
        } else {
            e.spool.headTurn.add(drafted: drafted, accepted: accepted)
        }
    }
}
