import Foundation

private func back(_ engine: any Loom, to slot: Int) throws {
    if !engine.restorable(slot) { throw EngineError.missingModel("mark") }
    engine.back(slot)
}

public final class Lane: @unchecked Sendable {
    public let engine: any Loom
    private let tokenizer: any Tokenizing
    private let lock = NSLock()
    private var ids: [Int32] = []
    private var marked: Int?
    private var savedMark: Int?
    private var live: [Int] = []
    private var saved: [Int] = []
    private var attachedDir: URL?
    private var trusted: URL?
    private(set) var torn = false
    static let undeclared = 8
    static let parked = 4
    static let unknown = Int32.min

    struct Park: BackendState {
        let slot: Int
        let ids: [Int32]
    }

    struct Turn: BackendState {
        let slot: Int
        let mark: Int?
        let ids: [Int32]
        let marked: Int?
        let torn: Bool
    }

    public init(engine: any Loom, tokenizer: any Tokenizing) {
        self.engine = engine
        self.tokenizer = tokenizer
    }

    var fed: [Int32] {
        lock.lock()
        defer { lock.unlock() }
        return ids
    }

    private func update(_ change: (inout [Int32], inout Int?) -> Void) {
        lock.lock()
        change(&ids, &marked)
        lock.unlock()
    }

    private func held() -> (ids: [Int32], marked: Int?) {
        lock.lock()
        defer { lock.unlock() }
        return (ids, marked)
    }

    func adopt(_ list: [Int32]) {
        update { ids, _ in ids = list }
    }

    private func reseed() {
        engine.seedLookup(held().ids)
    }

    func seed() async { reseed() }

    var markedAt: Int? { held().marked }

    func settle(_ stop: Int32?) async {
        let extra = engine.pos - held().ids.count
        let ran: [Int32] = extra == 1 ? [stop ?? Lane.unknown]
            : Array(repeating: Lane.unknown, count: max(0, extra))
        update { ids, _ in ids += ran }
    }

    public var eos: Int32 { tokenizer.eosId }
    public var eosIds: Set<Int32> { tokenizer.eosIds }
    public var bosToken: String { tokenizer.bosToken }
    public var controlIds: Set<Int32> { tokenizer.controlIds }
    public var gpuSeconds: Double { engine.gpuSeconds }
    public var position: Int { get async { engine.pos } }
    public var stateBytes: Int { get async { engine.stateBytes } }

    public func encode(_ text: String) -> [Int32] {
        tokenizer.encode(text, addSpecial: true)
    }

    public func tokenBytes(_ id: Int32) -> [UInt8] {
        tokenizer.decodeBytes([id])
    }

    public func text(_ ids: [Int32]) -> String { tokenizer.decode(ids) }

    public func useSampler(_ s: Sampler?) async {
        drop()
        engine.sampler = s
    }
    public func requestStop() { engine.requestStop() }
    public func shouldStop() -> Bool { engine.shouldStop() }
    public func queuedCount() async -> Int { engine.queued }
    public func dropQueued() async { drop() }
    public func drainSpecTurn() -> SpecTurn? { engine.drainSpecTurn() }
    public func drainGPUSeconds() -> Double { engine.drainGPUSeconds() }
    public func useSpeculation(_ on: Bool) { engine.setSpeculation(on) }
    public func supportsSoftTokens() async -> Bool { engine.softTokens }

    private func drop() {
        let clean = engine.refusal == nil
        engine.dropQueued()
        if clean, engine.refusal != nil { torn = true }
    }

    private func whole() throws {
        if torn {
            engine.requestStop()
            throw EngineError.stopped
        }
    }

    private func forget() {
        savedMark = nil
        live = []
        saved = []
    }

    private func declare() {
        engine.hold(live + saved + [savedMark].compactMap { m in m })
    }

    private static func meta(_ dir: URL) -> URL {
        dir.appendingPathComponent("meta.json")
    }

    private func distrust() {
        if let meta = trusted {
            if unlink(meta.path) != 0 && errno != ENOENT {
                Diag.shared.report("[park] a stale state stays, errno "
                                   + "\(errno): \(meta.path)")
            }
            trusted = nil
        }
    }

    public func reset() async {
        distrust()
        forget()
        engine.reset()
        torn = false
        update { ids, marked in
            ids = []
            marked = nil
        }
    }

    private func fed(_ list: [Int32], from before: Int,
                     _ out: Int32) throws -> Int32 {
        var failure: EngineError? = engine.refusal
        if failure == nil, engine.shouldStop() { failure = .stopped }
        let count = failure == nil ? list.count
            : min(list.count, max(0, engine.pos - before))
        let kept = Array(list.prefix(count))
        update { ids, _ in ids += kept }
        reseed()
        if let failure { throw failure }
        return out
    }

    public func extend(_ list: [Int32]) async throws -> Int32 {
        distrust()
        try whole()
        let before = engine.pos
        return try fed(list, from: before, engine.extend(list))
    }

    public func extendSoft(_ list: [Int32],
                           spans: [SoftSpan]) async throws -> Int32 {
        distrust()
        try whole()
        let before = engine.pos
        if !engine.softTokens {
            reseed()
            throw EngineError.missingModel("soft tokens")
        }
        return try fed(list, from: before, engine.extend(list, soft: spans))
    }

    public func decode(_ token: Int32) async throws -> Int32 {
        distrust()
        try whole()
        let out = engine.decode(token)
        if let refusal = engine.refusal {
            if case .stopped = refusal { torn = true }
            throw refusal
        }
        update { ids, _ in ids.append(token) }
        return out
    }

    public func mark() async throws {
        try whole()
        savedMark = engine.mark()
        engine.retain(from: engine.pos)
        update { ids, marked in marked = ids.count }
    }

    public func rewind() async throws {
        if let m = savedMark {
            try back(engine, to: m)
            torn = false
        }
        update { ids, marked in
            if let at = marked { ids = Array(ids.prefix(at)) }
        }
    }

    public func shift(keep: Int, count: Int) async -> Bool {
        distrust()
        let shifted = engine.shift(keep: keep, count: count)
        if shifted {
            savedMark = savedMark.flatMap { m in
                engine.shifted(m, keep: keep, count: count) ? m : nil
            }
            update { ids, marked in
                ids.removeSubrange(keep ..< keep + count)
                marked = marked.flatMap { at in
                    at >= keep + count ? at - count : nil
                }
            }
            reseed()
        }
        return shifted
    }

    public func saveState() async throws -> any BackendState {
        try whole()
        let b = engine.mark()
        saved = Array((saved + [b]).suffix(Lane.parked))
        declare()
        return Park(slot: b, ids: held().ids)
    }

    public func loadState(_ state: any BackendState) async throws {
        if let park = state as? Park {
            try back(engine, to: park.slot)
            torn = false
            update { ids, _ in ids = park.ids }
        }
        reseed()
    }

    public func checkpoint() async throws -> any BackendState {
        let now = held()
        let b = engine.mark()
        let kept = [b] + [savedMark].compactMap { m in m }
        live = Array((live + kept).suffix(Lane.undeclared))
        declare()
        return Turn(slot: b, mark: savedMark, ids: now.ids,
                    marked: now.marked, torn: torn)
    }

    public func rollback(_ state: any BackendState) async throws {
        if let turn = state as? Turn {
            try back(engine, to: turn.slot)
            savedMark = turn.mark
            torn = turn.torn
            update { ids, marked in
                ids = turn.ids
                marked = turn.marked
            }
        }
        reseed()
    }

    public func hold(_ states: [any BackendState]) async {
        live = states.flatMap { s in
            Lane.slots(of: s)
        }
        declare()
    }

    private static func slots(of state: any BackendState) -> [Int] {
        var out: [Int] = []
        if let turn = state as? Turn {
            out = [turn.slot] + [turn.mark].compactMap { m in m }
        } else if let park = state as? Park {
            out = [park.slot]
        }
        return out
    }

    private func open(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        trusted = nil
        try engine.attach(dir)
        torn = false
        attachedDir = dir
        trusted = Lane.meta(dir)
        forget()
    }

    private func shut() {
        engine.detach()
        torn = false
        attachedDir = nil
        trusted = nil
        savedMark = nil
    }

    public func attach(_ dir: URL) async throws {
        try open(dir)
        update { _, marked in marked = nil }
    }

    public func detach() async {
        shut()
        live = []
        saved = []
        update { _, marked in marked = nil }
    }

    public func park(to dir: URL, meta: Data) async throws {
        if let from = attachedDir {
            try engine.flush(from)
            try meta.write(to: Lane.meta(from), options: .atomic)
            shut()
            if from.standardizedFileURL != dir.standardizedFileURL {
                try? FileManager.default.removeItem(at: dir)
                try FileManager.default.moveItem(at: from, to: dir)
            }
        }
        update { _, marked in marked = nil }
    }

    private func reopen(_ dir: URL) throws -> Data {
        let meta = try Data(contentsOf: Lane.meta(dir))
        try open(dir)
        update { _, marked in marked = nil }
        return meta
    }

    public func resume(from dir: URL) async throws -> Data {
        try reopen(dir)
    }

    public func prime(from cooked: URL,
                      into live: URL) async throws -> Data {
        shut()
        try? FileManager.default.removeItem(at: live)
        try Lane.clone(cooked, to: live)
        return try reopen(live)
    }

    public func precook(to cooked: URL, meta: Data) async throws {
        if attachedDir != nil {
            let fm = FileManager.default
            let cooking = cooked.appendingPathExtension("cooking")
            try? fm.removeItem(at: cooking)
            try engine.export(cooking)
            try meta.write(to: Lane.meta(cooking), options: .atomic)
            try? fm.removeItem(at: cooked)
            try fm.moveItem(at: cooking, to: cooked)
        }
    }

    static func clone(_ from: URL, to: URL) throws {
        try FileManager.default.createDirectory(
            at: to.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        if clonefile(from.path, to.path, 0) != 0 {
            try FileManager.default.copyItem(at: from, to: to)
        }
    }
}
