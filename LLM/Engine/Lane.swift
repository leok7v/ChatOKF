import Foundation

private func back(_ engine: any Loom, to slot: Int) throws {
    if !engine.restorable(slot) { throw EngineError.missingModel("mark") }
    engine.back(slot)
}

public final class Lane: @unchecked Sendable {
    package let engine: any Loom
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

    package init(engine: any Loom, tokenizer: any Tokenizing) {
        self.engine = engine
        self.tokenizer = tokenizer
    }

    public func context() throws -> Lane? {
        try engine.context().map { made in
            Lane(engine: made, tokenizer: tokenizer)
        }
    }

    public func close() {
        engine.requestStop()
        engine.detach()
    }

    package var fed: [Int32] {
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

    package var eos: Int32 { tokenizer.eosId }
    package var eosIds: Set<Int32> { tokenizer.eosIds }
    package var bosToken: String { tokenizer.bosToken }
    package var controlIds: Set<Int32> { tokenizer.controlIds }
    package var gpuSeconds: Double { engine.gpuSeconds }
    package var position: Int { get async { engine.pos } }
    package var stateBytes: Int { get async { engine.stateBytes } }

    package func encode(_ text: String) -> [Int32] {
        tokenizer.encode(text, addSpecial: true)
    }

    package func tokenBytes(_ id: Int32) -> [UInt8] {
        tokenizer.decodeBytes([id])
    }

    package func text(_ ids: [Int32]) -> String { tokenizer.decode(ids) }

    package func useSampler(_ s: Sampler?) async {
        drop()
        engine.sampler = s
    }
    package func requestStop() { engine.requestStop() }
    package func shouldStop() -> Bool { engine.shouldStop() }
    package func queuedCount() async -> Int { engine.queued }
    package func dropQueued() async { drop() }
    public func drainSpecTurn() -> SpecTurn? { engine.drainSpecTurn() }
    public func drainGPUSeconds() -> Double { engine.drainGPUSeconds() }
    package func useSpeculation(_ on: Bool) { engine.setSpeculation(on) }
    package func supportsSoftTokens() async -> Bool { engine.softTokens }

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

    package func reset() async {
        distrust()
        savedMark = nil
        live = []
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

    package func extend(_ list: [Int32]) async throws -> Int32 {
        distrust()
        try whole()
        let before = engine.pos
        return try fed(list, from: before, engine.extend(list))
    }

    package func extendSoft(_ list: [Int32],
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

    package func decode(_ token: Int32) async throws -> Int32 {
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

    private func remark() {
        savedMark = engine.mark()
        engine.retain(from: engine.pos)
        update { ids, marked in marked = ids.count }
    }

    package func mark() async throws {
        try whole()
        remark()
    }

    package func rewind() async throws {
        if let m = savedMark {
            try back(engine, to: m)
            torn = false
        }
        update { ids, marked in
            if let at = marked { ids = Array(ids.prefix(at)) }
        }
    }

    package func shift(keep: Int, count: Int) async -> Bool {
        distrust()
        let shifted = engine.shift(keep: keep, count: count)
        if shifted {
            let at = held().marked.flatMap { at in
                at >= keep + count ? at - count : nil
            }
            let moved = savedMark.map { m in
                at != nil && engine.shifted(m, keep: keep, count: count)
            }
            savedMark = moved == true ? savedMark : nil
            live = []
            saved = []
            declare()
            update { ids, marked in
                ids.removeSubrange(keep ..< keep + count)
                marked = moved == true ? at : nil
            }
            reseed()
        }
        return shifted
    }

    package func saveState() async throws -> any BackendState {
        try whole()
        let b = engine.mark()
        saved = Array((saved + [b]).suffix(Lane.parked))
        declare()
        return Park(slot: b, ids: held().ids)
    }

    package func loadState(_ state: any BackendState) async throws {
        if let park = state as? Park {
            try back(engine, to: park.slot)
            torn = false
            update { ids, _ in ids = park.ids }
        }
        reseed()
    }

    package func checkpoint() async throws -> any BackendState {
        let now = held()
        let b = engine.mark()
        let kept = [b] + [savedMark].compactMap { m in m }
        live = Array((live + kept).suffix(Lane.undeclared))
        declare()
        return Turn(slot: b, mark: savedMark, ids: now.ids,
                    marked: now.marked, torn: torn)
    }

    package func rollback(_ state: any BackendState) async throws {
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

    package func retreat(_ state: any BackendState) async -> [Int32] {
        let turn = state as? Turn
        let kept = Array((turn?.ids ?? []).prefix(turn?.marked ?? 0))
        if let slot = turn?.mark, engine.restorable(slot) {
            engine.back(slot)
            torn = false
            update { ids, _ in ids = kept }
            remark()
            reseed()
        } else {
            await reset()
        }
        return kept
    }

    package func hold(_ states: [any BackendState]) async {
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
        do {
            try engine.attach(dir)
        } catch {
            shut()
            forget()
            update { _, marked in marked = nil }
            throw error
        }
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

    package func attach(_ dir: URL) async throws {
        try open(dir)
        update { _, marked in marked = nil }
    }

    package func detach() async {
        shut()
        live = []
        saved = []
        update { _, marked in marked = nil }
    }

    package func park(to dir: URL, meta: Data) async throws {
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

    package func resume(from dir: URL) async throws -> Data {
        try reopen(dir)
    }

    package func prime(from cooked: URL,
                      into live: URL) async throws -> Data {
        shut()
        try? FileManager.default.removeItem(at: live)
        try Lane.clone(cooked, to: live)
        return try reopen(live)
    }

    package func precook(to cooked: URL, meta: Data) async throws {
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
