import Foundation

package struct Slots<Kept> {
    private var kept: [Int: (value: Kept, at: Int)] = [:]
    private var next = 0

    package init() {}

    package mutating func put(_ value: Kept, at position: Int = 0) -> Int {
        next += 1
        kept[next] = (value, position)
        return next
    }

    package func get(_ slot: Int) -> Kept? { kept[slot]?.value }

    package mutating func keep(_ slots: [Int]) {
        kept = kept.filter { slot, _ in slots.contains(slot) }
    }

    package mutating func drop(_ slot: Int) { kept[slot] = nil }

    package func values(_ slots: [Int]) -> [Kept] {
        slots.compactMap { slot in kept[slot]?.value }
    }

    package mutating func cut(to position: Int) {
        kept = kept.filter { _, held in held.at <= position }
    }

    package mutating func shift(keep: Int, count: Int,
                               _ moved: (Kept) -> Kept?) {
        for (slot, held) in kept {
            let next = held.at >= keep + count ? moved(held.value) : nil
            kept[slot] = next.map { value in (value, held.at - count) }
        }
    }
}

package protocol Loom: AnyObject {
    var pos: Int { get }
    var sampler: Sampler? { get set }
    var queued: Int { get }
    func reset()
    func extend(_ ids: [Int32]) -> Int32
    func extend(_ ids: [Int32], softAt: (Int32) -> [Float]?) -> Int32
    func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32
    var softTokens: Bool { get }
    var refusal: EngineError? { get }
    func decode(_ token: Int32) -> Int32
    func dropQueued()
    func seedLookup(_ ids: [Int32])
    func requestStop()
    func shouldStop() -> Bool
    func drainSpecTurn() -> SpecTurn?
    func drainGPUSeconds() -> Double
    var gpuSeconds: Double { get }
    func setSpeculation(_ on: Bool)
    func mark() -> Int
    func back(_ slot: Int)
    func retain(from position: Int)
    func hold(_ slots: [Int])
    func restorable(_ slot: Int) -> Bool
    func drop(_ slot: Int)
    func shift(keep: Int, count: Int) -> Bool
    func shifted(_ slot: Int, keep: Int, count: Int) -> Bool
    func attach(_ dir: URL) throws
    func flush(_ dir: URL) throws
    func export(_ dir: URL) throws
    func detach()
    var stateBytes: Int { get }
    func context() throws -> (any Loom)?
}

package extension Loom {
    func extend(_ ids: [Int32], softAt: (Int32) -> [Float]?) -> Int32 {
        precondition(softTokens, "this engine lays no soft rows")
        return extend(ids)
    }
    func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32 {
        let feed = SoftFeed(soft)
        return extend(ids, softAt: { id in feed.row(id) })
    }
    var softTokens: Bool { false }
    var refusal: EngineError? { nil }

    func sampled(_ logits: [Float]) -> Int32 {
        var out: Int32
        if sampler != nil {
            var work = logits
            out = sampler!.sample(&work)
            sampler!.accept(out)
        } else {
            out = Int32(Vectors.argmax(logits))
        }
        return out
    }
    var queued: Int { 0 }
    func dropQueued() {}
    func seedLookup(_ ids: [Int32]) {}
    func retain(from position: Int) {}
    func hold(_ slots: [Int]) {}
    func restorable(_ slot: Int) -> Bool { true }
    func drop(_ slot: Int) {}
    func shift(keep: Int, count: Int) -> Bool { false }
    func shifted(_ slot: Int, keep: Int, count: Int) -> Bool { false }
    func requestStop() {}
    func shouldStop() -> Bool { false }
    func drainSpecTurn() -> SpecTurn? { nil }
    func drainGPUSeconds() -> Double { 0 }
    var gpuSeconds: Double { 0 }
    func setSpeculation(_ on: Bool) {}
    func attach(_ dir: URL) throws { throw EngineError.missingModel("state") }
    func flush(_ dir: URL) throws {}
    func export(_ dir: URL) throws {}
    func detach() {}
    var stateBytes: Int { 0 }
    func context() throws -> (any Loom)? { nil }
}

package protocol Tokenizing: Sendable {
    var eosId: Int32 { get }
    var eosIds: Set<Int32> { get }
    var bosToken: String { get }
    var vocabCount: Int { get }
    var controlIds: Set<Int32> { get }
    func encode(_ text: String, addSpecial: Bool) -> [Int32]
    func decodeBytes(_ ids: [Int32]) -> [UInt8]
    func decode(_ ids: [Int32]) -> String
}

package extension Tokenizing {
    var controlIds: Set<Int32> { [] }
}
