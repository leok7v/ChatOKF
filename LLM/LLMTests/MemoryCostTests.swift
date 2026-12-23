import Foundation
import Testing
@testable import LLM

@Suite(.serialized)
struct MemoryCostTests {

    static let models = ["Ternary-Bonsai-2-4B", "gemma-4-E4B",
                         "Inkling-2-Mini", "Qwen4-35B-A3B"]
        .compactMap { name in TestWeights.find(name) }
        + [museGgufPath].compactMap { path in path }

    static let ids = DraftHeadBitsTests.ids(0, count: 1500)

    private static func keys(_ engine: any Loom) -> MemoryCost {
        switch engine {
        case let e as QwenMetalEngine: PagedStore.cost(e.stores)
        case let e as Qwen4MetalEngine: PagedStore.cost(e.stores)
        case let e as Gemma4MetalEngine: PagedStore.cost(e.stores)
        case let e as MuseMetalEngine: PagedStore.cost(e.stores)
        case let e as InklingMetal: InklingMetal.cost(e.cfg, half: e.half)
        default: MemoryCost(row: 0, fixed: 0)
        }
    }

    @Test(arguments: MemoryCostTests.models)
    func theCostOfAModelIsOverTheMemoryThatItTakes(path: String)
        async throws {
        let name = URL(fileURLWithPath: path).lastPathComponent
        let before = Machine.footprint
        let mind = try Family.load(path)
        let lane = mind.backend
        var taken: [Int] = []
        for from in stride(from: 0, to: MemoryCostTests.ids.count, by: 500) {
            _ = try await lane.extend(
                Array(MemoryCostTests.ids[from ..< from + 500]))
            _ = try await lane.checkpoint()
            _ = try await lane.decode(MemoryCostTests.ids[from])
            taken.append(Machine.footprint - before)
        }
        let cost = mind.cost, most = taken.max() ?? 0
        let room = cost.bound(lane.engine.pos) - cost.weights
        let old = MemoryCostTests.keys(lane.engine)
        print("MEMORY-COST \(name): \(old.row) bytes a token and "
            + "\(old.fixed >> 20) MB before, \(cost.row) and "
            + "\(cost.fixed >> 20) MB now, weights \(cost.weights >> 20) MB, "
            + "\(most >> 20) MB taken of \(room >> 20) MB at "
            + "\(lane.engine.pos) tokens")
        #expect(most <= room, "\(name) took \(most) bytes of \(room)")
        #expect(cost.row >= old.row && cost.fixed >= old.fixed)
        #expect(cost.weights > 0)
    }

    @Test(.gpu) func aCostIsTheSumOfItsParts() throws {
        struct Planted: Costed {
            let ctx: MetalContext
            let costParts = CostParts(keys: MemoryCost(row: 3, fixed: 100),
                                      later: MemoryCost(row: 2, fixed: 10),
                                      mark: 7)
        }
        let ctx = try MetalKVPoolTests.context()
        let start = ctx.made.bytes
        _ = ctx.makeF32(25)
        _ = ctx.makeU32(5)
        _ = ctx.makeF32([1, 2])
        #expect(ctx.made.bytes - start == 128)
        let cost = MemoryCost.of(Planted(ctx: ctx), weights: 1000)
        #expect(cost.row == 5)
        #expect(cost.fixed == 110 + MemoryCost.marks * 7 + ctx.made.bytes
                + MemoryCost.overhead)
        #expect(cost.bound(4) == 1000 + cost.fixed + 20)
    }
}
