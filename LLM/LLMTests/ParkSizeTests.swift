import Foundation
import Testing
@testable import LLM

private final class HeldState: Loom, Tokenizing, @unchecked Sendable {
    let eosId: Int32 = -1
    var eosIds: Set<Int32> { [eosId] }
    var bosToken: String { "" }
    var vocabCount: Int { 1 }
    let stateBytes: Int
    let pos = 0
    var sampler: Sampler?

    init(held: Int) { stateBytes = held }

    func encode(_ text: String, addSpecial: Bool) -> [Int32] {
        text.utf8.map { byte in Int32(byte) }
    }

    func decodeBytes(_ ids: [Int32]) -> [UInt8] { [] }
    func decode(_ ids: [Int32]) -> String { "" }
    func reset() {}
    func extend(_ ids: [Int32]) -> Int32 { eosId }
    func decode(_ token: Int32) -> Int32 { eosId }

    func mark() -> Int { 0 }
    func back(_ slot: Int) {}
}

struct ParkSizeTests {

    @Test
    func aStateHeldOnlyInMemoryCountsInTheParkSize() async {
        let held = 7 << 30
        let session = ChatSession(backend: HeldState(held: held),
                                  template: "", system: "", vocabSize: 1)
        #expect(await session.allocatedLive() == held)
    }

    @Test
    func aBackendWithNoStateParksAsNothing() async {
        let session = ChatSession(backend: HeldState(held: 0),
                                  template: "", system: "", vocabSize: 1)
        #expect(await session.allocatedLive() == 0)
    }
}
