import Foundation
import Testing
@testable import LLM

private final class HeldState: AgentBackend, @unchecked Sendable {
    let eos: Int32 = -1
    let held: Int

    init(held: Int) { self.held = held }

    func encode(_ text: String) -> [Int32] {
        text.utf8.map { byte in Int32(byte) }
    }

    func tokenBytes(_ id: Int32) -> [UInt8] { [] }
    func text(_ ids: [Int32]) -> String { "" }
    var position: Int { get async { 0 } }
    var stateBytes: Int { get async { held } }
    func reset() async {}
    func useSampler(_ s: Sampler?) async {}
    func extend(_ ids: [Int32]) async throws -> Int32 { eos }
    func mark() async throws {}
    func rewind() async throws {}
    func decode(_ token: Int32) async throws -> Int32 { eos }

    struct State: BackendState {}
    func saveState() async throws -> any BackendState { State() }
    func loadState(_ state: any BackendState) async throws {}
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
