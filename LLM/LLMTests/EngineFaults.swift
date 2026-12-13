import Foundation
import Testing
@testable import LLM

enum EngineFaults {

    static func staged<T>(_ body: () async throws -> T) async rethrows -> T {
        GPUGate.shared.simulate(thermal: nil, faultRate: 1)
        defer { GPUGate.shared.simulate(thermal: nil, faultRate: 0) }
        return try await body()
    }

    static func sums(_ states: [[Int: [Float]]]) -> [[Int: Float]] {
        states.map { state in
            state.mapValues { values in values.reduce(0, +) }
        }
    }

    static func feed<E: Steps, S: Equatable>(_ e: E, _ ids: [Int32],
                                             cut: Int,
                                             state: () -> S) async {
        let head = Array(ids[..<cut]), rest = Array(ids[cut...])
        e.reset()
        _ = e.extend(head)
        let want = e.extend(rest)
        e.reset()
        _ = e.extend(head)
        let before = state()
        let none = await staged { e.extend(rest) }
        #expect(none == 0)
        #expect(e.pos == cut, "a faulted lay moved the position")
        #expect(state() == before, "a faulted lay left its writes")
        #expect(e.shouldStop(), "a faulted lay did not stop")
        #expect(e.extend(rest) == want, "the lay after a fault differs")
        #expect(e.pos == ids.count)
    }

    static func decode(_ lane: Lane, _ ids: [Int32],
                       again: Bool) async throws {
        let engine = lane.engine
        lane.useSpeculation(false)
        let next = try await lane.extend(ids)
        let slot = engine.mark()
        let want = engine.decode(next)
        engine.back(slot)
        engine.drop(slot)
        var stopped = false
        do {
            _ = try await staged { try await lane.decode(next) }
        } catch EngineError.stopped {
            stopped = true
        }
        #expect(stopped, "a faulted decode did not throw")
        #expect(engine.pos == ids.count, "a faulted decode moved the engine")
        #expect(lane.fed.count == ids.count,
                "the lane kept the token of a failed decode")
        if again {
            #expect(try await lane.decode(next) == want,
                    "the decode after a fault differs")
            #expect(engine.pos == ids.count + 1)
        }
    }
}
