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
        let stopped = await staged {
            await stops { try await lane.decode(next) }
        }
        #expect(stopped, "a faulted decode did not throw")
        #expect(engine.pos == ids.count, "a faulted decode moved the engine")
        #expect(lane.fed.count == ids.count,
                "the lane kept the token of a failed decode")
        #expect(await stops { try await lane.extend([next]) },
                "the lane fed the state of a faulted decode")
        #expect(engine.pos == ids.count, "a refused feed laid a token")
        if again {
            #expect(engine.decode(next) == want,
                    "the decode after a fault differs")
            #expect(engine.pos == ids.count + 1)
        }
    }

    static func stops(_ run: () async throws -> Int32) async -> Bool {
        var cause: (any Error)? = nil
        do {
            _ = try await run()
        } catch {
            cause = error
        }
        return if case .stopped? = cause as? EngineError { true }
            else { false }
    }

    static func kept<E: Steps>(_ e: E, _ ids: [Int32]) async {
        e.setSpeculation(false)
        e.reset()
        let next = e.extend(ids)
        let slot = e.mark()
        let want = e.decode(next)
        e.back(slot)
        #expect(e.verify(next, [7, 8, 9]) != nil)
        let whole = await staged { e.keep(2) }
        #expect(!whole, "a faulted keep was not reported")
        #expect(e.pos == ids.count, "a faulted keep moved the position")
        e.back(slot)
        #expect(e.decode(next) == want, "the token after a keep differs")
        e.back(slot)
        #expect(e.verify(next, [7, 8, 9]) != nil)
        #expect(e.keep(2))
        let left = await staged { e.retract(queued: 1, taken: 1) }
        #expect(left == .torn, "a faulted drop was not reported")
        #expect(e.pos == ids.count + 1)
    }

    static func softFeed<E: Steps>(_ e: E, _ ids: [Int32], _ span: SoftSpan,
                                   shift: () -> Int) async {
        e.reset()
        let none = await staged { e.extend(ids, soft: [span]) }
        #expect(none == 0 && e.pos == 0)
        #expect(shift() == 0, "a faulted picture feed left its rope shift")
        e.reset()
        e.resume()
        #expect(e.begin(ids, soft: [span]))
        #expect(e.lay(ids, at: 0, most: 3) { _, _ in nil } == 3)
        e.close(ids.prefix(3), at: 0)
        #expect(shift() == 0, "3 text tokens moved the rope by \(shift())")
    }
}
