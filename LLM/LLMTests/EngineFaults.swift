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

    static func stale(_ engine: any Loom, _ ids: [Int32]) async throws {
        let lane = Lane(engine: engine, tokenizer: Tape(scripts: [],
                                                        vocab: [:]))
        let half = ids.count / 2
        await lane.reset()
        _ = try await lane.extend(Array(ids[..<half]))
        try await lane.mark()
        _ = try await lane.extend(Array(ids[half...]))
        let turn = try await lane.checkpoint()
        try await lane.rewind()
        _ = try await lane.extend(Array(ids.reversed()))
        let refused = await refuses { try await lane.rollback(turn) }
        #expect(refused, "a bookmark over rows of another branch came back")
        let kept = await lane.retreat(turn)
        #expect(kept == Array(ids[..<half]) && engine.pos == half,
                "the reply mark below the cut did not come back")
    }

    static func refuses(_ run: () async throws -> Void) async -> Bool {
        var cause: (any Error)? = nil
        do {
            try await run()
        } catch {
            cause = error
        }
        return cause != nil
    }

    static func shifted(_ lane: Lane, _ ids: [Int32]) async throws {
        let engine = lane.engine
        let left = ids.count - 4
        await lane.reset()
        _ = try await lane.extend(ids)
        let park = try await lane.saveState()
        let turn = try await lane.checkpoint()
        try await lane.mark()
        #expect(await lane.shift(keep: 2, count: 4), "the engine cut no row")
        #expect(await refuses { try await lane.loadState(park) },
                "a saved state from before the shift came back")
        #expect(await refuses { try await lane.rollback(turn) },
                "a checkpoint from before the shift came back")
        #expect(lane.fed.count == left && engine.pos == left)
        try await lane.rewind()
        #expect(lane.markedAt == left && engine.pos == left,
                "the reply mark did not move with its rows")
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
        let left = await staged { e.retract(queued: 1) }
        #expect(left == .torn, "a faulted drop was not reported")
        #expect(e.pos == ids.count + 1)
    }

    static func held(_ e: Qwen4MetalEngine) -> [String: [Float]] {
        let b = e.bookmark()
        let dim = e.shape.indexDim, rows = b.pos % e.shape.pool
        var out = ["pos": [Float(b.pos), Float(b.ropeShift)],
                   "prev": b.prev.map { id in Float(id) }, "hist": b.hist]
        for (il, a) in b.state.conv { out["conv \(il)"] = a }
        for (il, a) in b.state.rec { out["rec \(il)"] = a }
        for (key, pool) in e.stores { out["len \(key)"] = [Float(pool.len)] }
        for (il, both) in b.carry {
            let at = (b.carryAt[il] ?? 0) * both.count / 2
            out["carry \(il)"] = Array(both[at ..< at + rows * dim])
        }
        return out
    }

    static func misses(_ work: GPUWork, _ what: String, _ body: () -> Void,
                       _ check: (String) -> Void) -> Int {
        var count = 0
        for lands in [true, false] {
            var n = 0
            var hit = true
            while hit {
                n += 1
                work.miss = GPUMiss(left: n, lands: lands)
                body()
                hit = work.miss.left == 0
                work.miss = GPUMiss()
                if hit { check("\(what), buffer \(n), lands \(lands)") }
            }
            count += n - 1
        }
        return count
    }

    static func missedLay<E: MetalSteps, S: Equatable>(
        _ e: E, _ ids: [Int32], cut: Int, state: () -> S) {
        let rest = Array(ids[cut...])
        e.reset()
        _ = e.extend(Array(ids[..<cut]))
        let slot = e.mark(), before = state()
        let want = e.extend(rest), after = state()
        var placed = 0
        let buffers = misses(e.work, "a lay", {
            e.back(slot)
            e.resume()
            #expect(e.begin(rest, soft: []))
            placed = e.lay(rest, at: 0, most: e.span) { _, _ in nil }
        }, { at in
            #expect(placed == 0, "\(at): the lay gave rows")
            e.back(slot)
            #expect(state() == before, "\(at): the lay left its writes")
        })
        #expect(buffers > 0)
        e.back(slot)
        e.work.miss = GPUMiss(left: 1, lands: false)
        #expect(e.extend(rest) == want, "the second try of a feed differs")
        #expect(state() == after && e.refusal == nil)
    }

    static func missedCycle<E: MetalSteps, S: Equatable>(
        _ e: E, _ ids: [Int32], _ drafts: [Int32], exact: Bool = true,
        state: () -> S) {
        e.reset()
        let next = e.extend(ids)
        let slot = e.mark(), before = state()
        e.setSpeculation(false)
        let want = e.decode(next)
        var rows: [Int32]? = nil
        var whole = true
        let apart = {
            let miss = e.work.miss
            e.work.miss = GPUMiss()
            e.back(slot)
            _ = e.decode(e.decode(next))
            e.back(slot)
            e.gpuFault = false
            e.work.miss = miss
        }
        _ = misses(e.work, "a verify of \(drafts)", {
            apart()
            rows = e.verify(next, drafts)
        }, { at in
            #expect(rows == nil, "\(at): the verify gave rows")
            #expect(e.pos == ids.count, "\(at): the position moved")
            #expect(state() == before, "\(at): the verify left its writes")
            e.gpuFault = false
            e.back(slot)
            #expect(e.decode(next) == want, "\(at): the next token differs")
        })
        _ = misses(e.work, "a keep after \(drafts)", {
            let miss = e.work.miss
            e.work.miss = GPUMiss()
            apart()
            #expect(e.verify(next, drafts) != nil)
            e.work.miss = miss
            whole = e.keep(2)
        }, { at in
            #expect(whole || state() == before, "\(at): the keep left rows")
            #expect(e.pos == ids.count + (whole ? 2 : 0), "\(at)")
        })
        _ = misses(e.work, "a token", {
            apart()
            rows = [e.decode(next)]
        }, { at in
            if e.refusal == nil {
                #expect(rows == [want], "\(at): the second try differs")
            } else {
                #expect(e.pos == ids.count, "\(at): the position moved")
                #expect(!exact || state() == before,
                        "\(at): the token left its writes")
            }
        })
        _ = misses(e.work, "a draft", {
            e.back(slot)
            e.gpuFault = false
            _ = e.draft(next)
        }, { at in
            #expect(e.gpuFault, "\(at): nobody reads the fault of a draft")
            #expect(state() == before, "\(at): the draft left its writes")
            e.gpuFault = false
        })
        e.setSpeculation(true)
        e.back(slot)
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
