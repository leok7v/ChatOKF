import Foundation
import Metal
import Testing
@testable import LLM

@Suite(.gpu)
struct RecurrentRingTests {

    static let slots = 4

    private func planted(conv: Int) throws -> RecurrentRing {
        RecurrentRing(try MetalKVPoolTests.context(),
                      RecurrentShape(convDim: conv, dConv: 2, keyDim: 1,
                                     valueDim: 1, values: 5, keys: 1,
                                     state: 1, eps: 0),
                      layers: [3, 1], slots: RecurrentRingTests.slots)
    }

    private func made(live: Int) throws -> RecurrentRing {
        var ring = try planted(conv: 2)
        for (k, b) in ring.buffers.enumerated() {
            let all = b.f32(b.length / 4)
            for i in all.indices { all[i] = Float(1000 * k + i) }
        }
        ring.live = live
        return ring
    }

    private func slot(_ ring: RecurrentRing, _ at: Int) -> [[Float]] {
        ring.buffers.map { b in
            let per = b.length / 4 / ring.slots
            return Array(b.f32(b.length / 4)[at * per ..< (at + 1) * per])
        }
    }

    @Test func aMarkHoldsTheLiveSlotAndComesBackAsSlotZero() throws {
        var ring = try made(live: 2)
        let want = slot(ring, 2)
        let mark = ring.mark()
        #expect(mark.conv[1]?.count == 2 && mark.rec[3]?.count == 5,
                "a mark copied more than one slot")
        ring.clear()
        #expect(slot(ring, 2).joined().allSatisfy { v in v == 0 })
        ring.live = 3
        ring.restore(mark)
        #expect(ring.live == 0 && slot(ring, 0) == want)
    }

    @Test func aFoldMovesTheLiveSlotToSlotZeroAndLeavesTheOthers() throws {
        var ring = try made(live: 3)
        let before = (0 ..< 4).map { k in slot(ring, k) }
        ring.fold()
        #expect(ring.live == 0 && slot(ring, 0) == before[3])
        for k in 1 ..< 4 { #expect(slot(ring, k) == before[k]) }
        ring.fold()
        #expect(slot(ring, 0) == before[3])
    }

    @Test func aStepPastTheLastSlotStartsAgain() throws {
        let ring = try made(live: 3)
        #expect(ring.after(2, from: ring.live) == 1)
        #expect(ring.all.slot0 == 3 && ring.all.slots == 4)
    }

    @Test func theParkedSlotIsTheLiveOneAndABlockOfAnotherSizeIsRefused()
        throws {
        let ring = try made(live: 1)
        var data = Data()
        ring.put(&data)
        var back = try made(live: 0)
        back.clear()
        let read = StateBytes.read(data, named: false) { r in back.read(&r) }
        #expect(read == true && slot(back, 0) == slot(ring, 1))
        let other = try planted(conv: 3)
        let wrong = StateBytes.read(data, named: false) { r in
            other.read(&r)
        }
        #expect(wrong == false)
    }
}
