import XCTest
@testable import LLM

final class VisionPositionsTests: XCTestCase {

    // Text-only positions advance a shared 3D scalar from startScalar; next is
    // the scalar just past the last token (the decode start).
    func testTextPositionsStartAtScalar() {
        let fresh = VisionPositions.visionPositionsMulti(3, [], merge: 2)
        XCTAssertEqual(fresh.next, 3)
        XCTAssertEqual(fresh.pos.map { $0.0 }, [0, 1, 2])

        let plan = VisionPositions.visionPositionsMulti(3, [], merge: 2,
                                                        startScalar: 5)
        XCTAssertEqual(plan.next, 8)
        XCTAssertEqual(plan.pos.map { $0.0 }, [5, 6, 7])
        XCTAssertEqual(plan.pos.map { $0.1 }, [5, 6, 7])
        XCTAssertEqual(plan.pos.map { $0.2 }, [5, 6, 7])
    }

    // One image span (4x4 grid -> 2x2 = 4 merged tokens) based at startScalar:
    func testImagePositionsBasedAtScalar() {
        let plan = VisionPositions.visionPositionsMulti(
            4, [(start: 0, gh: 4, gw: 4)], merge: 2, startScalar: 10)
        XCTAssertEqual(plan.pos[0].0, 10)
        XCTAssertEqual([plan.pos[0].1, plan.pos[0].2], [10, 10])
        XCTAssertEqual([plan.pos[1].1, plan.pos[1].2], [10, 11])
        XCTAssertEqual([plan.pos[2].1, plan.pos[2].2], [11, 10])
        XCTAssertEqual([plan.pos[3].1, plan.pos[3].2], [11, 11])
        XCTAssertEqual(plan.next, 12)
    }

    // A text token then an image: the image bases at the post-text scalar, and
    // text resumes past the image's grid extent.
    func testTextThenImageChainsScalar() {
        let plan = VisionPositions.visionPositionsMulti(
            5, [(start: 1, gh: 4, gw: 4)], merge: 2, startScalar: 10)
        XCTAssertEqual(plan.pos[0].0, 10)          // text at the seed scalar
        XCTAssertEqual(plan.pos[1].0, 11)          // image bases at 11
        XCTAssertEqual(plan.next, 13)              // 11 + 4/2
    }

    func testTheMergeOfTheTowerSetsTheGridOfAnImage() {
        let plan = VisionPositions.visionPositionsMulti(
            5, [(start: 0, gh: 6, gw: 6)], merge: 3, startScalar: 10)
        XCTAssertEqual([plan.pos[3].1, plan.pos[3].2], [11, 11])
        XCTAssertEqual(plan.pos[4].0, 12)
        XCTAssertEqual(plan.next, 13)
    }

    func testASoftPlanPlacesTwoPicturesAndFindsEachRow() {
        let ids: [Int32] = [1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]
        let first = SoftSpan(placeholder: 9, ids: [9, 9, 9, 9],
                             features: (0..<8).map { v in Float(v) },
                             grid: (h: 4, w: 4))
        let second = SoftSpan(placeholder: 9, ids: [9, 9, 9, 9],
                              features: (100..<108).map { v in Float(v) },
                              grid: (h: 4, w: 4))
        let plan = SoftPlan(ids, [first, second], merge: 2, base: 10,
                            shift: 0)
        XCTAssertEqual(plan.spans.map { s in s.start }, [1, 6])
        XCTAssertEqual(plan.places.map { p in p.0 },
                       [10, 11, 11, 11, 11, 13, 14, 14, 14, 14, 16])
        XCTAssertEqual(plan.places.map { p in p.2 },
                       [10, 11, 12, 11, 12, 13, 14, 15, 14, 15, 16])
        XCTAssertEqual(plan.shift, -4)
        XCTAssertEqual([0, 1, 3, 5, 6, 10, 11].map { rows in
            plan.shift(after: rows)
        }, [0, 0, 0, -2, -2, -4, -4])
        XCTAssertEqual(plan.feature(7, width: 2).map { r in Array(r) },
                       [102, 103])
        XCTAssertNil(plan.feature(5, width: 2))
        var laid = [Float](repeating: 0, count: 8)
        var asked: [Int] = []
        laid.withUnsafeMutableBufferPointer { b in
            SoftPlan.lay(plan.rows(from: 4, count: 4, width: 2), width: 2,
                         into: b.baseAddress!) { k, out in
                asked.append(k)
                for i in 0 ..< 2 { out[i] = Float(-k) }
            }
        }
        XCTAssertEqual(laid, [6, 7, -1, -1, 100, 101, 102, 103])
        XCTAssertEqual(asked, [1], "a row of a picture was read as text")
        var put = [Int32](repeating: 0, count: 6)
        put.withUnsafeMutableBufferPointer { b in
            SoftPlan.put(Array(plan.places[7 ..< 9]), into: b.baseAddress!)
        }
        XCTAssertEqual(put, [14, 14, 15, 14, 15, 14])
    }
}
