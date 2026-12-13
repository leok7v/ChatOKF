import Foundation
import Testing
@testable import LLM

struct InklingGridTests {

    @Test func theRopeOfAWideGridTurnsXByTheColumnAndYByTheRow() {
        let wide = 3
        let tall = 2
        let pairs = 32
        let quarter = pairs / 2
        let r = InklingViT.rope(gridW: wide, gridH: tall,
                                headDim: 2 * pairs, theta: 10000)
        #expect(r.cos.count == (wide * tall + 1) * pairs)
        #expect(r.sin.count == r.cos.count)
        let places: [(patch: Int, x: Float, y: Float)] = [
            (1, 1, 1), (3, 3, 1), (4, 1, 2), (6, 3, 2),
        ]
        for p in places {
            let at = p.patch * pairs
            #expect(r.sin[at] == sin(p.x) && r.cos[at] == cos(p.x),
                    "patch \(p.patch) does not turn x by \(p.x)")
            #expect(r.sin[at + quarter] == sin(p.y)
                    && r.cos[at + quarter] == cos(p.y),
                    "patch \(p.patch) does not turn y by \(p.y)")
        }
        let slower = pow(Float(10000), -2 / Float(pairs))
        #expect(abs(r.sin[3 * pairs + 1] - sin(3 * slower)) < 1e-6)
        #expect(abs(r.sin[4 * pairs + quarter + 1] - sin(2 * slower)) < 1e-6)
    }

    @Test func thePatchRowsOfAWideGridFollowTheRowsOfThePicture() {
        let patch = 2
        let wide = 3
        let tall = 2
        let each = 3 * patch * patch
        let px = (0..<(wide * patch * tall * patch * 3)).map { i in
            Float(i)
        }
        let rows = InklingViT.patchRows(px, patch: patch, gridW: wide,
                                        gridH: tall)
        #expect(rows.count == wide * tall * each)
        #expect(rows[0] == 0)
        #expect(rows[2 * each] == 12, "the third patch of the first row")
        #expect(rows[4 * each + patch * patch + patch] == 61,
                "the second patch of the second row")
        #expect(rows[5 * each + 2 * patch * patch + patch + 1] == 71,
                "the last value of the picture")
    }

    @Test func aTallGridSamplesThePositionsDownTheRows() {
        let pe: [Float] = [1, 2, 3, 4]
        let got = InklingViT.interpolated(pe, embd: 1, side: 2,
                                          gridW: 1, gridH: 4)
        let want: [Float] = [1.5, 2, 3, 3.5]
        #expect(got.count == want.count)
        for i in 0..<min(got.count, want.count) {
            #expect(abs(got[i] - want[i]) < 1e-6,
                    "row \(i) is \(got[i]), not \(want[i])")
        }
        #expect(InklingViT.positions(pe, embd: 1, side: 2,
                                     gridW: 1, gridH: 4) == got)
    }
}
