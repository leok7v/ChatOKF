import Foundation
import Testing
@testable import LLM

@Suite(.serialized)
struct MuseMetalViTTests {

    static let files = [MuseViTTests.whole, MuseViTTests.small]
        .compactMap { path in MetalContext.supported ? path : nil }

    static func noise(_ w: Int, _ h: Int, _ seed: Int) -> MusePixels {
        MusePixels(pixels: (0 ..< w * h * 3).map { i in
            Float(((i + seed) * 7919) % 255) / 127.5 - 1
        }, width: w, height: h, frames: 1)
    }

    private static func median(_ got: [Float], _ want: [Float],
                               _ d: Int) -> Double {
        let each = (0 ..< want.count / d).map { r in
            Vectors.cosine(Array(got[(r * d) ..< ((r + 1) * d)]),
                           Array(want[(r * d) ..< ((r + 1) * d)]))
        }
        return each.sorted()[each.count / 2]
    }

    @Test func aCellNamesItsPatchesByTheirPlaceInTheWindowOrder() {
        let win = MuseViT.windows(gridW: 4, gridH: 2, side: 2)
        #expect(win.order == [0, 1, 4, 5, 2, 3, 6, 7])
        #expect(MuseMetalViT.cells(gridW: 4, gridH: 2, by: 1, merge: 2,
                                   order: win.order)
                == [0, 1, 2, 3, 4, 5, 6, 7])
        let cut = MuseViT.windows(gridW: 4, gridH: 2, side: 3)
        #expect(cut.order == [0, 1, 2, 4, 5, 6, 3, 7])
        #expect(MuseMetalViT.cells(gridW: 4, gridH: 2, by: 1, merge: 2,
                                   order: cut.order)
                == [0, 1, 3, 4, 2, 6, 5, 7])
        #expect(MuseMetalViT.cells(gridW: 4, gridH: 4, by: 2, merge: 2,
                                   order: Array(0 ..< 16))
                == [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])
    }

    @Test(arguments: MuseMetalViTTests.files)
    func theMetalTowerIsTheTowerOfTheCPU(_ path: String) throws {
        let cpu = try MuseViT(path: path)
        let gpu = try MuseMetalViT(path: path)
        let d = cpu.cfg.projDim
        let still = MuseMetalViTTests.noise(34 * 14, 4 * 14, 0)
        let pair = MusePicture.pair(MuseMetalViTTests.noise(112, 56, 3),
                                    MuseMetalViTTests.noise(112, 56, 9))
        for (px, rows) in [(still, 34), (pair, 2)] {
            let want = cpu.forward(px)
            let got = try gpu.forward(px)
            #expect(got.count == want.count && want.count == rows * d)
            let whole = Vectors.cosine(got, want)
            let mid = MuseMetalViTTests.median(got, want, d)
            #expect(whole > 0.99, "the whole cosine is \(whole)")
            #expect(mid > 0.9999, "the median row cosine is \(mid)")
        }
    }

    @Test(.enabled(if: !MuseMetalViTTests.files.isEmpty))
    func aStopEndsTheTowerWithinOneLayer() throws {
        let gpu = try MuseMetalViT(path: MuseMetalViTTests.files[0])
        var asked = 0
        #expect(throws: CancellationError.self) {
            try gpu.forward(MuseMetalViTTests.noise(56, 56, 0)) {
                asked += 1
                return asked == 3
            }
        }
        #expect(asked == 3)
    }

    @Test(.enabled(if: !MuseMetalViTTests.files.isEmpty))
    func aCancelledTaskStopsTheTower() async {
        let job = Task { () throws -> Int in
            let gpu = try MuseMetalViT(path: MuseMetalViTTests.files[0])
            withUnsafeCurrentTask { task in task?.cancel() }
            return try gpu.forward(MuseMetalViTTests.noise(56, 56, 0)).count
        }
        await #expect(throws: CancellationError.self) {
            try await job.value
        }
    }
}
