import Foundation
import Testing
@testable import LLM

let needsInklingPack = ConditionTrait.enabled(
    if: !InklingPackTests.packed.isEmpty,
    Comment(rawValue: TestWeights.absent(InklingPackTests.repo,
                                         InklingPackTests.name)))

struct InklingPackTests {

    static let repo = "leok7v/Inkling-2-Mini"
    static let name = "Inkling-2-Mini-UD-Q4_K_M-MTP.ggxf"
    static let packed = TestWeights.clone(repo, name) ?? ""

    @Test(.gpu, needsInkling, needsInklingHead, needsInklingPack)
    func theFileWithTheHeadInsideNamesItselfAsItsHead() {
        #expect(InklingDraft.holdsHead(path: InklingPackTests.packed))
        #expect(!InklingDraft.holdsHead(path: InklingTests.file))
        #expect(!InklingDraft.isDraft(path: InklingPackTests.packed))
        #expect(InklingChat.head(of: InklingPackTests.packed)
                == InklingPackTests.packed)
    }

    static let wide = MemoryCost(row: 88064, fixed: 3_019_898_880)
    static let narrow = MemoryCost(row: 55296, fixed: 1_509_949_440)

    @Test(.gpu, needsInkling, needsInklingHead, needsInklingPack)
    func theCostOfTheFileCountsTheRingsTheScoresAndTheWindows() throws {
        let c = try InklingModel.config(
            try GGUF(path: InklingPackTests.packed))
        #expect(InklingMetal.cost(c, half: false) == InklingPackTests.wide)
        #expect(InklingMetal.cost(c, half: true) == InklingPackTests.narrow)
    }

    @Test(.gpu, needsInkling, needsInklingHead, needsInklingPack)
    func theHeadInsideTheFileDraftsAsTheHeadBesideIt() throws {
        let ids = Array(try InklingTests.copyPrompt().prefix(300))
        let beside = try InklingMetal(path: InklingTests.file,
                                      capacity: 1024)
        try beside.loadHead(path: InklingTests.head, drafts: 3)
        let want = InklingTests.write(beside, ids, count: 96)
        let turn = beside.drainSpecTurn()
        let inside = try InklingMetal(path: InklingPackTests.packed,
                                      capacity: 1024)
        try inside.loadHead(path: InklingPackTests.packed, drafts: 3)
        let got = InklingTests.write(inside, ids, count: 96)
        let same = inside.drainSpecTurn()
        #expect(got == want, "the tokens differ")
        #expect((same?.accepted ?? 0) > 0, "no draft was accepted")
        #expect(same?.accepted == turn?.accepted,
                "the accepted counts differ")
    }

}
