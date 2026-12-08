import Foundation
import Testing
@testable import LLM

struct InklingPackTests {

    static let packed = NSString(
        string: "~/huggingface.co/leok7v/Inkling-2-Mini/"
            + "Inkling-2-Mini-UD-Q4_K_M-MTP.ggxf").expandingTildeInPath

    static var present: Bool {
        InklingTests.headed
            && FileManager.default.fileExists(atPath: InklingPackTests.packed)
    }

    @Test func theFileWithTheHeadInsideNamesItselfAsItsHead() {
        if InklingPackTests.present {
            #expect(InklingDraft.holdsHead(path: InklingPackTests.packed))
            #expect(!InklingDraft.holdsHead(path: InklingTests.file))
            #expect(!InklingDraft.isDraft(path: InklingPackTests.packed))
            #expect(InklingChat.head(of: InklingPackTests.packed)
                    == InklingPackTests.packed)
        }
    }

    @Test func theHeadInsideTheFileDraftsAsTheHeadBesideIt() throws {
        if InklingPackTests.present {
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

}
