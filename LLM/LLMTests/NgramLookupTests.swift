import Foundation
import Testing
@testable import LLM

struct NgramLookupTests {

    private static func verse(_ repeats: Int) -> [Int32] {
        let line = (0 ..< 40).map { i in Int32(100 + i * 7 % 53) }
        return (0 ..< repeats).flatMap { _ in line }
    }

    @Test func aRepeatedPassageIsDraftedFromItsFirstCopy() {
        let l = NgramLookup(match: 8, longest: 16, shortest: 4, slots: 4096)
        let text = NgramLookupTests.verse(3)
        let seen = Array(text.prefix(90))
        l.learn(seen)
        let draft = l.draft(seen, next: text[90])
        #expect(draft.count == 16)
        #expect(draft == Array(text[91 ..< 107]))
    }

    @Test func aShortMatchDraftsNothing() {
        let l = NgramLookup(match: 8, longest: 16, shortest: 4, slots: 4096)
        let fresh = (0 ..< 60).map { i in Int32(i) }
        l.learn(fresh)
        #expect(l.draft(fresh, next: 999).isEmpty)
        #expect(l.draft(Array(fresh.prefix(3)), next: 3).isEmpty)
    }

    @Test func theDraftWidthHalvesOnAPartialAcceptAndGrowsBack() {
        let l = NgramLookup(match: 8, longest: 32, shortest: 4, slots: 4096)
        #expect(l.current == 32)
        l.accepted(10, of: 32)
        #expect(l.current == 16)
        l.accepted(2, of: 16)
        #expect(l.current == 8)
        l.accepted(1, of: 8)
        #expect(l.current == 8)
        l.accepted(8, of: 8)
        #expect(l.current == 16)
        l.accepted(0, of: 0)
        #expect(l.current == 16)
    }

    @Test func fiveLowAcceptsRestTheLookup() {
        let l = NgramLookup(match: 8, longest: 16, shortest: 4, slots: 4096)
        let text = NgramLookupTests.verse(3)
        let seen = Array(text.prefix(90))
        l.learn(seen)
        for _ in 0 ..< 5 { l.accepted(0, of: 16) }
        #expect(l.draft(seen, next: text[90]).isEmpty)
        l.reset()
        l.learn(seen)
        #expect(!l.draft(seen, next: text[90]).isEmpty)
    }

    @Test func aRebaseIndexesAShorterHistoryAgain() {
        let l = NgramLookup(match: 8, longest: 16, shortest: 4, slots: 4096)
        let text = NgramLookupTests.verse(3)
        l.learn(Array(text.prefix(30)))
        l.rebase(keeping: 0)
        let other = text.map { t in t + 1000 }
        let seen = Array(other.prefix(90))
        l.learn(seen)
        #expect(l.draft(seen, next: other[90]) == Array(other[91 ..< 107]))
    }
}
