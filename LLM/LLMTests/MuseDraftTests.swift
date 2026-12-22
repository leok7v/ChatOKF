import Foundation
import Testing
@testable import LLM

@Suite(.serialized, .enabled(if: MuseMetalTests.pack != nil
                                 && museGgufPath != nil))
struct MuseDraftTests {

    struct Row: Decodable {
        let name: String
        let drafts: Int
        let prompt: [Int32]
        let anchor: Int32
        let drafted: [Int32]
    }

    struct Drafts: Decodable {
        let rows: [Row]
    }

    static let width = MetalEnc.narrowMax + 2

    static func rows() throws -> [Row] {
        try MuseTests.fixture("muse-drafts.json", as: Drafts.self).rows
    }

    static func turns() throws -> [MuseMetalTests.Row] {
        try MuseTests.fixture("muse-ids.json",
                              as: MuseMetalTests.Turns.self).rows
    }

    static func engine(drafts: Int, floor: Float = MuseMetalEngine.floor)
        throws -> MuseMetalEngine {
        let e = try MuseMetalEngine(path: try #require(MuseMetalTests.pack),
                                    drafts: drafts)
        e.drafter?.floor = floor
        return e
    }

    static func prompt(_ row: MuseMetalTests.Row) throws -> [Int32] {
        row.chars > 0 ? try MuseMetalTests.corpus(row.chars) : row.prompt
    }

    @Test func theCpuHeadDraftsTheTokensOfLlamaCpp() throws {
        let rows = try MuseDraftTests.rows()
        let trunk = try MuseEngine(path: try #require(MuseMetalTests.pack))
        let head = try Family.reference(of: trunk)
        let prompt = try #require(rows.first).prompt
        var last: [Float] = []
        for id in prompt {
            last = head.follow(id, on: trunk, behind: 0).logits
        }
        #expect(rows.count >= 2)
        for row in rows {
            let got = head.draft(anchor: row.anchor, count: row.drafts,
                                 rows: row.drafts + 1, along: []).ids
            #expect(row.prompt == prompt, "\(row.name)")
            #expect(Int32(Vectors.argmax(last)) == row.anchor)
            #expect(got == row.drafted, "\(row.name) at \(row.drafts)")
        }
    }

    @Test func theMetalHeadDraftsTheTokensOfLlamaCpp() throws {
        for row in try MuseDraftTests.rows() {
            let e = try MuseDraftTests.engine(drafts: row.drafts, floor: 0)
            let first = e.extend(row.prompt)
            let got = e.draft(first)
            #expect(first == row.anchor, "\(row.name)")
            #expect(got == row.drafted, "\(row.name) at \(row.drafts)")
            #expect(e.ctx.late == 0, "a kernel was built after the load")
        }
    }

    @Test(arguments: [MuseMetalEngine.width, MuseDraftTests.width])
    func aDraftedTextIsThePlainTextOfLlamaCpp(drafts: Int) throws {
        let e = try MuseDraftTests.engine(drafts: drafts)
        for row in try MuseDraftTests.turns() {
            e.reset()
            let got = MuseMetalTests.greedy(
                e, from: e.extend(try MuseDraftTests.prompt(row)),
                row.next.count)
            let same = zip(got, row.next).prefix { a, b in a == b }.count
            #expect(got == row.next, "\(row.name): the same up to \(same)")
        }
        let turn = try #require(e.drainSpecTurn())
        print("MUSE-DRAFT width \(drafts): \(turn.accepted) of "
            + "\(turn.drafted) in \(turn.cycles) cycles")
        #expect(turn.drafted > 0 && turn.accepted > 0)
        #expect(e.ctx.late == 0, "a kernel was built after the load")
    }

    @Test func aRejectedDraftPastTheWindowLeavesThePlainText() throws {
        let row = try #require(try MuseDraftTests.turns().first { row in
            row.chars > 0
        })
        let prompt = try MuseDraftTests.prompt(row)
        let e = try MuseDraftTests.engine(drafts: MuseDraftTests.width)
        let first = e.extend(prompt)
        let wrong = (0 ..< MuseDraftTests.width).map { k in
            Int32(1000 + 37 * k)
        }
        #expect(prompt.count > 2 * e.cfg.window)
        #expect(e.verify(first, wrong) != nil)
        let next = e.picked(0)
        #expect(e.keep(1) && e.pos == prompt.count + 1)
        #expect(e.drafter?.len == e.pos)
        let got = [first] + MuseMetalTests.greedy(e, from: next,
                                                  row.next.count - 1)
        #expect(got == row.next)
        #expect((e.drainSpecTurn()?.accepted ?? 0) > 0)
    }

    static func long() throws -> MuseMetalTests.Row {
        try #require(try turns().first { row in row.name == "long raw" })
    }

    @Test func aMaskOnAQueuedDraftLaysEachTokenOnce() throws {
        let e = try MuseDraftTests.engine(drafts: MuseDraftTests.width)
        DraftQueue.check(e, try MuseDraftTests.long().prompt,
                         vocab: e.cfg.nVocab, queue: 2)
    }

    @Test func aParkedChatKeepsTheKeysOfTheHead() throws {
        let row = try MuseDraftTests.long()
        let dir = MuseMetalTests.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        let e = try MuseDraftTests.engine(drafts: MuseDraftTests.width,
                                          floor: 0)
        try e.attach(dir)
        let first = e.extend(row.prompt)
        let drafted = e.draft(first)
        try e.flush(dir)
        e.detach()
        let opened = try MuseDraftTests.engine(drafts: MuseDraftTests.width,
                                               floor: 0)
        try opened.attach(dir)
        #expect(opened.pos == row.count && opened.drafter?.len == row.count)
        #expect(!drafted.isEmpty && opened.draft(first) == drafted)
        let got = MuseMetalTests.greedy(opened, from: first,
                                        MuseMetalTests.written)
        opened.detach()
        #expect(got == Array(row.next.prefix(MuseMetalTests.written)))
    }
}
