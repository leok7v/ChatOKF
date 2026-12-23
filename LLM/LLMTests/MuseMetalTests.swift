import Foundation
import Testing
@testable import LLM

@Suite(.serialized, .enabled(if: museGgufPath != nil,
                             Comment(rawValue: museAbsent)))
struct MuseMetalTests {

    struct Row: Decodable {
        let name: String
        let chars: Int
        let count: Int
        let prompt: [Int32]
        let next: [Int32]
    }

    struct Turns: Decodable {
        let rows: [Row]
    }

    static let written = 8

    static func engine() throws -> MuseMetalEngine {
        try MuseMetalEngine(MuseModel(path: try #require(museGgufPath)))
    }

    static func corpus(_ chars: Int) throws -> [Int32] {
        let path = try #require(museGgufPath)
        let tok = try Family.wire(path).tokens
        let text = try String(
            contentsOfFile: TestWeights.repoRoot
                + "/LLM/fixtures/pplit/pplit-corpus.txt", encoding: .utf8)
        var cut = String.UnicodeScalarView()
        cut.append(contentsOf: text.unicodeScalars.prefix(chars))
        return tok.encode(tok.bosToken, addSpecial: true)
            + tok.encode(String(cut), addSpecial: false)
    }

    static func greedy<E: Steps>(_ e: E, from first: Int32,
                                 _ count: Int) -> [Int32] {
        var out = [first]
        while out.count < count { out.append(e.decode(out[out.count - 1])) }
        return out
    }

    static func fresh(_ ids: [Int32], _ count: Int) throws -> [Int32] {
        let e = try engine()
        return greedy(e, from: e.extend(ids), count)
    }

    static func folder() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("muse-" + UUID().uuidString)
    }

    @Test func theMetalEngineGivesTheIdsOfLlamaCpp() throws {
        let rows = try MuseTests.fixture("muse-ids.json", as: Turns.self).rows
        let e = try MuseMetalTests.engine()
        #expect(rows.count >= 4)
        for row in rows {
            let prompt = row.chars > 0 ? try MuseMetalTests.corpus(row.chars)
                                       : row.prompt
            e.reset()
            let got = MuseMetalTests.greedy(e, from: e.extend(prompt),
                                            row.next.count)
            let same = zip(got, row.next).prefix { a, b in a == b }.count
            #expect(prompt.count == row.count, "\(row.name)")
            #expect(got == row.next, "\(row.name): the same up to \(same)")
            #expect(e.pos == row.count + row.next.count - 1)
        }
    }

    private static func logits(serial: Bool) throws -> [[Float]] {
        let e = try engine()
        let ids = try corpus(200)
        var out: [[Float]] = []
        e.serial = serial
        _ = e.extend(Array(ids.prefix(12)))
        out.append(e.read() ?? [])
        for t in ids[12 ..< 15] { out.append(e.single(t) ?? []) }
        _ = e.verify(ids[15], Array(ids[16 ..< 19]))
        out.append((0 ..< 4).map { row in Float(e.picked(row)) })
        return out
    }

    @Test func aSerialRunGivesTheBitsOfTheScheduledRun() throws {
        let scheduled = try MuseMetalTests.logits(serial: false)
        let serial = try MuseMetalTests.logits(serial: true)
        #expect(scheduled.count == 5
                && scheduled.allSatisfy { row in !row.isEmpty })
        #expect(scheduled == serial)
    }

    @Test func theGraphOfTheModelHasNoFaultAndAVerifyPicksAsOneToken()
        throws {
        let e = try MuseMetalTests.engine()
        let ids = try MuseMetalTests.corpus(200)
        let found = e.graphReport()
        print("GRAPH-REPORT muse \(found.ops) ops, "
            + "\(found.spare.count) spare")
        #expect(found.ops > 0)
        #expect(found.faults.isEmpty, "\(found.faults.prefix(8))")
        _ = e.extend(Array(ids.prefix(20)))
        let slot = e.mark()
        let one = (20 ..< 24).map { i in
            Int32(Vectors.argmax(e.single(ids[i]) ?? []))
        }
        e.back(slot)
        #expect(e.verify(ids[20], Array(ids[21 ..< 24])) != nil)
        #expect((0 ..< 4).map { row in e.picked(row) } == one)
        #expect(e.keep(2) && e.pos == 22)
    }

    @Test func eightTokensGiveTheLayerOutputsOfLlamaCpp() throws {
        let e = try MuseMetalTests.engine()
        try MuseTests.layerSums(of: e, layers: e.cfg.nLayer)
    }

    @Test func aTokenCostsTheRowsOfTheGlobalLayers() throws {
        let path = try #require(museGgufPath)
        let mind = try Family.load(path)
        let c = try MuseModel(path: path).cfg
        let row = 2 * c.kvDim * MemoryLayout<Float16>.stride
        let global = c.windowed.filter { windowed in !windowed }.count
        let keys = try #require(mind.backend.engine as? MuseMetalEngine)
            .costParts.keys
        #expect(keys.row == global * row)
        #expect(keys.fixed == (c.nLayer - global) * 2 * c.window * row)
        #expect(mind.cost.row == keys.row && mind.cost.fixed > keys.fixed)
        #expect(mind.shape.trainedContext == c.context)
        #expect(mind.cost.weights > 0 && mind.media == nil)
    }

    static let pack = TestWeights.skipped ? nil : TestWeights.clone(
        "leok7v/Muse-Glimmer-1.5-30B",
        "Muse-Glimmer-1.5-30B-UD-Q4_K_XL-ALL.ggxf")

    @Test(.enabled(if: MuseMetalTests.pack != nil))
    func theOneFilePackGivesTheIdsOfTheBaseFile() throws {
        let rows = try MuseTests.fixture("muse-ids.json", as: Turns.self).rows
        let row = try #require(rows.first { row in row.name == "short raw" })
        let e = try MuseMetalEngine(path: try #require(MuseMetalTests.pack))
        #expect(MuseMetalTests.greedy(e, from: e.extend(row.prompt),
                                      row.next.count) == row.next)
    }

    static let apart: Float = 0.5

    @Test func aBatchPastTheWindowReadsTheKeysOfOneToken() throws {
        let e = try MuseMetalTests.engine()
        let ids = Array(try MuseMetalTests.corpus(20000).prefix(
            e.cfg.window + 2 * e.span + 37))
        _ = e.extend(ids)
        let batched = try #require(e.read())
        e.reset()
        var single: [Float] = []
        for id in ids { single = e.single(id) ?? [] }
        let worst = zip(batched, single).reduce(Float(0)) { most, pair in
            max(most, abs(pair.0 - pair.1))
        }
        print("WINDOW-DRIFT \(ids.count) ids, worst logit \(worst)")
        #expect(ids.count > e.cfg.window + e.span)
        #expect(worst < MuseMetalTests.apart, "the logits differ by \(worst)")
        #expect(Vectors.argmax(batched) == Vectors.argmax(single))
    }

    @Test(arguments: [3000, 14000])
    func aParkedChatOpensAndWritesTheSameIds(chars: Int) throws {
        let ids = try MuseMetalTests.corpus(chars)
        let dir = MuseMetalTests.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        let e = try MuseMetalTests.engine()
        try e.attach(dir)
        let first = e.extend(ids)
        try e.flush(dir)
        e.detach()
        let opened = try MuseMetalTests.engine()
        try opened.attach(dir)
        let got = MuseMetalTests.greedy(opened, from: first,
                                        MuseMetalTests.written)
        let want = try MuseMetalTests.fresh(ids, MuseMetalTests.written)
        opened.detach()
        #expect((ids.count > e.cfg.window) == (chars > 10000))
        #expect(got == want, "a park of \(ids.count) ids")
        #expect(got[0] == first)
    }

    @Test func aChatGoesBackToAMarkBelowAWindowOfNewRows() throws {
        let ids = try MuseMetalTests.corpus(24000)
        let e = try MuseMetalTests.engine()
        let early = 300, late = early + e.cfg.window + 3 * e.span
        let tail = Array(ids[late ..< late + 40])
        _ = e.extend(Array(ids.prefix(early)))
        let slot = e.mark()
        e.retain(from: e.pos)
        e.hold([slot])
        _ = e.extend(Array(ids[early ..< late]))
        #expect(e.restorable(slot))
        e.back(slot)
        #expect(e.pos == early)
        let got = MuseMetalTests.greedy(e, from: e.extend(tail),
                                        MuseMetalTests.written)
        let want = try MuseMetalTests.fresh(
            Array(ids.prefix(early)) + tail, MuseMetalTests.written)
        #expect(got == want)
        e.hold([])
        e.retain(from: 0)
        let loose = e.mark()
        _ = e.extend(Array(ids[early ..< late]))
        #expect(!e.restorable(loose), "a mark that nobody holds stays")
    }
}
