import Metal
import XCTest
@testable import LLM

private final class PoolLoom: Loom, Parked, @unchecked Sendable {
    static let width = 2048
    let stores: [Int: MetalKVPool]
    var pos = 0
    var floor = 0
    var sampler: Sampler?

    init(_ device: MTLDevice, windows: [Int?]) {
        var pools: [Int: MetalKVPool] = [:]
        for (key, window) in windows.enumerated() {
            pools[key] = MetalKVPool(device: device, P: 4,
                                     kvDim: PoolLoom.width, window: window,
                                     capacity: 32)
        }
        stores = pools
    }

    private func row(_ pages: [MTLBuffer], _ at: Int)
        -> UnsafeMutablePointer<Float16> {
        pages[at / 4].contents().assumingMemoryBound(to: Float16.self)
            + (at % 4) * PoolLoom.width
    }

    func held(_ key: Int) -> [Int] {
        let pool = stores[key]!
        return (0 ..< pool.len).map { at in Int(row(pool.kPages, at)[0]) }
    }

    func reset() {
        for (_, pool) in stores { pool.truncate(to: 0) }
        pos = 0
        floor = 0
    }

    func extend(_ ids: [Int32]) -> Int32 {
        for (_, pool) in stores {
            let from = pool.len
            pool.appendBatch(ids.count)
            for (i, id) in ids.enumerated() {
                row(pool.kPages, from + i)[0] = Float16(id)
                row(pool.vPages, from + i)[0] = Float16(id)
            }
            pool.evict(floor: floor)
        }
        pos += ids.count
        return 0
    }

    func decode(_ token: Int32) -> Int32 { extend([token]) }

    func mark() -> Int {
        floor = pos
        return pos
    }

    func back(_ slot: Int) {
        for (_, pool) in stores { pool.truncate(to: slot) }
        pos = slot
    }

    func shift(keep: Int, count: Int) -> Bool {
        for (_, pool) in stores {
            for at in keep ..< pool.len - count {
                for pages in [pool.kPages, pool.vPages] {
                    row(pages, at)[0] = row(pages, at + count)[0]
                }
            }
            pool.truncate(to: pool.len - count)
        }
        pos -= count
        return true
    }

    func parkHeader() -> Data {
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, pos)
        StateBytes.putKeyed(&out, stores) { out, _, pool in
            StateBytes.putInt(&out, pool.firstLive(below: pool.len))
            StateBytes.putInt(&out, pool.len)
        }
        return out
    }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        ParkRows.spans(&r)
    }

    func adopt(_ parked: ParkRows?) {
        pos = parked?.pos ?? 0
        floor = pos
    }

    func detached() {
        pos = 0
        floor = 0
    }

    func attach(_ dir: URL) throws { try Park.attach(self, dir) }
    func flush(_ dir: URL) throws { try Park.flush(self, dir) }
    func export(_ dir: URL) throws { try Park.export(self, dir) }
    func detach() { Park.detach(self) }
}

private struct Opened: Sendable {
    let engine: PoolLoom
    let lane: Lane
}

final class StaleStateTests: XCTestCase {

    private var root = FileManager.default.temporaryDirectory

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("stale-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: root)
    }

    private func dir(_ name: String) -> URL {
        root.appendingPathComponent(name)
    }

    private func drain(_ stream: AsyncStream<String>) async {
        for await _ in stream {}
    }

    private func tape() -> Tape {
        Tape(scripts: [[Int32]](repeating: [1001], count: 8),
             vocab: [1001: Array("Yes.".utf8)])
    }

    private func chat(_ tape: Tape) -> ChatSession {
        ChatSession(backend: tape, template: Tape.chatml(),
                    system: "You are a bot.", vocabSize: 256)
    }

    private func parkedChat() async throws -> Int {
        let first = chat(tape())
        try await first.attach(live: dir("live"))
        await drain(first.reply("one"))
        try await first.park(to: dir("chat"), stamp: "v1")
        return await first.committedCount
    }

    private func resumed(_ tape: Tape) async throws -> ChatSession {
        let session = chat(tape)
        let hit = try await session.resume(from: dir("chat"), stamp: "v1")
        XCTAssertTrue(hit, "a state with no turn after it did not resume")
        return session
    }

    private func reopens() async -> Bool {
        let hit = try? await chat(tape()).resume(from: dir("chat"),
                                                 stamp: "v1")
        return hit == true
    }

    func testAChatThatRanOnAfterItsResumeDoesNotResumeTheOldState()
        async throws {
        _ = try await parkedChat()
        let killed = try await resumed(tape())
        await drain(killed.reply("two"))
        let stale = await reopens()
        let turns = await killed.messageCount
        XCTAssertFalse(stale, "the open resumed the state of turn 1, and the "
                       + "chat held \(turns) messages")
    }

    func testAResumeWithNoTurnAfterItLeavesTheStateToResume() async throws {
        _ = try await parkedChat()
        let killed = try await resumed(tape())
        let again = await reopens()
        XCTAssertTrue(again, "a look at a chat cost its state")
        withExtendedLifetime(killed) {}
    }

    func testAParkAfterAResumeHoldsEachTurn() async throws {
        let before = try await parkedChat()
        let second = try await resumed(tape())
        await drain(second.reply("two"))
        try await second.park(to: dir("chat"), stamp: "v1")
        let last = tape()
        let third = try await resumed(last)
        let held = await third.committedCount
        XCTAssertGreaterThan(held, before)
        XCTAssertTrue(last.kvText.contains("two"), last.kvText)
    }

    func testAStateWithNoHeaderDoesNotResume() async throws {
        _ = try await parkedChat()
        try FileManager.default.removeItem(
            at: dir("chat").appendingPathComponent("state.bin"))
        let hit = await reopens()
        XCTAssertFalse(hit, "a directory with its meta alone resumed")
    }

    private func pools(_ windows: [Int?]) throws -> Opened {
        let device = MTLCreateSystemDefaultDevice()
        try XCTSkipIf(device == nil, "no Metal device")
        let engine = PoolLoom(try XCTUnwrap(device), windows: windows)
        return Opened(engine: engine,
                      lane: Lane(engine: engine, tokenizer: tape()))
    }

    private func parkedPools(_ windows: [Int?], rows: Int) async throws {
        let first = try pools(windows)
        try await first.lane.attach(dir("live"))
        _ = try await first.lane.extend((1 ... Int32(rows)).map { id in id })
        try await first.lane.mark()
        try await first.lane.park(to: dir("chat"), meta: Data("meta".utf8))
    }

    private func reopened(_ windows: [Int?]) async throws -> Opened {
        let next = try pools(windows)
        _ = try await next.lane.resume(from: dir("chat"))
        next.lane.adopt([Int32](repeating: 0, count: next.engine.pos))
        try await next.lane.mark()
        return next
    }

    func testAWindowedPoolResumesTheRowsOfItsPark() async throws {
        try await parkedPools([nil, 4], rows: 16)
        let next = try await reopened([nil, 4])
        XCTAssertEqual(next.engine.held(0), Array(1 ... 16))
        XCTAssertEqual(next.engine.held(1).suffix(4), [13, 14, 15, 16])
    }

    func testAWindowedPoolThatEvictedPastTheParkDoesNotResume()
        async throws {
        try await parkedPools([nil, 4], rows: 16)
        let killed = try await reopened([nil, 4])
        for turn in 1 ... 2 {
            _ = try await killed.lane.extend(
                [Int32](repeating: Int32(100 * turn), count: 12))
            try await killed.lane.mark()
        }
        let stale = try? await reopened([nil, 4])
        XCTAssertNil(stale, "the window below row 16 reads "
            + "\(stale?.engine.held(1).suffix(4) ?? []) for 13 to 16")
        withExtendedLifetime(killed) {}
    }

    func testAPoolThatShiftedAfterTheParkDoesNotResume() async throws {
        try await parkedPools([nil], rows: 20)
        let killed = try await reopened([nil])
        let cut = await killed.lane.shift(keep: 2, count: 8)
        XCTAssertTrue(cut)
        let stale = try? await reopened([nil])
        XCTAssertNil(stale, "the rows of the park read "
                     + "\(stale?.engine.held(0) ?? [])")
        withExtendedLifetime(killed) {}
    }

    func testAStateWhosePoolFileIsGoneDoesNotResume() async throws {
        try await parkedPools([nil, 4], rows: 16)
        try FileManager.default.removeItem(
            at: dir("chat").appendingPathComponent("pool.0"))
        let torn = try? await reopened([nil, 4])
        XCTAssertNil(torn, "a pool with no file reads "
                     + "\(torn?.engine.held(0) ?? [])")
    }

    func testAnAttachThatFailsAtOnePoolLeavesNoPoolOnADirectory()
        async throws {
        let windows: [Int?] = [nil, nil, nil, nil]
        try await parkedPools(windows, rows: 16)
        let fm = FileManager.default
        let bad = dir("chat").appendingPathComponent("pool.3")
        let kept = dir("chat").appendingPathComponent("pool.0")
        try fm.removeItem(at: bad)
        try fm.createDirectory(at: bad, withIntermediateDirectories: true)
        let next = try pools(windows)
        try await next.lane.attach(dir("live"))
        let before = try Data(contentsOf: kept)
        let opened = try? await next.lane.resume(from: dir("chat"))
        XCTAssertNil(opened, "a pool file that is a folder was attached")
        let mapped = next.engine.stores.values.filter { pool in
            pool.attached
        }
        XCTAssertEqual(mapped.count, 0, "pools stay mapped after the throw")
        XCTAssertEqual(next.engine.pos, 0)
        _ = try await next.lane.extend([Int32](repeating: 7, count: 10))
        XCTAssertEqual(try Data(contentsOf: kept), before,
                       "a feed after the throw wrote a parked file")
        try await next.lane.park(to: dir("other"), meta: Data("meta".utf8))
        XCTAssertFalse(fm.fileExists(atPath: dir("other").path),
                       "the lane parked a directory that it does not hold")
    }

    func testAPoolThatTheParkDidNotHoldOpensEmpty() async throws {
        try await parkedPools([nil], rows: 16)
        let next = try await reopened([nil, nil])
        XCTAssertEqual(next.engine.held(0), Array(1 ... 16))
        XCTAssertEqual(next.engine.held(1), [])
    }
}
