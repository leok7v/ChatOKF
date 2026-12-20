import Metal
import XCTest
@testable import LLM

final class MetalKVPoolTests: XCTestCase {

    private func device() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        return device
    }

    private func pool(window: Int?, kvDim: Int = 8) throws -> MetalKVPool {
        let p = MetalKVPool(device: try device(), P: 4, kvDim: kvDim,
                            window: window, capacity: 16)
        try p.attachTemp()
        return p
    }

    private func row(_ b: MTLBuffer, _ slot: Int, _ kvDim: Int)
        -> UnsafeMutablePointer<Float16> {
        b.contents().assumingMemoryBound(to: Float16.self) + slot * kvDim
    }

    private func allocated(_ url: URL) -> Int {
        var s = stat()
        return stat(url.path, &s) == 0 ? Int(s.st_blocks) * 512 : 0
    }

    func testEvictionKeepsTheWindowAndTheFloorsWindow() throws {
        let fresh = try pool(window: 4)
        fresh.appendBatch(20)
        fresh.evict(floor: 0)
        XCTAssertEqual(fresh.livePages, 1, "rows 16 to 19 are the window")
        XCTAssertEqual(fresh.pages(rows: 16, 19).count, 2)
        XCTAssertFalse(fresh.isLive(0))
        XCTAssertEqual(fresh.pageBytesTotal, 2 * 4 * 8 * 2)
        let p = try pool(window: 4)
        p.appendBatch(24)
        p.evict(floor: 10)
        XCTAssertEqual(p.pages(rows: 7, 9).count, 4,
                       "rows 7 to 9 are what a rewind to 10 attends over")
        XCTAssertFalse(p.isLive(3))
        XCTAssertEqual(p.livePages, 3)
        p.truncate(to: 10)
        XCTAssertEqual(p.len, 10)
        _ = p.tailForAppend()
        p.commitAppend()
        XCTAssertEqual(p.len, 11)
        XCTAssertEqual(p.firstLive(below: 11), 4)
        let full = try pool(window: nil)
        full.appendBatch(20)
        full.evict(floor: 0)
        XCTAssertEqual(full.livePages, 5, "a full pool never evicts")
        XCTAssertEqual(full.residentPages.count, 10)
    }

    func testEvictionKeepsTheWindowOfEachFloor() throws {
        let p = try pool(window: 4)
        p.appendBatch(40)
        p.evict(floors: [10, 22])
        XCTAssertEqual(p.pages(rows: 7, 9).count, 4)
        XCTAssertEqual(p.pages(rows: 19, 21).count, 4)
        XCTAssertEqual(p.pages(rows: 36, 39).count, 2)
        XCTAssertFalse(p.isLive(0))
        XCTAssertFalse(p.isLive(3))
        XCTAssertFalse(p.isLive(7))
        XCTAssertEqual(p.livePages, 5)
    }

    func testARowWhoseWindowWasEvictedIsNotLive() throws {
        let p = try pool(window: 4)
        p.appendBatch(40)
        p.evict(floors: [22])
        XCTAssertTrue(p.live(below: 22), "rows 19 to 21 are kept")
        XCTAssertTrue(p.live(below: 40), "rows 37 to 39 are the window")
        XCTAssertFalse(p.live(below: 10), "rows 7 to 9 were evicted")
        XCTAssertFalse(p.live(below: 30), "row 27 was evicted")
        XCTAssertTrue(p.live(below: 0))
        XCTAssertTrue(p.live(below: 400), "past the pool is the clamp's")
        let full = try pool(window: nil)
        full.appendBatch(40)
        full.evict(floors: [22])
        XCTAssertTrue(full.live(below: 10), "a full pool never evicts")
    }

    func testTheKeptRowsOfAParkStartAboveAnOldFloor() throws {
        let p = try pool(window: 4)
        p.appendBatch(40)
        p.evict(floors: [10])
        XCTAssertTrue(p.isLive(1), "the old floor keeps its window")
        XCTAssertFalse(p.isLive(5))
        XCTAssertEqual(p.firstLive(below: 40), 36,
                       "a parked state is the last run of pages alone")
    }

    func testAttachFromARowLeavesZeroPagesBelow() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv_\(UUID().uuidString)")
        let p = MetalKVPool(device: try device(), P: 4, kvDim: 8,
                            window: 4, capacity: 16)
        try p.attach(url, first: 8, len: 14)
        XCTAssertEqual(p.len, 14)
        XCTAssertEqual(p.pageCount, 4)
        XCTAssertEqual(p.livePages, 2)
        XCTAssertEqual(p.firstLive(below: 14), 8)
        XCTAssertFalse(p.isLive(0) || p.isLive(1))
        p.detach()
        try? FileManager.default.removeItem(at: url)
    }

    func testARoundTripThroughTheFileFindsTheRows() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv_\(UUID().uuidString)")
        let p = MetalKVPool(device: try device(), P: 4, kvDim: 8,
                            window: nil, capacity: 16)
        try p.attach(url)
        p.appendBatch(6)
        for r in 0..<6 {
            row(p.kPages[r / 4], r % 4, 8)[3] = Float16(r) + 0.5
            row(p.vPages[r / 4], r % 4, 8)[5] = Float16(r) - 0.25
        }
        p.detach()
        let q = MetalKVPool(device: try device(), P: 4, kvDim: 8,
                            window: nil, capacity: 16)
        try q.attach(url, len: 6)
        XCTAssertEqual(q.len, 6)
        XCTAssertEqual(q.pageCount, 2)
        XCTAssertEqual(q.livePages, 2)
        XCTAssertEqual(Float(row(q.kPages[1], 1, 8)[3]), 5.5)
        XCTAssertEqual(Float(row(q.vPages[0], 2, 8)[5]), 1.75)
        q.detach()
        try? FileManager.default.removeItem(at: url)
    }

    func testAnEvictedPageIsPunchedOutOfTheFile() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv_\(UUID().uuidString)")
        let p = MetalKVPool(device: try device(), P: 4, kvDim: 2048,
                            window: 4, capacity: 8)
        try p.attach(url)
        p.appendBatch(20)
        for i in 0..<5 {
            row(p.kPages[i], 0, 2048)[0] = 1
            row(p.vPages[i], 0, 2048)[0] = 1
        }
        p.sync()
        let before = allocated(url)
        p.evict(floor: 0)
        XCTAssertEqual(p.livePages, 1)
        let after = allocated(url)
        try XCTSkipIf(before == 0, "this volume accounts no file blocks")
        XCTAssertLessThan(after, before, "eviction returned no blocks")
        XCTAssertNotEqual(Float(row(p.kPages[4], 0, 2048)[0]), 0,
                          "the window page was lost")
        p.detach()
        try? FileManager.default.removeItem(at: url)
    }

    private func temporaries() throws -> Set<String> {
        let dir = FileManager.default.temporaryDirectory.path
        return Set(try FileManager.default.contentsOfDirectory(atPath: dir)
            .filter { name in name.hasPrefix("kvpool-") })
    }

    func testATemporaryPoolWorksAndLeavesNoFileInTheFolder() throws {
        let before = try temporaries()
        let p = try pool(window: 4, kvDim: 2048)
        p.appendBatch(8)
        row(p.kPages[0], 0, 2048)[0] = 1
        row(p.vPages[1], 3, 2048)[7] = 2.5
        p.sync()
        p.evict(floor: 0)
        p.appendBatch(4)
        row(p.kPages[2], 3, 2048)[5] = 3.5
        p.sync()
        XCTAssertFalse(p.isLive(0))
        XCTAssertEqual(p.livePages, 2)
        XCTAssertEqual(Float(row(p.vPages[1], 3, 2048)[7]), 2.5)
        XCTAssertEqual(Float(row(p.kPages[2], 3, 2048)[5]), 3.5)
        XCTAssertEqual(try temporaries().subtracting(before), [],
                       "a live pool keeps a name in the temporary folder")
    }

    func testAGPUWriteReachesTheFileAfterAWriteBack() throws {
        let device = try device()
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("no command queue")
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv_\(UUID().uuidString)")
        let p = MetalKVPool(device: device, P: 4, kvDim: 2048,
                            window: nil, capacity: 8)
        try p.attach(url)
        p.appendBatch(8)
        let cb = queue.makeCommandBuffer()!
        let blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: p.kPages[1], range: 0 ..< p.pageBytes, value: 0x5A)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        p.touch()
        try p.writeBack()
        let h = try FileHandle(forReadingFrom: url)
        try h.seek(toOffset: UInt64(p.pageBytes + 1000))
        let byte = try h.read(upToCount: 1)
        try h.close()
        XCTAssertEqual(byte, Data([0x5A]), "the GPU write did not reach the file")
        p.detach()
        try? FileManager.default.removeItem(at: url)
    }

    func testEachMemoryPageOfARangeOfRowsIsMarked() {
        let vm = MetalKVPool.vmPage
        let room = UnsafeMutableRawPointer.allocate(byteCount: 5 * vm,
                                                    alignment: vm)
        memset(room, 0, 5 * vm)
        for lead in [0, 4096, vm - 2] {
            for (from, to) in [(0, 2 * vm - 100), (100, 3 * vm),
                               (vm, vm + 2)] {
                let first = (lead + from) / vm
                let last = (lead + to - 1) / vm
                XCTAssertEqual(
                    MetalKVPool.dirty(room + lead, from: from, to: to),
                    last - first + 1,
                    "bytes \(from) to \(to) of a page \(lead) bytes into a "
                    + "memory page")
            }
        }
        room.deallocate()
    }

    func testTheCostOfThePoolsIsARowOfEachFullPoolAndTwoWindows() throws {
        let pools = [0: try pool(window: nil), 1: try pool(window: 4),
                     2: try pool(window: nil, kvDim: 16)]
        let cost = PagedStore.cost(pools)
        XCTAssertEqual(cost, MemoryCost(row: (8 + 16) * 4,
                                        fixed: 2 * 4 * 8 * 4))
        XCTAssertEqual(cost.most(cost.fixed + 96 * 1000), 1000)
        XCTAssertEqual(cost.most(0), 0)
        XCTAssertEqual(MemoryCost(row: 0, fixed: 5).most(9), Int.max)
    }

    func testAnExportThatCannotWriteThrows() throws {
        let p = try pool(window: nil)
        p.appendBatch(6)
        let nowhere = FileManager.default.temporaryDirectory
            .appendingPathComponent("no-dir-\(UUID().uuidString)")
            .appendingPathComponent("pool.0")
        XCTAssertThrowsError(try p.export(nowhere))
    }

    func testASnapshotRestoresARewrittenTail() throws {
        let p = try pool(window: nil)
        p.appendBatch(6)
        row(p.kPages[1], 1, 8)[0] = 1
        row(p.vPages[1], 1, 8)[0] = 1
        let s = p.snapshot()
        p.truncate(to: 4)
        p.appendBatch(2)
        row(p.kPages[1], 1, 8)[0] = 2
        row(p.vPages[1], 1, 8)[0] = 2
        p.restore(s)
        XCTAssertEqual(p.len, 6)
        XCTAssertEqual(Float(row(p.kPages[1], 1, 8)[0]), 1)
        XCTAssertEqual(Float(row(p.vPages[1], 1, 8)[0]), 1)
        p.truncate(to: 0)
        p.restore(s)
        XCTAssertEqual(p.pageCount, 2, "a restore past a reset remaps")
        XCTAssertEqual(Float(row(p.kPages[1], 1, 8)[0]), 1)
    }

    func testAMarkOfThePoolsComesBackAndAMarkAboveACutIsNotHeld() throws {
        let pools = [0: try pool(window: nil), 1: try pool(window: 4)]
        for (_, p) in pools { p.appendBatch(6) }
        row(pools[0]!.kPages[1], 1, 8)[0] = 1
        let whole = PagedStore.snapshot([0: pools[0]!])
        let lens = PagedStore.snapshot(pools, tails: false)
        XCTAssertTrue(lens.values.allSatisfy { s in s.tail == nil })
        for (_, p) in pools { p.appendBatch(3) }
        XCTAssertTrue(PagedStore.holds(pools, lens))
        XCTAssertEqual(PagedStore.restore(pools, lens, at: 6), 6)
        XCTAssertEqual(pools.values.map { p in p.len }, [6, 6])
        PagedStore.cut(pools, to: 5)
        XCTAssertFalse(PagedStore.holds(pools, lens),
                       "a mark above the rows of a pool is held")
        row(pools[0]!.kPages[1], 1, 8)[0] = 2
        PagedStore.restore(pools, whole, at: 6)
        XCTAssertEqual(Float(row(pools[0]!.kPages[1], 1, 8)[0]), 1,
                       "the rows of the tail did not come back")
        for (_, p) in pools { p.appendBatch(40) }
        pools[1]!.evict(floor: 0)
        XCTAssertFalse(PagedStore.holds(pools, lens),
                       "a mark over a released window is held")
        PagedStore.cut(pools, to: 0)
        XCTAssertEqual(PagedStore.restore(pools, lens, at: 6), 0,
                       "lengths alone bring no row back")
    }

    static func context() throws -> MetalContext {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        let w = try GGUFWriter(path: path, alignment: 32)
        w.meta("general.architecture", .string("qwen35"))
        w.declare("token_embd.weight", dims: [32, 4], type: .f32)
        w.finishHeader()
        let zeros = [Float](repeating: 0, count: 128)
        try zeros.withUnsafeBytes { raw in
            try w.append(raw, expecting: "token_embd.weight")
        }
        try w.close()
        return try MetalContext(GGUF(path: path))
    }

    private func run(_ ctx: MetalContext, _ body: (MetalEnc) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        body(MetalEnc(ctx: ctx, e: e, concurrent: true))
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    private func fill(_ n: Int, seed: UInt64) -> [Float] {
        var s = seed &* 0x9E37_79B9_7F4A_7C15
        return (0 ..< n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(UInt32(truncatingIfNeeded: s >> 33))
                / Float(UInt32.max) * 2 - 1
        }
    }

    private func roped(_ ctx: MetalContext, _ raw: [Float], _ r: KVRope,
                       at: Int) -> MTLBuffer {
        let x = ctx.makeF32(raw)
        let heads = r.kvDim / r.headDim, rows = raw.count / r.kvDim
        run(ctx) { f in
            f.row(.ropeBatch, [x],
                  [r.headDim, heads, r.nRot, Kernels.bits(r.base), at, rows],
                  grid: rows * heads * (r.nRot / 2))
        }
        return x
    }

    private struct Drift {
        var k: Float = 0
        var v: Float = 0
        var head: Float = 0
    }

    private func drift(_ p: MetalKVPool, keep: Int, kept: [Float],
                       fresh: MTLBuffer, v: [Float], from: Int) -> Drift {
        let d = p.kvDim
        let want = fresh.f32(fresh.length / 4)
        var out = Drift()
        for r in 0 ..< p.len {
            let k = row(p.kPages[r / p.P], r % p.P, d)
            let vr = row(p.vPages[r / p.P], r % p.P, d)
            for c in 0 ..< d {
                let moved = r - keep + from
                if r < keep {
                    out.head = max(out.head,
                                   abs(Float(k[c]) - kept[r * d + c]))
                } else {
                    let w = Float(Float16(want[(r - keep) * d + c]))
                    out.k = max(out.k, abs(Float(k[c]) - w))
                    out.v = max(out.v, abs(Float(vr[c])
                        - Float(Float16(v[moved * d + c]))))
                }
            }
        }
        return out
    }

    func testAShiftTurnsTheMovedKeysToTheirNewPositions() throws {
        try XCTSkipUnless(MetalContext.supported,
                          "the shift runs Metal kernels, and this GPU cannot")
        let ctx = try MetalKVPoolTests.context()
        let rope = KVRope(kvDim: 1024, headDim: 256, nRot: 64,
                          base: 10_000_000)
        let d = rope.kvDim
        let len = 700, keep = 37, count = 450
        let k = fill(len * d, seed: 1)
        let v = fill(len * d, seed: 2)
        let p = MetalKVPool(device: ctx.device, P: 16, kvDim: d,
                            capacity: 64)
        try p.attachTemp()
        p.appendBatch(len)
        let kb = roped(ctx, k, rope, at: 0)
        let vb = ctx.makeF32(v)
        run(ctx) { f in
            f.kvAppendBatch(kCurN: kb, vCurN: vb, kAddr: p.kAddr,
                            vAddr: p.vAddr, pages: p.residentPages,
                            kvDim: d, basePos: 0, P: p.P, N: len)
        }
        let kept = (0 ..< keep * d).map { i in
            Float(Float16(kb.f32(keep * d)[i]))
        }
        let scratch = p.shiftScratch(rows: len - keep - count)
        run(ctx) { f in
            MetalKVPool.encodeShift(f, [p], keep: keep, count: count,
                                    rope: rope, scratch: scratch,
                                    ArgArea(ctx))
        }
        p.truncate(to: len - count)
        let fresh = roped(ctx, Array(k[((keep + count) * d)...]), rope,
                          at: keep)
        let got = drift(p, keep: keep, kept: kept, fresh: fresh, v: v,
                        from: keep + count)
        print("kv shift drift: k \(got.k) v \(got.v) head \(got.head)")
        XCTAssertEqual(p.len, len - count)
        XCTAssertEqual(got.head, 0, "a row before the cut moved")
        XCTAssertEqual(got.v, 0, "a moved value row changed")
        XCTAssertLessThan(got.k, 2e-3,
                          "a moved key is not the key at its new position")
    }
}
