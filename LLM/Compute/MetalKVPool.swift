import Foundation
import Metal

enum PoolError: Error {
    case open(String, Int32)
    case map(String, Int32)
    case write(String, Int32)
}

final class MetalKVPool {
    private let device: MTLDevice
    let P: Int
    let kvDim: Int
    let window: Int?
    let capacity: Int
    private(set) var kPages: [MTLBuffer] = []
    private(set) var vPages: [MTLBuffer] = []
    private(set) var len = 0
    static let maxPages = 2048   // must match KV_MAXP in the shader
    private(set) var kAddr: MTLBuffer
    private(set) var vAddr: MTLBuffer
    private var tombstone: MTLBuffer?
    private var fd: Int32 = -1
    private var base: UnsafeMutableRawPointer?
    private var touched = 0
    private var scratch: UnsafeMutableRawPointer?
    var starved: (() -> Void)?

    init(device: MTLDevice, P: Int, kvDim: Int, window: Int? = nil,
         capacity: Int = MetalKVPool.maxPages) {
        self.device = device
        self.P = P
        self.kvDim = kvDim
        self.window = window
        self.capacity = min(max(capacity, 1), MetalKVPool.maxPages)
        let bytes = MetalKVPool.maxPages * 8
        kAddr = device.makeBuffer(length: bytes, options: .storageModeShared)!
        vAddr = device.makeBuffer(length: bytes, options: .storageModeShared)!
    }

    deinit {
        detach()
        if let scratch { free(scratch) }
    }

    var pageBytes: Int { P * kvDim * MemoryLayout<Float16>.stride }
    var fileBytes: Int { 2 * capacity * pageBytes }
    var attached: Bool { base != nil }

    static func pagesFor(_ g: GGUF, P: Int) -> Int {
        let rows = ModelShape.trainedContext(g)
        return rows > 0 ? min(maxPages, (rows + P - 1) / P) : maxPages
    }

    func sync() {
        if let base { msync(base, fileBytes, MS_SYNC) }
    }

    private struct Written {
        var pages = 0
        var short = 0
        var fault: Int32 = 0
    }

    private func written(_ base: UnsafeMutableRawPointer,
                         to out: Int32) -> Written {
        var w = Written()
        if scratch == nil { scratch = malloc(pageBytes) }
        if let scratch {
            for i in kPages.indices where isLive(i) {
                for v in [false, true] {
                    let at = offset(i, v: v)
                    memcpy(scratch, base + at, pageBytes)
                    if pwrite(out, scratch, pageBytes, off_t(at))
                        == pageBytes {
                        w.pages += 1
                    } else {
                        w.short += 1
                        if w.fault == 0 { w.fault = errno }
                    }
                }
            }
        } else {
            w.short = 1
            w.fault = ENOMEM
        }
        if fsync(out) != 0 && w.fault == 0 { w.fault = errno }
        return w
    }

    func export(_ url: URL) throws {
        var fault: PoolError? = nil
        if let base {
            let out = open(url.path, O_RDWR | O_CREAT | O_TRUNC, 0o600)
            if out >= 0 {
                ftruncate(out, off_t(fileBytes))
                let w = written(base, to: out)
                close(out)
                if w.fault != 0 { fault = .write(url.path, w.fault) }
            } else {
                fault = .open(url.path, errno)
            }
        }
        if let fault { throw fault }
    }

    func writeBack() throws {
        var fault: PoolError? = nil
        if fd >= 0, let base {
            let w = written(base, to: fd)
            Diag.memory?("writeBack \(w.pages) page(s), \(w.short) short, "
                         + "errno \(w.fault)")
            if w.fault != 0 { fault = .write("the attached file", w.fault) }
        }
        if let fault { throw fault }
    }

    func attach(_ url: URL, first: Int = 0, len rows: Int = 0) throws {
        detach()
        let opened = open(url.path, O_RDWR | O_CREAT, 0o600)
        if opened < 0 { throw PoolError.open(url.path, errno) }
        if ftruncate(opened, off_t(fileBytes)) != 0 {
            let failed = errno
            close(opened)
            throw PoolError.open(url.path, failed)
        }
        let raw = mmap(nil, fileBytes, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_FILE, opened, 0)
        if raw == MAP_FAILED || raw == nil {
            let failed = errno
            close(opened)
            Diag.shared.report("[kv] mmap \(fileBytes >> 20) MB failed, "
                               + "errno \(failed): \(url.lastPathComponent)")
            throw PoolError.map(url.path, failed)
        }
        Diag.memory?("kv map \(fileBytes >> 20) MB, \(capacity) pages of "
                     + "\(pageBytes >> 10) KB")
        fd = opened
        base = raw
        let pages = (rows + P - 1) / P
        for i in 0..<pages {
            if i < first / P {
                kPages.append(zeroPage())
                vPages.append(zeroPage())
            } else {
                kPages.append(slice(i, v: false))
                vPages.append(slice(i, v: true))
            }
        }
        len = rows
        touched = rows
        refreshTable()
    }

    static let vmPage = 16384

    @_optimize(none)
    private static func mark(_ p: UnsafeMutableRawPointer) {
        p.storeBytes(of: p.load(as: UInt16.self), as: UInt16.self)
    }

    @discardableResult
    static func dirty(_ p: UnsafeMutableRawPointer, from: Int,
                      to: Int) -> Int {
        var marks = 0
        let base = Int(bitPattern: p)
        var off = from
        while off < to {
            mark(p + off)
            off = ((base + off) / vmPage + 1) * vmPage - base
            marks += 1
        }
        return marks
    }

    func touch() {
        let rowBytes = kvDim * MemoryLayout<Float16>.stride
        var row = min(touched, len)
        while row < len {
            let page = row / P
            let end = min(len, (page + 1) * P)
            if isLive(page) {
                let from = (row % P) * rowBytes
                let stop = (end - page * P) * rowBytes
                MetalKVPool.dirty(kPages[page].contents(), from: from,
                                  to: stop)
                MetalKVPool.dirty(vPages[page].contents(), from: from,
                                  to: stop)
            }
            row = end
        }
        touched = max(0, len - 1)
    }

    func attachTemp() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("kvpool-\(UUID().uuidString)")
        defer { unlink(url.path) }
        try attach(url)
    }

    func detach() {
        kPages = []
        vPages = []
        len = 0
        touched = 0
        if let base {
            munmap(base, fileBytes)
            self.base = nil
        }
        if fd >= 0 {
            close(fd)
            fd = -1
        }
    }

    private func offset(_ page: Int, v: Bool) -> Int {
        (v ? capacity + page : page) * pageBytes
    }

    private func slice(_ page: Int, v: Bool) -> MTLBuffer {
        if base == nil {
            do {
                try attachTemp()
            } catch {
                Diag.shared.report("[kv] cannot map \(fileBytes >> 20) MB: "
                                   + "\(error)")
            }
        }
        var out = zeroPage()
        if let base, page < capacity {
            let at = offset(page, v: v)
            var store = fstore_t(fst_flags: UInt32(F_ALLOCATEALL),
                                 fst_posmode: F_VOLPOSMODE,
                                 fst_offset: off_t(at),
                                 fst_length: off_t(pageBytes),
                                 fst_bytesalloc: 0)
            if fcntl(fd, F_PREALLOCATE, &store) < 0,
               errno == ENOSPC || errno == EDQUOT {
                starved?()
            }
            out = device.makeBuffer(
                bytesNoCopy: base + at, length: pageBytes,
                options: .storageModeShared, deallocator: nil)!
        } else {
            starved?()
        }
        return out
    }

    private func punch(_ page: Int) {
        for v in [false, true] {
            var hole = fpunchhole_t(fp_flags: 0, reserved: 0,
                                    fp_offset: off_t(offset(page, v: v)),
                                    fp_length: off_t(pageBytes))
            _ = fcntl(fd, F_PUNCHHOLE, &hole)
        }
    }

    private func zeroPage() -> MTLBuffer {
        if tombstone == nil {
            let page = device.makeBuffer(length: pageBytes,
                                         options: .storageModeShared)!
            memset(page.contents(), 0, page.length)
            tombstone = page
        }
        return tombstone!
    }

    func isLive(_ page: Int) -> Bool { kPages[page] !== tombstone }

    var livePages: Int { kPages.indices.filter(isLive).count }

    func evict(floor: Int) { evict(floors: [floor]) }

    func evict(floors: [Int]) {
        if let window, len > 0 {
            let lo2 = max(0, len - window)
            let hi2 = len - 1
            for i in kPages.indices where isLive(i) {
                let a = i * P
                let b = a + P - 1
                var kept = b >= lo2 && a <= hi2
                for floor in floors where !kept {
                    let lo = max(0, floor - window + 1)
                    let hi = floor - 1
                    kept = hi >= lo && b >= lo && a <= hi
                }
                if !kept {
                    kPages[i] = zeroPage()
                    vPages[i] = zeroPage()
                    punch(i)
                }
            }
            refreshTable()
        }
    }

    func live(below row: Int) -> Bool {
        var out = true
        if let window, row > 0, !kPages.isEmpty {
            let first = max(0, row - window + 1) / P
            let last = min((row - 1) / P, kPages.count - 1)
            out = first > last || (first...last).allSatisfy(isLive)
        }
        return out
    }

    func firstLive(below rows: Int) -> Int {
        var first = (rows + P - 1) / P
        while first > 0 && isLive(first - 1) { first -= 1 }
        precondition(live(below: rows), "the window below row \(rows) was "
                     + "evicted and the rows kept start at \(first * P)")
        return first * P
    }

    func tailForAppend() -> (k: MTLBuffer, v: MTLBuffer, slot: Int) {
        if len % P == 0 {
            let page = kPages.count
            kPages.append(slice(page, v: false))
            vPages.append(slice(page, v: true))
        }
        return (kPages[kPages.count - 1], vPages[vPages.count - 1], len % P)
    }
    func commitAppend() { len += 1 }

    func appendBatch(_ n: Int) {
        for _ in 0..<n { _ = tailForAppend(); commitAppend() }
        refreshTable()
    }

    func refreshTable() {
        let n = kPages.count
        precondition(n <= MetalKVPool.maxPages,
                     "KV context exceeds P * \(MetalKVPool.maxPages) positions")
        let ka = kAddr.contents().assumingMemoryBound(to: UInt64.self)
        let va = vAddr.contents().assumingMemoryBound(to: UInt64.self)
        for i in 0..<n { ka[i] = kPages[i].gpuAddress; va[i] = vPages[i].gpuAddress }
    }

    var residentPages: [MTLResource] { pages(rows: 0, len - 1) }

    var liveBytes: Int { 2 * livePages * pageBytes }

    var probe: String {
        var out = "empty"
        let page = (len - 1) / P
        if len > 0, isLive(page) {
            let rowBytes = kvDim * MemoryLayout<Float16>.stride
            let at = ((len - 1) % P) * rowBytes
            let k = kPages[page].contents()
                .assumingMemoryBound(to: UInt8.self) + at
            let v = vPages[page].contents()
                .assumingMemoryBound(to: UInt8.self) + at
            var sk = 0
            var sv = 0
            for i in 0..<rowBytes { sk += Int(k[i]); sv += Int(v[i]) }
            out = "row \(len - 1) k \(sk) v \(sv)"
        }
        return out
    }

    func pages(rows lo: Int, _ hi: Int) -> [MTLResource] {
        var out: [MTLResource] = []
        if !kPages.isEmpty, hi >= 0 {
            let first = max(0, lo) / P
            let last = min(hi / P, kPages.count - 1)
            if first <= last {
                for i in first...last {
                    precondition(isLive(i) || i >= capacity || !attached,
                                 "rows \(lo)...\(hi) read page \(i), which "
                                 + "was evicted; the range is the mask")
                    if isLive(i) {
                        out.append(kPages[i])
                        out.append(vPages[i])
                    }
                }
            }
        }
        return out
    }

    var pageCount: Int { kPages.count }
    var addressableLength: Int { kPages.count * P }
    var pageBytesTotal: Int { 2 * livePages * pageBytes }

    func truncate(to newLength: Int) {
        precondition(newLength <= kPages.count * P,
                     "truncate to \(newLength) over \(kPages.count) pages: "
                     + "a bookmark cannot be restored across a reset")
        len = newLength
        touched = min(touched, newLength)
        let need = (newLength + P - 1) / P
        while kPages.count > need { kPages.removeLast(); vPages.removeLast() }
        if newLength % P != 0, !isLive(newLength / P) {
            kPages[newLength / P] = slice(newLength / P, v: false)
            vPages[newLength / P] = slice(newLength / P, v: true)
            refreshTable()
        }
    }

    static func encodeShift(_ f: MetalEnc, _ pools: [MetalKVPool],
                            keep: Int, count: Int, rope: KVRope,
                            scratch: MTLBuffer, _ area: ArgArea) {
        precondition(f.sync.concurrent, "kv_shift: the scatter reads what the "
                     + "gather wrote, so it needs the barrier of a "
                     + "concurrent encoder")
        var s = Sheet.loose(f.ctx)
        for p in pools {
            Emit.shift(&s.g, &s.w, p, keep: keep, count: count, rope: rope,
                       scratch: scratch)
        }
        s.run(f, area, owner: "the shift")
    }

    func shiftScratch(rows: Int) -> MTLBuffer {
        device.makeBuffer(length: 2 * max(rows, 1) * kvDim
                              * MemoryLayout<Float16>.stride,
                          options: .storageModeShared)!
    }

    struct Snapshot: Sendable {
        let len: Int
        let tail: (k: Data, v: Data)?
    }

    func snapshot() -> Snapshot { snapshot(at: len) }

    func snapshot(at rows: Int) -> Snapshot {
        var k = Data()
        var v = Data()
        let tail = (rows % P) * kvDim * MemoryLayout<Float16>.stride
        if rows % P != 0, rows / P < kPages.count {
            k = Data(bytes: kPages[rows / P].contents(), count: tail)
            v = Data(bytes: vPages[rows / P].contents(), count: tail)
        }
        return Snapshot(len: rows, tail: (k, v))
    }

    func restore(_ s: Snapshot) {
        if let tail = s.tail {
            remap(s.len, tail.k, tail.v)
        } else {
            truncate(to: min(s.len, addressableLength))
        }
    }

    private func remap(_ rows: Int, _ kTail: Data, _ vTail: Data) {
        let need = (rows + P - 1) / P
        while kPages.count > need { kPages.removeLast(); vPages.removeLast() }
        while kPages.count < need {
            let page = kPages.count
            kPages.append(slice(page, v: false))
            vPages.append(slice(page, v: true))
        }
        len = rows
        touched = min(touched, rows)
        if !kTail.isEmpty {
            kTail.withUnsafeBytes { raw in
                _ = memcpy(kPages[len / P].contents(), raw.baseAddress!,
                           raw.count)
            }
            vTail.withUnsafeBytes { raw in
                _ = memcpy(vPages[len / P].contents(), raw.baseAddress!,
                           raw.count)
            }
        }
        refreshTable()
    }
}

struct ParkRows {
    let pos: Int
    let rows: [Int: (first: Int, len: Int)]
    let marks: [Int]

    static func spans(_ r: inout StateBytes.Reader) -> ParkRows {
        let at = r.int()
        let rows = StateBytes.keyed(&r) { r in (first: r.int(), len: r.int()) }
        return ParkRows(pos: at, rows: rows, marks: [])
    }

    static func header(_ pos: Int, _ kv: [Int: MetalKVPool]) -> Data {
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, pos)
        var lens: [Int: Int] = [:]
        for (il, pool) in kv { lens[il] = pool.len }
        StateBytes.putKeyed(&out, lens) { out, il, len in
            StateBytes.putInt(&out, kv[il]!.firstLive(below: len))
            StateBytes.putInt(&out, len)
        }
        return out
    }
}

protocol Parked: AnyObject {
    var stores: [Int: MetalKVPool] { get }
    func parkHeader() -> Data
    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows?
    func adopt(_ parked: ParkRows?)
    func detached()
}

enum Park {

    static func attach<E: Parked>(_ e: E, _ dir: URL) throws {
        var got: ParkRows? = nil
        let url = PagedStore.state(dir)
        if let data = try? Data(contentsOf: url, options: .mappedIfSafe) {
            got = StateBytes.read(data) { r in e.parkLoad(&r) } ?? nil
        }
        let rows = got?.rows ?? [:]
        let lost = e.stores.keys.first { key in
            (rows[key]?.len ?? 0) > 0
                && access(PagedStore.file(dir, key).path, F_OK) != 0
        }
        do {
            if let lost {
                throw PoolError.open(PagedStore.file(dir, lost).path, ENOENT)
            }
            for (key, pool) in e.stores {
                let row = rows[key] ?? (first: 0, len: 0)
                try pool.attach(PagedStore.file(dir, key), first: row.first,
                                len: row.len)
            }
        } catch {
            detach(e)
            throw error
        }
        e.adopt(got)
    }

    static func export<E: Parked>(_ e: E, _ dir: URL) throws {
        try PagedStore.export(e.stores, header: e.parkHeader(), to: dir)
    }

    static func flush<E: Parked>(_ e: E, _ dir: URL) throws {
        try PagedStore.flush(e.stores, header: e.parkHeader(), to: dir)
    }

    static func detach<E: Parked>(_ e: E) {
        for (_, pool) in e.stores { pool.detach() }
        e.detached()
    }
}

enum PagedStore {

    static func file(_ dir: URL, _ key: Int) -> URL {
        dir.appendingPathComponent("pool.\(key)")
    }

    static func state(_ dir: URL) -> URL {
        dir.appendingPathComponent("state")
    }

    static func export(_ pools: [Int: MetalKVPool], header: Data,
                       to dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        for (key, pool) in pools { try pool.export(file(dir, key)) }
        try header.write(to: state(dir), options: .atomic)
    }

    static func flush(_ pools: [Int: MetalKVPool], header: Data,
                      to dir: URL) throws {
        for (_, pool) in pools { try pool.writeBack() }
        try header.write(to: state(dir), options: .atomic)
    }

    typealias Held = [Int: MetalKVPool.Snapshot]

    static func snapshot(_ pools: [Int: MetalKVPool],
                         tails: Bool = true) -> Held {
        pools.mapValues { pool in
            tails ? pool.snapshot()
                  : MetalKVPool.Snapshot(len: pool.len, tail: nil)
        }
    }

    static func holds(_ pools: [Int: MetalKVPool], _ held: Held) -> Bool {
        held.allSatisfy { key, s in
            pools[key].map { pool in
                pool.len >= s.len && pool.live(below: s.len)
            } ?? false
        }
    }

    @discardableResult
    static func restore(_ pools: [Int: MetalKVPool], _ held: Held,
                        at position: Int) -> Int {
        held.reduce(position) { least, item in
            let pool = pools[item.key]!
            pool.restore(item.value)
            return min(least, pool.len)
        }
    }

    static func cut(_ pools: [Int: MetalKVPool], to position: Int) {
        for (_, pool) in pools { pool.truncate(to: position) }
    }

    static func bytes(_ pools: [Int: MetalKVPool]) -> Int {
        pools.values.reduce(0) { sum, pool in sum + pool.liveBytes }
    }

    static func page(_ pools: [Int: MetalKVPool]) -> Int {
        pools.values.reduce(0) { sum, pool in
            sum + 2 * pool.P * pool.kvDim * MemoryLayout<Float16>.stride
        }
    }

    static func cost(_ pools: [Int: MetalKVPool]) -> MemoryCost {
        let wide = 2 * MemoryLayout<Float16>.stride
        let rows = pools.values.map { pool in
            (each: pool.kvDim * wide, window: pool.window)
        }
        return MemoryCost(
            row: rows.reduce(0) { sum, pool in
                sum + (pool.window == nil ? pool.each : 0)
            },
            fixed: rows.reduce(0) { sum, pool in
                sum + 2 * (pool.window ?? 0) * pool.each
            })
    }

    static func putLens(_ out: inout Data, _ pools: [Int: MetalKVPool]) {
        var lens: [Int: Int] = [:]
        for (key, pool) in pools { lens[key] = pool.len }
        StateBytes.putKeyed(&out, lens) { out, _, len in
            StateBytes.putInt(&out, len)
        }
    }

    static func readLens(_ r: inout StateBytes.Reader)
        -> [Int: (first: Int, len: Int)] {
        StateBytes.keyed(&r) { r in (first: 0, len: r.int()) }
    }

    static func fill(_ b: MTLBuffer, _ src: UnsafeRawBufferPointer) -> Bool {
        let fits = src.count == b.length
        if fits { _ = memcpy(b.contents(), src.baseAddress!, src.count) }
        return fits
    }
}
