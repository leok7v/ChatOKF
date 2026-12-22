import Foundation

package enum GGUFType: Int32 {
    case f32 = 0, f16 = 1
    case q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8, q8_1 = 9
    case q2k = 10, q3k = 11, q4k = 12, q5k = 13, q6k = 14, q8k = 15
    case iq2_xxs = 16, iq2_xs = 17, iq3_xxs = 18
    case iq1_s = 19
    case iq4_nl = 20, iq3_s = 21, iq2_s = 22, iq4_xs = 23
    case iq1_m = 29
    case bf16 = 30
    case nvfp4 = 40
    case q1_0 = 41         // PrismML 1-bit, 128/block, 18 bytes
    case q2_0 = 42         // PrismML ternary, 128/block, 34 bytes
    case pq2_0 = 142
    case ptq1_0 = 143
    case q2_64 = 1042
}

enum GGUFValue {
    case int(Int64)
    case double(Double)
    case string(String)
    case ints([Int64])
    case doubles([Double])
    case stringTable(offset: Int, count: Int)
    case bool(Bool)
}

struct GGUFStringTable {
    let base: UnsafeRawPointer
    let count: Int

    func forEach(_ body: (Int, UnsafeRawBufferPointer) -> Void) {
        var at = 0
        for _ in 0..<count {
            let n = Int((base + at).loadUnaligned(as: UInt64.self))
            body(at, UnsafeRawBufferPointer(start: base + at + 8, count: n))
            at += 8 + n
        }
    }

    func decoded() -> [String] {
        var out: [String] = []
        out.reserveCapacity(count)
        forEach { _, bytes in
            out.append(String(decoding: bytes, as: UTF8.self))
        }
        return out
    }
}

package struct GGUFTensor {
    package let name: String
    package let dims: [Int]
    package let type: GGUFType
    let base: UnsafeRawPointer
    package let byteCount: Int

    var count: Int { dims.reduce(1, *) }
}

package final class GGUF {
    private let mapping: MappedFile
    let file: String
    let meta: [String: GGUFValue]
    package let tensors: [String: GGUFTensor]

    var map: UnsafeRawPointer { mapping.base }
    var mapSize: Int { mapping.size }

    package init(path: String) throws {
        let mapped = try MappedFile(path: path) { failure in
            GGUFErr.io(failure)
        }
        mapping = mapped
        file = URL(fileURLWithPath: path).lastPathComponent
        let hidden = GGUF.hides.names(path)
        let map = mapped.base
        let head = try GGUF.header(mapped)
        meta = head.meta.filter { pair in !hidden.contains(pair.key) }
        let raws = head.raws
        let alignment = head.alignment
        let dataStart = head.dataStart
        q2Block = GGUF.q2Block(raws.map { r in (r.off, r.dims.reduce(1, *),
                                                r.type) },
                               end: mapped.size - dataStart,
                               alignment: alignment)

        var tensors: [String: GGUFTensor] = [:]
        tensors.reserveCapacity(raws.count)
        for r in raws where !hidden.contains(r.name) {
            let upstream = r.type == GGUFType.q2_0.rawValue && q2Block == 64
            let found = upstream ? .q2_64 : GGUFType(rawValue: r.type)
            if found == nil {
                throw GGUFErr.parse("unknown ggml type \(r.type) for \(r.name)")
            }
            let ty = found!
            let n = r.dims.reduce(1, *)
            let bytes = GGUF.rowByteCount(ty, n)
            if dataStart + r.off + bytes > mapped.size {
                throw GGUFErr.parse("\(r.name) ends past the end of the "
                                    + "file, which is cut short")
            }
            tensors[r.name] = GGUFTensor(
                name: r.name, dims: r.dims, type: ty,
                base: map + dataStart + r.off, byteCount: bytes)
        }
        self.tensors = tensors
    }

    let q2Block: Int

    private static func header(_ mapped: MappedFile) throws -> Header {
        var c = Cursor(base: mapped.base, limit: mapped.size)
        if c.u32() != 0x4655_4747 { c.fail("bad magic") }
        _ = c.u32()
        let nTensors = c.count()
        let nKV = c.count()
        var out = Header()
        var read = 0
        while read < nKV && c.fault == nil {
            let key = c.str()
            let v = c.value()
            if key == "general.alignment", case let .int(a) = v {
                out.alignment = Int(a)
            }
            out.meta[key] = v
            read += 1
        }
        while out.raws.count < nTensors && c.fault == nil {
            out.raws.append(c.raw())
        }
        if out.alignment < 1 || out.alignment > mapped.size {
            c.fail("an alignment of \(out.alignment)")
        }
        let a = max(min(out.alignment, mapped.size), 1)
        out.dataStart = (c.pos + a - 1) / a * a
        let failed = c.fault.map { why in
            Result<Header, Error>.failure(GGUFErr.parse(why))
        }
        return try (failed ?? .success(out)).get()
    }

    static func elements(_ dims: [Int], most: Int) -> Int? {
        var n: Int? = 1
        for d in dims {
            let m = n.map { v in v.multipliedReportingOverflow(by: d) }
            n = m.flatMap { r in
                r.overflow || r.partialValue > most ? nil : r.partialValue
            }
        }
        return n
    }

    static func q2Block(_ raws: [(off: Int, n: Int, type: Int32)],
                        end: Int, alignment: Int) -> Int {
        let sorted = raws.sorted { a, b in a.off < b.off }
        var out = 128
        var found = false
        for (i, r) in sorted.enumerated()
        where !found && r.type == GGUFType.q2_0.rawValue
            && r.n / 64 > alignment {
            let gap = i + 1 < sorted.count ? sorted[i + 1].off - r.off
                                           : end - r.off
            let upstream = r.n / 64 * 18
            out = gap >= upstream && gap < upstream + alignment ? 64 : 128
            found = true
        }
        return out
    }

    static func rowByteCount(_ ty: GGUFType, _ n: Int) -> Int {
        switch ty {
        case .f32:  return n * 4
        case .f16, .bf16: return n * 2
        case .q2_0: return n / 128 * 34
        case .q2_64: return n / 64 * 18
        case .ptq1_0: return n / 128 * PTQ1_0.blockBytes
        case .pq2_0: return n / 128 * 34
        case .q2k: return n / 256 * 84
        case .q3k: return n / 256 * 110
        case .q4k: return n / 256 * 144
        case .q5k: return n / 256 * 176
        case .q6k: return n / 256 * 210
        case .q8k: return n / 256 * 292
        case .iq2_xxs: return n / 256 * 66
        case .iq2_xs: return n / 256 * 74
        case .iq2_s: return n / 256 * 82
        case .iq3_xxs: return n / 256 * 98
        case .iq3_s: return n / 256 * 110
        case .iq4_xs: return n / 256 * 136
        case .iq4_nl: return n / 32 * 18
        case .iq1_s: return n / 256 * 50
        case .iq1_m: return n / 256 * 56
        case .q1_0: return n / 128 * 18
        case .nvfp4: return n / NVFP4.qk * NVFP4.blockBytes
        case .q4_0: return n / 32 * 18
        case .q4_1: return n / 32 * 20
        case .q5_0: return n / 32 * 22
        case .q5_1: return n / 32 * 24
        case .q8_0: return n / 32 * 34
        case .q8_1: return n / 32 * 36
        }
    }

    package func int(_ k: String) -> Int? {
        switch meta[k] {
        case let .int(v): Int(v)
        default: nil
        }
    }

    func double(_ k: String) -> Double? {
        switch meta[k] {
        case let .double(v): v
        case let .int(v): Double(v)
        default: nil
        }
    }

    // A writer may store a flag as GGUF bool OR int; a bool key read through
    // `int` comes back nil and looks absent.
    func bool(_ k: String) -> Bool? {
        switch meta[k] {
        case let .bool(v): v
        case let .int(v): v != 0
        default: nil
        }
    }

    func ints(_ k: String) -> [Int]? {
        switch meta[k] {
        case let .ints(v): v.map(Int.init)
        default: nil
        }
    }

    func doubles(_ k: String) -> [Double]? {
        switch meta[k] {
        case let .doubles(v): v
        default: nil
        }
    }

    func string(_ k: String) -> String? {
        switch meta[k] {
        case let .string(v): v
        default: nil
        }
    }

    func strings(_ k: String) -> [String]? {
        stringTable(k)?.decoded()
    }

    func stringTable(_ k: String) -> GGUFStringTable? {
        switch meta[k] {
        case let .stringTable(offset, count):
            GGUFStringTable(base: map + offset, count: count)
        default: nil
        }
    }

    // MADV_RANDOM over the table's pages: the default read-ahead clusters are
    // right for a weight walked end to end, wrong for a row-at-a-time gather.
    func gathered(_ t: GGUFTensor) { advise(t, GGUF.gatherAdvice) }

    static let gatherAdvice: Int32 = {
        let asked = Flags.value("gather-hint") ?? ""
        let named: [String: Int32] = [
            "random": MADV_RANDOM, "normal": MADV_NORMAL,
            "sequential": MADV_SEQUENTIAL, "willneed": MADV_WILLNEED,
        ]
        return named[asked] ?? MADV_RANDOM
    }()

    package func advise(_ t: GGUFTensor, _ advice: Int32) {
        let page = Int(getpagesize())
        let from = (t.base - map) / page * page
        let upto = min((t.base - map + t.byteCount + page - 1) / page * page,
                       mapSize)
        _ = madvise(UnsafeMutableRawPointer(mutating: map + from),
                    upto - from, advice)
    }

    func readByEveryToken(drafting: Bool) -> [GGUFTensor] {
        let untied = tensors["output.weight"] != nil
        return tensors.values.filter { t in
            let gathered = t.name == "per_layer_token_embd.weight"
                || (untied && t.name == "token_embd.weight")
            return ModelShape.tower(of: t.name) == "text" && !gathered
                && (drafting || !ModelShape.drafter(t.name))
        }
    }

    private var pageSink: UInt8 = 0

    func fault(_ picked: [GGUFTensor]) -> Int {
        let page = Int(getpagesize())
        let spans = picked.map { t in
            (from: (t.base - map) / page * page,
             upto: min((t.base - map + t.byteCount + page - 1) / page * page,
                       mapSize))
        }.sorted { a, b in a.from < b.from }
        var covered = 0
        var done = 0
        for span in spans where span.upto > max(span.from, done) {
            let from = max(span.from, done)
            _ = madvise(UnsafeMutableRawPointer(mutating: map + from),
                        span.upto - from, MADV_WILLNEED)
            for at in stride(from: from, to: span.upto, by: page) {
                pageSink &+= (map + at).load(as: UInt8.self)
            }
            covered += span.upto - from
            done = span.upto
        }
        return covered
    }

    static let hides = TensorHides()

    func tensor(_ name: String) throws -> GGUFTensor {
        let t = tensors[name]
        if t == nil { throw GGUFErr.absent(tensor: name, file: file) }
        return t!
    }

    func all(_ names: [String]) throws -> [GGUFTensor] {
        try names.map { name in try tensor(name) }
    }

    func block(_ layer: Int, _ leaf: String) throws -> GGUFTensor {
        try tensor("blk.\(layer).\(leaf)")
    }

    func typed(_ t: GGUFTensor, _ types: [GGUFType]) throws -> GGUFTensor {
        if !types.contains(t.type) {
            let read = types.map { type in "\(type)" }
                .joined(separator: " or ")
            throw GGUFErr.parse("the tensor \(t.name) of the model file "
                                + "\(file) is \(t.type), and the engine "
                                + "reads \(read)")
        }
        return t
    }

    func floats(_ t: GGUFTensor) throws -> [Float] {
        Dense.floats(try typed(t, Dense.types))
    }

    func known(_ name: String) -> GGUFTensor {
        let t = tensors[name]
        precondition(t != nil, "no load resolved the tensor \(name)")
        return t!
    }

    package func maybe(_ name: String) -> GGUFTensor? { tensors[name] }
}

public struct WeightWarm: @unchecked Sendable {
    public let bytes: Int
    private let gguf: GGUF
    private let picked: [GGUFTensor]

    init(_ gguf: GGUF, drafting: Bool) {
        self.gguf = gguf
        picked = gguf.readByEveryToken(drafting: drafting)
        bytes = picked.reduce(0) { sum, t in sum + t.byteCount }
    }

    public func run() -> Int { gguf.fault(picked) }
}

enum GGUFErr: Error {
    case io(String), parse(String)
    case absent(tensor: String, file: String)
}

public enum ModelFile {
    public static func isModel(_ path: String) -> Bool {
        path.hasSuffix(".ggxf") || path.hasSuffix(".gguf")
    }
}

final class TensorHides: @unchecked Sendable {
    private let lock = NSLock()
    private var hidden: [String: Set<String>] = [:]

    func hide(_ names: Set<String>, of path: String) {
        lock.lock()
        hidden[path] = names
        lock.unlock()
    }

    func names(_ path: String) -> Set<String> {
        lock.lock()
        let names = hidden[path] ?? []
        lock.unlock()
        return names
    }
}

private struct Raw {
    let name: String
    let dims: [Int]
    let type: Int32
    let off: Int
}

private struct Header {
    var meta: [String: GGUFValue] = [:]
    var raws: [Raw] = []
    var alignment = 32
    var dataStart = 0
}

private struct Cursor {
    let base: UnsafeRawPointer
    let limit: Int
    var pos: Int = 0
    var fault: String?

    init(base: UnsafeRawPointer, limit: Int) {
        self.base = base
        self.limit = limit
    }

    mutating func fail(_ why: String) {
        if fault == nil { fault = why }
    }

    mutating func bytes(_ n: Int) -> UnsafeRawPointer {
        if n < 0 || n > limit - pos {
            fail("the header runs past the end of the file at byte \(pos)")
        }
        let p = base + pos
        pos += fault == nil ? n : 0
        return p
    }

    mutating func load<T: FixedWidthInteger>(_ type: T.Type) -> T {
        let p = bytes(MemoryLayout<T>.size)
        return fault == nil ? p.loadUnaligned(as: T.self) : 0
    }

    mutating func real<T: BinaryFloatingPoint>(_ type: T.Type) -> Double {
        let p = bytes(MemoryLayout<T>.size)
        return fault == nil ? Double(p.loadUnaligned(as: T.self)) : 0
    }

    mutating func u32() -> UInt32 { load(UInt32.self) }

    mutating func u64() -> UInt64 { load(UInt64.self) }

    mutating func counted(_ n: UInt64) -> Int {
        if n > UInt64(max(0, limit - pos)) {
            fail("a count of \(n) at byte \(pos) runs past the end of the file")
        }
        return fault == nil ? Int(n) : 0
    }

    mutating func count() -> Int { counted(u64()) }

    mutating func str() -> String {
        let n = count()
        let p = bytes(n)
        return fault == nil
            ? String(decoding: UnsafeRawBufferPointer(start: p, count: n),
                     as: UTF8.self)
            : ""
    }

    mutating func value() -> GGUFValue { scalar(u32()) }

    mutating func scalar(_ t: UInt32) -> GGUFValue {
        var out = GGUFValue.int(0)
        switch t {
        case 0: out = .int(Int64(load(UInt8.self)))
        case 1: out = .int(Int64(load(Int8.self)))
        case 2: out = .int(Int64(load(UInt16.self)))
        case 3: out = .int(Int64(load(Int16.self)))
        case 4: out = .int(Int64(load(UInt32.self)))
        case 5: out = .int(Int64(load(Int32.self)))
        case 6: out = .double(real(Float32.self))
        case 7: out = .bool(load(UInt8.self) != 0)
        case 8: out = .string(str())
        case 9: out = array()
        case 10: out = .int(Int64(bitPattern: load(UInt64.self)))
        case 11: out = .int(load(Int64.self))
        case 12: out = .double(real(Double.self))
        default: fail("a key of type \(t), which no GGUF defines")
        }
        return out
    }

    mutating func array() -> GGUFValue {
        let et = u32()
        let n = count()
        var out = GGUFValue.ints([])
        if et == 8 {
            let start = pos
            var i = 0
            while i < n && fault == nil {
                _ = bytes(count())
                i += 1
            }
            out = .stringTable(offset: start, count: n)
        } else {
            out = numbers(et, n)
        }
        return out
    }

    mutating func numbers(_ et: UInt32, _ n: Int) -> GGUFValue {
        var ints: [Int64] = []
        var reals: [Double] = []
        var i = 0
        while i < n && fault == nil {
            switch scalar(et) {
            case let .int(v): ints.append(v)
            case let .bool(b): ints.append(b ? 1 : 0)
            case let .double(d): reals.append(d)
            default: break
            }
            i += 1
        }
        return reals.isEmpty ? .ints(ints) : .doubles(reals)
    }

    mutating func raw() -> Raw {
        let name = str()
        let nd = counted(UInt64(u32()))
        var dims: [Int] = []
        while dims.count < nd && fault == nil {
            dims.append(Int(clamping: u64()))
        }
        let type = Int32(bitPattern: u32())
        let off = Int(clamping: u64())
        if GGUF.elements(dims, most: 8 * limit) == nil || off > limit {
            fail("\(name) has dims \(dims) at \(off), past what the file "
                 + "holds")
        }
        return Raw(name: name, dims: dims, type: type, off: off)
    }
}
