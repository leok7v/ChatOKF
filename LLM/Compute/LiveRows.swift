import Foundation

typealias ByteRun = (at: Int, count: Int)

enum LiveRows {

    static func runs(_ rows: Range<Int>, ring: Int) -> [ByteRun] {
        let first = rows.isEmpty ? 0 : rows.lowerBound % ring
        let head = min(rows.count, ring - first)
        return [(first, head), (0, rows.count - head)].filter { r in
            r.count > 0
        }
    }

    static func bytes(_ rows: Range<Int>, ring: Int, bands: Int,
                      each: Int) -> [ByteRun] {
        let parts = runs(rows, ring: ring)
        return (0 ..< bands).flatMap { band in
            parts.map { part in
                ((band * ring + part.at) * each, part.count * each)
            }
        }
    }

    private static func total(_ parts: [ByteRun]) -> Int {
        parts.reduce(0) { sum, part in sum + part.count }
    }

    static func block(_ held: UnsafeRawPointer, _ parts: [ByteRun]) -> Data {
        var out = Data()
        let count = total(parts)
        StateBytes.putInt(&out, count)
        out.reserveCapacity(count + 8)
        for part in parts {
            out.append((held + part.at).assumingMemoryBound(to: UInt8.self),
                       count: part.count)
        }
        return out
    }

    static func fill(_ held: UnsafeMutableRawPointer, _ parts: [ByteRun],
                     from r: inout StateBytes.Reader) -> Bool {
        let src = r.bytes()
        let whole = src.count == total(parts)
        var at = 0
        for part in parts where whole {
            memcpy(held + part.at, src.baseAddress! + at, part.count)
            at += part.count
        }
        return whole
    }

    static func save(_ name: String, in dir: URL, tag: Int, _ numbers: [Int],
                     _ rows: (FileHandle) throws -> Void) throws {
        let part = dir.appendingPathComponent(name + ".part")
        FileManager.default.createFile(atPath: part.path, contents: nil)
        let file = try FileHandle(forWritingTo: part)
        var head = Data()
        StateBytes.putHeader(&head)
        for v in [tag] + numbers { StateBytes.putInt(&head, v) }
        try file.write(contentsOf: head)
        try rows(file)
        try file.close()
        _ = try FileManager.default.replaceItemAt(
            dir.appendingPathComponent(name), withItemAt: part)
    }

    static func matches(_ r: inout StateBytes.Reader, tag: Int,
                        _ numbers: [Int]) -> Bool {
        ([tag] + numbers).reduce(true) { same, v in r.int() == v && same }
    }
}
