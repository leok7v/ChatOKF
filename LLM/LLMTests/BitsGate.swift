import Foundation
import XCTest
@testable import LLM

struct Bits {
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325

    mutating func fold(_ bytes: UnsafeRawBufferPointer) {
        var h = hash
        for i in 0 ..< bytes.count {
            h = (h ^ UInt64(bytes[i])) &* 0x0000_0100_0000_01b3
        }
        hash = h
    }

    mutating func fold<T>(_ values: [T]) {
        withUnsafeBytes(of: UInt64(values.count)) { raw in fold(raw) }
        values.withUnsafeBytes { raw in fold(raw) }
    }
}

enum BitsGate {

    static let path = TestWeights.repoRoot + "/scripts/gate-heads.txt"
    static let graphs = TestWeights.repoRoot + "/scripts/gate-graphs.txt"

    static let recording = ProcessInfo.processInfo
        .environment["CHATOKF_RECORD_BITS"] == "1"

    static let chip: String = {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var name = [UInt8](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &name, &size, nil, 0)
        return String(decoding: name.prefix { c in c != 0 }, as: UTF8.self)
    }()

    static func lines(in path: String) -> [String: String] {
        let text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        var out: [String: String] = [:]
        for line in text.split(separator: "\n") {
            let row = line.split(separator: "|", maxSplits: 3,
                                 omittingEmptySubsequences: false)
            if row.count == 4 {
                out[row[0 ..< 3].joined(separator: "|")] = String(row[3])
            }
        }
        return out
    }

    static func written(_ rows: [String: String],
                        in path: String) throws {
        let text = rows.keys.sorted().map { key in
            key + "|" + rows[key]! + "\n"
        }.joined()
        try text.write(toFile: path, atomically: true, encoding: .utf8)
    }

    static func settle(_ part: String, file: String, _ hash: UInt64,
                       in path: String = BitsGate.path) throws {
        let name = URL(fileURLWithPath: file).lastPathComponent
        let key = [chip, name, part].joined(separator: "|")
        let got = String(format: "%016llx", hash)
        let list = URL(fileURLWithPath: path).lastPathComponent
        var rows = lines(in: path)
        if recording {
            rows[key] = got
            try written(rows, in: path)
        } else if let want = rows[key] {
            XCTAssertEqual(got, want, "the bytes of \(part) moved")
        } else {
            throw XCTSkip("scripts/\(list) has no line \(key). "
                + "Record on a tree that is known good, with "
                + "TEST_RUNNER_CHATOKF_RECORD_BITS=1")
        }
    }

    static func gate(_ part: String, _ model: String,
                     _ run: (String) throws -> UInt64?) throws {
        let path = TestWeights.find(model)
        let hash = try path.flatMap { file in try run(file) }
        if let path, let hash {
            try settle(part, file: path, hash)
        } else if let path {
            throw XCTSkip("\(path) holds no \(part)")
        } else {
            throw XCTSkip(TestWeights.missing(model))
        }
    }
}
