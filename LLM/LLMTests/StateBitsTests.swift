import CryptoKit
import Foundation
import XCTest
@testable import LLM

final class StateBitsTests: XCTestCase {

    static let ids = DraftHeadBitsTests.ids(0, count: 1300)

    private func hash(_ parts: [Data]) -> UInt64 {
        var out = Bits()
        for part in parts { out.fold(Array(SHA256.hash(data: part))) }
        return out.hash
    }

    private func saved(_ e: InklingMetal, _ dir: URL) throws -> [Data] {
        try e.export(dir)
        return try ["state", "head"].map { name in
            try Data(contentsOf: dir.appendingPathComponent(name),
                     options: .mappedIfSafe)
        }
    }

    func testTheStateFilesOfInklingHaveTheirRecordedBytes() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("state-bits-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try BitsGate.gate("inkling-state", "Inkling-2-Mini") { path in
            let e = try InklingMetal(path: path, capacity: 2048, batch: 64,
                                     half: true, start: 512)
            try e.loadHead(path: path, drafts: 3, slack: 128)
            _ = e.extend(StateBitsTests.ids)
            let first = root.appendingPathComponent("first")
            let files = try saved(e, first)
            try e.attach(first)
            XCTAssertEqual(e.pos, StateBitsTests.ids.count)
            let again = try saved(e, root.appendingPathComponent("again"))
            XCTAssertEqual(files, again, "an attach changed the state")
            return hash(files)
        }
    }

    func testTheParkedHeaderOfQwenHasItsRecordedBytes() throws {
        try BitsGate.gate("qwen-state", "Ternary-Bonsai-2-4B") { path in
            let e = try QwenMetalEngine(QwenModel(path: path))
            e.loadMTP(drafts: 2)
            _ = e.extend(Array(StateBitsTests.ids.prefix(40)))
            let fed = e.parkHeader()
            _ = e.verify(StateBitsTests.ids[40], [])
            _ = e.keep(2)
            return hash([fed, e.parkHeader()])
        }
    }

    func testTheParkedHeaderOfQwen4HasItsRecordedBytes() throws {
        try BitsGate.gate("qwen4-state", "Qwen4-35B-A3B") { path in
            let e = try Qwen4MetalEngine(QwenModel(path: path), ahead: 0)
            _ = e.extend(Array(StateBitsTests.ids.prefix(40)))
            let fed = e.parkHeader()
            _ = e.verify(StateBitsTests.ids[40],
                         Array(StateBitsTests.ids[41 ..< 44]))
            _ = e.keep(2)
            return hash([fed, e.parkHeader()])
        }
    }
}
