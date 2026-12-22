import Foundation
import XCTest
@testable import LLM

// A GGUF that fails to parse must still give back its descriptor and its
// mapping.
final class GGUFTests: XCTestCase {

    // Descriptors are handed out lowest-free-first, so a leak is visible as a
    // rising count rather than a rising number.
    private func openDescriptors() -> Int {
        var live = 0
        for fd in 0..<Int32(min(getdtablesize(), 4096)) {
            if fcntl(fd, F_GETFD) != -1 { live += 1 }
        }
        return live
    }

    private func write(_ bytes: [UInt8], _ name: String) throws -> String {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + "-" + name)
        try Data(bytes).write(to: url)
        return url.path
    }

    // Little-endian, which is what the reader expects and what llama.cpp
    // writes.
    private func le(_ v: UInt64, _ n: Int) -> [UInt8] {
        (0..<n).map { i in UInt8((v >> (8 * UInt64(i))) & 0xFF) }
    }

    private var magic: [UInt8] { Array("GGUF".utf8) }

    // A header whose magic is wrong. The first thing the parser checks, and
    // the throw that leaked.
    private func badMagic() throws -> String {
        try write(Array("NOPE".utf8) + le(3, 4) + le(0, 8) + le(0, 8),
                  "bad-magic.gguf")
    }

    // Magic and version are fine, one tensor, and its ggml type is a number no
    // enum case covers.
    private func unknownType() throws -> String {
        let name = Array("w".utf8)
        var bytes = magic + le(3, 4) + le(1, 8) + le(0, 8)
        bytes += le(UInt64(name.count), 8) + name
        bytes += le(1, 4)                       // one dimension
        bytes += le(8, 8)                       // of 8 elements
        bytes += le(999, 4)                     // a type that does not exist
        bytes += le(0, 8)                       // offset
        bytes += [UInt8](repeating: 0, count: 64)
        return try write(bytes, "unknown-type.gguf")
    }

    private func tensorEntry(_ name: String, elements: Int,
                             offset: Int, type: Int = 0,
                             rows: Int = 0) -> [UInt8] {
        let n = Array(name.utf8)
        let dims = rows > 0 ? le(2, 4) + le(UInt64(elements), 8)
                                + le(UInt64(rows), 8)
                            : le(1, 4) + le(UInt64(elements), 8)
        return le(UInt64(n.count), 8) + n + dims + le(UInt64(type), 4)
            + le(UInt64(offset), 8)
    }

    private let ternaryWeights = 4096

    private func ternaryFile(qk: Int, pad: Int = 0) throws -> String {
        let n = ternaryWeights
        let rowBytes = n / qk * (2 + qk / 4)
        var bytes = magic + le(3, 4) + le(2, 8) + le(0, 8)
        bytes += tensorEntry("a", elements: n, offset: 0, type: 42, rows: 1)
        bytes += tensorEntry("b", elements: n, offset: rowBytes + pad,
                             type: 42, rows: 1)
        bytes += [UInt8](repeating: 0, count: (32 - bytes.count % 32) % 32)
        bytes += [UInt8](repeating: 0, count: rowBytes + pad)
        for _ in 0..<(n / qk) {
            bytes += le(0x3C00, 2)
            bytes += (0..<(qk / 4)).map { i in UInt8(0b11_10_01_00 ^ i) }
        }
        return try write(bytes, "ternary.gguf")
    }

    func testTheOffsetGapTellsTheTwoTernaryLayoutsApart() throws {
        let fork = try GGUF(path: try ternaryFile(qk: 128))
        XCTAssertEqual(fork.q2Block, 128)
        XCTAssertEqual(try fork.tensor("b").type, .q2_0)
        XCTAssertEqual(try fork.tensor("b").byteCount, 4096 / 128 * 34)
        for pad in [0, 31] {
            let up = try GGUF(path: try ternaryFile(qk: 64, pad: pad))
            XCTAssertEqual(up.q2Block, 64, "pad \(pad)")
            XCTAssertEqual(try up.tensor("b").type, .q2_64, "pad \(pad)")
            XCTAssertEqual(try up.tensor("b").byteCount, 4096 / 64 * 18)
        }
    }

    func testTheUpstreamTernaryBlockDecodesAsUpstreamDoes() throws {
        let g = try GGUF(path: try ternaryFile(qk: 64))
        let t = try g.tensor("b")
        var got = [Float](repeating: 0, count: ternaryWeights)
        GQ.dequantSpan(t, row: 0, from: 0, count: ternaryWeights, into: &got)
        for j in 0..<ternaryWeights {
            let inBlock = j % 64
            let byte = UInt8(0b11_10_01_00 ^ (inBlock / 4))
            let code = Int((byte >> UInt8((inBlock % 4) * 2)) & 3)
            XCTAssertEqual(got[j], Float(code - 1), "weight \(j)")
        }
        var out = [Float](repeating: 0, count: 1)
        let ones = [Float](repeating: 1, count: ternaryWeights)
        GQ.matvec(t, x: ones, out: &out)
        XCTAssertEqual(out[0], got.reduce(0, +), accuracy: 1e-5)
    }

    private func written(_ type: GGUFType, _ n: Int) throws -> String {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".ggxf").path
        let w = try GGUFWriter(path: path, alignment: 32)
        for name in ["a", "b"] { w.declare(name, dims: [n, 1], type: type) }
        w.finishHeader()
        let zeros = [UInt8](repeating: 0, count: GGUF.rowByteCount(type, n))
        for name in ["a", "b"] {
            try zeros.withUnsafeBytes { raw in
                try w.append(raw, expecting: name)
            }
        }
        try w.close()
        return path
    }

    func testTheWriterEmitsTheUpstreamIdForBothTernaryBlocks() throws {
        for type in [GGUFType.q2_0, .q2_64] {
            XCTAssertEqual(GGUFWriter.id(type), 42)
            let g = try GGUF(path: try written(type, ternaryWeights))
            XCTAssertEqual(try g.tensor("b").type, type)
        }
        XCTAssertEqual(GGUFWriter.id(.ptq1_0), 143)
        XCTAssertThrowsError(try written(.q2_64, 128),
                             "too small to tell the blocks apart")
    }

    func testAPublishedFileWithOurOldIdStillReads() throws {
        let n = ternaryWeights
        var bytes = magic + le(3, 4) + le(1, 8) + le(0, 8)
        bytes += tensorEntry("a", elements: n, offset: 0, type: 1042, rows: 1)
        bytes += [UInt8](repeating: 0, count: (32 - bytes.count % 32) % 32)
        bytes += [UInt8](repeating: 0, count: n / 64 * 18)
        let g = try GGUF(path: try write(bytes, "published.ggxf"))
        XCTAssertEqual(try g.tensor("a").type, .q2_64)
    }

    private func named(_ error: Error, _ tensor: String, _ path: String) {
        if case let GGUFErr.absent(name, file) = error {
            XCTAssertEqual(name, tensor)
            XCTAssertEqual(file, URL(fileURLWithPath: path).lastPathComponent)
        } else {
            XCTFail("\(error)")
        }
    }

    func testAnAbsentTensorThrowsWithItsNameAndTheFile() throws {
        let path = try fileOf(["blk.0.attn_q.weight"])
        let g = try GGUF(path: path)
        XCTAssertEqual(try g.tensor("blk.0.attn_q.weight").count, 4096)
        XCTAssertThrowsError(try g.tensor("blk.0.attn_k.weight")) { error in
            named(error, "blk.0.attn_k.weight", path)
        }
    }

    func testAHiddenTensorIsAbsentForItsPathOnly() throws {
        let path = try fileOf(["blk.0.attn_q.weight", "blk.0.attn_k.weight"])
        let other = try fileOf(["blk.0.attn_k.weight"])
        GGUF.hides.hide(["blk.0.attn_k.weight"], of: path)
        let cut = try GGUF(path: path)
        XCTAssertNil(cut.maybe("blk.0.attn_k.weight"))
        XCTAssertNotNil(cut.maybe("blk.0.attn_q.weight"))
        XCTAssertNotNil(try GGUF(path: other).maybe("blk.0.attn_k.weight"))
        GGUF.hides.hide([], of: path)
        XCTAssertNotNil(try GGUF(path: path).maybe("blk.0.attn_k.weight"))
    }

    func testAModelFileWithNoTensorOfItsModelThrowsAtTheLoad() throws {
        let path = try qwenFile("qwen35", interval: 4)
        XCTAssertThrowsError(try QwenModel(path: path)) { error in
            named(error, "output_norm.weight", path)
        }
    }

    private func fileOf(_ names: [String]) throws -> String {
        let each = 4096 * 4
        var bytes = magic + le(3, 4) + le(UInt64(names.count), 8) + le(0, 8)
        for (i, name) in names.enumerated() {
            bytes += tensorEntry(name, elements: 4096, offset: i * each)
        }
        bytes += [UInt8](repeating: 0, count: (32 - bytes.count % 32) % 32)
        bytes += [UInt8](repeating: 7, count: names.count * each)
        return try write(bytes, "towers.gguf")
    }

    func testOnlyWhatEveryTokenReadsIsWarmed() throws {
        let g = try GGUF(path: try fileOf([
            "token_embd.weight", "output.weight", "blk.0.attn_q.weight",
            "blk.1.nextn.eh_proj.weight", "assist.blk.0.attn_q.weight",
            "per_layer_token_embd.weight", "v.blk.0.attn_q.weight",
            "mm.input_projection.weight", "a.conv1.weight"]))
        let plain = g.readByEveryToken(drafting: false)
            .map { t in t.name }.sorted()
        XCTAssertEqual(plain, ["blk.0.attn_q.weight", "output.weight"])
        let drafting = g.readByEveryToken(drafting: true)
            .map { t in t.name }.sorted()
        XCTAssertEqual(drafting, ["assist.blk.0.attn_q.weight",
                                  "blk.0.attn_q.weight",
                                  "blk.1.nextn.eh_proj.weight",
                                  "output.weight"])
    }

    func testTheHeadOfInklingIsWarmedOnlyWhenItDrafts() throws {
        let g = try GGUF(path: try fileOf([
            "token_embd.weight", "blk.0.attn_q.weight",
            "dflash.blk.0.attn_q.weight", "dflash.markov_w1.weight"]))
        let plain = g.readByEveryToken(drafting: false)
            .map { t in t.name }.sorted()
        XCTAssertEqual(plain, ["blk.0.attn_q.weight", "token_embd.weight"])
        XCTAssertEqual(g.readByEveryToken(drafting: true).count, 4)
        XCTAssertTrue(ModelShape.drafter("dflash.blk.0.attn_q.weight"))
        XCTAssertTrue(ModelShape.drafter("assist.blk.0.attn_q.weight"))
        XCTAssertTrue(ModelShape.drafter("blk.1.nextn.eh_proj.weight"))
        XCTAssertFalse(ModelShape.drafter("blk.0.attn_q.weight"))
    }

    private func qwenFile(_ arch: String, interval: UInt32,
                          without gone: String = "") throws -> String {
        var keys: [(String, GGUFValueOut)] = [
            ("general.architecture", .string(arch))]
        for key in ["embedding_length", "feed_forward_length", "block_count",
                    "attention.head_count", "attention.head_count_kv",
                    "attention.key_length", "ssm.state_size",
                    "ssm.group_count", "ssm.time_step_rank",
                    "ssm.inner_size", "ssm.conv_kernel"] where key != gone {
            keys.append((arch + "." + key, .u32(4)))
        }
        keys.append((arch + ".rope.freq_base", .f32(10000)))
        keys.append((arch + ".attention.layer_norm_rms_epsilon", .f32(1e-6)))
        keys.append((arch + ".full_attention_interval", .u32(interval)))
        return try keyed(keys)
    }

    private func towerFile() throws -> String {
        var keys: [(String, GGUFValueOut)] = []
        for key in ["image_size", "patch_size", "embedding_length",
                    "feed_forward_length", "block_count",
                    "attention.head_count"] {
            keys.append(("clip.vision." + key, .u32(4)))
        }
        keys.append(("clip.vision.attention.layer_norm_epsilon", .f32(1e-6)))
        keys.append(("clip.vision.image_mean", .f32s([0.5, 0.5, 0.5])))
        keys.append(("clip.vision.image_std", .f32s([0.5, 0.5, 0.5])))
        return try keyed(keys)
    }

    func testATowerFileWithAHiddenKeyThrowsWithTheKeyAndTheFile() throws {
        let path = try towerFile()
        let file = URL(fileURLWithPath: path).lastPathComponent
        XCTAssertThrowsError(try QwenViTConfig(mmprojPath: path)) { error in
            named(error, "mm.0.weight", path)
        }
        for key in ["clip.vision.block_count", "clip.vision.image_std",
                    "clip.vision.attention.layer_norm_epsilon"] {
            GGUF.hides.hide([key], of: path)
            XCTAssertThrowsError(try QwenViTConfig(mmprojPath: path)) {
                error in
                XCTAssertTrue("\(error)".contains("no key " + key),
                              "\(error)")
                XCTAssertTrue("\(error)".contains(file), "\(error)")
            }
        }
        GGUF.hides.hide([], of: path)
    }

    private func keyed(_ keys: [(String, GGUFValueOut)]) throws -> String {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        let w = try GGUFWriter(path: path, alignment: 32)
        for (key, value) in keys { w.meta(key, value) }
        w.declare("token_embd.weight", dims: [4, 8], type: .f32)
        w.finishHeader()
        let zeros = [Float](repeating: 0, count: 32)
        try zeros.withUnsafeBytes { raw in
            try w.append(raw, expecting: "token_embd.weight")
        }
        try w.close()
        return path
    }

    func testTheAttentionIntervalIsReadUnderTheArchitectureOfTheFile()
        throws {
        let next = try QwenConfig(try GGUF(path: try qwenFile("qwen4exp",
                                                              interval: 2)))
        XCTAssertEqual(next.fullAttnInterval, 2)
        XCTAssertTrue(next.isRecurrent(0))
        XCTAssertFalse(next.isRecurrent(1))
        let hybrid = try QwenConfig(try GGUF(path: try qwenFile(
            "qwen35", interval: 4)))
        XCTAssertEqual(hybrid.fullAttnInterval, 4)
    }

    func testAFileWithNoHeaderKeyThrowsWithTheNameOfTheKey() throws {
        let cut = try GGUF(path: try qwenFile(
            "qwen35", interval: 4, without: "ssm.state_size"))
        XCTAssertThrowsError(try QwenConfig(cut)) { error in
            XCTAssertTrue("\(error)".contains("qwen35.ssm.state_size"),
                          "\(error)")
        }
    }

    func testAFileWithNoSamplingCardThrowsWithTheNameOfTheFile() throws {
        let path = try keyed([("general.architecture", .string("qwen35"))])
        let g = try GGUF(path: path)
        let file = URL(fileURLWithPath: path).lastPathComponent
        XCTAssertThrowsError(try SamplingPresets.require(gguf: g,
                                                         path: path)) {
            error in
            XCTAssertTrue("\(error)".contains(file), "\(error)")
        }
    }

    func testAFileGoesToItsFamilyByItsArchitecture() throws {
        let kinds: [String: ModelKind] = [
            "gemma4": .gemma, "inkling2_loop": .inkling, "qwen35": .qwen,
            "qwen3": .qwen, "qwen4exp": .qwen4, "muse-glimmer": .muse]
        for (arch, kind) in kinds {
            let path = try qwenFile(arch, interval: 4)
            XCTAssertEqual(Family.architecture(path), arch)
            XCTAssertEqual(try Family.kind(path), kind)
        }
        XCTAssertEqual(Family.architecture("/nonexistent/nowhere.gguf"), "")
        XCTAssertEqual(Set(Family.loads.keys), Set(kinds.keys))
        XCTAssertThrowsError(try Family.kind(qwenFile("mamba", interval: 4))) {
            error in
            XCTAssertTrue("\(error)".contains("mamba"), "\(error)")
        }
    }

    func testATiedEmbeddingIsReadByEveryToken() throws {
        let g = try GGUF(path: try fileOf(["token_embd.weight",
                                           "blk.0.attn_q.weight"]))
        XCTAssertEqual(g.readByEveryToken(drafting: false).count, 2)
    }

    func testFaultingCoversWholePagesOnceAndStaysInsideTheFile() throws {
        let g = try GGUF(path: try fileOf(["blk.0.attn_q.weight",
                                           "blk.0.attn_k.weight"]))
        let page = Int(getpagesize())
        let covered = g.fault(Array(g.tensors.values))
        XCTAssertGreaterThanOrEqual(covered, 2 * 4096 * 4)
        XCTAssertLessThanOrEqual(covered, g.mapSize + page)
        XCTAssertEqual(g.fault([]), 0)
    }

    func testBadMagicThrows() throws {
        XCTAssertThrowsError(try GGUF(path: try badMagic()))
    }

    func testUnknownTensorTypeThrows() throws {
        XCTAssertThrowsError(try GGUF(path: try unknownType()))
    }

    func testAMissingFileThrows() {
        XCTAssertThrowsError(try GGUF(path: "/nonexistent/nowhere.gguf"))
    }

    func testACutFileThrows() throws {
        let whole = try fileOf(["blk.0.attn_q.weight", "blk.0.attn_k.weight"])
        let handle = try FileHandle(forUpdating: URL(fileURLWithPath: whole))
        let size = try handle.seekToEnd()
        try handle.truncate(atOffset: size - 1000)
        try handle.close()
        XCTAssertThrowsError(try GGUF(path: whole))
    }

    private func key(_ name: String, type: UInt64, _ value: [UInt8])
        -> [UInt8] {
        let n = Array(name.utf8)
        return le(UInt64(n.count), 8) + n + le(type, 4) + value
    }

    private func headers() -> [(String, [UInt8])] {
        let pad = [UInt8](repeating: 0, count: 64)
        return [
            ("a name past the end",
             magic + le(3, 4) + le(1, 8) + le(0, 8) + le(1 << 40, 8) + pad),
            ("a key of no type",
             magic + le(3, 4) + le(0, 8) + le(1, 8)
                 + key("k", type: 99, le(0, 8)) + pad),
            ("an alignment of zero",
             magic + le(3, 4) + le(0, 8) + le(1, 8)
                 + key("general.alignment", type: 4, le(0, 4)) + pad),
            ("dims past what a file holds",
             magic + le(3, 4) + le(1, 8) + le(0, 8) + le(1, 8) + Array("w".utf8)
                 + le(2, 4) + le(1 << 62, 8) + le(1 << 62, 8) + le(0, 4)
                 + le(0, 8) + pad),
            ("a count past the end",
             magic + le(3, 4) + le(UInt64.max, 8) + le(0, 8) + pad),
        ]
    }

    func testAMalformedHeaderThrowsAndStopsNothing() throws {
        for (why, bytes) in headers() {
            let path = try write(bytes, "malformed.gguf")
            XCTAssertThrowsError(try GGUF(path: path), why)
        }
    }

    // The gate. Every failure path, many times over, and the descriptor table
    // must come back to where it started.
    func testAFailedParseKeepsNoDescriptor() throws {
        let paths = [try badMagic(), try unknownType(),
                     "/nonexistent/nowhere.gguf"]
        // One round first, so any one-time allocation a first parse makes is
        // already accounted for in the baseline.
        for path in paths { _ = try? GGUF(path: path) }
        let before = openDescriptors()
        for _ in 0..<64 {
            for path in paths { _ = try? GGUF(path: path) }
        }
        XCTAssertEqual(openDescriptors(), before,
                       "a failed parse kept a descriptor")
    }

    // A parse that SUCCEEDS still frees on the way out, which is the case
    // the old deinit covered and the one a fix could quietly break.
    func testASuccessfulParseFreesOnRelease() throws {
        let path = try write(magic + le(3, 4) + le(0, 8) + le(0, 8)
                             + [UInt8](repeating: 0, count: 64),
                             "empty.gguf")
        _ = try GGUF(path: path)
        let before = openDescriptors()
        for _ in 0..<64 { _ = try GGUF(path: path) }
        XCTAssertEqual(openDescriptors(), before,
                       "a released GGUF kept a descriptor")
    }
}
