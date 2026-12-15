import Foundation
import XCTest
@testable import LLM

final class AbsentTensorTests: XCTestCase {

    private func link(to found: String?, _ why: String) throws -> String {
        if found == nil { throw XCTSkip(why) }
        let link = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        try FileManager.default.createSymbolicLink(
            atPath: link, withDestinationPath: found!)
        return link
    }

    private func linked(_ model: String) throws -> String {
        try link(to: TestWeights.find(model), TestWeights.missing(model))
    }

    private func refused(_ link: String, without name: String,
                         _ load: (String) throws -> Void,
                         _ says: (Error, String) -> Void) throws {
        GGUF.hides.hide([name], of: link)
        XCTAssertThrowsError(try load(link)) { error in
            says(error, URL(fileURLWithPath: link).lastPathComponent)
        }
        GGUF.hides.hide([], of: link)
        try FileManager.default.removeItem(atPath: link)
    }

    private func check(_ model: String, without tensor: String,
                       _ load: (String) throws -> Void) throws {
        try refused(linked(model), without: tensor, load) { error, linked in
            if case let GGUFErr.absent(name, file) = error {
                XCTAssertEqual(name, tensor)
                XCTAssertEqual(file, linked)
            } else {
                XCTFail("\(error)")
            }
        }
    }

    private func check(_ link: String, withoutKey key: String,
                       _ load: (String) throws -> Void) throws {
        try refused(link, without: key, load) { error, linked in
            XCTAssertTrue("\(error)".contains("no key " + key), "\(error)")
            XCTAssertTrue("\(error)".contains(linked), "\(error)")
        }
    }

    private func family(_ link: String) throws { _ = try Family.load(link) }

    func testAQwenFileWithNoLayerNormThrowsWithItsName() throws {
        try check("Ternary-Bonsai-2-4B", without: "blk.0.attn_norm.weight",
                  family)
    }

    func testAQwen4FileWithNoMixerNormThrowsWithItsName() throws {
        try check("Qwen4-35B-A3B", without: "blk.0.hc_attn_norm.weight",
                  family)
    }

    func testAGemmaFileWithNoLayerNormThrowsWithItsName() throws {
        try check("gemma-4-E4B", without: "blk.0.attn_norm.weight", family)
    }

    func testAnInklingFileWithNoQueryProductThrowsWithItsName() throws {
        try check("Inkling-2-Mini", without: "blk.0.attn_q.weight", family)
    }

    func testAGemmaFileWithNoTowerTensorThrowsWhenTheTowerLoads() throws {
        try check("gemma-4-E4B",
                  without: "v.blk.1.post_ffn_norm.weight") { link in
            _ = try Gemma4ViT(try Gemma4Model(path: link))
        }
    }

    func testAQwenTowerWithNoKeyOfItsConfigThrowsWithTheKey() throws {
        try check(linked("Qwen4-35B-A3B"),
                  withoutKey: "clip.vision.image_std") { link in
            _ = try QwenViT(path: link)
        }
    }

    func testAnInklingTowerWithNoKeyOfItsConfigThrowsWithTheKey() throws {
        let tower = InklingViTTests.mmproj
        let found = FileManager.default.isReadableFile(atPath: tower)
        try check(link(to: found ? tower : nil, "no \(tower)"),
                  withoutKey: "clip.vision.attention.layer_norm_epsilon") {
            link in
            _ = try InklingViT(path: link)
        }
    }

    func testAGemmaVisionTowerWithNoKeyOfItsConfigThrowsWithTheKey()
        throws {
        try check(linked("gemma-4-E4B"),
                  withoutKey: "gemma4.vision.pool_kernel") { link in
            _ = try Gemma4ViT(try Gemma4Model(path: link))
        }
    }

    func testAGemmaAudioTowerWithNoKeyOfItsConfigThrowsWithTheKey()
        throws {
        try check(linked("gemma-4-E4B"),
                  withoutKey: "gemma4.audio.residual_weight") { link in
            _ = try Gemma4Audio(try Gemma4Model(path: link))
        }
    }
}
