import Foundation
import Metal
import XCTest
@testable import LLM

final class DraftHeadBitsTests: XCTestCase {

    static let depths = [40, 513]
    static let prompts = 3
    static let steps = 4
    static let wide = MetalEnc.narrowMax + 3

    static func ids(_ seed: Int, count: Int) -> [Int32] {
        var state = UInt64(seed) &* 0x9E37_79B9_7F4A_7C15 &+ 1
        return (0 ..< count).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Int32(1000 + (state >> 33) % 20000)
        }
    }

    private func hashed(_ run: (inout Bits, [Int32], [Int32]) -> Void)
        -> UInt64 {
        var out = Bits()
        for seed in 0 ..< DraftHeadBitsTests.prompts {
            for depth in DraftHeadBitsTests.depths {
                run(&out, DraftHeadBitsTests.ids(seed, count: depth),
                    DraftHeadBitsTests.ids(
                        seed + 100, count: DraftHeadBitsTests.steps))
            }
        }
        return out.hash
    }

    func testTheOutputHeadOfInklingWritesItsRecordedBytes() throws {
        try BitsGate.gate("inkling-output", "Inkling-2-Mini") { path in
            let e = try InklingMetal(path: path, capacity: 1024)
            e.loadLookup(NgramLookup(longest: DraftHeadBitsTests.wide - 1))
            e.narrowed = MetalEnc.narrowMax
            return hashed { out, ids, next in
                e.reset()
                _ = e.extend(ids)
                out.fold(e.logits(row: 0))
                out.fold(e.logits(row: e.rows - 1))
                for rows in [MetalEnc.narrowMax - 1, DraftHeadBitsTests.wide] {
                    let mark = e.bookmark()
                    let drafts = Array(ids.prefix(rows - 1))
                    if e.verify(next[0], drafts) != nil {
                        for row in e.verified { out.fold(row) }
                    }
                    e.restore(mark)
                }
            }
        }
    }

    func testTheDraftHeadOfInklingWritesItsRecordedBytes() throws {
        try BitsGate.gate("inkling-draft", "Inkling-2-Mini") { path in
            let e = try InklingMetal(path: path, capacity: 1024)
            try e.loadHead(path: path, drafts: 3)
            return e.head.map { head -> UInt64 in
                let floats = head.most * head.cfg.nVocab
                let kept = e.ctx.makeF32(floats)
                head.kept = kept
                return hashed { out, ids, next in
                    e.reset()
                    _ = e.extend(ids)
                    for token in next {
                        out.fold(e.draft(token))
                        out.fold(Array(kept.f32(floats)))
                        out.fold(head.shares)
                        out.fold(head.markRow(at: e.pos) ?? [])
                        _ = e.single(token)
                    }
                }
            }
        }
    }

    func testTheDFlashHeadOfQwen4WritesItsRecordedBytes() throws {
        try BitsGate.gate("qwen4-dflash", "Qwen4-35B-A3B") { path in
            let e = try Qwen4MetalEngine(QwenModel(path: path), ahead: 0)
            return e.drafter.map { head in blocks(e, head) }
        }
    }

    private func blocks<E: Steps>(_ e: E, _ head: DFlashMetal) -> UInt64 {
        hashed { out, ids, next in
            e.reset()
            _ = e.extend(ids)
            for token in next {
                out.fold(e.draft(token))
                out.fold(head.blockLogits)
                out.fold(head.blockGates)
                _ = e.single(token)
            }
        }
    }

    func testTheDFlashHeadOfMuseGlimmerWritesItsRecordedBytes() throws {
        if let path = MuseMetalTests.pack {
            let e = try MuseMetalEngine(path: path,
                                        drafts: MetalEnc.narrowMax + 2)
            let head = try XCTUnwrap(e.drafter)
            try BitsGate.settle("muse-dflash", file: path, blocks(e, head))
        } else {
            throw XCTSkip("no one-file pack of Muse Glimmer in a clone")
        }
    }

    func testTheAssistHeadOfGemmaWritesItsRecordedBytes() throws {
        try BitsGate.gate("gemma-assist", "gemma-4-12B") { path in
            let e = try Gemma4MetalEngine(GemmaChat(ggufPath: path).model,
                                          drafts: 3)
            return e.assist.map { head in
                hashed { out, ids, next in
                    e.reset()
                    _ = e.extend(ids)
                    for token in next {
                        out.fold(e.assistDraft(token, count: 3))
                        out.fold(Array(head.bLogits.f32(e.cfg.nVocab)))
                        out.fold(Array(head.bBack.f32(
                            head.bBack.length / 4)))
                        _ = e.single(token)
                    }
                }
            }
        }
    }

    func testTheMTPHeadOfQwenWritesItsRecordedBytes() throws {
        try BitsGate.gate("qwen-mtp", "Ternary-Bonsai-2-4B") { path in
            let e = try QwenMetalEngine(QwenModel(path: path))
            e.loadMTP(drafts: 2)
            return e.mtp.map { head in
                hashed { out, ids, next in
                    e.reset()
                    _ = e.extend(ids)
                    for token in next {
                        out.fold(e.verify(token, []) ?? [])
                        out.fold(head.lastHidden)
                        out.fold(head.lastLogits)
                        _ = e.keep(2)
                    }
                }
            }
        }
    }
}
