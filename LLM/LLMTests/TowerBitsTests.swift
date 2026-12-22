import Foundation
import XCTest
@testable import LLM

final class TowerBitsTests: XCTestCase {

    private func noise(_ w: Int, _ h: Int, _ seed: Int) -> [Float] {
        (0 ..< w * h * 3).map { i in
            Float(((i + seed) * 7919) % 255) / 127.5 - 1
        }
    }

    func testTheVisionTowerOfQwenWritesItsRecordedBytes() throws {
        try BitsGate.gate("qwen-vision", "Qwen4-35B-A3B") { path in
            let eye = try QwenMetalViT(path: path)
            let p = eye.cfg.patchSize
            var out = Bits()
            for (h, w) in [(16, 16), (2, 2), (4, 6), (24, 40), (16, 16)] {
                let first = noise(w * p, h * p, 0)
                out.fold(try eye.forward(pixels: first, gridH: h, gridW: w))
                out.fold(try eye.forward(pair: first, noise(w * p, h * p, 9),
                                         gridH: h, gridW: w))
            }
            return out.hash
        }
    }

    func testTheVisionTowerOfInklingWritesItsRecordedBytes() throws {
        try BitsGate.gate("inkling-vision", "Inkling-2-Mini") { path in
            let eye = try InklingMetalViT(path: path)
            var out = Bits()
            for (w, h) in [(240, 160), (40, 40), (200, 40), (480, 320),
                           (240, 160)] {
                let px = InklingPixels(pixels: noise(w, h, 0), width: w,
                                       height: h)
                out.fold(try eye.forward(px))
                out.fold(try eye.state(px, layers: 2))
                out.fold(try eye.state(px, layers: 0))
            }
            return out.hash
        }
    }

    func testTheVisionTowerOfMuseGlimmerWritesItsRecordedBytes() throws {
        if MuseMetalViTTests.files.isEmpty {
            throw XCTSkip("no vision file of Muse Glimmer under "
                + "~/huggingface.co/\(MuseViTTests.repo)")
        }
        for path in MuseMetalViTTests.files {
            let eye = try MuseMetalViT(path: path)
            var out = Bits()
            for (w, h) in [(4, 4), (2, 2), (34, 4), (8, 12), (4, 4)] {
                let first = MuseMetalViTTests.noise(w * 14, h * 14, 0)
                out.fold(try eye.forward(first))
                out.fold(try eye.state(first, layers: 2))
                if w % 4 == 0 && h % 4 == 0 {
                    out.fold(try eye.forward(MusePicture.pair(
                        first, MuseMetalViTTests.noise(w * 14, h * 14, 9))))
                }
            }
            try BitsGate.settle("muse-vision", file: path, out.hash)
        }
    }

    func testTheVisionTowerOfGemmaWritesItsRecordedBytes() throws {
        try BitsGate.gate("gemma-vision", "gemma-4-E4B") { path in
            let model = try GemmaChat(ggufPath: path).model
            let eye = try Gemma4MetalViT(model, ctx: MetalContext(model.gguf))
            var out = Bits()
            for (w, h, pads) in [(6, 6, 0), (6, 6, 9), (30, 21, 0)] {
                let real = (0 ..< w * h).map { i in (i % w, i / w) }
                let pos = real + [(Int, Int)](repeating: (-1, -1),
                                              count: pads)
                let got = try eye.forward(
                    pixels: MetalGolden.fill(pos.count * eye.cfg.patchDim,
                                             seed: 11), pos: pos)
                out.fold(got.tower)
                out.fold(got.proj)
            }
            return out.hash
        }
    }

    func testTheAudioTowerOfGemmaWritesItsRecordedBytes() throws {
        try BitsGate.gate("gemma-audio", "gemma-4-E4B") { path in
            let chat = try GemmaChat(ggufPath: path)
            let ear = try Gemma4MetalAudio(
                chat.model, ctx: MetalContext(chat.model.gguf))
            let bins = chat.melConfig.bins
            var out = Bits()
            for frames in [4, 12, 52, 200] {
                let got = try ear.forward(
                    mel: MetalGolden.fill(frames * bins, seed: 13),
                    frames: frames, bins: bins)
                out.fold(got.tower)
                out.fold(got.proj)
            }
            return out.hash
        }
    }
}
