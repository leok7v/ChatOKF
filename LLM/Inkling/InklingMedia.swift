import CoreGraphics
import Foundation

public final class InklingMedia: Senses, @unchecked Sendable {
    static let pad = "<|unused_200054|>"
    static let projector = "inkling2v"

    private let engine: InklingMetal
    private let pad: Int32
    private var vit: InklingMetalViT?

    init(engine: InklingMetal, pad: Int32) {
        self.engine = engine
        self.pad = pad
    }

    public var modalities: Modalities {
        Modalities(images: true, audio: false, video: false)
    }

    public var audioSampleRate: Double { 0 }
    public var maxAudioSeconds: Double { 0 }

    func tower() throws -> InklingMetalViT {
        if vit == nil {
            vit = try InklingMetalViT(engine.model.gguf, ctx: engine.ctx)
        }
        return vit!
    }

    public func image(_ data: Data, budget: Int) throws -> Attached {
        let t = try tower()
        let c = t.cfg
        let most = min(max(1, budget), InklingImage.defaultTokens)
        let px = try? InklingImage.pixels(
            data, align: c.align, maxPixels: most * c.align * c.align,
            mean: c.mean, std: c.std)
        if px == nil { throw MediaError("That picture could not be read.") }
        let rows = try t.forward(px!)
        let count = rows.count / c.projDim
        return Attached(parts: [.image], spans: [SoftSpan(
            placeholder: pad,
            ids: [Int32](repeating: pad, count: count),
            features: rows)])
    }

    public func audio(_ pcm: [Float]) throws -> [SoftSpan] {
        throw MediaError("This model cannot hear.")
    }

    public func audio(url: URL) async throws -> [SoftSpan] {
        throw MediaError("This model cannot hear.")
    }

    public func video(url: URL, budget: Int,
                      onFrame: ((CGImage, Double) -> Void)?)
        async throws -> Attached {
        throw MediaError("This model cannot watch a video.")
    }
}
