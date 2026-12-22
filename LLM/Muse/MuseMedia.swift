import CoreGraphics
import Foundation

struct MuseMarks {
    let patch: Int32
    let imageStart: Int32
    let imageEnd: Int32
    let video: Int32
    let vidStart: Int32
    let vidEnd: Int32

    init(_ tokenizer: any Tokenizing) throws {
        func one(_ text: String) throws -> Int32 {
            let ids = tokenizer.encode(text, addSpecial: true)
            if ids.count != 1 {
                throw GGUFErr.parse("the tokenizer of the model file has "
                    + "no token \(text), and a picture needs it")
            }
            return ids[0]
        }
        patch = try one("<|patch|>")
        imageStart = try one("<|image_start|>")
        imageEnd = try one("<|image_end|>")
        video = try one("<|video|>")
        vidStart = try one("<|vid_start|>")
        vidEnd = try one("<|vid_end|>")
    }

    func picture(_ rows: [Float], count: Int) -> SoftSpan {
        SoftSpan.bracketed(begin: imageStart, placeholder: patch,
                           end: imageEnd, count: count, features: rows)
    }
}

struct MuseClip {
    private(set) var ids: [Int32] = []
    private(set) var features: [Float] = []
    private(set) var pairs = 0

    mutating func add(stamp: [Int32], rows: [Float], count: Int,
                      pad: Int32) {
        ids.append(contentsOf: stamp)
        ids.append(contentsOf: [Int32](repeating: pad, count: count))
        features.append(contentsOf: rows)
        pairs += 1
    }

    func span(_ marks: MuseMarks) throws -> SoftSpan {
        if pairs == 0 {
            throw MediaError("That video could not be read. This device may "
                + "not support the format it was compressed with.")
        }
        return SoftSpan(placeholder: marks.video,
                        ids: [marks.vidStart] + ids + [marks.vidEnd],
                        features: features)
    }
}

package final class MuseMedia: Senses, @unchecked Sendable {

    enum Source {
        case file(String)
        case held(GGUF, MetalContext)
    }

    private let source: Source
    private let tokenizer: any Tokenizing
    private let marks: MuseMarks
    private var vit: MuseMetalViT?
    private let lock = NSLock()

    init(_ source: Source, tokenizer: any Tokenizing) throws {
        self.source = source
        self.tokenizer = tokenizer
        marks = try MuseMarks(tokenizer)
    }

    package var modalities: Modalities {
        Modalities(images: true, audio: false, video: true)
    }

    func tower() throws -> MuseMetalViT {
        lock.lock()
        defer { lock.unlock() }
        var made = vit
        if made == nil {
            switch source {
            case .file(let path): made = try MuseMetalViT(path: path)
            case .held(let g, let ctx): made = try MuseMetalViT(g, ctx: ctx)
            }
        }
        vit = made
        return made!
    }

    package func image(_ data: Data, budget: Int) throws -> Attached {
        let t = try tower()
        let c = t.cfg
        let px = try? MusePicture.pixels(
            data, cell: c.cell,
            most: min(max(1, budget), MusePicture.mostTokens),
            mean: c.mean, std: c.std)
        if px == nil { throw MediaError("That picture could not be read.") }
        let rows = try t.forward(px!)
        return Attached(parts: [.image], spans: [
            marks.picture(rows, count: rows.count / c.projDim)])
    }

    package var audioSampleRate: Double { 0 }

    package func audio(_ pcm: [Float]) throws -> [SoftSpan] {
        throw MediaError("This model cannot hear.")
    }

    package var maxAudioSeconds: Double { 0 }

    package func audio(url: URL) async throws -> [SoftSpan] {
        throw MediaError("This model cannot hear.")
    }

    package func video(url: URL, budget: Int,
                      onFrame: ((CGImage, Double) -> Void)?)
        async throws -> Attached {
        let t = try tower()
        let c = t.cfg
        let most = min(max(1, budget), MusePicture.frameTokens)
        var clip = MuseClip()
        var held: (px: MusePixels, at: Double)? = nil
        func encode(_ a: MusePixels, _ b: MusePixels, at: Double) throws {
            let rows = try t.forward(MusePicture.pair(a, b))
            let stamp = MusePicture.stamp(pair: clip.pairs, seconds: at)
            clip.add(stamp: tokenizer.encode(stamp, addSpecial: true),
                     rows: rows, count: rows.count / c.projDim,
                     pad: marks.video)
        }
        try await VideoFrames.stream(url: url, pick: { total, rate in
            MusePicture.frameIndices(
                total: total,
                count: MusePicture.frameCount(total: total, rate: rate))
        }) { img, at in
            onFrame?(img, at)
            let px = MusePicture.raster(img).map { r in
                MusePicture.still(r.rgb, width: r.width, height: r.height,
                                  cell: c.cell * c.pool, most: most,
                                  mean: c.mean, std: c.std)
            }
            if let first = held, let second = px {
                try encode(first.px, second, at: first.at)
                held = nil
            } else if let one = px {
                held = (one, at)
            }
        }
        if let last = held { try encode(last.px, last.px, at: last.at) }
        return Attached(parts: [.video], spans: [try clip.span(marks)])
    }
}
