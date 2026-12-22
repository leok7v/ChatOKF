import CoreGraphics
import Foundation

package struct MusePixels {
    package let pixels: [Float]
    package let width: Int
    package let height: Int
    package let frames: Int

    package init(pixels: [Float], width: Int, height: Int, frames: Int) {
        self.pixels = pixels
        self.width  = width
        self.height = height
        self.frames = frames
    }
}

package enum MusePicture {
    package static let defaultTokens = 1024
    package static let mostTokens = 4096
    package static let frameTokens = 256
    package static let mostFrames = 600
    package static let framesASecond = 2.0

    package static func grid(width: Int, height: Int, cell: Int,
                            most: Int) -> (w: Int, h: Int) {
        var tall = Double(height) / Double(cell)
        var wide = Double(width) / Double(cell)
        let ratio = tall > 0 ? wide / tall : 1
        if tall * wide > Double(most) {
            tall = (Double(most) / ratio).squareRoot()
            wide = tall * ratio
        }
        let near = nearest(tall: tall, wide: wide, most: most,
                           aspect: Double(height) / Double(width))
        return near
            ?? (max(1, Int(wide.rounded(.toNearestOrAwayFromZero))),
                max(1, Int(tall.rounded(.toNearestOrAwayFromZero))))
    }

    private static func nearest(tall: Double, wide: Double, most: Int,
                                aspect: Double) -> (w: Int, h: Int)? {
        var best: (w: Int, h: Int)? = nil
        var least = 0.0
        for h in [Int(tall.rounded(.down)), Int(tall.rounded(.up))] {
            for w in [Int(wide.rounded(.down)), Int(wide.rounded(.up))] {
                let off = abs(Double(h) / Double(w) - aspect)
                let fits = h >= 1 && w >= 1 && h * w <= most
                let more = h * w > (best?.h ?? 0) * (best?.w ?? 0)
                let closer = best == nil || off < least
                    || (off == least && more)
                if fits && closer {
                    best = (w, h)
                    least = off
                }
            }
        }
        return best
    }

    package static func normalized(_ rgb: [UInt8], mean: [Float],
                                  std: [Float]) -> [Float] {
        var px = [Float](repeating: 0, count: rgb.count)
        for i in 0..<rgb.count {
            px[i] = (Float(rgb[i]) / 255 - mean[i % 3]) / std[i % 3]
        }
        return px
    }

    package static func still(_ rgb: [UInt8], width: Int, height: Int,
                             cell: Int, most: Int, mean: [Float],
                             std: [Float]) -> MusePixels {
        let g = grid(width: width, height: height, cell: cell, most: most)
        let fit = Resample.rgb(rgb, width: width, height: height,
                               g.w * cell, g.h * cell, .lanczos)
        return MusePixels(pixels: normalized(fit, mean: mean, std: std),
                          width: g.w * cell, height: g.h * cell, frames: 1)
    }

    package static func raster(_ img: CGImage)
        -> (rgb: [UInt8], width: Int, height: Int)? {
        Resample.rgb(img, img.width, img.height, .lanczos).map { rgb in
            (rgb, img.width, img.height)
        }
    }

    package static func raster(_ data: Data)
        -> (rgb: [UInt8], width: Int, height: Int)? {
        VisionPreprocess.decodeCapped(data).flatMap { img in raster(img) }
    }

    package static func pair(_ first: MusePixels,
                            _ second: MusePixels) -> MusePixels {
        precondition(first.width == second.width
                     && first.height == second.height
                     && first.frames == 1 && second.frames == 1,
                     "the two frames of a pair have one size")
        return MusePixels(pixels: first.pixels + second.pixels,
                          width: first.width, height: first.height,
                          frames: 2)
    }

    static func pixels(_ data: Data, cell: Int, most: Int, mean: [Float],
                       std: [Float]) throws -> MusePixels {
        let out = raster(data).map { r in
            still(r.rgb, width: r.width, height: r.height, cell: cell,
                  most: most, mean: mean, std: std)
        }
        if out == nil { throw VisionError.decode }
        return out!
    }

    package static func frameCount(total: Int, rate: Float) -> Int {
        var n = Int(Double(total) * framesASecond / Double(rate))
        n = min(n, min(mostFrames, total))
        n = max(2, n / 2 * 2)
        return min(n, total)
    }

    package static func frameIndices(total: Int, count n: Int) -> [Int] {
        let last = n > 1 && total > 1 ? total - 1 : 0
        let step = n > 1 ? Float(last) / Float(n - 1) : 0
        var out = [Int](repeating: last, count: n)
        for i in 0..<max(0, n - 1) {
            let near = Float(i) * step
            let far = Float(last).addingProduct(-step, Float(n - 1 - i))
            out[i] = Int(Int32(i < n / 2 ? near : far))
        }
        return out
    }

    package static func stamp(pair: Int, indices: [Int],
                             rate: Float) -> String {
        stamp(pair: pair, seconds: Double(indices[2 * pair]) / Double(rate))
    }

    package static func stamp(pair: Int, seconds: Double) -> String {
        let time = String(format: "Time: %.1fs", seconds)
        return pair == 0 ? time : "<|vid_frame_separator|>" + time
    }
}
