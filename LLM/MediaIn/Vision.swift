import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

package enum VisionError: Error { case decode }

public enum VisionPreprocess {
    static let maxDecodePx = 4096

    static func decodeCapped(_ data: Data) -> CGImage? {
        decode(data, maxPx: maxDecodePx)
    }

    public static func thumbnail(_ data: Data, maxPx: Int) -> CGImage? {
        decode(data, maxPx: maxPx)
    }

    public static func scaled(_ cg: CGImage, maxPx: Int) -> CGImage? {
        let longest = max(cg.width, cg.height, 1)
        let scale = min(1, Double(maxPx) / Double(longest))
        let w = max(Int((Double(cg.width) * scale).rounded()), 1)
        let h = max(Int((Double(cg.height) * scale).rounded()), 1)
        let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        ctx?.interpolationQuality = .high
        ctx?.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx?.makeImage()
    }

    public static func image(_ data: Data) -> CGImage? {
        CGImageSourceCreateWithData(data as CFData, nil).flatMap { src in
            CGImageSourceCreateImageAtIndex(src, 0, nil)
        }
    }

    public static func jpeg(_ cg: CGImage, quality: Double = 0.7) -> Data? {
        var out: Data? = nil
        let buf = NSMutableData()
        if let dst = CGImageDestinationCreateWithData(
            buf, UTType.jpeg.identifier as CFString, 1, nil) {
            CGImageDestinationAddImage(dst, cg, [
                kCGImageDestinationLossyCompressionQuality: quality,
            ] as CFDictionary)
            if CGImageDestinationFinalize(dst) { out = buf as Data }
        }
        return out
    }

    private static func decode(_ data: Data, maxPx: Int) -> CGImage? {
        var result: CGImage? = nil
        if let src = CGImageSourceCreateWithData(data as CFData, nil) {
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPx,
                kCGImageSourceCreateThumbnailWithTransform: true,
            ]
            result = CGImageSourceCreateThumbnailAtIndex(
                src, 0, opts as CFDictionary)
        }
        return result
    }

    package static func nativeSize(width: Int, height: Int, factor: Int,
                                  maxPixels: Int, minPixels: Int)
        -> (w: Int, h: Int) {
        func by(_ v: Double, _ rule: FloatingPointRoundingRule) -> Int {
            max(factor, Int((v / Double(factor)).rounded(rule)) * factor)
        }
        var w = by(Double(width), .toNearestOrEven)
        var h = by(Double(height), .toNearestOrEven)
        if w * h > maxPixels {
            let beta = (Double(width * height) / Double(maxPixels))
                .squareRoot()
            w = by(Double(width) / beta, .down)
            h = by(Double(height) / beta, .down)
        } else if w * h < minPixels {
            let beta = (Double(minPixels) / Double(width * height))
                .squareRoot()
            w = by(Double(width) * beta, .up)
            h = by(Double(height) * beta, .up)
        }
        return (w, h)
    }

    package static func native(_ img: CGImage, factor: Int, maxPixels: Int,
                              minPixels: Int, mean: [Float],
                              std: [Float]) throws
        -> (pixels: [Float], w: Int, h: Int) {
        precondition(mean.count == 3 && std.count == 3,
                     "a tower names a mean and a std for each of 3 channels")
        let size = nativeSize(width: img.width, height: img.height,
                              factor: factor, maxPixels: maxPixels,
                              minPixels: minPixels)
        let scale = std.map { s in 255 * s }
        let shift = zip(mean, std).map { m, s in m / s }
        var out: (pixels: [Float], w: Int, h: Int)? = nil
        if let rgb = Resample.bicubicRGB(img, size.w, size.h) {
            let pixels = rgb.indices.map { i in
                Float(rgb[i]) / scale[i % 3] - shift[i % 3]
            }
            out = (pixels, size.w, size.h)
        }
        if out == nil { throw VisionError.decode }
        return out!
    }
}

package enum VLPrompt {
    package static let defaultPrompt =
        "The attached image is already encoded by your vision tower; you can "
        + "see it. Describe in detail what you see in this picture."
}
