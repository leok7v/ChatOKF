import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

package enum VisionError: Error { case decode }

public enum VisionPreprocess {
    static let maxDecodePx = 4096

    static func decodeCapped(_ data: Data) -> CGImage? {
        decodeCapped(data, JpegPlanes.chosen,
                     srgb: Flags.on("picture-srgb"))
    }

    static func decodeCapped(_ data: Data, _ arm: JpegPlanes.Arm?,
                             srgb matched: Bool) -> CGImage? {
        let img = arm.flatMap { arm in
            JpegPlanes.image(data, arm, maxPx: maxDecodePx)
        } ?? decode(data, maxPx: maxDecodePx)
        return matched ? img.map { img in srgb(img) } : img
    }

    package static func pixels(_ data: Data)
        -> (rgb: [UInt8], w: Int, h: Int)? {
        decodeCapped(data).flatMap { img in
            Resample.bicubicRGB(img, img.width, img.height).map { rgb in
                (rgb, img.width, img.height)
            }
        }
    }

    static func srgb(_ img: CGImage) -> CGImage {
        var out = img
        if let own = img.colorSpace,
           let target = CGColorSpace(name: CGColorSpace.sRGB),
           own.model == .rgb, !CFEqual(own, target),
           !Resample.clear(img.alphaInfo) {
            let ctx = CGContext(
                data: nil, width: img.width, height: img.height,
                bitsPerComponent: 8, bytesPerRow: 0, space: target,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            ctx?.interpolationQuality = .none
            ctx?.draw(img, in: CGRect(x: 0, y: 0, width: img.width,
                                      height: img.height))
            out = ctx?.makeImage() ?? img
        }
        return out
    }

    public static func thumbnail(_ data: Data, maxPx: Int) -> CGImage? {
        decode(data, maxPx: maxPx)
    }

    static func fitted(width: Int, height: Int, maxPx: Int)
        -> (w: Int, h: Int) {
        let longest = max(width, height, 1)
        let scale = min(1, Double(maxPx) / Double(longest))
        return (max(Int((Double(width) * scale).rounded()), 1),
                max(Int((Double(height) * scale).rounded()), 1))
    }

    public static func scaled(_ cg: CGImage, maxPx: Int) -> CGImage? {
        let (w, h) = fitted(width: cg.width, height: cg.height, maxPx: maxPx)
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
