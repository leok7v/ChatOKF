import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import VideoToolbox

package enum JpegPlanes {

    package enum Chroma: String, Sendable { case box, triangle, cubic }

    package enum Matrix: String, Sendable { case integer, float }

    package struct Arm: Sendable {
        package let chroma: Chroma
        package let matrix: Matrix

        package init(_ chroma: Chroma, _ matrix: Matrix) {
            self.chroma = chroma
            self.matrix = matrix
        }
    }

    package struct Planes {
        package let width: Int
        package let height: Int
        package let luma: [UInt8]
        package let cb: [UInt8]
        package let cr: [UInt8]

        package var chromaWidth: Int { (width + 1) / 2 }

        package var chromaHeight: Int { (height + 1) / 2 }

        package init(width: Int, height: Int, luma: [UInt8], cb: [UInt8],
                     cr: [UInt8]) {
            self.width  = width
            self.height = height
            self.luma   = luma
            self.cb     = cb
            self.cr     = cr
        }
    }

    package struct Raster {
        package let rgbx: [UInt8]
        package let width: Int
        package let height: Int
    }

    private final class Slot: @unchecked Sendable {
        var buffer: CVPixelBuffer? = nil
    }

    private struct Taps {
        let weights: [Int32]
        let shift: Int32
    }

    private struct Mix {
        let window: [Int32]
        let shift: Int32
        let matrix: Matrix
    }

    package static let chosen: Arm? = arm(
        chroma: Flags.value("jpeg-chroma") ?? "",
        matrix: Flags.value("jpeg-matrix") ?? "")

    package static func arm(chroma: String, matrix: String) -> Arm? {
        let out = Chroma(rawValue: chroma).flatMap { c in
            Matrix(rawValue: matrix).map { m in Arm(c, m) }
        }
        precondition(out != nil || chroma.isEmpty,
                     "--jpeg-chroma \(chroma) --jpeg-matrix \(matrix): the "
                     + "chroma is box, triangle or cubic and the matrix is "
                     + "integer or float")
        return out
    }

    package static func image(_ data: Data, _ arm: Arm,
                              maxPx: Int) -> CGImage? {
        var out: CGImage? = nil
        if let size = size420(data),
           let src = CGImageSourceCreateWithData(data as CFData, nil),
           let turn = orientation(src), let space = space(src),
           let planes = planes(data, size) {
            let upright = turned(rgbx(planes, arm), turn)
            out = image(capped(upright, maxPx), space)
        }
        return out
    }

    private static func frameOrScan(_ marker: Int) -> Bool {
        (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4
            && marker != 0xCC) || marker == 0xDA
    }

    package static func size420(_ data: Data) -> (w: Int, h: Int)? {
        let n = data.count
        func at(_ i: Int) -> Int { Int(data[data.startIndex + i]) }
        var pos = 2
        while pos + 4 <= n && at(pos) == 0xFF && !frameOrScan(at(pos + 1)) {
            pos += 2 + (at(pos + 2) << 8 | at(pos + 3))
        }
        var out: (w: Int, h: Int)? = nil
        if pos + 19 <= n && at(0) == 0xFF && at(1) == 0xD8
            && at(pos) == 0xFF && at(pos + 1) == 0xC0 && at(pos + 4) == 8
            && at(pos + 9) == 3 && at(pos + 11) == 0x22
            && at(pos + 14) == 0x11 && at(pos + 17) == 0x11 {
            out = (at(pos + 7) << 8 | at(pos + 8),
                   at(pos + 5) << 8 | at(pos + 6))
        }
        return out
    }

    private static func orientation(_ src: CGImageSource) -> Int? {
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil)
            as? [CFString: Any]
        let turn = (props?[kCGImagePropertyOrientation] as? Int) ?? 1
        return (1...8).contains(turn) ? turn : nil
    }

    private static func space(_ src: CGImageSource) -> CGColorSpace? {
        CGImageSourceCreateImageAtIndex(src, 0, nil).flatMap { img in
            Resample.space(img)
        }
    }

    private static func description(_ size: (w: Int, h: Int))
        -> CMFormatDescription? {
        var out: CMFormatDescription? = nil
        let status = CMVideoFormatDescriptionCreate(
            allocator: nil, codecType: kCMVideoCodecType_JPEG,
            width: Int32(size.w), height: Int32(size.h), extensions: nil,
            formatDescriptionOut: &out)
        return status == noErr ? out : nil
    }

    private static func session(_ desc: CMFormatDescription)
        -> VTDecompressionSession? {
        var out: VTDecompressionSession? = nil
        let key =
            kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder
        let hardware = [key: true] as CFDictionary
        let planes = [
            kCVPixelBufferPixelFormatTypeKey:
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        ] as CFDictionary
        let status = VTDecompressionSessionCreate(
            allocator: nil, formatDescription: desc,
            decoderSpecification: hardware, imageBufferAttributes: planes,
            outputCallback: nil, decompressionSessionOut: &out)
        return status == noErr ? out : nil
    }

    private static func sample(_ data: Data, _ desc: CMFormatDescription)
        -> CMSampleBuffer? {
        var block: CMBlockBuffer? = nil
        var out: CMSampleBuffer? = nil
        var size = data.count
        let made = CMBlockBufferCreateWithMemoryBlock(
            allocator: nil, memoryBlock: nil, blockLength: size,
            blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
            dataLength: size, flags: 0, blockBufferOut: &block)
        if made == noErr, let block {
            let filled = data.withUnsafeBytes { bytes in
                CMBlockBufferReplaceDataBytes(
                    with: bytes.baseAddress!, blockBuffer: block,
                    offsetIntoDestination: 0, dataLength: bytes.count)
            }
            if filled == noErr {
                _ = CMSampleBufferCreateReady(
                    allocator: nil, dataBuffer: block,
                    formatDescription: desc, sampleCount: 1,
                    sampleTimingEntryCount: 0, sampleTimingArray: nil,
                    sampleSizeEntryCount: 1, sampleSizeArray: &size,
                    sampleBufferOut: &out)
            }
        }
        return out
    }

    private static func frame(_ session: VTDecompressionSession,
                              _ sample: CMSampleBuffer) -> CVPixelBuffer? {
        let slot = Slot()
        let status = VTDecompressionSessionDecodeFrame(
            session, sampleBuffer: sample, flags: [], infoFlagsOut: nil
        ) { status, _, buffer, _, _ in
            if status == noErr { slot.buffer = buffer }
        }
        return status == noErr ? slot.buffer : nil
    }

    private static func planes(_ buffer: CVPixelBuffer,
                               _ size: (w: Int, h: Int)) -> Planes? {
        var out: Planes? = nil
        let cw = (size.w + 1) / 2, ch = (size.h + 1) / 2
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        if CVPixelBufferGetPixelFormatType(buffer)
            == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
           CVPixelBufferGetWidthOfPlane(buffer, 0) == size.w,
           CVPixelBufferGetHeightOfPlane(buffer, 0) == size.h,
           CVPixelBufferGetWidthOfPlane(buffer, 1) == cw,
           CVPixelBufferGetHeightOfPlane(buffer, 1) == ch,
           let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
           let c = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) {
            let yRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            let cRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            var luma = [UInt8](repeating: 0, count: size.w * size.h)
            var cb = [UInt8](repeating: 0, count: cw * ch)
            var cr = cb
            for row in 0..<size.h {
                for x in 0..<size.w {
                    luma[row * size.w + x] = y.load(
                        fromByteOffset: row * yRow + x, as: UInt8.self)
                }
            }
            for row in 0..<ch {
                for x in 0..<cw {
                    let at = row * cRow + x * 2
                    cb[row * cw + x] = c.load(fromByteOffset: at,
                                              as: UInt8.self)
                    cr[row * cw + x] = c.load(fromByteOffset: at + 1,
                                              as: UInt8.self)
                }
            }
            out = Planes(width: size.w, height: size.h, luma: luma, cb: cb,
                         cr: cr)
        }
        CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        return out
    }

    private static func planes(_ data: Data,
                               _ size: (w: Int, h: Int)) -> Planes? {
        var out: Planes? = nil
        if let desc = description(size), let session = session(desc) {
            out = sample(data, desc).flatMap { sample in
                frame(session, sample)
            }.flatMap { buffer in planes(buffer, size) }
            VTDecompressionSessionInvalidate(session)
        }
        return out
    }

    private static func taps(_ chroma: Chroma) -> Taps {
        let out: Taps
        switch chroma {
        case .box:      out = Taps(weights: [0, 0, 1, 0], shift: 0)
        case .triangle: out = Taps(weights: [0, 1, 3, 0], shift: 2)
        case .cubic:    out = Taps(weights: [-3, 29, 111, -9], shift: 7)
        }
        return out
    }

    private static func blend(_ plane: [UInt8], _ p: Planes, _ y: Int,
                              _ window: [Int32], _ col: inout [Int32]) {
        let cw = p.chromaWidth
        for cx in 0..<(cw + 4) { col[cx] = 0 }
        for k in 0..<5 {
            let weight = window[(y & 1) * 5 + k]
            let row = min(max(y / 2 - 2 + k, 0), p.chromaHeight - 1) * cw
            if weight != 0 {
                for cx in 0..<cw {
                    col[cx + 2] += weight * Int32(plane[row + cx])
                }
            }
        }
        for edge in 0..<2 {
            col[edge] = col[2]
            col[cw + 2 + edge] = col[cw + 1]
        }
    }

    private static func whole(_ y: Int32, _ u: Int32, _ v: Int32,
                              _ odd: Int32, _ shift: Int32) -> SIMD3<Int32> {
        let bias = max(((Int32(1) << shift) >> 1) - odd, 0)
        let cb = min(max((u + bias) >> shift, 0), 255) - 128
        let cr = min(max((v + bias) >> shift, 0), 255) - 128
        return SIMD3(y + ((91881 * cr + 32768) >> 16),
                     y + ((-22554 * cb - 46802 * cr + 32768) >> 16),
                     y + ((116130 * cb + 32768) >> 16))
    }

    private static func real(_ y: Int32, _ u: Int32, _ v: Int32,
                             _ unit: Float) -> SIMD3<Int32> {
        let cb = Float(u) * unit - 128
        let cr = Float(v) * unit - 128
        let rgb = SIMD3<Float>(
            1.402 * cr, -0.344136286 * cb - 0.714136286 * cr, 1.772 * cb)
            + Float(y)
        return SIMD3<Int32>(rgb.rounded(.toNearestOrAwayFromZero))
    }

    private static func convert(_ p: Planes, _ y: Int, _ cb: [Int32],
                                _ cr: [Int32], _ mix: Mix,
                                _ out: inout [UInt8]) {
        let unit = 1 / Float(Int32(1) << mix.shift)
        for x in 0..<p.width {
            let at = (x & 1) * 5, j = x / 2
            var u: Int32 = 0
            var v: Int32 = 0
            for k in 0..<5 {
                u += mix.window[at + k] * cb[j + k]
                v += mix.window[at + k] * cr[j + k]
            }
            let luma = Int32(p.luma[y * p.width + x])
            let rgb: SIMD3<Int32>
            switch mix.matrix {
            case .integer: rgb = whole(luma, u, v, Int32(x & 1), mix.shift)
            case .float:   rgb = real(luma, u, v, unit)
            }
            let px = SIMD3<UInt8>(clamping: rgb)
            for c in 0..<3 { out[(y * p.width + x) * 4 + c] = px[c] }
        }
    }

    package static func rgbx(_ p: Planes, _ arm: Arm) -> Raster {
        let taps = taps(arm.chroma)
        let mix = Mix(window: taps.weights + [0, 0] + taps.weights.reversed(),
                      shift: taps.shift * 2, matrix: arm.matrix)
        var out = [UInt8](repeating: 255, count: p.width * p.height * 4)
        var cb = [Int32](repeating: 0, count: p.chromaWidth + 4)
        var cr = cb
        for y in 0..<p.height {
            blend(p.cb, p, y, mix.window, &cb)
            blend(p.cr, p, y, mix.window, &cr)
            convert(p, y, cb, cr, mix, &out)
        }
        return Raster(rgbx: out, width: p.width, height: p.height)
    }

    private static func source(_ x: Int, _ y: Int, _ r: Raster,
                               _ orientation: Int) -> Int {
        let w = r.width, h = r.height
        let at: (x: Int, y: Int)
        switch orientation {
        case 1: at = (x, y)
        case 2: at = (w - 1 - x, y)
        case 3: at = (w - 1 - x, h - 1 - y)
        case 4: at = (x, h - 1 - y)
        case 5: at = (y, x)
        case 6: at = (y, h - 1 - x)
        case 7: at = (w - 1 - y, h - 1 - x)
        case 8: at = (w - 1 - y, x)
        default: preconditionFailure("EXIF orientation \(orientation)")
        }
        return at.y * w + at.x
    }

    package static func turned(_ r: Raster, _ orientation: Int) -> Raster {
        let w = orientation > 4 ? r.height : r.width
        let h = orientation > 4 ? r.width : r.height
        var out = r.rgbx
        if orientation != 1 {
            for y in 0..<h {
                for x in 0..<w {
                    let from = source(x, y, r, orientation) * 4
                    let to = (y * w + x) * 4
                    for c in 0..<4 { out[to + c] = r.rgbx[from + c] }
                }
            }
        }
        return Raster(rgbx: out, width: w, height: h)
    }

    private static func capped(_ r: Raster, _ maxPx: Int) -> Raster {
        let fit = VisionPreprocess.fitted(width: r.width, height: r.height,
                                          maxPx: maxPx)
        var out = r
        if fit.w != r.width || fit.h != r.height {
            out = Raster(rgbx: Resample.resized(
                r.rgbx, width: r.width, height: r.height, fit.w, fit.h,
                .bicubic), width: fit.w, height: fit.h)
        }
        return out
    }

    private static func image(_ r: Raster, _ space: CGColorSpace) -> CGImage? {
        CGDataProvider(data: Data(r.rgbx) as CFData).flatMap { bytes in
            CGImage(width: r.width, height: r.height, bitsPerComponent: 8,
                    bitsPerPixel: 32, bytesPerRow: r.width * 4, space: space,
                    bitmapInfo: CGBitmapInfo(
                        rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                    provider: bytes, decode: nil, shouldInterpolate: false,
                    intent: .defaultIntent)
        }
    }
}
