import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import LLM

struct JpegPlanesTests {

    private static let triangle = JpegPlanes.Arm(.triangle, .integer)

    private static func fixture(_ name: String) throws -> Data {
        try Data(contentsOf: URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures/vl/" + name))
    }

    private static func thumbnail(_ data: Data) -> CGImage? {
        CGImageSourceCreateWithData(data as CFData, nil).flatMap { src in
            CGImageSourceCreateThumbnailAtIndex(src, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: 4096,
                kCGImageSourceCreateThumbnailWithTransform: true,
            ] as CFDictionary)
        }
    }

    private static func bytes(_ img: CGImage?) -> [UInt8]? {
        img.flatMap { img in
            Resample.bicubicRGB(img, img.width, img.height)
        }
    }

    private static func apart(_ a: [UInt8], _ b: [UInt8]) -> Double {
        var sum = 0
        for i in 0 ..< min(a.count, b.count) {
            sum += abs(Int(a[i]) - Int(b[i]))
        }
        return a.count == b.count ? Double(sum) / Double(max(a.count, 1))
            : Double.infinity
    }

    private static func edge() -> JpegPlanes.Planes {
        JpegPlanes.Planes(
            width: 4, height: 2, luma: [UInt8](repeating: 128, count: 8),
            cb: [108, 148], cr: [128, 128])
    }

    private static func blues(_ arm: JpegPlanes.Arm) -> [UInt8] {
        let r = JpegPlanes.rgbx(edge(), arm)
        return (0 ..< 4).map { x in r.rgbx[x * 4 + 2] }
    }

    @Test func withTheKnobsOffAJpegDecodesAsTheThumbnailCallOfImageIO()
        throws {
        #expect(JpegPlanes.chosen == nil)
        #expect(!Flags.on("picture-srgb"))
        for name in ["ad-rexall.jpg", "newspaper-1946.jpeg", "elephant.jpeg",
                     "handwriting-audit.jpeg", "ad-hills-theatre.jpg"] {
            let data = try JpegPlanesTests.fixture(name)
            let ours = try #require(JpegPlanesTests.bytes(
                VisionPreprocess.decodeCapped(data)))
            let theirs = try #require(JpegPlanesTests.bytes(
                JpegPlanesTests.thumbnail(data)))
            #expect(ours == theirs, "\(name) changed with the knobs off")
        }
    }

    @Test func aFlatPlaneOfRedConvertsToRedInBothMatrices() {
        let red = JpegPlanes.Planes(
            width: 2, height: 2, luma: [76, 76, 76, 76], cb: [85],
            cr: [255])
        for matrix in [JpegPlanes.Matrix.integer, .float] {
            for chroma in [JpegPlanes.Chroma.box, .triangle, .cubic] {
                let r = JpegPlanes.rgbx(red, JpegPlanes.Arm(chroma, matrix))
                #expect(r.rgbx == [254, 0, 0, 255, 254, 0, 0, 255,
                                   254, 0, 0, 255, 254, 0, 0, 255])
            }
        }
    }

    @Test func eachFilterWidensAStepOfColourByItsOwnWeights() {
        for matrix in [JpegPlanes.Matrix.integer, .float] {
            #expect(JpegPlanesTests.blues(JpegPlanes.Arm(.box, matrix))
                    == [93, 93, 163, 163])
            #expect(JpegPlanesTests.blues(JpegPlanes.Arm(.triangle, matrix))
                    == [93, 110, 146, 163])
        }
        #expect(JpegPlanesTests.blues(JpegPlanes.Arm(.cubic, .float))
                == [88, 107, 149, 168])
    }

    @Test func aBaselineFileWithHalfSizeColourDecodesNearImageIO() throws {
        let data = try JpegPlanesTests.fixture("ad-rexall.jpg")
        let size = try #require(JpegPlanes.size420(data))
        #expect(size.w == 231 && size.h == 375)
        let today = try #require(JpegPlanesTests.bytes(
            JpegPlanesTests.thumbnail(data)))
        for chroma in [JpegPlanes.Chroma.box, .triangle, .cubic] {
            let img = try #require(JpegPlanes.image(
                data, JpegPlanes.Arm(chroma, .float), maxPx: 4096))
            #expect(img.width == 231 && img.height == 375)
            let ours = try #require(JpegPlanesTests.bytes(img))
            let mean = JpegPlanesTests.apart(ours, today)
            #expect(mean > 0 && mean < 2, "\(chroma) is \(mean) from today")
        }
    }

    @Test func aPictureOverTheCapComesBackAtTheCap() throws {
        let data = try JpegPlanesTests.fixture("ad-rexall.jpg")
        let img = try #require(JpegPlanes.image(
            data, JpegPlanesTests.triangle, maxPx: 75))
        #expect(img.width == 46 && img.height == 75)
    }

    @Test func aFileOfAnotherKindFallsBackToImageIO() throws {
        let data = try JpegPlanesTests.fixture("elephant.jpeg")
        #expect(JpegPlanes.size420(data) == nil)
        #expect(JpegPlanes.image(data, JpegPlanesTests.triangle,
                                 maxPx: 4096) == nil)
        let ours = try #require(JpegPlanesTests.bytes(
            VisionPreprocess.decodeCapped(data, JpegPlanesTests.triangle,
                                          srgb: false)))
        let theirs = try #require(JpegPlanesTests.bytes(
            JpegPlanesTests.thumbnail(data)))
        #expect(ours == theirs)
        let png = try JpegPlanesTests.fixture("cat.png")
        #expect(JpegPlanes.size420(png) == nil)
        #expect(JpegPlanes.size420(Data([0xFF, 0xD8, 0xFF])) == nil)
    }

    private static func quadrants(turn: Int) throws -> Data {
        let w = 64, h = 32
        let ctx = try #require(CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let shades: [(CGFloat, CGFloat, CGFloat)] = [
            (0.9, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.9),
            (0.9, 0.9, 0.2),
        ]
        for q in 0 ..< 4 {
            ctx.setFillColor(red: shades[q].0, green: shades[q].1,
                             blue: shades[q].2, alpha: 1)
            ctx.fill(CGRect(x: (q % 2) * w / 2, y: (q / 2) * h / 2,
                            width: w / 2, height: h / 2))
        }
        let img = try #require(ctx.makeImage())
        let buf = NSMutableData()
        let dst = try #require(CGImageDestinationCreateWithData(
            buf, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(dst, img, [
            kCGImagePropertyOrientation: turn,
            kCGImageDestinationLossyCompressionQuality: 0.6,
        ] as CFDictionary)
        #expect(CGImageDestinationFinalize(dst))
        return buf as Data
    }

    @Test func eachTurnOfExifGivesThePictureOfImageIO() throws {
        for turn in 1 ... 8 {
            let data = try JpegPlanesTests.quadrants(turn: turn)
            let img = try #require(JpegPlanes.image(
                data, JpegPlanesTests.triangle, maxPx: 4096),
                "turn \(turn) is not a baseline file with 4:2:0 colour")
            let today = try #require(JpegPlanesTests.thumbnail(data))
            #expect(img.width == today.width && img.height == today.height)
            let mean = JpegPlanesTests.apart(
                try #require(JpegPlanesTests.bytes(img)),
                try #require(JpegPlanesTests.bytes(today)))
            #expect(mean < 3, "turn \(turn) is \(mean) from ImageIO")
        }
    }

    private static func flat(_ space: CGColorSpace) -> CGImage? {
        let px = (0 ..< 8 * 8 * 4).map { i in
            UInt8([230, 40, 30, 255][i % 4])
        }
        return CGDataProvider(data: Data(px) as CFData).flatMap { bytes in
            CGImage(width: 8, height: 8, bitsPerComponent: 8,
                    bitsPerPixel: 32, bytesPerRow: 32, space: space,
                    bitmapInfo: CGBitmapInfo(
                        rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                    provider: bytes, decode: nil, shouldInterpolate: false,
                    intent: .defaultIntent)
        }
    }

    @Test func aPictureInDisplayP3BecomesSrgbAndAPictureInSrgbStays()
        throws {
        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let srgb = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let wide = try #require(JpegPlanesTests.flat(p3))
        let plain = try #require(JpegPlanesTests.flat(srgb))
        let kept = try #require(JpegPlanesTests.bytes(plain))
        #expect(JpegPlanesTests.bytes(VisionPreprocess.srgb(plain)) == kept)
        #expect(JpegPlanesTests.bytes(wide) == kept)
        let matched = try #require(JpegPlanesTests.bytes(
            VisionPreprocess.srgb(wide)))
        #expect(matched[0] > 240 && matched[1] < 30,
                "the red of Display P3 is \(matched.prefix(3)) in sRGB")
    }
}
