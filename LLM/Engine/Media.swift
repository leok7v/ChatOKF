import CoreGraphics
import Foundation

public struct Modalities: Sendable {
    public let images: Bool
    public let audio: Bool
    public let video: Bool

    package init(images: Bool, audio: Bool, video: Bool) {
        self.images = images
        self.audio = audio
        self.video = video
    }

    public static let none = Modalities(images: false, audio: false,
                                        video: false)
    package var any: Bool { images || audio || video }
}

public enum SoftTokens {
    public static let standard = 280
    public static let widest = 1120
}

public struct Attached: Sendable {
    public var parts: [ContentPart]
    public var spans: [SoftSpan]

    public init(parts: [ContentPart] = [], spans: [SoftSpan] = []) {
        self.parts = parts
        self.spans = spans
    }

    public var rows: Int {
        spans.reduce(0) { sum, span in sum + span.rows }
    }

    public mutating func append(_ other: Attached) {
        parts.append(contentsOf: other.parts)
        spans.append(contentsOf: other.spans)
    }
}

public struct MediaError: Error, CustomStringConvertible {
    public let description: String

    package init(_ description: String) {
        self.description = description
    }
}

package struct VideoStrip {
    package let placeholder: Int32
    package let begin: Int32
    package let end: Int32
    package private(set) var ids: [Int32] = []
    package private(set) var features: [Float] = []
    package private(set) var grid: (h: Int, w: Int)? = nil

    package init(placeholder: Int32, begin: Int32, end: Int32) {
        self.placeholder = placeholder
        self.begin = begin
        self.end = end
    }

    package mutating func add(stamp: [Int32], rows: [Float], count: Int,
                             grid g: (h: Int, w: Int)? = nil) {
        ids.append(contentsOf: stamp)
        ids.append(contentsOf: SoftSpan.bracket(
            begin: begin, placeholder: placeholder, end: end, count: count))
        features.append(contentsOf: rows)
        grid = g
    }

    package enum Bracket {
        case template
        case block
    }

    package func span(bracket: Bracket) throws -> SoftSpan {
        if ids.isEmpty {
            throw MediaError("That video could not be read. This device may "
                + "not support the format it was compressed with.")
        }
        return SoftSpan(placeholder: placeholder, ids: ids,
                        features: features, grid: grid,
                        wrap: bracket == .block ? (begin: begin, end: end)
                                                : nil)
    }
}

public protocol Senses: AnyObject, Sendable {
    var modalities: Modalities { get }
    var audioSampleRate: Double { get }
    var maxAudioSeconds: Double { get }
    func image(_ data: Data, budget: Int) throws -> Attached
    func audio(_ pcm: [Float]) throws -> [SoftSpan]
    func audio(url: URL) async throws -> [SoftSpan]
    func video(url: URL, budget: Int,
               onFrame: ((CGImage, Double) -> Void)?) async throws -> Attached
}
