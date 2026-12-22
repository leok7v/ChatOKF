import Foundation
import Testing
@testable import LLM

@Suite(.enabled(
    if: museGgufPath != nil,
    Comment(rawValue: "no \(museFile): clone \(museRepo) under "
        + "~/huggingface.co or ~/Models")))
struct MuseMediaTests {

    private static func asked(_ parts: [ContentPart]) throws -> String {
        try GlimmerWireTests.render([AgentMessage(
            role: "user", content: "", contentParts: parts)])
    }

    @Test func theMarksAreTheIdsOfTheFile() throws {
        let tok = try Family.wire(try #require(museGgufPath)).tokens
        let m = try MuseMarks(tok)
        #expect(m.patch == 200092 && m.video == 200091)
        #expect(m.imageStart == 200080 && m.imageEnd == 200081)
        #expect(m.vidStart == 200082 && m.vidEnd == 200083)
    }

    @Test func aPictureIsItsRowsBetweenTheImageMarks() throws {
        let tok = try Family.wire(try #require(museGgufPath)).tokens
        let m = try MuseMarks(tok)
        let text = try MuseMediaTests.asked([
            .text("Picture 1: "), .image, .text("Picture 2: "), .image,
            .text("Compare them.")])
        let spans = [3, 5].map { rows in
            m.picture([Float](repeating: 0, count: rows * 2), count: rows)
        }
        let ids = Continuation.expandSpans(
            tok.encode(text, addSpecial: true), spans)
        let plain = tok.encode(
            "Picture 1: <|image_start|><|patch|><|patch|><|patch|>"
                + "<|image_end|>Picture 2: <|image_start|><|patch|><|patch|>"
                + "<|patch|><|patch|><|patch|><|image_end|>Compare them.",
            addSpecial: true)
        let at = ids.firstIndex(of: plain[0]) ?? 0
        #expect(text.contains("Picture 1: <|patch|>Picture 2: <|patch|>"))
        #expect(Array(ids[at ..< min(ids.count, at + plain.count)]) == plain,
                "the prompt is \(ids)")
        #expect(ids.filter { id in id == m.patch }.count == 8)
        #expect(spans[1].rows == 5)
    }

    @Test func aClipIsItsPairsBehindTheirTimesWithNoImageMark() throws {
        let tok = try Family.wire(try #require(museGgufPath)).tokens
        let m = try MuseMarks(tok)
        var clip = MuseClip()
        #expect(throws: MediaError.self) { try clip.span(m) }
        for at in [0.0, 2.2] {
            let stamp = MusePicture.stamp(pair: clip.pairs, seconds: at)
            clip.add(stamp: tok.encode(stamp, addSpecial: true),
                     rows: [Float](repeating: 0, count: 6), count: 3,
                     pad: m.video)
        }
        let span = try clip.span(m)
        let text = try MuseMediaTests.asked([.video, .text("What moves?")])
        let ids = Continuation.expandSpans(
            tok.encode(text, addSpecial: true), [span])
        let plain = tok.encode(
            "<|vid_start|>Time: 0.0s<|video|><|video|><|video|>"
                + "<|vid_frame_separator|>Time: 2.2s<|video|><|video|>"
                + "<|video|><|vid_end|>What moves?", addSpecial: true)
        let at = ids.firstIndex(of: m.vidStart) ?? 0
        #expect(text.contains("<|video|>What moves?"))
        #expect(Array(ids[at ..< min(ids.count, at + plain.count)]) == plain,
                "the prompt is \(ids)")
        #expect(span.rows == 6 && span.features.count == 12)
        #expect(!ids.contains(m.imageStart) && !ids.contains(m.imageEnd))
    }
}
