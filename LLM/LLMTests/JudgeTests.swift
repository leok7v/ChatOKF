import CoreGraphics
import XCTest
@testable import LLM

private final class Eye: Senses, @unchecked Sendable {
    var modalities: Modalities {
        Modalities(images: true, audio: false, video: false)
    }
    var audioSampleRate: Double { 0 }
    var maxAudioSeconds: Double { 0 }

    func image(_ data: Data, budget: Int) throws -> Attached {
        Attached(parts: [.image], spans: [
            SoftSpan(placeholder: Tape.image, ids: [Tape.image, Tape.image],
                     features: [0, 0, 0, 0]),
        ])
    }

    func audio(_ pcm: [Float]) throws -> [SoftSpan] {
        throw MediaError("no ear")
    }

    func audio(url: URL) async throws -> [SoftSpan] {
        throw MediaError("no ear")
    }

    func video(url: URL, budget: Int,
               onFrame: ((CGImage, Double) -> Void)?) async throws
        -> Attached {
        throw MediaError("no video")
    }
}

final class JudgeTests: XCTestCase {

    private let chatml = Tape.chatml()

    func testAnItemAfterOneWithNoSharedHeadLaysOnTheHeadAgain()
        async throws {
        let tape = Tape(scripts: [], vocab: [:])
        let judge = Judge(backend: Lane(engine: tape, tokenizer: tape),
                          template: chatml, vocabSize: 256, media: Eye())
        let picture = FileManager.default.temporaryDirectory
            .appendingPathComponent("judge-" + UUID().uuidString)
        try Data([1, 2, 3]).write(to: picture)
        defer { try? FileManager.default.removeItem(at: picture) }
        let items = [
            JudgeItem(text: "plum", gold: "yes", images: nil),
            JudgeItem(text: "this", gold: "yes", images: [picture.path]),
            JudgeItem(text: "iron", gold: "no", images: nil),
        ]
        let task = JudgeTask(name: "t", system: nil,
                             frame: "Is {item} a fruit?",
                             options: ["yes", "no"], items: items,
                             exact: nil)
        try await judge.run(task, LogitTap()) { _ in }
        XCTAssertEqual(tape.kvText, judge.prompt(task, "iron"))
    }

    func testASecondTaskWithTheSameHeadLaysTheHeadOneTime() async throws {
        let tape = Tape(scripts: [], vocab: [:])
        let judge = Judge(backend: Lane(engine: tape, tokenizer: tape),
                          template: chatml, vocabSize: 256)
        let first = JudgeTask(name: "t", frame: "Is {item} a fruit?",
                              options: ["yes", "no"], items: ["plum"])
        let second = JudgeTask(name: "t", frame: "Is {item} a fruit?",
                               options: ["yes", "no"], items: ["iron"])
        _ = try await judge.shares(of: first)
        let resets = tape.resets
        _ = try await judge.shares(of: second)
        XCTAssertEqual(tape.resets, resets)
        XCTAssertEqual(tape.kvText, judge.prompt(second, "iron"))
        let other = JudgeTask(name: "u", frame: "Does {item} rust?",
                              options: ["yes", "no"], items: ["iron"])
        _ = try await judge.shares(of: other)
        XCTAssertEqual(tape.resets, resets + 1)
        XCTAssertEqual(tape.kvText, judge.prompt(other, "iron"))
    }

    func testAnEngineWithNoSecondContextGivesNone() throws {
        let tape = Tape(scripts: [], vocab: [:])
        XCTAssertNil(try Lane(engine: tape, tokenizer: tape).context())
    }

    func testSharesAreSoftmaxMassOverEachOptionsTokens() {
        let logits: [Float] = [0, 1, 2, 3]
        let shares = Judge.shares(logits, [[3], [1, 2], [9]])
        let total = (0..<4).reduce(0.0) { sum, i in sum + exp(Double(i)) }
        XCTAssertEqual(shares[0], exp(3.0) / total, accuracy: 1e-9)
        XCTAssertEqual(shares[1], (exp(1.0) + exp(2.0)) / total,
                       accuracy: 1e-9)
        XCTAssertEqual(shares[2], 0)
    }

    func testCommonPrefixLength() {
        XCTAssertEqual(Judge.common([1, 2, 3], [1, 2, 4]), 2)
        XCTAssertEqual(Judge.common([], [1]), 0)
        XCTAssertEqual(Judge.common([5, 6], [5, 6]), 2)
    }

    func testSpellingsCoverCaseAndALeadingSpace() {
        let forms = Judge.spellings("yes")
        XCTAssertTrue(forms.contains("Yes"))
        XCTAssertTrue(forms.contains(" YES"))
        XCTAssertEqual(forms.count, 8)
        XCTAssertEqual(Judge.spellings("A", exact: true), ["A", " A"])
    }

    func testAnItemNamesItsPicturesAndATaskAsksForExactSpellings()
        throws {
        let text = """
        [{"name": "t", "frame": "{item}", "options": ["A", "B"],
          "exact": true, "items": [
            {"text": "q", "gold": "A", "images": ["/tmp/a.png"]},
            {"text": "r", "gold": "B"}]}]
        """
        let tasks = try JSONDecoder().decode([JudgeTask].self,
                                             from: Data(text.utf8))
        XCTAssertEqual(tasks[0].exact, true)
        XCTAssertEqual(tasks[0].items[0].images ?? [], ["/tmp/a.png"])
        XCTAssertNil(tasks[0].items[1].images)
        let parts = Judge.parts([.image, .image], "q")
        XCTAssertEqual(parts.map { part in part.noun },
                       ["text", "image", "text", "image", "text"])
        if case .text(let label) = parts[2] {
            XCTAssertEqual(label, "Picture 2: ")
        }
    }
}
