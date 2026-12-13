import Foundation
import Testing
@testable import LLM

@Suite(.serialized)
struct NewspaperGateTests {

    struct Question {
        let ask: String
        let keys: [String]
        let hard: Bool
    }

    static let budget = 1024

    static let pictures = ["article-french-institute.jpg",
                           "newspaper-1946.jpeg"]

    static let opening = "Here are two newspaper pictures. Briefly say "
        + "what each one shows."

    static let questions = [
        Question(ask: "The first picture stops in the middle of a sentence "
                     + "about the Director of the Institute. Who is the "
                     + "director, according to the second picture?",
                 keys: ["iodice"], hard: true),
        Question(ask: "How many participants does the institute have, how "
                     + "many men and women, and how many of them are nuns?",
                 keys: ["48", "14", "34", "10"], hard: false),
        Question(ask: "Who conducts the demonstration class?",
                 keys: ["simonian"], hard: false),
        Question(ask: "What film plays at the Hills Theatre, and at what "
                     + "times on Sunday?",
                 keys: ["fair lady", "2:30", "7:30"], hard: true),
        Question(ask: "What is the name of the newspaper, and which page is "
                     + "this?",
                 keys: ["oakland observer", "four"], hard: false),
        Question(ask: "At what speed is the Dunlop tire certified safe?",
                 keys: ["100"], hard: false),
    ]

    static let inkling = TestWeights.find("Inkling-2-Mini")
    static let e2b = TestWeights.find("gemma-4-E2B")
    static let bonsai = TestWeights.find("Ternary-Bonsai-2-2B")
    static let qwen4: String? = {
        let path = NSHomeDirectory() + "/huggingface.co/unsloth/"
            + "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-DFLASH.ggxf"
        return FileManager.default.fileExists(atPath: path) ? path : nil
    }()

    static func answered(_ q: Question, _ text: String) -> Bool {
        let low = text.lowercased()
        return q.keys.allSatisfy { key in low.contains(key) }
    }

    private func ask(_ backend: Lane, template: String,
                     vocab: Int, media: (any Senses)?) async throws
        -> [String] {
        let encoder = try #require(media, "the model has no vision")
        let dir = URL(fileURLWithPath: TestWeights.repoRoot)
            .appendingPathComponent("LLM/fixtures/vl")
        let got = try NewspaperGateTests.pictures.map { name in
            try encoder.image(
                Data(contentsOf: dir.appendingPathComponent(name)),
                budget: NewspaperGateTests.budget)
        }
        let session = ChatSession(
            backend: backend, template: template,
            system: "You are a helpful assistant.", vocabSize: vocab)
        let first = NewspaperGateTests.opening
        var out: [String] = []
        var text = ""
        for await piece in session.replySoft(
            first, parts: got.flatMap { g in g.parts } + [.text(first)],
            spans: got.flatMap { g in g.spans }) {
            text += piece
        }
        out.append(text)
        for q in NewspaperGateTests.questions {
            text = ""
            for await piece in session.reply(q.ask) { text += piece }
            out.append(text)
        }
        return out
    }

    private func score(_ answers: [String], strict: Bool) {
        var report = ""
        var missed = 0
        for (q, a) in zip(NewspaperGateTests.questions, answers.dropFirst()) {
            let ok = NewspaperGateTests.answered(q, a)
            if !ok && (strict || !q.hard) {
                missed += 1
                report += "MISSED \(q.keys): \(a.prefix(200))\n"
            }
        }
        #expect(missed == 0, "\(report)")
    }

    private func check(_ backend: Lane, _ template: String, _ vocab: Int,
                       _ media: (any Senses)?, strict: Bool) async throws {
        let answers = try await ask(backend, template: template, vocab: vocab,
                                    media: media)
        score(answers, strict: strict)
    }

    @Test(.enabled(if: NewspaperGateTests.inkling != nil))
    func inklingAnswersEveryQuestion() async throws {
        let c = try InklingChat(ggufPath: NewspaperGateTests.inkling!)
        try await check(c.backend(), c.chatTemplate, c.vocabCount, c.media(),
                        strict: true)
    }

    @Test(.enabled(if: NewspaperGateTests.e2b != nil))
    func gemmaE2BAnswersThePlainQuestions() async throws {
        let c = try GemmaChat(ggufPath: NewspaperGateTests.e2b!)
        let gpu = try Gemma4MetalEngine(c.model)
        try await check(c.backend(gpu), c.chatTemplate, c.vocabCount,
                        c.media(ctx: gpu.ctx), strict: false)
    }

    @Test(.enabled(if: NewspaperGateTests.bonsai != nil))
    func bonsai2BAnswersThePlainQuestions() async throws {
        let c = try QwenMetalChat(ggufPath: NewspaperGateTests.bonsai!)
        try await check(c.backend(), c.chatTemplate, c.tokenizer.vocabCount,
                        c.media(), strict: false)
    }

    @Test(.enabled(if: NewspaperGateTests.qwen4 != nil))
    func qwen4AnswersThePlainQuestions() async throws {
        let c = try Qwen4Chat(ggufPath: NewspaperGateTests.qwen4!)
        try await check(c.backend(), c.chatTemplate, c.tokenizer.vocabCount,
                        c.media(), strict: false)
    }

    @Test
    func aKeyIsFoundInAnyCase() {
        let q = NewspaperGateTests.questions[4]
        #expect(NewspaperGateTests.answered(q, "The Oakland Observer, Page "
                                                + "Four."))
        #expect(!NewspaperGateTests.answered(q, "Page 4 of a paper."))
    }
}
