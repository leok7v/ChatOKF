import XCTest
@testable import LLM

final class ChatContextTests: XCTestCase {

    private let template = Tape.chatml()

    private func drain(_ stream: AsyncStream<String>) async -> String {
        var out = ""
        for await piece in stream { out += piece }
        return out
    }

    func testAShiftAfterAResumeInMemoryCutsAtTheTurnsOfThatChat()
        async throws {
        let backend = Tape(
            scripts: [[Int32]](repeating: [1001], count: 32),
            vocab: [1001: Array("Yes.".utf8)])
        let session = ChatSession(
            backend: backend, template: template, system: "You are a bot.",
            vocabSize: 256, context: 300, shift: .exact)
        let long = "A1 " + String(repeating: "word ", count: 20)
        _ = await drain(session.reply(long))
        _ = await drain(session.reply("A2"))
        let parked = try await session.park()
        await session.reset()
        _ = await drain(session.reply("B1"))
        _ = await drain(session.reply("B2"))
        try await session.resume(parked)
        let third = await drain(session.reply("A3"))
        XCTAssertEqual(third, "Yes.")
        XCTAssertEqual(backend.kvText,
            "<|im_start|>system\nYou are a bot.<|im_end|>\n"
            + "<|im_start|>user\nA2<|im_end|>\n"
            + "<|im_start|>assistant\nYes.<|im_end|>\n"
            + "<|im_start|>user\nA3<|im_end|>\n"
            + "<|im_start|>assistant\nYes.",
            "the shift cut at a turn of the other conversation")
        let messages = await session.messageCount
        XCTAssertEqual(messages, 5)
    }
}
