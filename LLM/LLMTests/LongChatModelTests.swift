import Foundation
import Testing
@testable import LLM

@MainActor struct LongChatModelTests {

    nonisolated static let name = "Ternary-Bonsai-2-2B"
    nonisolated static let model = TestWeights.find(name)
    nonisolated static let encoder = TestWeights.skipped
        ? nil : TestWeights.clone(EncoderTests.a25mRepo,
                                  EncoderTests.a25mFile)
    static let born = "I was born in Trondheim, up in Norway."

    nonisolated private static func lines(_ file: String) -> [String] {
        let path = TestWeights.repoRoot + "/scripts/long-chat/" + file
        let text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        return text.split(separator: "\n").map { line in String(line) }
    }

    nonisolated private static func turns() -> [String] {
        let told = lines("facts_en.tsv").prefix(24).map { line in
            line.components(separatedBy: "\t")[0]
        }
        return zip(told, lines("fill_en.txt")).flatMap { fact, talk in
            [fact, talk]
        }
    }

    nonisolated static let script = turns()

    private static func asked(_ user: String, _ long: LongChat,
                              _ session: ChatSession) async
        -> (block: String, answer: String) {
        _ = await long.room(session, for: user)
        long.heard(user)
        let block = await long.block(about: user)
        let answer = await LongChatTests.drain(
            session.reply(TypedTurn.text(user, block: block)))
        await long.answered(user, answer)
        return (block, answer)
    }

    nonisolated static let contexts = [
        name, "gemma-4-E2B", ModelTraits.inkling,
    ].compactMap { name in TestWeights.find(name) }

    @Test(.enabled(if: !contexts.isEmpty), arguments: contexts)
    func aSecondContextReadsTheWeightsAndLeavesTheFirstAsItWas(
        _ path: String) async throws {
        let mind = try Family.load(path)
        let ids = mind.backend.encode("The capital of France is")
        let first = try await mind.backend.extend(ids)
        let fed = mind.backend.fed
        let side = try #require(try mind.backend.context())
        let second = try await side.extend(ids)
        _ = try await side.extend(mind.backend.encode(" a city"))
        #expect(first == second)
        #expect(mind.backend.fed == fed)
        let at = await mind.backend.position
        #expect(at == ids.count)
        let next = try await mind.backend.decode(first)
        let same = try mind.backend.context()
        let again = try #require(same)
        _ = try await again.extend(ids)
        let other = try await again.decode(first)
        #expect(other == next)
        side.close()
        again.close()
    }

    @Test(.enabled(if: model != nil && encoder != nil && !script.isEmpty))
    func theBonsai2BAnswersAFactThatAShiftDropped() async throws {
        let name = LongChatModelTests.name
        let mind = try Family.load(LongChatModelTests.model ?? "")
        let memories = Memories(
            root: FileManager.default.temporaryDirectory
                .appendingPathComponent("long-" + UUID().uuidString,
                                        isDirectory: true))
        memories.open(encoder: LongChatModelTests.encoder)
        await memories.awaitOpen()
        let long = LongChat(memories: memories, model: name)
        let faults = ChatSession.seamCount
        let session = ChatSession(
            backend: mind.backend, template: mind.template,
            system: "You are a helpful assistant.", vocabSize: mind.vocab,
            presets: .greedy, settings: ChatSettings(maxTokens: 48),
            context: 4096, shift: .soft)
        for user in LongChatModelTests.script {
            _ = await LongChatModelTests.asked(user, long, session)
        }
        let left = long.shelf.window.past.map { turn in turn.said }
        let shed = await session.shedCount
        let got = await LongChatModelTests.asked(
            "Which city was I born in?", long, session)
        try? FileManager.default.removeItem(at: memories.root)
        #expect(memories.isOpen)
        #expect(shed > 0)
        #expect(left.contains(LongChatModelTests.born))
        #expect(got.block == Memories.oneHeading + "- "
            + LongChatModelTests.born + "\n\n")
        #expect(got.answer.lowercased().contains("trondheim"),
                "the answer was: \(got.answer)")
        #expect(ChatSession.seamCount == faults)
    }
}
