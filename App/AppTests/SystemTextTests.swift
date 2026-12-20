import LLM
import XCTest
@testable import Chat

@MainActor final class SystemTextTests: XCTestCase {

    private static let fixtures = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("LLM/fixtures/system-text")

    private func checkPin(_ name: String, _ got: String) throws {
        let url = SystemTextTests.fixtures
            .appendingPathComponent(name + ".txt")
        if let old = try? String(contentsOf: url, encoding: .utf8) {
            XCTAssertEqual(got, old, name + " differs from its pin")
        } else {
            let made = FileManager.default.temporaryDirectory
                .appendingPathComponent(name + ".txt")
            try Data(got.utf8).write(to: made)
            XCTFail("WROTE \(made.path), copy it to \(url.path)")
        }
    }

    private func text(web: Bool, notes: Bool, voice: Bool,
                      senses: Bool) -> String {
        let session = Session(modelName: "test", systemPrompt: "You are a bot.")
        let backend = LaneBackend()
        session.installBackend(
            Lane(engine: backend, tokenizer: backend),
            template: systemFirstTemplate(), vocabSize: 256, presets: .greedy)
        session.webAccess = web
        let kept = session.memories.enabled
        session.memories.enabled = notes
        if senses { session.media = Ears(seeing: true) }
        session.makeSession(Session.SessionConfig(
            thinking: false, reasoningEffortRaw: "medium",
            reasoningEffortSlot: 1, thinkTokenCap: 200, voice: voice)) { _ in }
        session.memories.enabled = kept
        return session.systemText.components(separatedBy: "\n").map { line in
            line.hasPrefix("User locale: ") ? "User locale: (here)" : line
        }.joined(separator: "\n")
    }

    func testTheSystemTextOfEachSetKeepsItsBytes() throws {
        let on = SearchProvider.parallel.on
        SearchProvider.parallel.set(true)
        defer { SearchProvider.parallel.set(on) }
        var out = ""
        for web in [true, false] {
            for notes in [true, false] {
                for voice in [true, false] {
                    for senses in [true, false] {
                        out += "== web \(web) notes \(notes) voice \(voice) "
                            + "senses \(senses)\n"
                            + text(web: web, notes: notes, voice: voice,
                                   senses: senses) + "\n"
                    }
                }
            }
        }
        try checkPin("all-sets", out)
    }
}
