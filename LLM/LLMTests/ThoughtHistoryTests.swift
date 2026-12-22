import Foundation
import Testing
@testable import LLM

struct ThoughtHistoryTests {

    static let qwens = ["qwen4-file", "bonsai25-27b", "qwen35"]

    static func template(_ name: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent(
            "fixtures/\(name)-chat-template.jinja"), encoding: .utf8)
    }

    static let chat: [AgentMessage] = [
        AgentMessage(role: "system", content: "You are helpful."),
        AgentMessage(role: "user", content: "What is 2+2?"),
        AgentMessage(role: "assistant", content: "It is 4.",
                     reasoning: "first thought, two and two"),
        AgentMessage(role: "user", content: "And 3+3?"),
        AgentMessage(role: "assistant", content: "It is 6.",
                     reasoning: "second thought, three and three"),
        AgentMessage(role: "user", content: "And 4+4?"),
    ]

    static func render(_ template: String, _ messages: [AgentMessage],
                       _ keep: Bool?, generation: Bool = true) throws
        -> String {
        try renderPrompt(template: template, messages: messages, tools: [],
                         addGenerationPrompt: generation,
                         enableThinking: true, preserveThinking: keep)
    }

    static func deltas(_ template: String, _ keep: Bool?) throws -> String {
        let users = chat.indices.filter { at in chat[at].role == "user" }
        let first = try render(template, Array(chat[...users[0]]), keep,
                               generation: false)
        let probe = try render(
            template, [AgentMessage(role: "user", content: "x")], keep,
            generation: false)
        let opener = probe.range(of: "<|im_start|>user", options: .backwards)
        let lead = opener.map { at in String(probe[..<at.lowerBound]) } ?? ""
        let later = try zip(users, users.dropFirst()).map { from, to in
            String(try render(template, Array(chat[(from + 1)...to]), keep,
                              generation: to == users.last)
                .dropFirst(lead.count))
        }
        return first + later.joined()
    }

    @Test(arguments: qwens, [nil, true, false] as [Bool?])
    func theTurnByTurnRenderEqualsTheWholeRender(_ name: String,
                                                  _ keep: Bool?) throws {
        let template = try ThoughtHistoryTests.template(name)
        let whole = try ThoughtHistoryTests.render(
            template, ThoughtHistoryTests.chat, keep)
        #expect(try ThoughtHistoryTests.deltas(template, keep) == whole)
    }

    @Test func qwen4AndThe27BKeepEarlierThoughtsUntilTheSwitchSaysNo()
        throws {
        for name in ["qwen4-file", "bonsai25-27b"] {
            let template = try ThoughtHistoryTests.template(name)
            let kept = try ThoughtHistoryTests.render(
                template, ThoughtHistoryTests.chat, nil)
            let dropped = try ThoughtHistoryTests.render(
                template, ThoughtHistoryTests.chat, false)
            #expect(kept.contains("first thought, two and two"))
            #expect(!dropped.contains("first thought, two and two"))
        }
    }

    @Test func theSwitchShowsOnlyForATemplateThatReadsIt() throws {
        let kept = try ["qwen4-file", "bonsai25-27b", "gemma4", "qwen35",
                        "inkling2", "muse-glimmer"].map { name in
            templateKeepsThoughts(try ThoughtHistoryTests.template(name))
        }
        #expect(kept == [true, true, false, nil, nil, nil])
    }

    @Test func bonsai2AndGemmaDropEarlierThoughtsByTheirTemplates() throws {
        for name in ["qwen35", "gemma4"] {
            let template = try ThoughtHistoryTests.template(name)
            let text = try ThoughtHistoryTests.render(
                template, ThoughtHistoryTests.chat, nil)
            #expect(!text.contains("first thought, two and two"))
            #expect(!text.contains("second thought, three and three"))
        }
    }
}
