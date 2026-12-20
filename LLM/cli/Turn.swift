import Foundation
import LLM

struct ChatSetup {
    var system = "You are a helpful assistant."
    var presets = SamplingPresets.greedy
    var thinking = false
    var suppressed = false
    var effort: String? = nil
    var maxTokens = Int.max
    var maxReasoning = 0
    var softReasoning = 0
    var overthink: Float = 0
    var seed: UInt64 = 0
    var runner: (any ToolRunner)? = nil
    var context = 0
}

func opened(_ lane: Lane, _ template: String, vocab: Int,
            _ setup: ChatSetup) -> ChatSession {
    ChatSession(
        backend: lane, template: template, system: setup.system,
        vocabSize: vocab, presets: setup.presets,
        settings: ChatSettings(
            thinking: setup.thinking,
            suppressed: setup.suppressed || !setup.thinking,
            effort: setup.effort, softCap: setup.softReasoning,
            hardCap: setup.maxReasoning, maxTokens: setup.maxTokens,
            runner: setup.runner),
        overthink: setup.overthink, seed: setup.seed, context: setup.context)
}

func dated(_ text: String, _ index: Int) -> String {
    TypedTurn.text(text, preface: TypedTurn.preface(first: index == 0))
}

@MainActor func typed(_ session: ChatSession, _ drill: MemoryDrill?,
                      _ user: String, _ index: Int,
                      onReasoning: (@Sendable (String) -> Void)? = nil,
                      onTool: (@Sendable (String) -> Void)? = nil,
                      onToolRound: (@Sendable (ToolRoundEvent) -> Void)? = nil
) async -> (asked: MemoryDrill.Asked, stream: AsyncStream<String>) {
    var asked = MemoryDrill.Asked(text: user)
    if let drill {
        asked = await drill.before(user, pp: session.lastMetrics.pp)
    }
    return (asked, session.reply(
        dated(asked.text, index), onReasoning: onReasoning, onTool: onTool,
        onToolRound: onToolRound))
}
