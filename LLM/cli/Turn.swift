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
    var shift = ChatSession.shiftKnob
    var readGuard: (@Sendable () -> String?)? = nil
    var chatGuard: (@Sendable () -> String?)? = nil
    var shiftGuard: (@Sendable (Int) -> String?)? = nil
}

func opened(_ lane: Lane, _ template: String, vocab: Int,
            _ setup: ChatSetup) -> ChatSession {
    var settings = ChatSettings(
        effort: setup.effort, softCap: setup.softReasoning,
        hardCap: setup.maxReasoning, maxTokens: setup.maxTokens,
        runner: setup.runner)
    settings.think(setup.thinking)
    if setup.suppressed { settings.suppressed = true }
    return ChatSession(
        backend: lane, template: template, system: setup.system,
        vocabSize: vocab, presets: setup.presets, settings: settings,
        overthink: setup.overthink, seed: setup.seed,
        readGuard: setup.readGuard, chatGuard: setup.chatGuard,
        shiftGuard: setup.shiftGuard,
        context: setup.context, shift: setup.shift)
}

func dated(_ text: String, _ index: Int, model: String) -> String {
    TypedTurn.text(text, preface: TypedTurn.preface(first: index == 0,
                                                    model: model))
}

enum Fill: Equatable { case fresh, resumed, torn }

func fill(state: Bool, window: Bool) -> Fill {
    let out: Fill
    if !state {
        out = .fresh
    } else if window {
        out = .resumed
    } else {
        out = .torn
    }
    return out
}

struct TurnLine: Equatable {
    let index: Int
    let text: String
}

func scripted(_ turns: [String], fills: Int, resumed: Bool)
    -> (fills: [TurnLine], asks: [TurnLine]) {
    let lines = turns.enumerated().map { at, text in
        TurnLine(index: at, text: text)
    }
    return (resumed ? [] : Array(lines.prefix(fills)),
            Array(lines.dropFirst(fills)))
}

@MainActor func withThought(_ session: ChatSession, _ thinks: Bool,
                            _ turn: @MainActor () async -> Void) async {
    let was = await session.settings
    if thinks { _ = await session.apply { set in set.think(true) } }
    await turn()
    _ = await session.apply { set in
        set.thinking = was.thinking
        set.suppressed = was.suppressed
    }
}

@MainActor func typed(_ session: ChatSession, _ drill: MemoryDrill?,
                      _ user: String, _ index: Int, model: String,
                      onReasoning: (@Sendable (String) -> Void)? = nil,
                      onTool: (@Sendable (String) -> Void)? = nil,
                      onToolRound: (@Sendable (ToolRoundEvent) -> Void)? = nil
) async -> (asked: MemoryDrill.Asked, stream: AsyncStream<String>) {
    var asked = MemoryDrill.Asked(text: user)
    if let drill {
        asked = await drill.before(session, user,
                                   pp: session.lastMetrics.pp)
    }
    return (asked, session.reply(
        dated(asked.text, index, model: model), onReasoning: onReasoning,
        onTool: onTool, onToolRound: onToolRound))
}
