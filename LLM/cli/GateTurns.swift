import CryptoKit
import Foundation
import LLM

struct PalletCount: ToolRunner {
    let tools = [Tool(ToolSpec(
        name: "count_pallets",
        description: "Count the pallets in one bay of the warehouse now.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{\"bay\":"
            + "{\"type\":\"string\",\"description\":\"the number of the "
            + "bay\"}},\"required\":[\"bay\"]}")) { _, _ in
        ToolResult("Bay 7 holds 42 pallets of window glass. Irena Novak "
                   + "counted them.")
    }]
}

enum GateChat {
    static let system = "You answer questions about a warehouse. Count the "
        + "pallets of a bay with the tool, never guess. Answer in one or two "
        + "short sentences."
    static let asks = [
        "How many pallets are in bay 7, and who counted them?",
        "Each pallet weighs 310 kg. What do the pallets in bay 7 weigh "
            + "together?",
        "What is on those pallets?",
    ]
    static let setup = ChatSetup(system: system, maxTokens: 96,
                                 maxReasoning: 128, softReasoning: 96,
                                 runner: PalletCount())
}

struct TurnTally {
    var laid = 0
    var closes = 0
    var calls: [String] = []
}

final class TurnLog: @unchecked Sendable {
    private let lock = NSLock()
    private var tally = TurnTally()
    private var resetCount = 0

    var resets: Int { lock.withLock { resetCount } }

    func note(_ event: TraceEvent) {
        lock.withLock {
            if event.kind == .reset { resetCount += 1 }
            if event.kind == .prefill { tally.laid += event.tokens }
            if event.kind == .inject,
               event.summary.hasPrefix("</think> injected") {
                tally.closes += 1
            }
        }
    }

    func note(_ event: ToolRoundEvent) {
        if event.result != nil {
            let args = event.params.map { arg in
                arg.name + "=" + arg.value.debugDescription
            }.joined(separator: ",")
            lock.withLock {
                tally.calls.append(
                    (event.resolved ?? "unknown " + event.name) + "("
                        + args + ")")
            }
        }
    }

    func take() -> TurnTally {
        lock.withLock {
            let out = tally
            tally = TurnTally()
            return out
        }
    }
}

func digest(_ ids: [Int32]) -> String {
    let bytes = ids.withUnsafeBytes { raw in Data(raw) }
    return SHA256.hash(data: bytes).prefix(8)
        .map { byte in String(format: "%02x", byte) }.joined()
}

@MainActor func gateTurn(_ session: ChatSession, _ lane: Lane,
                         _ log: TurnLog, _ index: Int,
                         thinks: Bool) async {
    let thought = Acc()
    await session.apply { s in
        s.trace = { event in log.note(event) }
        s.think(thinks)
    }
    let answer = await cliDrain(session, session.reply(
        GateChat.asks[index], onReasoning: { piece in thought.add(piece) },
        onToolRound: { event in log.note(event) })) { _ in }
    let m = session.lastMetrics
    let seen = log.take()
    err("[turns] \(index + 1) thought \(thought.text.debugDescription)\n"
        + "[turns] \(index + 1) answer \(answer.debugDescription)\n")
    print("TURNS \(index + 1): fed \(lane.fed.count) \(digest(lane.fed)), "
        + "laid \(seen.laid), think \(m.thinkTokens), "
        + "said \(m.contentTokens), closed \(seen.closes), "
        + "end \(m.endReason) \(await session.turnOutcome.rawValue), tools "
        + (seen.calls.isEmpty ? "none" : seen.calls.joined(separator: " ")))
}

@MainActor func runGateTurns(_ loaded: LoadedChat) async throws {
    let lane = loaded.backend
    let log = TurnLog()
    let parked = scratchFolder("chatokf-live")
    let first = opened(lane, loaded.template, vocab: loaded.vocabCount,
                       GateChat.setup)
    try await first.attach(live: scratchFolder("chatokf-live"))
    await gateTurn(first, lane, log, 0, thinks: false)
    await gateTurn(first, lane, log, 1,
                   thinks: templateSupportsThinking(loaded.template))
    try await first.park(to: parked, stamp: "turns")
    let held = await first.committedCount
    await lane.reset()
    let next = opened(lane, loaded.template, vocab: loaded.vocabCount,
                      GateChat.setup)
    let resumed = try await next.resume(from: parked, stamp: "turns")
    print("TURNS park: \(held) tokens, resumed \(resumed) at "
        + "\(await lane.position)")
    await gateTurn(next, lane, log, 2, thinks: false)
    let seams = ChatSession.seamCount
    print("TURNS faults: RESET \(log.resets), seam \(seams)")
    exit(resumed && log.resets + seams == 0 ? 0 : 1)
}
