import Foundation

@MainActor package final class EpisodeShelf {

    package var window = ChatWindow()
    package var judge: Judge? = nil
    private let memories: Memories

    package init(memories: Memories) { self.memories = memories }

    package enum Pick: Sendable { case none, rank, own, helps }

    package func block(about question: String, told: ModelTraits.Told,
                       pick: Pick) async -> String {
        let early = Flags.on("told-early")
        let own = window.personal(early: early, live: !told.past)
        let lines = EpisodeShelf.riding(
            window.told(early: early, live: !told.past), told)
        let found: [ToldLine]
        switch pick {
        case .none:
            found = []
        case .own:
            found = own.map { line in ToldLine(text: line, score: 1) }
        case .helps:
            found = await picked(lines, own, about: question, told)
        case .rank:
            found = await memories.told(in: lines, about: question,
                                        limit: told.lines)
        }
        let answered = pick != .none && told.answers > 0
            ? await memories.turns(window.past, about: question,
                                   limit: told.answers,
                                   floor: Memories.turnFloor) : []
        return EpisodeShelf.shown(answered) + Memories.block(found)
    }

    nonisolated static func riding(_ lines: [String],
                                   _ told: ModelTraits.Told) -> [String] {
        lines.filter { line in
            told.questions || !ConversationNote.endsAsked(line)
        }
    }

    private func picked(_ lines: [String], _ own: [String],
                        about question: String,
                        _ told: ModelTraits.Told) async -> [ToldLine] {
        let sure = await memories.told(in: lines, about: question,
                                       limit: told.lines)
        var found = sure
        if let judge {
            found += await memories.matters(
                window.own, order: own, about: question, by: judge)
        }
        let texts = Set(found.map { line in line.text })
        return lines.filter { line in texts.contains(line) }
            .map { line in ToldLine(text: line, score: 1) }
    }

    private static func shown(_ turns: [PastTurn]) -> String {
        turns.enumerated().map { at, turn in
            EpisodeTools.asked + ChatWindow.flat(
                turn.said, limit: EpisodeTools.shortLimit)
                + EpisodeTools.replied + ChatWindow.plain(
                    turn.answer, limit: at == 0 ? EpisodeTools.wholeLimit
                                                : EpisodeTools.shortLimit)
                + "\n\n"
        }.joined()
    }

    package func weigh(_ text: String) async {
        if let judge {
            for found in await Memories.weighed(
                ChatWindow.passages(text), by: judge) where found.own {
                window.mark(found.line, found.odds)
            }
        }
    }

    package func read(_ about: String, episode: Int?) async -> ToolResult {
        let all = window.past.filter { turn in
            episode.map { part in part == turn.part } ?? true
        }
        let found = await memories.turns(all.isEmpty ? window.past : all,
                                         about: about,
                                         limit: EpisodeTools.readLimit,
                                         floor: Memories.toldFloor)
        let text = found.map { turn in
            "episode \(turn.part)\nuser: "
                + ChatWindow.flat(turn.said, limit: EpisodeTools.saidLimit)
                + "\nassistant: "
                + ChatWindow.plain(turn.answer, limit: EpisodeTools.wholeLimit)
        }.joined(separator: "\n\n")
        return ToolResult(text.isEmpty ? EpisodeTools.missed(about) : text)
    }
}

package struct EpisodeTools: ToolRunner {

    static let recall = Flags.value("episode-tool-name") ?? "recall_episode"
    static let readLimit = 3
    static let saidLimit = 600
    static let shortLimit = 240
    static let wholeLimit = 1600
    static let asked = "Earlier in this chat I asked: "
    static let replied = "\nYou answered:\n"
    static let nothing = "nothing earlier in this chat is about that"

    static func missed(_ about: String) -> String {
        (Flags.value("episode-tool-miss") ?? nothing)
            .replacingOccurrences(of: "{about}", with: about)
    }

    private let shelf: EpisodeShelf

    package init(shelf: EpisodeShelf) { self.shelf = shelf }

    static let spec = ToolSpec(
        name: recall,
        description: Flags.value("episode-tool-words")
            ?? ("Read again what the user and you said in an earlier "
                + "part of this chat that you no longer see. Use it when the "
                + "user asks about something from earlier in this chat and "
                + "you do not see it. Put the subject in `about`, in the "
                + "language of the chat."),
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"about\":{\"type\":\"string\"},"
            + "\"episode\":{\"type\":\"integer\"}},"
            + "\"required\":[\"about\"]}")

    package func prose(network: Bool) -> String {
        "A long chat leaves your sight from its start. " + EpisodeTools.recall
            + " reads an earlier part again."
    }

    package var tools: [Tool] {
        let shelf = shelf
        return [Tool(EpisodeTools.spec,
                     look: ToolLook(label: "Earlier in This Chat",
                                    symbol: "clock.arrow.circlepath")) {
            args, _ in
            await shelf.read(Tools.findArg(args, "about") ?? "",
                             episode: Int(Tools.findArg(args, "episode")
                                          ?? ""))
        }]
    }
}
