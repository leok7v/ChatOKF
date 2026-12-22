import Foundation
import LLM

@MainActor final class MemoryDrill {
    let memories: Memories
    let runner: ToolSet
    let long: LongChat
    private let brief: Bool
    static let pp = 100.0

    init(root: String, network: Bool, brief: Bool, model: String = "") {
        self.brief = brief
        memories = Memories(root: URL(fileURLWithPath: root,
                                      isDirectory: true))
        memories.enabled = true
        long = LongChat(memories: memories, model: model)
        let notes: [any ToolRunner] = [
            NoteTools(memories: memories, writes: Flags.on("note-tools"))]
        runner = ToolSet.standard(
            network: network, with: Flags.on("episode-tool")
                ? notes + [EpisodeTools(shelf: long.shelf)] : notes)
    }

    func open(importing dir: String?) async {
        await memories.awaitOpen()
        if !memories.isOpen {
            err("[memories] FAILED to open \(memories.root.path): no "
                + "encoder; pass --encoder-folder\n")
            exit(2)
        }
        if let dir {
            let count = await memories.importMarkdown(from: dir)
            err("[memories] imported \(count) file(s) from \(dir)\n")
        }
        err("[memories] active \(memories.active) open \(memories.isOpen), "
            + "\(memories.count) note(s) at \(memories.root.path)\n")
    }

    struct Asked {
        var text: String
        var ids: [String] = []
        var block = ""
    }

    func save(to url: URL) -> Bool {
        (try? JSONEncoder().encode(long.held()).write(to: url)) != nil
    }

    func load(from url: URL) -> Bool {
        let saved = (try? Data(contentsOf: url)).flatMap { data in
            try? JSONDecoder().decode(LongChat.Held.self, from: data)
        }
        if let saved { long.restore(saved) }
        return saved != nil
    }

    private func slide(_ session: ChatSession, _ user: String) async {
        if let last = await long.room(session, for: user) {
            err("[long-chat] sealed \(last), now \(long.own)\n")
        }
    }

    func before(_ session: ChatSession, _ user: String,
                pp: Double) async -> Asked {
        var out = Asked(text: user)
        if LongChat.on { await slide(session, user) }
        long.heard(user)
        let rate = pp > 0 ? pp : MemoryDrill.pp
        let words = Flags.on("search-words")
            ? await searchWords(session, user) : ""
        let thinking = await session.settings.reasons
        let found = await memories.recall(
            user, also: [words], pp: rate,
            excluding: long.excluded(thinking: thinking))
        if let found {
            long.give(found.ids)
            err("[recall] \(found.ids.joined(separator: " ")) ~"
                + "\(found.tokens) tok, standout "
                + String(format: "%.1f", found.standout) + "\n")
            out = Asked(text: TypedTurn.text(user, block: found.block),
                        ids: found.ids, block: found.block)
        } else {
            err("[recall] nothing\n")
        }
        let told = LongChat.on
            ? await long.block(about: user, thinking: thinking) : ""
        if !told.isEmpty {
            out.block = told + out.block
            out.text = TypedTurn.text(user, block: out.block)
        }
        return out
    }

    static let wordsFrame = Flags.value("search-words-frame")
        ?? ("Write six words, separated by commas, that a note about the "
            + "subject of this message would use, other than the words of the "
            + "message itself. The message: \"{message}\" Write only the six "
            + "words.")

    private func searchWords(_ session: ChatSession,
                             _ user: String) async -> String {
        let began = Date()
        let words = NoteFind.cut(
            await session.ask(.sentence(MemoryDrill.wordsFrame
                .replacingOccurrences(of: "{message}", with: user))),
            limit: 160)
        err(String(format: "[search-words] %.1fs: %@\n",
                   Date().timeIntervalSince(began), words))
        return words
    }

    func after(_ session: ChatSession,
               whole: Bool = false) async -> [String] {
        let began = Date()
        let id = long.own
        var kept = false
        if let note = long.note(whole: whole), note.concludes {
            let lines = await memories.lines(of: note, from: session,
                                             brief: brief)
            kept = await memories.keep(note, lines, title: "",
                                       recalled: long.recalled)
            err(String(format: "[episode] %@ %d line(s), %@ in %.1fs; %@\n",
                       id, lines.count, kept ? "kept" : "not kept",
                       Date().timeIntervalSince(began),
                       String(ConversationNote.body(lines).prefix(240))
                           .replacingOccurrences(of: "\n", with: " | ")))
        } else {
            err("[episode] \(id) not asked, the last message is short\n")
        }
        return kept ? [id] : []
    }

    func caption(_ session: ChatSession, picture: String,
                 answer: String) async {
        let began = Date()
        let caption = NoteFind.cut(
            await session.ask(.sentence(Memories.captionInstruction)),
            limit: 400)
        let data = (try? Data(contentsOf: URL(fileURLWithPath: picture)))
            ?? Data()
        await memories.keepPicture(names: [picture],
                                   stamp: NoteFind.stamp(data),
                                   caption: caption, answer: answer)
        err(String(format: "[caption] %.1fs: %@\n",
                   Date().timeIntervalSince(began), caption))
    }
}
