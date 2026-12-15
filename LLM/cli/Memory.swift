import Foundation
import LLM

@MainActor final class MemoryDrill {
    let memories: Memories
    let runner: MemoryToolRunner
    private var recalled: Set<String> = []
    private var chat = UUID()
    private var said: [String] = []
    private let brief: Bool
    static let pp = 100.0

    init(root: String, network: Bool, brief: Bool) {
        self.brief = brief
        memories = Memories(root: URL(fileURLWithPath: root,
                                      isDirectory: true))
        memories.enabled = true
        runner = MemoryToolRunner(inner: SafeToolRunner(network: network),
                                  memories: memories,
                                  writes: Flags.on("note-tools"))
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

    func newChat() {
        recalled = []
        said = []
        chat = UUID()
    }

    func before(_ user: String, pp: Double) async -> Asked {
        var out = Asked(text: user)
        said.append(user)
        let rate = pp > 0 ? pp : MemoryDrill.pp
        let found = await memories.recall(user, also: [], pp: rate,
                                          excluding: recalled)
        if let found {
            recalled.formUnion(found.ids)
            err("[recall] \(found.ids.joined(separator: " ")) ~"
                + "\(found.tokens) tok, standout "
                + String(format: "%.1f", found.standout) + "\n")
            out = Asked(text: found.block + user, ids: found.ids,
                        block: found.block)
        } else {
            err("[recall] nothing\n")
        }
        return out
    }

    func after(_ session: ChatSession) async -> [String] {
        let began = Date()
        let note = ConversationNote(conversation: chat, title: "",
                                    asked: said, concludes: true)
        let lines = await memories.lines(of: note, from: session,
                                         brief: brief)
        let kept = await memories.keep(note, lines, title: "",
                                       recalled: recalled)
        let id = ConversationNote.id(chat)
        err(String(format: "[episode] %@ %d line(s), %@ in %.1fs; %@\n",
                   id, lines.count, kept ? "kept" : "not kept",
                   Date().timeIntervalSince(began),
                   String(ConversationNote.body(lines).prefix(240))
                       .replacingOccurrences(of: "\n", with: " | ")))
        return kept ? [id] : []
    }

    func caption(_ session: ChatSession, picture: String,
                 answer: String) async {
        let began = Date()
        let caption = NoteFind.cut(
            await session.conclude(Memories.captionInstruction), limit: 400)
        let data = (try? Data(contentsOf: URL(fileURLWithPath: picture)))
            ?? Data()
        await memories.keepPicture(names: [picture],
                                   stamp: NoteFind.stamp(data),
                                   caption: caption, answer: answer)
        err(String(format: "[caption] %.1fs: %@\n",
                   Date().timeIntervalSince(began), caption))
    }
}
