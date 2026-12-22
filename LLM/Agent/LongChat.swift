import Foundation

@MainActor public final class LongChat {

    package struct Held: Codable {
        package let window: ChatWindow
        package let seen: Set<String>
        package let chat: UUID
    }

    public static let recallRoom = 900

    public nonisolated static var on: Bool { Flags.on("long-chat") }

    package let shelf: EpisodeShelf
    private let memories: Memories
    private let model: String
    private let told: ModelTraits.Told
    public private(set) var chat: UUID

    public init(memories: Memories, chat: UUID = UUID(),
                model: String = "") {
        self.memories = memories
        self.chat = chat
        self.model = model
        told = ModelTraits.told(model)
        shelf = EpisodeShelf(memories: memories)
    }

    public var own: String {
        ConversationNote.id(chat, part: shelf.window.part)
    }

    private var sealed: [String] {
        (1 ..< shelf.window.part).map { part in
            ConversationNote.id(chat, part: part)
        }
    }

    public var recalled: Set<String> { shelf.window.recalled }

    private func way(_ thinking: Bool) -> ModelTraits.Recall {
        ModelTraits.of(model).recall(thinking: thinking)
    }

    static func pick(_ way: ModelTraits.Recall) -> EpisodeShelf.Pick {
        let out: EpisodeShelf.Pick
        switch way {
        case .none, .notes: out = .none
        case .lines, .words, .tool, .whole: out = .rank
        case .picks: out = .helps
        }
        return out
    }

    static func pick(_ way: ModelTraits.Recall,
                     mode: String) -> EpisodeShelf.Pick {
        let out: EpisodeShelf.Pick
        switch mode {
        case "": out = pick(way)
        case "rank": out = .rank
        case "own": out = .own
        case "helps": out = .helps
        default: preconditionFailure("told-mode \(mode) is no mode")
        }
        return out
    }

    private func pick(thinking: Bool) -> EpisodeShelf.Pick {
        LongChat.pick(way(thinking), mode: Flags.value("told-mode") ?? "")
    }

    public func judges(thinking: Bool) -> Bool {
        let pick = pick(thinking: thinking)
        let asked = !(Flags.value("told-mode") ?? "").isEmpty
        return (pick == .own || pick == .helps)
            && (asked || ModelTraits.of(model).judges)
    }

    public func excluded(thinking: Bool = false) -> Set<String> {
        let open = Flags.on("sealed-recall") || way(thinking) == .notes
        return recalled.union(open ? [own] : sealed + [own])
    }

    public func room(_ session: ChatSession, for user: String,
                     beside extra: Int = 0,
                     seal: @MainActor () async -> Void = {}) async
        -> String? {
        let last = own
        let beside = LongChat.recallRoom + extra
        if await session.roomNeeded(for: user, beside: beside) {
            await seal()
        }
        let shed = await session.makeRoom(for: user, beside: beside)
        let slid = shelf.window.slide(to: shed)
        if slid { memories.forgetSeen() }
        return slid ? last : nil
    }

    public func block(about user: String,
                      thinking: Bool = false) async -> String {
        let began = Date()
        let pick = pick(thinking: thinking)
        if pick == .helps, shelf.judge == nil {
            Diag.shared.report(.turn, "[long-chat] no judge lane, the "
                + "lines ride as code ranks them")
        }
        let out = await shelf.block(about: user, told: told, pick: pick)
        Diag.shared.report(.turn, String(
            format: "[long-chat] block %d bytes %d tokens in %.0f ms",
            out.utf8.count,
            Int(Double(out.utf8.count) / TextTokens.bytesPerToken),
            Date().timeIntervalSince(began) * 1000))
        return out
    }

    public func heard(_ user: String) { shelf.window.hear(user) }

    public func unheard() { shelf.window.unhear() }

    public func give(_ ids: [String]) { shelf.window.give(ids) }

    public func answered(_ user: String, _ text: String) async {
        shelf.window.answer(text)
        await shelf.weigh(user)
    }

    public func judged(by judge: Judge) { shelf.judge = judge }

    public func note(whole: Bool = false, title: String = "",
                     samples: Set<String> = [],
                     writes: Bool = true) -> ConversationNote? {
        ConversationNote.made(chat, title: title, said: shelf.window.said,
                              last: whole ? nil
                                  : shelf.window.said.last ?? "",
                              samples: samples, writes: writes,
                              part: shelf.window.part)
    }

    public func newChat() {
        shelf.window = ChatWindow()
        memories.forgetSeen()
        chat = UUID()
    }

    private static func part(of id: String, under head: String) -> Int? {
        var out: Int? = nil
        if id == head {
            out = 1
        } else if id.hasPrefix(head + "-") {
            out = Int(id.dropFirst(head.count + 1))
        }
        return out
    }

    public func rebuild(_ turns: [(said: String, answer: String)],
                        shed: Int) {
        let head = ConversationNote.id(chat)
        let noted = memories.concepts.keys.compactMap { id in
            LongChat.part(of: id, under: head)
        }.max() ?? 0
        shelf.window = ChatWindow.rebuilt(turns, shed: shed,
                                          part: noted + 1)
        Diag.shared.report(.turn, "[long-chat] window of \(turns.count) "
            + "turn(s), \(shed) left the context, \(noted) part(s) "
            + "noted, part \(shelf.window.part)")
    }

    package func held() -> Held {
        Held(window: shelf.window, seen: memories.seenIds, chat: chat)
    }

    package func restore(_ held: Held) {
        shelf.window = held.window
        memories.keepSeen(held.seen)
        chat = held.chat
    }
}
