import Foundation
import LLM

extension Session {

    nonisolated public static let attachments: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true)) ?? fm.temporaryDirectory
        let dir = support.appendingPathComponent("attachments",
                                                 isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    public func commitCurrent(generatedTitle: String?, fallbackTitle: String,
                              messages: [Message], traceEvents: [TraceEvent],
                              currentConversationId: UUID?, readOnly: Bool,
                              extracted: Date? = nil,
                              followup: String? = nil)
        -> UUID? {
        var result = currentConversationId
        if !readOnly, messages.count >= 2 {
            let id = currentConversationId ?? conversation
            if Session.worthAFile(messages) {
                ConversationStore.shared.commit(
                    id: id, title: generatedTitle,
                    fallbackTitle: fallbackTitle, messages: messages,
                    trace: traceEvents, extracted: extracted,
                    followup: followup)
            }
            result = id
        }
        return result
    }

    public static func worthAFile(_ messages: [Message]) -> Bool {
        let chars = messages.reduce(0) { sum, m in sum + m.text.count }
        return messages.count >= 2 && chars > 200
    }

    public struct Opened: Sendable {
        public let messages: [Message]
        public let traceEvents: [TraceEvent]
        public let followup: String
    }

    public func openConversation(_ id: UUID) async -> Opened? {
        var result: Opened? = nil
        if let restored = await ConversationStore.shared.open(id) {
            result = Opened(messages: restored.messages,
                            traceEvents: restored.trace,
                            followup: restored.followup)
        }
        return result
    }

    public func trashed(_ id: UUID) async {
        dropParked(id)
        await memories.trash(ConversationNote.id(id))
        inLane { await self.tell(id, .trashed) }
    }

    public func restored(_ id: UUID) async {
        await memories.restore(ConversationNote.id(id))
        inLane { await self.tell(id, .restored) }
        refreshStorage()
    }

    public func deleted(_ id: UUID) async {
        dropParked(id)
        await memories.deleteForever(ConversationNote.id(id))
        inLane { await self.tell(id, .deleted) }
    }

    public func forgetMemories(begun: Bool, current: UUID?) {
        let store = ConversationStore.shared
        let saved = (store.list + store.trashed).map { convo in convo.id }
        let live = begun ? [current ?? conversation] : []
        memories.forgetAll(chats: live + saved)
    }

    public func sweepAttachments(liveMessages: [Message],
                                 liveDocURLs: [URL]) async {
        var cited = Set<String>()
        var soft = Set<String>()
        let store = ConversationStore.shared
        for convo in store.list + store.trashed {
            for m in convo.messages {
                cited.formUnion(ConversationFiles.keptNames(m))
                if let name = m.soft { soft.insert(name) }
            }
        }
        for m in liveMessages {
            cited.formUnion(ConversationFiles.keptNames(m))
            if let name = m.soft?.lastPathComponent { soft.insert(name) }
        }
        for url in liveDocURLs {
            if let name = ConversationFiles.keptDocName(url) {
                cited.insert(name)
            }
        }
        await store.files.sweep(Session.attachments, keeping: cited)
        await store.files.sweep(SoftFile.dir, keeping: soft)
    }

}
