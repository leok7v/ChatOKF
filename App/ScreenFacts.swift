import Chat
import Foundation
import LLM

@MainActor struct ScreenFacts {

    private let facts: [String: String]

    var line: String {
        let data = try? JSONSerialization.data(
            withJSONObject: facts, options: [.sortedKeys])
        return String(decoding: data ?? Data(), as: UTF8.self)
    }

    init(_ model: ChatModel) {
        let store = ConversationStore.shared
        facts = [
            "screen": "\(model.screen)",
            "model": model.modelName,
            "ready": "\(model.ready)",
            "first": "\(model.firstRun)",
            "messages": "\(model.messages.count)",
            "cards": model.samples.map { card in card.mark }
                .joined(separator: " "),
            "zoom": "\(model.zoom.notch)",
            "pictures": model.draft.images.map { image in image.name }
                .joined(separator: " "),
            "typed": model.draft.input,
            "chats": "\(store.list.count)",
            "chats in trash": "\(store.trashed.count)",
            "notes": "\(model.memories.list.count)",
            "notes in trash": "\(model.memories.trashed.count)",
            "asked": model.fetch.asked ?? "",
            "fetching": "\(model.fetch.running)",
            "failure": model.fetch.failure?.text ?? "",
            "downloads": model.downloads.items.keys.sorted()
                .joined(separator: " "),
            "failed": model.downloads.failures.keys.sorted()
                .joined(separator: " "),
            "notice": model.notice ?? "",
            "experimental": "\(model.experimental)",
            "page": model.settingsCategory.rawValue,
            "models": Models.cards(model.shelf.offered(unlocked: false))
                .joined(separator: " "),
            "talk": model.talkName,
            "dictating": "\(model.listening && !model.conversing)",
            "microphone": "\(model.speech.duplex || model.microphoneOpen)",
            "speaking": "\(model.speech.engaged)",
            "asked last": model.messages.last { m in m.fromUser }?.text ?? "",
            "sent last": model.messages.last { m in m.fromUser }?.prompt ?? "",
            "answer": model.messages.last { m in !m.fromUser }?.text ?? "",
        ]
    }
}
