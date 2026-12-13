import Chat
import Foundation
import LLM

@MainActor enum LaunchWipe {

    static func model() -> ChatModel {
        if Flags.on("wipe") { LaunchWipe.run() }
        return ChatModel()
    }

    static func run() {
        let fm = FileManager.default
        let kept = [Bundle.modelStore(), VoicePack.root, EncoderPack.root]
            .map { url in url.standardizedFileURL.path }
        let support = Bundle.modelStore().deletingLastPathComponent()
        let found = (try? fm.contentsOfDirectory(
            at: support, includingPropertiesForKeys: nil)) ?? []
        let gone = found.filter { url in
            !kept.contains(url.standardizedFileURL.path)
        }
        for url in gone { try? fm.removeItem(at: url) }
        Diag.shared.report(.load, "[wipe] removed \(gone.count) of "
            + "\(found.count) entries, kept the models and the packs")
    }
}
