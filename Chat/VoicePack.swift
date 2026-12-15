import Foundation
import LLM

public enum VoicePack {

    public struct Pack: Sendable, Equatable {
        public let name: String
        public let file: String
        public let bytes: Int64
    }

    static let repo = "leok7v/supertonic"
    static let revision = "c8b0e4ee7181c403f4c01ed2f76e9c725128eaf6"

    public static let page = URL(string: "https://huggingface.co/" + repo)!

    public static let q4 = Pack(name: "q4", file: "supertonic-q4.safetensors",
                                bytes: 79_154_016)
    public static let q8 = Pack(name: "q8", file: "supertonic-q8.safetensors",
                                bytes: 111_959_776)

    static func fitting(gigabytes gb: Int, phone: Bool) -> Pack {
        phone && gb <= 4 ? q4 : q8
    }

    public static let chosen: Pack = {
        let asked = [q4, q8].first { pack in
            pack.name == Flags.value("voice-pack")
        }
        return asked ?? fitting(gigabytes: installedGB, phone: isOS)
    }()

    public static let root: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true)) ?? fm.temporaryDirectory
        return support.appendingPathComponent("voice", isDirectory: true)
    }()

    private static var home: URL {
        root.appendingPathComponent(chosen.name, isDirectory: true)
    }

    private static var file: URL {
        home.appendingPathComponent(revision, isDirectory: true)
            .appendingPathComponent(chosen.file)
    }

    public static var path: String? { HubFetch.completePath(file) }

    public static var onDisk: Bool { path != nil }

    public static var sizeText: String {
        ByteCountFormatter.string(fromByteCount: chosen.bytes,
                                  countStyle: .file)
    }

    public static func fetch(
        onProgress: @escaping @Sendable (HubFetch.Status) -> Void
    ) async -> String? {
        await HubFetch.fetchFailure(
            repo: repo, into: home, revision: revision, file: chosen.file,
            background: isOS, tag: "voice", report: onProgress)
    }

    public static func erase() {
        try? FileManager.default.removeItem(at: root)
    }

}

public enum HearingPack {

    static let repo = "leok7v/whistle"
    static let revision = "2cf3336eb343a699303895130a3937bb6de7a318"
    static let file = "whistle.cact"
    public static let bytes: Int64 = 16_919_407

    public static let page = URL(string: "https://huggingface.co/" + repo)!

    private static var home: URL {
        VoicePack.root.appendingPathComponent("whistle", isDirectory: true)
    }

    private static var fileURL: URL {
        home.appendingPathComponent(revision, isDirectory: true)
            .appendingPathComponent(file)
    }

    public static var path: String? { HubFetch.completePath(fileURL) }

    public static var onDisk: Bool { path != nil }

    public static func fetch(
        onProgress: @escaping @Sendable (HubFetch.Status) -> Void
    ) async -> String? {
        await HubFetch.fetchFailure(
            repo: repo, into: home, revision: revision, file: file,
            background: isOS, tag: "hearing", report: onProgress)
    }

}
