import Foundation

public enum EncoderPack {

    static let repo = "leok7v/bekko-embedding-v1-a25m"
    static let revision = "b33646eb1f70cbc4bd9f01482d03485b7d18f8b2"
    package static let file = "bekko-embedding-v1-a25m-Q8_0.gguf"
    public static let bytes: Int64 = 137_000_480
    package static let name = "bekko-embedding-v1-a25m"

    public static let page = URL(string: "https://huggingface.co/" + repo)!

    public static let root: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true)) ?? fm.temporaryDirectory
        let named = Flags.value("encoder-folder") ?? ""
        return named.isEmpty
            ? support.appendingPathComponent("encoder", isDirectory: true)
            : URL(fileURLWithPath: named, isDirectory: true)
    }()

    private static var home: URL {
        root.appendingPathComponent("a25m", isDirectory: true)
    }

    private static var fileURL: URL {
        home.appendingPathComponent(revision, isDirectory: true)
            .appendingPathComponent(file)
    }

    package static var path: String? { HubFetch.completePath(fileURL) }

    public static var onDisk: Bool { path != nil }

    package static var sizeText: String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    public static func fetch(
        background: Bool,
        onProgress: @escaping @Sendable (HubFetch.Status) -> Void
    ) async -> String? {
        await HubFetch.fetchFailure(
            repo: repo, into: home, revision: revision, file: file,
            background: background, tag: "encoder", report: onProgress)
    }

    public static func erase() {
        try? FileManager.default.removeItem(at: root)
    }

}
