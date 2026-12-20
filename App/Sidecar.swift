import Chat
import Foundation
import LLM

enum Sidecar: CaseIterable {

    case encoder, voice, hearing

    static var missing: [Sidecar] {
        allCases.filter { pack in !pack.onDisk }
    }

    var label: String { Words.say(english) }

    var english: String {
        let out: String
        switch self {
        case .encoder: out = "memory encoder"
        case .voice: out = "text to speech"
        case .hearing: out = "speech to text"
        }
        return out
    }

    var bytes: Int64 {
        let out: Int64
        switch self {
        case .encoder: out = EncoderPack.bytes
        case .voice: out = VoicePack.chosen.bytes
        case .hearing: out = HearingPack.bytes
        }
        return out
    }

    var onDisk: Bool {
        let out: Bool
        switch self {
        case .encoder: out = EncoderPack.onDisk
        case .voice: out = VoicePack.onDisk
        case .hearing: out = HearingPack.onDisk
        }
        return out
    }

    var page: URL {
        let out: URL
        switch self {
        case .encoder: out = EncoderPack.page
        case .voice: out = VoicePack.page
        case .hearing: out = HearingPack.page
        }
        return out
    }

    var sizeText: String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    func fetch(_ onProgress: @escaping @Sendable (HubFetch.Status) -> Void)
        async -> String? {
        let out: String?
        switch self {
        case .encoder:
            out = await EncoderPack.fetch(background: isOS,
                                          onProgress: onProgress)
        case .voice:
            out = await VoicePack.fetch(onProgress: onProgress)
        case .hearing:
            out = await HearingPack.fetch(onProgress: onProgress)
        }
        return out
    }

}

enum PackFetch: Equatable {

    case none
    case running(Sidecar, Double)
    case ended(Double)

    var pack: Sidecar? {
        let out: Sidecar?
        switch self {
        case .running(let pack, _): out = pack
        case .none, .ended: out = nil
        }
        return out
    }

    var fraction: Double {
        let out: Double
        switch self {
        case .none: out = 0
        case .running(_, let fraction), .ended(let fraction): out = fraction
        }
        return out
    }

    var note: String? {
        pack.map { pack in
            Words.say("Downloading %@, %lld%%", pack.label,
                      Int(fraction * 100))
        }
    }

}
