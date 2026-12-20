import CoreGraphics
import Foundation
import LLM
import MD

public struct Doc: Identifiable, Sendable {
    public let id = UUID()
    public let name: String
    public let content: String
    public let url: URL?
    public let short: Bool
    public let total: Int

    public init(name: String, content: String, url: URL?, short: Bool,
                total: Int) {
        self.name = name
        self.content = content
        self.url = url
        self.short = short
        self.total = total
    }
}

public struct DocRef: Hashable, Sendable {
    public let url: URL
    public let bytes: Int
    public let short: Bool
    public let total: Int
    public let read: Int
    public let cut: String

    public init(url: URL, bytes: Int, short: Bool, total: Int,
                read: Int? = nil, cut: String = "") {
        self.url = url
        self.bytes = bytes
        self.short = short
        self.total = total
        self.read = read ?? bytes
        self.cut = cut
    }
}

public struct ImageAttachment: Identifiable, Sendable {
    public let id = UUID()
    public let name: String
    public let file: String
    public let data: Data
    public var thumbnail: CGImage?
    public var preview: CGImage?

    public init(name: String, file: String, data: Data,
                thumbnail: CGImage? = nil, preview: CGImage? = nil) {
        self.name = name
        self.file = file
        self.data = data
        self.thumbnail = thumbnail
        self.preview = preview
    }
}

public struct ClipAttachment: Identifiable, Sendable {
    public let id = UUID()
    public let name: String
    public let file: String
    public let url: URL
    public let isVideo: Bool
    public var thumbnail: CGImage?

    public init(name: String, file: String, url: URL, isVideo: Bool,
                thumbnail: CGImage?) {
        self.name = name
        self.file = file
        self.url = url
        self.isVideo = isVideo
        self.thumbnail = thumbnail
    }

    public func attached(_ media: any Senses, budget: Int,
                         onFrame: (@Sendable (VideoPeek) -> Void)? = nil)
        async throws -> Attached {
        var out = Attached()
        if isVideo {
            var seen = 0
            out.append(try await media.video(url: url, budget: budget) {
                img, _ in
                if let onFrame,
                   let peek = VideoPeek(index: seen, full: img) {
                    onFrame(peek)
                }
                seen += 1
            })
            for heard in (try? await media.audio(url: url)) ?? [] {
                out.parts.append(.audio)
                out.spans.append(heard)
            }
        } else {
            for heard in try await media.audio(url: url) {
                out.parts.append(.audio)
                out.spans.append(heard)
            }
        }
        return out
    }
}

public struct ToolRound: Identifiable, Sendable {
    public let id: Int
    public let emitted: String
    public let label: String
    public let symbol: String
    public let args: String
    public var result: String?
    public var status: ToolStatus?
    public var artifacts: [ToolArtifact]
    public var call: RoundCall? = nil

    @MainActor public init(_ event: ToolRoundEvent) {
        self.init(id: event.round, emitted: event.name,
                  label: Session.toolLabel(event),
                  symbol: Session.toolSymbol(event),
                  args: Session.toolArgs(event), result: event.result,
                  status: event.outcome?.status,
                  artifacts: event.outcome?.artifacts ?? [])
        call = event.call
    }

    public init(id: Int, emitted: String, label: String, symbol: String,
                args: String, result: String?, status: ToolStatus? = nil,
                artifacts: [ToolArtifact] = []) {
        self.status = status
        self.artifacts = artifacts
        self.id = id
        self.emitted = emitted
        self.label = label
        self.symbol = symbol
        self.args = args
        self.result = result
    }
}

public struct Message: Identifiable, Sendable {
    public let id = UUID()
    public let fromUser: Bool
    public var text: String
    public var images: [CGImage] = []
    public var clips: [URL] = []
    public var posters: [CGImage] = []
    public var docs: [DocRef] = []
    public var toolRounds: [ToolRound] = []
    public var reasoning = ""
    public var placeholder = false
    public var loopStopped = false
    public var cut = ""
    public var answerDoc = Markdown.Document.empty
    public var reasoningDoc = Markdown.Document.empty
    public var prompt = ""
    public var soft: URL? = nil
    public var sound = false
    public var web: Bool? = nil

    public init(fromUser: Bool, text: String, images: [CGImage] = [],
                clips: [URL] = [], posters: [CGImage] = [],
                docs: [DocRef] = [],
                toolRounds: [ToolRound] = [], reasoning: String = "",
                placeholder: Bool = false, loopStopped: Bool = false,
                answerDoc: Markdown.Document = .empty,
                reasoningDoc: Markdown.Document = .empty,
                prompt: String = "", soft: URL? = nil) {
        self.fromUser = fromUser
        self.text = text
        self.images = images
        self.clips = clips
        self.posters = posters
        self.docs = docs
        self.toolRounds = toolRounds
        self.reasoning = reasoning
        self.placeholder = placeholder
        self.loopStopped = loopStopped
        self.answerDoc = answerDoc
        self.reasoningDoc = reasoningDoc
        self.prompt = prompt
        self.soft = soft
    }

    public var laid: String { prompt.isEmpty ? text : prompt }

    public var laidRounds: [LaidRound] {
        toolRounds.compactMap { round in
            round.call.flatMap { call in
                round.result.map { text in
                    LaidRound(call: call, result: text)
                }
            }
        }
    }

    public var replied: String {
        var out = text
        if let last = laidRounds.last {
            out = String(decoding: text.utf8.dropFirst(last.call.said),
                         as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if out.isEmpty, toolRounds.last?.status == .stopped {
            out = ChatSession.stoppedAnswer
        }
        return out
    }
}
