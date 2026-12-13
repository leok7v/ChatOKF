import Foundation


public enum ContentPart: Sendable {
    case text(String)
    case image
    case audio
    case video

    public var noun: String {
        switch self {
        case .text: "text"
        case .image: "image"
        case .audio: "audio"
        case .video: "video"
        }
    }
}

public struct AgentMessage: Sendable {
    public var role: String
    public var content: String
    public var contentParts: [ContentPart]?
    public var toolCalls: [AgentToolCall]
    public var reasoning: String?
    public var name: String?

    public init(role: String, content: String,
                contentParts: [ContentPart]? = nil,
                toolCalls: [AgentToolCall] = [], reasoning: String? = nil,
                name: String? = nil) {
        self.role = role
        self.content = content
        self.contentParts = contentParts
        self.toolCalls = toolCalls
        self.reasoning = reasoning
        self.name = name
    }
}

public struct AgentToolCall: Sendable {
    public var name: String
    public var arguments: [ToolArg]

    public init(name: String, arguments: [ToolArg]) {
        self.name = name
        self.arguments = arguments
    }
}

public struct TurnMetrics: Sendable {
    public let ctx: Int
    public let thinkTokens: Int
    public let contentTokens: Int
    public let pp: Double
    public let tg: Double
    public let tgGPU: Double
    public let endReason: String
    public let overrun: Int
    public let stopToken: Int32?
    public let prefillDone: Int
    public let prefillTotal: Int
    public let readFraction: Double
    public let readStop: String
    public init(ctx: Int, thinkTokens: Int, contentTokens: Int,
                pp: Double = 0, tg: Double = 0, tgGPU: Double = 0,
                endReason: String = "",
                overrun: Int = 0, stopToken: Int32? = nil,
                prefillDone: Int = 0, prefillTotal: Int = 0,
                readFraction: Double = 1, readStop: String = "") {
        self.ctx = ctx
        self.thinkTokens = thinkTokens
        self.contentTokens = contentTokens
        self.pp = pp
        self.tg = tg
        self.tgGPU = tgGPU
        self.endReason = endReason
        self.overrun = overrun
        self.stopToken = stopToken
        self.prefillDone = prefillDone
        self.prefillTotal = prefillTotal
        self.readFraction = readFraction
        self.readStop = readStop
    }
}

public protocol BackendState: Sendable {}

public struct NullBackendState: BackendState {}
