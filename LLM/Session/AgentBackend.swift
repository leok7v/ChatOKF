import Foundation


public enum ContentPart: Sendable {
    case text(String)
    case image
    case audio
    case video

    package var noun: String {
        switch self {
        case .text: "text"
        case .image: "image"
        case .audio: "audio"
        case .video: "video"
        }
    }
}

package struct AgentMessage: Sendable {
    package var role: String
    package var content: String
    package var contentParts: [ContentPart]?
    package var toolCalls: [AgentToolCall]
    package var reasoning: String?
    package var name: String?

    package init(role: String, content: String,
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

package struct AgentToolCall: Sendable {
    package var name: String
    package var arguments: [ToolArg]

    package init(name: String, arguments: [ToolArg]) {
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
    package let overrun: Int
    package let stopToken: Int32?
    public let prefillDone: Int
    public let prefillTotal: Int
    public let readFraction: Double
    public let readStop: String
    package init(ctx: Int, thinkTokens: Int, contentTokens: Int,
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

package protocol BackendState: Sendable {}
