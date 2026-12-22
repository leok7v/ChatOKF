import Foundation

public struct ChatSettings: Sendable {
    public var thinking: Bool
    package var suppressed: Bool
    public var effort: String?
    public var softCap: Int
    public var hardCap: Int
    package var maxTokens: Int
    package var runner: (any ToolRunner)?
    package var limits = RoundPolicy()
    public var readRate: Double
    public var drafts = true
    package var trace: (@Sendable (TraceEvent) -> Void)?

    public init(thinking: Bool = false, suppressed: Bool = false,
                effort: String? = nil, softCap: Int = 0, hardCap: Int = 0,
                maxTokens: Int = .max, runner: (any ToolRunner)? = nil,
                readRate: Double = ReadBudget.defaultRate,
                trace: (@Sendable (TraceEvent) -> Void)? = nil) {
        self.thinking = thinking
        self.suppressed = suppressed
        self.effort = effort
        self.softCap = softCap
        self.hardCap = hardCap
        self.maxTokens = maxTokens
        self.runner = runner
        self.readRate = readRate
        self.trace = trace
    }

    public mutating func think(_ on: Bool) {
        thinking = on
        suppressed = !on
    }

    public var reasons: Bool { thinking && !suppressed }

    public mutating func capThinking(_ cap: Int) {
        softCap = cap
        hardCap = cap * 2
    }

    public static func thinkCap(seconds: Double, rate: Double) -> Int {
        max(300, Int((seconds * rate / 100).rounded()) * 100)
    }

    var quiet: ChatSettings {
        var out = self
        out.think(false)
        out.softCap = 0
        out.hardCap = 0
        out.runner = nil
        out.trace = nil
        return out
    }
}
