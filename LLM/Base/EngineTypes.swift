import Foundation

public enum EngineError: Error {
    case missingModel(String)
    case contextFull
    case stopped
}

public struct SpecTurn: Sendable {
    public private(set) var cycles = 0
    public private(set) var committed = 0
    public private(set) var drafted = 0
    public private(set) var accepted = 0

    public init() {}

    public mutating func add(drafted: Int, accepted: Int) {
        cycles += 1
        committed += accepted + 1
        self.drafted += drafted
        self.accepted += accepted
    }

    public mutating func add(_ other: SpecTurn) {
        cycles += other.cycles
        committed += other.committed
        drafted += other.drafted
        accepted += other.accepted
    }

    public mutating func drain() -> SpecTurn? {
        let out = cycles > 0 ? self : nil
        self = SpecTurn()
        return out
    }

    public var tokensPerCycle: Double {
        Double(committed) / Double(max(cycles, 1))
    }
    public var acceptRate: Double {
        Double(accepted) / Double(max(drafted, 1))
    }
}

public enum Drafts {

    public static func scan(_ drafts: [Int32], pick: (Int) -> Int32)
        -> (accepted: Int, bonus: Int32) {
        var accepted = 0
        var row = pick(0)
        while accepted < drafts.count && row == drafts[accepted] {
            accepted += 1
            row = pick(accepted)
        }
        return (accepted, row)
    }
}
