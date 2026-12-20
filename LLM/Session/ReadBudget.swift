import Foundation

public final class ReadBudget: @unchecked Sendable {
    static let seconds = Flags.double("read-budget") ?? 12
    static let bytesPerToken = 3.5
    static let floorChars = 2000
    static let ceilingChars = 24000
    static let turnFactor = 2.5
    public static let defaultRate = 100.0
    static let leastRead = 500

    private let lock = NSLock()
    private var spent = 0

    package let articleChars: Int
    package let turnChars: Int

    package init(rate: Double = ReadBudget.defaultRate) {
        let pp = rate > 0 ? rate : ReadBudget.defaultRate
        let raw = pp * ReadBudget.seconds * ReadBudget.bytesPerToken
        articleChars = min(ReadBudget.ceilingChars,
                           max(ReadBudget.floorChars, Int(raw)))
        turnChars = Int(Double(articleChars) * ReadBudget.turnFactor)
    }

    package var room: Int {
        lock.lock()
        defer { lock.unlock() }
        return max(0, turnChars - spent)
    }

    package var exhausted: Bool { room < ReadBudget.leastRead }

    package func charge(_ chars: Int) {
        lock.lock()
        spent += max(0, chars)
        lock.unlock()
    }
}
