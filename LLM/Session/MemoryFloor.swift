import Foundation

public enum MemoryFloor {

    public static let read = UInt64(Flags.int("read-floor-mb") ?? 300) << 20

    public static let chat = UInt64(
        Flags.int("chat-floor-mb") ?? chatMB(Machine.gigabytes)) << 20

    static let shiftRise: UInt64 = 100 << 20

    public static let shift = Flags.int("shift-floor-mb").map { mb in
        UInt64(mb) << 20
    } ?? chat + shiftRise

    public static let floorAt = Flags.int("floor-at-tokens") ?? 0

    public static func chatMB(_ gb: Int) -> Int {
        min(gb * 50, 250)
    }

    public static func headroom(_ raw: Int) -> UInt64? {
        raw > 0 ? UInt64(raw) : nil
    }

    public static var left: UInt64? { headroom(Machine.left) }

    public static func readGuard() -> String? {
        starved(below: read, "[read] cut: ")
    }

    public static func chatGuard() -> String? {
        starved(below: chat, "[chat] cut: ")
    }

    public static var softGuard: (@Sendable (Int) -> String?)? {
        softGuard(long: LongChat.on, at: floorAt)
    }

    static func softGuard(long: Bool,
                          at count: Int) -> (@Sendable (Int) -> String?)? {
        long || count > 0 ? shiftGuard : nil
    }

    public static func shiftGuard(_ tokens: Int) -> String? {
        shiftGuard(tokens, at: floorAt)
    }

    static func shiftGuard(_ tokens: Int, at count: Int) -> String? {
        count > 0 ? reached(tokens, count)
                  : starved(below: shift, "[shift] floor: ")
    }

    static func reached(_ tokens: Int, _ count: Int) -> String? {
        tokens >= count
            ? "the chat holds \(tokens) tokens, floor-at-tokens \(count)"
            : nil
    }

    static func starved(below floor: UInt64, _ tag: String) -> String? {
        let out = left.flatMap { bytes in
            bytes < floor
                ? "\(bytes >> 20) MB left before the device kills the app, "
                    + "floor \(floor >> 20) MB"
                : nil
        }
        if let out { Diag.shared.report(.turn, tag + out) }
        return out
    }
}
