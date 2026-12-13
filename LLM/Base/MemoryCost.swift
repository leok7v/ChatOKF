import Foundation

public struct MemoryCost: Equatable, Sendable {
    public let row: Int
    public let fixed: Int

    public static let idle = 4
    public static let least = 8192

    public init(row: Int, fixed: Int) {
        self.row = row
        self.fixed = fixed
    }

    public func most(_ spare: Int) -> Int {
        row > 0 ? max(0, spare - fixed) / row : .max
    }

    public func fitting(_ spare: Int, least: Int) -> Int {
        let rows = most(spare)
        var out = least
        while out <= rows / 2 { out *= 2 }
        return out
    }

    public static func spare(ram: Int, file: Int) -> Int {
        let free = max(0, ram - file - Reserve.bytes(ram))
        return free - free / MemoryCost.idle
    }

    public func context(_ trained: Int, ram: Int, file: Int) -> Int {
        let fits = most(MemoryCost.spare(ram: ram, file: file))
        var out = trained
        if fits < Int.max {
            let room = max(MemoryCost.least, fits)
            out = trained > 0 ? min(trained, room) : room
        }
        return out
    }

    public func capacity(ram: Int, file: Int, least: Int) -> Int {
        fitting(MemoryCost.spare(ram: ram, file: file), least: least)
    }
}
