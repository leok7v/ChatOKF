import Foundation

enum Reserve {
    static let caps = true

    static func bytes(_ ram: Int) -> Int { min(8 << 30, ram / 4) }
}
