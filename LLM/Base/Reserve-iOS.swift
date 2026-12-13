import Foundation

enum Reserve {
    static let caps = false

    static func bytes(_ ram: Int) -> Int { ram / 4 }
}
