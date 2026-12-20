import Foundation

enum Reserve {
    static let ceiling = Int.max

    static func left() -> Int { os_proc_available_memory() }
}
