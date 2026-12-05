import Foundation

enum AudioSession {
    static let settleSeconds = 0.5
    static let resettleSeconds = 0.3
    static func beginConversation() { }
    static func endConversation() { }
    static func beginRecording() { }
    static func endRecording() { }
    static func beginPlayback() { }
    static func endPlayback() { }
    static func onInterruption(_ body: @escaping @Sendable () -> Void) { }
    static func describe() -> String { "macOS: no session" }
}
