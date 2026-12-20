import AVFoundation
import Foundation

enum AudioSession {

    nonisolated(unsafe) private static var recording = false
    nonisolated(unsafe) private static var conversing = false
    static let settleSeconds = 3.0
    static let resettleSeconds = 1.0
    private static let lock = NSLock()

    static var muted: Bool {
        AVAudioSession.sharedInstance().outputVolume == 0
    }

    static func beginConversation() {
        lock.lock()
        conversing = true
        lock.unlock()
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playAndRecord, mode: .voiceChat,
                                 options: [.defaultToSpeaker])
        try? session.setActive(true)
    }

    static func endConversation() {
        lock.lock()
        conversing = false
        lock.unlock()
        try? AVAudioSession.sharedInstance().setActive(
            false, options: [.notifyOthersOnDeactivation])
    }

    static func beginRecording() {
        lock.lock()
        let held = conversing
        recording = !held
        lock.unlock()
        if !held {
            let session = AVAudioSession.sharedInstance()
            try? session.setCategory(.record, mode: .measurement)
            try? session.setActive(true)
        }
    }

    static func endRecording() {
        lock.lock()
        let held = conversing
        recording = false
        lock.unlock()
        if !held {
            try? AVAudioSession.sharedInstance().setActive(
                false, options: [.notifyOthersOnDeactivation])
        }
    }

    static func beginPlayback() {
        lock.lock()
        let micActive = recording || conversing
        lock.unlock()
        if !micActive {
            let session = AVAudioSession.sharedInstance()
            try? session.setCategory(.playback, mode: .spokenAudio)
            try? session.setActive(true)
        }
    }

    static func endPlayback() {
        lock.lock()
        let micActive = recording || conversing
        lock.unlock()
        if !micActive {
            try? AVAudioSession.sharedInstance().setActive(
                false, options: [.notifyOthersOnDeactivation])
        }
    }

    static func onInterruption(_ body: @escaping @Sendable (Bool) -> Void) {
        let center = NotificationCenter.default
        center.addObserver(
            forName: AVAudioSession.interruptionNotification, object: nil,
            queue: nil) { note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey]
                as? UInt
            if raw == AVAudioSession.InterruptionType.began.rawValue {
                body(true)
            } else if raw == AVAudioSession.InterruptionType.ended.rawValue {
                body(false)
            }
        }
        center.addObserver(
            forName: AVAudioSession.mediaServicesWereResetNotification,
            object: nil, queue: nil) { _ in body(true) }
    }

    static func describe() -> String {
        let s = AVAudioSession.sharedInstance()
        let route = s.currentRoute.inputs
            .map { i in "\(i.portType.rawValue)/\(i.portName)" }
            .joined(separator: ",")
        return String(format:
            "cat=%@ mode=%@ inputAvailable=%@ rate=%.0f inputs=[%@] "
            + "channels=%d",
            s.category.rawValue, s.mode.rawValue,
            s.isInputAvailable ? "yes" : "NO",
            s.sampleRate, route.isEmpty ? "none" : route,
            s.inputNumberOfChannels)
    }

}
