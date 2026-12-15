import CoreHaptics
import LLM
import UIKit

@MainActor enum ThinkingHaptics {

    static let key = "thinkingHaptics"
    static let tickSeconds = 20
    private static var engine: CHHapticEngine?
    private static var ticks: CHHapticPatternPlayer?
    private static var closing: CHHapticPatternPlayer?
    private static var waiting = 0
    private static var finishing: Task<Void, Never>?

    static var allowed: Bool {
        UIDevice.current.userInterfaceIdiom == .phone
            && CHHapticEngine.capabilitiesForHardware().supportsHaptics
            && (UserDefaults.standard.object(forKey: key) as? Bool ?? true)
    }

    static func begin() {
        finishing?.cancel()
        finishing = nil
        waiting += 1
        if ticks == nil && allowed { start() }
    }

    static func end() {
        waiting = max(0, waiting - 1)
        if waiting == 0 {
            finishing = Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(250))
                if !Task.isCancelled { finish() }
            }
        }
    }

    private static func tap(_ at: Double, _ intensity: Float,
                            _ sharpness: Float) -> CHHapticEvent {
        CHHapticEvent(eventType: .hapticTransient, parameters: [
            CHHapticEventParameter(parameterID: .hapticIntensity,
                                   value: intensity),
            CHHapticEventParameter(parameterID: .hapticSharpness,
                                   value: sharpness),
        ], relativeTime: at)
    }

    private static func play(_ events: [CHHapticEvent], _ label: String)
        -> CHHapticPatternPlayer? {
        var player: CHHapticPatternPlayer? = nil
        do {
            let running = try engine ?? CHHapticEngine()
            engine = running
            try running.start()
            let pattern = try CHHapticPattern(events: events, parameters: [])
            let made = try running.makePlayer(with: pattern)
            try made.start(atTime: CHHapticTimeImmediate)
            player = made
        } catch {
            engine = nil
            Diag.shared.report("[haptic] \(label) failed: \(error)")
        }
        return player
    }

    private static func start() {
        let quiet = (1...tickSeconds).map { second in
            tap(Double(second), 0.4, 0.6)
        }
        ticks = play([tap(0, 0.7, 0.4)] + quiet, "start")
    }

    private static func finish() {
        try? ticks?.stop(atTime: CHHapticTimeImmediate)
        if ticks != nil { closing = play([tap(0, 0.9, 0.6)], "finish") }
        ticks = nil
        finishing = nil
    }

}
