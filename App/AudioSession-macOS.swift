import CoreAudio
import Foundation

enum AudioSession {

    static var muted: Bool {
        var device = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var which = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        let found = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &which, 0, nil, &size,
            &device) == noErr
        var flag = UInt32(0)
        size = UInt32(MemoryLayout<UInt32>.size)
        var mute = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain)
        let read = found && AudioObjectGetPropertyData(
            device, &mute, 0, nil, &size, &flag) == noErr
        return read && flag != 0
    }

    static let settleSeconds = 0.5
    static let resettleSeconds = 0.3
    static func beginConversation() { }
    static func endConversation() { }
    static func beginRecording() { }
    static func endRecording() { }
    static func beginPlayback() { }
    static func endPlayback() { }
    static func onInterruption(_ body: @escaping @Sendable (Bool) -> Void) { }
    static func describe() -> String { "macOS: no session" }
}
