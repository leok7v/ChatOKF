import Chat
import Foundation
import LLM
import Observation
import TTS

@MainActor @Observable final class VoiceSession {

    enum Mode: String, CaseIterable, Identifiable, Sendable {

        case off, replies, everything

        var id: String { rawValue }

        var label: String {
            switch self {
            case .off: return Words.say("Off")
            case .replies: return Words.say("Replies")
            case .everything: return Words.say("Everything")
            }
        }
    }

    var mode: Mode = VoiceSession.startMode() {
        didSet {
            UserDefaults.standard.set(mode.rawValue, forKey: "voiceMode")
            if mode != .off {
                UserDefaults.standard.set(mode.rawValue, forKey: "voiceLast")
            }
            if mode == .off { stopSpeaking() }
            if (oldValue == .off) != (mode == .off) { onEnabledChanged?() }
        }
    }

    @ObservationIgnored var onEnabledChanged: (@MainActor () -> Void)?
    @ObservationIgnored var onMuted: (@MainActor () -> Void)?

    private var hushed: Bool {
        mode != .off && demoVoice == nil && AudioSession.muted
    }

    private static func startMode() -> Mode {
        let d = UserDefaults.standard
        var result = Mode(rawValue: d.string(forKey: "voiceMode") ?? "")
        if result == nil {
            let spoken = d.bool(forKey: "speakReplies")
            let reasoning = d.object(forKey: "speakReasoning") as? Bool ?? false
            result = spoken ? (reasoning ? .everything : .replies) : .off
        }
        let speaks = VoicePack.onDisk && VoiceTerms.accepted
            && !VoiceSession.testHost
        return speaks ? result! : .off
    }

    private static let testHost = ProcessInfo.processInfo
        .environment["XCTestConfigurationFilePath"] != nil

    var enabled: Bool { mode != .off || demoVoice != nil }

    @ObservationIgnored var demoVoice: String? {
        didSet {
            player?.holdsOpen = demoVoice != nil
            if demoVoice == nil { player?.idle() }
        }
    }

    enum Pack { case missing, fetching, ready }

    private(set) var pack: Pack = VoicePack.onDisk ? .ready : .missing
    private(set) var fetchFraction = 0.0
    var asking = false
    var fetchFailure: String?
    @ObservationIgnored private var wanted: Mode?
    @ObservationIgnored private var fetchTask: Task<Void, Never>?
    @ObservationIgnored var onCancelCarried: (@MainActor () -> Void)?

    var fetchFailed: Bool {
        get { fetchFailure != nil }
        set { if !newValue { fetchFailure = nil } }
    }

    func toggle() {
        if enabled {
            mode = .off
        } else if pack == .fetching {
            cancelFetch()
        } else {
            let last = UserDefaults.standard.string(forKey: "voiceLast")
            choose(Mode(rawValue: last ?? "") ?? .replies)
        }
    }

    func choose(_ wish: Mode) {
        if wish == .off || permitted {
            mode = wish
        } else {
            wanted = wish
            requestPack()
        }
    }

    func requestPack() {
        if pack != .fetching { asking = true }
    }

    var packLanded: Bool { pack == .ready }

    func agree() {
        VoiceTerms.accept()
        asking = false
        if pack == .ready {
            if let wanted { mode = wanted }
            wanted = nil
        } else if pack == .missing {
            fetch()
        }
    }

    func carrying(_ fraction: Double) {
        if pack != .ready, fetchTask == nil {
            pack = .fetching
            fetchFraction = fraction
        }
    }

    func adoptPack() {
        if pack != .ready, fetchTask == nil {
            let landed = onDisk()
            pack = landed ? .ready : .missing
            if landed {
                mode = agreed()
                    ? wanted ?? VoiceSession.startMode() : .off
                wanted = nil
            }
        }
    }

    func decline() {
        asking = false
        wanted = nil
    }

    func cancelFetch() {
        wanted = nil
        if fetchTask == nil, pack == .fetching { onCancelCarried?() }
        fetchTask?.cancel()
    }

    func yieldFetch() -> Task<Void, Never>? {
        fetchTask?.cancel()
        return fetchTask
    }

    private func fetch() {
        pack = .fetching
        fetchFraction = 0
        let pace = Paced(milliseconds: 100)
        fetchTask = Task { @MainActor in
            let failure = await load { s in
                if pace.due(final: s.done >= s.total), s.total > 0 {
                    let fraction = Double(s.done) / Double(s.total)
                    Task { @MainActor in self.fetchFraction = fraction }
                }
            }
            let landed = failure == nil && onDisk()
            pack = landed ? .ready : .missing
            if landed, let wanted { mode = wanted }
            if !landed, !Task.isCancelled {
                fetchFailure = Words.say(
                    failure ?? "download failed, try again")
            }
            if landed || !Task.isCancelled { wanted = nil }
            fetchTask = nil
        }
    }

    var speakReasoning: Bool { mode == .everything }

    var voiceName: String = UserDefaults.standard
        .string(forKey: "voiceName") ?? Speech.defaultVoice.name {
        didSet { UserDefaults.standard.set(voiceName, forKey: "voiceName") }
    }

    var speed: Double = {
        let v = UserDefaults.standard.double(forKey: "voiceSpeed")
        return v > 0 ? v : 1.0
    }() {
        didSet { UserDefaults.standard.set(speed, forKey: "voiceSpeed") }
    }

    private(set) var speaking = false
    private(set) var paused = false
    private(set) var spokenText: String?
    private(set) var sounding = false
    @ObservationIgnored var onDuplexLost: (@MainActor () -> Void)?

    private(set) var engaged = false
    @ObservationIgnored private var generating = false
    @ObservationIgnored private var turnSilenced = false

    @ObservationIgnored private let player = VoicePlayer()
    @ObservationIgnored private var answer = VoiceSession.shaper()
    @ObservationIgnored private var reasoning = VoiceSession.shaper()

    private static func shaper() -> SpeakableText {
        SpeakableText(language: Words.language)
    }

    @ObservationIgnored private var cueTask: Task<Void, Never>?
    @ObservationIgnored private var cued = false
    private static let cueDelay = 3.5

    @ObservationIgnored private var answerByTag: [Int: String] = [:]
    @ObservationIgnored private var nextTag = 0

    @ObservationIgnored private let agreed: @MainActor () -> Bool

    var queued: Bool { player?.isActive ?? false }

    private var permitted: Bool { pack == .ready && agreed() }

    private func hand(_ text: String, tag: Int, voice: String) {
        if permitted {
            player?.enqueue(text, tag: tag, voice: voice, speed: Float(speed))
        }
    }

    typealias Load = (@escaping @Sendable (HubFetch.Status) -> Void)
        async -> String?

    @ObservationIgnored private let onDisk: @MainActor () -> Bool
    @ObservationIgnored private let load: Load

    init(pack: Pack? = nil,
         agreed: @escaping @MainActor () -> Bool = { VoiceTerms.accepted },
         onDisk: @escaping @MainActor () -> Bool = { VoicePack.onDisk },
         load: @escaping Load = { report in
             await VoicePack.fetch(onProgress: report)
         }) {
        self.agreed = agreed
        self.onDisk = onDisk
        self.load = load
        if let pack { self.pack = pack }
        player?.onActivity = { [weak self] _ in
            Task { @MainActor in
                let active = self?.player?.isActive ?? false
                self?.speaking = active
                if active { self?.engaged = true }
                if !active {
                    self?.player?.idle()
                    self?.settle()
                }
            }
        }
        player?.onSpeaking = { [weak self] tag in
            Task { @MainActor in
                self?.spokenText = tag.flatMap { t in self?.answerByTag[t] }
                self?.sounding = tag != nil
            }
        }
        player?.onDuplexLost = { [weak self] in
            Task { @MainActor in self?.onDuplexLost?() }
        }
    }

    private func settle() {
        if !generating && !(player?.isActive ?? false) { engaged = false }
    }

    var available: Bool { player != nil }

    func beginTurn(cue: SpokenCue.Kind = .thinking) {
        cueKind = cue
        stopSpeaking()
        answer = VoiceSession.shaper()
        reasoning = VoiceSession.shaper()
        answerByTag = [:]
        let quiet = hushed
        turnSilenced = quiet
        if enabled && !quiet {
            engaged = true
            generating = true
        }
        if quiet { onMuted?() }
        armCue()
    }

    func answerArrived(_ piece: String) {
        disarmCue()
        if enabled {
            for segment in answer.push(piece) {
                say(segment.spoken, shown: segment.shown)
            }
        }
    }

    func reasoningArrived(_ piece: String) {
        disarmCue()
        if enabled && speakReasoning {
            for segment in reasoning.push(piece) { say(segment.spoken) }
        }
    }

    func endTurn() {
        disarmCue()
        if enabled {
            for segment in reasoning.finish() { say(segment.spoken) }
            for segment in answer.finish() {
                say(segment.spoken, shown: segment.shown)
            }
        }
        answer = VoiceSession.shaper()
        reasoning = VoiceSession.shaper()
        generating = false
        settle()
    }

    @ObservationIgnored private var cueKind: SpokenCue.Kind = .thinking

    private func armCue() {
        cueTask?.cancel()
        cued = false
        cueTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(VoiceSession.cueDelay))
            if !Task.isCancelled && enabled && !cued {
                cued = true
                say(SpokenCue.phrase(cueKind))
            }
        }
    }

    private func disarmCue() {
        cueTask?.cancel()
        cueTask = nil
    }

    private static let toolCueDelay = 1.2

    func toolStarted(_ spoken: String?) {
        cueTask?.cancel()
        cueTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(VoiceSession.toolCueDelay))
            if !Task.isCancelled && enabled {
                say(SpokenCue.forTool(spoken))
            }
        }
    }

    func toolFinished() {
        disarmCue()
    }

    func stopSpeaking() {
        disarmCue()
        player?.stop()
        paused = false
        speaking = false
        spokenText = nil
        generating = false
        engaged = false
        turnSilenced = true
    }

    private func say(_ text: String, shown: String? = nil) {
        if !turnSilenced {
            let tag = nextTag
            nextTag += 1
            if let shown {
                answerByTag[tag] = shown
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
            hand(text, tag: tag, voice: demoVoice ?? voiceName)
        }
    }

    func beginDuplex(rate: Double,
                     _ onSamples: @escaping @Sendable ([Float]) -> Void)
        async -> String? {
        var out: String? = "the reading voice is not available"
        if let player {
            out = await player.beginDuplex(rate: rate, onSamples)
        }
        return out
    }

    var duplex: Bool { player?.duplex ?? false }

    func endDuplex() {
        stopSpeaking()
        player?.endDuplex()
    }

    func announce(_ text: String) {
        if enabled && !hushed {
            turnSilenced = false
            engaged = true
            say(text)
        }
    }

    func pause() {
        player?.pause()
        paused = true
    }

    func resume() {
        player?.resume()
        paused = false
    }

    func warm() {
        if pack == .ready { player?.warm() }
    }

    func record(to url: URL, muted: Bool) {
        if pack == .ready { player?.record(to: url, muted: muted) }
    }

    func endRecording() {
        player?.endRecording()
    }

    func read(_ text: String, voice: String) async {
        if permitted, let player {
            player.stop()
            hand(text, tag: -1, voice: voice)
            try? await Task.sleep(for: .milliseconds(300))
            while player.isActive {
                try? await Task.sleep(for: .milliseconds(100))
            }
        } else {
            Diag.shared.report(.turn, "[demo] no voice pack or no agreement, "
                               + "not read: "
                               + String(text.prefix(40)).debugDescription)
        }
    }

    func preview(_ voice: SpeechVoice) {
        if permitted {
            player?.stop()
            hand(SpokenCue.preview, tag: -1, voice: voice.name)
        } else {
            requestPack()
        }
    }
}

enum SpokenCue {

    enum Kind { case thinking, consulting, looking, watching, reading }

    static var preview: String {
        Words.say("This is how I will read your replies.")
    }

    private static let thinking = [
        "Let me think about that.",
        "One moment.",
        "Thinking that through.",
    ]

    private static let consulting = [
        "Looking that up.",
        "Let me check a source.",
        "Just a moment while I look.",
    ]

    private static let looking = [
        "I am studying your picture with a magnifying glass.",
        "Let me take a good look at that.",
        "I need a moment to take this in.",
    ]

    private static let watching = [
        "I am looking at your video frame by frame.",
        "Watching this through.",
        "Give me a moment with the footage.",
    ]

    private static let reading = [
        "I need a moment to read what you attached.",
        "Let me look at what is inside that.",
        "Reading through it now.",
    ]

    @MainActor static func forTool(_ spoken: String?) -> String {
        spoken.map { pick in Words.say(pick) } ?? phrase(.consulting)
    }

    nonisolated(unsafe) private static var turn = 0

    @MainActor static func phrase(_ kind: Kind) -> String {
        let list: [String]
        switch kind {
        case .thinking: list = thinking
        case .consulting: list = consulting
        case .looking: list = looking
        case .watching: list = watching
        case .reading: list = reading
        }
        let pick = list[turn % list.count]
        turn += 1
        return Words.say(pick)
    }

}
