import AVFoundation
import Chat
import Foundation
import LLM
import TTS

final class VoicePlayer: @unchecked Sendable {

    private static let readAhead = 2
    private static let primerSeconds = 0.25
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let synthQueue = DispatchQueue(label: "chatokf.tts.synth",
                                           qos: .userInitiated)
    private let lock = NSLock()

    // AVAudioPlayerNode.stop() blocks on the render thread, so transport runs
    // here, not on the main actor; without `qos:` a queue is UNSPECIFIED.
    private let nodeQueue = DispatchQueue(label: "chatokf.tts.node",
                                          qos: .default)
    private var speech: Speech?
    private var unsynthesized: [Entry] = []
    private var bufferedTags: [Int] = []
    private var pending: [Scheduled] = []
    private var nextSerial = 0

    private struct Entry {
        let text: String
        let tag: Int
        let voice: String
        let speed: Float
    }

    private struct Scheduled {
        let serial: Int
        let buffer: AVAudioPCMBuffer
        let mark: Int
    }
    private var synthesizing = 0
    private var buffered = 0
    private var epoch = 0
    private var running = false
    private var isPaused = false

    var onActivity: (@Sendable (Bool) -> Void)?
    var onSpeaking: (@Sendable (Int?) -> Void)?
    var onDuplexLost: (@Sendable () -> Void)?
    private var duplexSince = Date()
    private static let duplexGrace = 2.0
    private var holding = false
    private var duplexOn = false
    private var demoFile: AVAudioFile?
    private var demoHost: UInt64 = 0
    private var demoWritten = 0.0
    private var demoConverter: AVAudioConverter?
    private var watch: Microphone.Watch?

    static let speechFloorDefault = 3
    static let speechFloorGB = Flags.int("speech-floor")
        ?? VoicePlayer.speechFloorDefault

    typealias Synth = @Sendable (String, String, Float) -> [Float]
    private let synth: Synth?

    init?(synth: Synth? = nil) {
        self.synth = synth
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                sampleRate: Double(Speech.sampleRate),
                                channels: 1, interleaved: false)
        if let fmt, installedGB >= VoicePlayer.speechFloorGB {
            format = fmt
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: fmt)
            watch = Microphone.Watch(engine) { [weak self] in
                self?.recover()
            }
            AudioSession.onInterruption { [weak self] began in
                self?.interrupted(began)
            }
        } else {
            return nil
        }
    }

    enum Reaction { case ends, replays, waits }

    static func reaction(began: Bool, duplex: Bool) -> Reaction {
        var out = Reaction.waits
        if began && duplex {
            out = .ends
        } else if !began && !duplex {
            out = .replays
        }
        return out
    }

    private func interrupted(_ began: Bool) {
        switch VoicePlayer.reaction(began: began, duplex: duplex) {
        case .ends:
            log("audio interrupted in duplex, the conversation ends")
            onDuplexLost?()
        case .replays:
            log("the interruption ended, the read goes on")
            recover()
        case .waits:
            break
        }
    }

    private func recover() {
        lock.lock()
        let lost = duplexOn && Date().timeIntervalSince(duplexSince)
            >= VoicePlayer.duplexGrace
        let kept = duplexOn && !lost
        lock.unlock()
        if lost {
            log("engine reconfigured in duplex, the conversation ends")
            onDuplexLost?()
        }
        nodeQueue.async { [weak self] in
            if let self, !lost, !kept {
                self.lock.lock()
                let lost = self.pending
                let wasRunning = self.running
                let paused = self.isPaused
                self.pending = []
                self.running = false
                self.lock.unlock()
                self.log("engine reconfigured, \(lost.count) buffer(s) "
                         + "replayed")
                self.node.stop()
                self.node.reset()
                if wasRunning || !lost.isEmpty {
                    self.startEngine()
                    for item in lost where self.engine.isRunning {
                        self.scheduleKept(item.buffer, mark: item.mark)
                    }
                    if !paused, self.engine.isRunning { self.node.play() }
                    if !self.engine.isRunning { self.silenced() }
                }
            } else if let self, kept, !self.engine.isRunning {
                if (try? self.engine.start()) != nil {
                    self.log("engine restarted inside the duplex grace")
                } else {
                    self.log("engine did not restart, the conversation ends")
                    self.onDuplexLost?()
                }
            }
        }
    }

    private func scheduleKept(_ buffer: AVAudioPCMBuffer, mark: Int) {
        lock.lock()
        nextSerial += 1
        let serial = nextSerial
        pending.append(Scheduled(serial: serial, buffer: buffer, mark: mark))
        lock.unlock()
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) {
            [weak self] _ in
            self?.finished(serial: serial, mark: mark)
        }
    }

    private func ready() -> Speech? {
        lock.lock()
        let have = speech
        lock.unlock()
        var result = have
        if result == nil {
            let built = VoicePack.path.flatMap { path in Speech(pack: path) }
            lock.lock()
            if speech == nil { speech = built }
            result = speech
            lock.unlock()
        }
        return result
    }

    var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return synthesizing > 0 || buffered > 0 || !unsynthesized.isEmpty
    }

    var holdsOpen: Bool {
        get {
            lock.lock()
            defer { lock.unlock() }
            return holding
        }
        set {
            lock.lock()
            holding = newValue
            lock.unlock()
        }
    }

    private func log(_ what: @autoclosure () -> String) {
        if DiagGate.voice.on { Diag.shared.report(.voice, "[tts] " + what()) }
    }

    private static func memory() -> String {
        let mb = 1_048_576.0
        return Footprint.sample().map { s in
            String(format: "footprint %.0f MB, headroom %.0f MB",
                   Double(s.footprint) / mb,
                   Double(s.headroomToJetsam ?? 0) / mb)
        } ?? "footprint unknown"
    }

    private func counts() -> String {
        lock.lock()
        defer { lock.unlock() }
        return "synthesizing \(synthesizing) buffered \(buffered) "
            + "unsynthesized \(unsynthesized.count) epoch \(epoch) "
            + "paused \(isPaused) running \(running)"
    }

    func enqueue(_ text: String, tag: Int, voice: String, speed: Float) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            lock.lock()
            unsynthesized.append(Entry(text: trimmed, tag: tag, voice: voice,
                                       speed: speed))
            lock.unlock()
            log("enqueue \(trimmed.count) chars | \(counts())")
            nodeQueue.async { [weak self] in self?.startEngine() }
            pump()
        }
    }

    func warm() {
        nodeQueue.async { [weak self] in self?.startEngine() }
    }

    func endRecording() {
        node.removeTap(onBus: 0)
        engine.mainMixerNode.outputVolume = 1
        lock.lock()
        demoFile = nil
        lock.unlock()
    }

    func record(to url: URL, muted: Bool) {
        try? FileManager.default.removeItem(at: url)
        nodeQueue.async { [weak self] in
            if let self {
                self.startEngine()
                if muted { self.engine.mainMixerNode.outputVolume = 0 }
                let fmt = self.node.outputFormat(forBus: 0)
                self.lock.lock()
                self.demoFile = try? AVAudioFile(forWriting: url,
                                                 settings: fmt.settings)
                self.demoHost = mach_absolute_time()
                self.demoWritten = 0
                self.lock.unlock()
                Diag.shared.report(.turn, String(
                    format: "[demo] recording %.0f Hz %d ch, engine %@, "
                        + "speaker %@", fmt.sampleRate, fmt.channelCount,
                    self.engine.isRunning ? "running" : "STOPPED",
                    muted ? "muted" : "on"))
                self.node.installTap(onBus: 0, bufferSize: 4096, format: fmt) {
                    [weak self] buffer, when in
                    self?.demoRendered(buffer, at: when)
                }
            }
        }
    }

    private func converted(_ buffer: AVAudioPCMBuffer, to fmt: AVAudioFormat)
        -> AVAudioPCMBuffer? {
        var out: AVAudioPCMBuffer? = buffer
        if buffer.format != fmt {
            lock.lock()
            if demoConverter?.inputFormat != buffer.format {
                demoConverter = AVAudioConverter(from: buffer.format, to: fmt)
            }
            let converter = demoConverter
            lock.unlock()
            let ratio = fmt.sampleRate / buffer.format.sampleRate
            let frames = AVAudioFrameCount(Double(buffer.frameLength) * ratio)
            out = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: frames + 32)
            let feed = Feed(buffer)
            if let converter, let out {
                converter.convert(to: out, error: nil) { _, status in
                    let next = feed.take()
                    status.pointee = next == nil ? .noDataNow : .haveData
                    return next
                }
            }
        }
        return out
    }

    private static func silence(_ seconds: Double, in fmt: AVAudioFormat)
        -> AVAudioPCMBuffer? {
        let frames = AVAudioFrameCount(max(0, seconds) * fmt.sampleRate)
        let buffer = frames > 0
            ? AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: frames) : nil
        if let buffer, let channels = buffer.floatChannelData {
            buffer.frameLength = frames
            for c in 0..<Int(fmt.channelCount) {
                channels[c].update(repeating: 0, count: Int(frames))
            }
        }
        return buffer
    }

    private func demoRendered(_ buffer: AVAudioPCMBuffer,
                              at when: AVAudioTime) {
        lock.lock()
        let file = demoFile
        let began = when.isHostTimeValid
            ? AVAudioTime.seconds(forHostTime: when.hostTime)
                - AVAudioTime.seconds(forHostTime: demoHost)
            : demoWritten
        let gap = began - demoWritten
        let seconds = Double(buffer.frameLength) / buffer.format.sampleRate
        if file != nil { demoWritten = max(demoWritten, began) + seconds }
        lock.unlock()
        if let file {
            let fmt = file.processingFormat
            if gap > 0.02, let quiet = VoicePlayer.silence(gap, in: fmt) {
                try? file.write(from: quiet)
            }
            if let out = converted(buffer, to: fmt) {
                try? file.write(from: out)
            }
        }
    }

    var duplex: Bool {
        lock.lock()
        defer { lock.unlock() }
        return duplexOn
    }

    func beginDuplex(rate: Double,
                     _ onSamples: @escaping @Sendable ([Float]) -> Void)
        async -> String? {
        stop()
        return await withCheckedContinuation { done in
            nodeQueue.async { [self] in
                done.resume(returning: openDuplex(rate: rate, onSamples))
            }
        }
    }

    private func openDuplex(rate: Double,
                            _ onSamples: @escaping @Sendable ([Float]) -> Void)
        -> String? {
        var failure: String? = "no input format"
        node.stop()
        engine.stop()
        AudioSession.beginConversation()
        do {
            try engine.inputNode.setVoiceProcessingEnabled(true)
            let native = engine.inputNode.outputFormat(forBus: 0)
            let mono = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                     sampleRate: native.sampleRate,
                                     channels: 1, interleaved: false)
            let tap = mono.flatMap { from in
                native.sampleRate > 0
                    ? Microphone.Resampler(from: from, rate: rate) : nil
            }
            if let mono, let tap {
                engine.connect(engine.mainMixerNode, to: engine.outputNode,
                               format: mono)
                engine.inputNode.installTap(onBus: 0, bufferSize: 1024,
                                            format: mono) { buffer, _ in
                    let heard = tap.samples(buffer)
                    if !heard.isEmpty { onSamples(heard) }
                }
                engine.prepare()
                try engine.start()
                lock.lock()
                running = true
                duplexOn = true
                duplexSince = Date()
                lock.unlock()
                prime()
                failure = nil
                log(String(format: "duplex on, input %.0f Hz %d ch, %@",
                           native.sampleRate, native.channelCount,
                           AudioSession.describe()))
            }
        } catch {
            failure = error.localizedDescription
        }
        if failure != nil { closeDuplex() }
        return failure
    }

    func endDuplex() {
        stop()
        lock.lock()
        let opened = duplexOn
        duplexOn = false
        lock.unlock()
        if opened { nodeQueue.async { [self] in closeDuplex() } }
    }

    private func closeDuplex() {
        engine.inputNode.removeTap(onBus: 0)
        node.stop()
        engine.stop()
        try? engine.inputNode.setVoiceProcessingEnabled(false)
        engine.connect(engine.mainMixerNode, to: engine.outputNode,
                       format: nil)
        lock.lock()
        running = false
        duplexOn = false
        lock.unlock()
        AudioSession.endConversation()
        log("duplex off | \(counts())")
    }

    func stop() {
        lock.lock()
        unsynthesized.removeAll()
        epoch += 1
        buffered = 0
        isPaused = false
        bufferedTags.removeAll()
        pending.removeAll()
        lock.unlock()
        nodeQueue.async { [weak self] in
            self?.node.stop()
            self?.node.reset()
        }
        log("stop | \(counts())")
        notify()
        notifySpeaking()
    }

    func pause() {
        lock.lock()
        isPaused = true
        lock.unlock()
        nodeQueue.async { [weak self] in self?.node.pause() }
        log("pause | \(counts())")
    }

    func resume() {
        lock.lock()
        isPaused = false
        lock.unlock()
        nodeQueue.async { [weak self] in
            if let self {
                self.startEngine()
                if self.engine.isRunning { self.node.play() }
            }
        }
        log("resume | \(counts())")
    }

    private func pump() {
        lock.lock()
        let room = synthesizing + buffered < VoicePlayer.readAhead
        let next = (room && !unsynthesized.isEmpty)
            ? unsynthesized.removeFirst() : nil
        if next != nil { synthesizing += 1 }
        let mark = epoch
        lock.unlock()
        if let next {
            notify()
            synthQueue.async { [weak self] in
                self?.render(next, mark: mark)
            }
        }
    }

    private func spoken(_ entry: Entry, mark: Int) -> [Float] {
        synth?(entry.text, entry.voice, entry.speed) ?? ready()?.synthesize(
            entry.text, voice: Speech.voice(named: entry.voice),
            speed: entry.speed, language: Flags.value("tts-lang") ?? "na",
            abandon: { [weak self] in self?.superseded(mark) ?? true }) ?? []
    }

    private func render(_ entry: Entry, mark: Int) {
        let t0 = Date()
        let whole = spoken(entry, mark: mark)
        let pcm = Speech.trimmed(whole)
        let buffer = filled(pcm)
        lock.lock()
        synthesizing -= 1
        let stale = mark != epoch
        let live = !stale && buffer != nil
        if live { buffered += 1; bufferedTags.append(entry.tag) }
        let paused = isPaused
        lock.unlock()
        log(String(format: "render %d chars -> %d samples of %d in %.2fs, "
                   + "%@, %@ | %@", entry.text.count, pcm.count, whole.count,
                   Date().timeIntervalSince(t0), stale ? "STALE" : "live",
                   VoicePlayer.memory(), counts()))
        if let buffer, live {
            nodeQueue.sync { play(buffer, mark: mark, paused: paused) }
        }
        notify()
        if live { notifySpeaking() }
        pump()
    }

    private func superseded(_ mark: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return mark != epoch
    }

    private func filled(_ pcm: [Float]) -> AVAudioPCMBuffer? {
        let frames = AVAudioFrameCount(pcm.count)
        let buffer = pcm.isEmpty ? nil
            : AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)
        if let buffer, let channel = buffer.floatChannelData {
            buffer.frameLength = frames
            pcm.withUnsafeBufferPointer { src in
                channel[0].update(from: src.baseAddress!, count: pcm.count)
            }
        }
        return buffer
    }

    private func play(_ buffer: AVAudioPCMBuffer, mark: Int, paused: Bool) {
        startEngine()
        if !superseded(mark), engine.isRunning {
            scheduleKept(buffer, mark: mark)
            if !paused { node.play() }
        } else if !engine.isRunning {
            silenced()
        }
    }

    private func silenced() {
        lock.lock()
        pending.removeAll()
        buffered = 0
        bufferedTags.removeAll()
        lock.unlock()
        notify()
        notifySpeaking()
    }

    private func finished(serial: Int, mark: Int) {
        lock.lock()
        let played = pending.firstIndex { item in item.serial == serial }
        if let played {
            pending.remove(at: played)
            if mark == epoch && buffered > 0 { buffered -= 1 }
            if mark == epoch && !bufferedTags.isEmpty {
                bufferedTags.removeFirst()
            }
        }
        lock.unlock()
        notify()
        notifySpeaking()
        pump()
    }

    private func startEngine() {
        lock.lock()
        let already = running && engine.isRunning
        running = true
        lock.unlock()
        if !already {
            AudioSession.beginPlayback()
            if (try? engine.start()) != nil {
                prime()
            } else {
                lock.lock()
                running = false
                lock.unlock()
                log("engine did not start | \(counts())")
            }
        }
    }

    private func prime() {
        let frames = AVAudioFrameCount(Double(Speech.sampleRate)
                                       * VoicePlayer.primerSeconds)
        let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                      frameCapacity: frames)
        lock.lock()
        let paused = isPaused
        lock.unlock()
        if let buffer, let channel = buffer.floatChannelData {
            buffer.frameLength = frames
            channel[0].update(repeating: 0, count: Int(frames))
            node.scheduleBuffer(buffer, completionHandler: nil)
            if !paused { node.play() }
        }
    }

    func idle() {
        lock.lock()
        let quiet = synthesizing == 0 && buffered == 0
            && unsynthesized.isEmpty && !holding && !duplexOn
        let wasRunning = running
        if quiet { running = false }
        lock.unlock()
        if quiet && wasRunning {
            nodeQueue.async { [weak self] in
                self?.engine.pause()
                AudioSession.endPlayback()
            }
        }
    }

    private func notify() {
        onActivity?(isActive)
    }

    private func notifySpeaking() {
        lock.lock()
        let audible = bufferedTags.first
        lock.unlock()
        onSpeaking?(audible)
    }

}

private final class Feed: @unchecked Sendable {

    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }

    func take() -> AVAudioPCMBuffer? {
        let out = buffer
        buffer = nil
        return out
    }

}
