// The tap allocates on the real-time thread (one array per block), a known
// compromise with 4096 frames of slack. Never a model, GPU or await here.
@preconcurrency import AVFoundation
import Foundation

public final class Microphone: @unchecked Sendable {
    package enum Failure: Error, CustomStringConvertible {
        case denied
        case unavailable(String)

        package var description: String {
            let out: String
            switch self {
            case .denied:
                out = "Microphone access was refused."
            case .unavailable(let why):
                out = "The microphone is unavailable: \(why)"
            }
            return out
        }
    }

    private let engine = AVAudioEngine()
    private let rate: Double
    private let lock = NSLock()
    private var running = false
    private var feed: (@Sendable ([Float]) -> Void)?
    private var watch: Watch?
    private let queue = DispatchQueue(label: "chatokf.mic", qos: .default)

    public var onLost: (@Sendable (String) -> Void)?

    public init(rate: Double) { self.rate = rate }

    public final class Watch: @unchecked Sendable {
        private let token: NSObjectProtocol

        public init(_ engine: AVAudioEngine,
                    _ changed: @escaping @Sendable () -> Void) {
            token = NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: engine,
                queue: nil) { _ in changed() }
        }

        deinit { NotificationCenter.default.removeObserver(token) }
    }

    // Ask once, up front: a tap installed before the answer arrives records
    // silence on iOS and throws on macOS.
    public static func permission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    public func start(_ onSamples: @escaping @Sendable ([Float]) -> Void)
        throws {
        lock.lock()
        defer { lock.unlock() }
        if !running {
            try open(onSamples)
            feed = onSamples
            running = true
            watch = Watch(engine) { [weak self] in self?.reconfigured() }
        }
    }

    private func open(_ onSamples: @escaping @Sendable ([Float]) -> Void)
        throws {
        let input = engine.inputNode
        let native = input.outputFormat(forBus: 0)
        let made = native.sampleRate > 0
            ? Resampler(from: native, rate: rate) : nil
        if made == nil {
            throw Failure.unavailable("no input format")
        }
        input.installTap(onBus: 0, bufferSize: 4096, format: native) {
            buffer, _ in
            let heard = made?.samples(buffer) ?? []
            if !heard.isEmpty { onSamples(heard) }
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw Failure.unavailable(error.localizedDescription)
        }
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        if running {
            watch = nil
            feed = nil
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            running = false
        }
    }

    private func reconfigured() {
        queue.async { [weak self] in
            if let failure = self?.reopened() { self?.onLost?(failure) }
        }
    }

    private func reopened() -> String? {
        lock.lock()
        defer { lock.unlock() }
        var failure: String? = nil
        if running, let feed, !engine.isRunning {
            engine.inputNode.removeTap(onBus: 0)
            do {
                try open(feed)
            } catch {
                running = false
                watch = nil
                self.feed = nil
                failure = String(describing: error)
            }
        }
        return failure
    }

    public static func keep(_ utterances: [[Float]], rate: Double,
                            to url: URL) {
        try? FileManager.default.removeItem(at: url)
        if let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: rate, channels: 1,
                                   interleaved: false),
           let file = try? AVAudioFile(forWriting: url,
                                       settings: fmt.settings) {
            for samples in utterances {
                let n = AVAudioFrameCount(samples.count)
                if let buf = AVAudioPCMBuffer(pcmFormat: fmt,
                                              frameCapacity: n),
                   let ch = buf.floatChannelData {
                    samples.withUnsafeBufferPointer { src in
                        ch[0].update(from: src.baseAddress!,
                                     count: samples.count)
                    }
                    buf.frameLength = n
                    try? file.write(from: buf)
                }
            }
        }
    }

    public final class Resampler: @unchecked Sendable {
        private let converter: AVAudioConverter
        private let want: AVAudioFormat

        public init?(from native: AVAudioFormat, rate: Double) {
            let made = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                     sampleRate: rate, channels: 1,
                                     interleaved: false)
            let built = made.flatMap { to in
                AVAudioConverter(from: native, to: to)
            }
            if let made, let built {
                want = made
                converter = built
            } else {
                return nil
            }
        }

        private final class OneShot: @unchecked Sendable {
            private var buffer: AVAudioPCMBuffer?
            init(_ b: AVAudioPCMBuffer) { buffer = b }
            func next(
                _ status: UnsafeMutablePointer<AVAudioConverterInputStatus>
            ) -> AVAudioPCMBuffer? {
                let out = buffer
                status.pointee = out == nil ? .noDataNow : .haveData
                buffer = nil
                return out
            }
        }

        public func samples(_ buffer: AVAudioPCMBuffer) -> [Float] {
            var out: [Float] = []
            let ratio = want.sampleRate / buffer.format.sampleRate
            let cap = AVAudioFrameCount(Double(buffer.frameLength) * ratio)
                + 1024
            if let dst = AVAudioPCMBuffer(pcmFormat: want,
                                          frameCapacity: cap) {
                let source = OneShot(buffer)
                var err: NSError?
                converter.convert(to: dst, error: &err) { _, status in
                    source.next(status)
                }
                if err == nil, let ch = dst.floatChannelData {
                    out = Array(UnsafeBufferPointer(
                        start: ch[0], count: Int(dst.frameLength)))
                }
            }
            return SoundTape.shared.block(out.count) ?? out
        }
    }
}
