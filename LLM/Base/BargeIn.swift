import Accelerate
import Foundation

public final class BargeIn: @unchecked Sendable {
    private let lock = NSLock()

    public static let overResidue: Float = 4
    public static let holdSeconds = 0.300
    public static let historySeconds = 2.0
    public static let percentile = 0.95
    public static let hop = 0.020
    public static let keptSeconds = 1.0
    private static let warmFrames = 25

    private let rate: Double
    private let hopSize: Int
    private let settle: Int
    private var pending: [Float] = []
    private var history: [Float] = []
    private var kept: [Float] = []
    private var played = 0
    private var over = 0
    private var fired = false

    public init(rate: Double, settleSeconds: Double) {
        self.rate = rate
        self.hopSize = max(Int(rate * BargeIn.hop), 1)
        self.settle = Int(settleSeconds / BargeIn.hop)
    }

    public func push(_ block: [Float]) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        kept.append(contentsOf: block)
        let cap = Int(rate * BargeIn.keptSeconds)
        if kept.count > cap { kept.removeFirst(kept.count - cap) }
        pending.append(contentsOf: block)
        var now = false
        while pending.count >= hopSize {
            let frame = Array(pending[0 ..< hopSize])
            pending.removeFirst(hopSize)
            now = step(frame) || now
        }
        return now
    }

    public func take() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let out = kept
        kept = []
        return out
    }

    public var bar: Float {
        lock.lock()
        defer { lock.unlock() }
        return threshold()
    }

    public func rearm() {
        lock.lock()
        fired = false
        over = 0
        lock.unlock()
    }

    private func step(_ frame: [Float]) -> Bool {
        let e = BargeIn.energy(frame)
        let bar = threshold()
        let loud = e > bar
        played += 1
        over = loud ? over + 1 : 0
        if !loud || played <= settle {
            history.append(e)
            let cap = Int(BargeIn.historySeconds / BargeIn.hop)
            if history.count > cap { history.removeFirst(history.count - cap) }
        }
        let hold = Int(BargeIn.holdSeconds / BargeIn.hop)
        let now = !fired && played > settle && over >= hold
        fired = fired || now
        return now
    }

    private func threshold() -> Float {
        var out = Float.greatestFiniteMagnitude
        if history.count >= BargeIn.warmFrames {
            let ranked = history.sorted()
            let at = min(Int(Double(ranked.count) * BargeIn.percentile),
                         ranked.count - 1)
            out = ranked[at] * BargeIn.overResidue
        }
        return out
    }

    static func energy(_ frame: [Float]) -> Float {
        var lifted = frame
        for i in stride(from: frame.count - 1, to: 0, by: -1) {
            lifted[i] = frame[i] - 0.97 * frame[i - 1]
        }
        var rms: Float = 0
        vDSP_rmsqv(lifted, 1, &rms, vDSP_Length(lifted.count))
        return rms
    }
}

public final class VoiceEar: @unchecked Sendable {
    private let lock = NSLock()
    private let rate: Double
    private let ceiling: Double
    private let firstSettle: Double
    private let laterSettle: Double
    private var gate: SpeechGate?
    private var barge: BargeIn?
    private var settled = false
    private var opening: Int
    private var recent: [Float] = []
    private var openFor = 0
    private var dropped: [String] = []
    private var droppedClips: [[Float]] = []
    private static let clipsKept = 4
    private var checkedAt = 0

    public static let openingSeconds = 1.0
    public static let quietestTurn: Float = -55
    private static let activeSpan: Float = 25
    private static let periodic: Float = 0.5
    private static let voicedFrames = 100
    private static let steadySpan: Float = 6
    private static let noiseAfter = 3.0
    private static let sustainedSpan: Float = 28
    public static let doubtBelow: Float = -0.4
    public static let doubtWithin = 2.0
    public static let briefUnder = 1.0
    public static let sparseWords = 0.6
    private static let quietSeconds = 0.3

    public init(rate: Double, maxSeconds: Double, settleSeconds: Double,
                laterSeconds: Double = 0.3) {
        self.rate = rate
        self.ceiling = maxSeconds
        self.firstSettle = settleSeconds
        self.laterSettle = laterSeconds
        self.opening = Int(rate * VoiceEar.openingSeconds)
        gate = SpeechGate(rate: rate, maxSeconds: maxSeconds)
    }

    public func reads(_ on: Bool) {
        lock.lock()
        gate = on ? nil : primed(barge?.take() ?? recent)
        barge = nil
        lock.unlock()
    }

    public func voiceStarted() {
        lock.lock()
        if gate == nil {
            barge = BargeIn(rate: rate, settleSeconds: settled
                ? laterSettle : firstSettle)
            settled = true
        }
        lock.unlock()
    }

    public func voiceStopped() {
        lock.lock()
        barge = nil
        lock.unlock()
    }

    public func declined() {
        lock.lock()
        gate = nil
        barge = BargeIn(rate: rate, settleSeconds: laterSettle)
        lock.unlock()
    }

    public func push(_ block: [Float])
        -> (said: [SpeechGate.Utterance], barged: Bool) {
        lock.lock()
        defer { lock.unlock() }
        var out: (said: [SpeechGate.Utterance], barged: Bool) = ([], false)
        let skipped = min(opening, block.count)
        opening -= skipped
        if skipped == 0, let watching = barge {
            if watching.push(block) {
                out = stopped(watching)
            }
        } else if skipped == 0, let gate {
            let said = gate.push(block)
            out.said = said.filter { u in VoiceEar.spoken(u.samples, rate) }
            if out.said.count < said.count {
                note(said)
                self.gate = primed(recent)
            }
        }
        recent.append(contentsOf: block)
        let cap = Int(rate * BargeIn.keptSeconds)
        if recent.count > cap { recent.removeFirst(recent.count - cap) }
        relearn(block.count)
        return out
    }

    private func relearn(_ count: Int) {
        let second = Int(rate)
        openFor = gate?.hearing == true ? openFor + count : 0
        checkedAt = openFor == 0 ? 0 : checkedAt
        if openFor >= Int(rate * VoiceEar.noiseAfter)
            && openFor - checkedAt >= second {
            checkedAt = openFor
            if VoiceEar.steady(recent, rate) {
                gate = primed(recent)
                openFor = 0
                checkedAt = 0
            }
        }
    }

    private func stopped(_ watching: BargeIn)
        -> (said: [SpeechGate.Utterance], barged: Bool) {
        var out: (said: [SpeechGate.Utterance], barged: Bool) = ([], false)
        let heard = watching.take()
        let trigger = Array(heard.suffix(Int(rate * BargeIn.holdSeconds)))
        if VoiceEar.spoken(trigger, rate) {
            let fresh = primed([])
            out.said = fresh.push(heard).filter { u in
                VoiceEar.spoken(u.samples, rate)
            }
            out.barged = true
            gate = fresh
            barge = nil
        } else {
            watching.rearm()
        }
        return out
    }

    public func finish() -> [SpeechGate.Utterance] {
        lock.lock()
        defer { lock.unlock() }
        return (gate?.finish() ?? []).filter { u in
            VoiceEar.spoken(u.samples, rate)
        }
    }

    static func spoken(_ samples: [Float], _ rate: Double) -> Bool {
        activeLevel(samples, rate) >= VoiceEar.quietestTurn
            && sustained(samples, rate)
    }

    static func levels(_ samples: [Float], _ rate: Double) -> [Float] {
        let hop = max(Int(rate * BargeIn.hop), 1)
        var out: [Float] = []
        var at = 0
        while at + hop <= samples.count {
            var rms: Float = 0
            samples.withUnsafeBufferPointer { p in
                vDSP_rmsqv(p.baseAddress! + at, 1, &rms, vDSP_Length(hop))
            }
            out.append(20 * log10(max(rms, 1e-10)))
            at += hop
        }
        return out
    }

    static func sustained(_ samples: [Float], _ rate: Double) -> Bool {
        let ranked = levels(samples, rate).sorted()
        return !ranked.isEmpty && ranked[ranked.count - 1]
            - ranked[ranked.count / 2] < VoiceEar.sustainedSpan
    }

    public static func doubt(_ heard: String, score: Float?,
                             seconds: Double) -> String? {
        let words = heard.split { c in c.isWhitespace }.count
        let out: String?
        if let score, score < doubtBelow, seconds < briefUnder {
            out = "brief"
        } else if let score, score < doubtBelow, seconds < doubtWithin {
            out = "score"
        } else if seconds >= doubtWithin,
                  Double(words) < seconds * sparseWords {
            out = "sparse"
        } else {
            out = nil
        }
        return out
    }

    static func steady(_ samples: [Float], _ rate: Double) -> Bool {
        let ranked = levels(samples, rate).sorted()
        let low = ranked.isEmpty ? 0 : ranked[ranked.count / 10]
        let high = ranked.isEmpty ? 0 : ranked[ranked.count * 9 / 10]
        return !ranked.isEmpty && high - low < VoiceEar.steadySpan
    }

    static func voiced(_ samples: [Float], _ rate: Double) -> Float {
        let hop = max(Int(rate * 0.020), 1)
        let window = hop * 2
        let shortest = max(Int(rate / 400), 1)
        let longest = min(Int(rate / 80), window - hop)
        let starts = Array(stride(from: 0, to: max(0, samples.count - window),
                                  by: hop))
        let energies = starts.map { at in VoiceEar.power(samples, at, window) }
        let ranked = energies.sorted()
        let bar = ranked.isEmpty ? 0 : ranked[ranked.count / 3]
        let loud = zip(starts, energies).filter { pair in pair.1 >= bar }
            .map { pair in pair.0 }
        let step = max(1, (loud.count + VoiceEar.voicedFrames - 1)
                          / VoiceEar.voicedFrames)
        let picked = stride(from: 0, to: loud.count, by: step).map { i in
            loud[i]
        }
        let periodic = picked.filter { at in
            VoiceEar.period(samples, at, window, shortest, longest)
                >= VoiceEar.periodic
        }
        return picked.isEmpty ? 0
            : Float(periodic.count) / Float(picked.count)
    }

    private static func power(_ x: [Float], _ at: Int, _ n: Int) -> Float {
        var out: Float = 0
        x.withUnsafeBufferPointer { p in
            vDSP_svesq(p.baseAddress! + at, 1, &out, vDSP_Length(n))
        }
        return out
    }

    private static func period(_ x: [Float], _ at: Int, _ n: Int,
                               _ shortest: Int, _ longest: Int) -> Float {
        var best: Float = 0
        var frame = Array(x[at ..< at + n])
        var mean: Float = 0
        vDSP_meanv(frame, 1, &mean, vDSP_Length(n))
        var shift = -mean
        vDSP_vsadd(frame, 1, &shift, &frame, 1, vDSP_Length(n))
        frame.withUnsafeBufferPointer { p in
            let base = p.baseAddress!
            var squares = [Float](repeating: 0, count: n + 1)
            for i in 0 ..< n {
                squares[i + 1] = squares[i] + base[i] * base[i]
            }
            for lag in shortest ... max(shortest, longest) {
                var dot: Float = 0
                vDSP_dotpr(base, 1, base + lag, 1, &dot,
                           vDSP_Length(n - lag))
                let head = squares[n - lag]
                let tail = squares[n] - squares[lag]
                let norm = (head * tail).squareRoot()
                if norm > 0 { best = max(best, dot / norm) }
            }
        }
        return best
    }

    static func activeLevel(_ samples: [Float], _ rate: Double) -> Float {
        let levels = levels(samples, rate)
        let top = levels.max() ?? -200
        let live = levels.filter { db in db >= top - VoiceEar.activeSpan }
        let power = live.reduce(Float(0)) { sum, db in
            sum + powf(10, db / 10)
        }
        return live.isEmpty ? -200 : 10 * log10(power / Float(live.count))
    }

    public var hearing: Bool {
        lock.lock()
        defer { lock.unlock() }
        return gate?.hearing ?? false
    }

    public var level: Float {
        lock.lock()
        defer { lock.unlock() }
        return gate?.level ?? 0
    }

    public var state: String {
        lock.lock()
        defer { lock.unlock() }
        let route = barge != nil ? "barge" : (gate != nil ? "gate" : "none")
        let gone = dropped.joined(separator: " ")
        dropped = []
        return String(format: "%@ bar %.6f hearing %@ residue bar %.6f",
                      route, gate?.speechThreshold ?? 0,
                      gate?.hearing == true ? "yes" : "no",
                      barge?.bar ?? 0)
            + (gone.isEmpty ? "" : " dropped " + gone)
    }

    private func note(_ said: [SpeechGate.Utterance]) {
        for u in said
        where DiagGate.voice.on && !VoiceEar.spoken(u.samples, rate) {
            dropped.append(String(
                format: "%.1fs/%.0fdB/%.2fv", u.seconds,
                VoiceEar.activeLevel(u.samples, rate),
                VoiceEar.voiced(u.samples, rate)))
            droppedClips = Array((droppedClips + [u.samples])
                .suffix(VoiceEar.clipsKept))
        }
    }

    public func takeDropped() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        let out = droppedClips
        droppedClips = []
        return out
    }

    public var watching: Bool {
        lock.lock()
        defer { lock.unlock() }
        return barge != nil
    }

    private func primed(_ heard: [Float]) -> SpeechGate {
        let fresh = SpeechGate(rate: rate, maxSeconds: ceiling)
        _ = fresh.push(VoiceEar.quietest(heard, rate))
        return fresh
    }

    static func quietest(_ x: [Float], _ rate: Double) -> [Float] {
        let n = Int(rate * VoiceEar.quietSeconds)
        let hop = max(Int(rate * 0.020), 1)
        let starts = Array(stride(from: 0, through: max(0, x.count - n),
                                  by: hop))
        let best = x.count <= n ? 0 : starts.min { a, b in
            VoiceEar.power(x, a, n) < VoiceEar.power(x, b, n)
        } ?? 0
        return Array(x[best ..< min(x.count, best + n)])
    }
}
