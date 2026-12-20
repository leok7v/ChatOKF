import Foundation
import LLM

@MainActor @Observable final class ModelFetch {

    struct Failure: Equatable {
        let text: String
        let back: String?
    }

    enum Phase: Equatable {
        case none(Failure?)
        case asked(String, Failure?)
        case running(back: String?)
        case stopping(String)
    }

    private(set) var phase = Phase.none(nil) {
        didSet { onPhase() }
    }
    private(set) var bytes: Downloads.Item?
    @ObservationIgnored var onPhase: () -> Void = {}
    @ObservationIgnored private var planned: Int64 = 0
    @ObservationIgnored private var began = Date()
    @ObservationIgnored private var parked = false

    var asked: String? {
        let out: String?
        switch phase {
        case .asked(let name, _), .stopping(let name): out = name
        case .none, .running: out = nil
        }
        return out
    }

    var running: Bool {
        let out: Bool
        switch phase {
        case .running, .stopping: out = true
        case .none, .asked: out = false
        }
        return out
    }

    var failure: Failure? {
        let out: Failure?
        switch phase {
        case .none(let failure), .asked(_, let failure): out = failure
        case .running, .stopping: out = nil
        }
        return out
    }

    var back: String? {
        let out: String?
        switch phase {
        case .running(let back): out = back
        case .none, .asked, .stopping: out = nil
        }
        return out
    }

    func ask(_ name: String) {
        switch phase {
        case .none(let failure), .asked(_, let failure):
            phase = .asked(name, failure)
        case .running, .stopping:
            phase = .stopping(name)
        }
    }

    func withdraw() {
        switch phase {
        case .asked(_, let failure): phase = .none(failure)
        case .stopping: phase = .running(back: nil)
        case .none, .running: break
        }
    }

    func begin(planned: Int64, back: String?) {
        self.planned = planned
        parked = false
        phase = .running(back: back)
        restart()
    }

    func restart() {
        began = Date()
        bytes = nil
    }

    func end(_ failed: Failure? = nil) {
        switch phase {
        case .none(let failure): phase = .none(failed ?? failure)
        case .asked(let name, let failure):
            phase = .asked(name, failed ?? failure)
        case .running: phase = .none(failed)
        case .stopping(let name): phase = .asked(name, failed)
        }
    }

    func forgive() {
        switch phase {
        case .none: phase = .none(nil)
        case .asked(let name, _): phase = .asked(name, nil)
        case .running, .stopping: break
        }
    }

    func observe(done: Int64, total: Int64) {
        var next = bytes ?? Downloads.Item(total: 0, base: done, began: began)
        next.done = done
        next.total = max(planned, total)
        bytes = next.total > 0 ? next : nil
    }

    func sceneChanged(active: Bool) {
        if running, !active {
            parked = true
        } else if running, parked {
            parked = false
            began = Date()
            bytes = bytes.map { item in item.restarted(began) }
        }
    }

    var timeLeft: String? {
        bytes?.secondsLeft.map { seconds in ModelFetch.left(seconds) }
    }

    static func left(_ seconds: Double) -> String {
        let s = max(1, Int(seconds.rounded()))
        let m = Int((Double(s) / 60).rounded())
        return s < 60 ? Words.say("ETA: ~%lld seconds", s)
            : m == 1 ? Words.say("ETA: ~1 minute")
            : Words.say("ETA: ~%lld minutes", m)
    }

    static func planned(_ name: String) -> Int64 {
        ModelCatalog.source(name)?.bytes ?? 0
    }

    static func sizeText(_ name: String) -> String {
        ByteCountFormatter.string(fromByteCount: planned(name),
                                  countStyle: .file)
    }

    static func page(_ name: String) -> URL? {
        ModelCatalog.source(name).flatMap { src in
            URL(string: "https://huggingface.co/" + src.repo)
        }
    }

}
