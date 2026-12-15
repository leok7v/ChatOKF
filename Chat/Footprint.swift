import Foundation
import LLM

public enum Footprint {

    public struct Sample {
        public let footprint: UInt64
        public let resident: UInt64
        public let dirty: UInt64
        public let fileBacked: UInt64
        public let peak: UInt64
        public let headroomToJetsam: UInt64?
        public let systemWired: UInt64
        public let systemFree: UInt64
    }

    public static func sample() -> Sample? {
        Machine.task().map { info in
            let vm = Machine.pages()
            return Sample(
                footprint: UInt64(info.phys_footprint),
                resident: UInt64(info.resident_size),
                dirty: UInt64(info.internal) + UInt64(info.compressed),
                fileBacked: UInt64(info.external),
                peak: UInt64(info.ledger_phys_footprint_peak),
                headroomToJetsam: Footprint.availableBytes(),
                systemWired: vm.wired, systemFree: vm.free)
        }
    }

    private static let stepMB: UInt64 = 8 * 1_048_576
    private static let tickMS = 250
    // These three are touched ONLY from `queue`, which is what makes the
    // unchecked annotations true rather than a silencer.
    nonisolated(unsafe) private static var last: UInt64 = 0
    nonisolated(unsafe) private static var lastWired: UInt64 = 0

    private static func moved(_ now: UInt64, _ then: UInt64) -> Bool {
        (now > then ? now - then : then - now) >= stepMB
    }

    private static let queue =
        DispatchQueue(label: "io.github.leok7v.ChatOKF.footprint")

    nonisolated(unsafe) private static var timer: DispatchSourceTimer?

    private static func describeDevice() {
        let m = ProcessInfo.processInfo
        let bytes = Machine.memory
        let tier = Machine.gigabytes(of: bytes)
        let gib = (Double(bytes) / 1_073_741_824 * 100).rounded(.down) / 100
        Diag.shared.report(.load, String(
            format: "[mem] device: %.2f GiB physical (tier %d GB), "
                + "%d cores, %@ %@",
            gib, tier, m.processorCount,
            m.operatingSystemVersionString, hardwareID()))
        Diag.shared.report(.load, "[mem] offers "
            + Models.all.joined(separator: ", ")
            + (debugBuild ? " (debug)" : ""))
    }

    public static var watching: Bool { DiagGate.memory.on }

    public static func watch() {
        queue.async {
            if timer == nil {
                describeDevice()
                let t = DispatchSource.makeTimerSource(queue: queue)
                t.schedule(deadline: .now() + .milliseconds(tickMS),
                           repeating: .milliseconds(tickMS))
                t.setEventHandler {
                    if watching, let s = sample(),
                       moved(s.footprint, last)
                           || moved(s.systemWired, lastWired) {
                        last = s.footprint
                        lastWired = s.systemWired
                        report(.memory, "watch")
                    }
                }
                timer = t
                t.resume()
            }
        }
    }

    nonisolated(unsafe) private static var pressure:
        DispatchSourceMemoryPressure?

    public static func watchPressure() {
        queue.async {
            if pressure == nil {
                let source = DispatchSource.makeMemoryPressureSource(
                    eventMask: [.warning, .critical], queue: queue)
                source.setEventHandler {
                    report(.pressure, "PRESSURE " + level(source.data))
                }
                pressure = source
                source.resume()
            }
        }
    }

    private static func level(_ raw: UInt) -> String {
        let event = DispatchSource.MemoryPressureEvent(rawValue: raw)
        var out = "normal"
        if event.contains(.critical) {
            out = "CRITICAL"
        } else if event.contains(.warning) {
            out = "warning"
        }
        return out
    }

    public static func thermal() -> String {
        let out: String
        switch ProcessInfo.processInfo.thermalState {
            case .nominal: out = "nominal"
            case .fair: out = "fair"
            case .serious: out = "SERIOUS"
            case .critical: out = "CRITICAL"
            @unknown default: out = "unknown"
        }
        return ProcessInfo.processInfo.isLowPowerModeEnabled
            ? out + "+lowpower" : out
    }

    public static func report(_ gate: DiagGate, _ tag: String,
                       file: String = #fileID, line: Int = #line) {
        if gate.on, let s = sample() {
            func mb(_ v: UInt64) -> String {
                String(format: "%.0f MB", Double(v) / 1_048_576)
            }
            let head = s.headroomToJetsam.map { v in mb(v) } ?? "n/a"
            Diag.shared.report(gate,
                "[mem] \(tag): footprint \(mb(s.footprint)) "
                + "(peak \(mb(s.peak)), headroom \(head)) | "
                + "resident \(mb(s.resident)) = dirty \(mb(s.dirty)) "
                + "+ file-backed \(mb(s.fileBacked)) | SYSTEM wired "
                + "\(mb(s.systemWired)) free \(mb(s.systemFree)) | "
                + "thermal \(Footprint.thermal())",
                file: file, line: line)
        }
    }
}

extension Footprint {

    static func headroom(_ raw: Int) -> UInt64? {
        raw > 0 ? UInt64(raw) : nil
    }

    static func availableBytes() -> UInt64? {
        Footprint.headroom(Machine.left)
    }

    static func hardwareID() -> String {
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var buf = [UInt8](repeating: 0, count: max(size, 1))
        sysctlbyname("hw.machine", &buf, &size, nil, 0)
        let bytes = buf.prefix(while: { b in b != 0 })
        return String(decoding: bytes, as: UTF8.self)
    }

}
