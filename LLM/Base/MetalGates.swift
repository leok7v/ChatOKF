import Foundation
import Metal

final class MetalStopSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var raised = false
    func raise() { lock.lock(); raised = true; lock.unlock() }
    func clear() { lock.lock(); raised = false; lock.unlock() }
    var raisedNow: Bool {
        lock.lock()
        defer { lock.unlock() }
        return raised
    }
}

public final class BackgroundGate: @unchecked Sendable {
    public static let shared = BackgroundGate()
    private let lock = NSLock()
    private var backgrounded = false

    public func setBackgrounded(_ v: Bool) {
        lock.lock(); backgrounded = v; lock.unlock()
    }

    private var isBackgrounded: Bool {
        lock.lock(); defer { lock.unlock() }; return backgrounded
    }

    public var parked: Bool { isBackgrounded }

    // Parks the calling thread while backgrounded so no GPU submit fires there;
    // returns at once in the foreground, and always on macOS.
    func waitForForeground() {
        while isBackgrounded { Thread.sleep(forTimeInterval: 1) }
    }
}

public struct GPUFault: Error, CustomStringConvertible {
    public let description: String
}

struct SplitMix {
    private var state: UInt64

    init(_ seed: UInt64) { state = seed }

    mutating func next() -> Double {
        state = state &+ 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z = z ^ (z >> 31)
        return Double(z >> 11) * 0x1p-53
    }
}

public final class GPUGate: @unchecked Sendable {
    public static let shared = GPUGate()
    public static let retries = 3
    static let criticalWait = 30.0
    static let defaultSeed: UInt64 = 0
    private let lock = NSLock()
    private var dice = SplitMix(Flags.uint64("seed") ?? GPUGate.defaultSeed)
    private var faultRate = Flags.double("gpu-fault-rate") ?? 0
    private var forced = GPUGate.parse(Flags.value("thermal") ?? "")

    static func parse(_ text: String) -> ProcessInfo.ThermalState? {
        var out: ProcessInfo.ThermalState? = nil
        switch text {
        case "nominal": out = .nominal
        case "fair": out = .fair
        case "serious": out = .serious
        case "critical": out = .critical
        default: out = nil
        }
        return out
    }

    static func label(_ state: ProcessInfo.ThermalState) -> String {
        let out: String
        switch state {
        case .nominal: out = "nominal"
        case .fair: out = "fair"
        case .serious: out = "serious"
        case .critical: out = "critical"
        @unknown default: out = "unknown"
        }
        return out
    }

    public var thermal: ProcessInfo.ThermalState {
        lock.lock()
        defer { lock.unlock() }
        return forced ?? ProcessInfo.processInfo.thermalState
    }

    public var hot: Bool {
        let state = thermal
        return state == .serious || state == .critical
    }

    public func simulate(thermal: ProcessInfo.ThermalState?, faultRate: Double,
                         seed: UInt64 = 1) {
        lock.lock()
        forced = thermal
        self.faultRate = faultRate
        dice = SplitMix(seed)
        lock.unlock()
    }

    public func chunkCap(_ wanted: Int) -> Int {
        let out: Int
        switch thermal {
        case .critical: out = min(wanted, 32)
        case .serious: out = min(wanted, 128)
        default: out = wanted
        }
        return out
    }

    func pace() {
        BackgroundGate.shared.waitForForeground()
        var waited = 0.0
        while thermal == .critical && waited < GPUGate.criticalWait {
            Thread.sleep(forTimeInterval: 0.25)
            waited += 0.25
        }
        if hot && Thermal.hotPause > 0 {
            Thread.sleep(forTimeInterval: Thermal.hotPause)
        }
    }

    func verdict(_ buffers: [MTLCommandBuffer], _ tag: String) -> Bool {
        lock.lock()
        let staged = faultRate > 0 && dice.next() < faultRate
        lock.unlock()
        let fault = buffers.compactMap { cb in cb.error }.first
        let ok = fault == nil && !staged
        if !ok {
            Diag.shared.report("[gpu] \(tag) failed, thermal "
                + GPUGate.label(thermal) + ": "
                + (fault.map { err in "\(err)" } ?? "staged fault"))
        }
        return ok
    }

    func submit(_ cb: MTLCommandBuffer, _ tag: String) -> Bool {
        pace()
        cb.commit()
        cb.waitUntilCompleted()
        return verdict([cb], tag)
    }

    func submit(_ cb: MTLCommandBuffer, _ tag: String, _ ctx: MetalContext,
                touching pools: [Int: MetalKVPool], timing: Bool) -> Bool {
        let t0 = Date()
        let ok = submit(cb, tag)
        ctx.clock.add(cb)
        for (_, pool) in pools { pool.touch() }
        if timing {
            let wall = Date().timeIntervalSince(t0) * 1000
            let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1000
            FileHandle.standardError.write(Data(
                "\(tag) gpu=\(Int(gpu))ms wall=\(Int(wall))ms\n".utf8))
        }
        return ok
    }

    func settled(_ buffers: [MTLCommandBuffer], _ tag: String,
                 _ ctx: MetalContext,
                 touching pools: [Int: MetalKVPool]) -> Bool {
        buffers.last?.waitUntilCompleted()
        for cb in buffers { ctx.clock.add(cb) }
        for (_, pool) in pools { pool.touch() }
        return verdict(buffers, tag)
    }

    func backoff(_ attempt: Int) {
        Thread.sleep(forTimeInterval: 0.1 * pow(2, Double(attempt)))
    }

    func run(_ tag: String, _ encode: () -> MTLCommandBuffer) -> Bool {
        var ok = false
        var attempt = 0
        while !ok && attempt <= GPUGate.retries {
            if attempt > 0 { backoff(attempt - 1) }
            ok = submit(encode(), tag)
            attempt += 1
        }
        return ok
    }

    static func encoded(_ ctx: MetalContext,
                        _ body: (MetalEnc) -> Void) -> MTLCommandBuffer {
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        body(MetalEnc(ctx: ctx, e: enc))
        enc.endEncoding()
        return cb
    }

    func pass(_ tag: String, what: String, _ ctx: MetalContext,
              _ body: (MetalEnc) -> Void) throws {
        if !run(tag, { GPUGate.encoded(ctx, body) }) {
            throw GPUFault(description: what + " did not run")
        }
    }

    func layers(_ tag: String, what: String, count: Int, state: MTLBuffer,
                floats: Int, stop: () -> Bool,
                _ encode: (Int) -> MTLCommandBuffer) throws {
        var il = 0
        var ran = true
        while ran && il < count && !stop() {
            let seed = Array(state.f32(floats))
            ran = run(tag) {
                seed.withUnsafeBytes { raw in
                    _ = memcpy(state.contents(), raw.baseAddress!, raw.count)
                }
                return encode(il)
            }
            il += 1
        }
        if !ran {
            throw GPUFault(description: what + " did not run")
        } else if il < count {
            throw CancellationError()
        }
    }
}

public final class GPUContender: @unchecked Sendable {
    public static let shared = GPUContender()
    static let maxLanes = 8
    private let lock = NSLock()
    private var lanes = 0
    private var context: MetalContext?

    private var live: Bool {
        lock.lock()
        defer { lock.unlock() }
        return lanes > 0
    }

    public func stop() {
        lock.lock()
        lanes = 0
        lock.unlock()
    }

    func start(_ ctx: MetalContext) {
        let wanted = min(max(Flags.int("gpu-contender") ?? 0, 0),
                         GPUContender.maxLanes)
        lock.lock()
        let fresh = wanted > 0 && lanes == 0
        if fresh {
            lanes = wanted
            context = ctx
        }
        lock.unlock()
        if fresh {
            Diag.shared.report(.load, "[gpu] \(wanted) contender lane(s) "
                + "on their own queue")
            for _ in 0..<wanted {
                Thread.detachNewThread { [weak self] in self?.spin() }
            }
        }
    }

    private func spin() {
        lock.lock()
        let held = context
        lock.unlock()
        if let ctx = held {
            let queue = ctx.device.makeCommandQueue()
            let width = 1 << 16
            let a = ctx.makeF32(width)
            let b = ctx.makeF32(width)
            let n = ctx.makeU32(1)
            n.u32(1)[0] = UInt32(width)
            let pipe = try! ctx.pipeline("add_inplace")
            let grid = MTLSize(width: width, height: 1, depth: 1)
            while live {
                if BackgroundGate.shared.parked {
                    Thread.sleep(forTimeInterval: 0.25)
                } else if let cb = queue?.makeCommandBuffer(),
                          let e = cb.makeComputeCommandEncoder() {
                    MetalEnc(ctx: ctx, e: e).run(
                        "add_inplace", pipe, grid: grid, lanes: 256,
                        groups: false) { e in
                        e.setBuffers([a, b, n], offsets: [0, 0, 0],
                                     range: 0 ..< 3)
                    }
                    e.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                }
            }
        }
    }
}
