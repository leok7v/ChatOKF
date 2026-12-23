import Foundation
import Metal

struct WeightRef {
    let buf: MTLBuffer
    let local: UInt64

    static func + (base: WeightRef, delta: UInt64) -> WeightRef {
        WeightRef(buf: base.buf, local: base.local + delta)
    }
}

final class GPUClock: @unchecked Sendable {
    private let lock = NSLock()
    private var seconds = 0.0

    func add(_ cb: MTLCommandBuffer) {
        let span = cb.gpuEndTime - cb.gpuStartTime
        lock.lock()
        if span > 0 { seconds += span }
        lock.unlock()
    }

    var elapsed: Double {
        lock.lock()
        defer { lock.unlock() }
        return seconds
    }

    func drain() -> Double {
        lock.lock()
        let out = seconds
        seconds = 0
        lock.unlock()
        return out
    }
}

final class ByteTally: @unchecked Sendable {
    private let lock = NSLock()
    private var sum = 0

    func add(_ b: MTLBuffer) -> MTLBuffer {
        lock.lock()
        sum += b.length
        lock.unlock()
        return b
    }

    var bytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return sum
    }
}

enum KernelFamily {
    static let common     = 0
    static let qwen4      = 1 << 0
    static let inkling    = 1 << 1
    static let gdn        = 1 << 2
    static let vit        = 1 << 3
    static let gemmaVit   = 1 << 4
    static let gemmaAudio = 1 << 5
    static let assist     = 1 << 6
    static let moe        = 1 << 7
    static let all        = (1 << 8) - 1

    static let prefixes: [(prefix: String, family: Int)] = [
        ("q4_0_", common), ("q4_k_", common), ("q4_", qwen4),
        ("ink_", inkling), ("gdn_", gdn), ("vit_", vit),
        ("gemma_vit_", gemmaVit), ("gemma_audio_", gemmaAudio),
        ("assist_", assist), ("moe_", moe),
    ]

    static func of(_ name: String) -> Int {
        var i = 0
        while i < prefixes.count && !name.hasPrefix(prefixes[i].prefix) {
            i += 1
        }
        return i < prefixes.count ? prefixes[i].family : common
    }
}

public final class MetalContext {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let clock = GPUClock()
    let made = ByteTally()
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]
    // Apple7 (A14 / M1) and up. Building a simdgroup-matrix kernel on an older
    // GPU takes the shader compiler service down instead of returning an error.
    let matrixUnits: Bool

    private struct Window {
        let buf: MTLBuffer
        let start: Int
        let end: Int
    }
    private let windows: [Window]
    private let origin: UnsafeRawPointer

    static let minWindows = 64

    func ref(_ t: GGUFTensor) -> WeightRef {
        window(UInt64(t.base - origin))
    }

    init(_ gguf: GGUF, tensor: Bool = true) throws {
        let dev = MTLCreateSystemDefaultDevice()
        let q = dev?.makeCommandQueue()
        let limit = dev?.maxBufferLength ?? 0
        let ranges = MetalContext.cuts(gguf, limit: limit)
        let widest = ranges.map { r in r.count }.max() ?? 0
        let mapped = MetalContext.mapped(gguf, ranges, dev, limit)
        if let fault = MetalContext.fault(dev, q, widest: widest,
                                          limit: limit, mapped: mapped.count,
                                          want: ranges.count) {
            throw fault
        }
        device = dev!
        queue = q!
        library = try device.makeDefaultLibrary(bundle: MetalContext.bundle)
        windows = mapped
        origin = gguf.map
        matrixUnits = device.supportsFamily(.apple7)
        pipelines = TensorKernels.build(
            device, wanted: tensor && TensorKernels.wanted(device),
            bundle: MetalContext.bundle)
        for t in gguf.tensors.values {
            let r = window(UInt64(t.base - gguf.map))
            precondition(Int(r.local) + t.byteCount <= r.buf.length,
                         "\(t.name) straddles a weight window")
        }
        hold(gguf)
    }

    init(sharing other: MetalContext) {
        device = other.device
        queue = other.queue
        library = other.library
        windows = other.windows
        origin = other.origin
        matrixUnits = other.matrixUnits
        pipelines = other.pipelines
        held = other.held
        byRow = other.byRow
        absent = other.absent
    }

    private var held = MetalEnc.denseTypes

    private func hold(_ g: GGUF) {
        for t in g.tensors.values { held.insert(t.type) }
    }

    private func holds(_ name: String) -> Bool {
        MetalEnc.typed(name).map { type in held.contains(type) } ?? true
    }

    func tensorPipeline(_ name: String) -> (name: String,
                                            pipe: MTLComputePipelineState)? {
        pipelines[name].map { pipe in (name, pipe) }
    }

    func tensorTile(_ t: GGUFType) -> String? {
        TensorKernels.name(t).flatMap { name in
            pipelines[name] == nil ? nil : name
        }
    }

    static func drafts(apple9: Bool, apple10: Bool) -> Int {
        apple9 && !apple10 ? 1 : 0
    }

    var apple10: Bool {
        var out = false
        if #available(macOS 26.0, iOS 26.0, *) {
            out = device.supportsFamily(.apple10)
        }
        return out
    }

    var draftCount: Int {
        MetalContext.drafts(apple9: device.supportsFamily(.apple9),
                            apple10: apple10)
    }

    var inklingLookup: Bool { apple10 }

    private static var bundle: Bundle { Bundle(for: MetalContext.self) }

    private static let families: [(MTLGPUFamily, String)] = [
        (.apple9, "Apple9"), (.apple8, "Apple8"), (.apple7, "Apple7"),
        (.apple6, "Apple6"), (.apple5, "Apple5"), (.apple4, "Apple4"),
    ]

    static let familyFloor = MTLGPUFamily.apple6

    private static func above(_ dev: MTLDevice) -> Bool {
        dev.supportsFamily(familyFloor) && !Flags.on("unsupported-gpu")
    }

    public static var supported: Bool {
        MTLCreateSystemDefaultDevice().map { dev in above(dev) } ?? false
    }

    public static var deviceSummary: String {
        var out = "no Metal device"
        if let dev = MTLCreateSystemDefaultDevice() {
            let family = MetalContext.families.first { pair in
                dev.supportsFamily(pair.0)
            }?.1 ?? "below Apple4"
            out = dev.name + ", GPU family " + family
                + ", simdgroup matrix "
                + (dev.supportsFamily(.apple7) ? "yes" : "no")
        }
        return out
    }

    // No window splits a tensor: every kernel reads a whole tensor through one
    // binding. Windows round outward to pages and may overlap by a page.
    private static func cuts(_ g: GGUF, limit: Int) -> [Range<Int>] {
        let page   = Int(getpagesize())
        let total  = (g.mapSize + page - 1) / page * page
        let target = min(limit, (total + minWindows - 1) / minWindows)
        let spans = g.tensors.values
            .map { t in (start: t.base - g.map,
                         end: t.base - g.map + t.byteCount) }
            .sorted { a, b in a.start < b.start }
        var out: [Range<Int>] = []
        var open = 0
        var last = 0
        for s in spans {
            let next = s.start / page * page
            if s.end - open > target && next > open && last > open {
                out.append(open ..< min((last + page - 1) / page * page,
                                        total))
                open = next
            }
            last = max(last, s.end)
        }
        out.append(open ..< total)
        return out
    }

    // A range wider than `limit` is skipped, not asked for: Metal aborts on an
    // oversized bytesNoCopy instead of returning nil.
    private static func mapped(_ g: GGUF, _ ranges: [Range<Int>],
                               _ dev: MTLDevice?, _ limit: Int) -> [Window] {
        let base = UnsafeMutableRawPointer(mutating: g.map)
        return ranges.compactMap { r in
            let buf = r.count <= limit
                ? dev?.makeBuffer(bytesNoCopy: base + r.lowerBound,
                                  length: r.count,
                                  options: .storageModeShared,
                                  deallocator: nil)
                : nil
            return buf.map { b in
                Window(buf: b, start: r.lowerBound, end: r.upperBound)
            }
        }
    }

    private static func fault(_ dev: MTLDevice?, _ queue: MTLCommandQueue?,
                              widest: Int, limit: Int, mapped: Int,
                              want: Int) -> MetalErr? {
        var out: MetalErr? = nil
        if dev == nil {
            out = .noDevice
        } else if !above(dev!) {
            out = .gpuFamily
        } else if queue == nil {
            out = .noQueue
        } else if widest > limit {
            out = .tooBig(widest, limit)
        } else if mapped < want {
            out = .noBuffer
        }
        return out
    }

    var windowMB: [Int] { windows.map { w in (w.end - w.start) / 1_048_576 } }

    // The LAST window starting at or before `off`: where two overlap, only the
    // later one is guaranteed to hold the whole tensor.
    func window(_ off: UInt64) -> WeightRef {
        var i = 0
        while i + 1 < windows.count && UInt64(windows[i + 1].start) <= off {
            i += 1
        }
        return WeightRef(buf: windows[i].buf,
                         local: off - UInt64(windows[i].start))
    }

    static func needsMatrixUnits(_ name: String) -> Bool {
        name.split(separator: "_").contains { part in part.hasPrefix("mm") }
    }

    func prewarm(_ families: Int, with file: GGUF? = nil) throws {
        let t0 = Date()
        let all = library.functionNames.count
        let before = builds
        if let more = file { hold(more) }
        let wanted = library.functionNames.filter { name in
            (matrixUnits || !MetalContext.needsMatrixUnits(name))
                && KernelFamily.of(name) & ~families == 0 && holds(name)
        }
        try build(wanted.filter { name in pipelines[name] == nil })
        warmed += builds - before
        Diag.shared.report(.perf, String(
            format: "[metal] prewarm %d of %d pipelines in %.2fs",
            wanted.count, all, Date().timeIntervalSince(t0)))
    }

    private func build(_ names: [String]) throws {
        let made = try MetalContext.pipelines(device, names.map { name in
            library.makeFunction(name: name)!
        })
        for (name, pipe) in zip(names, made) {
            pipelines[name] = pipe
            builds += 1
        }
    }

    private var builds = 0
    private var warmed = 0

    var late: Int { builds - warmed }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        var state = pipelines[name]
        if state == nil, !absent.contains(name) {
            if let fn = library.makeFunction(name: name) {
                let made = try device.makeComputePipelineState(function: fn)
                pipelines[name] = made
                builds += 1
                state = made
            } else {
                absent.insert(name)
            }
        }
        if state == nil { throw MetalErr.noFunction(name) }
        return state!
    }

    static func pipelines(_ device: MTLDevice, _ functions: [MTLFunction])
        throws -> [MTLComputePipelineState] {
        var made = [Result<MTLComputePipelineState, any Error>?](
            repeating: nil, count: functions.count)
        made.withUnsafeMutableBufferPointer { slots in
            nonisolated(unsafe) let out = slots
            DispatchQueue.concurrentPerform(iterations: functions.count) { i in
                out[i] = Result {
                    try device.makeComputePipelineState(function: functions[i])
                }
            }
        }
        return try made.map { result in try result!.get() }
    }

    private(set) var absent: Set<String> = []

    struct KernelPipe {
        let pipe: MTLComputePipelineState
        let lanes: Int
        let room: Int
    }

    private var byRow = [KernelPipe?](repeating: nil,
                                      count: Kernel.allCases.count)

    func kernel(_ row: Int) -> KernelPipe {
        if byRow[row] == nil {
            let spec = Kernels.rows[row]
            let pipe = try! pipeline(spec.name)
            byRow[row] = KernelPipe(
                pipe: pipe,
                lanes: spec.rule == .threads
                    ? min(256, pipe.maxTotalThreadsPerThreadgroup)
                    : pipe.threadExecutionWidth,
                room: pipe.maxTotalThreadsPerThreadgroup)
        }
        return byRow[row]!
    }

    func makeF32(_ count: Int) -> MTLBuffer {
        made.add(device.makeBuffer(
            length: max(count, 1) * MemoryLayout<Float>.stride,
            options: .storageModeShared)!)
    }

    func makeF32(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { src in
            made.add(device.makeBuffer(bytes: src.baseAddress!,
                                       length: max(src.count, 1),
                                       options: .storageModeShared)!)
        }
    }

    // Zeroed here: Metal hands back whatever was in the page.
    func makeU32(_ count: Int) -> MTLBuffer {
        let b = device.makeBuffer(
            length: max(count, 1) * MemoryLayout<UInt32>.stride,
            options: .storageModeShared)!
        memset(b.contents(), 0, b.length)
        return made.add(b)
    }

    func grown(_ buf: MTLBuffer?, floats: Int, kept: Bool) -> MTLBuffer {
        var out = buf
        if out == nil || out!.length < floats * 4 {
            let made = makeF32(max(floats, 1) * (kept ? 2 : 1))
            if kept, let old = out {
                memcpy(made.contents(), old.contents(), old.length)
            }
            out = made
        }
        return out!
    }

    private var blank: MTLBuffer?

    func noBlocks(_ rows: Int) -> MTLBuffer {
        let need = rows * 2 * MemoryLayout<UInt32>.stride
        if blank == nil || blank!.length < need { blank = makeU32(rows * 2) }
        return blank!
    }

    private var spare: MTLBuffer?

    func scratch(_ bytes: Int) -> MTLBuffer {
        if spare == nil || spare!.length < bytes {
            spare = device.makeBuffer(length: max(bytes, 16),
                                      options: .storageModeShared)!
        }
        return spare!
    }
}

enum MetalErr: Error, CustomStringConvertible {
    case noDevice, noQueue, noBuffer, gpuFamily
    case tooBig(Int, Int)
    case noFunction(String)

    var description: String {
        let out: String
        switch self {
        case .noDevice: out = "no Metal device"
        case .gpuFamily:
            out = "this GPU is below Apple family 6 and lacks the SIMD-group "
                + "operations the kernels use"
        case .noQueue: out = "no Metal command queue"
        case .noBuffer: out = "Metal buffer allocation failed"
        case let .tooBig(want, cap):
            out = "one weight tensor needs \(want / 1_048_576) MB but this "
                + "GPU maps at most \(cap / 1_048_576) MB in one buffer"
        case let .noFunction(n): out = "no Metal kernel named \(n)"
        }
        return out
    }
}

extension MTLBuffer {
    func f32(_ count: Int) -> UnsafeMutableBufferPointer<Float> {
        UnsafeMutableBufferPointer(
            start: contents().assumingMemoryBound(to: Float.self), count: count)
    }

    func u32(_ count: Int) -> UnsafeMutableBufferPointer<UInt32> {
        UnsafeMutableBufferPointer(
            start: contents().assumingMemoryBound(to: UInt32.self),
            count: count)
    }
}
