import Foundation
import Metal

public final class InklingMetal {

    struct A {
        var a: UInt32 = 0
        var b: UInt32 = 0
        var c: UInt32 = 0
        var d: UInt32 = 0
        var e: UInt32 = 0
        var f: UInt32 = 0
        var g: UInt32 = 0
        var h: UInt32 = 0
        var n: UInt32 = 0
        var m: UInt32 = 0
        var x: Float = 0
        var y: Float = 0
        var z: Float = 0
        var w: Float = 0
        var u: Float = 0
        var v: Float = 0
        var off: UInt64 = 0
    }

    public struct Bookmark: @unchecked Sendable {
        let pos: Int
        let past: [[[Float]]]
        let mark: [Float]?
    }

    typealias Span = (buf: MTLBuffer, off: Int)

    final class Pin {
        let at: Int
        var saved: [MTLBuffer?]?
        var dead = false
        init(at: Int) { self.at = at }
    }

    let model: InklingModel
    public let cfg: InklingConfig
    let ctx: MetalContext
    private let gguf: GGUF
    private var pipes: [String: MTLComputePipelineState] = [:]
    private var cb: MTLCommandBuffer?
    private var e: MTLComputeCommandEncoder?
    public private(set) var pos = 0
    public private(set) var refusal: EngineError?
    public var sampler: Sampler?
    var tap: ((String, Int, [Float]) -> Void)?
    private let stopSignal = MetalStopSignal()
    let capacity: Int
    let batch: Int
    let half: Bool
    var width: Int
    private var count = 1

    public static let widest = 512
    public static let start = 4096
    private var size: Int
    private let grows: [Bool]
    static let chunk = 128
    var narrowed = 0
    static let grouping = 32
    static let few = 1
    private var small: Bool { count <= InklingMetal.few }
    var exact = MetalEnc.exactTiles
    var tensors = true
    static let scratch = 4
    static let bankBlock = 5
    static let bankOut = 6
    static let unitSlots = 8
    static let windows = 7

    static func whole(_ c: InklingConfig) -> [Bool] {
        (0..<c.slots).map { slot in
            c.full[slot < c.nLayer ? slot
                : c.loopStart + (slot - c.nLayer) % c.core]
        }
    }

    public static func cost(_ c: InklingConfig,
                            batch: Int = InklingMetal.widest,
                            half: Bool) -> MemoryCost {
        let each = half ? 2 : 4
        let full = whole(c).filter { grows in grows }.count
        let scored = min(batch, InklingMetal.chunk) * c.nHead * 4
        let ring = (c.window + 2 * batch) * c.kvDim * 2 * each
        let saved = InklingMetal.windows * 2 * c.window * c.kvDim * each
        return MemoryCost(
            row: full * c.kvDim * 2 * each + scored * 3 / 2 + c.kvDim * 4,
            fixed: (c.slots - full) * (ring + saved))
    }

    private var keys: [MTLBuffer]
    private var values: [MTLBuffer]
    private let past: [[MTLBuffer]]
    private let units: MTLBuffer
    private let stats: MTLBuffer
    private let mixScores: MTLBuffer
    private let mixed: MTLBuffer
    private let ctrl: MTLBuffer
    private let steered: MTLBuffer
    private let inputs: MTLBuffer
    private let q: MTLBuffer
    private let k: MTLBuffer
    private let v: MTLBuffer
    private let kc: MTLBuffer
    private let vc: MTLBuffer
    private let r: MTLBuffer
    private let sink: MTLBuffer
    private let gate: MTLBuffer
    private let kTaps: MTLBuffer
    private let vTaps: MTLBuffer
    private var scores: MTLBuffer
    private let byHead: MTLBuffer
    private let norms: MTLBuffer
    private let heard: MTLBuffer
    private var recent: MTLBuffer
    private let near: MTLBuffer
    private let chosen: [MTLBuffer]
    private var rings: [Int]
    private var reached = 0
    private(set) var head: InklingDraftMetal?
    private var armed = 0
    public var spool = Spool()
    public var recovery: Recovery { .marksWhenHot }
    public var room: Int { capacity - pos }
    private var cycleMark: Bookmark?
    private var pending: (mark: Bookmark, width: Int)?
    private var verifyRows: [[Float]] = []
    private var rowLogits: MTLBuffer?
    private var trail: [[MTLBuffer]] = []
    private var trailed = false
    private var low = 0
    private var top = 0
    private var marked: Pin?
    private var held: [Pin] = []
    private var pins: [Pin] = []
    private var fresh: [Pin] = []
    private var gpuFault = false
    private var spare: [[MTLBuffer?]] = []
    private let attn: MTLBuffer
    private let proj: MTLBuffer
    private let attnOut: MTLBuffer
    private let x: MTLBuffer
    private let staged: MTLBuffer
    private let prelude: MTLBuffer
    private let messages: MTLBuffer
    private let res: MTLBuffer
    private let fmix: MTLBuffer
    private let fctl: MTLBuffer
    private let fin: MTLBuffer
    private let route: MTLBuffer
    private let ids: MTLBuffer
    private let order: MTLBuffer
    private let place: MTLBuffer
    private let gathered: MTLBuffer
    private let wts: MTLBuffer
    private let both: MTLBuffer
    private let act: MTLBuffer
    private let down: MTLBuffer
    private let fsum: MTLBuffer
    private let fconv: MTLBuffer
    private let hidden: MTLBuffer
    private let logitsBuf: MTLBuffer

    public init(path: String, capacity: Int = 2048,
                batch: Int = InklingMetal.widest,
                half: Bool = false,
                start: Int = InklingMetal.start) throws {
        let m = try InklingModel(path: path)
        if m.cfg.nHead != 3 * m.cfg.nHeadKV {
            throw GGUFErr.parse("\(path): the kernels read 3 query heads "
                                + "for a key head")
        }
        if m.cfg.banked != 1 {
            throw GGUFErr.parse("\(path): a loop pass banks "
                                + "\(m.cfg.banked) blocks, the kernels mix 1")
        }
        model = m
        cfg = m.cfg
        gguf = m.gguf
        self.capacity = capacity
        self.batch = batch
        self.half = half
        width = batch
        let c = m.cfg
        let context = try MetalContext(m.gguf)
        ctx = context
        let options = MTLCompileOptions()
        options.preprocessorMacros = ["KV": (half ? "half" : "float")
                                          as NSString]
        let lib = try context.device.makeLibrary(
            source: InklingKernels.source, options: options)
        for name in InklingKernels.names {
            pipes[name] = try context.device.makeComputePipelineState(
                function: lib.makeFunction(name: name)!)
        }
        let n = c.nEmbd
        let f = { (count: Int) in context.makeF32(count) }
        let b = batch
        let first = min(capacity, start)
        let ring = min(capacity, c.window + 2 * b)
        let whole = InklingMetal.whole(c)
        let sizes = whole.map { full in full ? first : ring }
        size = first
        grows = whole
        rings = sizes
        let kept16 = { (count: Int) in f(half ? count / 2 : count) }
        keys = sizes.map { size in kept16(size * c.kvDim) }
        values = sizes.map { size in kept16(size * c.kvDim) }
        let widths = [c.kvDim, c.kvDim, n, n]
        past = (0..<c.slots).map { _ in
            widths.map { w in InklingMetal.zeroed(f((c.taps - 1) * w)) }
        }
        units = f(InklingMetal.unitSlots * b * n)
        stats = f(16)
        mixScores = f(b * 64)
        mixed = f(4 * b * n)
        ctrl = f(4 * b * c.gateRank)
        steered = f(3 * b * n)
        inputs = f(3 * b * n)
        q = f(b * c.nHead * c.headDim)
        k = f(b * c.kvDim)
        v = f(b * c.kvDim)
        kc = f(b * c.kvDim)
        vc = f(b * c.kvDim)
        r = f(b * c.nHead * c.nRel)
        sink = f(b * c.nHead)
        gate = f(b * c.nHead * c.headDim)
        kTaps = f(b * c.taps * c.nHeadKV)
        vTaps = f(b * c.taps * c.nHeadKV)
        scores = f(min(b, InklingMetal.chunk) * c.nHead * max(first, ring))
        byHead = f(min(b, InklingMetal.chunk) * c.nHead * c.headDim)
        norms = f(min(b, InklingMetal.chunk) * c.nHead)
        heard = f(min(b, InklingMetal.chunk) * c.nHead * c.headDim)
        recent = f((c.window + InklingMetal.chunk + 32) * c.kvDim)
        near = f((c.window + InklingMetal.chunk + 32) * c.kvDim)
        let widest = m.layers.map { layer in
            max(InklingMetal.bytes(layer.gateUp),
                InklingMetal.bytes(layer.down))
        }.max() ?? 0
        chosen = (0..<2).map { _ in
            context.makeU32(c.nExpertUsed * widest / 4)
        }
        attn = f(b * c.nHead * c.headDim)
        proj = f(b * n)
        attnOut = f(b * n)
        x = f(b * n)
        staged = f(b * n)
        prelude = f(b * n)
        messages = f(4 * b * n)
        res = f(b * n)
        fmix = f(b * n)
        fctl = f(b * n)
        fin = f(b * n)
        route = f(b * c.nExpert)
        ids = context.makeU32(b * c.nExpertUsed)
        order = context.makeU32(b * c.nExpertUsed)
        place = context.makeU32(b * c.nExpertUsed)
        gathered = f(b * c.nExpertUsed * n)
        wts = f(b * 3 * c.nExpertUsed)
        both = f(b * c.nExpertUsed * 2 * c.nFFExp)
        act = f(b * c.nExpertUsed * c.nFFExp)
        down = f(b * c.nExpertUsed * n)
        fsum = f(b * n)
        fconv = f(b * n)
        hidden = f(b * n)
        logitsBuf = f(c.nVocabPadded)
    }

    deinit { e?.endEncoding() }

    private static func zeroed(_ b: MTLBuffer) -> MTLBuffer {
        memset(b.contents(), 0, b.length)
        return b
    }

    public func requestStop() { stopSignal.raise() }
    public func shouldStop() -> Bool { stopSignal.raisedNow }

    public var softTokens: Bool { ctx.matrixUnits }

    public func reset() {
        pos = 0
        reached = 0
        low = 0
        top = 0
        marked = nil
        held = []
        head?.truncate(to: 0)
        recycle()
        forget()
        stopSignal.clear()
        for slot in past { for b in slot { _ = InklingMetal.zeroed(b) } }
    }

    public func bookmark() -> Bookmark {
        flush()
        return snapshot(mark: head?.markRow(at: pos))
    }

    private func snapshot(mark: [Float]? = nil) -> Bookmark {
        Bookmark(pos: pos, past: past.map { slot in
            slot.map { b in Array(b.f32(b.length / 4)) }
        }, mark: mark)
    }

    private var slack: Int {
        let ring = min(capacity, cfg.window + 2 * batch)
        return ring < capacity ? ring - cfg.window : Int.max
    }

    private func window(_ pin: Pin, back: Bool) {
        let c = cfg
        let rows = min(c.window, pin.at)
        if pin.saved == nil {
            pin.saved = spare.popLast() ?? (0..<c.slots).map { slot in
                wraps(slot) ? stored(2 * c.window * c.kvDim) : nil
            }
        }
        for slot in 0..<c.slots where rows > 0 {
            if let saved = pin.saved?[slot] {
                run("ink_keep",
                    [(keys[slot], 0), (values[slot], 0), (saved, 0)],
                    A(a: UInt32(c.kvDim), b: UInt32(c.headDim),
                      c: UInt32(rings[slot]), d: back ? 1 : 0,
                      e: UInt32(c.window), g: UInt32(pin.at - rows)),
                    c.kvDim, rows)
            }
        }
    }

    private func pin(_ at: Int) -> Pin {
        pins.first { p in p.at == at && !p.dead } ?? Pin(at: at)
    }

    private func recycle() {
        let live = ([marked].compactMap { p in p } + held).filter { p in
            !p.dead
        }
        for old in pins where !live.contains(where: { p in p === old }) {
            if let saved = old.saved { spare.append(saved) }
            old.saved = nil
        }
        pins = live.reduce(into: [Pin]()) { out, p in
            if !out.contains(where: { q in q === p }) { out.append(p) }
        }
    }

    private func intact(_ at: Int) -> Bool {
        at <= top && max(0, at - cfg.window) >= low && reached - at <= slack
    }

    private func secure(_ count: Int) {
        fresh = []
        for p in pins where !p.dead {
            if p.at > pos {
                p.dead = true
            } else if p.saved == nil, pos + count - p.at > slack {
                if intact(p.at) {
                    window(p, back: false)
                    fresh.append(p)
                } else {
                    p.dead = true
                }
            }
        }
    }

    public func retain(from at: Int) {
        marked = pin(at)
        recycle()
    }

    private var slots = Slots<Bookmark>()

    public func mark() -> Int { slots.put(bookmark()) }

    public func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }

    public func drop(_ slot: Int) { slots.drop(slot) }

    public func hold(_ kept: [Int]) {
        slots.keep(kept)
        held = slots.values(kept).reduce(into: [Pin]()) { out, b in
            let p = pin(b.pos)
            if !out.contains(where: { q in q === p }) { out.append(p) }
        }
        recycle()
    }

    public func restorable(_ slot: Int) -> Bool {
        slots.get(slot).map { b in restorable(b) } ?? false
    }

    public func restorable(_ b: Bookmark) -> Bool {
        intact(b.pos) || pins.contains { p in
            p.at == b.pos && !p.dead && p.saved != nil && b.pos <= top
        }
    }

    public func restore(_ b: Bookmark) {
        spool.queue = []
        cycleMark = nil
        Lookup.rewind(&spool.look, to: b.pos)
        rewind(b)
    }

    private func rewind(_ b: Bookmark) {
        if !intact(b.pos) {
            let kept = pins.first { p in
                p.at == b.pos && !p.dead && p.saved != nil
            }
            precondition(kept != nil && b.pos <= top,
                         "a restore to \(b.pos) from \(pos): rows from "
                         + "\(low) to \(top) with \(reached) reached, "
                         + "and no window is kept there")
            window(kept!, back: true)
            low = max(0, b.pos - cfg.window)
            reached = b.pos
            top = b.pos
        }
        pos = b.pos
        head?.truncate(to: pos)
        if let mark = b.mark {
            flush()
            head?.remark(mark, at: pos)
        }
        for (slot, kept) in zip(past, b.past) {
            for (buf, floats) in zip(slot, kept) {
                floats.withUnsafeBytes { src in
                    buf.contents().copyMemory(from: src.baseAddress!,
                                              byteCount: src.count)
                }
            }
        }
    }

    private func wraps(_ slot: Int) -> Bool {
        !grows[slot] && rings[slot] < capacity
    }

    private func stored(_ floats: Int) -> MTLBuffer {
        ctx.makeF32(half ? floats / 2 : floats)
    }

    private func moved(_ slot: Int, _ k: MTLBuffer, _ v: MTLBuffer,
                       rows next: Int) -> Bool {
        let c = cfg
        var tries = 0
        gpuFault = false
        while pos > 0 && (tries == 0 || gpuFault)
              && tries <= GPUGate.retries {
            if tries > 0 { GPUGate.shared.backoff(tries - 1) }
            gpuFault = false
            run("ink_grow",
                [(keys[slot], 0), (values[slot], 0), (k, 0), (v, 0)],
                A(a: UInt32(c.kvDim), b: UInt32(c.headDim),
                  c: UInt32(rings[slot]), d: UInt32(next)), c.kvDim, pos)
            flush()
            tries += 1
        }
        return !gpuFault
    }

    private func grow(_ need: Int) {
        if need > size {
            let c = cfg
            let next = min(capacity, max(2 * size, need))
            for slot in 0..<c.slots where grows[slot] && rings[slot] < next {
                autoreleasepool {
                    let k = stored(next * c.kvDim)
                    let v = stored(next * c.kvDim)
                    if moved(slot, k, v, rows: next) {
                        keys[slot] = k
                        values[slot] = v
                        rings[slot] = next
                    }
                }
            }
            let short = (0..<c.slots).contains { slot in
                grows[slot] && rings[slot] < next
            }
            if !short {
                scores = ctx.makeF32(
                    min(batch, InklingMetal.chunk) * c.nHead
                        * max(next, min(capacity, c.window + 2 * batch)))
                size = next
            }
        }
    }

    private func grown(_ rows: Int) -> Bool {
        grow(pos + rows)
        return pos + rows <= size
    }

    private func undo(_ mark: Bookmark?) {
        for p in fresh { p.dead = true }
        fresh = []
        if let mark {
            rewind(mark)
        } else {
            pos -= count
            head?.truncate(to: pos)
        }
        top = pos
    }

    public func fail() {
        refusal = .stopped
        stopSignal.raise()
    }

    public func drainGPUSeconds() -> Double { ctx.clock.drain() }
    public var gpuSeconds: Double { ctx.clock.elapsed }

    func pipe(_ name: String) -> MTLComputePipelineState { pipes[name]! }

    func open() -> MTLComputeCommandEncoder {
        if e == nil {
            autoreleasepool {
                cb = ctx.queue.makeCommandBuffer()!
                e = cb!.makeComputeCommandEncoder(dispatchType: .concurrent)!
            }
        }
        return e!
    }

    var profile: [String: Double]?
    private var together = false

    private func settle(_ what: String) {
        if !together { e?.memoryBarrier(scope: .buffers) }
        if profile != nil { flush(what) }
    }

    private func group(_ body: () -> Void) {
        together = true
        body()
        together = false
        e?.memoryBarrier(scope: .buffers)
    }

    func flush(_ what: String? = nil) {
        if let e, let cb {
            e.endEncoding()
            let began = Date()
            cb.commit()
            cb.waitUntilCompleted()
            if !GPUGate.shared.verdict([cb], what ?? "inkling") {
                gpuFault = true
            }
            ctx.clock.add(cb)
            split?["wait", default: 0] += Date().timeIntervalSince(began)
            split?["gpu", default: 0] += cb.gpuEndTime - cb.gpuStartTime
            if let what {
                profile?[what, default: 0] += cb.gpuEndTime - cb.gpuStartTime
            }
        }
        e = nil
        cb = nil
    }

    private func run(_ name: String, _ bufs: [Span], _ a: A, _ w: Int,
                     _ h: Int = 1, _ d: Int = 1) {
        let e = open()
        let pipe = pipes[name]!
        e.setComputePipelineState(pipe)
        for (i, b) in bufs.enumerated() {
            e.setBuffer(b.buf, offset: b.off, index: i)
        }
        var args = a
        e.setBytes(&args, length: MemoryLayout<A>.stride, index: bufs.count)
        let width = min(w, pipe.threadExecutionWidth)
        e.dispatchThreads(MTLSize(width: w, height: h, depth: d),
                          threadsPerThreadgroup:
                            MTLSize(width: width, height: 1, depth: 1))
        settle(name)
    }

    private func groups(_ name: String, _ bufs: [Span], _ a: A, _ w: Int,
                        _ h: Int = 1, _ d: Int = 1) {
        let e = open()
        let pipe = pipes[name]!
        e.setComputePipelineState(pipe)
        for (i, b) in bufs.enumerated() {
            e.setBuffer(b.buf, offset: b.off, index: i)
        }
        var args = a
        e.setBytes(&args, length: MemoryLayout<A>.stride, index: bufs.count)
        e.dispatchThreadgroups(
            MTLSize(width: w, height: h, depth: d),
            threadsPerThreadgroup: MTLSize(width: pipe.threadExecutionWidth,
                                           height: 1, depth: 1))
        settle(name)
    }

    private func dense(_ t: GGUFTensor, _ x: Span, _ out: Span) {
        precondition(t.type == .f32 || t.type == .bf16,
                     "\(t.name) is not a dense tensor")
        let ref = ctx.window(UInt64(t.base - gguf.map))
        groups("ink_dense", [(ref.buf, 0), x, out],
               A(a: UInt32(t.dims[0]), b: UInt32(t.dims[1]),
                 c: t.type == .bf16 ? 1 : 0, off: ref.local),
               t.dims[1], count)
    }

    private func file(_ t: GGUFTensor) -> Span {
        precondition(t.type == .f32, "\(t.name) is not F32")
        let ref = ctx.window(UInt64(t.base - gguf.map))
        return (ref.buf, Int(ref.local))
    }

    private func named(_ layer: Int, _ name: String) -> GGUFTensor {
        gguf.tensor("blk.\(layer).\(name).weight")
    }

    private func gemv(_ t: GGUFTensor, _ x: Span, _ out: Span) {
        let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
        enc.gemv(t, x: x.buf, out: out.buf,
                 off: ctx.window(UInt64(t.base - gguf.map)),
                 xOffBytes: x.off, outOffBytes: out.off)
        if profile != nil {
            flush("gemv \(t.type) \(t.dims[0])x\(t.dims[1])")
        }
    }

    private func gemm(_ t: GGUFTensor, _ x: Span, _ out: MTLBuffer) {
        let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
        enc.gemm(t, X: x.buf, out: out,
                 off: ctx.window(UInt64(t.base - gguf.map)), N: count,
                 at: MetalEnc.GemmAt(x: x.off),
                 exact: exact || (count < InklingMetal.grouping
                                      && count > narrowed))
        if profile != nil {
            flush("gemm \(t.type) \(t.dims[0])x\(t.dims[1])")
        }
    }

    private func at(_ b: MTLBuffer, _ slot: Int = 0) -> Span {
        (b, slot * batch * cfg.nEmbd * 4)
    }

    private func unit(_ src: Span, _ dst: Span, weight: Span? = nil,
                      eps: Float) {
        let e = open()
        let pipe = pipes["ink_unit"]!
        let threads = pipe.maxTotalThreadsPerThreadgroup
        e.setComputePipelineState(pipe)
        e.setBuffer(src.buf, offset: src.off, index: 0)
        e.setBuffer(dst.buf, offset: dst.off, index: 1)
        let w = weight ?? (stats, 0)
        e.setBuffer(w.buf, offset: w.off, index: 2)
        var a = A(a: UInt32(cfg.nEmbd), c: weight == nil ? 0 : 1, x: eps)
        e.setBytes(&a, length: MemoryLayout<A>.stride, index: 3)
        e.setThreadgroupMemoryLength(
            (threads / pipe.threadExecutionWidth * 4 + 15) & ~15, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1,
                                           depth: 1))
        settle("ink_unit")
    }

    private func whole(_ name: String, _ bufs: [Span], _ a: A,
                       floats: Int, groups: Int? = nil) {
        let e = open()
        let pipe = pipes[name]!
        let threads = pipe.maxTotalThreadsPerThreadgroup
        e.setComputePipelineState(pipe)
        for (i, b) in bufs.enumerated() {
            e.setBuffer(b.buf, offset: b.off, index: i)
        }
        var args = a
        e.setBytes(&args, length: MemoryLayout<A>.stride, index: bufs.count)
        e.setThreadgroupMemoryLength((floats * 4 + 15) & ~15, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: groups ?? count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1,
                                           depth: 1))
        settle(name)
    }

    private func blend(_ x: Span, _ states: [Int], _ queries: Span,
                       rows: Int, _ out: Span, weights: [Span] = []) {
        precondition(states.count <= 5 && rows <= 4,
                     "a depth mix of \(states.count) states, \(rows) rows")
        let s = states.map { i in UInt32(i) } + [0, 0, 0, 0, 0]
        let none: Span = (stats, 0)
        let w = weights + [none, none, none]
        let pipe = pipes["ink_mix"]!
        let groups = pipe.maxTotalThreadsPerThreadgroup
            / pipe.threadExecutionWidth
        whole("ink_mix",
              [x, at(units), queries, out, w[0], w[1], w[2]],
              A(a: UInt32(cfg.nEmbd), b: UInt32(states.count),
                c: UInt32(rows), d: s[0], e: s[1], f: s[2], g: s[3],
                h: s[4], n: weights.isEmpty ? 0 : 1,
                m: UInt32(batch * cfg.nEmbd),
                x: 1 / Float(cfg.nEmbd).squareRoot(),
                y: InklingEngine.mixEps, z: cfg.eps),
              floats: groups * 25)
    }

    private func mixed(_ x: Span, _ states: [Int], _ queries: Span,
                       rows: Int, _ out: Span) {
        if small {
            blend(x, states, queries, rows: rows, out)
        } else {
            unit(x, at(units, states[states.count - 1]),
                 eps: InklingEngine.mixEps)
            mix(states, queries, count: rows, out)
        }
    }

    private func mix(_ states: [Int], _ queries: Span, count rows: Int,
                     _ out: Span) {
        precondition(states.count <= 5, "a depth mix of over five states")
        let s = states.map { i in UInt32(i) } + [0, 0, 0, 0, 0]
        let a = A(a: UInt32(cfg.nEmbd), b: UInt32(states.count),
                  c: UInt32(rows), d: s[0], e: s[1], f: s[2], g: s[3],
                  h: s[4], m: UInt32(batch * cfg.nEmbd),
                  x: 1 / Float(cfg.nEmbd).squareRoot())
        groups("ink_dots", [at(units), queries, (mixScores, 0)], a,
               states.count, rows, count)
        run("ink_blend", [at(units), (mixScores, 0), out], a,
            cfg.nEmbd, rows, count)
    }

    private func gates(_ j: Int) -> Span {
        (ctrl, j * batch * cfg.gateRank * 4)
    }

    private func control(_ jobs: [(cur: Span, kind: Int, out: Span)],
                         layer: Int) {
        let n = UInt32(cfg.nEmbd)
        let rank = UInt32(cfg.gateRank)
        func weight(_ kind: Int, _ part: String) -> Span {
            file(named(layer,
                       "loop_\(InklingModel.controls[kind])_ctrl_\(part)"))
        }
        group {
            for job in jobs {
                groups("ink_ctrl_down",
                       [job.cur, at(messages, job.kind),
                        weight(job.kind, "down"), gates(job.kind)],
                       A(a: n, b: rank, x: InklingEngine.mixEps),
                       cfg.gateRank, count)
            }
        }
        group {
            for job in jobs {
                run("ink_ctrl_mix",
                    [job.cur, at(messages, job.kind),
                     weight(job.kind, "gain"), weight(job.kind, "forget"),
                     gates(job.kind), job.out],
                    A(a: n, b: rank), cfg.nEmbd, count)
            }
        }
    }

    private func convolve(_ cur: MTLBuffer, _ weight: GGUFTensor,
                          _ taps: MTLBuffer?, slot: Int, stream: Int,
                          _ out: MTLBuffer, width: Int) {
        let scale = 1 / Float((taps == nil ? 1 : 2) * cfg.taps + 1)
            .squareRoot()
        let a = A(a: UInt32(width), b: UInt32(cfg.taps),
                  c: taps == nil ? 0 : 1, d: UInt32(cfg.nHeadKV),
                  n: UInt32(count), x: scale)
        let kept: Span = (past[slot][stream], 0)
        run("ink_conv",
            [(cur, 0), file(weight), kept, (taps ?? stats, 0), (out, 0)],
            a, width, count)
        if count > 1 {
            precondition(!together, "a batch moves the past after the read")
            run("ink_past", [(cur, 0), kept], a, width)
            if trailed {
                run("ink_copy", [(cur, 0), (trail[slot][stream], 0)],
                    A(a: UInt32(count * width)), count * width)
            }
        }
    }

    private func alone(_ body: () -> Void) {
        if count == 1 { group(body) } else { body() }
    }

    private func peek(_ name: String, _ slot: Int, _ b: MTLBuffer,
                      _ each: Int, from: Int = 0) {
        if let tap {
            flush()
            let all = b.f32(from + count * each)
            for t in 0..<count {
                let lo = from + t * each
                tap(name, slot, Array(all[lo..<(lo + each)]))
            }
        }
    }

    private func attention(slot: Int, layer ip: Int, distinct: Int) {
        let c = cfg
        let full = c.full[ip]
        let n = c.nEmbd
        let inQ = at(inputs, 0)
        let inK = at(inputs, distinct == 3 ? 1 : 0)
        let inV = at(inputs, distinct == 3 ? 2 : 0)
        group {
            gemm(named(ip, "attn_q"), inQ, q)
            gemm(named(ip, "attn_k"), inK, k)
            gemm(named(ip, "attn_v"), inV, v)
            gemm(named(ip, "attn_rel"), inQ, r)
            dense(named(ip, "attn_sink_proj"), inQ, (sink, 0))
            gemm(named(ip, "attn_gate"), inQ, gate)
            if full {
                dense(named(ip, "attn_k_conv_proj"), inK, (kTaps, 0))
                dense(named(ip, "attn_v_conv_proj"), inV, (vTaps, 0))
            }
        }
        alone {
            convolve(k, named(ip, "attn_k_conv"), full ? kTaps : nil,
                     slot: slot, stream: 0, kc, width: c.kvDim)
            convolve(v, named(ip, "attn_v_conv"), full ? vTaps : nil,
                     slot: slot, stream: 1, vc, width: c.kvDim)
        }
        let hd = UInt32(c.headDim)
        let none: Span = (stats, 0)
        group {
            run("ink_clip",
                [(q, 0), file(named(ip, "attn_q_clip")), (q, 0),
                 (r, 0), file(named(ip, "attn_rel_clip")), (r, 0)],
                A(a: UInt32(c.nHead), b: hd, d: 1, e: UInt32(c.nHead),
                  f: UInt32(c.nRel), h: 1, m: UInt32(pos), x: c.qkClip,
                  y: 1, w: c.relClip, u: full ? c.logAlpha : 0,
                  v: c.logFloor), 2 * c.nHead, count)
            run("ink_clip", [(kc, 0), none, (k, 0), (vc, 0), none, (v, 0)],
                A(a: UInt32(c.nHeadKV), b: hd, e: UInt32(c.nHeadKV), f: hd,
                  g: 1, x: c.qkClip, y: 1, z: c.eps, w: 0),
                2 * c.nHeadKV, count)
        }
        run("ink_store", [(k, 0), (v, 0), (keys[slot], 0), (values[slot], 0)],
            A(a: UInt32(c.kvDim), b: hd, c: UInt32(rings[slot]),
              f: UInt32(pos)), c.kvDim, count)
        peek("Qcur", slot, q, c.nHead * c.headDim)
        peek("Kcur", slot, k, c.kvDim)
        peek("Vcur", slot, v, c.kvDim)
        peek("Rcur", slot, r, c.nHead * c.nRel)
        let window = full ? 0 : c.window
        for base in stride(from: 0, to: count, by: InklingMetal.chunk) {
            let some = min(InklingMetal.chunk, count - base)
            let last = pos + base + some
            let oldest = window == 0 ? 0
                : max(0, pos + base + 1 - window)
            let reach = last - oldest
            let a = A(a: hd, b: UInt32(c.nHead / c.nHeadKV),
                      c: UInt32(c.nRel), d: UInt32(c.extent(ip)),
                      e: UInt32(window), f: UInt32(pos),
                      g: UInt32(c.nHeadKV), h: UInt32(reach),
                      n: UInt32(c.nHead), m: UInt32(base),
                      x: 1 / Float(c.headDim).squareRoot(),
                      off: UInt64(rings[slot]))
            let first = last - reach
            let span = (reach + 31) / 32 * 32
            let fits = wraps(slot)
                ? span * c.kvDim * 4 <= near.length
                : first + span <= rings[slot]
            if count >= InklingMetal.grouping, some > MetalEnc.narrowMax,
               fits {
                products(slot: slot, layer: ip, a, first: first,
                         span: span, last: last, tokens: some)
            } else {
                run("ink_scores",
                    [(q, 0), (keys[slot], 0), (r, 0),
                     file(named(ip, "attn_rel_bias")), (sink, 0),
                     (scores, 0)], a, reach, c.nHeadKV, some)
                let soft = pipes["ink_soft"]!
                whole("ink_soft", [(scores, 0)], a,
                      floats: soft.maxTotalThreadsPerThreadgroup
                          / soft.threadExecutionWidth,
                      groups: c.nHead * some)
                groups("ink_attend",
                       [(scores, 0), (values[slot], 0), (gate, 0),
                        (attn, 0)], a, c.headDim, c.nHeadKV, some)
            }
        }
        gemm(named(ip, "attn_output"), (attn, 0), proj)
        convolve(proj, named(ip, "attn_post_conv"), nil, slot: slot,
                 stream: 2, attnOut, width: n)
        peek("attn_out", slot, attnOut, n)
    }

    private func dense(rows: Int, width: Int, weights: MTLBuffer,
                       at local: Int, _ x: Span, _ out: Span, n: Int,
                       type: GGUFType = .f32) {
        let t = GGUFTensor(name: "attention", dims: [width, rows],
                           type: type, base: weights.contents(),
                           byteCount: rows * width * (type == .f16 ? 2 : 4))
        let tile = exact || !tensors || n <= 32 ? nil
            : TensorKernels.dense(type).flatMap { name in
                try? ctx.pipeline(name)
            }
        if let tile {
            let e = open()
            var a = GemvArgs(woff: UInt64(local), K: UInt32(width),
                             M: UInt32(rows))
            var columns = UInt32(n)
            e.setComputePipelineState(tile)
            e.setBuffer(weights, offset: 0, index: 0)
            e.setBuffer(x.buf, offset: x.off, index: 1)
            e.setBuffer(out.buf, offset: out.off, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
            e.setBytes(&columns, length: 4, index: 4)
            e.setThreadgroupMemoryLength(TensorKernels.threadgroupBytes,
                                         index: 0)
            e.dispatchThreadgroups(
                MTLSize(width: (n + TensorKernels.columns - 1)
                            / TensorKernels.columns,
                        height: (rows + TensorKernels.rows - 1)
                            / TensorKernels.rows, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: tile.threadExecutionWidth
                        * TensorKernels.simdgroups, height: 1, depth: 1))
            if !together { e.memoryBarrier(scope: .buffers) }
        } else {
            let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
            enc.gemm(t, X: x.buf, out: out.buf,
                     off: WeightRef(buf: weights, local: UInt64(local)),
                     N: n, at: MetalEnc.GemmAt(x: x.off, out: out.off),
                     exact: exact)
        }
        if profile != nil { flush("attention products") }
    }

    private func products(slot: Int, layer ip: Int, _ a: A, first: Int,
                          span: Int, last: Int, tokens: Int) {
        let c = cfg
        let hd = c.headDim
        let per = c.nHead / c.nHeadKV
        let rows = per * tokens
        var b = a
        b.a = UInt32(hd)
        b.b = UInt32(c.nHead)
        b.c = UInt32(tokens)
        run("ink_heads", [(q, 0), (byHead, 0)], b, hd, c.nHead, tokens)
        let ring = rings[slot]
        let wrapped = wraps(slot)
        if recent.length < span * c.kvDim * 4 {
            recent = ctx.makeF32(min(capacity, 2 * span) * c.kvDim)
        }
        let direct = !wrapped && !(half && exact)
        let copy = wrapped ? near : recent
        if !direct {
            run("ink_near", [(keys[slot], 0), (copy, 0)],
                A(a: UInt32(hd), b: UInt32(span), c: UInt32(ring),
                  g: UInt32(first), h: UInt32(last)), hd, span, c.nHeadKV)
        }
        let wide = direct && half ? 2 : 4
        group {
            for g in 0..<c.nHeadKV {
                dense(rows: span, width: hd,
                      weights: direct ? keys[slot] : copy,
                      at: (direct ? g * ring + first
                                  : g * span) * hd * wide,
                      (byHead, g * rows * hd * 4),
                      (scores, g * rows * span * 4), n: rows,
                      type: direct && half ? .f16 : .f32)
            }
        }
        var m = a
        m.a = UInt32(span)
        m.b = UInt32(tokens)
        m.g = UInt32(first)
        groups("ink_soft_rows",
               [(scores, 0), (r, 0), file(named(ip, "attn_rel_bias")),
                (sink, 0), (norms, 0)], m, c.nHead * tokens)
        run("ink_window", [(values[slot], 0), (recent, 0)],
            A(a: UInt32(span), c: UInt32(ring), g: UInt32(first),
              h: UInt32(last)), span, c.kvDim)
        group {
            for g in 0..<c.nHeadKV {
                dense(rows: hd, width: span, weights: recent,
                      at: g * hd * span * 4,
                      (scores, g * rows * span * 4),
                      (heard, g * rows * hd * 4), n: rows)
            }
        }
        run("ink_gate", [(heard, 0), (gate, 0), (attn, 0), (norms, 0)], b,
            hd, c.nHead, tokens)
    }

    static func bytes(_ t: GGUFTensor) -> Int {
        t.dims[1] * GGUF.rowByteCount(t.type, t.dims[0])
    }

    private func picked(_ t: GGUFTensor, into out: MTLBuffer)
        -> (view: GGUFTensor, at: (Int) -> Int) {
        let bytes = InklingMetal.bytes(t)
        precondition(bytes % 4 == 0, "\(t.name): \(bytes) B an expert")
        let ref = ctx.window(UInt64(t.base - gguf.map))
        run("ink_chosen", [(ref.buf, 0), (ids, 0), (out, 0)],
            A(a: UInt32(bytes / 4), off: ref.local), bytes / 4,
            cfg.nExpertUsed)
        return (InklingModel.expert(t, 0), { i in i * bytes })
    }

    private func gemv(_ t: GGUFTensor, at local: Int, from weights: MTLBuffer,
                      _ x: Span, _ out: Span) {
        let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
        enc.gemv(t, x: x.buf, out: out.buf,
                 off: WeightRef(buf: weights, local: UInt64(local)),
                 xOffBytes: x.off, outOffBytes: out.off)
        if profile != nil { flush("gemv chosen \(t.type)") }
    }

    private func rows(_ bufs: [Span], _ a: A, _ outputs: Int) {
        if small {
            groups("ink_row_lanes", bufs, a, outputs, cfg.nExpertUsed,
                   count)
        } else {
            run("ink_rows", bufs, a, outputs, cfg.nExpertUsed, count)
        }
    }

    private func experts(layer ip: Int) {
        let c = cfg
        let L = model.layers[ip]
        let n = c.nEmbd
        let used = UInt32(c.nExpertUsed)
        let scaled = L.gateUpScale != nil
        dense(named(ip, "ffn_gate_inp"), (fin, 0), (route, 0))
        let bias = gguf.maybe("blk.\(ip).exp_probs_b.bias")
        let none: Span = (stats, 0)
        run("ink_top",
            [(route, 0), bias.map { b in file(b) } ?? none,
             scaled ? file(gguf.tensor("blk.\(ip).ffn_gate_up_exps.scale"))
                    : none,
             scaled ? file(gguf.tensor("blk.\(ip).ffn_down_exps.scale"))
                    : none,
             (ids, 0), (wts, 0)],
            A(a: UInt32(c.nExpert), b: used, c: bias == nil ? 0 : 1,
              d: scaled ? 1 : 0), c.nExpert, count)
        let situ = A(a: UInt32(c.nFFExp), b: used, x: c.situBeta,
                     y: c.situLinear)
        let wide = 2 * c.nFFExp
        let sorted = count >= InklingMetal.grouping
        if sorted {
            grouped(L, situ)
        } else if L.gateUp.type == .nvfp4 && L.down.type == .nvfp4 {
            let up = ctx.window(UInt64(L.gateUp.base - gguf.map))
            let dn = ctx.window(UInt64(L.down.base - gguf.map))
            rows([(up.buf, 0), (fin, 0), (both, 0), (ids, 0)],
                 A(a: UInt32(n), b: UInt32(wide), c: 0, d: used,
                   e: UInt32(n), off: up.local), wide)
            run("ink_situ", [(both, 0), (wts, 0), (act, 0), (order, 0)],
                situ, c.nFFExp, c.nExpertUsed, count)
            rows([(dn.buf, 0), (act, 0), (down, 0), (ids, 0)],
                 A(a: UInt32(c.nFFExp), b: UInt32(n), c: UInt32(c.nFFExp),
                   d: used, e: used * UInt32(c.nFFExp), off: dn.local), n)
        } else if count == 1 {
            let up = picked(L.gateUp, into: chosen[0])
            group {
                for i in 0..<c.nExpertUsed {
                    gemv(up.view, at: up.at(i), from: chosen[0], (fin, 0),
                         (both, i * wide * 4))
                }
            }
            run("ink_situ", [(both, 0), (wts, 0), (act, 0), (order, 0)],
                situ, c.nFFExp, c.nExpertUsed, count)
            let dn = picked(L.down, into: chosen[1])
            group {
                for i in 0..<c.nExpertUsed {
                    gemv(dn.view, at: dn.at(i), from: chosen[1],
                         (act, i * c.nFFExp * 4), (down, i * n * 4))
                }
            }
        } else {
            flush()
            let chosen = Array(ids.u32(count * c.nExpertUsed))
            for (i, id) in chosen.enumerated() {
                gemv(InklingModel.expert(L.gateUp, Int(id)),
                     (fin, i / c.nExpertUsed * n * 4), (both, i * wide * 4))
            }
            run("ink_situ", [(both, 0), (wts, 0), (act, 0), (order, 0)],
                situ, c.nFFExp, c.nExpertUsed, count)
            for (i, id) in chosen.enumerated() {
                gemv(InklingModel.expert(L.down, Int(id)),
                     (act, i * c.nFFExp * 4), (down, i * n * 4))
            }
        }
        run("ink_sum", [(down, 0), (wts, 0), (fsum, 0), (place, 0)],
            A(a: UInt32(n), b: used, c: sorted ? 1 : 0, x: c.expertScale,
              y: InklingEngine.weightEps), n, count)
    }

    var narrows = true
    static let narrowMost = 64

    private func product(_ t: GGUFTensor, _ x: MTLBuffer, _ out: MTLBuffer,
                         rows: Int, first: Int) {
        let small = narrows && !exact && rows <= InklingMetal.narrowMost
            && t.type == .nvfp4
            ? try? ctx.pipeline("nvfp4_gemm_tensor" + TensorKernels.narrowed)
            : nil
        if let small {
            let e = open()
            let ref = ctx.window(UInt64(t.base - gguf.map))
            var a = GemvArgs(woff: ref.local, K: UInt32(t.dims[0]),
                             M: UInt32(t.dims[1]))
            var columns = UInt32(rows)
            e.setComputePipelineState(small)
            e.setBuffer(ref.buf, offset: 0, index: 0)
            e.setBuffer(x, offset: first * t.dims[0] * 4, index: 1)
            e.setBuffer(out, offset: first * t.dims[1] * 4, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
            e.setBytes(&columns, length: 4, index: 4)
            e.setThreadgroupMemoryLength(TensorKernels.threadgroupBytes,
                                         index: 0)
            e.dispatchThreadgroups(
                MTLSize(width: (rows + TensorKernels.narrow - 1)
                            / TensorKernels.narrow,
                        height: (t.dims[1] + TensorKernels.rows - 1)
                            / TensorKernels.rows, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: small.threadExecutionWidth
                        * TensorKernels.simdgroups, height: 1, depth: 1))
            if !together { e.memoryBarrier(scope: .buffers) }
            if profile != nil { flush("experts \(t.type)") }
            return
        }
        let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
        enc.gemm(t, X: x, out: out,
                 off: ctx.window(UInt64(t.base - gguf.map)), N: rows,
                 at: MetalEnc.GemmAt(x: first * t.dims[0] * 4,
                                     out: first * t.dims[1] * 4),
                 exact: exact)
        if profile != nil { flush("experts \(t.type)") }
    }

    private func sort() -> [Int] {
        let c = cfg
        let pairs = count * c.nExpertUsed
        let chosen = ids.u32(pairs)
        var starts = [Int](repeating: 0, count: c.nExpert + 1)
        for p in 0..<pairs { starts[Int(chosen[p]) + 1] += 1 }
        for e in 0..<c.nExpert { starts[e + 1] += starts[e] }
        var next = starts
        let sortedToPair = order.u32(pairs)
        let pairToSorted = place.u32(pairs)
        for p in 0..<pairs {
            let e = Int(chosen[p])
            sortedToPair[next[e]] = UInt32(p)
            pairToSorted[p] = UInt32(next[e])
            next[e] += 1
        }
        return starts
    }

    private func grouped(_ L: InklingModel.Layer, _ situ: A) {
        let c = cfg
        let n = c.nEmbd
        flush()
        let starts = timed("sort") { sort() }
        let pairs = count * c.nExpertUsed
        let busy = (0..<c.nExpert).filter { e in starts[e + 1] > starts[e] }
        run("ink_gather", [(fin, 0), (order, 0), (gathered, 0)],
            A(a: UInt32(n), b: UInt32(c.nExpertUsed)), n, pairs)
        group {
            for e in busy {
                product(InklingModel.expert(L.gateUp, e), gathered, both,
                        rows: starts[e + 1] - starts[e], first: starts[e])
            }
        }
        var sortedSitu = situ
        sortedSitu.c = 1
        run("ink_situ", [(both, 0), (wts, 0), (act, 0), (order, 0)],
            sortedSitu, c.nFFExp, c.nExpertUsed, count)
        group {
            for e in busy {
                product(InklingModel.expert(L.down, e), act, down,
                        rows: starts[e + 1] - starts[e], first: starts[e])
            }
        }
    }

    private func layer(slot: Int, layer ip: Int, blocks: inout [Int],
                       looped: Bool) {
        let c = cfg
        let all = count * c.nEmbd
        let n = A(a: UInt32(all))
        let full = c.full[ip]
        let scratch = InklingMetal.scratch
        let query = gguf.maybe("blk.\(ip).attn_res_query.weight")
        let queries = query == nil ? 0 : (full ? 3 : 1)
        let distinct = looped || full ? 3 : 1
        let norms = (0..<distinct).map { j in
            full ? ["attn_q_inp_norm", "attn_k_inp_norm",
                    "attn_v_inp_norm"][j] : "attn_norm"
        }
        if let query, !looped, small {
            blend(at(x), blocks + [scratch], file(query), rows: queries,
                  at(inputs), weights: norms.map { norm in
                      file(named(ip, norm))
                  })
        } else {
            if let query {
                mixed(at(x), blocks + [scratch], file(query),
                      rows: queries, at(mixed))
            } else {
                unit(at(x), at(units, scratch), eps: InklingEngine.mixEps)
            }
            var sources = (0..<distinct).map { j in
                query == nil ? at(x) : at(mixed, queries == 3 ? j : 0)
            }
            if looped {
                control((0..<distinct).map { j in
                    (cur: sources[j], kind: j, out: at(steered, j))
                }, layer: ip)
                sources = (0..<distinct).map { j in at(steered, j) }
            }
            group {
                for j in 0..<distinct {
                    unit(sources[j], at(inputs, j),
                         weight: file(named(ip, norms[j])), eps: c.eps)
                }
            }
        }
        attention(slot: slot, layer: ip, distinct: distinct)
        if ip % c.block == 0 {
            group {
                run("ink_copy",
                    [at(units, scratch), at(units, blocks.count)], n, all)
                run("ink_copy", [at(attnOut), at(res)], n, all)
            }
            blocks.append(blocks.count)
        } else {
            run("ink_add", [at(x), at(attnOut), at(res)], n, all)
        }
        peek("ffn_inp", slot, res, c.nEmbd)
        let asked = file(named(ip, "ffn_res_query"))
        let ffnNorm = file(named(ip, "ffn_norm"))
        if looped {
            mixed(at(res), blocks + [scratch], asked, rows: 1, at(fmix))
            control([(cur: at(fmix), kind: 3, out: at(fctl))], layer: ip)
            unit(at(fctl), at(fin), weight: ffnNorm, eps: c.eps)
        } else if small {
            blend(at(res), blocks + [scratch], asked, rows: 1, at(fin),
                  weights: [ffnNorm])
        } else {
            mixed(at(res), blocks + [scratch], asked, rows: 1, at(fmix))
            unit(at(fmix), at(fin), weight: ffnNorm, eps: c.eps)
        }
        experts(layer: ip)
        convolve(fsum, named(ip, "ffn_post_conv"), nil, slot: slot,
                 stream: 3, fconv, width: c.nEmbd)
        peek("ffn_out", slot, fconv, c.nEmbd)
        run("ink_add", [at(res), at(fconv), at(x)], n, all)
        peek("l_out", slot, x, c.nEmbd)
        if let head, let t = head.sources.firstIndex(of: slot) {
            run("ink_copy", [at(x), (head.taps, t * batch * c.nEmbd * 4)],
                n, all)
        }
    }

    func forward(tokens: ArraySlice<Int32>, soft: [[Float]?] = []) {
        autoreleasepool { pass(tokens: tokens, soft: soft) }
    }

    private func embedded(_ token: Int32) -> [Float] {
        var row = [Float](repeating: 0, count: cfg.nEmbd)
        GQ.dequantSpan(model.embed, row: Int(token), from: 0,
                       count: cfg.nEmbd, into: &row)
        return GK.rmsnorm(row, model.embedNorm, cfg.eps)
    }

    private func pass(tokens: ArraySlice<Int32>, soft: [[Float]?]) {
        let c = cfg
        count = tokens.count
        precondition(count > 0 && count <= batch,
                     "a batch of \(count) tokens")
        precondition(pos + count <= capacity,
                     "the context of \(capacity) is full")
        grow(pos + count)
        precondition(pos + count <= size,
                     "the keys did not grow to \(pos + count) rows")
        GPUGate.shared.pace()
        secure(count)
        let all = count * c.nEmbd
        let n = A(a: UInt32(all))
        for (t, token) in tokens.enumerated() {
            let row = (soft.isEmpty ? nil : soft[t]) ?? embedded(token)
            precondition(row.count == c.nEmbd,
                         "a row of \(row.count) floats for \(c.nEmbd)")
            row.withUnsafeBytes { src in
                (staged.contents() + t * src.count)
                    .copyMemory(from: src.baseAddress!, byteCount: src.count)
            }
        }
        run("ink_copy", [(staged, 0), at(x)], n, all)
        var blocks: [Int] = []
        for il in 0..<c.loopStart {
            layer(slot: il, layer: il, blocks: &blocks, looped: false)
        }
        run("ink_copy", [at(x), at(prelude)], n, all)
        let kept = blocks
        for pass in 0..<c.loopCount {
            if pass > 0 {
                run("ink_copy", [at(units, blocks.count - 1),
                                 at(units, InklingMetal.bankBlock)], n, all)
                unit(at(x), at(units, InklingMetal.bankOut),
                     eps: InklingEngine.mixEps)
                run("ink_copy", [at(prelude), at(x)], n, all)
                blocks = kept
            }
            for ip in c.loopStart..<c.loopEnd {
                if pass > 0 {
                    mix([InklingMetal.bankBlock, InklingMetal.bankOut],
                        file(named(ip, "loop_msg_query")), count: 4,
                        at(messages))
                }
                layer(slot: c.slot(pass: pass, layer: ip), layer: ip,
                      blocks: &blocks, looped: pass > 0)
            }
        }
        for il in c.loopEnd..<c.nLayer {
            layer(slot: il, layer: il, blocks: &blocks, looped: false)
        }
        let last = file(gguf.tensor("output_res_query.weight"))
        let norm = file(gguf.tensor("output_norm.weight"))
        if small {
            blend(at(x), blocks + [InklingMetal.scratch], last, rows: 1,
                  at(hidden), weights: [norm])
        } else {
            mixed(at(x), blocks + [InklingMetal.scratch], last, rows: 1,
                  at(fmix))
            unit(at(fmix), at(hidden), weight: norm, eps: c.eps)
        }
        if let head {
            let last = (head.sources.count - 1) * batch * c.nEmbd * 4
            run("ink_copy", [at(hidden), (head.taps, last)], n, all)
            if !trailed { head.commit(rows: count, at: pos) }
        }
        pos += count
        reached = max(reached, pos)
        top = pos
    }

    public func logits() -> [Float] { logits(row: count - 1) }

    var rows: Int { count }

    var split: [String: Double]?

    private func timed<T>(_ part: String, _ body: () -> T) -> T {
        let began = Date()
        let out = body()
        split?[part, default: 0] += Date().timeIntervalSince(began)
        return out
    }

    func logits(row: Int) -> [Float] {
        let last = row * cfg.nEmbd
        gemv(model.output, (hidden, last * 4), (logitsBuf, 0))
        if cfg.softcap > 0 {
            MetalEnc(ctx: ctx, e: open(), concurrent: !together)
                .softcap(x: logitsBuf, n: cfg.nVocab, cap: cfg.softcap)
        }
        flush()
        tap?("result_norm", -1,
             Array(hidden.f32(last + cfg.nEmbd)[last...]))
        return timed("read") { Array(logitsBuf.f32(cfg.nVocab)) }
    }

    public var span: Int {
        max(1, min(width, batch,
                   ctx.matrixUnits ? width : MetalEnc.narrowMax))
    }

    public func resume() { stopSignal.clear() }

    public func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
        flush()
        refusal = pos + ids.count > capacity ? .contextFull : nil
        return refusal == nil
    }

    public func lay(_ ids: [Int32], at i: Int, most: Int,
                    row: (Int, Int32) -> [Float]?) -> Int {
        let n = min(most, ids.count - i)
        let soft = (0..<n).map { j in row(i + j, ids[i + j]) }
        let mark = bookmark()
        var placed = 0
        if grown(n) {
            gpuFault = false
            forward(tokens: ids[i..<(i + n)], soft: soft)
            flush()
            if gpuFault {
                undo(mark)
            } else {
                placed = n
            }
        }
        return placed
    }

    public func close(_ laid: ArraySlice<Int32>, at position: Int) {
        cycleMark = nil
    }

    public func admit(_ rows: Int) -> Bool {
        refusal = pos + rows > capacity ? .contextFull : nil
        return refusal == nil
    }

    public func pick(_ logits: [Float]) -> Int32 {
        timed("pick") { sampled(logits) }
    }

    public func read() -> [Float]? {
        gpuFault = false
        let all = logits()
        return gpuFault ? nil : all
    }

    public func loadLookup(_ l: NgramLookup, stops: Set<Int32> = []) {
        arm(l.longest)
        spool.look.lookup = l
        spool.look.stops = stops
        forget()
    }

    private func arm(_ longest: Int) {
        precondition(longest + 1 < InklingMetal.grouping,
                     "a draft of \(longest) tokens leaves the small batch")
        if longest > armed {
            armed = longest
            rowLogits = ctx.makeF32((longest + 1) * cfg.nVocabPadded)
            trail = past.map { slot in
                slot.map { b in
                    ctx.makeF32((longest + 1) * b.length / 4
                                    / (cfg.taps - 1))
                }
            }
        }
    }

    public func loadHead(path: String, drafts: Int,
                         slack: Int? = nil) throws {
        flush()
        head = try InklingDraftMetal(
            path: path, trunk: self, drafts: drafts,
            slack: slack ?? InklingDraftMetal.slack)
        arm(drafts)
    }

    private func forget() {
        Lookup.clear(&spool.look, at: pos)
        spool.queue = []
        cycleMark = nil
    }

    public func draft(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let head, head.ready(at: pos), pos + head.most + 1 < capacity {
            out = head.draft(anchor: token, count: head.most)
        }
        return out
    }

    private func heads(_ rows: Int) -> [[Float]] {
        let wide = cfg.nVocabPadded
        let out = rowLogits!
        let enc = MetalEnc(ctx: ctx, e: open(), concurrent: !together)
        enc.gemm(model.output, X: hidden, out: out,
                 off: ctx.window(UInt64(model.output.base - gguf.map)),
                 N: rows, exact: rows > narrowed)
        if cfg.softcap > 0 {
            MetalEnc(ctx: ctx, e: open(), concurrent: !together)
                .softcap(x: out, n: rows * wide, cap: cfg.softcap)
        }
        flush()
        let all = out.f32(rows * wide)
        return (0..<rows).map { j in
            Array(all[(j * wide)..<(j * wide + cfg.nVocab)])
        }
    }

    private func keep(_ tokens: Int, after mark: Bookmark) {
        let rows = cfg.taps - 1
        for (slot, old) in mark.past.enumerated() {
            for (stream, before) in old.enumerated() {
                let wide = before.count / rows
                let now = trail[slot][stream].f32(tokens * wide)
                let out = past[slot][stream].f32(rows * wide)
                for j in 0..<rows {
                    let at = j + tokens
                    for c in 0..<wide {
                        out[j * wide + c] = at < rows
                            ? before[at * wide + c]
                            : now[(at - rows) * wide + c]
                    }
                }
            }
        }
        pos = mark.pos + tokens
        top = pos
        head?.truncate(to: pos)
        head?.remark(tap: tokens - 1, at: pos)
    }

    public func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        let mark = snapshot()
        let fed = [token] + drafts
        var out: [Int32]? = nil
        if grown(fed.count) {
            gpuFault = false
            trailed = true
            forward(tokens: fed[...])
            trailed = false
            verifyRows = heads(fed.count)
            if gpuFault {
                undo(mark)
            } else {
                pending = (mark, fed.count)
                out = drafts
            }
        }
        return out
    }

    public func picked(_ k: Int) -> Int32 { sampled(verifyRows[k]) }

    public func keep(_ rows: Int) {
        if let p = pending {
            if rows < p.width { keep(rows, after: p.mark) }
            head?.commit(rows: rows, at: p.mark.pos)
            cycleMark = p.mark
        }
        pending = nil
    }

    public func retract(queued: Int, taken: Int) -> Bool {
        if let mark = cycleMark, queued > 0, pos > mark.pos + taken {
            keep(taken, after: mark)
            if spool.look.end > pos {
                Lookup.rewind(&spool.look, to: max(spool.look.base, pos))
            }
        }
        cycleMark = nil
        return true
    }

    public func single(_ token: Int32) -> [Float]? {
        var out: [Float]? = nil
        cycleMark = nil
        if grown(1) {
            gpuFault = false
            forward(tokens: [token])
            let all = logits()
            if gpuFault {
                undo(nil)
            } else {
                out = all
            }
        }
        return out
    }
}

extension InklingMetal {

    static let stateTag = 0x494E_4B32

    private var wide: Int { half ? 2 : 4 }

    private func live(_ slot: Int) -> Range<Int> {
        (wraps(slot) ? max(0, pos - cfg.window) : 0)..<pos
    }

    private func runs(_ rows: Range<Int>, ring: Int) -> [(at: Int, count: Int)] {
        let first = rows.isEmpty ? 0 : rows.lowerBound % ring
        let head = min(rows.count, ring - first)
        return [(first, head), (0, rows.count - head)].filter { r in
            r.count > 0
        }
    }

    private func pieces(_ slot: Int) -> (keys: [(at: Int, count: Int)],
                                         values: [(at: Int, count: Int)]) {
        let c = cfg
        let ring = rings[slot]
        let parts = runs(live(slot), ring: ring)
        var k: [(at: Int, count: Int)] = []
        var v: [(at: Int, count: Int)] = []
        for head in 0..<c.nHeadKV {
            for part in parts {
                k.append(((head * ring + part.at) * c.headDim * wide,
                          part.count * c.headDim * wide))
            }
        }
        for row in 0..<c.kvDim {
            for part in parts {
                v.append(((row * ring + part.at) * wide, part.count * wide))
            }
        }
        return (k, v)
    }

    private func block(_ b: MTLBuffer,
                       _ parts: [(at: Int, count: Int)]) -> Data {
        var out = Data()
        let total = parts.reduce(0) { sum, part in sum + part.count }
        StateBytes.putInt(&out, total)
        out.reserveCapacity(total + 8)
        for part in parts {
            out.append((b.contents() + part.at)
                .assumingMemoryBound(to: UInt8.self), count: part.count)
        }
        return out
    }

    private func write(_ dir: URL) throws {
        flush()
        let c = cfg
        let url = dir.appendingPathComponent("state")
        let part = dir.appendingPathComponent("state.part")
        FileManager.default.createFile(atPath: part.path, contents: nil)
        let file = try FileHandle(forWritingTo: part)
        var head = Data()
        StateBytes.putHeader(&head)
        for v in [InklingMetal.stateTag, c.slots, c.kvDim, c.window, c.taps,
                  wide, pos] {
            StateBytes.putInt(&head, v)
        }
        for slot in past {
            for b in slot { StateBytes.putRaw(&head, b.contents(), b.length) }
        }
        try file.write(contentsOf: head)
        for slot in 0..<c.slots {
            let parts = pieces(slot)
            try file.write(contentsOf: block(keys[slot], parts.keys))
            try file.write(contentsOf: block(values[slot], parts.values))
        }
        try file.close()
        _ = try FileManager.default.replaceItemAt(url, withItemAt: part)
        try self.head?.write(dir, at: pos)
    }

    private func fill(_ b: MTLBuffer, _ parts: [(at: Int, count: Int)],
                      from r: inout StateBytes.Reader) -> Bool {
        let src = r.bytes()
        let total = parts.reduce(0) { sum, part in sum + part.count }
        var at = 0
        if src.count == total {
            for part in parts {
                _ = memcpy(b.contents() + part.at, src.baseAddress! + at,
                           part.count)
                at += part.count
            }
        }
        return src.count == total
    }

    private func load(_ r: inout StateBytes.Reader) -> Bool {
        let c = cfg
        var same = true
        for v in [InklingMetal.stateTag, c.slots, c.kvDim, c.window, c.taps,
                  wide] {
            same = r.int() == v && same
        }
        let at = r.int()
        same = same && at >= 0 && at <= capacity
        if same {
            grow(at)
            pos = at
            for b in past.flatMap({ slot in slot }) where same {
                let src = r.bytes()
                same = src.count == b.length
                if same {
                    _ = memcpy(b.contents(), src.baseAddress!, b.length)
                }
            }
            for slot in 0..<c.slots where same {
                let parts = pieces(slot)
                same = fill(keys[slot], parts.keys, from: &r)
                    && fill(values[slot], parts.values, from: &r)
            }
        }
        return same
    }

    public func attach(_ dir: URL) throws {
        flush()
        reset()
        let url = dir.appendingPathComponent("state")
        if let data = try? Data(contentsOf: url, options: .mappedIfSafe) {
            let whole = StateBytes.read(data) { r in load(&r) }
            if whole == true {
                reached = pos
                top = pos
                low = slack == Int.max ? 0 : max(0, pos - cfg.window)
                forget()
                if let head, !head.read(dir, at: pos) { reset() }
            } else {
                reset()
            }
        }
    }

    public func flush(_ dir: URL) throws { try write(dir) }

    public func export(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try write(dir)
    }

    public func detach() {
        flush()
        reset()
    }

    public var stateBytes: Int {
        let fixed = past.reduce(0) { sum, slot in
            sum + slot.reduce(0) { part, b in part + b.length }
        }
        return (0..<cfg.slots).reduce(fixed + (head?.stateBytes ?? 0)) {
            sum, slot in sum + 2 * live(slot).count * cfg.kvDim * wide
        }
    }
}

extension InklingMetal: Steps {}
