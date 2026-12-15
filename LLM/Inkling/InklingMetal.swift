import Foundation
import Metal

public final class InklingMetal {

    public struct Bookmark: @unchecked Sendable {
        let pos: Int
        let past: [[[Float]]]
        let mark: [Float]?
    }

    final class Pin {
        let at: Int
        var saved: [MTLBuffer?]?
        var dead = false
        init(at: Int) { self.at = at }
    }

    let model: InklingModel
    public let cfg: InklingConfig
    let ctx: MetalContext
    var serial = false
    lazy var area = ArgArea(ctx)
    private lazy var wires = Wires(ctx: ctx, scratch: InkSlot.count(cfg))
    private lazy var steps = InkBuilder.steps(cfg)
    private lazy var lasting = past.flatMap { slot in slot }
    private var graphs: [Int: Graph] = [:]
    private var ran: Graph?
    private var blocks: [Int: Int] = [:]
    private var frame: GraphFrame?
    private var argued = 0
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
    private var lost = false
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
        self.capacity = capacity
        self.batch = batch
        self.half = half
        width = batch
        let c = m.cfg
        let context = try MetalContext(m.gguf)
        ctx = context
        try context.prewarm(KernelFamily.inkling)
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
        lost = false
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

    private func window(_ pin: Pin, back: Bool) -> Sheet {
        let c = cfg
        let rows = min(c.window, pin.at)
        if pin.saved == nil {
            pin.saved = spare.popLast() ?? (0..<c.slots).map { slot in
                wraps(slot) ? stored(2 * c.window * c.kvDim) : nil
            }
        }
        var s = Sheet.loose(ctx)
        for slot in 0..<c.slots where rows > 0 {
            if let saved = pin.saved?[slot] {
                s.g.kernel(half ? .inkKeepH : .inkKeep,
                           [s.w.whole(keys[slot]), s.w.whole(values[slot]),
                            s.w.whole(saved)],
                           [.k(c.kvDim), .k(c.headDim), .k(rings[slot]),
                            .k(back ? 1 : 0), .k(c.window),
                            .k(pin.at - rows)],
                           grid: .k(c.kvDim), high: .k(rows))
            }
        }
        return s
    }

    private func ran(_ s: Sheet) -> Bool {
        var tries = 0
        flush()
        gpuFault = false
        while tries == 0 || (gpuFault && tries <= GPUGate.retries) {
            if tries > 0 { GPUGate.shared.backoff(tries - 1) }
            gpuFault = false
            upkeep(s)
            flush()
            tries += 1
        }
        return !gpuFault
    }

    private func upkeep(_ s: Sheet) {
        var fr = s.frame(area)
        Verify.clean(s.g, fr, "the upkeep of Inkling")
        argue(s.g.ops.count)
        play(s.g, 0 ..< s.g.ops.count, &fr)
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
        !lost && at <= top && max(0, at - cfg.window) >= low
            && reached - at <= slack
    }

    private func secure(_ count: Int) {
        fresh = []
        for p in pins where !p.dead {
            if p.at > pos {
                p.dead = true
            } else if p.saved == nil, pos + count - p.at > slack {
                if intact(p.at) {
                    upkeep(window(p, back: false))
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
            lost = !ran(window(kept!, back: true))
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
        var s = Sheet.loose(ctx)
        s.g.kernel(half ? .inkGrowH : .inkGrow,
                   [s.w.whole(keys[slot]), s.w.whole(values[slot]),
                    s.w.whole(k), s.w.whole(v)],
                   [.k(c.headDim), .k(rings[slot]), .k(next)],
                   grid: .k(c.kvDim), high: .k(pos))
        return pos == 0 || ran(s)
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

    private var enc: MetalEnc?

    private func coder() -> MetalEnc {
        if enc == nil {
            autoreleasepool {
                cb = ctx.queue.makeCommandBuffer()!
                e = cb!.makeComputeCommandEncoder(dispatchType: .concurrent)!
                enc = MetalEnc(ctx: ctx, e: e!, concurrent: true)
            }
        }
        return enc!
    }

    var profile: [String: Double]?

    func flush(_ what: String? = nil) {
        if let e, let cb {
            e.endEncoding()
            let began = Date()
            cb.commit()
            if !GPUGate.shared.settled([cb], what ?? "inkling", ctx,
                                       touching: [:]) {
                gpuFault = true
            }
            split?["wait", default: 0] += Date().timeIntervalSince(began)
            split?["gpu", default: 0] += cb.gpuEndTime - cb.gpuStartTime
            if let what {
                profile?[what, default: 0] += cb.gpuEndTime - cb.gpuStartTime
            }
        }
        e = nil
        cb = nil
        enc = nil
        argued = 0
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

    private func oldest(_ window: Int, _ base: Int) -> Int {
        window == 0 ? 0 : max(0, pos + base + 1 - window)
    }

    static func bytes(_ t: GGUFTensor) -> Int {
        t.dims[1] * GGUF.rowByteCount(t.type, t.dims[0])
    }

    var narrows = true
    static let narrowMost = 64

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
        timed("embed") {
            for (t, token) in tokens.enumerated() {
                let row = (soft.isEmpty ? nil : soft[t]) ?? embedded(token)
                precondition(row.count == c.nEmbd,
                             "a row of \(row.count) floats for \(c.nEmbd)")
                row.withUnsafeBytes { src in
                    (staged.contents() + t * src.count)
                        .copyMemory(from: src.baseAddress!,
                                    byteCount: src.count)
                }
            }
        }
        charted()
        pos += count
        reached = max(reached, pos)
        top = pos
    }

    private var table: [MTLBuffer] {
        [scores, units, stats, mixScores, mixed, ctrl, steered, inputs, q, k,
         v, kc, vc, r, sink, gate, kTaps, vTaps, attn, proj, attnOut, x,
         staged, prelude, messages, res, fmix, fctl, fin, route, ids, order,
         place, wts, both, act, down, fsum, fconv, hidden, byHead, norms,
         heard, recent, near, gathered, chosen[0], chosen[1], logitsBuf]
    }

    private func chunked(_ vars: inout [Int]) {
        let c = cfg
        let ring = min(capacity, c.window + 2 * batch)
        let whole = (0 ..< c.slots).filter { slot in grows[slot] }
            .map { slot in rings[slot] }.min() ?? 0
        var widest = 0
        for base in stride(from: 0, to: count, by: InklingMetal.chunk) {
            let at = InkVar.chunks(c)
                + InkChunk.each * (base / InklingMetal.chunk)
            let some = min(InklingMetal.chunk, count - base)
            let last = pos + base + some
            vars[at + InkChunk.some] = some
            vars[at + InkChunk.start] = base
            vars[at + InkChunk.last] = last
            for windowed in 0 ..< 2 {
                let kind = at + InkChunk.kinds + InkChunk.kind * windowed
                let reach = last - oldest(windowed * c.window, base)
                let first = last - reach
                let span = (reach + 31) / 32 * 32
                var fits = first + span <= (windowed == 0 ? whole : ring)
                if windowed == 1 && ring < capacity {
                    fits = span * c.kvDim * 4 <= near.length
                }
                let tiled = some > MetalEnc.narrowMax && fits
                vars[kind + InkChunk.tiled] = tiled ? 1 : 0
                vars[kind + InkChunk.looped] = tiled ? 0 : 1
                vars[kind + InkChunk.reach] = reach
                vars[kind + InkChunk.first] = first
                vars[kind + InkChunk.span] = span
                vars[kind + InkChunk.gap] =
                    c.nHead / c.nHeadKV * some * span * 4
                if tiled { widest = max(widest, span) }
            }
        }
        if recent.length < widest * c.kvDim * 4 {
            recent = ctx.makeF32(min(capacity, 2 * widest) * c.kvDim)
        }
    }


    static let argBlock = 80

    var operations: Int {
        graphs.values.reduce(0) { most, g in max(most, g.ops.count) }
    }

    private var regime: Int {
        let wide = count >= InklingMetal.grouping
        var out = count == 1 ? InkRegime.one : 0
        if wide { out |= InkRegime.wide }
        if exact || (!wide && count > narrowed) { out |= InkRegime.sharp }
        if trailed && count > 1 { out |= InkRegime.trailed }
        if trailed { out |= InkRegime.all }
        if trailed && count > narrowed { out |= InkRegime.fine }
        if !tensors { out |= InkRegime.plain }
        if !narrows { out |= InkRegime.broad }
        return out
    }

    private func measured() -> [Int] {
        let c = cfg
        var vars = [Int](repeating: 0, count: InkVar.count(c, batch: batch))
        vars[GraphVar.rows] = count
        vars[GraphVar.base] = pos
        vars[InkVar.reach] = pos + count
        vars[InkVar.near] = pos + count - oldest(c.window, 0)
        for slot in 0 ..< c.slots { vars[InkVar.rings + slot] = rings[slot] }
        if count >= InklingMetal.grouping {
            chunked(&vars)
        } else {
            for t in 0 ..< count { vars[InkVar.has(c) + t] = 1 }
        }
        return vars
    }

    private func prepared() -> Graph {
        let c = cfg
        let regime = self.regime
        let fresh = graphs[regime] == nil
        if fresh {
            graphs[regime] = InkBuilder.build(
                InkParts(model: model, batch: batch, half: half,
                         capacity: capacity,
                         wraps: min(capacity, c.window + 2 * batch)
                             < capacity,
                         trail: trail, heads: rowLogits, taps: head?.taps,
                         sources: head?.sources ?? []), regime, &wires)
            blocks[regime] = graphs[regime]!.ops.filter { op in
                op.kind == .kernel
            }.count
        }
        let g = graphs[regime]!
        argue(blocks[regime]!)
        let vars = measured()
        var bufs = table
        bufs += keys
        bufs += values
        bufs += lasting
        bufs += wires.fixed
        frame = GraphFrame(
            bufs: bufs, tensors: wires.tensors, refs: wires.refs, pools: [],
            vars: vars, area: area, srqs: wires.srqs)
        if fresh {
            let found = Verify.faults(g, frame!)
            for line in found { Diag.shared.report("[graph] " + line) }
            precondition(found.isEmpty, "the graph of Inkling has "
                         + "\(found.count) faults")
        }
        ran = g
        return g
    }

    func argue(_ kernels: Int) {
        let need = kernels * InklingMetal.argBlock
        if argued + need > area.buf.length { flush() }
        argued += need
    }

    private func headed(_ end: Int, row: Int = 0) {
        let g = ran ?? prepared()
        let at = InkMark.each * steps.count + end
        frame!.vars[InkVar.row] = row
        play(g, g.marks[at] ..< g.marks[at + 1])
        flush()
    }

    private func play(_ g: Graph, _ range: Range<Int>) {
        play(g, range, &frame!)
    }

    func play(_ g: Graph, _ range: Range<Int>, _ fr: inout GraphFrame,
              tag: String = "") {
        var at = range.lowerBound
        while at < range.upperBound {
            let stop = profile == nil ? range.upperBound : at + 1
            let next = Runner.resume(g, at ..< stop, coder(), &fr,
                                     serial: serial || profile != nil)
            if next < stop {
                flush()
            } else if profile != nil && g.ops[at].kind != .mark {
                flush(tag + Verify.name(g, g.ops[at]))
            }
            at = next < stop ? next + 1 : next
        }
    }

    private func chart(_ g: Graph, _ step: InkStep, from m: Int) {
        let c = cfg
        let slot = step.slot
        play(g, g.marks[m] ..< g.marks[m + InkMark.scores])
        peek("Qcur", slot, q, c.nHead * c.headDim)
        peek("Kcur", slot, k, c.kvDim)
        peek("Vcur", slot, v, c.kvDim)
        peek("Rcur", slot, r, c.nHead * c.nRel)
        play(g, g.marks[m + InkMark.scores] ..< g.marks[m + InkMark.residual])
        peek("attn_out", slot, attnOut, c.nEmbd)
        play(g, g.marks[m + InkMark.residual] ..< g.marks[m + InkMark.feed])
        peek("ffn_inp", slot, res, c.nEmbd)
        play(g, g.marks[m + InkMark.feed] ..< g.marks[m + InkMark.last])
        peek("ffn_out", slot, fconv, c.nEmbd)
        play(g, g.marks[m + InkMark.last] ..< g.marks[m + InkMark.each])
        peek("l_out", slot, x, c.nEmbd)
    }

    private func charted() {
        let g = prepared()
        play(g, 0 ..< g.marks[0])
        for (i, step) in steps.enumerated() {
            chart(g, step, from: InkMark.each * i)
        }
        let last = InkMark.each * steps.count
        play(g, g.marks[last] ..< g.marks[last + InkEnd.head])
        if let head, !trailed { head.commit(rows: count, at: pos) }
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
        headed(InkEnd.head, row: row)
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
        return admit(ids.count)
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
        refusal = lost ? .stopped : nil
        if pos + rows > capacity { refusal = .contextFull }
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
            graphs = [:]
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
        graphs = [:]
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
        headed(InkEnd.heads)
        let all = rowLogits!.f32(rows * wide)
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

    var verified: [[Float]] { verifyRows }

    public func keep(_ rows: Int) -> Bool {
        if let p = pending {
            if rows < p.width { keep(rows, after: p.mark) }
            head?.commit(rows: rows, at: p.mark.pos)
            cycleMark = p.mark
        }
        pending = nil
        return true
    }

    public func retract(queued: Int, taken: Int) -> Dropped {
        if let mark = cycleMark, queued > 0, pos > mark.pos + taken {
            keep(taken, after: mark)
            if spool.look.end > pos {
                Lookup.rewind(&spool.look, to: max(spool.look.base, pos))
            }
        }
        cycleMark = nil
        return .cleared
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

    private func runs(_ rows: Range<Int>,
                      ring: Int) -> [(at: Int, count: Int)] {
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
