import Foundation
import Metal

public final class QwenMetalEngine {
    let model: QwenModel
    let cfg: QwenConfig
    let ctx: MetalContext
    let pageP: Int

    public private(set) var pos = 0
    private(set) var ropeShift = 0
    public var sampler: Sampler?
    private let stopSignal = MetalStopSignal()
    public func requestStop() { stopSignal.raise() }
    public func shouldStop() -> Bool { stopSignal.raisedNow }

    private var gdnConv: [Int: MTLBuffer] = [:]
    private var gdnRec: [Int: MTLBuffer] = [:]
    private var kvPool: [Int: MetalKVPool] = [:]

    private(set) var mtp: QwenMetalMTP?
    private var specN = 2
    private var bSpecPrev: MTLBuffer?
    private var specBatch: BatchScratch?
    // The GDN rollback ring: `recSlots` copies of every recurrent state, so
    // accepting m tokens is recSlot += m and rejecting costs nothing.
    private var recSlots = 1
    private var recSlot = 0
    public var spool = Spool()
    public var specTurn: SpecTurn { spool.headTurn }
    public var lookTurn: SpecTurn { spool.lookTurn }
    public var recovery: Recovery { .marksWhenHot }
    public var fuses: Bool { mtp != nil && specAligned }
    private var cycle = Cycle()
    private var lookBatch: BatchScratch?
    private var shadows: [MTLBuffer] = []
    private var lookTail: LookTail?
    private var specAligned: Bool {
        mtp.map { d in d.end == pos } ?? false
    }

    private let row: BatchScratch
    private let bLogits: MTLBuffer
    private let fold: FoldBuffers?

    public init(_ model: QwenModel, pageP: Int = 512) throws {
        self.model = model
        cfg = model.cfg
        self.pageP = pageP
        ctx = try MetalContext(model.gguf)
        try ctx.prewarm(KernelFamily.gdn)
        GPUContender.shared.start(ctx)
        wires = Wires(ctx: ctx, scratch: QwenSlot.count)
        let c = cfg
        fold = FoldBuffers(model, ctx)
        row = BatchScratch(ctx: ctx, cfg: c, N: 1)
        bLogits = ctx.makeF32(c.nVocab)
        let pages = MetalKVPool.pagesFor(model.gguf, P: pageP)
        for il in 0..<c.nLayer {
            if c.isRecurrent(il) {
                gdnConv[il] = ctx.makeF32(c.convDim * (c.dConv - 1))
                gdnRec[il] = ctx.makeF32(c.nVHead * c.dState * c.dState)
            } else {
                let pool = MetalKVPool(device: ctx.device, P: pageP,
                                       kvDim: c.headDim * c.nHeadKV,
                                       capacity: pages)
                pool.starved = { [stopSignal] in stopSignal.raise() }
                kvPool[il] = pool
            }
        }
    }

    var stores: [Int: MetalKVPool] {
        var out = kvPool
        if let d = mtp { out[-1] = d.pool }
        return out
    }

    public func attach(_ dir: URL) throws { try Park.attach(self, dir) }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        let at = r.int()
        let shift = r.int()
        let slot = r.int()
        let whole = PagedStore.readSlots(&r, [gdnConv, gdnRec],
                                         slots: recSlots)
        let rows = PagedStore.readLens(&r)
        let origin = r.int()
        if let prev = bSpecPrev {
            r.bytes(into: prev.contents(), count: prev.length)
        } else {
            _ = r.bytes()
        }
        return whole
            ? ParkRows(pos: at, rows: rows, marks: [shift, slot, origin])
            : nil
    }

    func adopt(_ parked: ParkRows?) {
        let marks = parked?.marks ?? [0, 0, 0]
        let at = parked?.pos ?? 0
        if at == 0 { reset() }
        mtp?.adopt(origin: marks[2])
        stopSignal.clear()
        spool.queue = []
        pos = at
        ropeShift = marks[0]
        recSlot = marks[1]
        forget()
    }

    public func export(_ dir: URL) throws { try Park.export(self, dir) }

    func parkHeader() -> Data {
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, pos)
        StateBytes.putInt(&out, ropeShift)
        StateBytes.putInt(&out, 0)
        PagedStore.putSlots(&out, [gdnConv, gdnRec], slot: recSlot,
                            slots: recSlots)
        PagedStore.putLens(&out, stores)
        StateBytes.putInt(&out, mtp?.origin ?? 0)
        if let prev = bSpecPrev {
            StateBytes.putRaw(&out, prev.contents(), prev.length)
        } else {
            StateBytes.putInt(&out, 0)
        }
        return out
    }

    public func flush(_ dir: URL) throws { try Park.flush(self, dir) }

    public func detach() { Park.detach(self) }

    func detached() { reset() }

    public var stateBytes: Int {
        let fixed = (Array(gdnConv.values) + Array(gdnRec.values))
            .reduce(0) { sum, b in
            sum + b.length
        }
        return fixed + PagedStore.bytes(stores)
    }

    public func reset() {
        pos = 0
        ropeShift = 0
        stopSignal.clear()
        for (_, b) in gdnConv { memset(b.contents(), 0, b.length) }
        for (_, b) in gdnRec { memset(b.contents(), 0, b.length) }
        for (_, p) in kvPool { p.truncate(to: 0) }
        recSlot = 0
        spool.queue = []
        lookTail = nil
        mtp?.reset()
        if let prev = bSpecPrev { memset(prev.contents(), 0, prev.length) }
        forget()
    }

    private func forget() { Lookup.clear(&spool.look, at: pos) }

    private func foldRing() {
        if recSlot != 0 {
            for dict in [gdnConv, gdnRec] {
                for (_, b) in dict {
                    let per = b.length / recSlots
                    memcpy(b.contents(), b.contents() + recSlot * per, per)
                }
            }
            recSlot = 0
        }
    }

    private func encodeHead(_ f: MetalEnc, x: MTLBuffer, turned: MTLBuffer,
                            out: MTLBuffer, rows: Int) {
        let head = model.output, n = Val.k(rows), K = head.dims[0]
        var s = Sheet.loose(ctx)
        var fed = Operand(slot: s.w.slot(x), len: .k(rows * K * 4))
        if let fb = fold, let t = fb.fold.transform(head) {
            let to = Operand(slot: s.w.slot(turned), len: fed.len)
            Emit.hadamard(&s.g, &s.w, x: fed, out: to, signs: fb.signs[K]!,
                          K: K, rows: n, block: t.block, inverse: false)
            fed = to
        }
        s.g.gemm(s.w.weight(head), x: fed, out: s.w.whole(out), n: n)
        s.run(f, area, owner: "the Qwen head", serial: serial)
    }

    // The batched forward is built on the simdgroup-matrix GEMM, so it exists
    // only with matrix units; an A13 takes the token-by-token path, plain SIMD.
    var batched: Bool { ctx.matrixUnits }
    // Each chunk re-streams all weights once; capped by activation memory and
    // the serial-over-N GDN scan.
    static let prefillChunk = Flags.int("prefill-chunk") ?? 512
    static let probeChunk = 128
    private var tokenSeconds = 0.0

    private func timedChunk(_ wanted: Int) -> Int {
        var out = wanted
        if let budget = prefillSeconds {
            let fit = tokenSeconds > 0
                ? Int(budget / tokenSeconds)
                : QwenMetalEngine.probeChunk
            out = min(wanted, max(16, fit))
        }
        return out
    }

    private func learn(_ cb: MTLCommandBuffer, tokens: Int) {
        let gpu = cb.gpuEndTime - cb.gpuStartTime
        if gpu > 0, tokens >= 16 { tokenSeconds = gpu / Double(tokens) }
    }

    private var gpuFault = false

    private struct Plan {
        var single = true
        var vision = false
        var cap = 0
        var b: BatchScratch?
        var seed: QwenMTPSeedScratch?
        var pos3: MTLBuffer?
        var soft: SoftPlan?
    }

    private var plan = Plan()
    private var forced: Int?

    public var span: Int { forced ?? defaultChunk }
    public var least: Int { 8 }

    public func resume() { stopSignal.clear() }

    public func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
        lookTail = nil
        gpuFault = false
        plan = Plan()
        plan.single = ids.count <= 1 && soft.isEmpty
        plan.vision = !soft.isEmpty
        if !plan.single {
            foldRing()
            let c = cfg
            let wide = plan.vision ? QwenMetalEngine.prefillChunk
                                   : GPUGate.shared.chunkCap(span)
            plan.cap = min(wide, ids.count)
            plan.b = BatchScratch(ctx: ctx, cfg: c, N: plan.cap)
            plan.seed = mtp.map { _ in
                QwenMTPSeedScratch(ctx: ctx, cfg: c, N: plan.cap)
            }
        }
        if plan.vision { place(ids, soft) }
        return true
    }

    public func close(_ laid: ArraySlice<Int32>, at position: Int) {
        if let soft = plan.soft {
            ropeShift = soft.shift(after: laid.count)
            forget()
        }
        plan = Plan()
    }

    public func read() -> [Float]? {
        gpuFault ? nil : Array(bLogits.f32(cfg.nVocab))
    }

    public func lay(_ ids: [Int32], at i: Int, most: Int,
                    row: (Int, Int32) -> [Float]?) -> Int {
        gpuFault = false
        var placed = 0
        if plan.single {
            _ = forwardLogits(token: Int(ids[i]), pos: pos, seed: true)
            placed = 1
        } else if plan.vision {
            placed = min(most, plan.cap, ids.count - i)
            visionChunk(plan.b!, plan.seed, plan.pos3!, ids, plan.soft!,
                        from: i, N: placed)
        } else {
            let wide = min(most, plan.cap)
            placed = min(forced == nil ? timedChunk(wide) : wide,
                         ids.count - i)
            textChunk(ids, from: i, N: placed)
        }
        if !gpuFault && !plan.vision { pos += placed }
        return gpuFault ? 0 : placed
    }

    private var defaultChunk: Int {
        ctx.matrixUnits
            ? QwenMetalEngine.prefillChunk
            : min(QwenMetalEngine.prefillChunk, MetalEnc.narrowMax)
    }

    public func chunkCost(_ ids: [Int32], from first: Int,
                          want: (Int, Int32, UnsafePointer<Float>) -> Void) {
        let c = cfg
        let n = ids.count
        reset()
        let b = BatchScratch(ctx: ctx, cfg: c, N: n)
        fillIds(b.ids, ids)
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeChunk(f, b, N: n, basePos: 0, pos3: nil, head: false)
        e.endEncoding()
        commitTimed(cb, "ppl.trunk")
        let sub = 64
        let hidden = ctx.makeF32(sub * c.nEmbd)
        let logits = ctx.makeF32(sub * c.nVocab)
        var at = max(first - 1, 0)
        while at < n - 1 {
            let span = min(sub, n - 1 - at)
            let src = b.normed.contents()
                .advanced(by: at * c.nEmbd * MemoryLayout<Float>.stride)
            memcpy(hidden.contents(), src,
                   span * c.nEmbd * MemoryLayout<Float>.stride)
            let hb = ctx.queue.makeCommandBuffer()!
            let he = hb.makeComputeCommandEncoder()!
            encodeHead(MetalEnc(ctx: ctx, e: he), x: hidden, turned: hidden,
                       out: logits, rows: span)
            he.endEncoding()
            commitTimed(hb, "ppl.head")
            let lp = logits.contents().assumingMemoryBound(to: Float.self)
            for j in 0..<span {
                want(at + j, ids[at + j + 1], lp + j * c.nVocab)
            }
            at += span
        }
        pos += n
    }

    public func step(_ token: Int32) -> [Float] {
        let out = forwardLogits(token: Int(token), pos: pos)
        pos += 1
        return out
    }

    public func admit(_ rows: Int) -> Bool {
        gpuFault = false
        return true
    }

    private func cut(at position: Int) {
        for (_, p) in kvPool { p.truncate(to: position) }
        mtp?.cut(at: position)
    }

    public func single(_ token: Int32) -> [Float]? {
        let out = forwardLogits(token: Int(token), pos: pos,
                                seed: mtp != nil && spool.drafting)
        if gpuFault {
            cut(at: pos)
        } else {
            pos += 1
        }
        return gpuFault ? nil : out
    }

    // The drafter loaded but UNUSED: a baseline MTP cannot quietly become.
    public func decodePlain(_ token: Int32) -> Int32 {
        let out = pick(forwardLogits(token: Int(token), pos: pos))
        pos += 1
        return out
    }

    private func keepPrev(_ hidden: MTLBuffer, row: Int) {
        if let prev = bSpecPrev {
            let bytes = cfg.nEmbd * MemoryLayout<Float>.stride
            memcpy(prev.contents(), hidden.contents().advanced(by: row * bytes),
                   bytes)
        }
    }

    private func encodeDrafterRow(_ f: MetalEnc, token: Int, pos: Int) {
        if let d = mtp, let prev = bSpecPrev {
            if d.end != pos { d.reorigin(at: pos) }
            d.encodeRow(f, token: token, hidden: prev,
                        ropePos: pos + ropeShift)
        }
    }

    private func encodeDrafterInput(_ f: MetalEnc, x: MTLBuffer, N: Int,
                                    _ s: QwenMTPSeedScratch?) {
        if let d = mtp, let s { d.encodeSeedInput(f, x: x, N: N, s) }
    }

    private func encodeDrafterSeed(_ f: MetalEnc, hidden: MTLBuffer, N: Int,
                                   basePos: Int, pos3: MTLBuffer? = nil,
                                   _ s: QwenMTPSeedScratch?) {
        if let d = mtp, let prev = bSpecPrev, let s {
            if d.end != basePos { d.reorigin(at: basePos) }
            d.encodeSeed(f, hidden: hidden, prev: prev, N: N,
                         basePos: basePos + ropeShift, pos3: pos3, s)
        }
    }

    func prefillBatch(_ ids: [Int32], chunk: Int) -> Int32 {
        forced = chunk
        let out = Feed.run(self, ids, soft: []) { _ in nil }
        forced = nil
        return out
    }

    private func textChunk(_ ids: [Int32], from i: Int, N: Int) {
        let b = plan.b!
        let basePos = pos
        fillIds(b.ids, Array(ids[i ..< i + N]))
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeChunk(f, b, N: N, basePos: basePos, pos3: nil, part: .lead)
        encodeDrafterInput(f, x: b.x, N: N, plan.seed)
        encodeChunk(f, b, N: N, basePos: basePos, pos3: nil, part: .rest)
        encodeDrafterSeed(f, hidden: b.normed, N: N, basePos: basePos,
                          plan.seed)
        e.endEncoding()
        commitTimed(cb, "prefillBatch")
        if !gpuFault {
            learn(cb, tokens: N)
            keepPrev(b.normed, row: N - 1)
        }
    }

    private lazy var area = ArgArea(ctx)
    private var graphs: [Int: Graph] = [:]
    private var wires: Wires
    private var wired = 0

    private func unwire() {
        graphs = [:]
        wires = Wires(ctx: ctx, scratch: QwenSlot.count)
        wired += 1
    }

    private func graph(_ regime: QwenRegime) -> Graph {
        if graphs[regime.key] == nil {
            graphs[regime.key] = QwenBuilder.build(
                QwenParts(model: model, fold: fold, conv: gdnConv,
                          rec: gdnRec, pools: kvPool, sums: imatrix,
                          outers: hessian),
                regime, &wires)
            wired += 1
        }
        return graphs[regime.key]!
    }

    private enum Part {
        case whole, lead, rest
        case layer(Int)
    }

    private func range(_ g: Graph, _ part: Part) -> Range<Int> {
        let first = g.layer(0).lowerBound
        var out = 0 ..< g.ops.count
        switch part {
        case .whole: break
        case .lead: out = 0 ..< first
        case .rest: out = first ..< g.ops.count
        case .layer(let il): out = g.layer(il)
        }
        return out
    }

    private func bound(_ b: BatchScratch, _ pos3: MTLBuffer?) -> [MTLBuffer] {
        b.table + [pos3 ?? ctx.makeU32(3 * b.cap), bLogits, b.ids,
                   b.wide ?? bLogits, b.pick ?? b.ids] + wires.fixed
    }

    private func encodeChunk(_ f: MetalEnc, _ b: BatchScratch, N: Int,
                             basePos: Int, pos3: MTLBuffer?,
                             head: Bool = true, all: Bool = false,
                             ring: StateRing = .inPlace,
                             part: Part = .whole) {
        let g = graph(QwenRegime(
            one: N == 1, picture: pos3 != nil,
            ringed: ring.slots != 1 || ring.slot0 != 0, head: head,
            all: all, embed: pos3 == nil))
        let box = b.frame
        if box.wired != wired {
            box.bufs = bound(b, pos3)
            box.wired = wired
            let found = graphs.filter { key, _ in
                b.wide != nil || !QwenRegime(key: key).all
            }.values.flatMap { each in
                Verify.faults(each, framed(b, [b.cap, 0, 0, 0, recSlots]))
            }
            for line in found { Diag.shared.report("[graph] " + line) }
            precondition(found.isEmpty, "the graph of the Qwen engine has "
                         + "\(found.count) faults")
        }
        if let pos3, box.bufs[QwenSlot.pos3] !== pos3 {
            box.bufs[QwenSlot.pos3] = pos3
        }
        Runner.run(g, range(g, part), f,
                   framed(b, [N, basePos, basePos + ropeShift, ring.slot0,
                              ring.slots]),
                   serial: serial)
    }

    var serial = false

    private func framed(_ b: BatchScratch, _ vars: [Int]) -> GraphFrame {
        GraphFrame(bufs: b.frame.bufs, tensors: wires.tensors,
                   refs: wires.refs, pools: wires.pools, vars: vars,
                   area: area, srqs: wires.srqs)
    }

    func graphReport(rows: Int) -> (ops: Int, faults: [String],
                                    spare: [String]) {
        var out = (ops: 0, faults: [String](), spare: [String]())
        let b = BatchScratch(ctx: ctx, cfg: cfg, N: rows, verify: true)
        for key in 0 ..< QwenRegime.keys
        where (key & 1 == 1) == (rows == 1) {
            let g = graph(QwenRegime(key: key))
            b.frame.bufs = bound(b, nil)
            let frame = framed(b, [rows, 0, 0, 0, max(recSlots, 2)])
            out.ops += g.ops.count
            out.faults += Verify.faults(g, frame)
            out.spare += Verify.spare(g, frame)
        }
        return out
    }

    public var visionMerge: Int?

    public var softTokens: Bool { visionMerge != nil && batched }

    public func extend(_ ids: [Int32], softAt: (Int32) -> [Float]?) -> Int32 {
        precondition(false, "a Qwen soft row needs the grid of its span")
        return extend(ids)
    }

    public func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32 {
        Feed.run(self, ids, soft: soft) { _ in nil }
    }

    private func place(_ ids: [Int32], _ soft: [SoftSpan]) {
        let made = SoftPlan(ids, soft, merge: visionMerge ?? 1, base: pos,
                            shift: ropeShift)
        plan.soft = made
        ropeShift = made.shift
        plan.pos3 = ctx.device.makeBuffer(length: plan.cap * 3 * 4,
                                          options: .storageModeShared)!
    }

    private func visionChunk(_ b: BatchScratch, _ seed: QwenMTPSeedScratch?,
                             _ pos3Buf: MTLBuffer, _ ids: [Int32],
                             _ plan: SoftPlan, from i: Int, N: Int) {
        let c = cfg
        let basePos = pos
        let xp = b.x.contents().assumingMemoryBound(to: Float.self)
        for k in 0..<N {
            let g = i + k
            if let row = plan.feature(g, width: c.nEmbd) {
                row.withUnsafeBufferPointer { fp in
                    _ = memcpy(xp + k * c.nEmbd, fp.baseAddress!,
                               c.nEmbd * 4)
                }
            } else {
                var row = [Float](repeating: 0, count: c.nEmbd)
                row.withUnsafeMutableBufferPointer { rb in
                    QB.dequant(model.tokEmbd, row: Int(ids[g]),
                               count: c.nEmbd, into: rb.baseAddress!)
                }
                Hadamard.gathered(&row, model.tokEmbd, model.hadamard)
                row.withUnsafeBufferPointer { rb in
                    _ = memcpy(xp + k * c.nEmbd, rb.baseAddress!, c.nEmbd * 4)
                }
            }
        }
        let pp = pos3Buf.contents().assumingMemoryBound(to: Int32.self)
        for k in 0..<N {
            let p = plan.places[i + k]
            pp[k * 3] = p.0
            pp[k * 3 + 1] = p.1
            pp[k * 3 + 2] = p.2
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeDrafterInput(f, x: b.x, N: N, seed)
        encodeChunk(f, b, N: N, basePos: basePos, pos3: pos3Buf)
        encodeDrafterSeed(f, hidden: b.normed, N: N, basePos: basePos,
                          pos3: pos3Buf, seed)
        e.endEncoding()
        commitTimed(cb, "prefillVision")
        if !gpuFault {
            pos += N
            keepPrev(b.normed, row: N - 1)
        }
    }

    public struct Bookmark: @unchecked Sendable {
        let pos: Int
        let ropeShift: Int
        let recSlot: Int
        let conv: [Int: [Float]]
        let rec: [Int: [Float]]
        let kv: [Int: MetalKVPool.Snapshot]
        let drafter: MetalKVPool.Snapshot?
        let specOrigin: Int
        let prev: [Float]
    }

    public func bookmark() -> Bookmark {
        var conv: [Int: [Float]] = [:], rec: [Int: [Float]] = [:]
        var kv: [Int: MetalKVPool.Snapshot] = [:]
        for (il, b) in gdnConv { conv[il] = Array(b.f32(b.length / 4)) }
        for (il, b) in gdnRec { rec[il] = Array(b.f32(b.length / 4)) }
        for (il, p) in kvPool { kv[il] = p.snapshot() }
        return Bookmark(pos: pos, ropeShift: ropeShift, recSlot: recSlot,
                        conv: conv, rec: rec, kv: kv,
                        drafter: mtp?.snapshot(),
                        specOrigin: mtp?.origin ?? 0,
                        prev: bSpecPrev.map { b in Array(b.f32(cfg.nEmbd)) }
                            ?? [])
    }

    public func restore(_ b: Bookmark) {
        pos = b.pos
        ropeShift = b.ropeShift
        recSlot = b.recSlot
        spool.queue = []
        lookTail = nil
        for (il, a) in b.conv { copyIn(a, gdnConv[il]!) }
        for (il, a) in b.rec { copyIn(a, gdnRec[il]!) }
        for (il, s) in b.kv { kvPool[il]!.restore(s) }
        if let d = mtp {
            if let s = b.drafter {
                d.restore(s, origin: b.specOrigin)
            } else {
                d.reorigin(at: b.specOrigin)
            }
        }
        if let prev = bSpecPrev {
            if b.prev.count == cfg.nEmbd {
                copyIn(b.prev, prev)
            } else {
                memset(prev.contents(), 0, prev.length)
            }
        }
        Lookup.rewind(&spool.look, to: b.pos)
    }

    private var slots = Slots<Bookmark>()

    public func mark() -> Int { slots.put(bookmark()) }

    public func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }

    public func hold(_ kept: [Int]) { slots.keep(kept) }

    public func restorable(_ slot: Int) -> Bool { slots.get(slot) != nil }

    public func drop(_ slot: Int) { slots.drop(slot) }

    public func shifted(_ slot: Int, keep: Int, count: Int) -> Bool {
        let moved = slots.get(slot).flatMap { b in
            shifted(b, keep: keep, count: count)
        }
        if let moved { slots.set(slot, moved) }
        return moved != nil
    }

    public func shift(keep: Int, count: Int) -> Bool {
        let fits = ropeShift == 0 && spool.queue.isEmpty && count > 0
            && keep >= 0 && keep + count <= pos
        return fits && moveRows(keep: keep, count: count)
    }

    private func moveRows(keep: Int, count: Int) -> Bool {
        let c = cfg
        let drafter = mtp.flatMap { d in
            d.origin == 0 && d.pool.len >= keep + count ? d.pool : nil
        }
        let moved = Array(kvPool.values) + (drafter.map { p in [p] } ?? [])
        let widest = moved.map { p in p.len - keep - count }.max() ?? 0
        let rope = KVRope(kvDim: c.headDim * c.nHeadKV, headDim: c.headDim,
                          nRot: c.nRot, base: c.ropeBase)
        gpuFault = false
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        if let scratch = moved.first?.shiftScratch(rows: widest) {
            MetalKVPool.encodeShift(f, moved, keep: keep, count: count,
                                    rope: rope, scratch: scratch, area)
        }
        e.endEncoding()
        commitTimed(cb, "kvShift")
        if !gpuFault {
            for pool in moved { pool.truncate(to: pool.len - count) }
            pos -= count
            if drafter == nil { mtp?.reorigin(at: pos) }
            lookTail = nil
            forget()
        }
        return !gpuFault
    }

    public func shifted(_ b: Bookmark, keep: Int, count: Int) -> Bookmark? {
        var out: Bookmark? = nil
        if b.ropeShift == 0 && b.pos >= keep + count {
            var kv: [Int: MetalKVPool.Snapshot] = [:]
            for (il, s) in b.kv {
                kv[il] = kvPool[il]!.snapshot(at: s.len - count)
            }
            out = Bookmark(pos: b.pos - count, ropeShift: 0,
                           recSlot: b.recSlot, conv: b.conv, rec: b.rec,
                           kv: kv, drafter: nil, specOrigin: b.pos - count,
                           prev: b.prev)
        }
        return out
    }

    private func copyIn(_ a: [Float], _ b: MTLBuffer) {
        a.withUnsafeBytes { raw in
            _ = memcpy(b.contents(), raw.baseAddress!, raw.count)
        }
    }

    // A greedy turn already has its answer from argmax_rows, so the row never
    // crosses to the host; a sampled one needs the whole distribution.
    private func pickRow(_ row: UnsafePointer<Float>, gpu: Int32) -> Int32 {
        var out = gpu
        if sampler != nil {
            out = pick(Array(UnsafeBufferPointer(start: row,
                                                 count: cfg.nVocab)))
        }
        return out
    }

    public func pick(_ logits: [Float]) -> Int32 {
        gpuFault ? 0 : sampled(logits)
    }

    static let timing = Flags.on("metal-timing")

    private func stage(token: Int) {
        foldRing()
        fillIds(row.ids, [Int32(token)])
    }

    private var imatrix: [String: MTLBuffer] = [:]
    private var imatrixWidth: [String: Int] = [:]

    public func imatrixSums() -> [String: [Float]] {
        var out: [String: [Float]] = [:]
        for (k, b) in imatrix { out[k] = Array(b.f32(imatrixWidth[k]!)) }
        return out
    }

    public func collectImatrix() {
        let c = cfg
        for il in 0..<c.nLayer {
            var sites = ["l\(il).in": c.nEmbd, "l\(il).post": c.nEmbd,
                         "l\(il).ffn_down": c.nFF]
            if c.isRecurrent(il) {
                sites["l\(il).ssm_out"] = c.valueDim
            } else {
                sites["l\(il).attn_out"] = c.headDim * c.nHead
            }
            for (name, n) in sites {
                let b = ctx.makeF32(n)
                memset(b.contents(), 0, b.length)
                imatrix[name] = b
                imatrixWidth[name] = n
            }
        }
        unwire()
    }

    private var hessian: [String: MTLBuffer] = [:]

    static let wideHessian = Flags.on("hess-wide")

    public func collectHessians(from lo: Int, upto hi: Int) {
        let c = cfg
        for il in lo..<min(hi, c.nLayer) {
            var sites = ["in": c.nEmbd, "post": c.nEmbd]
            if QwenMetalEngine.wideHessian { sites["ffn_down"] = c.nFF }
            if c.isRecurrent(il) {
                sites["ssm_out"] = c.valueDim
            } else {
                sites["attn_out"] = c.headDim * c.nHead
            }
            for (site, n) in sites {
                let b = ctx.device.makeBuffer(
                    length: n * n * MemoryLayout<Float>.stride,
                    options: .storageModeShared)!
                memset(b.contents(), 0, b.length)
                hessian["l\(il).\(site)"] = b
            }
        }
        unwire()
    }

    public func hessianNames() -> [String] { Array(hessian.keys).sorted() }

    public func hessianBytes(_ name: String) -> Data {
        let b = hessian[name]!
        return Data(bytes: b.contents(), count: b.length)
    }

    public func tapLayers(token: Int) -> [[Float]] {
        let c = cfg
        var out: [[Float]] = []
        let cb0 = ctx.queue.makeCommandBuffer()!
        let e0 = cb0.makeComputeCommandEncoder()!
        let f0 = MetalEnc(ctx: ctx, e: e0)
        stage(token: token)
        encodeChunk(f0, row, N: 1, basePos: pos, pos3: nil, head: false,
                    part: .lead)
        e0.endEncoding()
        commitTimed(cb0, "tap.embed")
        out.append(Array(row.x.f32(c.nEmbd)))
        for il in 0..<c.nLayer {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            encodeChunk(MetalEnc(ctx: ctx, e: e), row, N: 1, basePos: pos,
                        pos3: nil, head: false, part: .layer(il))
            e.endEncoding()
            commitTimed(cb, "tap.l\(il)")
            out.append(Array(row.x.f32(c.nEmbd)))
        }
        pos += 1
        return out
    }

    private func rowPass(token: Int, pos: Int, seed: Bool, head: Bool,
                         _ tag: String) {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        if seed { encodeDrafterRow(f, token: token, pos: pos) }
        stage(token: token)
        encodeChunk(f, row, N: 1, basePos: pos, pos3: nil, head: head)
        e.endEncoding()
        commitTimed(cb, tag)
        if !gpuFault { keepPrev(row.normed, row: 0) }
    }

    @discardableResult
    func forward(token: Int, pos: Int, seed: Bool = false) -> MTLBuffer {
        rowPass(token: token, pos: pos, seed: seed, head: false, "forward")
        return row.normed
    }

    func forwardLogits(token: Int, pos: Int, seed: Bool = false) -> [Float] {
        rowPass(token: token, pos: pos, seed: seed, head: true,
                "forward+head")
        return Array(bLogits.f32(cfg.nVocab))
    }

    public func profileDecode(_ token: Int32)
        -> [(kernel: String, tensor: String, bytes: Int, ms: Double)] {
        let prof = GPUProfile(ctx: ctx)
        let f = MetalEnc(ctx: ctx, profile: prof)
        stage(token: Int(token))
        encodeChunk(f, row, N: 1, basePos: pos, pos3: nil)
        prof.close(f.sync)
        pos += 1
        return prof.rows.map { r in
            (kernel: r.kernel, tensor: r.tensor, bytes: r.bytes, ms: r.ms)
        }
    }

    private func commitTimed(_ cb: MTLCommandBuffer, _ tag: String) {
        if !GPUGate.shared.submit(cb, tag, ctx, touching: stores,
                                  timing: QwenMetalEngine.timing) {
            gpuFault = true
        }
    }

    public var mtpReady: Bool { mtp != nil }

    public func drainGPUSeconds() -> Double { ctx.clock.drain() }
    public var gpuSeconds: Double { ctx.clock.elapsed }

    // The ring is (drafts + 2) copies of every recurrent state, so the check
    // is against THIS machine: a phone declines what a Mac takes.
    static let ringShare = Flags.double("mtp-ring-share") ?? 0.05

    public func loadMTP(drafts: Int = 2) {
        if let w = model.mtp, mtp == nil, drafts > 0, batched,
           ringFits(drafts) {
            let c = cfg
            let width = drafts + 1
            specN = drafts
            let drafter = QwenMetalMTP(model, w, ctx: ctx, pageP: pageP)
            drafter.pool.starved = { [stopSignal] in stopSignal.raise() }
            mtp = drafter
            let prev = ctx.makeF32(c.nEmbd)
            memset(prev.contents(), 0, prev.length)
            bSpecPrev = prev
            specBatch = BatchScratch(ctx: ctx, cfg: c, N: width, verify: true)
            recSlots = width + 1
            recSlot = 0
            for il in 0..<c.nLayer where c.isRecurrent(il) {
                gdnConv[il] = ctx.makeF32(
                    recSlots * c.convDim * (c.dConv - 1))
                gdnRec[il] = ctx.makeF32(
                    recSlots * c.nVHead * c.dState * c.dState)
            }
            unwire()
            Diag.shared.report(.load, "[mtp] ON: metal drafter, "
                + "n=\(drafts), "
                + "\(recSlots) state slots")
        } else if model.mtp != nil, drafts > 0, !batched {
            Diag.shared.report(.load,
                               "[mtp] OFF: the verify needs matrix units")
        } else if model.mtp != nil, drafts > 0, !ringFits(drafts) {
            Diag.shared.report(.load, "[mtp] OFF: the "
                + "\(drafts + 2)-slot ring needs "
                + "\(ringBytes(drafts) / 1_048_576) MB, over "
                + "\(Int(QwenMetalEngine.ringShare * 100))% of this machine")
        }
    }

    private func ringBytes(_ drafts: Int) -> Int {
        let c = cfg
        let per = c.convDim * (c.dConv - 1) + c.nVHead * c.dState * c.dState
        var layers = 0
        for il in 0..<c.nLayer where c.isRecurrent(il) { layers += 1 }
        return (drafts + 2) * per * layers * MemoryLayout<Float>.stride
    }

    private func ringFits(_ drafts: Int) -> Bool {
        QwenMetalEngine.ringFits(ringBytes(drafts), ram: Machine.memory,
                                 share: QwenMetalEngine.ringShare)
    }

    static func ringFits(_ bytes: Int, ram: Int, share: Double) -> Bool {
        Double(bytes) < Double(ram) * share
    }

    private struct Cycle {
        var p0 = 0
        var fed: [Int32] = []
        var fused = false
        var slot0 = 0
        var mtpBase = 0
    }

    private func fused(_ token: Int32) {
        let d = mtp!
        let b = specBatch!
        let idsBuf = b.ids
        let p0 = pos
        let width = specN + 1
        cycle = Cycle(p0: p0, fed: [], fused: true, slot0: recSlot,
                      mtpBase: d.cached)
        fillIds(idsBuf, [token] + [Int32](repeating: 0, count: specN))
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        d.encodeDrafts(f, token: Int(token), prev: bSpecPrev!, ids: idsBuf,
                       count: specN, ropePos: p0 + ropeShift)
        encodeChunk(f, b, N: width, basePos: p0, pos3: nil, all: true,
                    ring: StateRing(slot0: recSlot, slots: recSlots))
        e.endEncoding()
        commitTimed(cb, "spec.fused")
        let ip = idsBuf.contents().assumingMemoryBound(to: Int32.self)
        cycle.fed = (0..<width).map { k in ip[k] }
    }

    public func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        if drafts.isEmpty {
            fused(token)
        } else {
            looked(token, drafts)
        }
        if gpuFault { cut(at: cycle.p0) }
        return gpuFault ? nil : Array(cycle.fed.dropFirst())
    }

    public func picked(_ k: Int) -> Int32 {
        let b = cycle.fused ? specBatch! : lookBatch!
        let lg = b.wide!
        let picks = b.pick!
        let lp = lg.contents().assumingMemoryBound(to: Float.self)
        let gp = picks.contents().assumingMemoryBound(to: Int32.self)
        return pickRow(lp + k * cfg.nVocab, gpu: gp[k])
    }

    public func keep(_ m: Int) -> Bool {
        let p0 = cycle.p0
        let fed = cycle.fed
        let width = fed.count
        var whole = true
        if cycle.fused {
            recSlot = (recSlot + m) % recSlots
            if m < width {
                for (_, p) in kvPool { p.truncate(to: p0 + m) }
            }
            pos = p0 + m
            maintainMTP(mtp!, bSpecPrev!, specBatch!, fed,
                        from: cycle.mtpBase, at: p0, count: m)
            keepPrev(specBatch!.normed, row: m - 1)
            lookTail = LookTail(p0: p0, fed: Array(fed.prefix(m)),
                                slot: cycle.slot0, fused: true)
        } else {
            if m < width {
                whole = rollBack(Array(fed.prefix(m)), at: p0,
                                 slot: cycle.slot0)
            } else {
                recSlot = (recSlot + width) % recSlots
                pos = p0 + width
            }
            if whole {
                follow(fed, count: m)
            } else {
                cut(at: p0)
                recSlot = cycle.slot0
                pos = p0
                lookTail = nil
            }
        }
        return whole
    }

    private func follow(_ fed: [Int32], count m: Int) {
        if let d = mtp, let prev = bSpecPrev {
            redraft(d, prev, lookBatch!, fed, from: cycle.mtpBase,
                    at: cycle.p0, count: m)
        }
        keepPrev(lookBatch!.normed, row: m - 1)
        lookTail = LookTail(p0: cycle.p0, fed: Array(fed.prefix(m)),
                            slot: cycle.slot0, fused: false)
    }

    // Rebuilds the drafter's KV over the committed tokens from the BASE
    // hiddens; draft 0 already wrote row `base` from this `prev`.
    private func maintainMTP(_ d: QwenMetalMTP, _ prev: MTLBuffer,
                             _ b: BatchScratch, _ fed: [Int32], from base: Int,
                             at p0: Int, count m: Int) {
        let c = cfg
        d.truncate(to: base + 1)
        if m > 1 {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
            let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
            let stride = MemoryLayout<Float>.stride
            for j in 1 ..< m {
                d.encodeRow(f, token: Int(fed[j]), hidden: b.normed,
                            hiddenOffBytes: (j - 1) * c.nEmbd * stride,
                            ropePos: p0 + ropeShift + j)
            }
            e.endEncoding()
            commitTimed(cb, "spec.maintain")
        }
    }


    public func loadLookup(_ l: NgramLookup, stops: Set<Int32> = []) {
        if batched {
            let width = l.longest + 1
            spool.look.lookup = l
            spool.look.stops = stops
            lookBatch = BatchScratch(ctx: ctx, cfg: cfg, N: width,
                                     verify: true)
            forget()
            Diag.shared.report(.load, "[lookup] ON: match \(l.match), "
                + "drafts \(l.shortest) to \(l.longest)")
        } else {
            Diag.shared.report(.load, "[lookup] OFF: needs matrix units")
        }
    }

    private func looked(_ token: Int32, _ drafts: [Int32]) {
        let p0 = pos
        let fed = [token] + drafts
        let width = fed.count
        let b = lookBatch!
        let slot0 = recSlot
        cycle = Cycle(p0: p0, fed: fed, fused: false, slot0: slot0,
                      mtpBase: mtp?.cached ?? 0)
        fillIds(b.ids, fed)
        let cb = ctx.queue.makeCommandBuffer()!
        encodeShadow(cb, slot: slot0, saving: true)
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeChunk(f, b, N: width, basePos: p0, pos3: nil, all: true,
                    ring: StateRing(slot0: slot0, slots: recSlots))
        e.endEncoding()
        commitTimed(cb, "lookup.verify")
    }

    private func redraft(_ d: QwenMetalMTP, _ prev: MTLBuffer,
                         _ b: BatchScratch, _ fed: [Int32], from base: Int,
                         at p0: Int, count m: Int) {
        let c = cfg
        if d.origin + base == p0 {
            d.truncate(to: base)
        } else {
            d.reorigin(at: p0)
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        let stride = MemoryLayout<Float>.stride
        var j = 0
        while j < m {
            let row = j == 0 ? 0 : (j - 1) * c.nEmbd * stride
            d.encodeRow(f, token: Int(fed[j]),
                        hidden: j == 0 ? prev : b.normed,
                        hiddenOffBytes: row, ropePos: p0 + ropeShift + j)
            j += 1
        }
        e.endEncoding()
        commitTimed(cb, "lookup.redraft")
    }

    private func fillIds(_ buf: MTLBuffer, _ ids: [Int32]) {
        buf.contents().withMemoryRebound(to: Int32.self, capacity: ids.count) {
            p in
            for k in 0..<ids.count { p[k] = ids[k] }
        }
    }

    private func rollBack(_ ids: [Int32], at p0: Int, slot: Int) -> Bool {
        gpuFault = false
        for (_, p) in kvPool { p.truncate(to: p0) }
        recSlot = slot
        replayChunk(ids, lookBatch!, at: p0)
        return !gpuFault
    }

    private func unwind(_ t: LookTail, keep: Int) {
        for (_, p) in kvPool { p.truncate(to: t.p0 + keep) }
        recSlot = (t.slot + keep) % recSlots
        pos = t.p0 + keep
        keepPrev(specBatch!.normed, row: keep - 1)
    }

    public func retract(queued: Int, taken: Int) -> Dropped {
        var left = Dropped.kept
        if let t = lookTail, queued > 0, queued < t.fed.count,
           t.p0 + t.fed.count == pos {
            let keep = t.fed.count - queued
            var whole = true
            if t.fused {
                unwind(t, keep: keep)
            } else {
                whole = rollBack(Array(t.fed.prefix(keep)), at: t.p0,
                                 slot: t.slot)
                keepPrev(lookBatch!.normed, row: keep - 1)
            }
            if let d = mtp { d.truncate(to: max(0, d.cached - queued)) }
            Lookup.rewind(&spool.look,
                          to: max(spool.look.base, spool.look.end - queued))
            left = whole ? .cleared : .torn
        }
        lookTail = nil
        return left
    }

    private func shadowsFit() -> [MTLBuffer] {
        let ring = ringBuffers
        let fits = shadows.count == ring.count
            && zip(shadows, ring).allSatisfy { s, b in
                s.length == b.length / recSlots
            }
        if !fits {
            shadows = ring.map { b in
                ctx.device.makeBuffer(length: b.length / recSlots,
                                      options: .storageModePrivate)!
            }
        }
        return shadows
    }

    private var ringBuffers: [MTLBuffer] {
        (0..<cfg.nLayer).flatMap { il in
            [gdnConv[il], gdnRec[il]].compactMap { b in b }
        }
    }

    private func encodeShadow(_ cb: MTLCommandBuffer, slot: Int,
                              saving: Bool) {
        let blit = cb.makeBlitCommandEncoder()!
        for (b, s) in zip(ringBuffers, shadowsFit()) {
            let at = slot * s.length
            if saving {
                blit.copy(from: b, sourceOffset: at, to: s,
                          destinationOffset: 0, size: s.length)
            } else {
                blit.copy(from: s, sourceOffset: 0, to: b,
                          destinationOffset: at, size: s.length)
            }
        }
        blit.endEncoding()
    }

    private func replayChunk(_ ids: [Int32], _ b: BatchScratch, at p0: Int) {
        let n = ids.count
        fillIds(b.ids, ids)
        let cb = ctx.queue.makeCommandBuffer()!
        encodeShadow(cb, slot: recSlot, saving: false)
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeChunk(f, b, N: n, basePos: p0, pos3: nil, head: false,
                    ring: StateRing(slot0: recSlot, slots: recSlots))
        e.endEncoding()
        commitTimed(cb, "lookup.replay")
        recSlot = (recSlot + n) % recSlots
        pos = p0 + n
    }

    public func logits(_ hidden: MTLBuffer) -> [Float] {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        encodeHead(MetalEnc(ctx: ctx, e: e), x: hidden, turned: row.rot,
                   out: bLogits, rows: 1)
        e.endEncoding()
        commitTimed(cb, "logits")
        return Array(bLogits.f32(cfg.nVocab))
    }
}

private struct LookTail {
    let p0: Int
    let fed: [Int32]
    let slot: Int
    let fused: Bool
}

struct FoldBuffers {
    let fold: HadamardFold
    let signs: [Int: MTLBuffer]

    init?(_ model: QwenModel, _ ctx: MetalContext) {
        if let fold = model.hadamard {
            var signs: [Int: MTLBuffer] = [:]
            for name in fold.rotated.union(fold.inverse) {
                let width = model.gguf.known(name).dims[0]
                if signs[width] == nil {
                    let ones = [Float](repeating: 1, count: width)
                    signs[width] = ctx.makeF32(fold.signs[width] ?? ones)
                }
            }
            self.fold = fold
            self.signs = signs
        } else {
            return nil
        }
    }
}

final class QwenFrame {
    var bufs: [MTLBuffer] = []
    var wired = -1
}

private struct BatchScratch {
    let frame = QwenFrame()
    let cap: Int
    var table: [MTLBuffer] {
        [x, normed, contrib, qkv, z, betaPre, alphaPre, beta, g, convOut, o,
         qFull, q, gate, k1, v1, attnOut, ffnGate, ffnUp, rot, oRot]
    }
    let x, normed, contrib: MTLBuffer
    let qkv, z, betaPre, alphaPre, beta, g, convOut, o: MTLBuffer
    let qFull, q, gate, k1, v1, attnOut: MTLBuffer
    let ffnGate, ffnUp: MTLBuffer
    let rot, oRot: MTLBuffer
    let ids: MTLBuffer
    let wide, pick: MTLBuffer?

    init(ctx: MetalContext, cfg c: QwenConfig, N: Int, verify: Bool = false) {
        cap = N
        ids = ctx.makeU32(N)
        wide = verify ? ctx.makeF32(N * c.nVocab) : nil
        pick = verify ? ctx.makeU32(N) : nil
        x = ctx.makeF32(N * c.nEmbd)
        normed = ctx.makeF32(N * c.nEmbd)
        contrib = ctx.makeF32(N * c.nEmbd)
        rot = ctx.makeF32(N * c.nEmbd)
        oRot = ctx.makeF32(N * max(c.valueDim, 1))
        qkv = ctx.makeF32(N * c.convDim)
        z = ctx.makeF32(N * c.valueDim)
        betaPre = ctx.makeF32(N * c.nVHead)
        alphaPre = ctx.makeF32(N * c.nVHead)
        beta = ctx.makeF32(N * c.nVHead)
        g = ctx.makeF32(N * c.nVHead)
        convOut = ctx.makeF32(N * c.convDim)
        o = ctx.makeF32(N * c.valueDim)
        qFull = ctx.makeF32(N * c.headDim * 2 * c.nHead)
        q = ctx.makeF32(N * c.headDim * c.nHead)
        gate = ctx.makeF32(N * c.headDim * c.nHead)
        k1 = ctx.makeF32(N * c.headDim * c.nHeadKV)
        v1 = ctx.makeF32(N * c.headDim * c.nHeadKV)
        attnOut = ctx.makeF32(N * c.headDim * c.nHead)
        ffnGate = ctx.makeF32(N * c.nFF)
        ffnUp = ctx.makeF32(N * c.nFF)
    }
}

extension QwenMetalEngine: Steps {}

extension QwenMetalEngine: Parked {}
