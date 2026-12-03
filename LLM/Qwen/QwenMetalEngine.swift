import Foundation
import Metal

public final class QwenMetalEngine {
    let model: QwenModel
    let cfg: QwenConfig
    let ctx: MetalContext
    private let map: UnsafeRawPointer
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

    private var mtp: QwenMetalMTP?
    private var specN = 2
    private var plainDecode = false
    private var bSpecPrev: MTLBuffer?
    private var specBatch: BatchScratch?
    private var specLogits: MTLBuffer?
    private var specIds: MTLBuffer?
    private var specPick: MTLBuffer?
    // The GDN rollback ring: `recSlots` copies of every recurrent state, so
    // accepting m tokens is recSlot += m and rejecting costs nothing.
    private var recSlots = 1
    private var recSlot = 0
    private var specQueue: [Int32] = []
    private var lookup: NgramLookup?
    private var lookBatch: BatchScratch?
    private var lookLogits: MTLBuffer?
    private var lookIds: MTLBuffer?
    private var lookPick: MTLBuffer?
    private var lookStops: Set<Int32> = []
    private var shadows: [MTLBuffer] = []
    private var lookTail: LookTail?
    private var history: [Int32] = []
    private var historyBase = 0
    private var specAligned: Bool {
        mtp.map { d in d.end == pos } ?? false
    }

    private let bx, bNormed, bContrib: MTLBuffer
    private let bQkv, bConvOut, bZ, bO: MTLBuffer
    private let bBetaPre, bAlphaPre, bBeta, bG: MTLBuffer
    private let bQFull, bQ, bGate, bK1, bV1, bAttnOut: MTLBuffer
    private let bFfnGate, bFfnUp: MTLBuffer
    private let bLogits: MTLBuffer
    private let bRot, bORot: MTLBuffer
    private let fold: FoldBuffers?

    public init(_ model: QwenModel, pageP: Int = 512) throws {
        self.model = model
        cfg = model.cfg
        map = model.gguf.map
        self.pageP = pageP
        ctx = try MetalContext(model.gguf)
        try ctx.prewarm()
        GPUContender.shared.start(ctx)
        let c = cfg
        fold = FoldBuffers(model, ctx)
        bRot = ctx.makeF32(c.nEmbd)
        bORot = ctx.makeF32(max(c.valueDim, 1))
        bx = ctx.makeF32(c.nEmbd)
        bNormed = ctx.makeF32(c.nEmbd)
        bContrib = ctx.makeF32(c.nEmbd)
        bQkv = ctx.makeF32(c.convDim)
        bConvOut = ctx.makeF32(c.convDim)
        bZ = ctx.makeF32(c.valueDim)
        bO = ctx.makeF32(c.valueDim)
        bBetaPre = ctx.makeF32(c.nVHead)
        bAlphaPre = ctx.makeF32(c.nVHead)
        bBeta = ctx.makeF32(c.nVHead)
        bG = ctx.makeF32(c.nVHead)
        bQFull = ctx.makeF32(c.headDim * 2 * c.nHead)
        bQ = ctx.makeF32(c.headDim * c.nHead)
        bGate = ctx.makeF32(c.headDim * c.nHead)
        bK1 = ctx.makeF32(c.headDim * c.nHeadKV)
        bV1 = ctx.makeF32(c.headDim * c.nHeadKV)
        bAttnOut = ctx.makeF32(c.headDim * c.nHead)
        bFfnGate = ctx.makeF32(c.nFF)
        bFfnUp = ctx.makeF32(c.nFF)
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

    private var pools: [Int: MetalKVPool] {
        var out = kvPool
        if let d = mtp { out[-1] = d.pool }
        return out
    }

    public func attach(_ dir: URL) throws {
        var at = 0
        var shift = 0
        var slot = 0
        var origin = 0
        var lens: [Int: Int] = [:]
        let header = dir.appendingPathComponent("state")
        var whole = true
        if let data = try? Data(contentsOf: header, options: .mappedIfSafe) {
            let read: Void? = StateBytes.read(data) { r in
                at = r.int()
                shift = r.int()
                slot = r.int()
                for dict in [gdnConv, gdnRec] {
                    let blocks = StateBytes.keyed(&r) { r in r.bytes() }
                    whole = whole && dict.allSatisfy { il, b in
                        blocks[il]?.count == b.length
                    }
                    for (il, b) in dict {
                        if let src = blocks[il], src.count == b.length {
                            _ = memcpy(b.contents(), src.baseAddress!, b.length)
                        }
                    }
                }
                lens = StateBytes.keyed(&r) { r in r.int() }
                origin = r.int()
                if let prev = bSpecPrev {
                    r.bytes(into: prev.contents(), count: prev.length)
                } else {
                    _ = r.bytes()
                }
            }
            if read == nil || !whole {
                at = 0; shift = 0; slot = 0; origin = 0; lens = [:]
            }
        }
        if at == 0 { reset() }
        for (il, pool) in pools {
            try pool.attach(dir.appendingPathComponent("pool.\(il)"),
                            len: lens[il] ?? 0)
        }
        mtp?.adopt(origin: origin)
        stopSignal.clear()
        specQueue.removeAll()
        pos = at
        ropeShift = shift
        recSlot = slot
        forget()
    }

    public func export(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        for (il, pool) in pools {
            pool.export(dir.appendingPathComponent("pool.\(il)"))
        }
        try header().write(to: dir.appendingPathComponent("state"),
                           options: .atomic)
    }

    private func header() -> Data {
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, pos)
        StateBytes.putInt(&out, ropeShift)
        StateBytes.putInt(&out, recSlot)
        for dict in [gdnConv, gdnRec] {
            StateBytes.putKeyed(&out, dict) { out, _, b in
                StateBytes.putRaw(&out, b.contents(), b.length)
            }
        }
        var lens: [Int: Int] = [:]
        for (il, pool) in pools { lens[il] = pool.len }
        StateBytes.putKeyed(&out, lens) { out, _, len in
            StateBytes.putInt(&out, len)
        }
        StateBytes.putInt(&out, mtp?.origin ?? 0)
        if let prev = bSpecPrev {
            StateBytes.putRaw(&out, prev.contents(), prev.length)
        } else {
            StateBytes.putInt(&out, 0)
        }
        return out
    }

    public func flush(_ dir: URL) throws {
        for (_, pool) in pools { pool.writeBack() }
        try header().write(to: dir.appendingPathComponent("state"),
                           options: .atomic)
    }

    public func detach() {
        for (_, pool) in pools { pool.detach() }
        reset()
    }

    public var stateBytes: Int {
        let fixed = (Array(gdnConv.values) + Array(gdnRec.values))
            .reduce(0) { sum, b in
            sum + b.length
        }
        return pools.values.reduce(fixed) { sum, pool in sum + pool.liveBytes }
    }

    public func reset() {
        pos = 0
        ropeShift = 0
        stopSignal.clear()
        for (_, b) in gdnConv { memset(b.contents(), 0, b.length) }
        for (_, b) in gdnRec { memset(b.contents(), 0, b.length) }
        for (_, p) in kvPool { p.truncate(to: 0) }
        recSlot = 0
        specQueue.removeAll()
        mtp?.reset()
        if let prev = bSpecPrev { memset(prev.contents(), 0, prev.length) }
        forget()
        lookup?.reset()
    }

    private func forget() {
        history.removeAll()
        historyBase = pos
        lookup?.rebase(keeping: 0)
    }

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

    private func noteFed<S: Sequence>(_ tokens: S, at p: Int)
        where S.Element == Int32 {
        if lookup != nil {
            if historyBase + history.count != p { history.removeAll() }
            if history.isEmpty { historyBase = p }
            history.append(contentsOf: tokens)
        }
    }

    private func off(_ t: GGUFTensor) -> WeightRef {
        ctx.window(UInt64(t.base - map))
    }

    private func rotated(_ f: MetalEnc, _ w: GGUFTensor, x: MTLBuffer,
                         into out: MTLBuffer, rows: Int,
                         xOffBytes: Int = 0) -> (buf: MTLBuffer, off: Int) {
        var fed = (buf: x, off: xOffBytes)
        if let fb = fold, let t = fb.fold.transform(w) {
            var src = x
            var srcOff = xOffBytes
            if let g = t.grouping {
                f.hadamardGroup(x: x, out: out, rows: rows, g)
                src = out
                srcOff = 0
            }
            f.hadamard(x: src, out: out, signs: fb.signs[w.dims[0]]!,
                       K: w.dims[0], rows: rows, block: t.block,
                       inverse: false, xOffBytes: srcOff)
            fed = (out, 0)
        }
        return fed
    }

    private func gathered(_ f: MetalEnc, x: MTLBuffer, rows: Int) {
        if let fb = fold, let t = fb.fold.inverseTransform(model.tokEmbd) {
            f.hadamard(x: x, out: x, signs: fb.signs[cfg.nEmbd]!,
                       K: cfg.nEmbd, rows: rows, block: t.block,
                       inverse: true)
        }
    }

    private func firstRotated(_ il: Int, count: Int) -> GGUFTensor {
        var out = model.output
        if il < count {
            let L = model.layers[il]
            out = L.recurrent ? L.wqkv! : L.wq!
        }
        return out
    }

    private func fusedSigns(_ w: GGUFTensor, add: Bool) -> MTLBuffer? {
        var out: MTLBuffer? = nil
        if let fb = fold, let t = fb.fold.transform(w), t.grouping == nil,
           MetalEnc.fusesHadamard(block: t.block, K: w.dims[0]),
           QwenMetalEngine.runs("norm"),
           !add || QwenMetalEngine.runs("glue") {
            out = fb.signs[w.dims[0]]
        }
        return out
    }

    private func normInto(_ f: MetalEnc, x: MTLBuffer, r: MTLBuffer?,
                          y: MTLBuffer, rot: MTLBuffer, rows: Int,
                          weightOff: WeightRef, for w: GGUFTensor) -> Fed {
        var fed = Fed(buf: y, rotated: false)
        if let signs = fusedSigns(w, add: r != nil) {
            f.rmsnormHadamard(x: x, r: r, weightOff: weightOff, y: y, rot: rot,
                              signs: signs, n: w.dims[0], rows: rows,
                              eps: cfg.eps)
            fed = Fed(buf: rot, rotated: true)
        } else if let r {
            addNorm(f, x: x, r: r, y: y, rows: rows, weightOff: weightOff)
        } else {
            firstNorm(f, x: x, y: y, rows: rows, weightOff: weightOff)
        }
        return fed
    }

    private func input(_ f: MetalEnc, _ fed: Fed, _ w: GGUFTensor,
                       into out: MTLBuffer, rows: Int) -> MTLBuffer {
        fed.rotated ? fed.buf
                    : rotated(f, w, x: fed.buf, into: out, rows: rows).buf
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

    static let skip: Set<String> = Set(
        (Flags.value("skip") ?? "").split(separator: ",").map(String.init))
    static func runs(_ group: String) -> Bool { !skip.contains(group) }

    private var gpuFault = false

    public func extend(_ ids: [Int32]) -> Int32 {
        // A prior turn's Stop must not kill this one.
        stopSignal.clear()
        specQueue.removeAll()
        gpuFault = false
        let before = pos
        let out = ids.count > 1 ? prefillBatch(ids) : prefillOne(ids)
        if gpuFault { stopSignal.raise() }
        noteFed(ids.prefix(max(0, pos - before)), at: before)
        return out
    }

    private var defaultChunk: Int {
        ctx.matrixUnits
            ? QwenMetalEngine.prefillChunk
            : min(QwenMetalEngine.prefillChunk, MetalEnc.narrowMax)
    }

    private func prefillOne(_ ids: [Int32]) -> Int32 {
        var out: Int32 = 0
        var i = 0
        while i < ids.count && !stopSignal.raisedNow && !gpuFault {
            if i == ids.count - 1 {
                out = pick(forwardLogits(token: Int(ids[i]), pos: pos,
                                         seed: true))
            } else {
                forward(token: Int(ids[i]), pos: pos, seed: true)
            }
            pos += 1
            i += 1
        }
        return out
    }

    public func chunkCost(_ ids: [Int32], from first: Int,
                          want: (Int, Int32, UnsafePointer<Float>) -> Void) {
        let c = cfg
        let n = ids.count
        reset()
        let b = BatchScratch(ctx: ctx, cfg: c, N: n)
        let idsBuf = ctx.device.makeBuffer(length: n * 4,
                                           options: .storageModeShared)!
        idsBuf.contents().withMemoryRebound(to: Int32.self, capacity: n) { p in
            for k in 0..<n { p[k] = ids[k] }
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        f.embedBatch(ids: idsBuf, weightOff: off(model.tokEmbd), out: b.x,
                     nEmbd: c.nEmbd, N: n, type: model.tokEmbd.type)
        gathered(f, x: b.x, rows: n)
        _ = encodeChunk(f, b, N: n, basePos: 0, pos3: nil, head: false)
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
            let hf = MetalEnc(ctx: ctx, e: he)
            let fed = rotated(hf, model.output, x: hidden, into: hidden,
                              rows: span)
            hf.gemm(model.output, X: fed.buf, out: logits,
                    off: off(model.output), N: span)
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

    // A grammar mask cannot advance mid-cycle, so it stays on plain decode.
    public func setSpeculation(_ on: Bool) {
        plainDecode = !on
    }

    public func decode(_ token: Int32) -> Int32 {
        var out: Int32 = 0
        var attempt = 0
        var done = false
        while !done {
            let mark = GPUGate.shared.hot && specQueue.isEmpty
                ? bookmark() : nil
            gpuFault = false
            out = decodeOnce(token)
            done = !gpuFault || mark == nil || attempt >= GPUGate.retries
            if !done {
                restore(mark!)
                GPUGate.shared.backoff(attempt)
                attempt += 1
            }
        }
        if gpuFault { stopSignal.raise() }
        return out
    }

    private func decodeOnce(_ token: Int32) -> Int32 {
        let ready = mtp != nil && !plainDecode && sampler?.logitMask == nil
        let drafts = specQueue.isEmpty ? lookupDraft(token) : []
        let p0 = pos
        var out: Int32
        if !specQueue.isEmpty {
            out = specQueue.removeFirst()
        } else if !drafts.isEmpty {
            specQueue = lookupCycle(token, drafts)
            out = specQueue.removeFirst()
        } else if ready && specAligned {
            specQueue = specDecode(token)
            out = specQueue.removeFirst()
        } else if ready {
            out = specPrime(token)
            noteFed([token], at: p0)
        } else {
            out = pick(forwardLogits(token: Int(token), pos: pos,
                                     seed: mtp != nil && !plainDecode))
            pos += 1
            noteFed([token], at: p0)
        }
        return out
    }

    // The drafter loaded but UNUSED: a baseline MTP cannot quietly become.
    public func decodePlain(_ token: Int32) -> Int32 {
        let out = pick(forwardLogits(token: Int(token), pos: pos))
        pos += 1
        return out
    }

    public var queued: Int { max(specQueue.count - 1, 0) }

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
            d.encodeRow(f, token: token, hidden: prev, ropePos: pos)
        }
    }

    private func encodeDrafterInput(_ f: MetalEnc, x: MTLBuffer, N: Int,
                                    _ s: QwenMTPSeedScratch?) {
        if let d = mtp, let s { d.encodeSeedInput(f, x: x, N: N, s) }
    }

    private func encodeDrafterSeed(_ f: MetalEnc, hidden: MTLBuffer, N: Int,
                                   basePos: Int, _ s: QwenMTPSeedScratch?) {
        if let d = mtp, let prev = bSpecPrev, let s {
            if d.end != basePos { d.reorigin(at: basePos) }
            d.encodeSeed(f, hidden: hidden, prev: prev, N: N,
                         basePos: basePos, s)
        }
    }

    func prefillBatch(_ ids: [Int32], chunk c0: Int? = nil) -> Int32 {
        foldRing()
        let wanted = GPUGate.shared.chunkCap(c0 ?? defaultChunk)
        let c = cfg
        var out: Int32 = 0
        // One scratch set sized to the largest chunk; each chunk is its own
        // waited command buffer, so there is no cross-chunk hazard.
        let capN = min(wanted, ids.count)
        let b = BatchScratch(ctx: ctx, cfg: c, N: capN)
        let seed = mtp.map { _ in
            QwenMTPSeedScratch(ctx: ctx, cfg: c, N: capN)
        }
        let idsBuf = ctx.device.makeBuffer(length: capN * 4,
                                           options: .storageModeShared)!
        var ceiling = capN
        var i = 0
        while i < ids.count && !stopSignal.raisedNow && !gpuFault {
            let mark = bookmark()
            var placed = 0
            var attempt = 0
            var chunk = c0 == nil ? timedChunk(ceiling) : ceiling
            while placed == 0 && attempt <= GPUGate.retries
                  && !stopSignal.raisedNow {
                if attempt > 0 {
                    restore(mark)
                    GPUGate.shared.backoff(attempt - 1)
                    chunk = max(8, chunk / 4)
                    ceiling = chunk
                    gpuFault = false
                }
                let end = min(i + chunk, ids.count)
                let N = end - i
                let basePos = pos
                idsBuf.contents().withMemoryRebound(to: Int32.self,
                                                    capacity: N) { p in
                    for k in 0..<N { p[k] = ids[i + k] }
                }
                let cb = ctx.queue.makeCommandBuffer()!
                let e = cb.makeComputeCommandEncoder(
                    dispatchType: .concurrent)!
                let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
                f.embedBatch(ids: idsBuf, weightOff: off(model.tokEmbd),
                             out: b.x, nEmbd: c.nEmbd, N: N,
                             type: model.tokEmbd.type)
                gathered(f, x: b.x, rows: N)
                encodeDrafterInput(f, x: b.x, N: N, seed)
                _ = encodeChunk(f, b, N: N, basePos: basePos, pos3: nil)
                encodeDrafterSeed(f, hidden: b.normed, N: N, basePos: basePos,
                                  seed)
                e.endEncoding()
                commitTimed(cb, "prefillBatch")
                if !gpuFault {
                    learn(cb, tokens: N)
                    pos += N
                    keepPrev(b.normed, row: N - 1)
                    if end == ids.count {
                        out = pick(Array(bLogits.f32(c.nVocab)))
                    }
                    placed = N
                }
                attempt += 1
            }
            i += placed
        }
        return out
    }

    private func encodeChunk(_ f: MetalEnc, _ b: BatchScratch, N: Int,
                             basePos: Int, pos3: MTLBuffer?,
                             head: Bool = true,
                             ring: StateRing = .inPlace) -> Fed {
        let c = cfg
        let count = c.nLayer
        var fed = normInto(f, x: b.x, r: nil, y: b.normed, rot: b.rot,
                           rows: N, weightOff: firstNormOff(count),
                           for: firstRotated(0, count: count))
        for il in 0..<count {
            let L = model.layers[il]
            if L.recurrent {
                gdnBatch(f, L, il, b, N: N, ring: ring, fed: fed)
            } else {
                attnBatchLayer(f, L, il, b, N: N, basePos: basePos,
                               pos3: pos3, fed: fed)
            }
            let mid = normInto(f, x: b.x, r: b.contrib, y: b.normed,
                               rot: b.rot, rows: N,
                               weightOff: off(L.attnPostNorm), for: L.ffnGate)
            if QwenMetalEngine.runs("ffn") {
                let x = input(f, mid, L.ffnGate, into: b.rot, rows: N)
                f.parallel {
                    f.gemm(L.ffnGate, X: x, out: b.ffnGate,
                           off: off(L.ffnGate), N: N)
                    f.gemm(L.ffnUp, X: x, out: b.ffnUp,
                           off: off(L.ffnUp), N: N)
                }
                if QwenMetalEngine.runs("glue") {
                    f.siluMul(a: b.ffnGate, b: b.ffnUp, n: N * c.nFF)
                }
                _ = rotated(f, L.ffnDown, x: b.ffnGate, into: b.ffnGate,
                            rows: N)
                f.gemm(L.ffnDown, X: b.ffnGate, out: b.contrib,
                       off: off(L.ffnDown), N: N)
            }
            fed = normInto(f, x: b.x, r: b.contrib, y: b.normed, rot: b.rot,
                           rows: N, weightOff: nextNorm(il, count: count),
                           for: firstRotated(il + 1, count: count))
        }
        if head {
            let last = (N - 1) * c.nEmbd * MemoryLayout<Float>.stride
            let x = fed.rotated
                ? (buf: b.rot, off: last)
                : rotated(f, model.output, x: b.normed, into: b.rot,
                          rows: 1, xOffBytes: last)
            f.gemv(model.output, x: x.buf, out: bLogits,
                   off: off(model.output), xOffBytes: x.off)
        }
        return fed
    }

    // The <|image_pad|> rows are replaced CPU-side, so no splice kernel exists.
    public func extendVision(_ ids: [Int32], feats: [[Float]],
                             spans: [(start: Int, gh: Int, gw: Int)])
        -> Int32 {
        stopSignal.clear()
        foldRing()
        let c = cfg
        let base = pos
        let plan = VisionPositions.visionPositionsMulti(
            ids.count, spans, startScalar: base + ropeShift)
        ropeShift = plan.next - (base + ids.count)
        let chunk = QwenMetalEngine.prefillChunk
        let capN = min(chunk, ids.count)
        let b = BatchScratch(ctx: ctx, cfg: c, N: capN)
        let seed = mtp.map { _ in
            QwenMTPSeedScratch(ctx: ctx, cfg: c, N: capN)
        }
        let pos3Buf = ctx.device.makeBuffer(length: capN * 3 * 4,
                                            options: .storageModeShared)!
        var width = GPUGate.shared.chunkCap(chunk)
        var out: Int32 = 0
        var i = 0
        while i < ids.count && !stopSignal.raisedNow && !gpuFault {
            let mark = bookmark()
            var placed = 0
            var attempt = 0
            while placed == 0 && attempt <= GPUGate.retries
                  && !stopSignal.raisedNow {
                if attempt > 0 {
                    restore(mark)
                    GPUGate.shared.backoff(attempt - 1)
                    width = max(8, width / 4)
                    gpuFault = false
                }
                let N = min(width, ids.count - i)
                visionChunk(b, seed, pos3Buf, ids, feats, spans, plan.pos,
                            from: i, N: N)
                if !gpuFault {
                    if i + N == ids.count {
                        out = pick(Array(bLogits.f32(c.nVocab)))
                    }
                    placed = N
                }
                attempt += 1
            }
            i += placed
        }
        if gpuFault { stopSignal.raise() }
        forget()
        return out
    }

    private func visionChunk(_ b: BatchScratch, _ seed: QwenMTPSeedScratch?,
                             _ pos3Buf: MTLBuffer, _ ids: [Int32],
                             _ feats: [[Float]],
                             _ spans: [(start: Int, gh: Int, gw: Int)],
                             _ plan: [(Int32, Int32, Int32)],
                             from i: Int, N: Int) {
        let c = cfg
        let basePos = pos
        let xp = b.x.contents().assumingMemoryBound(to: Float.self)
        for k in 0..<N {
            let g = i + k
            var img = -1
            for (j, s) in spans.enumerated()
            where g >= s.start
                && g < s.start + feats[j].count / c.nEmbd { img = j }
            if img >= 0 {
                feats[img].withUnsafeBufferPointer { fp in
                    _ = memcpy(xp + k * c.nEmbd,
                               fp.baseAddress!
                                   + (g - spans[img].start) * c.nEmbd,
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
            let p = plan[i + k]
            pp[k * 3] = p.0
            pp[k * 3 + 1] = p.1
            pp[k * 3 + 2] = p.2
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        encodeDrafterInput(f, x: b.x, N: N, seed)
        _ = encodeChunk(f, b, N: N, basePos: basePos, pos3: pos3Buf)
        encodeDrafterSeed(f, hidden: b.normed, N: N, basePos: basePos, seed)
        e.endEncoding()
        commitTimed(cb, "prefillVision")
        if !gpuFault {
            pos += N
            keepPrev(b.normed, row: N - 1)
        }
    }

    private func gdnBatch(_ f: MetalEnc, _ L: QwenLayer, _ il: Int,
                          _ b: BatchScratch, N: Int,
                          ring: StateRing = .inPlace, fed: Fed) {
        let c = cfg
        let qkv = b.qkv
        let convOut = b.convOut
        let gate = b.g
        let beta = b.beta
        if QwenMetalEngine.runs("proj") {
            let x = input(f, fed, L.wqkv!, into: b.rot, rows: N)
            f.parallel {
                f.gemm(L.wqkv!, X: x, out: qkv, off: off(L.wqkv!), N: N)
                f.gemm(L.wqkvGate!, X: x, out: b.z,
                       off: off(L.wqkvGate!), N: N)
                f.gemm(L.ssmBeta!, X: b.normed, out: b.betaPre,
                       off: off(L.ssmBeta!), N: N)
                f.gemm(L.ssmAlpha!, X: b.normed, out: b.alphaPre,
                       off: off(L.ssmAlpha!), N: N)
            }
        }
        f.parallel {
            if QwenMetalEngine.runs("gate") {
                f.gdnGate(bPre: b.betaPre, aPre: b.alphaPre,
                          dtOff: off(L.ssmDt!), aOff: off(L.ssmA!),
                          beta: beta, g: gate, nV: c.nVHead,
                          count: N * c.nVHead)
            }
            if QwenMetalEngine.runs("conv") {
                f.gdnConvBatch(qkvMixN: qkv, convState: gdnConv[il]!,
                               cwOff: off(L.ssmConv1d!), outN: convOut,
                               convDim: c.convDim, dConv: c.dConv, N: N,
                               ring: ring)
            }
        }
        // One dispatch for all N tokens replaces the 2*N tiny per-token ones
        // that made prefill CPU-bound.
        if QwenMetalEngine.runs("norm") {
            f.l2normRowsBatch(x: convOut, d: c.dState,
                              rowsPerTok: 2 * c.nKHead, tokStride: c.convDim,
                              tokens: N, eps: c.eps)
        }
        let qScale = 1 / Float(c.dState).squareRoot()
        if QwenMetalEngine.runs("scan") {
            f.gdnScanBatch(convOutN: convOut, keyDim: c.keyDim,
                           valueDim: c.valueDim, convDim: c.convDim, gN: gate,
                           betaN: beta, S: gdnRec[il]!, oN: b.o, nV: c.nVHead,
                           nK: c.nKHead, dS: c.dState, qScale: qScale, N: N,
                           ring: ring)
        }
        normSilu(f, o: b.o, z: b.z, rows: N * c.nVHead,
                 weightOff: off(L.ssmNorm!))
        let fed = rotated(f, L.ssmOut!, x: b.o, into: b.oRot, rows: N)
        f.gemm(L.ssmOut!, X: fed.buf, out: b.contrib, off: off(L.ssmOut!),
               N: N)
    }

    private func nextNorm(_ il: Int, count: Int) -> WeightRef {
        il + 1 < count ? off(model.layers[il + 1].attnNorm)
                       : off(model.outputNorm)
    }

    private func firstNormOff(_ count: Int) -> WeightRef {
        count > 0 ? off(model.layers[0].attnNorm) : off(model.outputNorm)
    }

    private func firstNorm(_ f: MetalEnc, x: MTLBuffer, y: MTLBuffer,
                           rows: Int, weightOff: WeightRef) {
        if QwenMetalEngine.runs("norm") {
            f.rmsnormBatch(x: x, weightOff: weightOff, y: y, n: cfg.nEmbd,
                           rows: rows, eps: cfg.eps)
        }
    }

    private func addNorm(_ f: MetalEnc, x: MTLBuffer, r: MTLBuffer,
                         y: MTLBuffer, rows: Int, weightOff: WeightRef) {
        let c = cfg
        let norm = QwenMetalEngine.runs("norm")
        let glue = QwenMetalEngine.runs("glue")
        if norm && glue {
            f.addRmsnormBatch(x: x, r: r, weightOff: weightOff, y: y,
                              n: c.nEmbd, rows: rows, eps: c.eps)
        } else {
            if glue { f.add(x: x, y: r, n: rows * c.nEmbd) }
            if norm {
                f.rmsnormBatch(x: x, weightOff: weightOff, y: y, n: c.nEmbd,
                               rows: rows, eps: c.eps)
            }
        }
    }

    private func normSilu(_ f: MetalEnc, o: MTLBuffer, z: MTLBuffer,
                          rows: Int, weightOff: WeightRef) {
        let c = cfg
        let norm = QwenMetalEngine.runs("norm")
        let glue = QwenMetalEngine.runs("glue")
        if norm && glue {
            f.rmsnormRowsSilu(x: o, z: z, d: c.dState, rows: rows,
                              weightOff: weightOff, eps: c.eps)
        } else {
            if norm {
                f.rmsnormRows(x: o, xoff: 0, d: c.dState, rows: rows,
                              weightOff: weightOff, eps: c.eps)
            }
            if glue { f.mulSilu(a: o, b: z, n: rows * c.dState) }
        }
    }

    private func attnBatchLayer(_ f: MetalEnc, _ L: QwenLayer, _ il: Int,
                                _ b: BatchScratch, N: Int, basePos: Int,
                                pos3: MTLBuffer? = nil, fed: Fed) {
        let c = cfg
        let kvDim = c.headDim * c.nHeadKV
        let x = input(f, fed, L.wq!, into: b.rot, rows: N)
        f.parallel {
            f.gemm(L.wq!, X: x, out: c.dense ? b.q : b.qFull,
                   off: off(L.wq!), N: N)
            f.gemm(L.wk!, X: x, out: b.k1, off: off(L.wk!), N: N)
            f.gemm(L.wv!, X: x, out: b.v1, off: off(L.wv!), N: N)
        }
        if !c.dense {
            f.splitQGateBatch(qFullN: b.qFull, qN: b.q, gateN: b.gate,
                              hd: c.headDim, nH: c.nHead, N: N)
        }
        if QwenMetalEngine.runs("norm") {
            f.parallel {
                f.rmsnormRows(x: b.q, xoff: 0, d: c.headDim,
                              rows: N * c.nHead, weightOff: off(L.qNorm!),
                              eps: c.eps)
                f.rmsnormRows(x: b.k1, xoff: 0, d: c.headDim,
                              rows: N * c.nHeadKV, weightOff: off(L.kNorm!),
                              eps: c.eps)
            }
        }
        if let pos3 {
            f.ropeMBatch(x: b.q, pos3: pos3, headDim: c.headDim,
                         nHead: c.nHead, nRot: c.nRot, base: c.ropeBase, N: N)
            f.ropeMBatch(x: b.k1, pos3: pos3, headDim: c.headDim,
                         nHead: c.nHeadKV, nRot: c.nRot, base: c.ropeBase,
                         N: N)
        } else {
            f.ropeBatch(x: b.q, headDim: c.headDim, nHead: c.nHead,
                        nRot: c.nRot, base: c.ropeBase,
                        basePos: basePos + ropeShift, N: N)
            f.ropeBatch(x: b.k1, headDim: c.headDim, nHead: c.nHeadKV,
                        nRot: c.nRot, base: c.ropeBase,
                        basePos: basePos + ropeShift, N: N)
        }
        let pool = kvPool[il]!
        pool.appendBatch(N)
        f.kvAppendBatch(kCurN: b.k1, vCurN: b.v1, kAddr: pool.kAddr,
                        vAddr: pool.vAddr, pages: pool.residentPages,
                        kvDim: kvDim, basePos: basePos, P: pool.P, N: N)
        if QwenMetalEngine.runs("attn") {
            f.attnBatch(qN: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                        pages: pool.residentPages, gateN: b.gate,
                        outN: b.attnOut, hd: c.headDim, nH: c.nHead,
                        nKV: c.nHeadKV, kvDim: kvDim, P: pool.P,
                        scale: 1 / Float(c.headDim).squareRoot(),
                        basePos: basePos, N: N, gated: c.dense ? 0 : 1)
        }
        _ = rotated(f, L.wo!, x: b.attnOut, into: b.attnOut, rows: N)
        f.gemm(L.wo!, X: b.attnOut, out: b.contrib, off: off(L.wo!), N: N)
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
        specQueue.removeAll()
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
        if b.pos < historyBase {
            forget()
        } else if b.pos - historyBase < history.count {
            history.removeLast(history.count - (b.pos - historyBase))
            lookup?.rebase(keeping: history.count)
        }
    }

    public func shift(keep: Int, count: Int) -> Bool {
        let fits = ropeShift == 0 && specQueue.isEmpty && count > 0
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
        let scratch = moved.first?.shiftScratch(rows: widest)
        gpuFault = false
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        let f = MetalEnc(ctx: ctx, e: e)
        for pool in moved {
            pool.encodeShift(f, keep: keep, count: count, rope: rope,
                             scratch: scratch!)
        }
        e.endEncoding()
        commitTimed(cb, "kvShift")
        if !gpuFault {
            for pool in moved { pool.truncate(to: pool.len - count) }
            pos -= count
            if drafter == nil { mtp?.reorigin(at: pos) }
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

    func pick(_ logits: [Float]) -> Int32 {
        var out: Int32 = 0
        if gpuFault {
            out = 0
        } else if sampler != nil {
            var work = logits
            let picked = sampler!.sample(&work)
            sampler!.accept(picked)
            out = picked
        } else {
            out = Int32(Vectors.argmax(logits))
        }
        return out
    }

    // Debug knob: cap the layer count to bisect a GPU hang (0 = embed + norm).
    var maxLayers = Int.max
    static let timing = Flags.on("metal-timing")

    // No commit: the caller appends the lm_head in the SAME command buffer, so
    // a decoded token is ONE dispatch stream and ONE GPU sync.
    private func encodeForward(_ f: MetalEnc, token: Int, pos: Int) -> Fed {
        foldRing()
        let c = cfg
        let rowBytes = GGUF.rowByteCount(model.tokEmbd.type, c.nEmbd)
        f.dequantRow(weightOff: off(model.tokEmbd) + UInt64(token * rowBytes),
                     out: bx, n: c.nEmbd, type: model.tokEmbd.type)
        gathered(f, x: bx, rows: 1)
        let count = min(c.nLayer, maxLayers)
        var fed = normInto(f, x: bx, r: nil, y: bNormed, rot: bRot, rows: 1,
                           weightOff: firstNormOff(count),
                           for: firstRotated(0, count: count))
        for il in 0..<count {
            fed = encodeLayer(f, il, pos: pos, count: count, fed: fed)
        }
        return fed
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
    }

    private func tally(_ f: MetalEnc, _ key: String, _ src: MTLBuffer,
                       _ n: Int) {
        if let dst = imatrix[key] { f.accumSq(dst: dst, src: src, n: n) }
        if let h = hessian[key] { f.accumOuter(h: h, src: src, n: n) }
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
    }

    public func hessianNames() -> [String] { Array(hessian.keys).sorted() }

    public func hessianBytes(_ name: String) -> Data {
        let b = hessian[name]!
        return Data(bytes: b.contents(), count: b.length)
    }

    private func encodeLayer(_ f: MetalEnc, _ il: Int, pos: Int, count: Int,
                             fed: Fed) -> Fed {
        let c = cfg
        let L = model.layers[il]
        tally(f, "l\(il).in", bNormed, c.nEmbd)
        if L.recurrent {
            gdnLayer(f, L, il, fed: fed)
        } else {
            attnLayer(f, L, il, pos: pos, fed: fed)
        }
        let mid = normInto(f, x: bx, r: bContrib, y: bNormed, rot: bRot,
                           rows: 1, weightOff: off(L.attnPostNorm),
                           for: L.ffnGate)
        tally(f, "l\(il).post", bNormed, c.nEmbd)
        if QwenMetalEngine.runs("ffn") {
            let x = input(f, mid, L.ffnGate, into: bRot, rows: 1)
            f.parallel {
                f.gemv(L.ffnGate, x: x, out: bFfnGate, off: off(L.ffnGate))
                f.gemv(L.ffnUp, x: x, out: bFfnUp, off: off(L.ffnUp))
            }
            if QwenMetalEngine.runs("glue") {
                f.siluMul(a: bFfnGate, b: bFfnUp, n: c.nFF)
            }
            tally(f, "l\(il).ffn_down", bFfnGate, c.nFF)
            _ = rotated(f, L.ffnDown, x: bFfnGate, into: bFfnGate, rows: 1)
            f.gemv(L.ffnDown, x: bFfnGate, out: bContrib, off: off(L.ffnDown))
        }
        return normInto(f, x: bx, r: bContrib, y: bNormed, rot: bRot, rows: 1,
                        weightOff: nextNorm(il, count: count),
                        for: firstRotated(il + 1, count: count))
    }

    public func tapLayers(token: Int) -> [[Float]] {
        foldRing()
        let c = cfg
        let rowBytes = GGUF.rowByteCount(model.tokEmbd.type, c.nEmbd)
        var out: [[Float]] = []
        let cb0 = ctx.queue.makeCommandBuffer()!
        let e0 = cb0.makeComputeCommandEncoder()!
        let f0 = MetalEnc(ctx: ctx, e: e0)
        f0.dequantRow(weightOff: off(model.tokEmbd) + UInt64(token * rowBytes),
                      out: bx, n: c.nEmbd, type: model.tokEmbd.type)
        gathered(f0, x: bx, rows: 1)
        var fed = normInto(f0, x: bx, r: nil, y: bNormed, rot: bRot, rows: 1,
                           weightOff: firstNormOff(c.nLayer),
                           for: firstRotated(0, count: c.nLayer))
        e0.endEncoding()
        commitTimed(cb0, "tap.embed")
        out.append(Array(bx.f32(c.nEmbd)))
        for il in 0..<c.nLayer {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            fed = encodeLayer(MetalEnc(ctx: ctx, e: e), il, pos: pos,
                              count: c.nLayer, fed: fed)
            e.endEncoding()
            commitTimed(cb, "tap.l\(il)")
            out.append(Array(bx.f32(c.nEmbd)))
        }
        pos += 1
        return out
    }

    @discardableResult
    func forward(token: Int, pos: Int, seed: Bool = false) -> MTLBuffer {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        if seed { encodeDrafterRow(f, token: token, pos: pos) }
        _ = encodeForward(f, token: token, pos: pos)
        e.endEncoding()
        commitTimed(cb, "forward")
        keepPrev(bNormed, row: 0)
        return bNormed
    }

    func forwardLogits(token: Int, pos: Int, seed: Bool = false) -> [Float] {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        if seed { encodeDrafterRow(f, token: token, pos: pos) }
        let fed = encodeForward(f, token: token, pos: pos)
        let x = input(f, fed, model.output, into: bRot, rows: 1)
        f.gemv(model.output, x: x, out: bLogits, off: off(model.output))
        e.endEncoding()
        commitTimed(cb, "forward+head")
        keepPrev(bNormed, row: 0)
        return Array(bLogits.f32(cfg.nVocab))
    }

    public func profileDecode(_ token: Int32)
        -> [(kernel: String, tensor: String, bytes: Int, ms: Double)] {
        let prof = GPUProfile(ctx: ctx)
        let f = MetalEnc(ctx: ctx, profile: prof)
        let fed = encodeForward(f, token: Int(token), pos: pos)
        let x = input(f, fed, model.output, into: bRot, rows: 1)
        f.gemv(model.output, x: x, out: bLogits, off: off(model.output))
        prof.close(f.sync)
        pos += 1
        return prof.rows.map { r in
            (kernel: r.kernel, tensor: r.tensor, bytes: r.bytes, ms: r.ms)
        }
    }

    private func commitTimed(_ cb: MTLCommandBuffer, _ tag: String) {
        let t0 = Date()
        let ok = GPUGate.shared.submit(cb, tag)
        ctx.clock.add(cb)
        for (_, pool) in pools { pool.touch() }
        if !ok { gpuFault = true }
        if QwenMetalEngine.timing {
            let wall = Date().timeIntervalSince(t0) * 1000
            let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1000
            FileHandle.standardError.write(Data(
                "\(tag) gpu=\(Int(gpu))ms wall=\(Int(wall))ms\n".utf8))
        }
    }

    private func gdnLayer(_ f: MetalEnc, _ L: QwenLayer, _ il: Int,
                          fed: Fed) {
        let c = cfg
        if QwenMetalEngine.runs("proj") {
            let x = input(f, fed, L.wqkv!, into: bRot, rows: 1)
            f.parallel {
                f.gemv(L.wqkv!, x: x, out: bQkv, off: off(L.wqkv!))
                f.gemv(L.wqkvGate!, x: x, out: bZ, off: off(L.wqkvGate!))
                f.gemv(L.ssmBeta!, x: bNormed, out: bBetaPre,
                       off: off(L.ssmBeta!))
                f.gemv(L.ssmAlpha!, x: bNormed, out: bAlphaPre,
                       off: off(L.ssmAlpha!))
            }
        }
        f.parallel {
            if QwenMetalEngine.runs("gate") {
                f.gdnGate(bPre: bBetaPre, aPre: bAlphaPre,
                          dtOff: off(L.ssmDt!), aOff: off(L.ssmA!),
                          beta: bBeta, g: bG, nV: c.nVHead, count: c.nVHead)
            }
            if QwenMetalEngine.runs("conv") {
                f.gdnConv(qkvMix: bQkv, convState: gdnConv[il]!,
                          cwOff: off(L.ssmConv1d!), out: bConvOut,
                          convDim: c.convDim, dConv: c.dConv)
            }
        }
        if QwenMetalEngine.runs("norm") {
            f.l2normRowsBatch(x: bConvOut, d: c.dState,
                              rowsPerTok: 2 * c.nKHead, tokStride: c.convDim,
                              tokens: 1, eps: c.eps)
        }
        let qScale = 1 / Float(c.dState).squareRoot()
        if QwenMetalEngine.runs("scan") {
            f.gdnScanBatch(convOutN: bConvOut, keyDim: c.keyDim,
                           valueDim: c.valueDim, convDim: c.convDim, gN: bG,
                           betaN: bBeta, S: gdnRec[il]!, oN: bO, nV: c.nVHead,
                           nK: c.nKHead, dS: c.dState, qScale: qScale, N: 1)
        }
        normSilu(f, o: bO, z: bZ, rows: c.nVHead, weightOff: off(L.ssmNorm!))
        tally(f, "l\(il).ssm_out", bO, c.valueDim)
        let fed = rotated(f, L.ssmOut!, x: bO, into: bORot, rows: 1)
        f.gemv(L.ssmOut!, x: fed.buf, out: bContrib, off: off(L.ssmOut!))
    }

    private func attnLayer(_ f: MetalEnc, _ L: QwenLayer, _ il: Int,
                           pos: Int, fed: Fed) {
        let c = cfg
        // The hybrid fuses q|gate in wq and splits it; dense qwen3 projects q
        // straight.
        let x = input(f, fed, L.wq!, into: bRot, rows: 1)
        f.parallel {
            f.gemv(L.wq!, x: x, out: c.dense ? bQ : bQFull, off: off(L.wq!))
            f.gemv(L.wk!, x: x, out: bK1, off: off(L.wk!))
            f.gemv(L.wv!, x: x, out: bV1, off: off(L.wv!))
        }
        if !c.dense {
            f.splitQGate(qFull: bQFull, q: bQ, gate: bGate, hd: c.headDim,
                         nH: c.nHead)
        }
        if QwenMetalEngine.runs("norm") {
            f.parallel {
                f.rmsnormRows(x: bQ, xoff: 0, d: c.headDim, rows: c.nHead,
                              weightOff: off(L.qNorm!), eps: c.eps)
                f.rmsnormRows(x: bK1, xoff: 0, d: c.headDim,
                              rows: c.nHeadKV, weightOff: off(L.kNorm!),
                              eps: c.eps)
            }
        }
        f.parallel {
            f.rope(x: bQ, headDim: c.headDim, nHead: c.nHead, nRot: c.nRot,
                   base: c.ropeBase, pos: pos + ropeShift)
            f.rope(x: bK1, headDim: c.headDim, nHead: c.nHeadKV,
                   nRot: c.nRot, base: c.ropeBase, pos: pos + ropeShift)
        }
        let kvDim = c.headDim * c.nHeadKV
        let pool = kvPool[il]!
        let tail = pool.tailForAppend()
        f.kvAppend(kCur: bK1, vCur: bV1, K: tail.k, V: tail.v,
                   kvDim: kvDim, pos: tail.slot)
        pool.commitAppend()
        pool.refreshTable()
        if QwenMetalEngine.runs("attn") {
            f.attnPaged(q: bQ, kAddr: pool.kAddr, vAddr: pool.vAddr,
                        pages: pool.residentPages, gate: bGate, out: bAttnOut,
                        hd: c.headDim, nH: c.nHead, nKV: c.nHeadKV,
                        T: pool.len, kvDim: kvDim, P: pool.P,
                        scale: 1 / Float(c.headDim).squareRoot(),
                        gated: c.dense ? 0 : 1)
        }
        tally(f, "l\(il).attn_out", bAttnOut, c.headDim * c.nHead)
        _ = rotated(f, L.wo!, x: bAttnOut, into: bAttnOut, rows: 1)
        f.gemv(L.wo!, x: bAttnOut, out: bContrib, off: off(L.wo!))
    }

    public private(set) var specCycles = 0
    public private(set) var specCommitted = 0
    public private(set) var specDrafted = 0
    public private(set) var specAccepted = 0

    public var mtpReady: Bool { mtp != nil }

    public func drainGPUSeconds() -> Double { ctx.clock.drain() }
    public var gpuSeconds: Double { ctx.clock.elapsed }

    public func drainSpecTurn() -> SpecTurn? {
        var out: SpecTurn? = nil
        if specCycles > 0 {
            out = SpecTurn(cycles: specCycles,
                                  committed: specCommitted,
                                  drafted: specDrafted,
                                  accepted: specAccepted)
        }
        specCycles = 0
        specCommitted = 0
        specDrafted = 0
        specAccepted = 0
        return out
    }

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
            specBatch = BatchScratch(ctx: ctx, cfg: c, N: width)
            specLogits = ctx.makeF32(width * c.nVocab)
            specIds = ctx.device.makeBuffer(
                length: width * 4, options: .storageModeShared)
            specPick = ctx.makeU32(width)
            recSlots = width + 1
            recSlot = 0
            for il in 0..<c.nLayer where c.isRecurrent(il) {
                gdnConv[il] = ctx.makeF32(
                    recSlots * c.convDim * (c.dConv - 1))
                gdnRec[il] = ctx.makeF32(
                    recSlots * c.nVHead * c.dState * c.dState)
            }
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
        let have = Double(ProcessInfo.processInfo.physicalMemory)
        return Double(ringBytes(drafts)) < have * QwenMetalEngine.ringShare
    }

    public func specPrime(_ token: Int32) -> Int32 {
        let out = pick(forwardLogits(token: Int(token), pos: pos, seed: true))
        pos += 1
        return out
    }

    public func specDecode(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let d = mtp, let prev = bSpecPrev,
           let b = specBatch, let lg = specLogits, let idsBuf = specIds {
            out = specCycleOne(d, prev, b, lg, idsBuf, token)
        } else {
            out = [specPrime(token)]
        }
        return out
    }

    private func specCycleOne(_ d: QwenMetalMTP, _ prev: MTLBuffer,
                              _ b: BatchScratch, _ lg: MTLBuffer,
                              _ idsBuf: MTLBuffer,
                              _ token: Int32) -> [Int32] {
        let c = cfg
        let p0 = pos
        let mtpBase = d.cached
        let width = specN + 1
        let four = MemoryLayout<Int32>.stride
        fillIds(idsBuf, [token] + [Int32](repeating: 0, count: specN))
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        var i = 0
        while i < specN {
            d.encodeStep(f, token: Int(token),
                         hidden: i == 0 ? prev : d.bHidden,
                         hiddenOffBytes: 0, ropePos: p0 + i, head: true,
                         tokenAt: i == 0 ? nil : (idsBuf, i * four))
            f.argmaxRows(x: d.bLogits, out: idsBuf, n: c.nVocab, rows: 1,
                         outOffBytes: (i + 1) * four)
            i += 1
        }
        f.embedBatch(ids: idsBuf, weightOff: off(model.tokEmbd), out: b.x,
                     nEmbd: c.nEmbd, N: width, type: model.tokEmbd.type)
        gathered(f, x: b.x, rows: width)
        let last = encodeChunk(f, b, N: width, basePos: p0, pos3: nil,
                               head: false,
                               ring: StateRing(slot0: recSlot, slots: recSlots))
        let rot = input(f, last, model.output, into: b.rot, rows: width)
        f.gemm(model.output, X: rot, out: lg, off: off(model.output),
               N: width)
        f.argmaxRows(x: lg, out: specPick!, n: c.nVocab, rows: width)
        e.endEncoding()
        commitTimed(cb, "spec.fused")
        let ip = idsBuf.contents().assumingMemoryBound(to: Int32.self)
        let fed = (0..<width).map { k in ip[k] }
        return finishCycle(d, prev, b, lg, fed, Array(fed.dropFirst()),
                           at: p0, from: mtpBase)
    }

    private func finishCycle(_ d: QwenMetalMTP, _ prev: MTLBuffer,
                             _ b: BatchScratch, _ lg: MTLBuffer,
                             _ fed: [Int32], _ drafts: [Int32], at p0: Int,
                             from mtpBase: Int) -> [Int32] {
        let c = cfg
        let width = fed.count
        let lp = lg.contents().assumingMemoryBound(to: Float.self)
        let gp = specPick!.contents().assumingMemoryBound(to: Int32.self)
        var accepted = 0
        var bonus: Int32 = 0
        var scanning = true
        while scanning {
            let r = pickRow(lp + accepted * c.nVocab, gpu: gp[accepted])
            if accepted < drafts.count && r == drafts[accepted] {
                accepted += 1
            } else {
                bonus = r
                scanning = false
            }
        }
        let m = accepted + 1
        recSlot = (recSlot + m) % recSlots
        if m < width {
            for (_, p) in kvPool { p.truncate(to: p0 + m) }
        }
        pos = p0 + m
        noteFed(fed.prefix(m), at: p0)
        maintainMTP(d, prev, b, fed, from: mtpBase, at: p0, count: m)
        keepPrev(b.normed, row: m - 1)
        specCycles += 1
        specCommitted += m
        specDrafted += drafts.count
        specAccepted += accepted
        var out = Array(drafts.prefix(accepted))
        out.append(bonus)
        return out
    }

    // Rebuilds the drafter's KV over the committed tokens from the BASE
    // hiddens; draft 0 already wrote row `base` from this `prev`.
    private func maintainMTP(_ d: QwenMetalMTP, _ prev: MTLBuffer,
                             _ b: BatchScratch, _ fed: [Int32], from base: Int,
                             at p0: Int, count m: Int) {
        let c = cfg
        d.truncate(to: base + 1)
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        var j = 1
        while j < m {
            let stride = MemoryLayout<Float>.stride
            d.encodeStep(f, token: Int(fed[j]), hidden: b.normed,
                         hiddenOffBytes: (j - 1) * c.nEmbd * stride,
                         ropePos: p0 + j, head: false)
            j += 1
        }
        e.endEncoding()
        commitTimed(cb, "spec.maintain")
    }

    public private(set) var lookCycles = 0
    public private(set) var lookCommitted = 0
    public private(set) var lookDrafted = 0
    public private(set) var lookAccepted = 0

    public var lookupReady: Bool { lookup != nil }

    public func loadLookup(_ l: NgramLookup, stops: Set<Int32> = []) {
        if batched {
            let width = l.longest + 1
            lookup = l
            lookStops = stops
            lookBatch = BatchScratch(ctx: ctx, cfg: cfg, N: width)
            lookLogits = ctx.makeF32(width * cfg.nVocab)
            lookIds = ctx.device.makeBuffer(length: width * 4,
                                            options: .storageModeShared)
            lookPick = ctx.makeU32(width)
            forget()
            Diag.shared.report(.load, "[lookup] ON: match \(l.match), "
                + "drafts \(l.shortest) to \(l.longest)")
        } else {
            Diag.shared.report(.load, "[lookup] OFF: needs matrix units")
        }
    }

    private func lookupDraft(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let l = lookup, !plainDecode, sampler?.logitMask == nil,
           historyBase + history.count == pos {
            l.learn(history)
            let whole = l.draft(history, next: token)
            let cut = whole.prefix { t in !lookStops.contains(t) }
            out = cut.count == whole.count || cut.count >= l.shortest
                ? Array(cut) : []
        }
        return out
    }

    private func lookupCycle(_ token: Int32, _ drafts: [Int32]) -> [Int32] {
        let c = cfg
        let p0 = pos
        let fed = [token] + drafts
        let width = fed.count
        let b = lookBatch!
        let lg = lookLogits!
        let idsBuf = lookIds!
        let picks = lookPick!
        let mtpBase = mtp?.cached ?? 0
        let slot0 = recSlot
        fillIds(idsBuf, fed)
        let cb = ctx.queue.makeCommandBuffer()!
        encodeShadow(cb, slot: slot0, saving: true)
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        f.embedBatch(ids: idsBuf, weightOff: off(model.tokEmbd), out: b.x,
                     nEmbd: c.nEmbd, N: width, type: model.tokEmbd.type)
        gathered(f, x: b.x, rows: width)
        let ring = StateRing(slot0: slot0, slots: recSlots)
        let last = encodeChunk(f, b, N: width, basePos: p0, pos3: nil,
                               head: false, ring: ring)
        let rot = input(f, last, model.output, into: b.rot, rows: width)
        f.gemm(model.output, X: rot, out: lg, off: off(model.output),
               N: width)
        f.argmaxRows(x: lg, out: picks, n: c.nVocab, rows: width)
        e.endEncoding()
        commitTimed(cb, "lookup.verify")
        let lp = lg.contents().assumingMemoryBound(to: Float.self)
        let gp = picks.contents().assumingMemoryBound(to: Int32.self)
        var accepted = 0
        var bonus: Int32 = 0
        var scanning = true
        while scanning {
            let r = pickRow(lp + accepted * c.nVocab, gpu: gp[accepted])
            if accepted < drafts.count && r == drafts[accepted] {
                accepted += 1
            } else {
                bonus = r
                scanning = false
            }
        }
        let m = accepted + 1
        if m < width {
            rollBack(Array(fed.prefix(m)), at: p0, slot: slot0)
        } else {
            recSlot = (recSlot + width) % recSlots
            pos = p0 + width
        }
        if let d = mtp, let prev = bSpecPrev {
            redraft(d, prev, b, fed, from: mtpBase, at: p0, count: m)
        }
        keepPrev(b.normed, row: m - 1)
        noteFed(fed.prefix(m), at: p0)
        lookTail = LookTail(p0: p0, fed: Array(fed.prefix(m)), slot: slot0)
        lookup!.accepted(accepted, of: drafts.count)
        lookCycles += 1
        lookCommitted += m
        lookDrafted += drafts.count
        lookAccepted += accepted
        return Array(drafts.prefix(accepted)) + [bonus]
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
            d.encodeStep(f, token: Int(fed[j]),
                         hidden: j == 0 ? prev : b.normed,
                         hiddenOffBytes: row,
                         ropePos: p0 + j, head: false)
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

    private func rollBack(_ ids: [Int32], at p0: Int, slot: Int) {
        for (_, p) in kvPool { p.truncate(to: p0) }
        recSlot = slot
        replayChunk(ids, lookBatch!, lookIds!, at: p0)
    }

    public func dropQueued() {
        let extra = max(specQueue.count - 1, 0)
        if let t = lookTail, extra > 0, t.p0 + t.fed.count == pos {
            let keep = t.fed.count - extra
            rollBack(Array(t.fed.prefix(keep)), at: t.p0, slot: t.slot)
            keepPrev(lookBatch!.normed, row: keep - 1)
            if let d = mtp { d.truncate(to: max(0, d.cached - extra)) }
            history.removeLast(min(extra, history.count))
            lookup?.rebase(keeping: history.count)
            specQueue.removeAll()
        }
        lookTail = nil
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

    private func replayChunk(_ ids: [Int32], _ b: BatchScratch,
                             _ idsBuf: MTLBuffer, at p0: Int) {
        let c = cfg
        let n = ids.count
        fillIds(idsBuf, ids)
        let cb = ctx.queue.makeCommandBuffer()!
        encodeShadow(cb, slot: recSlot, saving: false)
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        f.embedBatch(ids: idsBuf, weightOff: off(model.tokEmbd), out: b.x,
                     nEmbd: c.nEmbd, N: n, type: model.tokEmbd.type)
        gathered(f, x: b.x, rows: n)
        _ = encodeChunk(f, b, N: n, basePos: p0, pos3: nil, head: false,
                        ring: StateRing(slot0: recSlot, slots: recSlots))
        e.endEncoding()
        commitTimed(cb, "lookup.replay")
        recSlot = (recSlot + n) % recSlots
        pos = p0 + n
    }

    public func logits(_ hidden: MTLBuffer) -> [Float] {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        let f = MetalEnc(ctx: ctx, e: e)
        let fed = rotated(f, model.output, x: hidden, into: bRot, rows: 1)
        f.gemv(model.output, x: fed.buf, out: bLogits, off: off(model.output))
        e.endEncoding()
        commitTimed(cb, "logits")
        return Array(bLogits.f32(cfg.nVocab))
    }
}

private struct LookTail {
    let p0: Int
    let fed: [Int32]
    let slot: Int
}

struct Fed {
    let buf: MTLBuffer
    let rotated: Bool
}

struct FoldBuffers {
    let fold: HadamardFold
    let signs: [Int: MTLBuffer]

    init?(_ model: QwenModel, _ ctx: MetalContext) {
        if let fold = model.hadamard {
            var signs: [Int: MTLBuffer] = [:]
            for name in fold.rotated.union(fold.inverse) {
                let width = model.gguf.tensor(name).dims[0]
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

private struct BatchScratch {
    let x, normed, contrib: MTLBuffer
    let qkv, z, betaPre, alphaPre, beta, g, convOut, o: MTLBuffer
    let qFull, q, gate, k1, v1, attnOut: MTLBuffer
    let ffnGate, ffnUp: MTLBuffer
    let rot, oRot: MTLBuffer

    init(ctx: MetalContext, cfg c: QwenConfig, N: Int) {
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

extension QwenMetalEngine.Bookmark: BackendState {}

extension QwenMetalEngine: TextEngine {}
