import Foundation
import Metal

public final class Gemma4MetalEngine {
    let model: Gemma4Model
    public let cfg: Gemma4Config
    public let ctx: MetalContext
    let pageP: Int

    public private(set) var pos = 0
    public var sampler: Sampler?
    private let stopSignal = MetalStopSignal()
    public func requestStop() { stopSignal.raise() }
    public func shouldStop() -> Bool { stopSignal.raisedNow }

    // One pool per NON-shared layer; a shared layer reads its source's.
    private var kv: [Int: MetalKVPool] = [:]
    private(set) var assist: Gemma4MetalAssist?
    private var bLogitsN: MTLBuffer?
    public var spool = Spool()
    public var specTurn: SpecTurn { spool.headTurn }
    public var recovery: Recovery { .marks }
    private var cycle = (p0: 0, width: 0)
    private var verifyRows: UnsafeMutablePointer<Float>?
    public let specN: Int

    private let bNormed: MTLBuffer
    private let bLogits: MTLBuffer
    private let bClamp: MTLBuffer
    private let bXN, bNormedN, bContribN: MTLBuffer
    private let bQN, bKN, bVN, bAttnOutN, bGateNullN: MTLBuffer
    private let bFfnGateN, bFfnUpN: MTLBuffer
    private let bPleN, bPleProjN, bPleGateN, bClampN: MTLBuffer
    // The vision block of each chunk ROW, two absolute uints per row, sized 8
    // rows past the batch: the matrix attention masks a partial tail tile.
    private let bBlocks: MTLBuffer
    private var unblocked = true

    // 128 buys 98% of the win for a quarter of 512's scratch.
    public static let defaultBatch = Flags.int("gemma-batch")
        ?? Gemma4MetalEngine.batchOf(gigabytes: Machine.gigabytes)

    static func batchOf(gigabytes gb: Int) -> Int { gb <= 4 ? 32 : 128 }
    private let capacity: Int
    public var chunkCapacity: Int { capacity }
    public var batch: Int {
        get { batchStore }
        set {
            precondition(newValue >= 1 && newValue <= capacity,
                         "batch \(newValue) exceeds the \(capacity) this "
                         + "engine allocated for; set --gemma-batch before "
                         + "constructing it")
            batchStore = newValue
        }
    }
    private var batchStore: Int
    // ONE because splitting is measured free; residency barely moves either
    // way.
    public static let prefillLayers = max(1, Flags.int("prefill-layers") ?? 1)
    public var probe: Set<Int> = []
    public var onLayer: ((Int, Int, [Float]) -> Void)?

    // GPU interval, not wall clock: wall-clock t/s swings far too much on a
    // shared GPU to A/B against.
    static let timing = Flags.on("metal-timing")

    private var scales: [String: SRQ] = [:]

    private struct LayerNorms {
        let attn, postAttn, ffn, postFfn, qNorm: WeightRef
        let kNorm: WeightRef?
        let perLayerPost: WeightRef?
    }
    private var norms: [LayerNorms] = []
    private let outputNormOff: WeightRef
    private let perLayerProjNormOff: WeightRef?

    public init(_ model: Gemma4Model, pageP: Int = 512,
                drafts: Int? = nil) throws {
        self.model = model
        cfg = model.cfg
        self.pageP = pageP
        ctx = try MetalContext(model.gguf)
        try ctx.prewarm(model.assist == nil ? KernelFamily.common
                                            : KernelFamily.assist)
        GPUContender.shared.start(ctx)
        // token_embd is gather-only because the lm_head is untied here; a TIED
        // one is walked end to end every token, where no readahead is wrong.
        if let ple = model.perLayerEmbd { model.gguf.gathered(ple) }
        if model.output.name != model.tokEmbd.name {
            model.gguf.gathered(model.tokEmbd)
        }
        let c = cfg
        // Scratch is sized to the WIDEST layer; the kv width is maximised over
        // the layers, since head width and head count vary in opposite ways.
        let maxHd = max(c.headDimSliding, c.headDimFull)
        let maxFF = (0..<c.nLayer)
            .map { il in model.layers[il].nFF }.max() ?? 0
        let maxKV = (0..<c.nLayer)
            .map { il in c.headDim(il) * model.layers[il].nHeadKV }.max() ?? 0
        // A zero-length MTLBuffer is nil rather than empty.
        let pleWidth = max(1, c.nLayer * c.perLayerDim)
        let pleDim = max(1, c.perLayerDim)
        bNormed = ctx.makeF32(c.nEmbd)
        bLogits = ctx.makeF32(c.nVocab)
        bClamp = ctx.makeF32(max(maxFF, max(pleWidth, c.nEmbd)))
        // A blockwise-vision checkpoint must fit its widest image in ONE chunk:
        // a block that does not fit cannot be attended correctly at all.
        let widest = cfg.blockwiseVision
            ? max(model.gguf.int("gemma4.vision.max_soft_tokens") ?? 0,
                  SoftTokens.widest) : 0
        specN = max(1, drafts ?? Flags.int("spec-n")
                       ?? Gemma4MetalEngine.draftWidth(
                           apple10: ctx.apple10, head: model.assist != nil))
        let B = ctx.matrixUnits
            ? max(Gemma4MetalEngine.defaultBatch, widest) : 1
        capacity = B
        batchStore = B
        bXN = ctx.makeF32(B * c.nEmbd)
        bNormedN = ctx.makeF32(B * c.nEmbd)
        bContribN = ctx.makeF32(B * c.nEmbd)
        bQN = ctx.makeF32(B * maxHd * c.nHead)
        bKN = ctx.makeF32(B * maxKV)
        bVN = ctx.makeF32(B * maxKV)
        bAttnOutN = ctx.makeF32(B * maxHd * c.nHead)
        bGateNullN = ctx.makeF32(B * maxHd * c.nHead)
        bFfnGateN = ctx.makeF32(B * maxFF)
        bFfnUpN = ctx.makeF32(B * maxFF)
        bPleN = ctx.makeF32(B * pleWidth)
        bPleProjN = ctx.makeF32(B * pleWidth)
        bPleGateN = ctx.makeF32(B * pleDim)
        bClampN = ctx.makeF32(B * max(maxFF, max(pleWidth, c.nEmbd)))
        bBlocks = ctx.makeU32(2 * (B + 8))
        let pages = MetalKVPool.pagesFor(model.gguf, P: pageP)
        for il in 0..<c.nLayer where !c.isShared(il) {
            let source = (0..<c.nLayer).contains { j in
                c.isShared(j) && c.sharedSource(j) == il
            }
            let pool = MetalKVPool(
                device: ctx.device, P: pageP,
                kvDim: c.headDim(il) * model.layers[il].nHeadKV,
                window: c.isFull(il) || source ? nil : c.slidingWindow,
                capacity: pages)
            pool.starved = { [stopSignal] in stopSignal.raise() }
            kv[il] = pool
        }
        let g = model.gguf
        for L in model.layers {
            for w in [L.wq, L.wo, L.wk, L.wv, L.ffnGate, L.ffnUp, L.ffnDown,
                      L.perLayerGate, L.perLayerProj] {
                if let w { scales[w.name] = SRQ(g, w.name) }
            }
        }
        scales[model.output.name] = SRQ(g, model.output.name)
        // The BF16 norm kernels read two bytes per weight, so a norm re-emitted
        // as f32 would fuse two weights into one garbage float. Fail here.
        let context = ctx
        func normOff(_ name: String) throws -> WeightRef {
            let t = try g.tensor(name)
            precondition(t.type == .bf16,
                         "gemma norm \(name) is \(t.type), expected bf16")
            return context.window(UInt64(t.base - g.map))
        }
        func normOffIfPresent(_ name: String) throws -> WeightRef? {
            try g.maybe(name).map { _ in try normOff(name) }
        }
        outputNormOff = try normOff("output_norm.weight")
        perLayerProjNormOff = try normOffIfPresent(
            "per_layer_proj_norm.weight")
        for il in 0..<c.nLayer {
            norms.append(try LayerNorms(
                attn: normOff("blk.\(il).attn_norm.weight"),
                postAttn: normOff("blk.\(il).post_attn_norm.weight"),
                ffn: normOff("blk.\(il).ffn_norm.weight"),
                postFfn: normOff("blk.\(il).post_ffn_norm.weight"),
                qNorm: normOff("blk.\(il).attn_q_norm.weight"),
                kNorm: c.isShared(il)
                    ? nil : normOff("blk.\(il).attn_k_norm.weight"),
                perLayerPost: normOffIfPresent(
                    "blk.\(il).per_layer_post_norm.weight")))
        }
        if let head = model.assist {
            assist = Gemma4MetalAssist(model, head, ctx: ctx, pools: kv)
        }
    }

    public var hasAssist: Bool { assist != nil }

    public var softTokens: Bool { ctx.matrixUnits }

    static let earnedWidth = 2

    static func draftWidth(apple10: Bool, head: Bool) -> Int {
        apple10 && head ? earnedWidth : 1
    }

    public func drainGPUSeconds() -> Double { ctx.clock.drain() }
    public var gpuSeconds: Double { ctx.clock.elapsed }

    private func chunkLogits(_ ids: [Int32])
        -> UnsafeMutablePointer<Float> {
        let c = cfg
        let n = ids.count
        forwardChunk(ids, [:],
                     [(Int, Int)](repeating: (0, 0), count: n))
        pos += n
        if bLogitsN == nil
            || bLogitsN!.length < n * c.nVocab * MemoryLayout<Float>.stride {
            bLogitsN = ctx.makeF32(n * c.nVocab)
        }
        let g = graph(GemmaRegime(one: n == 1, blocked: !unblocked,
                                  all: true), rows: n)
        let at = GemmaSlot.parts * c.nLayer + 1
        let cb = buffer("verify lm_head")
        let e = cb.makeComputeCommandEncoder()!
        Runner.run(g, g.marks[at] ..< g.marks[at + 1],
                   MetalEnc(ctx: ctx, e: e), framed([n, 0, 0, 0, 1]),
                   serial: serial)
        e.endEncoding()
        commit(cb, "verify lm_head")
        return bLogitsN!.contents().assumingMemoryBound(to: Float.self)
    }

    public func chunkCost(_ ids: [Int32], from first: Int,
                          want: (Int, Int32, UnsafePointer<Float>) -> Void) {
        let n = ids.count
        let lo = max(first - 1, 0)
        reset()
        var i = 0
        while i < n {
            let take = min(batch, n - i)
            let rows = Array(ids[i..<(i + take)])
            if take == 1 {
                forward(token: Int(rows[0]), pos: pos)
                pos += 1
            } else {
                forwardChunk(rows, [:],
                             [(Int, Int)](repeating: (0, 0), count: take))
                pos += take
            }
            for j in 0..<take where i + j >= lo && i + j < n - 1 {
                if take > 1 { selectRow(j, of: take) }
                let lg = logits()
                lg.withUnsafeBufferPointer { p in
                    want(i + j, ids[i + j + 1], p.baseAddress!)
                }
            }
            i += take
        }
    }

    public func selectRow(_ j: Int, of n: Int) {
        let c = cfg
        let rows = bNormedN.f32(n * c.nEmbd)
        let dst = bNormed.f32(c.nEmbd)
        for i in 0..<c.nEmbd { dst[i] = rows[j * c.nEmbd + i] }
    }

    public func assistDraft(_ token: Int32, count: Int) -> [Int32] {
        var out: [Int32] = []
        if let head = assist {
            var last = token
            var back = bNormed
            let at = max(0, pos - 1)
            for _ in 0..<count {
                head.seed(last)
                encode("assist draft") { f in
                    head.step(f, hidden: back, at: at, serial: serial)
                }
                last = head.picked()
                back = head.bBack
                out.append(last)
            }
        }
        return out
    }

    private var floor = 0
    private var held: [Int] = []

    public func retain(from position: Int) { floor = position }

    private var slots = Slots<Bookmark>()

    public func mark() -> Int { slots.put(bookmark()) }

    public func back(_ slot: Int) {
        if let b = slots.get(slot) { restore(b) }
    }

    public func drop(_ slot: Int) { slots.drop(slot) }

    public func hold(_ kept: [Int]) {
        slots.keep(kept)
        held = Array(Set(slots.values(kept).map { b in b.pos }))
    }

    public func restorable(_ slot: Int) -> Bool {
        slots.get(slot).map { b in
            b.lens.allSatisfy { il, n in kv[il]?.live(below: n) ?? true }
        } ?? false
    }

    private func evictAll() {
        let floors = [floor, cycle.p0] + held
        for (_, pool) in kv { pool.evict(floors: floors) }
    }

    private func settle() {
        held = []
        evictAll()
    }

    public func reset() {
        pos = 0
        floor = 0
        cycle = (0, 0)
        held = []
        stopSignal.clear()
        spool.queue = []
        let pages = kv.values.reduce(0) { sum, pool in sum + pool.pageCount }
        let bytes = kv.values.reduce(0) { sum, pool in
            sum + pool.pageBytesTotal
        }
        for (_, pool) in kv { pool.truncate(to: 0) }
        Diag.memory?("engine reset: dropped \(pages) kv pages, "
                     + "\(bytes / 1_048_576) MB")
    }

    private func buffer(_ tag: String) -> MTLCommandBuffer {
        let made = ctx.queue.makeCommandBuffer()
        if made == nil {
            Diag.shared.report("[metal] no command buffer: \(tag)")
        }
        return made!
    }

    private var gpuFault = false
    private var blocks: [(Int, Int)] = []

    public var span: Int { batch }

    public func resume() { stopSignal.clear() }

    public func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
        gpuFault = false
        blocks = cfg.blockwiseVision
            ? cfg.visionBlocks(ids, from: pos)
            : [(Int, Int)](repeating: (0, 0), count: ids.count)
        return true
    }

    public func lay(_ ids: [Int32], at i: Int, most: Int,
                    row: (Int, Int32) -> [Float]?) -> Int {
        gpuFault = false
        let n = Gemma4MetalEngine.rows(blocks, at: i,
                                       width: min(batch, most),
                                       left: ids.count - i,
                                       chunked: capacity > 1)
        precondition(n <= capacity,
                     "a \(n)-token vision block must ride one chunk and "
                     + "this engine allocated \(capacity); raise "
                     + "--gemma-batch or lower the image budget")
        var soft: [Int: [Float]] = [:]
        for j in 0..<n {
            if let feature = row(i + j, ids[i + j]) { soft[j] = feature }
        }
        forwardChunk(Array(ids[i ..< (i + n)]), soft,
                     Array(blocks[i ..< (i + n)]))
        if !gpuFault { pos += n }
        return gpuFault ? 0 : n
    }

    public func read() -> [Float]? {
        let out = logits()
        return gpuFault ? nil : out
    }

    static func rows(_ blocks: [(Int, Int)], at i: Int, width: Int,
                     left: Int, chunked: Bool) -> Int {
        chunked
            ? Gemma4Config.chunkLength(blocks, at: i, want: min(width, left))
            : 1
    }

    public func admit(_ rows: Int) -> Bool {
        gpuFault = false
        return true
    }

    public func single(_ token: Int32) -> [Float]? {
        forward(token: Int(token), pos: pos)
        var out: [Float]? = nil
        if !gpuFault {
            pos += 1
            let all = logits()
            out = gpuFault ? nil : all
        }
        return out
    }

    public func decodePlain(_ token: Int32) -> Int32 {
        gpuFault = false
        return single(token).map { all in pick(all) } ?? 0
    }

    public func draft(_ token: Int32) -> [Int32] {
        assist != nil && specN > 1 && capacity >= specN
            ? assistDraft(token, count: specN - 1) : []
    }

    public func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        let fed = [token] + drafts
        cycle = (pos, fed.count)
        let lp = chunkLogits(fed)
        verifyRows = gpuFault ? nil : lp
        return gpuFault ? nil : drafts
    }

    public func picked(_ k: Int) -> Int32 {
        let n = cfg.nVocab
        return verifyRows.map { lp in
            pickRow(lp + k * n, gpu: Int32(Vectors.argmax(lp + k * n, n)))
        } ?? 0
    }

    public func keep(_ rows: Int) -> Bool {
        let end = cycle.p0 + rows
        if rows < cycle.width {
            for (_, pool) in kv { pool.truncate(to: end) }
        }
        pos = end
        selectRow(rows - 1, of: cycle.width)
        return true
    }

    public func retract(queued: Int, taken: Int) -> Dropped {
        if queued > 0 {
            for (_, pool) in kv { pool.truncate(to: pos - queued) }
            pos -= queued
            let row = pos - cycle.p0 - 1
            if row >= 0, row < cycle.width {
                selectRow(row, of: cycle.width)
            }
        }
        return .cleared
    }

    private func pickRow(_ row: UnsafePointer<Float>, gpu: Int32) -> Int32 {
        var out = gpu
        if sampler != nil {
            out = pick(Array(UnsafeBufferPointer(start: row,
                                                 count: cfg.nVocab)))
        }
        return out
    }

    public func pick(_ values: [Float]) -> Int32 {
        gpuFault ? 0 : sampled(values)
    }

    public func forward(token: Int, pos: Int) {
        forwardChunk([Int32(token)], [:], [(0, 0)])
    }

    private func encode(_ tag: String, _ body: (MetalEnc) -> Void) {
        let cb = buffer(tag)
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        body(MetalEnc(ctx: ctx, e: e, concurrent: true))
        e.endEncoding()
        commit(cb, tag)
    }

    // Row-gathered off the mmap and never bound: a bound bytesNoCopy window is
    // WIRED into kernel_task, and per_layer_token_embd is 1260 of 2541 MB.
    private func gatherEmbed(_ token: Int,
                             into dst: UnsafeMutablePointer<Float>) {
        let c = cfg
        GQ.gather(model.tokEmbd, row: token, from: 0, count: c.nEmbd,
                  into: dst)
        for i in 0..<c.nEmbd { dst[i] *= c.embedScale }
    }

    private func gatherPLE(_ token: Int,
                           into dst: UnsafeMutablePointer<Float>) {
        let c = cfg
        let width = c.nLayer * c.perLayerDim
        GQ.gather(model.perLayerEmbd!, row: token, from: 0, count: width,
                  into: dst)
        for i in 0..<width { dst[i] *= c.perLayerEmbedScale }
    }

    // A soft row gathers the PAD row of the per-layer table (HF rewrites every
    // multimodal position to pad_token_id) and enters UNSCALED.
    public func forward(embedding: [Float], pos: Int) {
        forwardChunk([Int32(cfg.padTokenId)], [0: embedding], [(0, 0)])
    }

    // DEBUG ONLY: a command buffer per LAYER, far slower than the shipping
    // path.

    public func forward(token: Int, pos: Int,
                        tap: (String, Int, [Float]) -> Void) {
        tapped([Int32(token)], [:], tap: tap)
    }

    public func forward(embedding: [Float], pos: Int,
                        tap: (String, Int, [Float]) -> Void) {
        tapped([Int32(cfg.padTokenId)], [0: embedding], tap: tap)
    }

    private func tapped(_ ids: [Int32], _ soft: [Int: [Float]],
                        tap: (String, Int, [Float]) -> Void) {
        let c = cfg
        let basePos = pos
        laid(ids, soft, [(0, 0)])
        tap("embed", -1, Array(bXN.f32(c.nEmbd)))
        let part = { (f: MetalEnc, marks: Range<Int>) in
            self.graphLayers(f, basePos: basePos, n: 1, marks: marks)
        }
        encode("tap ple") { f in part(f, -1 ..< 0) }
        for il in 0..<c.nLayer {
            let at = GemmaSlot.parts * il
            encode("tap attn \(il)") { f in part(f, at ..< at + 1) }
            tap("attn", il, Array(bContribN.f32(c.nEmbd)))
            encode("tap ffn \(il)") { f in part(f, at + 1 ..< at + 2) }
            tap("mlp", il, Array(bContribN.f32(c.nEmbd)))
            encode("tap tail \(il)") { f in part(f, at + 2 ..< at + 3) }
            tap("l_out", il, Array(bXN.f32(c.nEmbd)))
        }
        closed(1)
        tap("final", -1, hidden())
    }

    // `pos` is the LIVE position, never zero: a continuation prefills onto an
    // existing KV, so every absolute index below is basePos-relative.
    private func forwardChunk(_ ids: [Int32], _ soft: [Int: [Float]],
                              _ blocks: [(Int, Int)]) {
        let basePos = pos
        laid(ids, soft, blocks)
        encodeChunk(basePos: basePos, n: ids.count)
        closed(ids.count)
    }

    private func laid(_ ids: [Int32], _ soft: [Int: [Float]],
                      _ blocks: [(Int, Int)]) {
        let c = cfg
        let n = ids.count
        precondition(n <= capacity,
                     "chunk of \(n) exceeds the \(capacity) allocated")
        let hidden = bXN.f32(n * c.nEmbd)
        for (row, feature) in soft {
            precondition(feature.count == c.nEmbd,
                         "soft token is \(feature.count) wide, expected "
                         + "\(c.nEmbd)")
            for i in 0..<c.nEmbd { hidden[row * c.nEmbd + i] = feature[i] }
        }
        // Every non-shared layer reserves the same N positions BEFORE the
        // kernels run: appendBatch allocates pages and refreshes the table.
        embedChunk(ids, soft, n)
        blockChunk(blocks, n)
        if c.hasPerLayerInputs { gatherPLEChunk(ids, soft, n) }
        for (_, pool) in kv { pool.appendBatch(n) }
    }

    private func closed(_ n: Int) {
        let c = cfg
        if !gpuFault {
            evictAll()
            let src = bNormedN.f32(n * c.nEmbd)
            let dst = bNormed.f32(c.nEmbd)
            for i in 0..<c.nEmbd { dst[i] = src[(n - 1) * c.nEmbd + i] }
        }
    }

    // Soft rows already hold a tower feature and must NOT be scaled.
    private func embedChunk(_ ids: [Int32], _ soft: [Int: [Float]],
                            _ n: Int) {
        let c = cfg
        let dst = bXN.f32(n * c.nEmbd).baseAddress!
        for j in 0..<n where soft[j] == nil {
            gatherEmbed(Int(ids[j]), into: dst + j * c.nEmbd)
        }
    }

    // The padding rows the matrix attention reads past n are cleared to an
    // empty range, so a tail tile's dead rows cannot widen the key sweep.
    private func blockChunk(_ blocks: [(Int, Int)], _ n: Int) {
        unblocked = blocks.allSatisfy { b in b.0 == 0 && b.1 == 0 }
        let dst = bBlocks.u32(2 * (n + 8))
        for j in 0..<n {
            dst[2 * j] = UInt32(blocks[j].0)
            dst[2 * j + 1] = UInt32(blocks[j].1)
        }
        for j in n..<(n + 8) {
            dst[2 * j] = 0
            dst[2 * j + 1] = 0
        }
    }

    private func gatherPLEChunk(_ ids: [Int32], _ soft: [Int: [Float]],
                                _ n: Int) {
        let c = cfg
        let width = c.nLayer * c.perLayerDim
        let dst = bPleN.f32(n * width).baseAddress!
        for j in 0..<n {
            gatherPLE(soft[j] == nil ? Int(ids[j]) : c.padTokenId,
                      into: dst + j * width)
        }
    }

    // Groups are committed WITHOUT waiting between them: one queue runs them in
    // commit order, and an error is read off every buffer, not just the last.
    private func encodeChunk(basePos: Int, n: Int) {
        let c = cfg
        let per = n == 1
            ? c.nLayer : min(Gemma4MetalEngine.prefillLayers, c.nLayer)
        let parts = GemmaSlot.parts
        let tag = n == 1 ? "token" : "prefill chunk n=\(n) pos=\(basePos)"
        GPUGate.shared.pace()
        var queued: [MTLCommandBuffer] = []
        var il = 0
        while il < c.nLayer {
            let end = min(il + per, c.nLayer)
            let cb = buffer(tag)
            let e = cb.makeComputeCommandEncoder(
                dispatchType: n == 1 ? .concurrent : .serial)!
            let f = MetalEnc(ctx: ctx, e: e, concurrent: n == 1)
            graphLayers(f, basePos: basePos, n: n,
                        marks: (il == 0 ? -1 : parts * il) ..< parts * end)
            e.endEncoding()
            cb.commit()
            queued.append(cb)
            if let onLayer {
                cb.waitUntilCompleted()
                emit(onLayer, end - 1, bXN, basePos: basePos, n: n)
                if end == c.nLayer {
                    emit(onLayer, c.nLayer, bNormedN, basePos: basePos, n: n)
                }
            }
            il = end
        }
        if !GPUGate.shared.settled(queued, tag, ctx, touching: kv) {
            gpuFault = true
        }
        if Gemma4MetalEngine.timing {
            let gpu = queued.reduce(0.0) { total, cb in
                total + (cb.gpuEndTime - cb.gpuStartTime) * 1000
            }
            FileHandle.standardError.write(Data(
                "chunk n=\(n) pos=\(basePos) gpu=\(Int(gpu))ms\n".utf8))
        }
        if n > 1 { Diag.memoryDetail?(tag) }
    }

    var serial = false
    private lazy var area = ArgArea(ctx)
    private var graphs: [Int: Graph] = [:]
    private lazy var wires = Wires(ctx: ctx, scratch: GemmaSlot.count)
    private var frame: [MTLBuffer] = []

    private func framed(_ vars: [Int]) -> GraphFrame {
        GraphFrame(bufs: frame, tensors: wires.tensors, refs: wires.refs,
                   pools: wires.pools, vars: vars, area: area,
                   srqs: wires.srqs)
    }

    private func graph(_ regime: GemmaRegime, rows: Int? = nil) -> Graph {
        if graphs[regime.key] == nil {
            let made = GemmaBuilder.build(
                GemmaParts(model: model, pools: kv, srqs: scales,
                           normed: bNormed, logits: bLogits, clamp: bClamp),
                regime, &wires)
            graphs[regime.key] = made
            frame = [bXN, bNormedN, bContribN, bQN, bKN, bVN, bAttnOutN,
                     bGateNullN, bFfnGateN, bFfnUpN, bPleN, bPleProjN,
                     bPleGateN, bClampN, bBlocks, bLogitsN ?? bLogits]
                + wires.fixed
            let found = Verify.faults(
                made, framed([rows ?? (regime.one ? 1 : capacity), 0, 0, 0,
                              1]))
            for line in found { Diag.shared.report("[graph] " + line) }
            precondition(found.isEmpty, "the graph of the gemma engine has "
                         + "\(found.count) faults")
        }
        if let wide = bLogitsN { frame[GemmaSlot.wide] = wide }
        return graphs[regime.key]!
    }

    private func graphLayers(_ f: MetalEnc, basePos: Int, n: Int,
                             marks: Range<Int>) {
        let g = graph(GemmaRegime(one: n == 1, blocked: !unblocked))
        let from = marks.lowerBound < 0 ? 0 : g.marks[marks.lowerBound]
        Runner.run(g, from ..< g.marks[marks.upperBound], f,
                   framed([n, basePos, basePos, 0, 1]), serial: serial)
    }

    func graphReport() -> (ops: Int, faults: [String], spare: [String]) {
        var out = (ops: 0, faults: [String](), spare: [String]())
        for key in 0 ..< 4 {
            let one = key & 1 != 0
            let g = graph(GemmaRegime(one: one, blocked: key & 2 != 0))
            let at = framed([one ? 1 : capacity, 0, 0, 0, 1])
            out.ops += g.ops.count
            out.faults += Verify.faults(g, at)
            out.spare += Verify.spare(g, at)
        }
        return out
    }

    private func emit(_ tap: (Int, Int, [Float]) -> Void, _ il: Int,
                      _ buffer: MTLBuffer, basePos: Int, n: Int) {
        let c = cfg
        let rows = buffer.f32(n * c.nEmbd)
        for j in 0..<n where probe.contains(basePos + j) {
            let lo = j * c.nEmbd
            tap(il, basePos + j, Array(rows[lo..<(lo + c.nEmbd)]))
        }
    }

    // The final softcap is why nothing in the reference dump exceeds +/-30.
    public func logits() -> [Float] {
        let c = cfg
        let g = graph(GemmaRegime(one: true, blocked: false))
        let at = GemmaSlot.parts * c.nLayer
        let cb = buffer("lm_head")
        let e = cb.makeComputeCommandEncoder()!
        Runner.run(g, g.marks[at] ..< g.marks[at + 1],
                   MetalEnc(ctx: ctx, e: e), framed([1, 0, 0, 0, 1]),
                   serial: serial)
        e.endEncoding()
        commit(cb, "lm_head")
        return Array(bLogits.f32(c.nVocab))
    }

    // Rollback is INDEX-based: pools are pos-major and append-only, so a mark
    // is the position plus each pool's length and a rewind truncates to it.
    public struct Bookmark: Sendable {
        let pos: Int
        let lens: [Int: Int]
        let seed: [Float]
    }

    public func bookmark() -> Bookmark {
        var lens: [Int: Int] = [:]
        for (il, pool) in kv { lens[il] = pool.len }
        return Bookmark(pos: pos, lens: lens,
                        seed: assist == nil ? [] : hidden())
    }

    public func restore(_ b: Bookmark) {
        spool.queue = []
        var reached = b.pos
        for (il, n) in b.lens {
            let pool = kv[il]!
            pool.truncate(to: min(n, pool.addressableLength))
            reached = min(reached, pool.len)
        }
        pos = kv.isEmpty ? b.pos : reached
        let dst = bNormed.f32(cfg.nEmbd)
        for i in b.seed.indices { dst[i] = b.seed[i] }
    }

    var stores: [Int: MetalKVPool] { kv }

    public func attach(_ dir: URL) throws { try Park.attach(self, dir) }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        ParkRows.spans(&r)
    }

    func adopt(_ parked: ParkRows?) {
        let at = parked?.pos ?? 0
        spool.queue = []
        stopSignal.clear()
        pos = at
        floor = at
        cycle = (0, 0)
        held = []
        if let (il, pool) = kv.min(by: { a, b in a.key < b.key }) {
            Diag.memory?("attach pos \(at) pool.\(il) len \(pool.len) "
                         + pool.probe)
        }
    }

    public func export(_ dir: URL) throws { try Park.export(self, dir) }

    func parkHeader() -> Data {
        settle()
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, pos)
        var lens: [Int: Int] = [:]
        for (il, pool) in kv { lens[il] = pool.len }
        StateBytes.putKeyed(&out, lens) { out, il, len in
            StateBytes.putInt(&out, kv[il]!.firstLive(below: len))
            StateBytes.putInt(&out, len)
        }
        return out
    }

    public func flush(_ dir: URL) throws {
        try Park.flush(self, dir)
        if let (il, pool) = kv.min(by: { a, b in a.key < b.key }) {
            Diag.memory?("flush pos \(pos) pool.\(il) len \(pool.len) "
                         + pool.probe)
        }
    }

    public func detach() { Park.detach(self) }

    func detached() {
        pos = 0
        floor = 0
        cycle = (0, 0)
        held = []
    }

    public var stateBytes: Int { PagedStore.bytes(kv) }

    public func hidden() -> [Float] { Array(bNormed.f32(cfg.nEmbd)) }

    // NO memory report here: one call per token, and the hook writes to stderr
    // and the log synchronously. The prefill path carries the reports.
    private func commit(_ cb: MTLCommandBuffer, _ tag: String) {
        if !GPUGate.shared.submit(cb, tag, ctx, touching: kv,
                                  timing: Gemma4MetalEngine.timing) {
            gpuFault = true
        }
    }
}

extension Gemma4MetalEngine: Steps {}

extension Gemma4MetalEngine: Parked {}
