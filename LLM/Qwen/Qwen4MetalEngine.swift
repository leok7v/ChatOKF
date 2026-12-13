import Foundation
import Metal

private struct Q4Scratch {
    let x, r, xn, li, lo, gate, cur, out: MTLBuffer
    let qkv, z, beta, alpha, betaG, g, convOut, o: MTLBuffer
    let qFull, q, aGate, k1, v1, attnOut: MTLBuffer
    let logits, moe, xe, eg, eu, ey, sg, su, sy, ss: MTLBuffer
    let picks, weights, ids, cells, count: MTLBuffer
    let emb, key, value, kn, qn, gated, normed: MTLBuffer

    init(_ ctx: MetalContext, _ c: QwenConfig, _ s: Qwen4Shape, N: Int) {
        let n = c.nEmbd, wide = n * s.streams
        let width = s.rank + s.streams
        let hd = c.headDim
        func f(_ k: Int) -> MTLBuffer { ctx.makeF32(N * max(k, 1)) }
        x = f(n); r = f(wide); xn = f(wide); li = f(width); lo = f(s.rank)
        gate = f(wide); cur = f(n); out = f(n)
        qkv = f(c.convDim); z = f(c.valueDim); beta = f(c.nVHead)
        alpha = f(c.nVHead); betaG = f(c.nVHead); g = f(c.nVHead)
        convOut = f(c.convDim); o = f(c.valueDim)
        qFull = f(hd * 2 * c.nHead); q = f(hd * c.nHead)
        aGate = f(hd * c.nHead); k1 = f(hd * c.nHeadKV)
        v1 = f(hd * c.nHeadKV); attnOut = f(hd * c.nHead)
        logits = f(s.experts); moe = f(n); xe = f(n); eg = f(s.expertFF)
        eu = f(s.expertFF); ey = f(n); sg = f(s.sharedFF); su = f(s.sharedFF)
        sy = f(n); ss = f(1)
        picks = ctx.makeU32(N * s.used)
        weights = f(s.used)
        ids = ctx.makeU32(N)
        cells = ctx.makeU32(N * (s.indexTop + s.pool))
        count = ctx.makeU32(N)
        let pw = (s.ple?.heads ?? 1) * (s.ple?.width ?? 1)
        emb = f(pw); key = f(wide); value = f(n); kn = f(wide)
        qn = f(wide); gated = f(wide); normed = f(wide)
    }
}

public final class Qwen4MetalEngine {
    let model: QwenModel
    let cfg: QwenConfig
    let shape: Qwen4Shape
    let w: Qwen4Weights
    let ctx: MetalContext
    private let map: UnsafeRawPointer
    public private(set) var pos = 0
    public var sampler: Sampler?
    public var spool = Spool()
    private let stopSignal = MetalStopSignal()
    private var conv: [Int: MTLBuffer] = [:]
    private var rec: [Int: MTLBuffer] = [:]
    private var kv: [Int: MetalKVPool] = [:]
    private let hist: MTLBuffer
    private let bLogits: MTLBuffer
    private let routeArgs, dEg, dEu, dEy: MTLBuffer
    private var prev: [Int32] = []
    public var table = true
    private var scratch: Q4Scratch?
    private var scratchRows = 0
    private var gpuFault = false
    private var drafter: Qwen4MetalDraft?
    private var vLogits: MTLBuffer?
    private var savedHist: MTLBuffer
    private var cycle: Cycle?
    private var recSlot = 0
    private var ring = StateRing.inPlace
    static let slots = MetalEnc.narrowMax + 1

    private struct Cycle {
        let p0: Int
        let fed: [Int32]
        let prev: [Int32]
        let carryAt: [Int: Int]
        let slot0: Int
    }

    public init(_ model: QwenModel) throws {
        self.model = model
        cfg = model.cfg
        if let shape = model.cfg.q4, let w = model.q4 {
            self.shape = shape
            self.w = w
        } else {
            throw EngineError.missingModel(
                "the hyper-connection keys of a qwen4exp file")
        }
        map = model.gguf.map
        ctx = try MetalContext(model.gguf)
        try ctx.prewarm()
        let c = cfg
        let pages = MetalKVPool.pagesFor(model.gguf, P: 512)
        for il in 0..<c.nLayer {
            if c.isRecurrent(il) {
                let k = Qwen4MetalEngine.slots
                conv[il] = ctx.makeF32(k * c.convDim * (c.dConv - 1))
                rec[il] = ctx.makeF32(k * c.nVHead * c.dState * c.dState)
            } else {
                let pool = MetalKVPool(device: ctx.device, P: 512,
                                       kvDim: c.headDim * c.nHeadKV,
                                       capacity: pages)
                pool.starved = { [stopSignal] in stopSignal.raise() }
                kv[il] = pool
            }
        }
        let cols = shape.ple?.history ?? 1
        hist = ctx.makeF32(cols * shape.streams * c.nEmbd)
        savedHist = ctx.makeF32(cols * shape.streams * c.nEmbd)
        bLogits = ctx.makeF32(c.nVocab)
        let used = shape.used
        let most = Qwen4MetalEngine.narrow
        routeArgs = ctx.device.makeBuffer(
            length: most * 3 * used * 256,
            options: .storageModeShared)!
        dEg = ctx.makeF32(most * used * shape.expertFF)
        dEu = ctx.makeF32(most * used * shape.expertFF)
        dEy = ctx.makeF32(most * used * c.nEmbd)
        if let ds = try DraftShape(model.gguf) {
            drafter = Qwen4MetalDraft(model.gguf, ds, ctx: ctx, map: map,
                                      embed: model.tokEmbd,
                                      head: model.output)
            tapLayers = ds.targets
        }
        reset()
    }

    public func requestStop() { stopSignal.raise() }
    public func shouldStop() -> Bool { stopSignal.raisedNow }

    public func reset() {
        pos = 0
        recSlot = 0
        prev = []
        stopSignal.clear()
        for (_, b) in conv { memset(b.contents(), 0, b.length) }
        for (_, b) in rec { memset(b.contents(), 0, b.length) }
        for (_, p) in kv { p.truncate(to: 0) }
        for il in carries.keys { carryAt[il] = 0 }
        memset(hist.contents(), 0, hist.length)
        spool.queue = []
        drafter?.truncate(to: 0)
        cycle = nil
        ropeShift = 0
        firsts = []
        uploaded = 0
    }

    public var gpuSeconds: Double { ctx.clock.elapsed }
    public func drainGPUSeconds() -> Double { ctx.clock.drain() }

    private func off(_ t: GGUFTensor) -> WeightRef {
        ctx.window(UInt64(t.base - map))
    }

    private func rows(_ N: Int) -> Q4Scratch {
        if scratch == nil || scratchRows < N {
            scratch = Q4Scratch(ctx, cfg, shape, N: N)
            scratchRows = N
        }
        return scratch!
    }

    private var inflight: [MTLCommandBuffer] = []

    private func commit(_ cb: MTLCommandBuffer, _ tag: String) {
        cb.commit()
        cb.waitUntilCompleted()
        let ok = GPUGate.shared.verdict(inflight + [cb], tag)
        for done in inflight + [cb] { ctx.clock.add(done) }
        inflight = []
        for (_, pool) in stores { pool.touch() }
        if !ok { gpuFault = true }
    }

    static let flushEvery = 10

    private func flushed(_ p: Pass, _ il: Int) -> Pass {
        var out = p
        let every = Qwen4MetalEngine.flushEvery
        if profiler == nil && il % every == every - 1 {
            p.e.endEncoding()
            p.cb.commit()
            inflight.append(p.cb)
            out = open()
        }
        return out
    }

    private struct Pass {
        var cb: MTLCommandBuffer
        var e: MTLComputeCommandEncoder
        var f: MetalEnc
    }

    private var profiler: GPUProfile?
    public private(set) var hostMs: [String: Double] = [:]

    public func clearHost() { hostMs = [:] }

    private func timed<T>(_ tag: String, _ body: () -> T) -> T {
        let t0 = Date()
        let out = body()
        hostMs[tag, default: 0] += Date().timeIntervalSince(t0) * 1000
        return out
    }

    public func profile(_ ids: [Int32]) -> [(kernel: String, ms: Double)] {
        let prof = GPUProfile(ctx: ctx)
        profiler = prof
        chunk(ids)
        profiler = nil
        var by: [String: Double] = [:]
        for row in prof.rows {
            let kind = row.tensor.split(separator: ".")
                .drop { part in part == "blk" || Int(part) != nil }
                .joined(separator: ".")
            let gb = Double(row.bytes) / 1e6 / max(row.ms, 1e-6)
            by[row.kernel + " " + kind, default: 0] += row.ms
            by["  GB/s " + row.kernel + " " + kind] = gb
        }
        return by.map { k, v in (k, v) }.sorted { a, b in a.ms > b.ms }
    }

    private func open() -> Pass {
        var out: Pass
        if let prof = profiler {
            let f = MetalEnc(ctx: ctx, profile: prof)
            out = Pass(cb: ctx.queue.makeCommandBuffer()!, e: f.e, f: f)
        } else {
            out = plain()
        }
        return out
    }

    private func plain() -> Pass {
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        return Pass(cb: cb, e: e, f: MetalEnc(ctx: ctx, e: e,
                                              concurrent: true))
    }

    private func cut(_ p: Pass, _ tag: String) -> Pass {
        var out = p
        if let prof = profiler {
            prof.cut(p.f.sync)
        } else {
            p.e.endEncoding()
            commit(p.cb, tag)
            out = open()
        }
        return out
    }

    private func settle(_ c: Cycle, _ m: Int) {
        GPUGate.shared.pace()
        let p = plain()
        if let ple = shape.ple, let b = scratch {
            p.f.q4PleHist(x: b.normed, old: savedHist, hist: hist,
                          wide: cfg.nEmbd * shape.streams, cols: ple.history,
                          m: m)
        }
        for (il, pair) in carries {
            let at = c.carryAt[il] ?? 0
            p.f.q4Carry(raw: stage[il]!, from: pair[at], to: pair[1 - at],
                        args: Q4CarryArgs(dim: UInt32(shape.indexDim),
                                          pos0: UInt32(c.p0), n: UInt32(m),
                                          carried: UInt32(c.p0 % shape.pool),
                                          pool: UInt32(shape.pool)))
            carryAt[il] = 1 - at
        }
        p.e.endEncoding()
        commit(p.cb, "q4.settle")
        for (_, pool) in kv { pool.truncate(to: c.p0 + m) }
        drafter?.truncate(to: c.p0 + m)
        pos = c.p0 + m
        prev = Array((c.prev + c.fed.prefix(m))
            .suffix(max(1, shape.ple?.gram ?? 1)))
        recSlot = (c.slot0 + m) % Qwen4MetalEngine.slots
        cutFirsts(pos)
    }

    public var visionMerge: Int?
    public var softTokens: Bool { visionMerge != nil }
    private var ropeShift = 0
    private var feed: SoftPlan?
    private var firsts: [Int32] = []
    private var uploaded = 0
    private var bFirsts: MTLBuffer?
    private var bPos3: MTLBuffer?

    private func cutFirsts(_ at: Int) {
        let keep = (at + shape.pool - 1) / shape.pool * 3
        if firsts.count > keep { firsts.removeLast(firsts.count - keep) }
        uploaded = min(uploaded, firsts.count)
    }

    private func places(_ N: Int, at: Int?) -> [(Int32, Int32, Int32)] {
        var out: [(Int32, Int32, Int32)] = []
        if let f = feed, let at {
            out = Array(f.places[at ..< at + N])
        } else {
            out = (0..<N).map { k in
                let p = Int32(pos + k + ropeShift)
                return (p, p, p)
            }
        }
        return out
    }

    private func noteFirsts(_ triples: [(Int32, Int32, Int32)]) {
        for (k, t) in triples.enumerated() where (pos + k) % shape.pool == 0 {
            firsts += [t.0, t.1, t.2]
        }
        bFirsts = grown(bFirsts, firsts.count)
        let dst = bFirsts!.contents().assumingMemoryBound(to: Int32.self)
        for k in uploaded ..< firsts.count { dst[k] = firsts[k] }
        uploaded = firsts.count
    }

    private func softRows(_ N: Int, at: Int?) -> [ArraySlice<Float>?] {
        var out: [ArraySlice<Float>?] = []
        if let f = feed, let at {
            out = (0..<N).map { k in f.feature(at + k, width: cfg.nEmbd) }
        }
        return out
    }

    private func embedSoft(_ ids: [Int32], _ rows: [ArraySlice<Float>?],
                           _ b: Q4Scratch) {
        let n = cfg.nEmbd
        let xp = b.x.contents().assumingMemoryBound(to: Float.self)
        for (k, row) in rows.enumerated() {
            if let row {
                row.withUnsafeBufferPointer { r in
                    _ = memcpy(xp + k * n, r.baseAddress!, n * 4)
                }
            } else {
                QB.dequant(model.tokEmbd, row: Int(ids[k]), count: n,
                           into: xp + k * n)
            }
        }
    }

    private func pos3(_ triples: [(Int32, Int32, Int32)]) -> MTLBuffer {
        bPos3 = grown(bPos3, triples.count * 3)
        let dst = bPos3!.contents().assumingMemoryBound(to: Int32.self)
        for (k, t) in triples.enumerated() {
            dst[k * 3] = t.0
            dst[k * 3 + 1] = t.1
            dst[k * 3 + 2] = t.2
        }
        return bPos3!
    }

    private func chunk(_ ids: [Int32], all: Bool = false,
                       keep: Bool = false, at: Int? = nil) {
        let N = ids.count
        GPUGate.shared.pace()
        let b = rows(N)
        let c = cfg
        let soft = softRows(N, at: at)
        let image = shape.ple?.image ?? 0
        let heard = ids.indices.map { k in
            k < soft.count && soft[k] != nil ? image : ids[k]
        }
        let triples = places(N, at: at)
        noteFirsts(triples)
        let rope = soft.isEmpty ? nil : pos3(triples)
        fillIds(b.ids, ids)
        let pleRows = timed("ple") {
            shape.ple.map { p in pleInput(heard, p, b) } ?? false
        }
        if !soft.isEmpty { embedSoft(ids, soft, b) }
        var p = open()
        ring = StateRing(slot0: recSlot,
                         slots: keep ? Qwen4MetalEngine.slots : 1)
        if keep { p.f.q4Copy(src: hist, dst: savedHist, n: hist.length / 4) }
        if soft.isEmpty {
            p.f.embedBatch(ids: b.ids, weightOff: off(model.tokEmbd),
                           out: b.x, nEmbd: c.nEmbd, N: N,
                           type: model.tokEmbd.type)
        }
        p.f.q4Spread(x: b.x, r: b.r, n: c.nEmbd, streams: shape.streams,
                     N: N)
        p = timed("layers") { layers(p, b, N: N, ple: pleRows, rope: rope) }
        if let d = drafter, let fs = feats {
            d.inject(p.f, feats: fs, rows: N, pos: pos)
        }
        mix(p.f, w.head, b, N: N)
        if all {
            vLogits = grown(vLogits, N * c.nVocab)
            p.f.gemm(model.output, X: b.cur, out: vLogits!,
                     off: off(model.output), N: N)
        } else {
            let last = (N - 1) * c.nEmbd * MemoryLayout<Float>.stride
            p.f.gemv(model.output, x: b.cur, out: bLogits,
                     off: off(model.output), xOffBytes: last)
        }
        if let prof = profiler {
            prof.close(p.f.sync)
        } else {
            p.e.endEncoding()
            timed("wait") { commit(p.cb, "q4.head") }
        }
        if !gpuFault {
            pos += N
            prev = Array((prev + heard)
                .suffix(max(1, shape.ple?.gram ?? 1)))
            if !keep { recSlot = 0 }
        }
    }

    private func layers(_ start: Pass, _ b: Q4Scratch, N: Int,
                        ple pleRows: Bool, rope: MTLBuffer?) -> Pass {
        var p = start
        var il = 0
        while il < cfg.nLayer && !gpuFault {
            p = flushed(layer(p, il, b, N: N, ple: pleRows, rope: rope), il)
            il += 1
        }
        return p
    }

    private func layer(_ start: Pass, _ il: Int, _ b: Q4Scratch, N: Int,
                       ple pleRows: Bool, rope: MTLBuffer?) -> Pass {
        let c = cfg
        let L = w.layers[il]
        var p = start
        if let k = tapLayers.firstIndex(of: il) {
            let n = cfg.nEmbd
            feats = grown(feats, N * n * tapLayers.count)
            p.f.q4Mean(r: b.r, dst: feats!, n: n, streams: shape.streams,
                       stride: n * tapLayers.count, off: k * n, N: N)
        }
        if let ple = L.ple, pleRows {
            gathered()
            encodePLE(p.f, ple, b, N: N)
        }
        mix(p.f, L.attnMix, b, N: N)
        if let g = L.gdn {
            gdnLayer(p.f, g, il, b, N: N)
        } else {
            let sparse = !dense(N)
            pick(p.f, L.indexer!, il, b, N: N, sparse: sparse, rope: rope)
            attnLayer(p.f, L.attn!, il, b, N: N, sparse: sparse, rope: rope)
        }
        p.f.q4Combine(r: b.r, out: b.out, li: b.li, n: c.nEmbd,
                      streams: shape.streams, width: width,
                      rank: shape.rank, N: N)
        mix(p.f, L.ffnMix, b, N: N)
        shared(p.f, L.moe, b, N: N)
        if N <= Qwen4MetalEngine.narrow {
            decodeExperts(p.f, L.moe, b, N: N)
        } else if grouped(L.moe) && groups {
            groupedExperts(p.f, L.moe, b, N: N)
        } else {
            p = cut(p, "q4.layer")
            let routed = timed("route") { route(b, N: N) }
            looped(p.f, L.moe, b, routed, N: N)
        }
        p.f.q4Combine(r: b.r, out: b.moe, li: b.li, n: c.nEmbd,
                      streams: shape.streams, width: width,
                      rank: shape.rank, N: N)
        return p
    }

    private var width: Int { shape.rank + shape.streams }

    private var cellStride: Int { shape.indexTop + shape.pool }

    private var stage: [Int: MTLBuffer] = [:]
    private var pooled: [Int: MTLBuffer] = [:]
    private var carries: [Int: [MTLBuffer]] = [:]
    private var carryAt: [Int: Int] = [:]
    private var qIdx: MTLBuffer?
    var tapLayers: [Int] = []
    var feats: MTLBuffer?
    private var scores: MTLBuffer?

    private func grown(_ buf: MTLBuffer?, _ floats: Int) -> MTLBuffer {
        ctx.grown(buf, floats: floats, kept: true)
    }

    private func dense(_ N: Int) -> Bool {
        (pos + N) / shape.pool <= shape.indexTop / shape.pool
    }

    private func pick(_ f: MetalEnc, _ ix: Qwen4Indexer, _ il: Int,
                      _ b: Q4Scratch, N: Int, sparse: Bool,
                      rope: MTLBuffer?) {
        let d = shape.indexDim, pool = shape.pool
        stage[il] = grown(stage[il], N * d)
        pooled[il] = grown(pooled[il], ((pos + N) / pool + 1) * d)
        if carries[il] == nil {
            carries[il] = [ctx.makeF32(pool * d), ctx.makeF32(pool * d)]
            carryAt[il] = 0
        }
        let from = carries[il]![carryAt[il]!]
        let to = carries[il]![1 - carryAt[il]!]
        keys(f, ix.k, x: b.cur, out: stage[il]!, N: N)
        let first = pos / pool, done = (pos + N) / pool
        if done > first {
            f.q4Pool(raw: stage[il]!, carry: from, pooled: pooled[il]!,
                     normOff: off(ix.kNorm), firsts: bFirsts!,
                     args: Q4PoolArgs(
                         woff: off(ix.kNorm).local, dim: UInt32(d),
                         pool: UInt32(pool), first: UInt32(first),
                         pos0: UInt32(pos), carried: UInt32(pos % pool),
                         nRot: UInt32(cfg.nRot), base: cfg.ropeBase,
                         eps: cfg.eps), blocks: done - first)
        }
        f.q4Carry(raw: stage[il]!, from: from, to: to,
                  args: Q4CarryArgs(dim: UInt32(d), pos0: UInt32(pos),
                                    n: UInt32(N), carried: UInt32(pos % pool),
                                    pool: UInt32(pool)))
        carryAt[il] = 1 - carryAt[il]!
        if sparse { score(f, ix, il, b, N: N, rope: rope) }
    }

    private func keys(_ f: MetalEnc, _ w: GGUFTensor, x: MTLBuffer,
                      out: MTLBuffer, N: Int) {
        if tiled32(w, N) {
            f.gemm(w, X: x, out: out, off: off(w), N: N, exact: true)
        } else {
            let wide = widened(w)
            f.gemmRows(wide.tensor, X: x, out: out, off: wide.ref, N: N)
        }
    }

    private func tiled32(_ w: GGUFTensor, _ N: Int) -> Bool {
        N > MetalEnc.narrowMax && w.dims[0] % 32 == 0
    }

    private var wideKeys: [String: (tensor: GGUFTensor, ref: WeightRef)] = [:]

    private func widened(_ w: GGUFTensor)
        -> (tensor: GGUFTensor, ref: WeightRef) {
        if wideKeys[w.name] == nil {
            let k = w.dims[0], m = w.dims[1]
            let buf = ctx.makeF32(k * m)
            let p = buf.contents().assumingMemoryBound(to: Float.self)
            for row in 0..<m {
                QB.dequant(w, row: row, count: k, into: p + row * k)
            }
            wideKeys[w.name] = (
                GGUFTensor(name: w.name, dims: w.dims, type: .f32,
                           base: UnsafeRawPointer(buf.contents()),
                           byteCount: k * m * MemoryLayout<Float>.stride),
                WeightRef(buf: buf, local: 0))
        }
        return wideKeys[w.name]!
    }

    private func turn(_ f: MetalEnc, _ x: MTLBuffer, headDim: Int,
                      heads: Int, N: Int, rope: MTLBuffer?) {
        if let rope {
            f.ropeMBatch(x: x, pos3: rope, headDim: headDim, nHead: heads,
                         nRot: cfg.nRot, base: cfg.ropeBase, N: N)
        } else {
            f.ropeBatch(x: x, headDim: headDim, nHead: heads, nRot: cfg.nRot,
                        base: cfg.ropeBase, basePos: pos + ropeShift, N: N)
        }
    }

    private func score(_ f: MetalEnc, _ ix: Qwen4Indexer, _ il: Int,
                       _ b: Q4Scratch, N: Int, rope: MTLBuffer?) {
        let d = shape.indexDim, heads = shape.indexHeads, pool = shape.pool
        let width = (pos + N) / pool
        qIdx = grown(qIdx, N * heads * d)
        scores = grown(scores, N * width)
        keys(f, ix.q, x: b.cur, out: qIdx!, N: N)
        f.rmsnormRows(x: qIdx!, xoff: 0, d: d, rows: N * heads,
                      weightOff: off(ix.qNorm), eps: cfg.eps)
        turn(f, qIdx!, headDim: d, heads: heads, N: N, rope: rope)
        f.q4Score(q: qIdx!, pooled: pooled[il]!, score: scores!,
                  args: Q4ScoreArgs(dim: UInt32(d), heads: UInt32(heads),
                                    pool: UInt32(pool), pos0: UInt32(pos),
                                    width: UInt32(width), n: UInt32(N),
                                    scale: 1 / Float(d).squareRoot()))
        f.q4Select(score: scores!, cells: b.cells, count: b.count,
                   args: Q4SelectArgs(pool: UInt32(pool),
                                      top: UInt32(shape.indexTop / pool),
                                      pos0: UInt32(pos), width: UInt32(width),
                                      stride: UInt32(cellStride)), N: N)
    }

    private func fillIds(_ buf: MTLBuffer, _ ids: [Int32]) {
        let p = buf.contents().assumingMemoryBound(to: Int32.self)
        for k in 0..<ids.count { p[k] = ids[k] }
    }

    private func pleInput(_ ids: [Int32], _ p: PLEShape,
                          _ b: Q4Scratch) -> Bool {
        let per = p.heads * p.width
        nonisolated(unsafe) let dst = b.emb.contents()
            .assumingMemoryBound(to: Float.self)
        let rows = ids.indices.map { t in
            Qwen4Math.pleRows(ids[t], prev: prev + ids[..<t], p)
        }
        if table, let found = w.table {
            nonisolated(unsafe) let table = found
            let width = p.width
            let group = DispatchGroup()
            DispatchQueue.global(qos: .userInitiated).async(group: group) {
                DispatchQueue.concurrentPerform(iterations: rows.count) { t in
                    for (h, row) in rows[t].enumerated() {
                        GQ.gather(table, row: row, from: 0, count: width,
                                  into: dst + t * per + h * width)
                    }
                }
            }
            gathering = group
        }
        return w.table != nil && table
    }

    private var gathering: DispatchGroup?

    private func gathered() {
        if let group = gathering {
            timed("ple wait") { group.wait() }
            gathering = nil
        }
    }

    private func encodePLE(_ f: MetalEnc, _ ple: Qwen4PLE, _ b: Q4Scratch,
                           N: Int) {
        let c = cfg, n = c.nEmbd, hc = shape.streams, p = shape.ple!
        f.parallel {
            f.gemm(ple.key, X: b.emb, out: b.key, off: off(ple.key), N: N)
            f.gemm(ple.value, X: b.emb, out: b.value, off: off(ple.value),
                   N: N)
        }
        f.q4GroupedNorm(x: b.key, weightOff: off(ple.normKey), y: b.kn, n: n,
                        streams: hc, rows: N * hc, eps: c.eps)
        f.q4GroupedNorm(x: b.r, weightOff: off(ple.normQuery), y: b.qn,
                        n: n, streams: hc, rows: N * hc, eps: c.eps)
        f.q4PleGate(key: b.kn, query: b.qn, value: b.value, gated: b.gated,
                    n: n, streams: hc, N: N)
        f.q4GroupedNorm(x: b.gated, weightOff: off(ple.normConv),
                        y: b.normed, n: n, streams: hc, rows: N * hc,
                        eps: c.eps)
        f.q4PleConv(x: b.normed, gated: b.gated, r: b.r, hist: hist,
                    weightOff: off(ple.conv), type: ple.conv.type,
                    wide: n * hc, N: N,
                    cols: p.history, kernel: p.kernel, dilation: p.gram)
    }

    private func mix(_ f: MetalEnc, _ m: Qwen4Mixer, _ b: Q4Scratch,
                     N: Int) {
        let c = cfg, n = c.nEmbd, hc = shape.streams
        f.q4GroupedNorm(x: b.r, weightOff: off(m.norm), y: b.xn, n: n,
                        streams: hc, rows: N * hc, eps: c.eps)
        f.gemm(m.down, X: b.xn, out: b.li, off: off(m.down), N: N)
        let cols = m.down.dims[1]
        f.q4Lo(li: b.li, lo: b.lo, width: cols, rank: shape.rank,
               streams: hc, N: N)
        f.gemm(m.up, X: b.lo, out: b.gate, off: off(m.up), N: N)
        f.q4Mix(xn: b.xn, gate: b.gate, cur: b.cur, n: n, streams: hc, N: N)
    }

    private func rowsOf(_ t: GGUFTensor, _ from: Int, _ count: Int)
        -> GGUFTensor {
        let k = t.dims[0]
        let bytes = GGUF.rowByteCount(t.type, k)
        return GGUFTensor(name: t.name, dims: [k, count], type: t.type,
                          base: t.base + from * bytes,
                          byteCount: count * bytes)
    }

    private func gdnLayer(_ f: MetalEnc, _ g: Qwen4GDN, _ il: Int,
                          _ b: Q4Scratch, N: Int) {
        let c = cfg
        let qkv = rowsOf(g.qkvz, 0, c.convDim)
        let z = rowsOf(g.qkvz, c.convDim, c.valueDim)
        let beta = rowsOf(g.betaAlpha, 0, c.nVHead)
        let alpha = rowsOf(g.betaAlpha, c.nVHead, c.nVHead)
        f.parallel {
            f.gemm(qkv, X: b.cur, out: b.qkv, off: off(qkv), N: N)
            f.gemm(z, X: b.cur, out: b.z, off: off(z), N: N)
            f.gemm(beta, X: b.cur, out: b.beta, off: off(beta), N: N)
            f.gemm(alpha, X: b.cur, out: b.alpha, off: off(alpha), N: N)
        }
        f.parallel {
            f.gdnGate(bPre: b.beta, aPre: b.alpha, dtOff: off(g.tail.dt),
                      aOff: off(g.tail.a), beta: b.betaG, g: b.g,
                      nV: c.nVHead, count: N * c.nVHead)
            f.gdnConvBatch(qkvMixN: b.qkv, convState: conv[il]!,
                           cwOff: off(g.tail.conv), outN: b.convOut,
                           convDim: c.convDim, dConv: c.dConv, N: N,
                           ring: ring)
        }
        f.l2normRowsBatch(x: b.convOut, d: c.dState,
                          rowsPerTok: 2 * c.nKHead, tokStride: c.convDim,
                          tokens: N, eps: c.eps)
        f.gdnScanBatch(convOutN: b.convOut, keyDim: c.keyDim,
                       valueDim: c.valueDim, convDim: c.convDim, gN: b.g,
                       betaN: b.betaG, S: rec[il]!, oN: b.o, nV: c.nVHead,
                       nK: c.nKHead, dS: c.dState,
                       qScale: 1 / Float(c.dState).squareRoot(), N: N,
                       ring: ring)
        f.rmsnormRows(x: b.o, xoff: 0, d: c.dState, rows: N * c.nVHead,
                      weightOff: off(g.tail.norm), eps: c.eps)
        f.q4MulSigmoid(a: b.o, b: b.z, n: N * c.valueDim)
        f.gemm(g.out, X: b.o, out: b.out, off: off(g.out), N: N)
    }

    private func attnLayer(_ f: MetalEnc, _ a: AttnWeights, _ il: Int,
                           _ b: Q4Scratch, N: Int, sparse: Bool,
                           rope: MTLBuffer?) {
        let c = cfg
        let kvDim = c.headDim * c.nHeadKV
        f.parallel {
            f.gemm(a.wq, X: b.cur, out: b.qFull, off: off(a.wq), N: N)
            f.gemm(a.wk, X: b.cur, out: b.k1, off: off(a.wk), N: N)
            f.gemm(a.wv, X: b.cur, out: b.v1, off: off(a.wv), N: N)
        }
        f.splitQGateBatch(qFullN: b.qFull, qN: b.q, gateN: b.aGate,
                          hd: c.headDim, nH: c.nHead, N: N)
        f.rmsnormRows(x: b.q, xoff: 0, d: c.headDim, rows: N * c.nHead,
                      weightOff: off(a.qNorm), eps: c.eps)
        f.rmsnormRows(x: b.k1, xoff: 0, d: c.headDim, rows: N * c.nHeadKV,
                      weightOff: off(a.kNorm), eps: c.eps)
        turn(f, b.q, headDim: c.headDim, heads: c.nHead, N: N, rope: rope)
        turn(f, b.k1, headDim: c.headDim, heads: c.nHeadKV, N: N,
             rope: rope)
        let pool = kv[il]!
        pool.appendBatch(N)
        f.kvAppendBatch(kCurN: b.k1, vCurN: b.v1, kAddr: pool.kAddr,
                        vAddr: pool.vAddr, pages: pool.residentPages,
                        kvDim: kvDim, basePos: pos, P: pool.P, N: N)
        let scale = 1 / Float(c.headDim).squareRoot()
        if sparse && N <= MetalEnc.narrowMax {
            f.attnList(q: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                       pages: pool.residentPages, gate: b.aGate,
                       out: b.attnOut, cells: b.cells, count: b.count,
                       hd: c.headDim, nH: c.nHead, nKV: c.nHeadKV,
                       kvDim: kvDim, P: pool.P, scale: scale,
                       stride: cellStride, N: N)
        } else if N <= MetalEnc.narrowMax {
            f.attnRows(qN: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                       pages: pool.residentPages, gateN: b.aGate,
                       outN: b.attnOut, hd: c.headDim, nH: c.nHead,
                       nKV: c.nHeadKV, kvDim: kvDim, P: pool.P,
                       scale: scale, basePos: pos, N: N, gated: 1)
        } else {
            f.attnBatch(qN: b.q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                        pages: pool.residentPages, gateN: b.aGate,
                        outN: b.attnOut, hd: c.headDim, nH: c.nHead,
                        nKV: c.nHeadKV, kvDim: kvDim, P: pool.P,
                        scale: scale, basePos: pos, N: N, gated: 1,
                        picked: sparse ? picked(f, b, N: N) : nil)
        }
        f.gemm(a.wo, X: b.attnOut, out: b.out, off: off(a.wo), N: N)
    }

    private var bits: MTLBuffer?

    private func picked(_ f: MetalEnc, _ b: Q4Scratch, N: Int) -> AttnPicked {
        let words = (pos + N) / shape.pool / 32 + 1
        bits = grown(bits, N * words)
        f.q4Bits(cells: b.cells, count: b.count,
                 args: Q4BitsArgs(stride: UInt32(cellStride),
                                  words: UInt32(words),
                                  pool: UInt32(shape.pool)),
                 bits: bits!, N: N)
        return AttnPicked(bits: bits!, words: words, pool: shape.pool)
    }

    private func shared(_ f: MetalEnc, _ m: Qwen4MoE, _ b: Q4Scratch,
                        N: Int) {
        let router = GGUFTensor(name: m.sharedRouter.name,
                                dims: [cfg.nEmbd, 1], type: .f32,
                                base: m.sharedRouter.base,
                                byteCount: m.sharedRouter.byteCount)
        f.parallel {
            f.gemm(m.sharedGate, X: b.cur, out: b.sg,
                   off: off(m.sharedGate), N: N)
            f.gemm(m.sharedUp, X: b.cur, out: b.su, off: off(m.sharedUp),
                   N: N)
            f.gemm(router, X: b.cur, out: b.ss, off: off(router), N: N)
            f.gemm(m.router, X: b.cur, out: b.logits, off: off(m.router),
                   N: N, exact: tiled32(m.router, N))
        }
        if routerPairs != nil {
            routerPairs!.append(routerPair(f, m.router, b, N: N))
        }
        f.siluMul(a: b.sg, b: b.su, n: N * shape.sharedFF)
        f.gemm(m.sharedDown, X: b.sg, out: b.sy, off: off(m.sharedDown),
               N: N)
        f.q4GateShared(out: b.moe, shared: b.sy, s: b.ss, n: cfg.nEmbd, N: N)
    }

    private struct RouterPair {
        let laid: MTLBuffer
        let decoded: MTLBuffer
        let rows: Int
    }

    private var routerPairs: [RouterPair]?

    private func routerPair(_ f: MetalEnc, _ router: GGUFTensor,
                            _ b: Q4Scratch, N: Int) -> RouterPair {
        let floats = N * shape.experts
        let pair = RouterPair(laid: ctx.makeF32(floats),
                              decoded: ctx.makeF32(floats), rows: N)
        f.q4Copy(src: b.logits, dst: pair.laid, n: floats)
        f.gemmRows(router, X: b.cur, out: pair.decoded, off: off(router),
                   N: N)
        return pair
    }

    private func flips(_ pair: RouterPair) -> (sets: Int, orders: Int) {
        let ne = shape.experts, used = shape.used
        let x = pair.laid.contents().assumingMemoryBound(to: Float.self)
        let y = pair.decoded.contents().assumingMemoryBound(to: Float.self)
        var a = [Int32](repeating: 0, count: used)
        var b = [Int32](repeating: 0, count: used)
        var w = [Float](repeating: 0, count: used)
        var out = (sets: 0, orders: 0)
        for t in 0..<pair.rows {
            Qwen4MetalEngine.topPicks(x + t * ne, experts: ne, into: &a,
                                      weights: &w, used: used)
            Qwen4MetalEngine.topPicks(y + t * ne, experts: ne, into: &b,
                                      weights: &w, used: used)
            if Set(a) != Set(b) { out.sets += 1 }
            if a != b { out.orders += 1 }
        }
        return out
    }

    public func checkRouter(_ ids: [Int32]) -> (rows: Int, sets: Int,
                                                orders: Int) {
        var out = (rows: 0, sets: 0, orders: 0)
        var at = 0
        reset()
        gpuFault = false
        while at < ids.count && !gpuFault {
            let n = min(span, ids.count - at)
            routerPairs = []
            chunk(Array(ids[at ..< at + n]))
            for pair in routerPairs ?? [] {
                let found = flips(pair)
                out = (out.rows + pair.rows, out.sets + found.sets,
                       out.orders + found.orders)
            }
            at += n
        }
        routerPairs = nil
        reset()
        return out
    }

    private struct Routed {
        let expert: Int
        let from: Int
        let count: Int
    }

    private static func topPicks(_ row: UnsafePointer<Float>, experts ne: Int,
                                 into pick: UnsafeMutablePointer<Int32>,
                                 weights w: UnsafeMutablePointer<Float>,
                                 used: Int) {
        var logit = [Float](repeating: 0, count: used)
        var n = 0
        for e in 0..<ne {
            let v = row[e]
            var at = min(n, used)
            while at > 0 && logit[at - 1] < v { at -= 1 }
            if at < used {
                var j = min(n, used - 1)
                while j > at {
                    pick[j] = pick[j - 1]
                    logit[j] = logit[j - 1]
                    j -= 1
                }
                pick[at] = Int32(e)
                logit[at] = v
                n += 1
            }
        }
        var total: Float = 0
        for k in 0..<used { total += expf(logit[k] - logit[0]) }
        for k in 0..<used { w[k] = expf(logit[k] - logit[0]) / total }
    }

    private func route(_ b: Q4Scratch, N: Int) -> [Routed] {
        nonisolated(unsafe) let lg = b.logits.contents()
            .assumingMemoryBound(to: Float.self)
        let ne = shape.experts, used = shape.used
        var pick = [Int32](repeating: 0, count: N * used)
        var weight = [Float](repeating: 0, count: N * used)
        pick.withUnsafeMutableBufferPointer { pp in
            weight.withUnsafeMutableBufferPointer { wp in
                nonisolated(unsafe) let p = pp.baseAddress!
                nonisolated(unsafe) let w = wp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: N) { t in
                    Qwen4MetalEngine.topPicks(lg + t * ne, experts: ne,
                                              into: p + t * used,
                                              weights: w + t * used,
                                              used: used)
                }
            }
        }
        var start = [Int](repeating: 0, count: ne + 1)
        for e in pick { start[Int(e) + 1] += 1 }
        for e in 0..<ne { start[e + 1] += start[e] }
        let ids = b.picks.contents().assumingMemoryBound(to: Int32.self)
        let ws = b.weights.contents().assumingMemoryBound(to: Float.self)
        var fill = start
        for (at, e) in pick.enumerated() {
            ids[fill[Int(e)]] = Int32(at / used)
            ws[fill[Int(e)]] = weight[at]
            fill[Int(e)] += 1
        }
        return (0..<ne).filter { e in start[e + 1] > start[e] }.map { e in
            Routed(expert: e, from: start[e], count: start[e + 1] - start[e])
        }
    }

    static let narrow = 8

    private func decodeExperts(_ f: MetalEnc, _ m: Qwen4MoE, _ b: Q4Scratch,
                               N: Int) {
        let n = cfg.nEmbd, ff = shape.expertFF, used = shape.used
        let gate = off(m.gate), up = off(m.up), down = off(m.down)
        let g = MetalEnc.iqArgs(m.gate.type), u = MetalEnc.iqArgs(m.up.type)
        let dn = MetalEnc.iqArgs(m.down.type)
        let one = Qwen4MoE.slice(m.gate, 0)
        let oneUp = Qwen4MoE.slice(m.up, 0)
        let oneDown = Qwen4MoE.slice(m.down, 0)
        let route = Q4RouteArgs(
                      gate: gate.local, up: up.local, down: down.local,
                      gateStride: UInt64(one.byteCount),
                      upStride: UInt64(oneUp.byteCount),
                      downStride: UInt64(oneDown.byteCount),
                      experts: UInt32(shape.experts), used: UInt32(used),
                      K: UInt32(n), F: UInt32(ff), tyG: g.ty, blkG: g.blk,
                      tyU: u.ty, blkU: u.blk, tyD: dn.ty, blkD: dn.blk)
        f.parallel {
            for t in 0..<N {
                f.q4Route(logits: b.logits, weight: b.weights,
                          args: routeArgs, route: route, row: t)
            }
        }
        let size = 256, fl = MemoryLayout<Float>.stride
        f.parallel {
            for t in 0..<N {
                for k in 0..<used {
                    let at = t * used + k, arg = 3 * used * t + k
                    f.gemvAt(one, rows: ff, buf: gate.buf, x: b.cur,
                             xOffBytes: t * n * fl, out: dEg,
                             outOffBytes: at * ff * fl, args: routeArgs,
                             argsOffBytes: arg * size)
                    f.gemvAt(oneUp, rows: ff, buf: up.buf, x: b.cur,
                             xOffBytes: t * n * fl, out: dEu,
                             outOffBytes: at * ff * fl, args: routeArgs,
                             argsOffBytes: (arg + used) * size)
                }
            }
        }
        f.siluMul(a: dEg, b: dEu, n: N * used * ff)
        f.parallel {
            for t in 0..<N {
                for k in 0..<used {
                    let at = t * used + k, arg = 3 * used * t + k
                    f.gemvAt(oneDown, rows: n, buf: down.buf, x: dEg,
                             xOffBytes: at * ff * fl, out: dEy,
                             outOffBytes: at * n * fl, args: routeArgs,
                             argsOffBytes: (arg + 2 * used) * size)
                }
            }
        }
        f.parallel {
            for t in 0..<N {
                f.q4MoeSum(y: dEy, weight: b.weights, out: b.moe, n: n,
                           used: used, row: t)
            }
        }
    }

    private var bTiles, bInv, bXe, bEg, bEu, bEy: MTLBuffer?
    private var bSeat, bShare, bGrid: MTLBuffer?
    var groups = true

    public func checkGroups(_ ids: [Int32]) -> (looped: Double,
                                               grouped: Double) {
        var out: [Double] = []
        for on in [false, true] {
            reset()
            groups = on
            chunk(ids, all: true)
            let lp = vLogits!.contents().assumingMemoryBound(to: Float.self)
            var nll = 0.0
            for t in 0 ..< ids.count - 1 {
                let row = lp + t * cfg.nVocab
                var top = row[0]
                for v in 0 ..< cfg.nVocab { top = max(top, row[v]) }
                var sum = 0.0
                for v in 0 ..< cfg.nVocab { sum += Double(expf(row[v] - top)) }
                nll += log(sum) - Double(row[Int(ids[t + 1])] - top)
            }
            out.append(exp(nll / Double(ids.count - 1)))
        }
        groups = true
        reset()
        return (out[0], out[1])
    }

    private func grouped(_ m: Qwen4MoE) -> Bool {
        [m.gate, m.up, m.down].allSatisfy { t in
            MetalEnc.idTileTypes.contains(t.type)
        }
    }

    private func groupedExperts(_ f: MetalEnc, _ m: Qwen4MoE,
                                _ b: Q4Scratch, N: Int) {
        let n = cfg.nEmbd, ff = shape.expertFF, P = N * shape.used
        bSeat = grown(bSeat, (N * shape.experts + 3) / 4)
        bShare = grown(bShare, P)
        bTiles = grown(bTiles, (P / 32 + shape.experts) * 3)
        bGrid = grown(bGrid, 6)
        bInv = grown(bInv, P)
        bXe = grown(bXe, P * n)
        bEg = grown(bEg, P * ff)
        bEu = grown(bEu, P * ff)
        bEy = grown(bEy, P * n)
        f.q4Picks(logits: b.logits, weight: bShare!, seat: bSeat!,
                  experts: shape.experts, used: shape.used, N: N)
        f.q4Tiles(Q4TileBuffers(seat: bSeat!, weight: bShare!, rows: b.picks,
                                sorted: b.weights, inv: bInv!,
                                tiles: bTiles!, grid: bGrid!),
                  args: Q4TileArgs(rows: UInt32(N), used: UInt32(shape.used),
                                   experts: UInt32(shape.experts),
                                   rowsUp: UInt32((ff + 63) / 64),
                                   rowsDown: UInt32((n + 63) / 64)))
        f.q4GatherRows(src: b.cur, idx: b.picks, idxOff: 0, dst: bXe!,
                       width: n, rows: P)
        f.parallel {
            f.gemmId(Qwen4MoE.slice(m.gate, 0), off: off(m.gate), X: bXe!,
                     out: bEg!, tiles: bTiles!, grid: bGrid!, gridOffBytes: 0)
            f.gemmId(Qwen4MoE.slice(m.up, 0), off: off(m.up), X: bXe!,
                     out: bEu!, tiles: bTiles!, grid: bGrid!, gridOffBytes: 0)
        }
        f.siluMul(a: bEg!, b: bEu!, n: P * ff)
        f.gemmId(Qwen4MoE.slice(m.down, 0), off: off(m.down), X: bEg!,
                 out: bEy!, tiles: bTiles!, grid: bGrid!, gridOffBytes: 12)
        f.q4PairSum(y: bEy!, weight: b.weights, inv: bInv!, out: b.moe,
                    n: n, used: shape.used, N: N)
    }

    private func looped(_ f: MetalEnc, _ m: Qwen4MoE, _ b: Q4Scratch,
                        _ routed: [Routed], N: Int) {
        let n = cfg.nEmbd, ff = shape.expertFF
        for r in routed {
            let gate = Qwen4MoE.slice(m.gate, r.expert)
            let up = Qwen4MoE.slice(m.up, r.expert)
            let down = Qwen4MoE.slice(m.down, r.expert)
            let at = r.from * 4
            f.q4GatherRows(src: b.cur, idx: b.picks, idxOff: at, dst: b.xe,
                           width: n, rows: r.count)
            f.gemm(gate, X: b.xe, out: b.eg, off: off(gate), N: r.count)
            f.gemm(up, X: b.xe, out: b.eu, off: off(up), N: r.count)
            f.siluMul(a: b.eg, b: b.eu, n: r.count * ff)
            f.gemm(down, X: b.eg, out: b.ey, off: off(down), N: r.count)
            f.q4ScatterAdd(src: b.ey, idx: b.picks, w: b.weights, off: at,
                           dst: b.moe, width: n, rows: r.count)
        }
    }

    public struct Bookmark: @unchecked Sendable {
        let pos: Int
        let conv: [Int: [Float]]
        let rec: [Int: [Float]]
        let kv: [Int: MetalKVPool.Snapshot]
        let hist: [Float]
        let prev: [Int32]
        let carry: [Int: [Float]]
        let carryAt: [Int: Int]
        let ropeShift: Int
    }

    private func copyOut(_ b: MTLBuffer) -> [Float] {
        Array(b.f32(b.length / 4))
    }

    private func copyIn(_ a: [Float], _ b: MTLBuffer) {
        a.withUnsafeBytes { raw in
            _ = memcpy(b.contents(), raw.baseAddress!, raw.count)
        }
    }

    private func slotOut(_ b: MTLBuffer) -> [Float] {
        let per = b.length / 4 / Qwen4MetalEngine.slots
        let at = b.contents().assumingMemoryBound(to: Float.self)
            + recSlot * per
        return Array(UnsafeBufferPointer(start: at, count: per))
    }

    public func bookmark() -> Bookmark {
        Bookmark(pos: pos, conv: conv.mapValues(slotOut),
                 rec: rec.mapValues(slotOut),
                 kv: kv.mapValues { pool in pool.snapshot() },
                 hist: copyOut(hist), prev: prev,
                 carry: carries.mapValues { pair in
                     copyOut(pair[0]) + copyOut(pair[1])
                 }, carryAt: carryAt, ropeShift: ropeShift)
    }

    public func restore(_ b: Bookmark) {
        pos = b.pos
        prev = b.prev
        carryAt = carries.mapValues { _ in 0 }
            .merging(b.carryAt) { _, kept in kept }
        for (il, both) in b.carry {
            let half = both.count / 2
            copyIn(Array(both[..<half]), carries[il]![0])
            copyIn(Array(both[half...]), carries[il]![1])
        }
        spool.queue = []
        for (il, a) in b.conv { copyIn(a, conv[il]!) }
        for (il, a) in b.rec { copyIn(a, rec[il]!) }
        for (il, s) in b.kv { kv[il]!.restore(s) }
        copyIn(b.hist, hist)
        recSlot = 0
        drafter?.truncate(to: b.pos)
        cycle = nil
        ropeShift = b.ropeShift
        cutFirsts(b.pos)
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

    static let span = 1024

    public var span: Int { Qwen4MetalEngine.span }
    public var recovery: Recovery { .marksWhenHot }

    public func resume() { stopSignal.clear() }

    public func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
        gpuFault = false
        feed = nil
        if let merge = visionMerge, !soft.isEmpty {
            let plan = SoftPlan(ids, soft, merge: merge, base: pos,
                                shift: ropeShift)
            feed = plan
            ropeShift = plan.shift
        }
        return soft.isEmpty || feed != nil
    }

    public func lay(_ ids: [Int32], at i: Int, most: Int,
                    row: (Int, Int32) -> [Float]?) -> Int {
        gpuFault = false
        let count = min(most, span, ids.count - i)
        chunk(Array(ids[i ..< i + count]), at: feed == nil ? nil : i)
        return gpuFault ? 0 : count
    }

    public func close(_ laid: ArraySlice<Int32>, at position: Int) {
        if feed != nil { Lookup.clear(&spool.look, at: pos) }
        feed = nil
    }

    public func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32 {
        Feed.run(self, ids, soft: soft) { _ in nil }
    }

    public func read() -> [Float]? {
        gpuFault ? nil : Array(bLogits.f32(cfg.nVocab))
    }

    public func single(_ token: Int32) -> [Float]? {
        gpuFault = false
        let c = Cycle(p0: pos, fed: [token], prev: prev, carryAt: carryAt,
                      slot0: recSlot)
        chunk([token], keep: true)
        if gpuFault {
            settle(c, 0)
        } else {
            recSlot = (c.slot0 + 1) % Qwen4MetalEngine.slots
        }
        return read()
    }

    var stores: [Int: MetalKVPool] {
        var out = kv
        for (k, pool) in drafter?.stores ?? [:] { out[k] = pool }
        return out
    }

    static let layout = 0x5134_4C32

    func parkHeader() -> Data {
        var out = Data()
        StateBytes.putHeader(&out)
        StateBytes.putInt(&out, Qwen4MetalEngine.layout)
        StateBytes.putInt(&out, pos)
        PagedStore.putSlots(&out, [conv, rec], slot: recSlot,
                            slots: Qwen4MetalEngine.slots)
        PagedStore.putLens(&out, stores)
        StateBytes.putRaw(&out, hist.contents(), hist.length)
        StateBytes.putInt(&out, prev.count)
        for id in prev { StateBytes.putInt(&out, Int(id)) }
        StateBytes.putInt(&out, ropeShift)
        StateBytes.putInt(&out, firsts.count)
        for v in firsts { StateBytes.putInt(&out, Int(v)) }
        StateBytes.putKeyed(&out, carries) { out, il, pair in
            StateBytes.putInt(&out, carryAt[il] ?? 0)
            StateBytes.putRaw(&out, pair[0].contents(), pair[0].length)
            StateBytes.putRaw(&out, pair[1].contents(), pair[1].length)
        }
        let bytes = pos / shape.pool * shape.indexDim * 4
        StateBytes.putKeyed(&out, pooled) { out, _, b in
            StateBytes.putRaw(&out, b.contents(), min(bytes, b.length))
        }
        return out
    }

    private typealias Block = UnsafeRawBufferPointer

    private func filled(_ src: Block, bytes: Int) -> MTLBuffer? {
        var out: MTLBuffer? = nil
        if src.count == bytes {
            let b = ctx.makeF32(bytes / 4)
            if bytes == 0 || PagedStore.fill(b, src) { out = b }
        }
        return out
    }

    private func carried(_ pairs: [Int: (Int, Block, Block)])
        -> (pairs: [Int: [MTLBuffer]], at: [Int: Int]) {
        let bytes = shape.pool * shape.indexDim * 4
        var out: (pairs: [Int: [MTLBuffer]], at: [Int: Int]) = ([:], [:])
        for (il, item) in pairs where item.0 == 0 || item.0 == 1 {
            if let a = filled(item.1, bytes: bytes),
               let b = filled(item.2, bytes: bytes) {
                out.pairs[il] = [a, b]
                out.at[il] = item.0
            }
        }
        return out
    }

    private func pooledKeys(_ keys: [Int: Block],
                            at: Int) -> [Int: MTLBuffer] {
        let row = shape.indexDim * 4
        var out: [Int: MTLBuffer] = [:]
        for (il, src) in keys where src.count % row == 0
            && src.count / row == at / shape.pool {
            out[il] = filled(src, bytes: src.count)
        }
        return out
    }

    private func indexed(_ pairs: [Int: (Int, Block, Block)],
                         _ keys: [Int: Block], at: Int) -> Bool {
        let layers = Set(kv.keys)
        let named = Set(pairs.keys) == layers && Set(keys.keys) == layers
        let made = carried(named ? pairs : [:])
        let pools = pooledKeys(named ? keys : [:], at: at)
        let whole = named && made.pairs.count == layers.count
            && pools.count == layers.count
        if whole {
            carries = made.pairs
            carryAt = made.at
            pooled = pools
        }
        return whole || (at == 0 && pairs.isEmpty && keys.isEmpty)
    }

    private func laid(_ r: inout StateBytes.Reader) -> ParkRows? {
        let at = r.int()
        var whole = PagedStore.readSlots(&r, [conv, rec],
                                         slots: Qwen4MetalEngine.slots)
        let rows = PagedStore.readLens(&r)
        whole = PagedStore.fill(hist, r.bytes()) && whole
        prev = (0..<r.count()).map { _ in
            Int32(truncatingIfNeeded: r.int())
        }
        let shift = r.int()
        firsts = (0..<r.count()).map { _ in
            Int32(truncatingIfNeeded: r.int())
        }
        uploaded = 0
        let pairs = StateBytes.keyed(&r) { r in
            (r.int(), r.bytes(), r.bytes())
        }
        let keys = StateBytes.keyed(&r) { r in r.bytes() }
        whole = at >= 0 && indexed(pairs, keys, at: at) && whole
        return whole ? ParkRows(pos: at, rows: rows, marks: [shift]) : nil
    }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        r.int() == Qwen4MetalEngine.layout ? laid(&r) : nil
    }

    public func attach(_ dir: URL) throws { try Park.attach(self, dir) }

    func adopt(_ parked: ParkRows?) {
        let at = parked?.pos ?? 0
        if at == 0 { reset() }
        stopSignal.clear()
        spool.queue = []
        cycle = nil
        recSlot = 0
        pos = at
        ropeShift = parked?.marks.first ?? 0
        Lookup.clear(&spool.look, at: pos)
    }

    public func export(_ dir: URL) throws { try Park.export(self, dir) }

    public func flush(_ dir: URL) throws { try Park.flush(self, dir) }

    public func detach() { Park.detach(self) }

    func detached() { reset() }

    public var stateBytes: Int {
        let fixed = (Array(conv.values) + Array(rec.values))
            .reduce(0) { sum, b in sum + b.length / Qwen4MetalEngine.slots }
        let keys = pooled.values.reduce(0) { sum, b in sum + b.length }
        return fixed + hist.length + keys + PagedStore.bytes(stores)
    }

    public var headed: Bool { drafter != nil }
    public var heads = true

    public func loadLookup(_ l: NgramLookup, stops: Set<Int32> = []) {
        spool.look.lookup = l
        spool.look.stops = stops
        Lookup.clear(&spool.look, at: pos)
    }

    public func draft(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let d = drafter, heads, d.len == pos {
            out = timed("draft") {
                Array(d.draft(token, pos0: pos)
                    .prefix(MetalEnc.narrowMax - 1))
            }
        }
        return out
    }

    public func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        gpuFault = false
        let taken = Array(drafts.prefix(Qwen4MetalEngine.slots - 2))
        let fed = [token] + taken
        let c = Cycle(p0: pos, fed: fed, prev: prev, carryAt: carryAt,
                      slot0: recSlot)
        timed("verify") { chunk(fed, all: true, keep: true) }
        cycle = c
        if gpuFault {
            settle(c, 0)
            cycle = nil
        }
        return gpuFault ? nil : taken
    }

    public func picked(_ row: Int) -> Int32 {
        let at = vLogits!.contents().assumingMemoryBound(to: Float.self)
            + row * cfg.nVocab
        return sampled(Array(UnsafeBufferPointer(start: at,
                                                 count: cfg.nVocab)))
    }

    public func keep(_ rows: Int) {
        if let c = cycle {
            if rows < c.fed.count {
                timed("settle") { settle(c, rows) }
            } else {
                recSlot = (c.slot0 + rows) % Qwen4MetalEngine.slots
            }
        }
        cycle = cycle.map { c in
            Cycle(p0: c.p0, fed: Array(c.fed.prefix(rows)), prev: c.prev,
                  carryAt: c.carryAt, slot0: c.slot0)
        }
    }

    public func retract(queued: Int, taken: Int) -> Bool {
        var cleared = false
        if let c = cycle, queued > 0, queued < c.fed.count,
           c.p0 + c.fed.count == pos {
            settle(c, c.fed.count - queued)
            Lookup.rewind(&spool.look,
                          to: max(spool.look.base, spool.look.end - queued))
            cleared = true
        }
        cycle = nil
        return cleared
    }

    public func checkPick() -> String {
        let il = w.layers.firstIndex { L in L.indexer != nil }!
        let ix = w.layers[il].indexer!
        let d = shape.indexDim, pool = shape.pool, n = 4100
        var gen: UInt64 = 7
        let rawRows = (0..<n).map { _ in
            (0..<d).map { _ in
                gen = gen &* 6364136223846793005 &+ 1442695040888963407
                return Float(Int64(bitPattern: gen >> 11) % 2000) / 1000
            }
        }
        let raw = ctx.makeF32(rawRows.flatMap { r in r })
        let carry = ctx.makeF32(pool * d)
        let out = ctx.makeF32((n / pool) * d)
        let shapeIx = Qwen4Math.IndexShape(
            pool: pool, top: shape.indexTop / pool, heads: shape.indexHeads,
            dim: d, nRot: cfg.nRot, base: cfg.ropeBase, eps: cfg.eps)
        var cache = Qwen4Math.IndexCache()
        for (t, r) in rawRows.enumerated() {
            Qwen4Math.remember(r, ix, &cache, shapeIx, pos: t)
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        let f = MetalEnc(ctx: ctx, e: e)
        let ramp = ctx.makeU32(3 * (n / pool + 1))
        let rp = ramp.contents().assumingMemoryBound(to: Int32.self)
        for k in 0 ..< 3 * (n / pool + 1) { rp[k] = Int32(k / 3 * pool) }
        f.q4Pool(raw: raw, carry: carry, pooled: out, normOff: off(ix.kNorm),
                 firsts: ramp,
                 args: Q4PoolArgs(woff: off(ix.kNorm).local, dim: UInt32(d),
                                  pool: UInt32(pool), first: 0, pos0: 0,
                                  carried: 0, nRot: UInt32(cfg.nRot),
                                  base: cfg.ropeBase, eps: cfg.eps),
                 blocks: n / pool)
        let blocks = n / pool
        let sc = (0..<blocks).map { j in Float((j * 7919) % 1000) / 10 }
        let scoreBuf = ctx.makeF32(sc)
        let cells = ctx.makeU32(shape.indexTop + pool)
        let count = ctx.makeU32(1)
        f.q4Select(score: scoreBuf, cells: cells, count: count,
                   args: Q4SelectArgs(pool: UInt32(pool),
                                      top: UInt32(shape.indexTop / pool),
                                      pos0: UInt32(n - 1),
                                      width: UInt32(blocks),
                                      stride: UInt32(shape.indexTop + pool)),
                   N: 1)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let gp = out.contents().assumingMemoryBound(to: Float.self)
        var worst: Float = 0
        for j in 0..<blocks {
            for k in 0..<d {
                worst = max(worst, abs(gp[j * d + k] - cache.pooled[j][k]))
            }
        }
        let top = shape.indexTop / pool
        let want = Set(sc.indices.sorted { a, b in
            sc[a] > sc[b] || (sc[a] == sc[b] && a < b)
        }.prefix(top))
        let cp = cells.contents().assumingMemoryBound(to: Int32.self)
        let c = Int(count.contents().assumingMemoryBound(to: Int32.self)[0])
        var got = Set<Int>()
        for k in stride(from: 0, to: top * pool, by: pool) {
            got.insert(Int(cp[k]) / pool)
        }
        let split = 4098
        let raw2 = ctx.makeF32(rawRows[split...].flatMap { r in r })
        let carryB = ctx.makeF32(pool * d)
        let out2 = ctx.makeF32((n / pool) * d)
        let cb2 = ctx.queue.makeCommandBuffer()!
        let e2 = cb2.makeComputeCommandEncoder()!
        let f2 = MetalEnc(ctx: ctx, e: e2)
        f2.q4Carry(raw: raw, from: carry, to: carryB,
                   args: Q4CarryArgs(dim: UInt32(d), pos0: 0,
                                     n: UInt32(split), carried: 0,
                                     pool: UInt32(pool)))
        f2.q4Pool(raw: raw2, carry: carryB, pooled: out2,
                  normOff: off(ix.kNorm), firsts: ramp,
                  args: Q4PoolArgs(woff: off(ix.kNorm).local, dim: UInt32(d),
                                   pool: UInt32(pool),
                                   first: UInt32(split / pool),
                                   pos0: UInt32(split),
                                   carried: UInt32(split % pool),
                                   nRot: UInt32(cfg.nRot),
                                   base: cfg.ropeBase, eps: cfg.eps),
                  blocks: n / pool - split / pool)
        e2.endEncoding()
        cb2.commit()
        cb2.waitUntilCompleted()
        let g2 = out2.contents().assumingMemoryBound(to: Float.self)
        var worst2: Float = 0
        for j in (split / pool)..<blocks {
            for k in 0..<d {
                worst2 = max(worst2, abs(g2[j * d + k] - cache.pooled[j][k]))
            }
        }
        return "pool worst \(worst), across a carry \(worst2); "
            + "select count \(c), "
            + "same \(got == want), missing \(want.subtracting(got).count)"
    }
}

extension Qwen4MetalEngine: Steps {}

extension Qwen4MetalEngine: Parked {}
