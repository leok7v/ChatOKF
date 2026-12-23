import Foundation
import Metal

private struct Q4Scratch {
    let x, r, xn, li, lo, gate, cur, out: MTLBuffer
    let qkv, z, beta, alpha, betaG, g, convOut, o: MTLBuffer
    let qFull, q, aGate, k1, v1, attnOut: MTLBuffer
    let logits, moe, sg, su, sy, ss: MTLBuffer
    let picks, weights, ids, cells, count: MTLBuffer
    let emb, key, value, kn, qn, gated, normed: MTLBuffer

    var held: KeyValuePairs<Q4Slot, MTLBuffer> {
        [.x: x, .r: r, .xn: xn, .li: li, .lo: lo, .gate: gate, .cur: cur,
         .out: out, .qkv: qkv, .z: z, .beta: beta, .alpha: alpha,
         .betaG: betaG, .g: g, .convOut: convOut, .o: o, .qFull: qFull,
         .q: q, .aGate: aGate, .k1: k1, .v1: v1, .attnOut: attnOut,
         .logits: logits, .moe: moe, .sg: sg, .su: su, .sy: sy, .ss: ss,
         .picks: picks, .weights: weights, .ids: ids, .cells: cells,
         .count: count, .emb: emb, .key: key, .value: value, .kn: kn,
         .qn: qn, .gated: gated, .normed: normed]
    }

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
        logits = f(s.experts); moe = f(n); sg = f(s.sharedFF)
        su = f(s.sharedFF); sy = f(n); ss = f(1)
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

package final class Qwen4MetalEngine {
    let model: QwenModel
    let cfg: QwenConfig
    let shape: Qwen4Shape
    let w: Qwen4Weights
    let ctx: MetalContext
    private let map: UnsafeRawPointer
    package private(set) var pos = 0
    package var sampler: Sampler?
    package var spool = Spool()
    package let work: GPUWork
    private var states: RecurrentRing
    private var kv: [Int: MetalKVPool] = [:]
    private let hist: MTLBuffer
    private let bLogits: MTLBuffer
    private let routeArgs, dEg, dEu, dEy: MTLBuffer
    private var prev: [Int32] = []
    package var table = true
    private var scratch: Q4Scratch?
    private var scratchRows = 0
    private(set) var drafter: DFlashMetal?
    private var vLogits: MTLBuffer?
    private let savedHist: MTLBuffer
    private var cycle: Cycle?
    private var ring = StateRing.inPlace
    static let slots = MetalEnc.narrowMax + 1

    private struct Cycle {
        let p0: Int
        let fed: [Int32]
        let prev: [Int32]
        let carryAt: [Int: Int]
        let slot0: Int
    }

    package func context() throws -> (any Loom)? {
        try Qwen4MetalEngine(model, sharing: ctx, ahead: ahead)
    }

    private let ahead: Int
    private var mtp: Q4Draft?
    private var mtpRow = 0
    private let floor: Float

    package init(_ model: QwenModel, sharing: MetalContext? = nil,
                 ahead: Int? = nil) throws {
        self.model = model
        cfg = model.cfg
        if let shape = model.cfg.q4, let w = model.q4 {
            self.shape = shape
            self.w = w
        } else {
            throw EngineError.missingModel(
                "the hyper-connection keys of a qwen4exp file")
        }
        let c = cfg
        if !c.recurring.isEmpty, let why = Emit.ringFault(state: c.dState) {
            throw GGUFErr.parse(why)
        }
        try MetalEnc.folds(model.hadamard)
        map = model.gguf.map
        ctx = try sharing.map { held in MetalContext(sharing: held) }
            ?? MetalContext(model.gguf)
        work = GPUWork(ctx)
        try ctx.prewarm(KernelFamily.qwen4 | KernelFamily.gdn
                        | KernelFamily.moe)
        let pages = MetalKVPool.pagesFor(model.gguf, P: 512)
        states = RecurrentRing(ctx, c.recurrent, layers: c.recurring,
                               slots: Qwen4MetalEngine.slots)
        self.ahead = min(ahead ?? Flags.int("q4-mtp") ?? 0,
                         Qwen4MetalEngine.slots - 2)
        floor = Float(Flags.double("q4-floor") ?? 0.5)
        let block = try self.ahead > 0
            ? Qwen4MTP(model.gguf, c.nLayer, shape) : nil
        let attends = (0..<c.nLayer).filter { il in !c.isRecurrent(il) }
        for il in attends + (block == nil ? [] : [c.nLayer]) {
            let pool = MetalKVPool(device: ctx.device, P: 512,
                                   kvDim: c.headDim * c.nHeadKV,
                                   capacity: pages)
            pool.starved = { [stop = work.stop] in stop.raise() }
            kv[il] = pool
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
        if let block {
            let wide = c.nEmbd * shape.streams
            mtp = Q4Draft(
                w: block, rows: ctx.makeF32((most + 1) * wide),
                state: ctx.makeF32(wide),
                joined: ctx.makeF32(Qwen4MetalEngine.span * 2 * wide),
                logits: ctx.makeF32(c.nVocab))
        } else if let ds = try DraftShape(model.gguf) {
            drafter = try DFlashMetal(model.gguf, ds, ctx: ctx,
                                      embed: model.tokEmbd,
                                      head: model.output)
            drafter?.floor = floor
            tapLayers = ds.targets
        }
        reset()
    }

    package func reset() {
        pos = 0
        states.clear()
        prev = []
        work.stop.clear()
        PagedStore.cut(kv, to: 0)
        for il in carries.keys { carryAt[il] = 0 }
        memset(hist.contents(), 0, hist.length)
        spool.queue = []
        drafter?.truncate(to: 0)
        cycle = nil
        ropeShift = 0
        firsts = []
        uploaded = 0
        slots.cut(to: 0)
        seat([])
    }

    var seated: [Float] {
        let wide = cfg.nEmbd * shape.streams
        return mtp.map { d in
            Array(d.rows.f32((mtpRow + 1) * wide).suffix(wide))
        } ?? []
    }

    private func seat(_ row: [Float]) {
        if let d = mtp {
            memset(d.rows.contents(), 0, cfg.nEmbd * shape.streams * 4)
            if !row.isEmpty { copyIn(row, d.rows) }
        }
        mtpRow = 0
    }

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

    private func commit(_ cb: MTLCommandBuffer, _ tag: String) {
        work.send(cb)
        work.settle(tag, touching: stores)
    }

    static let flushEvery = 10

    private func flushed(_ p: Pass, _ il: Int) -> Pass {
        var out = p
        let every = Qwen4MetalEngine.flushEvery
        if profiler == nil && il % every == every - 1 {
            p.e.endEncoding()
            work.send(p.cb)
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
    package private(set) var hostMs: [String: Double] = [:]

    package func clearHost() { hostMs = [:] }

    private func timed<T>(_ tag: String, _ body: () -> T) -> T {
        let t0 = Date()
        let out = body()
        hostMs[tag, default: 0] += Date().timeIntervalSince(t0) * 1000
        return out
    }

    package func profiled(_ ids: [Int32]) -> [ProfileRow] {
        let prof = GPUProfile(ctx: ctx)
        profiler = prof
        chunk(ids)
        profiler = nil
        return prof.rows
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
        work.pace()
        let p = plain(), wide = cfg.nEmbd * shape.streams
        let d = shape.indexDim, pool = shape.pool
        var s = Sheet.loose(ctx)
        if let ple = shape.ple, let b = scratch {
            s.g.kernel(.q4PleHist, [s.w.whole(b.normed),
                                    s.w.whole(savedHist), s.w.whole(hist)],
                       [.k(wide), .k(ple.history), .k(m)], grid: .k(wide))
        }
        for (il, pair) in carries {
            let at = c.carryAt[il] ?? 0
            s.g.kernel(.q4Carry, [s.w.whole(stage[il]!), s.w.whole(pair[at]),
                                  s.w.whole(pair[1 - at])],
                       [.k(d), .k(c.p0), .k(m), .k(c.p0 % pool), .k(pool)],
                       grid: .k(pool * d))
            carryAt[il] = 1 - at
        }
        s.run(p.f, area, owner: "the settle of Qwen4", serial: serial)
        p.e.endEncoding()
        commit(p.cb, "q4.settle")
        PagedStore.cut(kv, to: c.p0 + m)
        drafter?.truncate(to: c.p0 + m)
        pos = c.p0 + m
        prev = Array((c.prev + c.fed.prefix(m))
            .suffix(max(1, shape.ple?.gram ?? 1)))
        states.live = states.after(m, from: c.slot0)
        cutFirsts(pos)
        mtpRow = m
    }

    package var visionMerge: Int?
    package var softTokens: Bool { visionMerge != nil }
    private var ropeShift = 0
    private var feed: SoftPlan?
    private var firsts: [Int32] = []
    private var uploaded = 0
    private var bFirsts: MTLBuffer?
    private var bPos3, bTimes: MTLBuffer?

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
            out = f.rows(from: at, count: N, width: cfg.nEmbd)
        }
        return out
    }

    private func embedSoft(_ ids: [Int32], _ rows: [ArraySlice<Float>?],
                           _ b: Q4Scratch) {
        let n = cfg.nEmbd
        SoftPlan.lay(rows, width: n,
                     into: b.x.contents().assumingMemoryBound(to: Float.self)) {
            k, out in
            QB.dequant(model.tokEmbd, row: Int(ids[k]), count: n, into: out)
        }
    }

    private func pos3(_ triples: [(Int32, Int32, Int32)],
                      _ held: inout MTLBuffer?) -> MTLBuffer {
        let out = grown(held, triples.count * 3)
        SoftPlan.put(triples,
                     into: out.contents().assumingMemoryBound(to: Int32.self))
        held = out
        return out
    }

    private func chunk(_ ids: [Int32], all: Bool = false,
                       keep: Bool = false, at: Int? = nil) {
        let N = ids.count
        work.pace()
        let b = rows(N)
        let soft = softRows(N, at: at)
        let image = shape.ple?.image ?? 0
        let heard = ids.indices.map { k in
            k < soft.count && soft[k] != nil ? image : ids[k]
        }
        let triples = places(N, at: at)
        noteFirsts(triples)
        let rope = soft.isEmpty ? nil : pos3(triples, &bPos3)
        let times = soft.isEmpty
            ? nil : pos3(triples.map { t in (t.0, t.0, t.0) }, &bTimes)
        fillIds(b.ids, ids)
        let pleRows = timed("ple") {
            shape.ple.map { p in pleInput(heard, p, b) } ?? false
        }
        if !soft.isEmpty { embedSoft(ids, soft, b) }
        seat(seated)
        var p = open()
        ring = keep ? states.all : StateRing(slot0: states.live, slots: 1)
        if keep { memcpy(savedHist.contents(), hist.contents(), hist.length) }
        if all { vLogits = grown(vLogits, N * cfg.nVocab) }
        p = timed("layers") {
            layers(p, b, N: N, ple: pleRows, rope: rope, all: all)
        }
        if let d = drafter, let fs = feats {
            d.inject(p.f, feats: fs, rows: N, pos: pos + ropeShift,
                     pos3: times, serial: serial)
        }
        let g = run!.g
        Runner.run(g, g.marks[2 * cfg.nLayer] ..< g.ops.count, p.f,
                   run!.frame, serial: serial)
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
            if !keep { states.live = 0 }
            mtpRow = N <= Qwen4MetalEngine.narrow ? N : 1
        }
    }

    var serial = false
    private lazy var area = ArgArea(ctx)
    private(set) var graphs: [Int: Graph] = [:]
    private(set) lazy var wires = Wires(
        ctx: ctx, scratch: Q4LayerSlot.first(kv.count))
    private var run: (g: Graph, frame: GraphFrame)?

    private func indexerKeys(rows: Int)
        -> [String: (tensor: GGUFTensor, ref: WeightRef)] {
        var out: [String: (tensor: GGUFTensor, ref: WeightRef)] = [:]
        for L in w.layers + (mtp.map { d in [d.w.layer] } ?? []) {
            for t in [L.indexer?.k, L.indexer?.q].compactMap({ t in t })
            where !Q4Builder.tiled32(t, rows: rows) {
                out[t.name] = widened(t)
            }
        }
        return out
    }

    private func grow(N: Int, at: Int, sparse: Bool) {
        let d = shape.indexDim, pool = shape.pool
        for il in kv.keys {
            stage[il] = grown(stage[il], N * d)
            pooled[il] = grown(pooled[il], ((at + N) / pool + 1) * d)
            if carries[il] == nil {
                carries[il] = [ctx.makeF32(pool * d), ctx.makeF32(pool * d)]
                carryAt[il] = 0
            }
        }
        if !tapLayers.isEmpty {
            feats = grown(feats, N * cfg.nEmbd * tapLayers.count)
        }
        if sparse {
            qIdx = grown(qIdx, N * shape.indexHeads * d)
            scores = grown(scores, N * ((at + N) / pool))
            bits = grown(bits, N * ((at + N) / pool / 32 + 1))
        }
        if N > Qwen4MetalEngine.narrow {
            let n = cfg.nEmbd, ff = shape.expertFF, P = N * shape.used
            bSeat = grown(bSeat, max((N * shape.experts + 3) / 4, P))
            bShare = grown(bShare, P)
            bTiles = grown(bTiles, (P / 32 + shape.experts) * 3)
            bGrid = grown(bGrid, 6)
            bInv = grown(bInv, P)
            bXe = grown(bXe, P * n)
            bEg = grown(bEg, P * ff)
            bEu = grown(bEu, P * ff)
            bEy = grown(bEy, P * n)
        }
    }

    private func scratchTable(_ b: Q4Scratch,
                              rope: MTLBuffer?) -> [MTLBuffer] {
        let spare = hist
        var out = SlotTable(Q4LayerSlot.first(kv.count))
        out.put(Q4Slot.self, b.held)
        out.put(Q4Slot.self, [
            .hist: hist, .routeArgs: routeArgs, .dEg: dEg, .dEu: dEu,
            .dEy: dEy, .firsts: bFirsts ?? spare, .pos3: rope ?? spare,
            .qIdx: qIdx ?? spare, .scores: scores ?? spare,
            .bits: bits ?? spare, .seat: bSeat ?? spare,
            .share: bShare ?? spare, .tiles: bTiles ?? spare,
            .grid: bGrid ?? spare, .inv: bInv ?? spare, .bXe: bXe ?? spare,
            .bEg: bEg ?? spare, .bEu: bEu ?? spare, .bEy: bEy ?? spare,
            .wide: vLogits ?? spare, .feats: feats ?? spare,
        ])
        for (k, il) in kv.keys.sorted().enumerated() {
            let pair = carries[il]!, at = carryAt[il]!
            out.put(Q4LayerSlot.self, at: Q4LayerSlot.first(k), [
                .stage: stage[il]!, .pooled: pooled[il]!, .held: pair[at],
                .next: pair[1 - at],
            ])
        }
        return out.list
    }

    private func prepare(_ b: Q4Scratch, N: Int, ple pleRows: Bool,
                         rope: MTLBuffer?, all: Bool) {
        let narrow = N <= Qwen4MetalEngine.narrow ? N : 0
        let regime = Q4Regime(
            rows: narrow,
            still: N == 1 && ring.slots == 1 && ring.slot0 == 0,
            picture: rope != nil, ple: pleRows, groups: groups, all: all,
            ahead: mtp == nil ? .off : .follow)
        ready(regime, b, N: N, at: pos, rope: rope, turns: Array(kv.keys))
    }

    private func ready(_ regime: Q4Regime, _ b: Q4Scratch, N: Int, at: Int,
                       rope: MTLBuffer?, turns: [Int]) {
        let pool = shape.pool, sparse = !dense(N, at: at)
        let width = (at + N) / pool
        grow(N: N, at: at, sparse: sparse)
        let fresh = graphs[regime.key] == nil
        if fresh {
            graphs[regime.key] = Q4Builder.build(
                Q4Parts(model: model, shape: shape, w: w, conv: states.conv,
                        rec: states.rec, pools: kv,
                        wide: indexerKeys(rows: regime.rows),
                        logits: bLogits, taps: tapLayers, draft: mtp),
                regime, &wires)
        }
        let bufs = scratchTable(b, rope: rope)
        for il in turns { carryAt[il] = 1 - carryAt[il]! }
        let masked = sparse && N > MetalEnc.narrowMax
        let frame = GraphFrame(
            bufs: bufs + wires.fixed, tensors: wires.tensors,
            refs: wires.refs, pools: wires.pools,
            vars: [N, at, at + ropeShift, ring.slot0, ring.slots,
                   at / pool, width - at / pool, at % pool, width,
                   width / 32 + 1, sparse ? 1 : 0, masked ? 1 : 0,
                   width * N]
                + [Int](repeating: 0, count: 2 * shape.experts),
            area: area, srqs: wires.srqs)
        if fresh { Verify.clean(graphs[regime.key]!, frame, "Qwen4") }
        run = (graphs[regime.key]!, frame)
    }

    private func graphLayer(_ start: Pass, _ il: Int, _ b: Q4Scratch,
                            N: Int, ple pleRows: Bool) -> Pass {
        let L = w.layers[il]
        if L.ple != nil && pleRows { gathered() }
        let g = run!.g
        Runner.run(g, g.marks[2 * il] ..< g.marks[2 * il + 1], start.f,
                   run!.frame, serial: serial)
        if routerPairs != nil {
            routerPairs!.append(routerPair(start.f, L.moe.router, b, N: N))
        }
        return play(start, g, g.marks[2 * il + 1] ..< g.marks[2 * il + 2])
    }

    private func play(_ start: Pass, _ g: Graph, _ range: Range<Int>)
        -> Pass {
        let end = range.upperBound
        var p = start
        var at = Runner.resume(g, range, p.f, &run!.frame, serial: serial)
        while at < end {
            p = cut(p, "q4.layer")
            at = Runner.resume(g, at + 1 ..< end, p.f, &run!.frame,
                               serial: serial)
        }
        return p
    }

    private func layers(_ start: Pass, _ b: Q4Scratch, N: Int,
                        ple pleRows: Bool, rope: MTLBuffer?,
                        all: Bool) -> Pass {
        var p = start
        prepare(b, N: N, ple: pleRows, rope: rope, all: all)
        Runner.run(run!.g, 0 ..< run!.g.marks[0], p.f, run!.frame,
                   serial: serial)
        var il = 0
        while il < cfg.nLayer && !gpuFault {
            p = flushed(graphLayer(p, il, b, N: N, ple: pleRows), il)
            il += 1
        }
        gathered()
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

    private func dense(_ N: Int, at: Int) -> Bool {
        (at + N) / shape.pool <= shape.indexTop / shape.pool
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

    private var bits: MTLBuffer?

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
        var s = Sheet.loose(ctx)
        s.g.kernel(.q4Copy, [s.w.whole(b.logits), s.w.whole(pair.laid)],
                   [.k(floats)], grid: .k(floats))
        s.g.rows(s.w.weight(router), x: s.w.whole(b.cur),
                 out: s.w.whole(pair.decoded), n: .k(N))
        s.run(f, area, owner: "the router check", serial: serial)
        return pair
    }

    private func flips(_ pair: RouterPair) -> (sets: Int, orders: Int) {
        let ne = shape.experts, used = shape.used
        let x = pair.laid.contents().assumingMemoryBound(to: Float.self)
        let y = pair.decoded.contents().assumingMemoryBound(to: Float.self)
        var a = [UInt32](repeating: 0, count: used)
        var b = [UInt32](repeating: 0, count: used)
        var w = [Float](repeating: 0, count: used)
        var out = (sets: 0, orders: 0)
        for t in 0..<pair.rows {
            Runner.topPicks(x + t * ne, of: ne, into: &a, shares: &w,
                            used: used)
            Runner.topPicks(y + t * ne, of: ne, into: &b, shares: &w,
                            used: used)
            if Set(a) != Set(b) { out.sets += 1 }
            if a != b { out.orders += 1 }
        }
        return out
    }

    package func checkRouter(_ ids: [Int32]) -> (rows: Int, sets: Int,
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

    static let narrow = 8

    private var bTiles, bInv, bXe, bEg, bEu, bEy: MTLBuffer?
    private var bSeat, bShare, bGrid: MTLBuffer?
    package var groups = true

    package func checkGroups(_ ids: [Int32]) -> (looped: Double,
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

    package struct Bookmark: @unchecked Sendable {
        let pos: Int
        let state: RecurrentRing.Mark
        let kv: PagedStore.Held
        let hist: [Float]
        let prev: [Int32]
        let carry: [Int: [Float]]
        let carryAt: [Int: Int]
        let ropeShift: Int
        let seated: [Float]
    }

    private func copyOut(_ b: MTLBuffer) -> [Float] {
        Array(b.f32(b.length / 4))
    }

    private func copyIn(_ a: [Float], _ b: MTLBuffer) {
        a.withUnsafeBytes { raw in
            _ = memcpy(b.contents(), raw.baseAddress!, raw.count)
        }
    }

    package func bookmark() -> Bookmark {
        Bookmark(pos: pos, state: states.mark(),
                 kv: PagedStore.snapshot(kv),
                 hist: copyOut(hist), prev: prev,
                 carry: carries.mapValues { pair in
                     copyOut(pair[0]) + copyOut(pair[1])
                 }, carryAt: carryAt, ropeShift: ropeShift, seated: seated)
    }

    package func restore(_ b: Bookmark) {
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
        states.restore(b.state)
        PagedStore.restore(kv, b.kv, at: b.pos)
        copyIn(b.hist, hist)
        drafter?.truncate(to: b.pos)
        cycle = nil
        ropeShift = b.ropeShift
        cutFirsts(b.pos)
        Lookup.rewind(&spool.look, to: b.pos)
        seat(b.seated)
    }

    private var slots = Slots<Bookmark>()

    package func mark() -> Int { slots.put(bookmark(), at: pos) }

    package func back(_ slot: Int) {
        if let b = slots.get(slot) {
            restore(b)
            slots.cut(to: pos)
        }
    }

    package func hold(_ kept: [Int]) { slots.keep(kept) }

    package func restorable(_ slot: Int) -> Bool {
        slots.get(slot).map { b in PagedStore.holds(kv, b.kv) } ?? false
    }

    package func drop(_ slot: Int) { slots.drop(slot) }

    static let span = 1024

    package var span: Int { Qwen4MetalEngine.span }
    package var recovery: Recovery { .marksWhenHot }

    package func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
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

    package func lay(_ ids: [Int32], at i: Int, most: Int,
                    row: (Int, Int32) -> [Float]?) -> Int {
        gpuFault = false
        let count = min(most, span, ids.count - i)
        chunk(Array(ids[i ..< i + count]), at: feed == nil ? nil : i)
        return gpuFault ? 0 : count
    }

    package func close(_ laid: ArraySlice<Int32>, at position: Int) {
        if let plan = feed {
            ropeShift = plan.shift(after: laid.count)
            Lookup.clear(&spool.look, at: pos)
        }
        feed = nil
    }

    package func extend(_ ids: [Int32], soft: [SoftSpan]) -> Int32 {
        Feed.run(self, ids, soft: soft) { _ in nil }
    }

    package func read() -> [Float]? {
        gpuFault ? nil : Array(bLogits.f32(cfg.nVocab))
    }

    package func single(_ token: Int32) -> [Float]? {
        gpuFault = false
        let c = Cycle(p0: pos, fed: [token], prev: prev, carryAt: carryAt,
                      slot0: states.live)
        chunk([token], keep: true)
        if gpuFault {
            settle(c, 0)
        } else {
            states.live = states.after(1, from: c.slot0)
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
        StateBytes.putInt(&out, tag)
        StateBytes.putInt(&out, pos)
        states.put(&out)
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
        if let d = mtp {
            let row = cfg.nEmbd * shape.streams * 4
            StateBytes.putRaw(&out, d.rows.contents() + mtpRow * row, row)
        }
        return out
    }

    private var tag: Int { Qwen4MetalEngine.layout + (mtp == nil ? 0 : 1) }

    private var resumed: [Float] = []

    private func streams(_ src: Block) -> Bool {
        let whole = src.count == cfg.nEmbd * shape.streams * 4
        resumed = whole ? Array(src.bindMemory(to: Float.self)) : []
        return whole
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
        var whole = states.read(&r)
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
        whole = (mtp == nil || streams(r.bytes())) && whole
        whole = at >= 0 && whole && indexed(pairs, keys, at: at)
        return whole ? ParkRows(pos: at, rows: rows, marks: [shift]) : nil
    }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        r.int() == tag ? laid(&r) : nil
    }

    package func attach(_ dir: URL) throws { try Park.attach(self, dir) }

    func adopt(_ parked: ParkRows?) {
        let at = parked?.pos ?? 0
        if at == 0 { reset() }
        work.stop.clear()
        spool.queue = []
        cycle = nil
        states.live = 0
        pos = at
        ropeShift = parked?.marks.first ?? 0
        Lookup.clear(&spool.look, at: pos)
        slots.keep([])
        seat(parked == nil ? [] : resumed)
    }

    package func export(_ dir: URL) throws { try Park.export(self, dir) }

    package func flush(_ dir: URL) throws { try Park.flush(self, dir) }

    package func detach() { Park.detach(self) }

    func detached() { reset() }

    package var stateBytes: Int {
        let keys = pooled.values.reduce(0) { sum, b in sum + b.length }
        return states.bytes / states.slots + hist.length + keys + PagedStore.bytes(stores)
    }

    package var headed: Bool { drafter != nil || mtp != nil }
    package var heads = true

    package func loadLookup(_ l: NgramLookup, stops: Set<Int32> = []) {
        Lookup.load(&spool.look, l, stops: stops, at: pos)
    }

    private func sure(_ logits: MTLBuffer) -> Int32? {
        let row = logits.f32(cfg.nVocab)
        var best = 0
        for v in 1 ..< row.count where row[v] > row[best] { best = v }
        var total: Float = 0
        for v in row where v - row[best] > -20 {
            total += expf(v - row[best])
        }
        return 1 / total >= floor ? Int32(best) : nil
    }

    private func stepped(_ d: Q4Draft, _ id: Int32, at: Int) -> Int32? {
        let b = rows(1)
        fillIds(b.ids, [id])
        ready(Q4Regime(rows: 1, still: false, picture: false, ple: false,
                       groups: groups, all: false, ahead: .draft),
              b, N: 1, at: at, rope: nil, turns: [cfg.nLayer])
        let p = plain()
        Runner.run(run!.g, 0 ..< run!.g.ops.count, p.f, run!.frame,
                   serial: serial)
        p.e.endEncoding()
        commit(p.cb, "q4.ahead")
        return gpuFault ? nil : sure(d.logits)
    }

    private func drafted(_ d: Q4Draft, _ token: Int32) -> [Int32] {
        let il = cfg.nLayer, side = carryAt[il]!
        let carry = copyOut(carries[il]![side])
        var out: [Int32] = []
        var next: Int32? = token
        work.pace()
        copyIn(seated, d.state)
        noteFirsts(places(ahead, at: nil))
        while let id = next, out.count < ahead {
            next = stepped(d, id, at: pos + out.count)
            if let next { out.append(next) }
        }
        PagedStore.cut(kv, to: pos)
        copyIn(carry, carries[il]![side])
        carryAt[il] = side
        cutFirsts(pos)
        return out
    }

    package func draft(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let d = mtp, heads, pos > 0, kv[cfg.nLayer]?.len == pos {
            out = timed("draft") { drafted(d, token) }
        } else if let d = drafter, heads, d.len == pos {
            out = timed("draft") {
                Array(d.draft(token, pos0: pos + ropeShift, work,
                              serial: serial)
                    .prefix(MetalEnc.narrowMax - 1))
            }
        }
        return out
    }

    package func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        gpuFault = false
        let taken = Array(drafts.prefix(Qwen4MetalEngine.slots - 2))
        let fed = [token] + taken
        let c = Cycle(p0: pos, fed: fed, prev: prev, carryAt: carryAt,
                      slot0: states.live)
        timed("verify") { chunk(fed, all: true, keep: true) }
        cycle = c
        if gpuFault {
            settle(c, 0)
            cycle = nil
        }
        return gpuFault ? nil : taken
    }

    package func picked(_ row: Int) -> Int32 {
        let at = vLogits!.contents().assumingMemoryBound(to: Float.self)
            + row * cfg.nVocab
        return sampled(Array(UnsafeBufferPointer(start: at,
                                                 count: cfg.nVocab)))
    }

    private func settled(_ c: Cycle, _ rows: Int) -> Bool {
        gpuFault = false
        timed("settle") { settle(c, rows) }
        return !gpuFault
    }

    package func keep(_ rows: Int) -> Bool {
        var whole = true
        if let c = cycle {
            if rows < c.fed.count {
                whole = settled(c, rows)
            } else {
                states.live = states.after(rows, from: c.slot0)
            }
            if !whole { settle(c, 0) }
        }
        cycle = !whole ? nil : cycle.map { c in
            Cycle(p0: c.p0, fed: Array(c.fed.prefix(rows)), prev: c.prev,
                  carryAt: c.carryAt, slot0: c.slot0)
        }
        return whole
    }

    package func cut(to position: Int) -> Bool {
        var whole = false
        if let c = cycle, position > c.p0, c.p0 + c.fed.count == pos {
            whole = settled(c, position - c.p0)
        }
        cycle = nil
        return whole
    }

    package func checkPick() -> String {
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
        let norm = off(ix.kNorm), blocks = n / pool
        let turn = [cfg.nRot, Kernels.bits(cfg.ropeBase),
                    Kernels.bits(cfg.eps)]
        f.row(.q4Pool, [raw, carry, out, norm.buf, ramp],
              [Int(norm.local), d, pool, 0, 0, 0] + turn, grid: blocks,
              lanes: d, tgmem: (32 + d) * 4)
        let sc = (0..<blocks).map { j in Float((j * 7919) % 1000) / 10 }
        let scoreBuf = ctx.makeF32(sc)
        let cells = ctx.makeU32(shape.indexTop + pool)
        let count = ctx.makeU32(1)
        f.row(.q4Select, [scoreBuf, cells, count],
              [pool, shape.indexTop / pool, n - 1, blocks, cellStride],
              grid: 1)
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
        f2.row(.q4Carry, [raw, carry, carryB], [d, 0, split, 0, pool],
               grid: pool * d)
        f2.row(.q4Pool, [raw2, carryB, out2, norm.buf, ramp],
               [Int(norm.local), d, pool, split / pool, split, split % pool]
                   + turn, grid: blocks - split / pool, lanes: d,
               tgmem: (32 + d) * 4)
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

extension Qwen4MetalEngine: MetalSteps {}

extension Qwen4MetalEngine: Costed {

    private var chunkFloats: Int {
        let n = cfg.nEmbd, d = shape.indexDim, ff = shape.expertFF
        let pairs = span * shape.used
        let table = (pairs / 32 + shape.experts) * 3 + 6
        let experts = max(span * shape.experts / 4 + 1, pairs) + table
            + 2 * pairs * (1 + n + ff)
        return experts + span * (
            (kv.count + shape.indexHeads) * d + tapLayers.count * n
                + (drafter?.chunkFloats ?? 0) + 6)
    }

    private var widenedFloats: Int {
        w.layers.reduce(0) { sum, L in
            sum + [L.indexer?.k, L.indexer?.q].reduce(0) { part, t in
                part + (t.map { t in t.dims[0] * t.dims[1] } ?? 0)
            }
        }
    }

    var costParts: CostParts {
        let d = shape.indexDim, pool = shape.pool, page = PagedStore.page(stores)
        let one = Q4Scratch(ctx, cfg, shape, N: 1).held
            .reduce(0) { sum, pair in sum + pair.value.length }
        let carry = 2 * kv.count * pool * d
        let grows = kv.count * d + span + span / 32 + 4
        let fixed = chunkFloats + widenedFloats + carry
            + Qwen4MetalEngine.slots * cfg.nVocab
        return CostParts(
            keys: PagedStore.cost(stores),
            later: MemoryCost(row: grows * 6 / pool + 1,
                              fixed: one * span + fixed * 4 + 2 * page),
            mark: states.bytes / states.slots + page + hist.length
                + carry * 4)
    }
}

extension Qwen4MetalEngine: Parked {}
