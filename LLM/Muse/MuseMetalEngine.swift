import Foundation
import Metal

package final class MuseMetalEngine {

    struct Mark: Sendable {
        let pos: Int
        let rows: PagedStore.Held
    }

    enum Tail { case none, head, all }

    static let batch = max(1, Flags.int("muse-batch") ?? 512)

    let model: MuseModel
    package let cfg: MuseConfig
    package let ctx: MetalContext
    package let work: GPUWork
    package let span: Int
    let pageP: Int
    let capacity: Int
    package private(set) var pos = 0
    package var sampler: Sampler?
    package var spool = Spool()
    package var recovery: Recovery { .marks }
    var serial = false

    static let width = 15
    static let floor: Float = 0.5

    package let drafts: Int
    private(set) var drafter: DFlashMetal?
    private let feats: MTLBuffer?
    private var kv: [Int: MetalKVPool] = [:]
    private var marks = Slots<Mark>()
    private var floor = 0
    private var held: [Int] = []
    private var cycle = (p0: 0, width: 0)
    private var laid = 1
    private let logits: MTLBuffer
    private var scratch: [MTLBuffer]
    private var frame: [MTLBuffer] = []
    private lazy var area = ArgArea(ctx)
    private var profiler: GPUProfile?
    private(set) var graphs: [Int: Graph] = [:]
    private(set) lazy var wires = Wires(ctx: ctx, scratch: MuseSlot.end)

    package convenience init(path: String, drafts: Int? = nil) throws {
        try self.init(MuseModel(path: path), drafts: drafts)
    }

    private static func head(_ g: GGUF, _ c: MuseConfig,
                             drafts: Int) throws -> DraftShape? {
        let found = try drafts > 0 ? DraftShape(g) : nil
        if let s = found, s.embd != c.nEmbd || s.targets.isEmpty
            || !s.targets.allSatisfy({ layer in
                layer >= 0 && layer < c.nLayer
            }) {
            throw GGUFErr.parse("the draft head of the model file \(g.file) "
                + "reads a row of \(s.embd) values at the layers "
                + "\(s.targets), and the model has \(c.nLayer) layers of "
                + "\(c.nEmbd)")
        }
        return found
    }

    init(_ model: MuseModel, pageP: Int = 512, drafts: Int? = nil,
         sharing: MetalContext? = nil) throws {
        let c = model.cfg, g = model.gguf
        self.model = model
        self.pageP = pageP
        cfg = c
        ctx = try sharing.map { held in MetalContext(sharing: held) }
            ?? MetalContext(g)
        work = GPUWork(ctx)
        let asked = drafts ?? Flags.int("muse-drafts")
            ?? MuseMetalEngine.width
        let head = try MuseMetalEngine.head(
            g, c, drafts: ctx.matrixUnits ? asked : 0)
        self.drafts = head == nil ? 0 : min(asked, (head?.block ?? 1) - 1)
        try ctx.prewarm(head == nil ? KernelFamily.common
                                    : KernelFamily.qwen4)
        GPUContender.shared.start(ctx)
        for name in MuseBuilder.norms(c) {
            _ = try g.typed(g.tensor(name), [.f32])
        }
        let rows = ctx.matrixUnits ? MuseMetalEngine.batch : 1
        let heads = c.nHead * c.headDim
        span = rows
        logits = ctx.makeF32(c.nVocab)
        var table = SlotTable(MuseSlot.end)
        table.put(MuseSlot.self, [
            .x: ctx.makeF32(rows * c.nEmbd),
            .normed: ctx.makeF32(rows * c.nEmbd),
            .contrib: ctx.makeF32(rows * c.nEmbd),
            .q: ctx.makeF32(rows * heads), .k: ctx.makeF32(rows * c.kvDim),
            .v: ctx.makeF32(rows * c.kvDim),
            .gate: ctx.makeF32(rows * heads),
            .attnOut: ctx.makeF32(rows * heads),
            .ffnGate: ctx.makeF32(rows * c.nFF),
            .ffnUp: ctx.makeF32(rows * c.nFF), .wide: logits,
        ])
        let taps = head?.targets.count ?? 0
        feats = taps > 0 ? ctx.makeF32(rows * c.nEmbd * taps) : nil
        scratch = table.list
        let pages = MetalKVPool.pagesFor(g, P: pageP)
        capacity = min(c.context, pages * pageP)
        for il in 0 ..< c.nLayer {
            let pool = MetalKVPool(
                device: ctx.device, P: pageP, kvDim: c.kvDim,
                window: c.windowed[il] ? c.window : nil, capacity: pages)
            pool.starved = { [stop = work.stop] in stop.raise() }
            kv[il] = pool
        }
        drafter = try head.map { shape in
            try DFlashMetal(g, shape, ctx: ctx, embed: model.embed,
                            head: model.output, drafts: self.drafts,
                            evicts: true, thin: TensorKernels.narrow)
        }
        drafter?.floor = MuseMetalEngine.floor
    }

    package func context() throws -> (any Loom)? {
        try MuseMetalEngine(model, pageP: pageP, drafts: drafts, sharing: ctx)
    }

    package var headed: Bool { drafter != nil }

    private func trim(to position: Int) {
        PagedStore.cut(kv, to: position)
        drafter?.truncate(to: position)
    }

    package func draft(_ token: Int32) -> [Int32] {
        var out: [Int32] = []
        if let head = drafter, head.len == pos,
           pos + head.rows <= capacity {
            out = head.draft(token, pos0: pos, work, serial: serial)
        }
        return out
    }

    private var ends: Int { MuseSlot.parts * cfg.nLayer }

    private func framed(_ rows: Int, at base: Int) -> GraphFrame {
        GraphFrame(bufs: frame, tensors: wires.tensors, refs: wires.refs,
                   pools: wires.pools, vars: [rows, base, base, 0, 1],
                   area: area, srqs: wires.srqs)
    }

    private func graph(_ regime: MuseRegime, rows: Int) -> Graph {
        if graphs[regime.key] == nil {
            let made = MuseBuilder.build(
                MuseParts(model: model, pools: kv, logits: logits,
                          taps: drafter?.s.targets ?? [], feats: feats),
                regime, &wires)
            graphs[regime.key] = made
            frame = scratch + wires.fixed
            Verify.clean(made, framed(regime.all ? rows : span, at: 0),
                         "the Muse engine")
        }
        return graphs[regime.key]!
    }

    func graphReport() -> (ops: Int, faults: [String], spare: [String]) {
        var out = (ops: 0, faults: [String](), spare: [String]())
        for one in [true, false] {
            let g = graph(MuseRegime(one: one), rows: one ? 1 : span)
            let at = framed(one ? 1 : span, at: 0)
            out.ops += g.ops.count
            out.faults += Verify.faults(g, at)
            out.spare += Verify.spare(g, at)
        }
        return out
    }

    private func spans(_ g: Graph, quick: Bool,
                       _ tail: Tail) -> [Range<Int>] {
        let parts = MuseSlot.parts, head = g.marks[ends]
        var out = [0 ..< head]
        if !quick {
            out = (0 ..< cfg.nLayer).map { il in
                (il == 0 ? 0 : g.marks[parts * il])
                    ..< g.marks[parts * (il + 1)]
            }
        }
        if tail == .head && quick {
            out = [0 ..< g.marks[ends + 1]]
        } else if tail == .head {
            out.append(head ..< g.marks[ends + 1])
        } else if tail == .all {
            out.append(g.marks[ends + 1] ..< g.marks[ends + 2])
        }
        return out
    }

    private func encode(_ g: Graph, _ ops: Range<Int>, _ f: MetalEnc,
                        rows: Int, at base: Int, feeds: Bool) {
        Runner.run(g, ops, f, framed(rows, at: base), serial: serial)
        if feeds, let head = drafter, let feats, head.len == base {
            head.inject(f, feats: feats, rows: rows, pos: base,
                        serial: serial)
        }
    }

    private func send(_ g: Graph, _ ops: Range<Int>, rows: Int, at base: Int,
                      quick: Bool, feeds: Bool = false) {
        if let prof = profiler {
            let f = MetalEnc(ctx: ctx, profile: prof)
            encode(g, ops, f, rows: rows, at: base, feeds: feeds)
            prof.close(f.sync)
        } else {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder(
                dispatchType: quick ? .concurrent : .serial)!
            encode(g, ops, MetalEnc(ctx: ctx, e: e, concurrent: quick),
                   rows: rows, at: base, feeds: feeds)
            e.endEncoding()
            work.send(cb)
        }
    }

    package func profiled(_ ids: [Int32]) -> [ProfileRow] {
        let prof = GPUProfile(ctx: ctx)
        profiler = prof
        _ = chunk(ids[...], [:], ids.count == 1 ? .head : .none)
        profiler = nil
        return prof.rows
    }

    private func stage(_ ids: ArraySlice<Int32>, _ soft: [Int: [Float]]) {
        let c = cfg
        precondition(ids.count <= span, "a chunk of \(ids.count) rows for "
                     + "the \(span) that this engine holds")
        let x = scratch[MuseSlot.x.rawValue].f32(ids.count * c.nEmbd)
        for (j, id) in ids.enumerated() {
            let row = x.baseAddress! + j * c.nEmbd
            if let given = soft[j] {
                precondition(given.count == c.nEmbd, "a soft row of "
                             + "\(given.count) values for \(c.nEmbd)")
                for i in 0 ..< c.nEmbd { row[i] = given[i] }
            } else {
                GQ.gather(model.embed, row: Int(id), from: 0, count: c.nEmbd,
                          into: row)
            }
        }
    }

    private func chunk(_ ids: ArraySlice<Int32>, _ soft: [Int: [Float]],
                       _ tail: Tail) -> Bool {
        let n = ids.count, base = pos, quick = n == 1
        let tag = quick ? "token" : "chunk of \(n) at \(base)"
        gpuFault = false
        stage(ids, soft)
        let g = graph(MuseRegime.of(rows: n, all: tail == .all), rows: n)
        work.pace()
        let parts = spans(g, quick: quick || profiler != nil, tail)
        for (k, ops) in parts.enumerated() {
            send(g, ops, rows: n, at: base, quick: quick,
                 feeds: k == parts.count - 1)
        }
        if work.settle(tag, touching: stores) {
            pos = base + n
            laid = n
            evict()
        } else {
            trim(to: base)
        }
        if !quick { Diag.memoryDetail?(tag) }
        return !gpuFault
    }

    private func evict() {
        let floors = [floor, cycle.p0] + held
        for (_, pool) in stores { pool.evict(floors: floors) }
    }

    package var softTokens: Bool { ctx.matrixUnits }

    package func begin(_ ids: [Int32], soft: [SoftSpan]) -> Bool {
        pos + ids.count <= capacity
    }

    package func admit(_ rows: Int) -> Bool { pos + rows <= capacity }

    package func lay(_ ids: [Int32], at i: Int, most: Int,
                     row: (Int, Int32) -> [Float]?) -> Int {
        let n = min(span, most, ids.count - i)
        var soft: [Int: [Float]] = [:]
        for j in 0 ..< n { soft[j] = row(i + j, ids[i + j]) }
        return chunk(ids[i ..< i + n], soft, .none) ? n : 0
    }

    package func read() -> [Float]? {
        let g = graph(MuseRegime(one: laid == 1), rows: laid)
        gpuFault = false
        send(g, g.marks[ends] ..< g.marks[ends + 1], rows: laid, at: pos,
             quick: false)
        return work.settle("head", touching: [:])
            ? Array(logits.f32(cfg.nVocab)) : nil
    }

    package func single(_ token: Int32) -> [Float]? {
        chunk([token], [:], .head) ? Array(logits.f32(cfg.nVocab)) : nil
    }

    package func verify(_ token: Int32, _ drafts: [Int32]) -> [Int32]? {
        let fed = [token] + drafts
        let wide = ctx.grown(scratch[MuseSlot.wide.rawValue],
                             floats: fed.count * cfg.nVocab, kept: false)
        if wide !== scratch[MuseSlot.wide.rawValue] {
            scratch[MuseSlot.wide.rawValue] = wide
            frame = scratch + wires.fixed
        }
        cycle = (pos, fed.count)
        return chunk(fed[...], [:], .all) ? drafts : nil
    }

    package func picked(_ k: Int) -> Int32 {
        let n = cfg.nVocab
        let row = scratch[MuseSlot.wide.rawValue].f32(cycle.width * n)
            .baseAddress! + k * n
        return pickRow(row, of: n, gpu: Int32(Vectors.argmax(row, n)))
    }

    package func keep(_ rows: Int) -> Bool { cut(to: cycle.p0 + rows) }

    package func cut(to position: Int) -> Bool {
        trim(to: position)
        pos = position
        return true
    }

    package func pick(_ values: [Float]) -> Int32 {
        gpuFault ? 0 : sampled(values)
    }

    package func reset() {
        work.stop.clear()
        spool.queue = []
        trim(to: 0)
        marks.cut(to: 0)
        seated(at: 0)
    }

    private func seated(at position: Int) {
        pos = position
        floor = position
        cycle = (0, 0)
        held = []
    }

    package func retain(from position: Int) { floor = position }

    package func mark() -> Int {
        marks.put(Mark(pos: pos, rows: PagedStore.snapshot(kv, tails: false)),
                  at: pos)
    }

    package func back(_ slot: Int) {
        if let m = marks.get(slot) {
            spool.queue = []
            pos = PagedStore.restore(kv, m.rows, at: m.pos)
            drafter?.truncate(to: pos)
            marks.cut(to: pos)
        }
    }

    package func drop(_ slot: Int) { marks.drop(slot) }

    package func hold(_ kept: [Int]) {
        marks.keep(kept)
        held = Array(Set(marks.values(kept).map { m in m.pos }))
    }

    package func restorable(_ slot: Int) -> Bool {
        marks.get(slot).map { m in PagedStore.holds(kv, m.rows) } ?? false
    }

    var stores: [Int: MetalKVPool] {
        kv.merging(drafter?.stores ?? [:]) { own, _ in own }
    }

    package var stateBytes: Int { PagedStore.bytes(stores) }

    func parkHeader() -> Data {
        held = []
        evict()
        return ParkRows.header(pos, stores)
    }

    func parkLoad(_ r: inout StateBytes.Reader) -> ParkRows? {
        ParkRows.spans(&r)
    }

    func adopt(_ parked: ParkRows?) {
        spool.queue = []
        work.stop.clear()
        marks.keep([])
        seated(at: parked?.pos ?? 0)
    }

    func detached() {
        marks.keep([])
        seated(at: 0)
    }

    package func attach(_ dir: URL) throws { try Park.attach(self, dir) }

    package func flush(_ dir: URL) throws { try Park.flush(self, dir) }

    package func export(_ dir: URL) throws { try Park.export(self, dir) }

    package func detach() { Park.detach(self) }

    private func part(_ g: Graph, _ ops: Range<Int>, at base: Int,
                      _ slot: MuseSlot) -> [Float] {
        send(g, ops, rows: 1, at: base, quick: true)
        work.settle("tap", touching: kv)
        return Array(scratch[slot.rawValue].f32(cfg.nEmbd))
    }
}

extension MuseMetalEngine: MetalSteps {}

extension MuseMetalEngine: Parked {}

extension MuseMetalEngine: Costed {

    var costParts: CostParts {
        CostParts(
            keys: PagedStore.cost(stores),
            later: MemoryCost(
                row: 0, fixed: 2 * PagedStore.page(stores)
                    + (drafts + 1 + MetalEnc.narrowMax) * cfg.nVocab * 4),
            mark: kv.count * MemoryLayout<MetalKVPool.Snapshot>.stride)
    }
}

extension MuseMetalEngine: Tapped {

    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        let parts = MuseSlot.parts
        let g = graph(MuseRegime(one: true), rows: 1)
        for id in ids {
            let base = pos
            stage([id], [:])
            tap("embd_norm", -1, part(g, 0 ..< g.marks[0], at: base, .x))
            for il in 0 ..< cfg.nLayer {
                let at = parts * il
                tap("ffn_inp", il,
                    part(g, g.marks[at] ..< g.marks[at + 1], at: base, .x))
                tap("l_out", il,
                    part(g, g.marks[at + 1] ..< g.marks[at + 2], at: base,
                         .x))
            }
            tap("result_norm", -1,
                Array(scratch[MuseSlot.normed.rawValue].f32(cfg.nEmbd)))
            pos = base + 1
            laid = 1
            evict()
        }
        return read() ?? []
    }
}
