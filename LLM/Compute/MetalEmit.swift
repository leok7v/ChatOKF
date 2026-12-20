import Foundation
import Metal

struct Wires {
    let ctx: MetalContext
    let scratch: Int
    var fixed: [MTLBuffer] = []
    var tensors: [GGUFTensor] = []
    var refs: [WeightRef] = []
    var srqs: [SRQ] = []
    var pools: [MetalKVPool] = []
    var tables: [GGUFTensor] = []
    private var seen: [ObjectIdentifier: Int] = [:]
    private var named: [String: Int] = [:]

    init(ctx: MetalContext, scratch: Int) {
        self.ctx = ctx
        self.scratch = scratch
    }

    mutating func slot(_ buffer: MTLBuffer) -> Int {
        let key = ObjectIdentifier(buffer)
        if seen[key] == nil {
            seen[key] = scratch + fixed.count
            fixed.append(buffer)
        }
        return seen[key]!
    }

    mutating func whole(_ buffer: MTLBuffer) -> Operand {
        Operand(slot: slot(buffer), len: .k(buffer.length))
    }

    mutating func weight(_ t: GGUFTensor, srq: SRQ? = nil,
                         ref: WeightRef? = nil) -> Int {
        let key = "\(t.name) \(Int(bitPattern: t.base)) \(t.byteCount)"
        if named[key] == nil {
            named[key] = tensors.count
            tensors.append(t)
            refs.append(ref ?? ctx.ref(t))
            srqs.append(srq ?? SRQ.none)
        }
        let at = named[key]!
        precondition(holds(at, srq: srq, ref: ref),
                     "\(t.name) has another clamp or another window here")
        return at
    }

    func holds(_ at: Int, srq: SRQ?, ref: WeightRef?) -> Bool {
        let held = refs[at]
        let placed = ref.map { r in
            r.buf === held.buf && r.local == held.local
        } ?? true
        return placed && (srq.map { s in s == srqs[at] } ?? true)
    }

    mutating func table(_ t: GGUFTensor) -> Int {
        let found = tables.firstIndex { held in held.base == t.base }
        if found == nil { tables.append(t) }
        return found ?? tables.count - 1
    }

    mutating func window(_ t: GGUFTensor, ref: WeightRef? = nil)
        -> (bound: Operand, at: Val) {
        let at = refs[weight(t, ref: ref)]
        return (Operand(slot: slot(at.buf),
                        len: .k(Int(at.local) + t.byteCount)),
                .k(Int(at.local)))
    }

    mutating func bound(_ t: GGUFTensor, ref: WeightRef? = nil) -> Operand {
        let at = refs[weight(t, ref: ref)]
        return Operand(slot: slot(at.buf), off: .k(Int(at.local)),
                       len: .k(t.byteCount))
    }

    mutating func pool(_ p: MetalKVPool) -> Int {
        let key = ObjectIdentifier(p)
        if seen[key] == nil {
            seen[key] = pools.count
            pools.append(p)
        }
        return seen[key]!
    }
}

struct RecurrentSpans {
    let x: Operand
    let gated: Operand
    let qkv: Operand
    let z: Operand
    let betaPre: Operand
    let alphaPre: Operand
    let beta: Operand
    let g: Operand
    let convOut: Operand
    let o: Operand
    let conv: Operand
    let rec: Operand
}

struct Sheet {
    let rows: Val
    var g = Graph()
    var w: Wires

    static func loose(_ ctx: MetalContext) -> Sheet {
        Sheet(rows: .k(1), w: Wires(ctx: ctx, scratch: 0))
    }

    func frame(_ area: ArgArea) -> GraphFrame {
        GraphFrame(bufs: w.fixed, tensors: w.tensors, refs: w.refs,
                   pools: w.pools, vars: [0], area: area, srqs: w.srqs,
                   tables: w.tables)
    }

    func run(_ f: MetalEnc, _ area: ArgArea, owner: String,
             serial: Bool = false) {
        Runner.whole(g, f, frame(area), fresh: true, owner: owner,
                     serial: serial)
    }

    func span(_ slot: Int, _ width: Int) -> Operand {
        Operand(slot: slot, len: rows.times(width * 4))
    }

    mutating func gemm(_ t: GGUFTensor, x: Operand, out: Operand) {
        g.gemm(w.weight(t), x: x, out: out, n: rows)
    }

    mutating func keys(_ t: KeyWeights, _ s: KeyShape, _ p: MetalKVPool,
                       x: Operand, k: Operand, v: Operand, one: Bool,
                       paired: Bool, pos3: Operand? = nil) {
        let pool = w.pool(p)
        Emit.keys(&g, &w, t, s, pool: pool, x: x, k: k, v: v, rows: rows,
                  one: one, paired: paired, pos3: pos3)
    }
}

struct KeyWeights {
    let wk: GGUFTensor
    let wv: GGUFTensor
    let norm: GGUFTensor
}

struct KeyShape {
    let headDim: Int
    let heads: Int
    let nRot: Int
    let base: Float
    let eps: Float
}

struct RingVals {
    let slot0: Val
    let slots: Val
    static let inPlace = RingVals(slot0: .k(0), slots: .k(1))
    static let live = RingVals(slot0: .of(GraphVar.slot0),
                               slots: .of(GraphVar.slots))
}

enum Emit {

    static func softcap(_ g: inout Graph, _ x: Operand, count: Val,
                        cap: Float) {
        if cap > 0 {
            g.kernel(.softcap, [x], [count, .f(cap)], grid: count)
        }
    }

    static func zeroed(_ g: inout Graph, _ x: Operand, count: Val) {
        g.kernel(.scaleInplace, [x], [count, .f(0)], grid: count)
    }

    static func hadamard(_ g: inout Graph, _ w: inout Wires, x: Operand,
                         out: Operand, signs: MTLBuffer, K: Int, rows: Val,
                         block: Int, inverse: Bool) {
        precondition(MetalEnc.hadamardBlocks.contains(block)
                     && K % block == 0,
                     "hadamard: the block \(block) must be 512, 1024 or 4096 "
                     + "and divide K \(K)")
        var id = inverse ? Kernel.hadamard512Inv : Kernel.hadamard512
        if block == 1024 {
            id = inverse ? .hadamard1024Inv : .hadamard1024
        } else if block == 4096 {
            id = inverse ? .hadamard4096Inv : .hadamard4096
        }
        let blocks = rows.times(K / block)
        let scale = 1 / Float(block).squareRoot()
        g.kernel(id, [x, out, w.whole(signs)], [.k(K), blocks, .f(scale)],
                 grid: blocks, per: block == 512 ? 4 : 1)
    }

    static func hadamardGroup(_ g: inout Graph, x: Operand, out: Operand,
                              rows: Val, _ t: HadamardFold.Grouping) {
        precondition(x.slot != out.slot, "hadamard_group permutes across a "
                     + "row, so it cannot run in place")
        g.kernel(.hadamardGroup, [x, out],
                 [.k(t.hd), .k(t.nk), .k(t.rep), rows],
                 grid: rows.times(t.hd * t.nk * t.rep))
    }

    static func spread(_ g: inout Graph, _ w: inout Wires,
                       _ experts: [GGUFTensor], x: Int, out: Int,
                       starts: Int, exact: Bool = false, thin: Int = 0) {
        for (e, t) in experts.enumerated() {
            let first = starts + e, count = starts + experts.count + e
            g.when = count
            g.gemm(w.weight(t),
                   x: Operand(slot: x, off: Val(a: t.dims[0] * 4, v: first),
                              len: .k(1)),
                   out: Operand(slot: out,
                                off: Val(a: t.dims[1] * 4, v: first),
                                len: .k(1)),
                   n: .of(count), exact: exact, thin: thin)
        }
        g.when = -1
    }

    static func rmsnorm(_ g: inout Graph, _ w: inout Wires, x: Operand,
                        norm: GGUFTensor, y: Operand, n: Int, eps: Float) {
        let at = w.window(norm)
        g.kernel(.rmsnorm, [x, at.bound, y], [at.at, .k(n), .f(eps)],
                 grid: .k(1))
    }

    static func rmsnormBatch(_ g: inout Graph, _ w: inout Wires, x: Operand,
                             norm: GGUFTensor, y: Operand, n: Int, rows: Val,
                             eps: Float, apart: Int? = nil) {
        let at = w.window(norm)
        g.kernel(.rmsnormBatch, [x, at.bound, y],
                 [at.at, .k(n), .f(eps), .k(n), .k(apart ?? n)], grid: rows)
    }

    static func addRmsnormBatch(_ g: inout Graph, _ w: inout Wires,
                                x: Operand, r: Operand, norm: GGUFTensor,
                                y: Operand, n: Int, rows: Val, eps: Float) {
        let at = w.window(norm)
        g.kernel(.addRmsnormBatch, [x, r, at.bound, y],
                 [at.at, .k(n), .f(eps), .k(n), .k(n)], grid: rows)
    }

    static func rmsnormHadamard(_ g: inout Graph, _ w: inout Wires,
                                x: Operand, r: Operand?, norm: GGUFTensor,
                                y: Operand, rot: Operand, signs: MTLBuffer,
                                n: Int, rows: Val, eps: Float) {
        precondition(MetalEnc.fusesHadamard(block: 512, K: n),
                     "rmsnorm_had_512: the width \(n) must be a multiple of "
                     + "512 and at most 16384")
        let at = w.window(norm)
        g.kernel(r == nil ? .rmsnormHad512 : .addRmsnormHad512,
                 [x, r ?? x, at.bound, y, rot, w.whole(signs)],
                 [at.at, .k(n), .f(eps), .k(n), .k(n),
                  .f(1 / Float(512).squareRoot())],
                 grid: rows, lanes: n / 16)
    }

    static func rmsnormRows(_ g: inout Graph, _ w: inout Wires, x: Operand,
                            d: Int, rows: Val, norm: GGUFTensor,
                            eps: Float) {
        let at = w.window(norm)
        g.kernel(.rmsnormRows, [x, at.bound],
                 [at.at, .k(d), .k(0), .f(eps)], grid: rows)
    }

    static func rope(_ g: inout Graph, x: Operand, pos3: Operand?,
                     one: Bool, rows: Val, headDim: Int, heads: Int,
                     nRot: Int, base: Float) {
        let shape: [Val] = [.k(headDim), .k(heads), .k(nRot), .f(base)]
        let cells = heads * (nRot / 2)
        if let pos3 {
            g.kernel(.ropeMropeBatch, [x, pos3], shape + [rows],
                     grid: rows.times(cells))
        } else if one {
            g.kernel(.ropeNeox, [x], shape + [.of(GraphVar.rope)],
                     grid: .k(cells))
        } else {
            g.kernel(.ropeBatch, [x], shape + [.of(GraphVar.rope), rows],
                     grid: rows.times(cells))
        }
    }

    static func keys(_ g: inout Graph, _ w: inout Wires, _ t: KeyWeights,
                     _ s: KeyShape, pool: Int, x: Operand, k: Operand,
                     v: Operand, rows: Val, one: Bool, paired: Bool,
                     pos3: Operand? = nil) {
        if paired { g.open() }
        g.gemm(w.weight(t.wk), x: x, out: k, n: rows)
        g.gemm(w.weight(t.wv), x: x, out: v, n: rows)
        if paired { g.shut() }
        rmsnormRows(&g, &w, x: k, d: s.headDim, rows: rows.times(s.heads),
                    norm: t.norm, eps: s.eps)
        rope(&g, x: k, pos3: pos3, one: one, rows: rows, headDim: s.headDim,
             heads: s.heads, nRot: s.nRot, base: s.base)
        g.append(pool: pool, k: k, v: v, kvDim: s.headDim * s.heads)
    }

    static func shift(_ g: inout Graph, _ w: inout Wires, _ p: MetalKVPool,
                      keep: Int, count: Int, rope: KVRope,
                      scratch: MTLBuffer) {
        let rows = p.len - keep - count
        if rows > 0 {
            let cells = rows * rope.kvDim
            let half = Val.k(cells * MemoryLayout<Float16>.stride)
            let k = w.whole(p.kAddr), v = w.whole(p.vAddr)
            let at = w.slot(scratch)
            let keys = Operand(slot: at, len: half)
            let values = Operand(slot: at, off: half, len: half)
            let args: [Val] = [
                .k(rope.kvDim), .k(rope.headDim), .k(rope.nRot),
                .f(rope.base), .k(keep + count), .k(rows), .k(count), .k(p.P),
            ]
            g.reside(pool: w.pool(p))
            g.kernel(.kvShiftGather, [k, v, keys, values], args,
                     grid: .k(cells))
            g.kernel(.kvShiftScatter, [keys, values, k, v], args,
                     grid: .k(cells))
        }
    }

    static func recurrent(_ g: inout Graph, _ w: inout Wires,
                          _ t: RecurrentWeights, _ s: RecurrentShape,
                          _ b: RecurrentSpans, rows: Val, one: Bool,
                          ring: RingVals, curve: GateCurve = .silu) {
        if Skips.runs("proj") {
            g.open()
            g.gemm(w.weight(t.qkv), x: b.x, out: b.qkv, n: rows)
            g.gemm(w.weight(t.z), x: b.x, out: b.z, n: rows)
            g.gemm(w.weight(t.beta), x: b.gated, out: b.betaPre, n: rows)
            g.gemm(w.weight(t.alpha), x: b.gated, out: b.alphaPre, n: rows)
            g.shut()
        }
        g.open()
        if Skips.runs("gate") {
            let dt = w.window(t.dt), a = w.window(t.a)
            let count = rows.times(s.values)
            g.kernel(.gdnGate,
                     [b.betaPre, b.alphaPre, dt.bound, a.bound, b.beta, b.g],
                     [dt.at, a.at, .k(s.values), count], grid: count)
        }
        if Skips.runs("conv") { conv(&g, &w, t, s, b, rows, one, ring) }
        g.shut()
        if Skips.runs("norm") {
            g.kernel(.l2normRowsBatch, [b.convOut],
                     [.k(s.state), .k(2 * s.keys), .k(s.convDim), .f(s.eps)],
                     grid: rows.times(2 * s.keys))
        }
        if Skips.runs("scan") { scan(&g, s, b, rows, ring) }
        gate(&g, &w, o: b.o, z: b.z, rows: rows.times(s.values), d: s.state,
             norm: t.norm, eps: s.eps, curve: curve)
    }

    private static func conv(_ g: inout Graph, _ w: inout Wires,
                             _ t: RecurrentWeights, _ s: RecurrentShape,
                             _ b: RecurrentSpans, _ rows: Val, _ one: Bool,
                             _ ring: RingVals) {
        let cw = w.window(t.conv)
        let bound = [b.qkv, b.conv, cw.bound, b.convOut]
        let plain = one && ring.slots.a == 0 && ring.slots.b == 1
            && ring.slot0.a == 0 && ring.slot0.b == 0
        if plain {
            g.kernel(.gdnConv, bound, [cw.at, .k(s.convDim), .k(s.dConv)],
                     grid: .k(s.convDim))
        } else {
            precondition(s.dConv <= 4, "gdn_conv_batch: ring[3] caps dConv "
                         + "at 4, got \(s.dConv)")
            g.kernel(.gdnConvBatch, bound,
                     [cw.at, .k(s.convDim), .k(s.dConv), rows, ring.slot0,
                      ring.slots, .k(s.convDim * (s.dConv - 1))],
                     grid: .k(s.convDim))
        }
    }

    private static func scan(_ g: inout Graph, _ s: RecurrentShape,
                             _ b: RecurrentSpans, _ rows: Val,
                             _ ring: RingVals) {
        let args: [Val] = [
            .k(s.values), .k(s.keys), .k(s.state),
            .f(1 / Float(s.state).squareRoot()), rows, .k(s.convDim),
            .k(s.keyDim), .k(s.valueDim), ring.slot0, ring.slots,
            .k(s.values * s.state * s.state),
        ]
        let bound = [b.convOut, b.g, b.beta, b.rec, b.o]
        let id = scanKernel(state: s.state)
        if id == .gdnScanBatch {
            g.kernel(id, bound, args, grid: .k(s.values * s.state))
        } else {
            g.kernel(id, bound, args, grid: .k(s.state / 16),
                     high: .k(s.values))
        }
    }

    static func scanKernel(state: Int) -> Kernel {
        var id = Kernel.gdnScanBatch
        if state == 64 {
            id = .gdnScanBatchK2
        } else if state == 128 {
            id = .gdnScanBatchK4
        } else if state == 256 {
            id = .gdnScanBatchK8
        }
        return id
    }

    static func ringFault(state: Int) -> String? {
        scanKernel(state: state) == .gdnScanBatch
            ? "the scan of a ring of states holds a state of 64, 128 or "
                + "256 values, and the file has \(state)"
            : nil
    }

    static func gate(_ g: inout Graph, _ w: inout Wires, o: Operand,
                     z: Operand, rows: Val, d: Int, norm: GGUFTensor,
                     eps: Float, curve: GateCurve = .silu) {
        let normed = Skips.runs("norm")
        let glued = Skips.runs("glue")
        let at = w.window(norm)
        if normed && glued && curve == .silu {
            g.kernel(.rmsnormRowsSilu, [o, at.bound, z],
                     [at.at, .k(d), .k(0), .f(eps)], grid: rows)
        } else {
            if normed {
                g.kernel(.rmsnormRows, [o, at.bound],
                         [at.at, .k(d), .k(0), .f(eps)], grid: rows)
            }
            if glued {
                g.kernel(curve == .silu ? .mulSilu : .q4MulSigmoid, [o, z],
                         [rows.times(d)], grid: rows.times(d))
            }
        }
    }
}
