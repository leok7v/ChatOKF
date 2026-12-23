import Foundation
import Metal

enum GraphVar {
    static let rows = 0
    static let base = 1
    static let rope = 2
    static let slot0 = 3
    static let slots = 4
    static let first = 5
    static let blocks = 6
    static let carried = 7
    static let width = 8
    static let words = 9
    static let sparse = 10
    static let masked = 11
    static let area = 12
    static let count = 13
}

struct Val {
    var b = 0
    var a = 0
    var v = 0

    static func k(_ value: Int) -> Val { Val(b: value) }

    static func f(_ value: Float) -> Val { Val(b: Int(value.bitPattern)) }

    static func rows(_ times: Int, plus more: Int = 0) -> Val {
        Val(b: more, a: times, v: GraphVar.rows)
    }

    static func of(_ variable: Int) -> Val { Val(b: 0, a: 1, v: variable) }

    func at(_ vars: [Int]) -> Int { b + a * vars[v] }

    func times(_ factor: Int) -> Val {
        Val(b: b * factor, a: a * factor, v: v)
    }
}

struct Operand {
    var slot: Int
    var off = Val()
    var len: Val
}

enum OpKind: UInt8 {
    case kernel, gemm, linear, append, attend, outer, mark
    case embed, rows, gemvAt, gemmId, dense, wait, sort, load, gather
    case dequant, top, copy, reside
}

struct Op {
    var kind: OpKind
    var group = 0
    var kernel = 0
    var ref = 0
    var aux = 0
    var first = 0
    var count = 0
    var vals = 0
    var grid = Val()
    var high = Val.k(1)
    var deep = Val.k(1)
    var per = 1
    var lanes = 0
    var tgmem = 0
    var when = -1
}

struct Graph {
    var ops: [Op] = []
    var operands: [Operand] = []
    var vals: [Val] = []
    var attends: [AttendShape] = []
    var forced: [Int: String] = [:]
    var marks: [Int] = []
    var groups = 0
    var group = 0
    var when = -1

    private mutating func push(_ op: Op, _ bound: [Operand]) {
        var made = op
        made.group = group
        made.when = when
        made.first = operands.count
        made.count = bound.count
        ops.append(made)
        operands += bound
    }

    mutating func open(forced reason: String? = nil) {
        groups += 1
        group = groups
        if let reason { forced[groups] = reason }
    }

    mutating func shut() { group = 0 }

    mutating func kernel(_ id: Kernel, _ bound: [Operand], _ args: [Val],
                         grid: Val, high: Val = .k(1), deep: Val = .k(1),
                         per: Int = 1, lanes: Int? = nil,
                         tgmem: Int? = nil) {
        let index = id.rawValue
        let row = Kernels.rows[index]
        let fields = row.args.reduce(0) { sum, block in
            sum + block.fields.count
        }
        precondition(bound.count == row.binds.count && args.count == fields,
                     "\(row.name): \(bound.count) operands and \(args.count) "
                     + "values for \(row.binds.count) and \(fields)")
        push(Op(kind: .kernel, kernel: index, vals: vals.count,
                grid: grid, high: high, deep: deep, per: per,
                lanes: lanes ?? row.lanes, tgmem: tgmem ?? row.tgmem), bound)
        vals += args
    }

    mutating func gemm(_ weight: Int, x: Operand, out: Operand, n: Val,
                       exact: Bool = false, thin: Int = 0,
                       fixed: Bool = false) {
        push(Op(kind: .gemm, ref: weight,
                aux: exact ? 1 : (fixed ? 2 : 0), grid: n, lanes: thin),
             [x, out])
    }

    mutating func dense(_ type: GGUFType, weights: Operand, x: Operand,
                        out: Operand, width: Val, rows: Val, n: Val,
                        exact: Bool = false, tensor: Bool = false) {
        push(Op(kind: .dense, ref: Int(type.rawValue),
                aux: (exact ? 1 : 0) | (tensor ? 2 : 0), grid: n,
                high: rows, deep: width), [weights, x, out])
    }

    mutating func wait() { push(Op(kind: .wait), []) }

    mutating func sort(keys: Operand, order: Operand, place: Operand,
                       pairs: Val, most: Int, into first: Int, per: Int = 1,
                       carried: [Operand] = []) {
        precondition(carried.isEmpty || carried.count == 2,
                     "a sort carries the values of one buffer into another")
        push(Op(kind: .sort, ref: first, aux: most, grid: pairs, per: per),
             [keys, order, place] + carried)
    }

    mutating func top(_ values: Operand, keys: Operand, shares: Operand,
                      rows: Val, most: Int, used: Int) {
        push(Op(kind: .top, aux: most, grid: rows, lanes: used),
             [values, keys, shares])
    }

    mutating func load(_ values: Operand, count: Val, into first: Int) {
        push(Op(kind: .load, ref: first, grid: count), [values])
    }

    mutating func gather(_ table: Int, ids: Operand, out: Operand,
                         count: Int, scale: Float) {
        push(Op(kind: .gather, ref: table, aux: count, grid: .f(scale)),
             [ids, out])
    }

    mutating func copy(_ src: Operand, out: Operand, bytes: Val) {
        push(Op(kind: .copy, grid: bytes), [src, out])
    }

    mutating func reside(pool: Int) { push(Op(kind: .reside, ref: pool), []) }

    mutating func rows(_ weight: Int, x: Operand, out: Operand, n: Val) {
        push(Op(kind: .rows, ref: weight, grid: n), [x, out])
    }

    mutating func embed(_ weight: Int, ids: Operand, out: Operand,
                        width: Int) {
        push(Op(kind: .embed, ref: weight, aux: width), [ids, out])
    }

    mutating func dequant(_ weight: Int, row: Val, out: Operand,
                          width: Int) {
        push(Op(kind: .dequant, ref: weight, aux: width, grid: row), [out])
    }

    mutating func gemvAt(_ weight: Int, rows: Int, x: Operand, out: Operand,
                         args: Operand) {
        push(Op(kind: .gemvAt, ref: weight, aux: rows), [x, out, args])
    }

    mutating func gemmId(_ weight: Int, x: Operand, out: Operand,
                         tiles: Operand, grid: Operand, at: Int) {
        push(Op(kind: .gemmId, ref: weight, aux: at), [x, out, tiles, grid])
    }

    mutating func linear(_ weight: Int, x: Operand, out: Operand,
                         scratch: Operand, n: Val) {
        push(Op(kind: .linear, ref: weight, grid: n), [x, out, scratch])
    }

    mutating func append(pool: Int, k: Operand, v: Operand, kvDim: Int,
                         reserve: Bool = true) {
        push(Op(kind: .append, ref: pool, aux: kvDim, per: reserve ? 1 : 0),
             [k, v])
    }

    mutating func attend(pool: Int, _ shape: AttendShape, q: Operand,
                         gate: Operand, out: Operand,
                         blocks: Operand? = nil) {
        push(Op(kind: .attend, ref: pool, aux: attends.count),
             [q, gate, out] + (blocks.map { b in [b] } ?? []))
        attends.append(shape)
    }

    mutating func attend(pool: Int, _ shape: AttendShape, q: Operand,
                         gate: Operand, out: Operand, cells: Operand,
                         count: Operand, bits: Operand, stride: Int,
                         block: Int) {
        push(Op(kind: .attend, ref: pool, aux: attends.count, lanes: stride,
                tgmem: block), [q, gate, out, cells, count, bits])
        attends.append(shape)
    }

    mutating func outer(h: Operand, src: Operand, n: Int) {
        push(Op(kind: .outer, aux: n), [h, src])
    }

    mutating func mark(_ layer: Int) {
        precondition(layer == marks.count, "marks go up by one from 0")
        marks.append(ops.count)
        ops.append(Op(kind: .mark, ref: layer))
    }

    func layer(_ il: Int) -> Range<Int> { marks[il] ..< marks[il + 1] }
}

final class ArgArea {
    let buf: MTLBuffer
    private var used = 0

    init(bytes: Int = 1 << 20, _ device: MTLDevice) {
        buf = device.makeBuffer(length: bytes, options: .storageModeShared)!
    }

    convenience init(_ ctx: MetalContext) { self.init(ctx.device) }

    func put(_ src: UnsafeRawPointer, _ count: Int) -> Int {
        let need = (count + 15) & ~15
        if used + need > buf.length { used = 0 }
        let at = used
        memcpy(buf.contents() + at, src, count)
        used += need
        return at
    }
}

struct GraphFrame {
    var bufs: [MTLBuffer]
    var tensors: [GGUFTensor]
    var refs: [WeightRef]
    var pools: [MetalKVPool]
    var vars: [Int]
    var area: ArgArea
    var srqs: [SRQ] = []
    var tables: [GGUFTensor] = []
}

enum Runner {

    static func run(_ g: Graph, _ range: Range<Int>, _ f: MetalEnc,
                    _ fr: GraphFrame, serial: Bool = false) {
        var frame = fr
        let end = resume(g, range, f, &frame, serial: serial)
        precondition(end == range.upperBound,
                     "a range with a wait runs through resume")
    }

    static func whole(_ g: Graph, _ f: MetalEnc, _ fr: GraphFrame,
                      fresh: Bool, owner: String, serial: Bool = false) {
        if fresh { Verify.clean(g, fr, owner) }
        run(g, 0 ..< g.ops.count, f, fr, serial: serial)
    }

    private static func on(_ op: Op, _ fr: GraphFrame) -> Bool {
        op.when < 0 || fr.vars[op.when] != 0
    }

    static func resume(_ g: Graph, _ range: Range<Int>, _ f: MetalEnc,
                       _ fr: inout GraphFrame, serial: Bool = false) -> Int {
        var i = range.lowerBound
        withUnsafeTemporaryAllocation(byteCount: Kernels.blockBytes,
                                      alignment: 8) { mem in
            var open = 0
            while i < range.upperBound
                    && !(g.ops[i].kind == .wait && on(g.ops[i], fr)) {
                let op = g.ops[i]
                let group = serial ? 0 : op.group
                if group != open {
                    if open != 0 { f.end() }
                    if group != 0 { f.begin() }
                    open = group
                }
                if on(op, fr) {
                    switch op.kind {
                    case .sort, .load: tally(g, op, &fr)
                    case .top: topped(g, op, fr)
                    case .gather: gathered(g, op, fr)
                    case .copy: copied(g, op, fr)
                    default: step(g, op, f, fr, mem)
                    }
                }
                i += 1
            }
            if open != 0 { f.end() }
        }
        return i
    }

    private static func tally(_ g: Graph, _ op: Op, _ fr: inout GraphFrame) {
        let count = op.grid.at(fr.vars)
        let read = fr.bufs[g.operands[op.first].slot].u32(count)
        if op.kind == .load {
            for i in 0 ..< count { fr.vars[op.ref + i] = Int(read[i]) }
        } else {
            var starts = [Int](repeating: 0, count: op.aux + 1)
            for p in 0 ..< count { starts[Int(read[p]) + 1] += 1 }
            for key in 0 ..< op.aux { starts[key + 1] += starts[key] }
            var next = starts
            let order = fr.bufs[g.operands[op.first + 1].slot].u32(count)
            let place = fr.bufs[g.operands[op.first + 2].slot].u32(count)
            for p in 0 ..< count {
                let key = Int(read[p])
                order[next[key]] = UInt32(p / op.per)
                place[p] = UInt32(next[key])
                next[key] += 1
            }
            if op.count == 5 {
                let from = fr.bufs[g.operands[op.first + 3].slot].f32(count)
                let to = fr.bufs[g.operands[op.first + 4].slot].f32(count)
                for p in 0 ..< count { to[Int(place[p])] = from[p] }
            }
            for key in 0 ..< op.aux {
                fr.vars[op.ref + key] = starts[key]
                fr.vars[op.ref + op.aux + key] = starts[key + 1] - starts[key]
            }
        }
    }

    static func topPicks(_ row: UnsafePointer<Float>, of count: Int,
                         into pick: UnsafeMutablePointer<UInt32>,
                         shares w: UnsafeMutablePointer<Float>, used: Int) {
        var value = [Float](repeating: 0, count: used)
        var n = 0
        for e in 0 ..< count {
            let v = row[e]
            var at = min(n, used)
            while at > 0 && value[at - 1] < v { at -= 1 }
            if at < used {
                var j = min(n, used - 1)
                while j > at {
                    pick[j] = pick[j - 1]
                    value[j] = value[j - 1]
                    j -= 1
                }
                pick[at] = UInt32(e)
                value[at] = v
                n += 1
            }
        }
        var total: Float = 0
        for k in 0 ..< used { total += expf(value[k] - value[0]) }
        for k in 0 ..< used { w[k] = expf(value[k] - value[0]) / total }
    }

    private static func topped(_ g: Graph, _ op: Op, _ fr: GraphFrame) {
        let rows = op.grid.at(fr.vars), most = op.aux, used = op.lanes
        let buf = { (j: Int) in fr.bufs[g.operands[op.first + j].slot] }
        nonisolated(unsafe) let values = buf(0).f32(rows * most).baseAddress!
        nonisolated(unsafe) let keys = buf(1).u32(rows * used).baseAddress!
        nonisolated(unsafe) let shares = buf(2).f32(rows * used).baseAddress!
        DispatchQueue.concurrentPerform(iterations: rows) { t in
            topPicks(values + t * most, of: most, into: keys + t * used,
                     shares: shares + t * used, used: used)
        }
    }

    private static func gathered(_ g: Graph, _ op: Op, _ fr: GraphFrame) {
        let ids = g.operands[op.first], out = g.operands[op.first + 1]
        let id = (fr.bufs[ids.slot].contents() + ids.off.at(fr.vars))
            .load(as: UInt32.self)
        let row = (fr.bufs[out.slot].contents() + out.off.at(fr.vars))
            .assumingMemoryBound(to: Float.self)
        let scale = Float(bitPattern: UInt32(op.grid.b))
        GQ.gather(fr.tables[op.ref], row: Int(id), from: 0, count: op.aux,
                  into: row)
        for i in 0 ..< op.aux { row[i] *= scale }
    }

    private static func copied(_ g: Graph, _ op: Op, _ fr: GraphFrame) {
        let src = g.operands[op.first], out = g.operands[op.first + 1]
        memcpy(fr.bufs[out.slot].contents() + out.off.at(fr.vars),
               fr.bufs[src.slot].contents() + src.off.at(fr.vars),
               op.grid.at(fr.vars))
    }

    private static func step(_ g: Graph, _ op: Op, _ f: MetalEnc,
                             _ fr: GraphFrame,
                             _ mem: UnsafeMutableRawBufferPointer) {
        switch op.kind {
        case .kernel: kernel(g, op, f, fr, mem)
        case .gemm:
            let x = g.operands[op.first], out = g.operands[op.first + 1]
            f.gemmThin(fr.tensors[op.ref], X: fr.bufs[x.slot],
                       out: fr.bufs[out.slot], off: fr.refs[op.ref],
                       N: op.grid.at(fr.vars),
                       at: MetalEnc.GemmAt(x: x.off.at(fr.vars),
                                           out: out.off.at(fr.vars)),
                       exact: op.aux == 1
                           || (op.aux == 0 && MetalEnc.exactTiles),
                       most: op.lanes)
        case .dense:
            let held = g.operands[op.first], x = g.operands[op.first + 1]
            let out = g.operands[op.first + 2]
            f.gemmDense(Runner.shaped(op, fr.vars, fr.bufs[held.slot]),
                        X: fr.bufs[x.slot],
                        out: fr.bufs[out.slot],
                        off: WeightRef(buf: fr.bufs[held.slot],
                                       local: UInt64(held.off.at(fr.vars))),
                        N: op.grid.at(fr.vars),
                        at: MetalEnc.GemmAt(x: x.off.at(fr.vars),
                                            out: out.off.at(fr.vars)),
                        exact: op.aux & 1 != 0, tensor: op.aux & 2 != 0)
        case .rows, .embed, .gemvAt, .gemmId, .dequant:
            routed(g, op, f, fr)
        case .linear:
            let x = g.operands[op.first]
            f.linear(fr.tensors[op.ref], X: fr.bufs[x.slot],
                     out: fr.bufs[g.operands[op.first + 1].slot],
                     off: fr.refs[op.ref], N: op.grid.at(fr.vars),
                     srq: fr.srqs[op.ref],
                     scratch: fr.bufs[g.operands[op.first + 2].slot])
        case .append:
            let pool = fr.pools[op.ref]
            let base = fr.vars[GraphVar.base], n = fr.vars[GraphVar.rows]
            if op.per == 1 { pool.appendBatch(n) }
            f.kvAppendBatch(kCurN: fr.bufs[g.operands[op.first].slot],
                            vCurN: fr.bufs[g.operands[op.first + 1].slot],
                            kAddr: pool.kAddr, vAddr: pool.vAddr,
                            pages: pool.pages(rows: base, base + n - 1),
                            kvDim: op.aux, basePos: base, P: pool.P, N: n)
        case .attend: attend(g, op, f, fr)
        case .outer:
            f.accumOuter(h: fr.bufs[g.operands[op.first].slot],
                         src: fr.bufs[g.operands[op.first + 1].slot],
                         n: op.aux)
        case .reside:
            f.e.useResources(fr.pools[op.ref].residentPages,
                             usage: [.read, .write])
        case .mark, .wait, .sort, .load, .gather, .top, .copy: break
        }
    }

    static func shaped(_ op: Op, _ vars: [Int],
                       _ held: MTLBuffer) -> GGUFTensor {
        let type = GGUFType(rawValue: Int32(op.ref))!
        let width = op.deep.at(vars), rows = op.high.at(vars)
        return GGUFTensor(name: "held", dims: [width, rows], type: type,
                          base: UnsafeRawPointer(held.contents()),
                          byteCount: rows * GGUF.rowByteCount(type, width))
    }

    private static func attend(_ g: Graph, _ op: Op, _ f: MetalEnc,
                               _ fr: GraphFrame) {
        let buf = { (j: Int) in fr.bufs[g.operands[op.first + j].slot] }
        let n = fr.vars[GraphVar.rows]
        let listed = op.count == 6 && fr.vars[GraphVar.sparse] != 0
        Mixers.attend(
            f, fr.pools[op.ref], g.attends[op.aux],
            AttendRows(q: buf(0), gate: buf(1), out: buf(2)),
            basePos: fr.vars[GraphVar.base], N: n,
            blocks: op.count == 4 ? buf(3) : nil,
            keys: listed ? PickedKeys(cells: buf(3), count: buf(4),
                                      stride: op.lanes) : nil,
            picked: listed && fr.vars[GraphVar.masked] != 0
                ? AttnPicked(bits: buf(5), words: fr.vars[GraphVar.words],
                             pool: op.tgmem) : nil)
    }

    private static func routed(_ g: Graph, _ op: Op, _ f: MetalEnc,
                               _ fr: GraphFrame) {
        let at = { (j: Int) in g.operands[op.first + j] }
        let buf = { (j: Int) in fr.bufs[at(j).slot] }
        let off = { (j: Int) in at(j).off.at(fr.vars) }
        let t = fr.tensors[op.ref], ref = fr.refs[op.ref]
        switch op.kind {
        case .rows:
            f.gemmRows(t, X: buf(0), out: buf(1), off: ref,
                       N: op.grid.at(fr.vars))
        case .embed:
            f.embedBatch(ids: buf(0), weightOff: ref, out: buf(1),
                         nEmbd: op.aux, N: fr.vars[GraphVar.rows],
                         type: t.type, idsOffBytes: off(0))
        case .dequant:
            let row = op.grid.at(fr.vars) * GGUF.rowByteCount(t.type, op.aux)
            f.dequantRow(weightOff: ref + UInt64(row), out: buf(0),
                         n: op.aux, type: t.type, outOffBytes: off(0))
        case .gemvAt:
            f.gemvAt(t, rows: op.aux, buf: ref.buf, x: buf(0),
                     xOffBytes: off(0), out: buf(1), outOffBytes: off(1),
                     args: buf(2), argsOffBytes: off(2))
        default:
            f.gemmId(t, off: ref, X: buf(0), out: buf(1), tiles: buf(2),
                     grid: buf(3), gridOffBytes: op.aux)
        }
    }

    private static func kernel(_ g: Graph, _ op: Op, _ f: MetalEnc,
                               _ fr: GraphFrame,
                               _ mem: UnsafeMutableRawBufferPointer) {
        let row = Kernels.rows[op.kernel]
        let made = f.ctx.kernel(op.kernel)
        let wide = (op.grid.at(fr.vars) + op.per - 1) / op.per
        let grid = MTLSize(width: wide, height: op.high.at(fr.vars),
                           depth: op.deep.at(fr.vars))
        let width = row.wide >= 0
            ? g.vals[op.vals + row.wide].at(fr.vars) : 0
        f.run(row.name, made.pipe, grid: grid,
              lanes: row.threads(most: made.lanes, room: made.room,
                                 wide: wide, width: width, asked: op.lanes),
              groups: row.rule == .groups, tgmem: op.tgmem) { e in
            for j in 0 ..< op.count {
                let bound = g.operands[op.first + j]
                e.setBuffer(fr.bufs[bound.slot], offset: bound.off.at(fr.vars),
                            index: row.binds[j].index)
            }
            var next = op.vals
            for block in row.args {
                for field in block.fields {
                    Kernels.put(g.vals[next].at(fr.vars), field, mem)
                    next += 1
                }
                e.setBuffer(fr.area.buf,
                            offset: fr.area.put(mem.baseAddress!,
                                                block.stride),
                            index: block.index)
            }
        }
    }
}
