import Foundation
import Metal

struct InkJob {
    let cur: Operand
    let kind: Int
    let out: Operand
}

enum InkVar {
    static let reach = GraphVar.count
    static let near = GraphVar.count + 1
    static let row = GraphVar.count + 2
    static let rings = GraphVar.count + 3

    static func has(_ c: InklingConfig) -> Int { rings + c.slots }

    static func ids(_ c: InklingConfig) -> Int {
        has(c) + InklingMetal.grouping
    }

    static func starts(_ c: InklingConfig) -> Int {
        ids(c) + InklingMetal.grouping * c.nExpertUsed
    }

    static func counts(_ c: InklingConfig) -> Int { starts(c) + c.nExpert }

    static func chunks(_ c: InklingConfig) -> Int { counts(c) + c.nExpert }

    static func count(_ c: InklingConfig, batch: Int) -> Int {
        chunks(c) + InkChunk.each * InkChunk.most(batch)
    }
}

enum InkChunk {
    static let some = 0, start = 1, last = 2, kinds = 3
    static let tiled = 0, looped = 1, reach = 2, first = 3, span = 4
    static let gap = 5, kind = 6
    static let each = kinds + 2 * kind

    static func most(_ batch: Int) -> Int {
        (batch + InklingMetal.chunk - 1) / InklingMetal.chunk
    }
}

enum InkSlot {
    static let scores = 0, units = 1, stats = 2, mixScores = 3, mixed = 4
    static let ctrl = 5, steered = 6, inputs = 7, q = 8, k = 9, v = 10
    static let kc = 11, vc = 12, r = 13, sink = 14, gate = 15, kTaps = 16
    static let vTaps = 17, attn = 18, proj = 19, attnOut = 20, x = 21
    static let staged = 22, prelude = 23, messages = 24, res = 25
    static let fmix = 26, fctl = 27, fin = 28, route = 29, ids = 30
    static let order = 31, place = 32, wts = 33, both = 34, act = 35
    static let down = 36, fsum = 37, fconv = 38, hidden = 39
    static let byHead = 40, norms = 41, heard = 42, recent = 43, near = 44
    static let gathered = 45, chosen = 46, logits = 48
    static let keys = 49
    static let streams = 4

    static func values(_ c: InklingConfig) -> Int { keys + c.slots }

    static func past(_ c: InklingConfig) -> Int { keys + 2 * c.slots }

    static func count(_ c: InklingConfig) -> Int {
        keys + (2 + streams) * c.slots
    }
}

enum InkMark {
    static let scores = 1, output = 2, residual = 3, feed = 4, sum = 5
    static let last = 6, each = 7
}

enum InkEnd {
    static let head = 1, heads = 2, end = 3
}

struct InkStep {
    let slot: Int
    let layer: Int
    let pass: Int
}

enum InkRegime {
    static let one = 1, wide = 2, sharp = 4, trailed = 8, plain = 16
    static let broad = 32, all = 64, fine = 128
}

struct InkParts {
    let model: InklingModel
    let batch: Int
    let half: Bool
    let capacity: Int
    let wraps: Bool
    let trail: [[MTLBuffer]]
    let heads: MTLBuffer?
    let taps: MTLBuffer?
    let sources: [Int]
}

struct InkBuilder {
    let p: InkParts
    let regime: Int
    var g = Graph()
    var w: Wires

    private var c: InklingConfig { p.model.cfg }
    private var one: Bool { regime & InkRegime.one != 0 }
    private var wide: Bool { regime & InkRegime.wide != 0 }
    private var sharp: Bool { regime & InkRegime.sharp != 0 }
    private var rows: Val { one ? .k(1) : .rows(1) }
    private var n: Int { c.nEmbd }
    private var cell: Int { p.batch * c.nEmbd * 4 }
    private var all: Val { rows.times(c.nEmbd) }

    static func steps(_ c: InklingConfig) -> [InkStep] {
        var out: [InkStep] = []
        for il in 0 ..< c.loopStart {
            out.append(InkStep(slot: il, layer: il, pass: 0))
        }
        for pass in 0 ..< c.loopCount {
            for ip in c.loopStart ..< c.loopEnd {
                out.append(InkStep(slot: c.slot(pass: pass, layer: ip),
                                   layer: ip, pass: pass))
            }
        }
        for il in c.loopEnd ..< c.nLayer {
            out.append(InkStep(slot: il, layer: il, pass: 0))
        }
        return out
    }

    private static func packed(_ L: InklingModel.Layer) -> Bool {
        L.gateUp.type == .nvfp4 && L.down.type == .nvfp4
    }

    private func d(_ slot: Int) -> Operand { Operand(slot: slot, len: .k(1)) }

    private func far(_ slot: Int, _ off: Val) -> Operand {
        Operand(slot: slot, off: off, len: .k(1))
    }

    static func build(_ parts: InkParts, _ regime: Int,
                      _ wires: inout Wires) -> Graph {
        var b = InkBuilder(p: parts, regime: regime, w: wires)
        b.pass()
        wires = b.w
        return b.g
    }

    private func at(_ slot: Int, _ j: Int = 0) -> Operand {
        Operand(slot: slot, off: .k(j * cell), len: all.times(4))
    }

    private func tall(_ slot: Int, _ count: Int) -> Operand {
        let row = all.times(4)
        return Operand(slot: slot,
                       len: Val(b: row.b + (count - 1) * cell, a: row.a,
                                v: row.v))
    }

    private func s(_ slot: Int, _ width: Int) -> Operand {
        Operand(slot: slot, len: rows.times(width * 4))
    }

    private func part(_ slot: Int, at: Int = 0, bytes: Int) -> Operand {
        Operand(slot: slot, off: .k(at), len: .k(bytes))
    }

    private var none: Operand { part(InkSlot.stats, bytes: 64) }

    private var units: Operand {
        part(InkSlot.units, bytes: InklingMetal.unitSlots * cell)
    }

    private func gates(_ j: Int) -> Operand {
        Operand(slot: InkSlot.ctrl, off: .k(j * p.batch * c.gateRank * 4),
                len: rows.times(c.gateRank * 4))
    }

    private func ring(_ slot: Int) -> Val { .of(InkVar.rings + slot) }

    private func keys(_ slot: Int) -> Operand {
        Operand(slot: InkSlot.keys + slot,
                len: ring(slot).times(c.kvDim * (p.half ? 2 : 4)))
    }

    private func values(_ slot: Int) -> Operand {
        Operand(slot: InkSlot.values(c) + slot,
                len: ring(slot).times(c.kvDim * (p.half ? 2 : 4)))
    }

    private func named(_ layer: Int, _ name: String) -> GGUFTensor {
        p.model.gguf.known("blk.\(layer).\(name).weight")
    }

    private mutating func file(_ t: GGUFTensor) -> Operand {
        precondition(t.type == .f32, "\(t.name) is not F32")
        return w.bound(t)
    }

    static func whole(_ g: inout Graph, _ ctx: MetalContext, _ id: Kernel,
                      _ bound: [Operand], _ a: [Val], groups: Val,
                      floats: Int = 1) {
        let made = ctx.kernel(id.rawValue)
        let most = made.pipe.maxTotalThreadsPerThreadgroup
        g.kernel(id, bound, a, grid: groups, lanes: most,
                 tgmem: (most / made.lanes * floats * 4 + 15) & ~15)
    }

    private func form(_ plain: Kernel, _ halved: Kernel) -> Kernel {
        p.half ? halved : plain
    }

    private mutating func emit(_ id: Kernel, _ bound: [Operand],
                               _ a: [Val], _ wide: Val,
                               _ high: Val = .k(1), _ deep: Val = .k(1),
                               lanes: Int? = nil, tgmem: Int = 0) {
        g.kernel(id, bound, a, grid: wide, high: high, deep: deep,
                 lanes: lanes ?? w.ctx.kernel(id.rawValue).lanes,
                 tgmem: tgmem)
    }

    private mutating func copy(_ src: Operand, _ dst: Operand) {
        emit(.inkCopy, [src, dst], [all], all)
    }

    private mutating func gemm(_ t: GGUFTensor, _ x: Operand, _ out: Int) {
        g.gemm(w.weight(t), x: x, out: s(out, t.dims[1]), n: rows,
               exact: regime & InkRegime.sharp != 0)
    }

    private mutating func dense(_ t: GGUFTensor, _ x: Operand, _ out: Int) {
        precondition(t.type == .f32 || t.type == .bf16,
                     "\(t.name) is not a dense tensor")
        let at = w.window(t)
        emit(.inkDense, [at.bound, x, s(out, t.dims[1])],
             [at.at, .k(t.dims[0]), .k(t.dims[1]),
              .k(t.type == .bf16 ? 1 : 0)], .k(t.dims[1]), rows)
    }

    private mutating func unit(_ src: Operand, _ dst: Operand,
                               weight: Operand? = nil, eps: Float) {
        InkBuilder.whole(&g, w.ctx, .inkUnit, [src, dst, weight ?? none],
                         [.k(n), .k(weight == nil ? 0 : 1), .f(eps)],
                         groups: rows)
    }

    private func mixing(_ states: [Int], rows q: Int, normed: Bool = false,
                        mixEps: Float = 0, eps: Float = 0) -> [Val] {
        precondition(states.count <= 5 && q <= 4,
                     "a depth mix of \(states.count) states, \(q) rows")
        let s = states + [0, 0, 0, 0, 0]
        return [.k(n), .k(states.count), .k(q), .k(s[0]), .k(s[1]),
                .k(s[2]), .k(s[3]), .k(s[4]), .k(normed ? 1 : 0),
                .k(p.batch * n), .f(1 / Float(n).squareRoot()), .f(mixEps),
                .f(eps)]
    }

    private mutating func blend(_ x: Operand, _ states: [Int],
                                _ queries: Operand, rows q: Int, _ out: Int,
                                weights: [Operand] = []) {
        let wt = weights + [none, none, none]
        let a = mixing(states, rows: q, normed: !weights.isEmpty,
                       mixEps: InklingEngine.mixEps, eps: c.eps)
        InkBuilder.whole(
            &g, w.ctx, .inkMix,
            [x, units, queries, tall(out, q), wt[0], wt[1], wt[2]], a,
            groups: rows, floats: 25)
    }

    private mutating func mix(_ states: [Int], _ queries: Operand,
                              count q: Int, _ out: Int) {
        let a = mixing(states, rows: q)
        let dots = s(InkSlot.mixScores, 64)
        emit(.inkDots, [units, queries, dots], a, .k(states.count), .k(q),
             rows)
        emit(.inkBlend, [units, dots, tall(out, q)], a, .k(n), .k(q), rows)
    }

    private mutating func mixed(_ x: Operand, _ states: [Int],
                                _ queries: Operand, rows q: Int,
                                _ out: Int) {
        if one {
            blend(x, states, queries, rows: q, out)
        } else {
            unit(x, at(InkSlot.units, states[states.count - 1]),
                 eps: InklingEngine.mixEps)
            mix(states, queries, count: q, out)
        }
    }

    private mutating func control(_ jobs: [InkJob], layer: Int) {
        let rank = c.gateRank
        g.open()
        for job in jobs {
            let kind = InklingModel.controls[job.kind]
            emit(.inkCtrlDown,
                 [job.cur, at(InkSlot.messages, job.kind),
                  file(named(layer, "loop_\(kind)_ctrl_down")),
                  gates(job.kind)],
                 [.k(n), .k(rank), .f(InklingEngine.mixEps)], .k(rank), rows)
        }
        g.shut()
        g.open()
        for job in jobs {
            let kind = InklingModel.controls[job.kind]
            emit(.inkCtrlMix,
                 [job.cur, at(InkSlot.messages, job.kind),
                  file(named(layer, "loop_\(kind)_ctrl_gain")),
                  file(named(layer, "loop_\(kind)_ctrl_forget")),
                  gates(job.kind), job.out],
                 [.k(n), .k(rank)], .k(n), rows)
        }
        g.shut()
    }

    private mutating func convolve(_ cur: Int, _ weight: GGUFTensor,
                                   _ taps: Int?, slot: Int, stream: Int,
                                   _ out: Int, width: Int) {
        let scale = 1 / Float((taps == nil ? 1 : 2) * c.taps + 1)
            .squareRoot()
        let kept = part(InkSlot.past(c) + InkSlot.streams * slot + stream,
                        bytes: (c.taps - 1) * width * 4)
        let tapped = taps.map { t in s(t, c.taps * c.nHeadKV) } ?? none
        emit(.inkConv, [s(cur, width), file(weight), kept, tapped,
                        s(out, width)],
             [.k(width), .k(c.taps), .k(taps == nil ? 0 : 1),
              .k(c.nHeadKV), rows, .f(scale)], .k(width), rows)
        if !one {
            emit(.inkPast, [s(cur, width), kept],
                 [.k(width), .k(c.taps), rows], .k(width))
            if regime & InkRegime.trailed != 0 {
                emit(.inkCopy, [s(cur, width), w.whole(p.trail[slot][stream])],
                     [rows.times(width)], rows.times(width))
            }
        }
    }

    private mutating func projected(_ step: InkStep, distinct: Int) {
        let ip = step.layer, slot = step.slot
        let full = c.full[ip]
        let inQ = at(InkSlot.inputs, 0)
        let inK = at(InkSlot.inputs, distinct == 3 ? 1 : 0)
        let inV = at(InkSlot.inputs, distinct == 3 ? 2 : 0)
        g.open()
        gemm(named(ip, "attn_q"), inQ, InkSlot.q)
        gemm(named(ip, "attn_k"), inK, InkSlot.k)
        gemm(named(ip, "attn_v"), inV, InkSlot.v)
        gemm(named(ip, "attn_rel"), inQ, InkSlot.r)
        dense(named(ip, "attn_sink_proj"), inQ, InkSlot.sink)
        gemm(named(ip, "attn_gate"), inQ, InkSlot.gate)
        if full {
            dense(named(ip, "attn_k_conv_proj"), inK, InkSlot.kTaps)
            dense(named(ip, "attn_v_conv_proj"), inV, InkSlot.vTaps)
        }
        g.shut()
        if one { g.open() }
        convolve(InkSlot.k, named(ip, "attn_k_conv"),
                 full ? InkSlot.kTaps : nil, slot: slot, stream: 0,
                 InkSlot.kc, width: c.kvDim)
        convolve(InkSlot.v, named(ip, "attn_v_conv"),
                 full ? InkSlot.vTaps : nil, slot: slot, stream: 1,
                 InkSlot.vc, width: c.kvDim)
        if one { g.shut() }
    }

    private func side(_ count: Int, _ width: Int, unit: Bool,
                      scaled: Bool) -> [Val] {
        [.k(count), .k(width), .k(unit ? 1 : 0), .k(scaled ? 1 : 0)]
    }

    private mutating func stored(_ step: InkStep) {
        let ip = step.layer, slot = step.slot
        let full = c.full[ip]
        let hd = c.headDim, heads = c.nHead * c.headDim, kv = c.kvDim
        let base = Val.of(GraphVar.base)
        let q = s(InkSlot.q, heads), r = s(InkSlot.r, c.nHead * c.nRel)
        let k = s(InkSlot.k, kv), v = s(InkSlot.v, kv)
        g.open()
        emit(.inkClip,
             [q, file(named(ip, "attn_q_clip")), q, r,
              file(named(ip, "attn_rel_clip")), r],
             side(c.nHead, hd, unit: false, scaled: true)
                 + side(c.nHead, c.nRel, unit: false, scaled: true)
                 + [base, .f(c.qkClip), .f(1), .f(0), .f(c.relClip),
                    .f(full ? c.logAlpha : 0), .f(c.logFloor)],
             .k(2 * c.nHead), rows)
        emit(.inkClip,
             [s(InkSlot.kc, kv), none, k, s(InkSlot.vc, kv), none, v],
             side(c.nHeadKV, hd, unit: false, scaled: false)
                 + side(c.nHeadKV, hd, unit: true, scaled: false)
                 + [.k(0), .f(c.qkClip), .f(1), .f(c.eps), .f(0), .f(0),
                    .f(0)],
             .k(2 * c.nHeadKV), rows)
        g.shut()
        emit(form(.inkStore, .inkStoreH), [k, v, keys(slot), values(slot)],
             [.k(kv), .k(hd), ring(slot), base], .k(kv), rows)
    }

    private func reading(_ step: InkStep, reach: Val, from: Val) -> [Val] {
        let ip = step.layer
        return [ring(step.slot), .k(c.headDim), .k(c.nHead / c.nHeadKV),
                .k(c.nRel), .k(c.extent(ip)),
                .k(c.full[ip] ? 0 : c.window), .of(GraphVar.base), reach,
                .k(c.nHead), from, .f(1 / Float(c.headDim).squareRoot())]
    }

    private mutating func scored(_ step: InkStep, reach: Val, from: Val,
                                 tokens: Val) {
        let ip = step.layer, slot = step.slot
        let hd = c.headDim, heads = c.nHead * c.headDim
        let a = reading(step, reach: reach, from: from)
        let scores = Operand(slot: InkSlot.scores,
                             len: one ? reach.times(c.nHead * 4) : .k(1))
        emit(form(.inkScores, .inkScoresH),
             [s(InkSlot.q, heads), keys(slot),
              s(InkSlot.r, c.nHead * c.nRel),
              file(named(ip, "attn_rel_bias")), s(InkSlot.sink, c.nHead),
              scores], a, reach, .k(c.nHeadKV), tokens)
        InkBuilder.whole(&g, w.ctx, .inkSoft, [scores], a,
                         groups: tokens.times(c.nHead))
        emit(form(.inkAttend, .inkAttendH),
             [scores, values(slot), s(InkSlot.gate, heads),
              s(InkSlot.attn, heads)], a, .k(hd), .k(c.nHeadKV), tokens)
    }

    private mutating func tiled(_ step: InkStep, at: Int, kind: Int) {
        let slot = step.slot, hd = c.headDim
        let full = c.full[step.layer]
        let some = Val.of(at + InkChunk.some)
        let from = Val.of(at + InkChunk.start)
        let last = Val.of(at + InkChunk.last)
        let first = Val.of(kind + InkChunk.first)
        let span = Val.of(kind + InkChunk.span)
        let gap = Val.of(kind + InkChunk.gap)
        let rows = some.times(c.nHead / c.nHeadKV)
        let wrapped = !full && p.wraps
        let direct = !wrapped && !(p.half && sharp)
        let wide = direct && p.half ? 2 : 4
        let copy = wrapped ? InkSlot.near : InkSlot.recent
        let b: [Val] = [.k(hd), .k(c.nHead), some, from]
        emit(.inkHeads, [d(InkSlot.q), d(InkSlot.byHead)], b, .k(hd),
             .k(c.nHead), some)
        if !direct {
            emit(form(.inkNear, .inkNearH), [keys(slot), d(copy)],
                 [.k(hd), span, ring(slot), first, last], .k(hd), span,
                 .k(c.nHeadKV))
        }
        g.open()
        for head in 0 ..< c.nHeadKV {
            var held = far(copy, span.times(head * hd * 4))
            if direct && full {
                held = far(InkSlot.keys + slot,
                           ring(slot).times(head * hd * wide))
            } else if direct {
                held = far(InkSlot.keys + slot,
                           Val(b: head * p.capacity * hd * wide,
                               a: hd * wide, v: kind + InkChunk.first))
            }
            g.dense(direct && p.half ? .f16 : .f32, weights: held,
                    x: far(InkSlot.byHead, rows.times(head * hd * 4)),
                    out: far(InkSlot.scores, gap.times(head)),
                    width: .k(hd), rows: span, n: rows, exact: sharp,
                    tensor: regime & InkRegime.plain == 0)
        }
        g.shut()
        emit(.inkSoftRows,
             [d(InkSlot.scores), d(InkSlot.r),
              file(named(step.layer, "attn_rel_bias")), d(InkSlot.sink),
              d(InkSlot.norms)],
             [span, some, .k(c.nRel), .k(c.extent(step.layer)),
              .k(full ? 0 : c.window), .of(GraphVar.base), first,
              .k(c.nHead), from, .f(1 / Float(hd).squareRoot())],
             some.times(c.nHead))
        emit(form(.inkWindow, .inkWindowH),
             [values(slot), d(InkSlot.recent)],
             [span, ring(slot), first, last], span, .k(c.kvDim))
        g.open()
        for head in 0 ..< c.nHeadKV {
            g.dense(.f32, weights: far(InkSlot.recent,
                                       span.times(head * hd * 4)),
                    x: far(InkSlot.scores, gap.times(head)),
                    out: far(InkSlot.heard, rows.times(head * hd * 4)),
                    width: span, rows: .k(hd), n: rows, exact: sharp,
                    tensor: regime & InkRegime.plain == 0)
        }
        g.shut()
        emit(.inkGate,
             [d(InkSlot.heard), d(InkSlot.gate), d(InkSlot.attn),
              d(InkSlot.norms)], b, .k(hd), .k(c.nHead), some)
    }

    private mutating func chunked(_ step: InkStep) {
        let windowed = c.full[step.layer] ? 0 : 1
        for i in 0 ..< InkChunk.most(p.batch) {
            let at = InkVar.chunks(c) + InkChunk.each * i
            let kind = at + InkChunk.kinds + InkChunk.kind * windowed
            g.when = kind + InkChunk.tiled
            tiled(step, at: at, kind: kind)
            g.when = kind + InkChunk.looped
            scored(step, reach: .of(kind + InkChunk.reach),
                   from: .of(at + InkChunk.start),
                   tokens: .of(at + InkChunk.some))
            g.when = -1
        }
    }

    private mutating func fed(_ ip: Int, _ blocks: [Int], looped: Bool) {
        let states = blocks + [InklingMetal.scratch]
        let asked = file(named(ip, "ffn_res_query"))
        let norm = file(named(ip, "ffn_norm"))
        let res = at(InkSlot.res), fin = at(InkSlot.fin)
        if looped {
            mixed(res, states, asked, rows: 1, InkSlot.fmix)
            control([InkJob(cur: at(InkSlot.fmix), kind: 3,
                            out: at(InkSlot.fctl))], layer: ip)
            unit(at(InkSlot.fctl), fin, weight: norm, eps: c.eps)
        } else if one {
            blend(res, states, asked, rows: 1, InkSlot.fin, weights: [norm])
        } else {
            mixed(res, states, asked, rows: 1, InkSlot.fmix)
            unit(at(InkSlot.fmix), fin, weight: norm, eps: c.eps)
        }
    }

    private mutating func routed(_ ip: Int) {
        let L = p.model.layers[ip]
        let gguf = p.model.gguf
        let scaled = L.gateUpScale != nil
        dense(named(ip, "ffn_gate_inp"), s(InkSlot.fin, n), InkSlot.route)
        let bias = gguf.maybe("blk.\(ip).exp_probs_b.bias")
        var bound = [s(InkSlot.route, c.nExpert), none, none, none,
                     s(InkSlot.ids, c.nExpertUsed),
                     s(InkSlot.wts, 3 * c.nExpertUsed)]
        if let bias { bound[1] = file(bias) }
        if scaled {
            bound[2] = file(gguf.known("blk.\(ip).ffn_gate_up_exps.scale"))
            bound[3] = file(gguf.known("blk.\(ip).ffn_down_exps.scale"))
        }
        emit(.inkTop, bound,
             [.k(c.nExpert), .k(c.nExpertUsed), .k(bias == nil ? 0 : 1),
              .k(scaled ? 1 : 0)], .k(c.nExpert), rows)
    }

    private mutating func product(_ bound: [Operand], _ a: [Val],
                                  _ outputs: Int) {
        emit(one ? .inkRowLanes : .inkRows, bound, a, .k(outputs),
             .k(c.nExpertUsed), rows)
    }

    private mutating func experts(_ L: InklingModel.Layer) {
        let used = c.nExpertUsed, ff = c.nFFExp
        let up = w.window(L.gateUp), dn = w.window(L.down)
        let ids = s(InkSlot.ids, used)
        let both = s(InkSlot.both, used * 2 * ff)
        let act = s(InkSlot.act, used * ff)
        product([up.bound, s(InkSlot.fin, n), both, ids],
                [up.at, .k(n), .k(2 * ff), .k(0), .k(used), .k(n)], 2 * ff)
        emit(.inkSitu, [both, s(InkSlot.wts, 3 * used), act,
                        s(InkSlot.order, used)], situ(sorted: false),
             .k(ff), .k(used), rows)
        product([dn.bound, act, s(InkSlot.down, used * n), ids],
                [dn.at, .k(ff), .k(n), .k(ff), .k(used), .k(used * ff)], n)
    }

    private func situ(sorted: Bool) -> [Val] {
        [.k(c.nFFExp), .k(c.nExpertUsed), .k(sorted ? 1 : 0),
         .f(c.situBeta), .f(c.situLinear)]
    }

    private mutating func activate(sorted: Bool, tokens: Val) {
        let used = c.nExpertUsed, ff = c.nFFExp
        emit(.inkSitu,
             [d(InkSlot.both), d(InkSlot.wts), d(InkSlot.act),
              d(InkSlot.order)], situ(sorted: sorted), .k(ff), .k(used),
             tokens)
    }

    private mutating func held(_ t: GGUFTensor, _ weights: Operand,
                               x: Operand, out: Operand) {
        g.dense(t.type, weights: weights, x: x, out: out,
                width: .k(t.dims[0]), rows: .k(t.dims[1]), n: .k(1))
    }

    private mutating func copied(_ t: GGUFTensor, into: Int, x: Int,
                                 step: Int, out: Int) {
        let used = c.nExpertUsed
        let bytes = InklingMetal.bytes(t)
        precondition(bytes % 4 == 0, "\(t.name): \(bytes) B an expert")
        let at = w.window(t)
        emit(.inkChosen,
             [at.bound, s(InkSlot.ids, used), part(into, bytes: used * bytes)],
             [at.at, .k(bytes / 4)], .k(bytes / 4), .k(used))
        g.open()
        for i in 0 ..< used {
            held(t, part(into, at: i * bytes, bytes: bytes),
                 x: far(x, .k(i * step * 4)),
                 out: far(out, .k(i * t.dims[1] * 4)))
        }
        g.shut()
    }

    private mutating func chosen(_ L: InklingModel.Layer) {
        copied(L.gateUp, into: InkSlot.chosen, x: InkSlot.fin, step: 0,
               out: InkSlot.both)
        activate(sorted: false, tokens: rows)
        copied(L.down, into: InkSlot.chosen + 1, x: InkSlot.act,
               step: c.nFFExp, out: InkSlot.down)
    }

    private mutating func each(_ t: GGUFTensor, x: Int, token: Int,
                               pair: Int, out: Int) {
        let used = c.nExpertUsed
        let at = w.window(t)
        for i in 0 ..< InklingMetal.grouping * used {
            g.when = InkVar.has(c) + i / used
            held(t, far(at.bound.slot,
                        Val(b: at.at.b, a: InklingMetal.bytes(t),
                            v: InkVar.ids(c) + i)),
                 x: far(x, .k((i / used * token + i * pair) * 4)),
                 out: far(out, .k(i * t.dims[1] * 4)))
        }
        g.when = -1
    }

    private mutating func paired(_ L: InklingModel.Layer) {
        each(L.gateUp, x: InkSlot.fin, token: n, pair: 0, out: InkSlot.both)
        activate(sorted: false, tokens: rows)
        each(L.down, x: InkSlot.act, token: 0, pair: c.nFFExp,
             out: InkSlot.down)
    }

    private mutating func spread(_ t: GGUFTensor, x: Int, out: Int) {
        let thin = regime & InkRegime.broad == 0 && t.type == .nvfp4
        g.open()
        Emit.spread(&g, &w, (0 ..< c.nExpert).map { e in
            InklingModel.expert(t, e)
        }, x: x, out: out, starts: InkVar.starts(c), exact: sharp,
           thin: thin ? InklingMetal.narrowMost : 0)
        g.shut()
    }

    private mutating func grouped(_ L: InklingModel.Layer) {
        let used = c.nExpertUsed
        emit(.inkGather,
             [d(InkSlot.fin), d(InkSlot.order), d(InkSlot.gathered)],
             [.k(n), .k(used)], .k(n), rows.times(used))
        spread(L.gateUp, x: InkSlot.gathered, out: InkSlot.both)
        activate(sorted: true, tokens: rows)
        spread(L.down, x: InkSlot.act, out: InkSlot.down)
    }

    private mutating func summed(_ step: InkStep) {
        let used = c.nExpertUsed
        emit(.inkSum,
             [s(InkSlot.down, used * n), s(InkSlot.wts, 3 * used),
              s(InkSlot.fsum, n), s(InkSlot.place, used)],
             [.k(n), .k(used), .k(wide ? 1 : 0), .f(c.expertScale),
              .f(InklingEngine.weightEps)], .k(n), rows)
        convolve(InkSlot.fsum, named(step.layer, "ffn_post_conv"), nil,
                 slot: step.slot, stream: 3, InkSlot.fconv, width: n)
    }

    private mutating func entered(_ ip: Int, _ blocks: [Int], looped: Bool)
        -> Int {
        let full = c.full[ip]
        let states = blocks + [InklingMetal.scratch]
        let query = p.model.gguf.maybe("blk.\(ip).attn_res_query.weight")
        let queries = query == nil ? 0 : (full ? 3 : 1)
        let distinct = looped || full ? 3 : 1
        let names = full ? ["attn_q_inp_norm", "attn_k_inp_norm",
                            "attn_v_inp_norm"]
                         : ["attn_norm", "attn_norm", "attn_norm"]
        var norms: [Operand] = []
        for j in 0 ..< distinct { norms.append(file(named(ip, names[j]))) }
        let x = at(InkSlot.x)
        if let query, !looped, one {
            blend(x, states, file(query), rows: queries, InkSlot.inputs,
                  weights: norms)
        } else {
            if let query {
                mixed(x, states, file(query), rows: queries, InkSlot.mixed)
            } else {
                unit(x, at(InkSlot.units, InklingMetal.scratch),
                     eps: InklingEngine.mixEps)
            }
            var sources = (0 ..< distinct).map { j in
                query == nil ? x : at(InkSlot.mixed, queries == 3 ? j : 0)
            }
            if looped {
                control((0 ..< distinct).map { j in
                    InkJob(cur: sources[j], kind: j,
                           out: at(InkSlot.steered, j))
                }, layer: ip)
                sources = (0 ..< distinct).map { j in
                    at(InkSlot.steered, j)
                }
            }
            g.open()
            for j in 0 ..< distinct {
                unit(sources[j], at(InkSlot.inputs, j), weight: norms[j],
                     eps: c.eps)
            }
            g.shut()
        }
        return distinct
    }

    private mutating func joined(_ ip: Int, _ blocks: inout [Int]) {
        let scratch = InklingMetal.scratch
        if ip % c.block == 0 {
            g.open()
            copy(at(InkSlot.units, scratch), at(InkSlot.units, blocks.count))
            copy(at(InkSlot.attnOut), at(InkSlot.res))
            g.shut()
            blocks.append(blocks.count)
        } else {
            emit(.inkAdd,
                 [at(InkSlot.x), at(InkSlot.attnOut), at(InkSlot.res)],
                 [all], all)
        }
    }

    private mutating func layer(_ first: Int, _ step: InkStep,
                                _ blocks: inout [Int]) {
        let ip = step.layer, slot = step.slot
        let distinct = entered(ip, blocks, looped: step.pass > 0)
        projected(step, distinct: distinct)
        stored(step)
        g.mark(first + InkMark.scores)
        if wide {
            chunked(step)
        } else {
            scored(step, reach: .of(c.full[ip] ? InkVar.reach : InkVar.near),
                   from: .k(0), tokens: rows)
        }
        g.mark(first + InkMark.output)
        gemm(named(ip, "attn_output"),
             s(InkSlot.attn, c.nHead * c.headDim), InkSlot.proj)
        convolve(InkSlot.proj, named(ip, "attn_post_conv"), nil, slot: slot,
                 stream: 2, InkSlot.attnOut, width: n)
        g.mark(first + InkMark.residual)
        joined(ip, &blocks)
        g.mark(first + InkMark.feed)
        fed(ip, blocks, looped: step.pass > 0)
        routed(ip)
        let L = p.model.layers[ip]
        let used = c.nExpertUsed
        if wide {
            g.wait()
            g.sort(keys: d(InkSlot.ids), order: d(InkSlot.order),
                   place: d(InkSlot.place), pairs: rows.times(used),
                   most: c.nExpert, into: InkVar.starts(c))
            grouped(L)
        } else if InkBuilder.packed(L) {
            experts(L)
        } else if one {
            chosen(L)
        } else {
            g.wait()
            g.load(d(InkSlot.ids), count: rows.times(used),
                   into: InkVar.ids(c))
            paired(L)
        }
        g.mark(first + InkMark.sum)
        summed(step)
        g.mark(first + InkMark.last)
        emit(.inkAdd, [at(InkSlot.res), at(InkSlot.fconv), at(InkSlot.x)],
             [all], all)
        if let taps = p.taps, let t = p.sources.firstIndex(of: slot) {
            copy(at(InkSlot.x), Operand(slot: w.slot(taps), off: .k(t * cell),
                                        len: all.times(4)))
        }
    }

    private mutating func banked(_ blocks: [Int]) {
        copy(at(InkSlot.units, blocks.count - 1),
             at(InkSlot.units, InklingMetal.bankBlock))
        unit(at(InkSlot.x), at(InkSlot.units, InklingMetal.bankOut),
             eps: InklingEngine.mixEps)
        copy(at(InkSlot.prelude), at(InkSlot.x))
    }

    private mutating func pass() {
        let steps = InkBuilder.steps(c)
        copy(at(InkSlot.staged), at(InkSlot.x))
        var blocks: [Int] = []
        var kept: [Int] = []
        for (i, step) in steps.enumerated() {
            g.mark(InkMark.each * i)
            if i == c.loopStart {
                copy(at(InkSlot.x), at(InkSlot.prelude))
                kept = blocks
            }
            if step.pass > 0 {
                if step.layer == c.loopStart {
                    banked(blocks)
                    blocks = kept
                }
                mix([InklingMetal.bankBlock, InklingMetal.bankOut],
                    file(named(step.layer, "loop_msg_query")), count: 4,
                    InkSlot.messages)
            }
            layer(InkMark.each * i, step, &blocks)
        }
        g.mark(InkMark.each * steps.count)
        let states = blocks + [InklingMetal.scratch]
        let last = file(p.model.gguf.known("output_res_query.weight"))
        let norm = file(p.model.gguf.known("output_norm.weight"))
        if one {
            blend(at(InkSlot.x), states, last, rows: 1, InkSlot.hidden,
                  weights: [norm])
        } else {
            mixed(at(InkSlot.x), states, last, rows: 1, InkSlot.fmix)
            unit(at(InkSlot.fmix), at(InkSlot.hidden), weight: norm,
                 eps: c.eps)
        }
        if let taps = p.taps {
            copy(at(InkSlot.hidden),
                 Operand(slot: w.slot(taps),
                         off: .k((p.sources.count - 1) * cell),
                         len: all.times(4)))
        }
        head(InkMark.each * steps.count)
    }

    private mutating func head(_ last: Int) {
        let output = w.weight(p.model.output)
        let wide = c.nVocabPadded
        let logits = part(InkSlot.logits, bytes: wide * 4)
        g.mark(last + InkEnd.head)
        g.gemm(output,
               x: Operand(slot: InkSlot.hidden,
                          off: Val(a: n * 4, v: InkVar.row), len: .k(n * 4)),
               out: logits, n: .k(1))
        Emit.softcap(&g, logits, count: .k(c.nVocab), cap: c.softcap)
        g.mark(last + InkEnd.heads)
        if let heads = p.heads, regime & InkRegime.all != 0 {
            let out = w.whole(heads)
            g.gemm(output, x: s(InkSlot.hidden, n), out: out, n: rows,
                   exact: regime & InkRegime.fine != 0)
            Emit.softcap(&g, out, count: rows.times(wide), cap: c.softcap)
        }
        g.mark(last + InkEnd.end)
    }
}
