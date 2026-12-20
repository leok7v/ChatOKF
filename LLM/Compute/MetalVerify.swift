import Foundation
import Metal

struct Reach {
    let slot: Int
    let lo: Int
    let hi: Int
    let touch: Touch

    func meets(_ other: Reach) -> Bool {
        slot == other.slot && lo < other.hi && other.lo < hi
            && (touch != .read || other.touch != .read)
    }
}

enum Verify {

    static func pool(_ index: Int) -> Int { -1 - index }

    static func name(_ g: Graph, _ op: Op) -> String {
        op.kind == .kernel ? Kernels.rows[op.kernel].name : "\(op.kind)"
    }

    private static func span(_ bound: Operand, _ touch: Touch,
                             _ vars: [Int], bytes: Int? = nil) -> Reach {
        let lo = bound.off.at(vars)
        return Reach(slot: bound.slot, lo: lo,
                     hi: lo + (bytes ?? bound.len.at(vars)), touch: touch)
    }

    static func reaches(_ g: Graph, _ op: Op, _ fr: GraphFrame) -> [Reach] {
        let v = fr.vars
        let at = { (j: Int) in g.operands[op.first + j] }
        var out: [Reach] = []
        let runs = op.when < 0 || v[op.when] != 0
        switch runs ? op.kind : .mark {
        case .kernel:
            let row = Kernels.rows[op.kernel]
            for j in 0 ..< op.count {
                out.append(span(at(j), row.binds[j].touch, v))
            }
        case .gemm:
            let t = fr.tensors[op.ref]
            let n = op.grid.at(v)
            out = [span(at(0), .read, v, bytes: n * t.dims[0] * 4),
                   span(at(1), .write, v, bytes: n * t.dims[1] * 4)]
        case .dense:
            let t = Runner.shaped(op, v, fr.bufs[at(0).slot])
            let n = op.grid.at(v)
            out = [span(at(0), .read, v, bytes: t.byteCount),
                   span(at(1), .read, v, bytes: n * t.dims[0] * 4),
                   span(at(2), .write, v, bytes: n * t.dims[1] * 4)]
        case .rows:
            let t = fr.tensors[op.ref]
            let n = op.grid.at(v)
            out = [span(at(0), .read, v, bytes: n * t.dims[0] * 4),
                   span(at(1), .write, v, bytes: n * t.dims[1] * 4)]
        case .embed:
            out = [span(at(0), .read, v), span(at(1), .write, v)]
        case .dequant:
            out = [span(at(0), .write, v)]
        case .gemvAt:
            out = [span(at(0), .read, v), span(at(1), .write, v),
                   span(at(2), .read, v)]
        case .gemmId:
            out = [span(at(0), .read, v), span(at(1), .write, v),
                   span(at(2), .read, v), span(at(3), .read, v)]
        case .linear:
            let t = fr.tensors[op.ref], srq = fr.srqs[op.ref]
            let n = op.grid.at(v)
            let fused = n == 1 && t.type == .q4_0
            out = [span(at(0), .read, v, bytes: n * t.dims[0] * 4),
                   span(at(1), .write, v, bytes: n * t.dims[1] * 4)]
            if srq.input.active && !fused {
                out.append(span(at(2), .both, v, bytes: n * t.dims[0] * 4))
            }
        case .append:
            out = [span(at(0), .read, v), span(at(1), .read, v),
                   Reach(slot: pool(op.ref), lo: 0, hi: .max, touch: .write)]
        case .attend:
            out = [span(at(0), .read, v), span(at(1), .read, v),
                   span(at(2), .write, v),
                   Reach(slot: pool(op.ref), lo: 0, hi: .max, touch: .read)]
            for j in 3 ..< op.count { out.append(span(at(j), .read, v)) }
        case .outer:
            out = [span(at(0), .both, v), span(at(1), .read, v)]
        case .sort:
            let bytes = op.grid.at(v) * 4
            out = [span(at(0), .read, v, bytes: bytes),
                   span(at(1), .write, v, bytes: bytes),
                   span(at(2), .write, v, bytes: bytes)]
            if op.count == 5 {
                out += [span(at(3), .read, v, bytes: bytes),
                        span(at(4), .write, v, bytes: bytes)]
            }
        case .top:
            let rows = op.grid.at(v)
            out = [span(at(0), .read, v, bytes: rows * op.aux * 4),
                   span(at(1), .write, v, bytes: rows * op.lanes * 4),
                   span(at(2), .write, v, bytes: rows * op.lanes * 4)]
        case .load:
            out = [span(at(0), .read, v, bytes: op.grid.at(v) * 4)]
        case .gather:
            out = [span(at(0), .read, v, bytes: 4),
                   span(at(1), .write, v, bytes: op.aux * 4)]
        case .copy:
            let bytes = op.grid.at(v)
            out = [span(at(0), .read, v, bytes: bytes),
                   span(at(1), .write, v, bytes: bytes)]
        case .reside:
            out = [Reach(slot: pool(op.ref), lo: 0, hi: .max, touch: .both)]
        case .mark, .wait: break
        }
        return out
    }

    private static func unread(_ kind: OpKind) -> [Int] {
        var out: [Int] = []
        switch kind {
        case .linear, .top: out = [0, 1, 2]
        case .sort: out = [0, 1, 2, 3, 4]
        case .rows, .append, .outer: out = [0, 1]
        case .embed: out = [1]
        case .attend: out = [0, 1, 2, 3, 4, 5]
        case .gemmId: out = [0, 1, 2, 3]
        case .load: out = [0]
        case .kernel, .gemm, .dense, .gather, .dequant, .gemvAt, .mark,
             .wait, .copy, .reside: break
        }
        return out
    }

    private static func dropped(_ g: Graph, _ op: Op, _ vars: [Int]) -> [Int] {
        unread(op.kind).filter { j in
            j < op.count && g.operands[op.first + j].off.at(vars) != 0
        }
    }

    static func faults(_ g: Graph, _ fr: GraphFrame) -> [String] {
        var out: [String] = []
        var members: [Int: [Int]] = [:]
        for (i, op) in g.ops.enumerated() {
            for r in reaches(g, op, fr)
            where r.slot >= 0 && (r.lo < 0 || r.hi > fr.bufs[r.slot].length) {
                out.append("op \(i) \(name(g, op)): bytes \(r.lo) to "
                    + "\(r.hi) of slot \(r.slot), which holds "
                    + "\(fr.bufs[r.slot].length)")
            }
            for j in dropped(g, op, fr.vars) {
                out.append("op \(i) \(name(g, op)): the executor reads "
                    + "operand \(j) at byte 0 and not at its offset")
            }
            if [.gemm, .linear, .rows, .gemvAt, .gemmId, .embed,
                .dequant].contains(op.kind) {
                let t = fr.tensors[op.ref], ref = fr.refs[op.ref]
                if Int(ref.local) + t.byteCount > ref.buf.length {
                    out.append("op \(i): \(t.name) ends past its window")
                }
            }
            if op.kind == .attend && op.group != 0 {
                out.append("op \(i): an attention inside group \(op.group), "
                    + "and the executor closes no group before it")
            }
            if op.group != 0 { members[op.group, default: []].append(i) }
        }
        for (group, ops) in members where g.forced[group] == nil {
            out += clashes(g, ops, fr).map { text in
                "group \(group): " + text
            }
        }
        return out
    }

    static func clean(_ g: Graph, _ fr: GraphFrame, _ owner: String) {
        let found = faults(g, fr)
        for line in found { Diag.shared.report("[graph] " + line) }
        precondition(found.isEmpty,
                     "the graph of \(owner) has \(found.count) faults")
    }

    private static func clashes(_ g: Graph, _ ops: [Int],
                                _ fr: GraphFrame) -> [String] {
        var out: [String] = []
        let all = ops.map { i in reaches(g, g.ops[i], fr) }
        for a in 0 ..< ops.count {
            for b in (a + 1) ..< ops.count {
                let met = all[a].contains { r in
                    all[b].contains { other in r.meets(other) }
                }
                if met {
                    out.append("op \(ops[a]) \(name(g, g.ops[ops[a]])) and "
                        + "op \(ops[b]) \(name(g, g.ops[ops[b]])) touch "
                        + "the same bytes")
                }
            }
        }
        return out
    }

    static func spare(_ g: Graph, _ fr: GraphFrame) -> [String] {
        var out: [String] = []
        var i = 0
        while i + 1 < g.ops.count {
            let a = g.ops[i], b = g.ops[i + 1]
            let apart = a.group == 0 || a.group != b.group
            if apart && a.kind != .mark && b.kind != .mark
                && clashes(g, [i, i + 1], fr).isEmpty {
                out.append("op \(i) \(name(g, a)) and op \(i + 1) "
                    + "\(name(g, b))")
            }
            i += 1
        }
        return out
    }
}
