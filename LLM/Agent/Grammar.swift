package enum GrammarOp: Equatable, Sendable {
    case char
    case range
    case any
    case not
    case split
    case jmp
    case match
}

// `next` < 0 means "fall through to the following instruction"; `alt` is the
// SPLIT secondary successor.
package struct GrammarInst: Sendable {
    let op: GrammarOp
    let a: UInt8
    let b: UInt8
    let next: Int
    let alt: Int
}

package final class Grammar {
    package static let structuralMaxLive = 16

    private let prog: [GrammarInst]
    private var active: [Int]
    private var seen: [Int]
    private var gen: Int

    package init(_ program: [GrammarInst]) {
        prog = program
        seen = [Int](repeating: 0, count: max(program.count, 1))
        gen = 0
        active = []
        active = closure([0])
    }

    private func resolveNext(_ idx: Int) -> Int {
        prog[idx].next < 0 ? idx + 1 : prog[idx].next
    }

    private func isConsumer(_ op: GrammarOp) -> Bool {
        op == .char || op == .range || op == .any || op == .not
    }

    private func markPush(_ idx: Int, _ g: Int, _ stack: inout [Int]) {
        if idx >= 0 && idx < prog.count && seen[idx] != g {
            seen[idx] = g
            stack.append(idx)
        }
    }

    private func closure(_ seeds: [Int]) -> [Int] {
        if gen == Int.max {
            for i in 0..<seen.count { seen[i] = 0 }
            gen = 0
        }
        gen += 1
        let g = gen
        var stack: [Int] = []
        for idx in seeds { markPush(idx, g, &stack) }
        var out: [Int] = []
        while !stack.isEmpty {
            let idx = stack.removeLast()
            let inst = prog[idx]
            if inst.op == .split {
                markPush(resolveNext(idx), g, &stack)
                markPush(inst.alt, g, &stack)
            } else if inst.op == .jmp {
                markPush(resolveNext(idx), g, &stack)
            } else if isConsumer(inst.op) || inst.op == .match {
                out.append(idx)
            }
        }
        return out
    }

    private func matchByte(_ inst: GrammarInst, _ c: UInt8) -> Bool {
        switch inst.op {
        case .char: return c == inst.a
        case .range: return c >= inst.a && c <= inst.b
        case .any: return c != 0
        case .not: return c != inst.a
        default: return false
        }
    }

    // MATCH is absorbing: once the grammar is satisfied the remaining token
    // bytes stay unconstrained and the masking state stack stays complete.
    private func step(_ cur: [Int], _ c: UInt8) -> [Int] {
        var seeds: [Int] = []
        var matchIdx = -1
        for idx in cur {
            let inst = prog[idx]
            if inst.op == .match {
                matchIdx = idx
            } else if isConsumer(inst.op) && matchByte(inst, c) {
                seeds.append(resolveNext(idx))
            }
        }
        var out = closure(seeds)
        if matchIdx >= 0 && !out.contains(matchIdx) {
            out.append(matchIdx)
        }
        return out
    }

    private func simulate(_ s: [UInt8], commit: Bool) -> Bool {
        var cur = active
        var i = 0
        while i < s.count && !cur.isEmpty {
            cur = step(cur, s[i])
            i += 1
        }
        if commit { active = cur }
        return !s.isEmpty && i == s.count && !cur.isEmpty
    }

    package func accepts(_ s: [UInt8]) -> Bool {
        simulate(s, commit: false)
    }

    package func advance(_ s: [UInt8]) {
        _ = simulate(s, commit: true)
    }

    package var canStop: Bool {
        active.contains(where: { idx in prog[idx].op == .match })
    }

    package var dead: Bool {
        active.isEmpty
    }

    package var permissive: Bool {
        let probes: [UInt8] = [0x61, 0x42, 0x37, 0x7A, 0x51, 0x6D, 0x2E]
        return probes.allSatisfy { probe in
            simulate([probe], commit: false)
        }
    }

    private func commonPrefix(_ a: [UInt8], _ b: [UInt8]) -> Int {
        var i = 0
        while i < a.count && i < b.count && a[i] == b[i] { i += 1 }
        return i
    }

    private func maskBucket(_ vocab: GrammarVocab, _ lo: Int, _ hi: Int,
                            _ st: inout [[Int]],
                            _ logits: inout [Float]) {
        var prev: [UInt8] = []
        var valid = 0
        var k = lo
        while k < hi {
            let s = vocab.strs[k]
            let lcp = commonPrefix(prev, s)
            var d = min(lcp, valid)
            while d < s.count && !st[d].isEmpty {
                st[d + 1] = step(st[d], s[d])
                d += 1
            }
            let legal = d == s.count && !st[d].isEmpty
            if !legal { logits[vocab.ids[k]] = -Float.infinity }
            valid = d
            prev = s
            k += 1
        }
    }

    package func maskLogits(_ vocab: GrammarVocab,
                           _ logits: inout [Float],
                           structuralOnly: Bool = false) {
        let seed = active
        var live = [Bool](repeating: false, count: 256)
        var liveCount = 0
        var b = 0
        while b < 256 {
            let ok = !step(seed, UInt8(b)).isEmpty
            live[b] = ok
            if ok { liveCount += 1 }
            b += 1
        }
        if structuralOnly && liveCount > Grammar.structuralMaxLive { return }
        var st = [[Int]](repeating: [], count: vocab.maxLen + 1)
        st[0] = seed
        var c = 0
        while c < 256 {
            let lo = vocab.bucket[c]
            let hi = vocab.bucket[c + 1]
            // Byte 0 is the empty-token bucket: it stays on the walk so a
            // zero-length token, which leaves the state unchanged, is allowed.
            let deadRun = c != 0 && !live[c]
            if lo < hi && deadRun {
                var k = lo
                while k < hi {
                    logits[vocab.ids[k]] = -Float.infinity
                    k += 1
                }
            } else if lo < hi {
                maskBucket(vocab, lo, hi, &st, &logits)
            }
            c += 1
        }
    }

    package static func toolCall() -> Grammar {
        let b = GrammarBuilder()
        b.buildToolCall()
        return Grammar(b.program)
    }
}

package final class GrammarBuilder {
    private var inst: [GrammarInst] = []

    package init() {}

    package var program: [GrammarInst] { inst }

    @discardableResult
    package func emit(_ op: GrammarOp, _ a: UInt8, _ b: UInt8,
                     _ next: Int, _ alt: Int) -> Int {
        let i = inst.count
        inst.append(GrammarInst(op: op, a: a, b: b, next: next, alt: alt))
        return i
    }

    // Patch a previously-emitted instruction's next / alt; -1 leaves a field
    // unchanged (so a -1 "fall through" successor is never overwritten).
    package func patch(_ idx: Int, _ next: Int, _ alt: Int) {
        if idx >= 0 && idx < inst.count {
            let cur = inst[idx]
            inst[idx] = GrammarInst(
                op: cur.op, a: cur.a, b: cur.b,
                next: next >= 0 ? next : cur.next,
                alt: alt >= 0 ? alt : cur.alt)
        }
    }

    @discardableResult
    package func lit(_ s: String) -> Int {
        let first = inst.count
        for byte in Array(s.utf8) { emit(.char, byte, 0, -1, -1) }
        return first
    }

    @discardableResult
    package func match() -> Int {
        emit(.match, 0, 0, -1, -1)
    }

    @discardableResult
    package func untilChar(_ c: UInt8) -> Int {
        let i = inst.count
        emit(.split, 0, 0, i + 1, i + 2)
        emit(.not, c, 0, i, -1)
        return i
    }

    @discardableResult
    package func wsStar() -> Int {
        let loop = emit(.split, 0, 0, -1, 0)
        let a1 = emit(.split, 0, 0, -1, 0)
        emit(.char, 0x20, 0, loop, -1)
        let a2 = emit(.split, 0, 0, -1, 0)
        emit(.char, 0x09, 0, loop, -1)
        let a3 = emit(.split, 0, 0, -1, 0)
        emit(.char, 0x0A, 0, loop, -1)
        emit(.char, 0x0D, 0, loop, -1)
        let after = inst.count
        patch(loop, -1, after)
        patch(a1, -1, a1 + 2)
        patch(a2, -1, a2 + 2)
        patch(a3, -1, a3 + 2)
        return loop
    }

    // A '<' is legal inside a value unless it starts '</', so code like a < b
    // survives while the first '</' still ends the value.
    @discardableResult
    package func value() -> Int {
        let i0 = emit(.split, 0, 0, -1, -1)
        let i1 = emit(.split, 0, 0, -1, -1)
        let i2 = emit(.not, 0x3C, 0, i0, -1)
        let i3 = emit(.char, 0x3C, 0, -1, -1)
        let i4 = emit(.not, 0x2F, 0, i0, -1)
        let exit = inst.count
        patch(i0, i1, exit)
        patch(i1, i2, i3)
        patch(i3, i4, -1)
        return i0
    }

    @discardableResult
    package func buildToolCall() -> Int {
        inst.removeAll(keepingCapacity: true)
        lit("<tool_call>")
        wsStar()
        lit("<function=")
        untilChar(0x3E)
        lit(">")
        let loop = wsStar()
        let sp = emit(.split, 0, 0, -1, 0)
        emitFreeParam(loop)
        let endb = inst.count
        patch(sp, -1, endb)
        lit("</function>")
        wsStar()
        lit("</tool_call>")
        return match()
    }

    private func emitFreeParam(_ loop: Int) {
        lit("<parameter=")
        untilChar(0x3E)
        lit(">")
        value()
        lit("</parameter>")
        emit(.jmp, 0, 0, loop, -1)
    }
}

public final class GrammarVocab: Sendable {
    let strs: [[UInt8]]
    let ids: [Int]
    let maxLen: Int
    let bucket: [Int]

    package init(_ tokens: [[UInt8]]) {
        var pairs = tokens.enumerated().map { pair in
            (bytes: pair.element, id: pair.offset)
        }
        pairs.sort { lhs, rhs in
            lhs.bytes.lexicographicallyPrecedes(rhs.bytes)
        }
        var s: [[UInt8]] = []
        var idArr: [Int] = []
        var maxL = 1
        for p in pairs {
            s.append(p.bytes)
            idArr.append(p.id)
            if p.bytes.count > maxL { maxL = p.bytes.count }
        }
        var bkt = [Int](repeating: 0, count: 257)
        for str in s {
            let fb = str.isEmpty ? 0 : Int(str[0])
            bkt[fb + 1] += 1
        }
        var c = 1
        while c <= 256 {
            bkt[c] += bkt[c - 1]
            c += 1
        }
        strs = s
        ids = idArr
        maxLen = maxL
        bucket = bkt
    }
}
