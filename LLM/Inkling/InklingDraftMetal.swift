import Foundation
import Metal

final class InklingDraftMetal {

    let cfg: InklingDraftConfig
    let sources: [Int]
    let most: Int
    let taps: MTLBuffer
    private unowned let trunk: InklingMetal
    private let gguf: GGUF
    private let weights: MetalContext
    private let embedNorm: [Float]
    private let graphs: [Graph]
    private let wires: Wires
    private var proven = [false, false]
    private(set) var laid = 0
    private var markAt = -1
    private var reached = 0
    private var whole = 0
    private var rings: [Int]
    private var keys: [MTLBuffer]
    private var values: [MTLBuffer]
    private let fused: MTLBuffer
    private let fresh: MTLBuffer
    private let late: MTLBuffer
    private var parts: MTLBuffer
    private let slack: Int
    static let chunks = 64
    static let slack = 8192
    static let start = 4096
    private let mark: MTLBuffer
    private let x: MTLBuffer
    private let h: MTLBuffer
    private let q: MTLBuffer
    private let k: MTLBuffer
    private let v: MTLBuffer
    private let mixed: MTLBuffer
    private let res: MTLBuffer
    private let gate: MTLBuffer
    private let up: MTLBuffer
    private let act: MTLBuffer
    private let down: MTLBuffer
    private var scores: MTLBuffer
    private let base: MTLBuffer
    private let state: MTLBuffer
    private let joined: MTLBuffer
    private let raw: MTLBuffer
    private let latent: MTLBuffer
    private let bias: MTLBuffer
    private let logits: MTLBuffer
    private let tokens: MTLBuffer
    private let sure: MTLBuffer
    private let masks: [Float]
    var kept: MTLBuffer?
    var floor: Float = 0

    init(path: String, trunk: InklingMetal, drafts: Int,
         slack: Int = InklingDraftMetal.slack) throws {
        let g = try GGUF(path: path)
        let c = try InklingDraft.config(g, trunk.model)
        let lead = InklingDraft.lead(g) ?? ""
        try InklingDraftMetal.fits(g, c, lead: lead, drafts: drafts,
                                   width: trunk.model.output.dims[0])
        gguf = g
        cfg = c
        self.trunk = trunk
        self.slack = slack
        most = drafts
        let held = try MetalContext(g, tensor: false)
        weights = held
        sources = c.targets.map { target in
            InklingDraftGate.source(trunk.cfg, target)
        }
        let own = g.maybe(lead + "token_embd_norm.weight")
        embedNorm = own.map { t in InklingModel.floats(t) }
            ?? trunk.model.embedNorm
        masks = InklingModel.floats(try g.tensor(lead + "mask_embd.weight"))
        let wide = trunk.model.output.dims[1]
        let ctx = trunk.ctx
        try ctx.prewarm(KernelFamily.inkling, with: g)
        let n = c.nEmbd
        let rows = drafts + 1
        let b = trunk.batch
        let ff = try g.tensor(lead + "blk.0.ffn_gate.weight").dims[1]
        taps = ctx.makeF32(c.targets.count * b * n)
        let room = trunk.capacity
        let sizes = c.local.map { windowed in
            min(room, windowed
                ? c.reach + max(slack, 2 * b)
                : max(InklingDraftMetal.start, 2 * b))
        }
        rings = sizes
        keys = sizes.map { size in ctx.makeF32(size * c.kvDim / 2) }
        values = sizes.map { size in ctx.makeF32(size * c.kvDim / 2) }
        fused = ctx.makeF32(b * n)
        fresh = ctx.makeF32(b * c.kvDim)
        late = ctx.makeF32(b * c.kvDim)
        parts = ctx.makeF32((InklingDraftMetal.chunks + 1) * c.nHeadKV * 24
                                * c.headDim)
        mark = ctx.makeF32(n)
        x = ctx.makeF32(rows * n)
        h = ctx.makeF32(rows * n)
        q = ctx.makeF32(rows * c.nHead * c.headDim)
        k = ctx.makeF32(rows * c.kvDim)
        v = ctx.makeF32(rows * c.kvDim)
        mixed = ctx.makeF32(rows * c.nHead * c.headDim)
        res = ctx.makeF32(rows * n)
        gate = ctx.makeF32(rows * ff)
        up = ctx.makeF32(rows * ff)
        act = ctx.makeF32(rows * ff)
        down = ctx.makeF32(rows * n)
        scores = ctx.makeF32(rows * c.nHead * (c.reach + rows))
        base = ctx.makeF32(drafts * wide)
        state = ctx.makeF32(c.rank)
        joined = ctx.makeF32(2 * c.rank + 2 * n)
        raw = ctx.makeF32(3 * c.rank)
        latent = ctx.makeF32(c.rank)
        bias = ctx.makeF32(wide)
        logits = ctx.makeF32(wide)
        tokens = ctx.makeU32(c.block + 1)
        sure = ctx.makeF32(c.block + 1)
        let mixes = try (0..<c.nLayer).map { i in
            InklingModel.floats(
                try g.tensor(lead + "blk.\(i).ctx_mix.weight"))
        }
        var wired = Wires(ctx: ctx, scratch: InkDraftSlot.count(c))
        let made = InkDraftParts(
            cfg: c, gguf: g, lead: lead, weights: held,
            output: trunk.model.output, mixes: mixes,
            markMix: InklingModel.floats(
                try g.tensor(lead + "markov_ctx_mix.weight")),
            batch: b, most: drafts, chunks: InklingDraftMetal.chunks)
        graphs = try [false, true].map { block in
            try InkDraftBuilder.build(made, drafts: block, &wired)
        }
        wires = wired
    }

    static let context = 0
    static let block = 1

    var shares: [Float] { Array(sure.f32(most + 1)) }

    static let layerTensors = [
        "ctx_mix", "ctx_norm", "attn_k_ctx", "attn_v_ctx", "attn_k_ctx_norm",
        "attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm",
        "attn_k_norm", "attn_output", "ffn_norm", "ffn_gate", "ffn_up",
        "ffn_down",
    ]

    static let headTensors = [
        "markov_ctx_mix.weight", "markov_ctx_norm.weight", "mask_embd.weight",
        "output_norm.weight", "markov_w1.weight", "markov_w2.weight",
        "markov_w2.bias", "joint_proj.weight", "joint_proj.bias",
    ]

    static func misfit(_ g: GGUF, _ c: InklingDraftConfig, lead: String,
                       drafts: Int, width: Int) -> String? {
        let names = headTensors + (0..<c.nLayer).flatMap { i in
            layerTensors.map { t in "blk.\(i).\(t).weight" }
        }
        let missing = names.first { name in g.maybe(lead + name) == nil }
        var out: String? = nil
        if c.targets.count != 4 {
            out = "the kernel mixes 4 taps, the head has \(c.targets.count)"
        } else if drafts < 1 || drafts >= c.block {
            out = "\(drafts) drafts from a block of \(c.block) rows"
        } else if c.headDim > 256 || c.block * (c.nHead / c.nHeadKV) > 24 {
            out = "the attention kernels of the head hold a key of 256 "
                + "values and 24 sums"
        } else if let missing {
            out = "the head has no tensor " + lead + missing
        } else if width != c.nEmbd {
            out = "the head does not fit the trunk"
        }
        return out
    }

    static func fits(_ g: GGUF, _ c: InklingDraftConfig, lead: String,
                     drafts: Int, width: Int) throws {
        if let why = misfit(g, c, lead: lead, drafts: drafts, width: width) {
            throw GGUFErr.parse(why)
        }
    }

    func ready(at position: Int) -> Bool {
        laid == position && position > 0 && markAt == position - 1
            && max(0, position - cfg.reach + 1) >= whole
    }

    private var oldest: Int {
        let c = cfg
        let wrapped = (0..<c.nLayer).filter { i in
            c.local[i] && rings[i] < trunk.capacity
        }.map { i in reached - rings[i] }
        return max(0, wrapped.max() ?? 0)
    }

    func truncate(to position: Int) {
        if position < laid {
            whole = min(position, max(whole, oldest))
            laid = position
            reached = position
            markAt = -1
        }
    }

    func markRow(at position: Int) -> [Float]? {
        laid == position && position > 0 && markAt == position - 1
            ? Array(mark.f32(cfg.nEmbd)) : nil
    }

    func remark(_ row: [Float], at position: Int) {
        if laid == position && position > 0 && row.count == cfg.nEmbd {
            row.withUnsafeBytes { src in
                mark.contents().copyMemory(from: src.baseAddress!,
                                           byteCount: src.count)
            }
            markAt = position - 1
        }
    }

    func remark(tap row: Int, at position: Int) {
        if laid == position && position > 0 && markAt != position - 1 {
            var fr = frame(rows: 1, at: position)
            fr.vars[InkDraftVar.tap] = row
            play(InklingDraftMetal.context, InkDraftMark.remark,
                 InkDraftMark.marked, &fr)
            markAt = position - 1
        }
    }

    private func frame(rows: Int, at position: Int) -> GraphFrame {
        let c = cfg
        var vars = [Int](repeating: 0, count: InkDraftVar.count(c))
        vars[GraphVar.rows] = rows
        vars[GraphVar.base] = position
        for i in 0..<c.nLayer { vars[InkDraftVar.rings + i] = rings[i] }
        var bufs = [taps, fused, fresh, late, parts, mark, x, h, q, k, v,
                    mixed, res, gate, up, act, down, scores, base, state,
                    joined, raw, latent, bias, logits, tokens, sure,
                    kept ?? logits]
        bufs += keys
        bufs += values
        bufs += wires.fixed
        return GraphFrame(
            bufs: bufs, tensors: wires.tensors, refs: wires.refs, pools: [],
            vars: vars, area: trunk.area, srqs: wires.srqs)
    }

    private func play(_ which: Int, _ from: Int, _ to: Int,
                      _ fr: inout GraphFrame) {
        let g = graphs[which]
        if !proven[which] {
            let found = Verify.faults(g, fr)
            for line in found { Diag.shared.report("[graph] " + line) }
            precondition(found.isEmpty, "the graph of the draft head of "
                         + "Inkling has \(found.count) faults")
            proven[which] = true
        }
        trunk.argue(g.ops.count)
        trunk.play(g, g.marks[from] ..< g.marks[to], &fr, tag: "head ")
    }

    private func grow(to need: Int) {
        let c = cfg
        let kv = c.kvDim
        for i in 0..<c.nLayer where !c.local[i] && need > rings[i] {
            trunk.flush()
            let old = rings[i]
            let size = min(trunk.capacity, max(2 * old, need))
            let k = trunk.ctx.makeF32(size * kv / 2)
            let v = trunk.ctx.makeF32(size * kv / 2)
            memcpy(k.contents(), keys[i].contents(), laid * kv * 2)
            for col in 0..<kv {
                memcpy(v.contents() + col * size * 2,
                       values[i].contents() + col * old * 2, laid * 2)
            }
            keys[i] = k
            values[i] = v
            rings[i] = size
        }
    }

    func commit(rows: Int, at position: Int) {
        truncate(to: position)
        if position == laid && position + rows <= trunk.capacity {
            grow(to: position + rows)
            var fr = frame(rows: rows, at: position)
            fr.vars[InkDraftVar.tap] = rows - 1
            play(InklingDraftMetal.context, InkDraftMark.commit,
                 InkDraftMark.marked, &fr)
            laid = position + rows
            reached = max(reached, laid)
            markAt = laid - 1
        }
    }

    private func seed(_ anchor: Int32, rows: Int) {
        let c = cfg
        let n = c.nEmbd
        var row = [Float](repeating: 0, count: n)
        GQ.dequantSpan(trunk.model.embed, row: Int(anchor), from: 0,
                       count: n, into: &row)
        let first = GK.rmsnorm(row, embedNorm, c.eps)
        let into = x.f32(rows * n)
        for i in 0..<n { into[i] = first[i] }
        for i in 0..<((rows - 1) * n) { into[n + i] = masks[i] }
        memset(state.contents(), 0, c.rank * 4)
        tokens.u32(1)[0] = UInt32(anchor)
    }

    private func reads(rows: Int) -> [Int] {
        let c = cfg
        var out = [Int](repeating: 0, count: 2 * InkDraftVar.each)
        for kind in 0 ..< 2 where c.local.contains(kind == 1) {
            let from = kind == 1 ? max(0, laid - c.reach + 1) : 0
            let seen = laid - from
            let total = seen + rows
            let bytes = rows * c.nHead * total * 4
            if scores.length < bytes {
                scores = trunk.ctx.makeF32(rows * c.nHead * total * 2)
            }
            let chunk = max(16, (total + InklingDraftMetal.chunks - 1)
                / InklingDraftMetal.chunks)
            let at = kind * InkDraftVar.each
            out[at + InkDraftVar.seen] = seen
            out[at + InkDraftVar.from] = from
            out[at + InkDraftVar.total] = total
            out[at + InkDraftVar.chunk] = chunk
            out[at + InkDraftVar.chunks] = (total + chunk - 1) / chunk
            out[at + InkDraftVar.bytes] = bytes
        }
        return out
    }

    static let stateTag = 0x494E_4B48

    private func start(_ i: Int, at position: Int) -> Int {
        cfg.local[i] ? max(0, position - cfg.reach + 1) : 0
    }

    private func runs(_ i: Int, from: Int, to: Int)
        -> [(at: Int, count: Int)] {
        let ring = rings[i]
        let first = from % ring
        let head = min(to - from, ring - first)
        return [(first, head), (0, to - from - head)].filter { r in
            r.count > 0
        }
    }

    var stateBytes: Int {
        let c = cfg
        let rows = (0..<c.nLayer).reduce(0) { sum, i in
            sum + laid - start(i, at: laid)
        }
        return rows * c.kvDim * 4 + c.nEmbd * 4
    }

    private func rows(_ i: Int, from: Int) -> Data {
        let kv = cfg.kvDim
        let parts = runs(i, from: from, to: laid)
        var out = Data()
        StateBytes.putInt(&out, (laid - from) * kv * 2)
        for part in parts {
            out.append((keys[i].contents() + part.at * kv * 2)
                .assumingMemoryBound(to: UInt8.self),
                       count: part.count * kv * 2)
        }
        StateBytes.putInt(&out, (laid - from) * kv * 2)
        for col in 0..<kv {
            for part in parts {
                out.append((values[i].contents()
                               + (col * rings[i] + part.at) * 2)
                    .assumingMemoryBound(to: UInt8.self),
                           count: part.count * 2)
            }
        }
        return out
    }

    func write(_ dir: URL, at position: Int) throws {
        let c = cfg
        let url = dir.appendingPathComponent("head")
        if ready(at: position) {
            var out = Data()
            StateBytes.putHeader(&out)
            for v in [InklingDraftMetal.stateTag, c.nLayer, c.kvDim,
                      c.reach, laid] {
                StateBytes.putInt(&out, v)
            }
            StateBytes.putRaw(&out, mark.contents(), c.nEmbd * 4)
            for i in 0..<c.nLayer {
                out.append(rows(i, from: start(i, at: laid)))
            }
            let part = dir.appendingPathComponent("head.part")
            try out.write(to: part)
            _ = try FileManager.default.replaceItemAt(url, withItemAt: part)
        } else {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private func fill(_ i: Int, from: Int, to: Int,
                      _ k: UnsafeRawBufferPointer,
                      _ v: UnsafeRawBufferPointer) {
        let kv = cfg.kvDim
        let parts = runs(i, from: from, to: to)
        var at = 0
        for part in parts {
            memcpy(keys[i].contents() + part.at * kv * 2,
                   k.baseAddress! + at, part.count * kv * 2)
            at += part.count * kv * 2
        }
        at = 0
        for col in 0..<kv {
            for part in parts {
                memcpy(values[i].contents() + (col * rings[i] + part.at) * 2,
                       v.baseAddress! + at, part.count * 2)
                at += part.count * 2
            }
        }
    }

    private func load(_ r: inout StateBytes.Reader,
                      at position: Int) -> Bool {
        let c = cfg
        var same = true
        for v in [InklingDraftMetal.stateTag, c.nLayer, c.kvDim, c.reach] {
            same = r.int() == v && same
        }
        let at = r.int()
        same = same && at == position && at > 0 && at <= trunk.capacity
        if same {
            grow(to: at)
            let kept = r.bytes()
            same = kept.count == c.nEmbd * 4
            if same { memcpy(mark.contents(), kept.baseAddress!, kept.count) }
            for i in 0..<c.nLayer where same {
                let from = start(i, at: at)
                let bytes = (at - from) * c.kvDim * 2
                let k = r.bytes()
                let v = r.bytes()
                same = k.count == bytes && v.count == bytes
                    && at - from <= rings[i]
                if same { fill(i, from: from, to: at, k, v) }
            }
        }
        return same
    }

    func read(_ dir: URL, at position: Int) -> Bool {
        let url = dir.appendingPathComponent("head")
        truncate(to: 0)
        whole = 0
        var loaded = false
        if let data = try? Data(contentsOf: url, options: .mappedIfSafe) {
            loaded = StateBytes.read(data) { r in
                load(&r, at: position)
            } ?? false
        }
        if loaded {
            laid = position
            reached = position
            markAt = position - 1
            whole = max(0, position - cfg.reach + 1)
        }
        return loaded
    }

    func draft(anchor: Int32, count: Int) -> [Int32] {
        precondition(count >= 1 && count <= most,
                     "\(count) drafts, the head is armed for \(most)")
        precondition(laid > 0 && markAt == laid - 1,
                     "no context state for position \(laid - 1)")
        let rows = count + 1
        seed(anchor, rows: rows)
        let read = reads(rows: rows)
        var fr = frame(rows: rows, at: laid)
        for i in 0 ..< read.count { fr.vars[InkDraftVar.reads + i] = read[i] }
        fr.vars[InkDraftVar.keeps] = kept == nil ? 0 : 1
        play(InklingDraftMetal.block, InkDraftMark.draft,
             InkDraftMark.steps + count, &fr)
        trunk.flush()
        let got = tokens.u32(rows)
        let share = sure.f32(rows)
        let firm = (1...count).prefix { r in share[r] >= floor }.count
        return (1...count).prefix(firm).map { r in
            Int32(bitPattern: got[r])
        }
    }
}
