import Foundation
import Metal

final class InklingDraftMetal {

    typealias A = InklingMetal.A
    typealias Span = InklingMetal.Span

    let cfg: InklingDraftConfig
    let sources: [Int]
    let most: Int
    let taps: MTLBuffer
    private unowned let trunk: InklingMetal
    private let gguf: GGUF
    private let lead: String
    private let weights: MetalContext
    private let embedNorm: [Float]
    private let mixes: [[Float]]
    private let markMix: [Float]
    private let wide: Int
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
        self.lead = lead
        self.trunk = trunk
        self.slack = slack
        most = drafts
        weights = try MetalContext(g, tensor: false)
        sources = c.targets.map { target in
            InklingDraftGate.source(trunk.cfg, target)
        }
        let own = g.maybe(lead + "token_embd_norm.weight")
        embedNorm = own.map { t in InklingModel.floats(t) }
            ?? trunk.model.embedNorm
        mixes = (0..<c.nLayer).map { i in
            InklingModel.floats(g.tensor(lead + "blk.\(i).ctx_mix.weight"))
        }
        markMix = InklingModel.floats(g.tensor(lead + "markov_ctx_mix.weight"))
        masks = InklingModel.floats(g.tensor(lead + "mask_embd.weight"))
        wide = trunk.model.output.dims[1]
        let ctx = trunk.ctx
        let n = c.nEmbd
        let rows = drafts + 1
        let b = trunk.batch
        let ff = g.tensor(lead + "blk.0.ffn_gate.weight").dims[1]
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
    }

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
            fuse(markMix, gguf.tensor(lead + "markov_ctx_norm.weight"),
                 from: row, rows: 1, mark)
            markAt = position - 1
        }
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

    private func tensor(_ layer: Int, _ name: String) -> GGUFTensor {
        gguf.tensor(lead + "blk.\(layer).\(name).weight")
    }

    private func file(_ t: GGUFTensor) -> Span {
        precondition(t.type == .f32, "\(t.name) is not F32")
        let ref = weights.window(UInt64(t.base - gguf.map))
        return (ref.buf, Int(ref.local))
    }

    private func run(_ name: String, _ bufs: [Span], _ a: A, _ w: Int,
                     _ h: Int = 1, _ d: Int = 1, groups: Bool = false,
                     threads: Int? = nil) {
        let e = trunk.open()
        let pipe = trunk.pipe(name)
        e.setComputePipelineState(pipe)
        for (i, b) in bufs.enumerated() {
            e.setBuffer(b.buf, offset: b.off, index: i)
        }
        var args = a
        e.setBytes(&args, length: MemoryLayout<A>.stride, index: bufs.count)
        let size = MTLSize(width: w, height: h, depth: d)
        let lanes = threads ?? pipe.threadExecutionWidth
        if groups {
            e.dispatchThreadgroups(
                size, threadsPerThreadgroup: MTLSize(width: lanes, height: 1,
                                                     depth: 1))
        } else {
            e.dispatchThreads(
                size, threadsPerThreadgroup: MTLSize(width: min(w, lanes),
                                                     height: 1, depth: 1))
        }
        e.memoryBarrier(scope: .buffers)
        if trunk.profile != nil { trunk.flush("head " + name) }
    }

    private func whole(_ name: String, _ bufs: [Span], _ a: A,
                       groups: Int) {
        let e = trunk.open()
        let pipe = trunk.pipe(name)
        let threads = pipe.maxTotalThreadsPerThreadgroup
        e.setComputePipelineState(pipe)
        for (i, b) in bufs.enumerated() {
            e.setBuffer(b.buf, offset: b.off, index: i)
        }
        var args = a
        e.setBytes(&args, length: MemoryLayout<A>.stride, index: bufs.count)
        e.setThreadgroupMemoryLength(
            (threads / pipe.threadExecutionWidth * 4 + 15) & ~15, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1,
                                           depth: 1))
        e.memoryBarrier(scope: .buffers)
        if trunk.profile != nil { trunk.flush("head " + name) }
    }

    private func norm(_ src: Span, _ dst: Span, _ weight: GGUFTensor,
                      width: Int, rows: Int) {
        whole("ink_unit", [src, dst, file(weight)],
              A(a: UInt32(width), c: 1, x: cfg.eps), groups: rows)
    }

    private func enc() -> MetalEnc {
        MetalEnc(ctx: trunk.ctx, e: trunk.open(), concurrent: true)
    }

    private func gemm(_ t: GGUFTensor, _ x: Span, _ out: Span, rows: Int,
                      from ctx: MetalContext? = nil, map: GGUF? = nil) {
        let g = map ?? gguf
        enc().gemm(t, X: x.buf, out: out.buf,
                   off: (ctx ?? weights).window(UInt64(t.base - g.map)),
                   N: rows, at: MetalEnc.GemmAt(x: x.off, out: out.off),
                   exact: false)
        if trunk.profile != nil { trunk.flush("head gemm " + t.name) }
    }

    private func gemv(_ t: GGUFTensor, _ x: MTLBuffer, _ out: MTLBuffer) {
        enc().gemv(t, x: x, out: out,
                   off: weights.window(UInt64(t.base - gguf.map)))
        if trunk.profile != nil { trunk.flush("head gemv " + t.name) }
    }

    private func rope(_ b: MTLBuffer, heads: Int, rows: Int, at: Int) {
        let c = cfg
        run("ink_rope", [(b, 0)],
            A(a: UInt32(c.headDim), b: UInt32(heads), c: UInt32(c.nRot / 2),
              f: UInt32(at), x: powf(c.theta, -2 / Float(c.nRot))),
            c.nRot / 2, heads, rows)
    }

    private func fuse(_ mix: [Float], _ norm: GGUFTensor, from: Int,
                      rows: Int, _ out: MTLBuffer) {
        let n = cfg.nEmbd
        run("ink_fuse", [(taps, from * n * 4), (out, 0)],
            A(a: UInt32(n), m: UInt32(trunk.batch * n), x: mix[0],
              y: mix[1], z: mix[2], w: mix[3]), n, rows)
        self.norm((out, 0), (out, 0), norm, width: n, rows: rows)
    }

    func commit(rows: Int, at position: Int) {
        let c = cfg
        truncate(to: position)
        if position == laid && position + rows <= trunk.capacity {
            let kv = c.kvDim
            grow(to: position + rows)
            for i in 0..<c.nLayer {
                fuse(mixes[i], tensor(i, "ctx_norm"), from: 0, rows: rows,
                     fused)
                gemm(tensor(i, "attn_k_ctx"), (fused, 0), (fresh, 0),
                     rows: rows)
                gemm(tensor(i, "attn_v_ctx"), (fused, 0), (late, 0),
                     rows: rows)
                norm((fresh, 0), (fresh, 0), tensor(i, "attn_k_ctx_norm"),
                     width: c.headDim, rows: rows * c.nHeadKV)
                rope(fresh, heads: c.nHeadKV, rows: rows, at: position)
                run("ink_dstore",
                    [(fresh, 0), (late, 0), (keys[i], 0), (values[i], 0)],
                    A(a: UInt32(kv), c: UInt32(rings[i]),
                      f: UInt32(position)), kv, rows)
            }
            fuse(markMix, gguf.tensor(lead + "markov_ctx_norm.weight"),
                 from: rows - 1, rows: 1, mark)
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

    private func attend(layer i: Int, rows: Int) {
        let c = cfg
        let from = c.local[i] ? max(0, laid - c.reach + 1) : 0
        let seen = laid - from
        let total = seen + rows
        if scores.length < rows * c.nHead * total * 4 {
            scores = trunk.ctx.makeF32(rows * c.nHead * total * 2)
        }
        let a = A(a: UInt32(c.headDim), b: UInt32(c.nHead),
                  c: UInt32(c.nHead / c.nHeadKV), d: UInt32(c.kvDim),
                  e: UInt32(seen), f: UInt32(from), h: UInt32(total),
                  n: UInt32(rows), m: UInt32(rings[i]),
                  x: 1 / Float(c.headDim).squareRoot())
        run("ink_dscores", [(q, 0), (keys[i], 0), (k, 0), (scores, 0)], a,
            total, c.nHeadKV)
        whole("ink_dsoft", [(scores, 0)], a, groups: rows * c.nHead)
        let chunk = max(16, (total + InklingDraftMetal.chunks - 1)
            / InklingDraftMetal.chunks)
        let count = (total + chunk - 1) / chunk
        var b = a
        b.g = UInt32(chunk)
        b.off = UInt64(count)
        run("ink_dattend", [(scores, 0), (values[i], 0), (v, 0), (parts, 0)],
            b, count, c.nHeadKV, groups: true, threads: c.headDim)
        run("ink_dsum", [(parts, 0), (mixed, 0)], b, c.headDim,
            rows * (c.nHead / c.nHeadKV), c.nHeadKV)
    }

    private func layer(_ i: Int, rows: Int) {
        let c = cfg
        let n = c.nEmbd
        let all = A(a: UInt32(rows * n))
        norm((x, 0), (h, 0), tensor(i, "attn_norm"), width: n, rows: rows)
        gemm(tensor(i, "attn_q"), (h, 0), (q, 0), rows: rows)
        gemm(tensor(i, "attn_k"), (h, 0), (k, 0), rows: rows)
        gemm(tensor(i, "attn_v"), (h, 0), (v, 0), rows: rows)
        norm((q, 0), (q, 0), tensor(i, "attn_q_norm"), width: c.headDim,
             rows: rows * c.nHead)
        norm((k, 0), (k, 0), tensor(i, "attn_k_norm"), width: c.headDim,
             rows: rows * c.nHeadKV)
        rope(q, heads: c.nHead, rows: rows, at: laid)
        rope(k, heads: c.nHeadKV, rows: rows, at: laid)
        attend(layer: i, rows: rows)
        gemm(tensor(i, "attn_output"), (mixed, 0), (res, 0), rows: rows)
        run("ink_add", [(res, 0), (x, 0), (res, 0)], all, rows * n)
        norm((res, 0), (h, 0), tensor(i, "ffn_norm"), width: n, rows: rows)
        gemm(tensor(i, "ffn_gate"), (h, 0), (gate, 0), rows: rows)
        gemm(tensor(i, "ffn_up"), (h, 0), (up, 0), rows: rows)
        let ff = tensor(i, "ffn_gate").dims[1]
        run("ink_dsilu", [(gate, 0), (up, 0), (act, 0)],
            A(a: UInt32(rows * ff)), rows * ff)
        gemm(tensor(i, "ffn_down"), (act, 0), (down, 0), rows: rows)
        run("ink_add", [(res, 0), (down, 0), (x, 0)], all, rows * n)
    }

    private func step(_ r: Int) {
        let c = cfg
        let table = gguf.tensor(lead + "markov_w1.weight")
        let ref = weights.window(UInt64(table.base - gguf.map))
        let fold = gguf.tensor(lead + "markov_w2.weight")
        run("ink_mjoin",
            [(state, 0), (ref.buf, 0), (tokens, 0), (x, 0), (mark, 0),
             (joined, 0)],
            A(a: UInt32(c.rank), b: UInt32(c.nEmbd), c: UInt32(r),
              d: UInt32(GGUF.rowByteCount(table.type, c.rank)),
              off: ref.local), 2 * c.rank + 2 * c.nEmbd)
        gemv(gguf.tensor(lead + "joint_proj.weight"), joined, raw)
        run("ink_mstate",
            [(raw, 0), file(gguf.tensor(lead + "joint_proj.bias")), (state, 0),
             (latent, 0)], A(a: UInt32(c.rank)), c.rank)
        gemv(fold, latent, bias)
        run("ink_mlogits",
            [(base, 0), (bias, 0), file(gguf.tensor(lead + "markov_w2.bias")),
             (logits, 0)],
            A(a: UInt32(c.nVocab), m: UInt32((r - 1) * wide)), c.nVocab)
        enc().argmaxRows(x: logits, out: tokens, n: c.nVocab, rows: 1,
                         outOffBytes: r * 4)
        whole("ink_msure", [(logits, 0), (tokens, 0), (sure, 0)],
              A(a: UInt32(c.nVocab), c: UInt32(r), x: c.softcap), groups: 1)
        if let kept {
            run("ink_copy", [(logits, 0), (kept, (r - 1) * c.nVocab * 4)],
                A(a: UInt32(c.nVocab)), c.nVocab)
        }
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
        let c = cfg
        precondition(count >= 1 && count <= most,
                     "\(count) drafts, the head is armed for \(most)")
        precondition(laid > 0 && markAt == laid - 1,
                     "no context state for position \(laid - 1)")
        let rows = count + 1
        let n = c.nEmbd
        seed(anchor, rows: rows)
        for i in 0..<c.nLayer { layer(i, rows: rows) }
        norm((x, 0), (x, 0), gguf.tensor(lead + "output_norm.weight"),
             width: n, rows: rows)
        let out = trunk.model.output
        let table = gguf.tensor(lead + "markov_w1.weight")
        precondition(GGUF.rowByteCount(table.type, c.rank) > 0
                         && out.dims[0] == n,
                     "the head does not fit the trunk")
        gemm(out, (x, n * 4), (base, 0), rows: count, from: trunk.ctx,
             map: trunk.model.gguf)
        for r in 1...count { step(r) }
        trunk.flush()
        let got = tokens.u32(rows)
        let share = sure.f32(rows)
        let firm = (1...count).prefix { r in share[r] >= floor }.count
        return (1...count).prefix(firm).map { r in
            Int32(bitPattern: got[r])
        }
    }
}
