import Accelerate
import Foundation

struct InklingDraftConfig: Sendable {
    let nLayer: Int
    let nEmbd: Int
    let nHead: Int
    let nHeadKV: Int
    let headDim: Int
    let nRot: Int
    let rank: Int
    let block: Int
    let reach: Int
    let local: [Bool]
    let targets: [Int]
    let eps: Float
    let theta: Float
    let softcap: Float
    let nVocab: Int

    var kvDim: Int { nHeadKV * headDim }
}

final class InklingDraft {

    struct Dense {
        let rows: Int
        let cols: Int
        let turned: [Float]

        init(_ t: GGUFTensor) {
            precondition(t.dims.count == 2, "\(t.name) is not a matrix")
            cols = t.dims[0]
            rows = t.dims[1]
            let flat = InklingModel.floats(t)
            var out = [Float](repeating: 0, count: flat.count)
            vDSP_mtrans(flat, 1, &out, 1, vDSP_Length(cols),
                        vDSP_Length(rows))
            turned = out
        }

        func apply(_ x: [Float], n: Int = 1) -> [Float] {
            precondition(x.count == n * cols,
                         "\(x.count) values for \(n) rows of \(cols)")
            var out = [Float](repeating: 0, count: n * rows)
            vDSP_mmul(x, 1, turned, 1, &out, 1, vDSP_Length(n),
                      vDSP_Length(rows), vDSP_Length(cols))
            return out
        }
    }

    struct Layer {
        let mix: [Float]
        let ctxNorm: [Float]
        let kCtx: Dense
        let vCtx: Dense
        let kCtxNorm: [Float]
        let attnNorm: [Float]
        let q: Dense
        let k: Dense
        let v: Dense
        let o: Dense
        let qNorm: [Float]
        let kNorm: [Float]
        let ffnNorm: [Float]
        let gate: Dense
        let up: Dense
        let down: Dense
    }

    struct Step {
        let token: Int32
        let logits: [Float]
        let state: [Float]
    }

    struct Span {
        let k: UnsafePointer<Float>
        let v: UnsafePointer<Float>
        let count: Int
    }

    struct Cost {
        var seconds = 0.0
        var calls = 0
    }

    static let architecture = "dflash"

    let trunk: InklingModel
    let cfg: InklingDraftConfig
    let layers: [Layer]
    let embedNorm: [Float]
    let outputNorm: [Float]
    let mask: [Float]
    let markMix: [Float]
    let markNorm: [Float]
    let previous: GGUFTensor
    let joint: Dense
    let jointBias: [Float]
    let fold: Dense
    let foldBias: [Float]
    private let gguf: GGUF

    private(set) var pos = 0
    private(set) var rows = 0
    private var keys: [[Float]]
    private var values: [[Float]]
    private var marks: [Int: [Float]] = [:]
    private var hidden: [Float] = []
    private var bases: [[Float]?] = []
    var split: [String: Cost]?

    init(path: String, trunk: InklingModel) throws {
        let g = try GGUF(path: path)
        let c = try InklingDraft.config(g, trunk)
        let lead = InklingDraft.lead(g) ?? ""
        gguf = g
        cfg = c
        self.trunk = trunk
        layers = try (0..<c.nLayer).map { i in
            try InklingDraft.layer(g, c, i, lead)
        }
        let own = g.maybe(lead + "token_embd_norm.weight")
        embedNorm = own.map { t in InklingModel.floats(t) }
            ?? trunk.embedNorm
        func f(_ name: String) throws -> [Float] {
            InklingModel.floats(try g.tensor(lead + name))
        }
        outputNorm = try f("output_norm.weight")
        mask = try f("mask_embd.weight")
        markMix = try f("markov_ctx_mix.weight")
        markNorm = try f("markov_ctx_norm.weight")
        previous = try g.tensor(lead + "markov_w1.weight")
        joint = Dense(try g.tensor(lead + "joint_proj.weight"))
        jointBias = try f("joint_proj.bias")
        fold = Dense(try g.tensor(lead + "markov_w2.weight"))
        foldBias = try f("markov_w2.bias")
        keys = [[Float]](repeating: [], count: c.nLayer)
        values = [[Float]](repeating: [], count: c.nLayer)
        precondition(mask.count == (c.block - 1) * c.nEmbd,
                     "mask_embd holds \(mask.count) values")
        precondition(markMix.count == c.targets.count,
                     "markov_ctx_mix holds \(markMix.count) weights")
        precondition(joint.rows == 3 * c.rank
                         && joint.cols == 2 * c.rank + 2 * c.nEmbd,
                     "joint_proj is \(joint.rows) by \(joint.cols)")
        precondition(fold.rows == c.nVocab && fold.cols == c.rank
                         && foldBias.count == c.nVocab,
                     "markov_w2 is \(fold.rows) by \(fold.cols)")
    }

    static func isDraft(path: String) -> Bool {
        var out = false
        if let g = try? GGUF(path: path) {
            out = g.string("general.architecture") == architecture
                && g.maybe("markov_w1.weight") != nil
        }
        return out
    }

    static let inside = architecture + "."

    static func lead(_ g: GGUF) -> String? {
        var out: String? = nil
        if g.maybe(inside + "markov_w1.weight") != nil {
            out = inside
        } else if g.string("general.architecture") == architecture {
            out = ""
        }
        return out
    }

    static func holdsHead(path: String) -> Bool {
        (try? GGUF(path: path)).map { g in lead(g) == inside } ?? false
    }

    static func config(_ g: GGUF, _ trunk: InklingModel) throws
        -> InklingDraftConfig {
        let a = architecture + "."
        let lead = InklingDraft.lead(g)
        if lead == nil {
            throw GGUFErr.parse("the file holds no \(architecture) head")
        }
        func need(_ key: String) throws -> Int {
            let v = g.int(a + key)
            if v == nil { throw GGUFErr.parse("missing \(a + key)") }
            return v!
        }
        func real(_ key: String) throws -> Float {
            let v = g.double(a + key)
            if v == nil { throw GGUFErr.parse("missing \(a + key)") }
            return Float(v!)
        }
        let n = try need("block_count")
        let pattern = g.ints(a + "attention.sliding_window_pattern") ?? []
        let targets = g.ints(a + "target_layers") ?? []
        let found = g.maybe(lead! + "markov_w1.weight")
        if found == nil {
            throw GGUFErr.parse("the head holds no markov_w1.weight")
        }
        let table = found!
        let c = InklingDraftConfig(
            nLayer: n,
            nEmbd: try need("embedding_length"),
            nHead: try need("attention.head_count"),
            nHeadKV: try need("attention.head_count_kv"),
            headDim: try need("attention.key_length"),
            nRot: try need("rope.dimension_count"),
            rank: table.dims[0],
            block: try need("block_size"),
            reach: try need("attention.sliding_window"),
            local: pattern.map { windowed in windowed != 0 },
            targets: targets,
            eps: try real("attention.layer_norm_rms_epsilon"),
            theta: try real("rope.freq_base"),
            softcap: Float(g.double(a + "final_logit_softcapping")
                               ?? Double(trunk.cfg.softcap)),
            nVocab: table.dims[1])
        if pattern.count != n {
            throw GGUFErr.parse("the window pattern has \(pattern.count) "
                                + "entries for \(n) layers")
        }
        if targets.count < 2 || targets.last != trunk.cfg.slots {
            throw GGUFErr.parse("the taps \(targets) do not end at the "
                                + "\(trunk.cfg.slots) slots of the trunk")
        }
        if c.nEmbd != trunk.cfg.nEmbd || c.nVocab > trunk.output.dims[1]
            || trunk.output.dims[0] != c.nEmbd {
            throw GGUFErr.parse("the head does not fit the trunk")
        }
        if g.bool(a + "has_markov_context") != true
            || g.bool(a + "sample_from_anchor") != false
            || g.bool(a + "has_confidence_head") == true {
            throw GGUFErr.parse("the head is not an anchor-first DSpark "
                                + "head with a context state")
        }
        if c.nRot > c.headDim || c.nRot % 2 != 0
            || c.nHead % c.nHeadKV != 0 {
            throw GGUFErr.parse("the head has an attention shape that "
                                + "this reference does not run")
        }
        return c
    }

    private static func layer(_ g: GGUF, _ c: InklingDraftConfig,
                              _ i: Int, _ lead: String) throws -> Layer {
        func t(_ name: String) throws -> GGUFTensor {
            try g.tensor(lead + "blk.\(i).\(name).weight")
        }
        func f(_ name: String) throws -> [Float] {
            InklingModel.floats(try t(name))
        }
        func m(_ name: String, _ rows: Int, _ cols: Int) throws -> Dense {
            let d = Dense(try t(name))
            precondition(d.rows == rows && d.cols == cols,
                         "blk.\(i).\(name) is \(d.rows) by \(d.cols)")
            return d
        }
        let e = c.nEmbd
        let wide = c.nHead * c.headDim
        let ff = try t("ffn_gate").dims[1]
        let mix = try f("ctx_mix")
        precondition(mix.count == c.targets.count,
                     "blk.\(i).ctx_mix holds \(mix.count) weights")
        return try Layer(
            mix: mix, ctxNorm: f("ctx_norm"),
            kCtx: m("attn_k_ctx", c.kvDim, e),
            vCtx: m("attn_v_ctx", c.kvDim, e),
            kCtxNorm: f("attn_k_ctx_norm"), attnNorm: f("attn_norm"),
            q: m("attn_q", wide, e), k: m("attn_k", c.kvDim, e),
            v: m("attn_v", c.kvDim, e), o: m("attn_output", e, wide),
            qNorm: f("attn_q_norm"), kNorm: f("attn_k_norm"),
            ffnNorm: f("ffn_norm"), gate: m("ffn_gate", ff, e),
            up: m("ffn_up", ff, e), down: m("ffn_down", e, ff))
    }

    private func timed<T>(_ part: String, _ body: () -> T) -> T {
        let began = Date()
        let out = body()
        if split != nil {
            var cost = split![part] ?? Cost()
            cost.seconds += Date().timeIntervalSince(began)
            cost.calls += 1
            split![part] = cost
        }
        return out
    }

    func reset() { truncate(to: 0) }

    func truncate(to position: Int) {
        precondition(position >= 0 && position <= pos,
                     "truncate to \(position) of \(pos) positions")
        let kv = cfg.kvDim
        for i in 0..<cfg.nLayer {
            keys[i].removeSubrange((position * kv)...)
            values[i].removeSubrange((position * kv)...)
        }
        marks = marks.filter { held in held.key < position }
        pos = position
        rows = 0
    }

    func fuse(_ taps: [[Float]], _ mix: [Float],
              _ norm: [Float]) -> [Float] {
        var sum = [Float](repeating: 0, count: cfg.nEmbd)
        for (tap, weight) in zip(taps, mix) {
            for i in 0..<sum.count { sum[i] += weight * tap[i] }
        }
        return GK.rmsnorm(sum, norm, cfg.eps)
    }

    func rope(_ x: inout [Float], at: Int, heads: Int, position: Int) {
        let half = cfg.nRot / 2
        let scale = powf(cfg.theta, -2 / Float(cfg.nRot))
        var angle = Float(position)
        for i in 0..<half {
            let c = cosf(angle)
            let s = sinf(angle)
            for h in 0..<heads {
                let a = at + h * cfg.headDim + i
                let x0 = x[a]
                let x1 = x[a + half]
                x[a] = x0 * c - x1 * s
                x[a + half] = x0 * s + x1 * c
            }
            angle *= scale
        }
    }

    func commit(taps: [[Float]], position: Int) {
        let c = cfg
        precondition(taps.count == c.targets.count,
                     "\(taps.count) taps for \(c.targets.count) targets")
        precondition(taps.allSatisfy { tap in tap.count == c.nEmbd },
                     "a tap is not \(c.nEmbd) wide")
        precondition(position <= pos,
                     "position \(position) leaves a gap after \(pos)")
        truncate(to: position)
        timed("context call, one position") {
            for (i, L) in layers.enumerated() {
                let mixed = fuse(taps, L.mix, L.ctxNorm)
                var k = L.kCtx.apply(mixed)
                let v = L.vCtx.apply(mixed)
                GK.rmsnormRows(&k, d: c.headDim, rows: c.nHeadKV,
                               w: L.kCtxNorm, eps: c.eps)
                rope(&k, at: 0, heads: c.nHeadKV, position: position)
                keys[i] += k
                values[i] += v
            }
            marks[position] = fuse(taps, markMix, markNorm)
            marks[position - c.block - 1] = nil
        }
        pos = position + 1
    }

    private func weigh(_ q: [Float], _ spans: [Span], n: Int) -> [Float] {
        let c = cfg
        let hd = c.headDim
        let group = c.nHead / c.nHeadKV
        let total = spans.reduce(0) { sum, span in sum + span.count }
        let scale = 1 / Float(hd).squareRoot()
        var out = [Float](repeating: 0, count: n * c.nHead * hd)
        var scores = [Float](repeating: 0, count: total)
        q.withUnsafeBufferPointer { qb in
            out.withUnsafeMutableBufferPointer { ob in
                for r in 0..<(n * c.nHead) {
                    let kh = (r % c.nHead) / group * hd
                    let qp = qb.baseAddress! + r * hd
                    var at = 0
                    for span in spans {
                        for j in 0..<span.count {
                            vDSP_dotpr(qp, 1, span.k + j * c.kvDim + kh, 1,
                                       &scores[at + j], vDSP_Length(hd))
                        }
                        at += span.count
                    }
                    var top = scores[0]
                    for j in 0..<total { top = max(top, scores[j]) }
                    var sum: Float = 0
                    for j in 0..<total {
                        scores[j] = expf((scores[j] - top) * scale)
                        sum += scores[j]
                    }
                    at = 0
                    let op = ob.baseAddress! + r * hd
                    for span in spans {
                        for j in 0..<span.count {
                            var p = scores[at + j] / sum
                            vDSP_vsma(span.v + j * c.kvDim + kh, 1, &p, op,
                                      1, op, 1, vDSP_Length(hd))
                        }
                        at += span.count
                    }
                }
            }
        }
        return out
    }

    private func attend(layer i: Int, q: [Float], k: [Float], v: [Float],
                        n: Int) -> [Float] {
        let c = cfg
        let from = c.local[i] ? max(0, pos - c.reach + 1) : 0
        let seen = pos - from
        var out: [Float] = []
        keys[i].withUnsafeBufferPointer { ck in
            values[i].withUnsafeBufferPointer { cv in
                k.withUnsafeBufferPointer { bk in
                    v.withUnsafeBufferPointer { bv in
                        let far = Span(
                            k: ck.baseAddress! + from * c.kvDim,
                            v: cv.baseAddress! + from * c.kvDim,
                            count: seen)
                        let near = Span(k: bk.baseAddress!,
                                        v: bv.baseAddress!, count: n)
                        out = weigh(q, [far, near], n: n)
                    }
                }
            }
        }
        return out
    }

    private func run(_ L: Layer, layer i: Int, _ x: [Float],
                     n: Int) -> [Float] {
        let c = cfg
        let hd = c.headDim
        var h = x
        GK.rmsnormRows(&h, d: c.nEmbd, rows: n, w: L.attnNorm, eps: c.eps)
        var q = L.q.apply(h, n: n)
        var k = L.k.apply(h, n: n)
        let v = L.v.apply(h, n: n)
        GK.rmsnormRows(&q, d: hd, rows: n * c.nHead, w: L.qNorm, eps: c.eps)
        GK.rmsnormRows(&k, d: hd, rows: n * c.nHeadKV, w: L.kNorm,
                       eps: c.eps)
        for r in 0..<n {
            rope(&q, at: r * c.nHead * hd, heads: c.nHead,
                 position: pos + r)
            rope(&k, at: r * c.kvDim, heads: c.nHeadKV, position: pos + r)
        }
        let mixed = attend(layer: i, q: q, k: k, v: v, n: n)
        var res = L.o.apply(mixed, n: n)
        for j in 0..<res.count { res[j] += x[j] }
        h = res
        GK.rmsnormRows(&h, d: c.nEmbd, rows: n, w: L.ffnNorm, eps: c.eps)
        var act = L.gate.apply(h, n: n)
        let up = L.up.apply(h, n: n)
        for j in 0..<act.count {
            act[j] = act[j] / (1 + expf(-act[j])) * up[j]
        }
        let down = L.down.apply(act, n: n)
        for j in 0..<res.count { res[j] += down[j] }
        return res
    }

    func lay(anchor: Int32, rows n: Int? = nil) {
        let c = cfg
        let count = n ?? c.block
        precondition(count >= 2 && count <= c.block,
                     "a block of \(count) rows, the head has \(c.block)")
        precondition(marks[pos - 1] != nil,
                     "no context state for position \(pos - 1)")
        precondition(anchor >= 0 && Int(anchor) < c.nVocab,
                     "anchor \(anchor) is not a token")
        var x = [Float](repeating: 0, count: c.nEmbd)
        GQ.dequantSpan(trunk.embed, row: Int(anchor), from: 0,
                       count: c.nEmbd, into: &x)
        x = GK.rmsnorm(x, embedNorm, c.eps)
        x += mask.prefix((count - 1) * c.nEmbd)
        timed("3 layers on the block") {
            for (i, L) in layers.enumerated() {
                x = run(L, layer: i, x, n: count)
            }
            GK.rmsnormRows(&x, d: c.nEmbd, rows: count, w: outputNorm,
                           eps: c.eps)
        }
        hidden = x
        rows = count
        bases = [[Float]?](repeating: nil, count: count)
    }

    func row(_ r: Int) -> [Float] {
        Array(hidden[(r * cfg.nEmbd)..<((r + 1) * cfg.nEmbd)])
    }

    private func base(_ r: Int) -> [Float] {
        if bases[r] == nil {
            bases[r] = timed("base logits, one row") {
                Array(InklingEngine.linear(trunk.output, row(r))
                    .prefix(cfg.nVocab))
            }
        }
        return bases[r]!
    }

    func step(_ state: [Float], prev: Int32,
              row r: Int) -> (logits: [Float], state: [Float]) {
        let c = cfg
        precondition(r >= 1 && r < rows,
                     "row \(r) of a block of \(rows) rows")
        precondition(state.count == c.rank,
                     "a state of \(state.count) values")
        precondition(prev >= 0 && Int(prev) < c.nVocab,
                     "token \(prev) is not in the table")
        var logits = base(r)
        var next = state
        let latent: [Float] = timed("markov step") {
            var table = [Float](repeating: 0, count: c.rank)
            GQ.dequantSpan(previous, row: Int(prev), from: 0,
                           count: c.rank, into: &table)
            let raw = joint.apply(state + table + row(r) + marks[pos - 1]!)
            var out = [Float](repeating: 0, count: c.rank)
            for i in 0..<c.rank {
                let gate = 1 / (1 + expf(-(raw[i] + jointBias[i])))
                let cand = tanhf(raw[c.rank + i] + jointBias[c.rank + i])
                next[i] = cand + gate * (state[i] - cand)
                out[i] = tanhf(raw[2 * c.rank + i]
                                   + jointBias[2 * c.rank + i])
            }
            return out
        }
        timed("markov bias and softcap") {
            let bias = fold.apply(latent)
            let cap = c.softcap
            for i in 0..<logits.count {
                let sum = logits[i] + bias[i] + foldBias[i]
                logits[i] = cap > 0 ? tanhf(sum / cap) * cap : sum
            }
        }
        return (logits, next)
    }

    func draft(anchor: Int32, count: Int, rows n: Int? = nil,
               pick: ([Float]) -> Int32 = { logits in
                   Int32(Vectors.argmax(logits))
               }) -> [Step] {
        lay(anchor: anchor, rows: n)
        precondition(count >= 1 && count < rows,
                     "\(count) drafts from a block of \(rows) rows")
        var out: [Step] = []
        var state = [Float](repeating: 0, count: cfg.rank)
        var prev = anchor
        for r in 1...count {
            let got = step(state, prev: prev, row: r)
            prev = pick(got.logits)
            state = got.state
            out.append(Step(token: prev, logits: got.logits, state: state))
        }
        return out
    }

    static func top(_ logits: [Float], _ k: Int,
                    temperature: Float = 1) -> [(id: Int32, p: Float)] {
        precondition(k >= 1, "top \(k) of the logits")
        var best: [Int] = []
        for i in 0..<logits.count
        where best.count < k || logits[i] > logits[best[best.count - 1]] {
            var at = best.count
            while at > 0 && logits[best[at - 1]] < logits[i] { at -= 1 }
            best.insert(i, at: at)
            if best.count > k { best.removeLast() }
        }
        let high = best.first.map { i in logits[i] } ?? 0
        let e = best.map { i in expf((logits[i] - high) / temperature) }
        let sum = e.reduce(0, +)
        return zip(best, e).map { i, w in (Int32(i), w / sum) }
    }
}
