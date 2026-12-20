import Foundation
import Metal

struct Gemma4Experts {
    let router: GGUFTensor
    let gate: GGUFTensor
    let up: GGUFTensor
    let down: GGUFTensor
    let mlpNorm: [Float]
    let inputNorm: [Float]
    let outputNorm: [Float]

    static let norms = ["post_mlp_norm", "pre_exps_norm", "post_exps_norm"]

    init(_ g: GGUF, _ il: Int) throws {
        func t(_ s: String) throws -> GGUFTensor {
            try g.tensor("blk.\(il).\(s).weight")
        }
        router = try t("ffn_gate_inp")
        gate = try t("ffn_gate_exps")
        up = try t("ffn_up_exps")
        down = try t("ffn_down_exps")
        mlpNorm = try g.floats(t(Gemma4Experts.norms[0]))
        inputNorm = try g.floats(t(Gemma4Experts.norms[1]))
        outputNorm = try g.floats(t(Gemma4Experts.norms[2]))
    }

    func sum(_ x: [Float], _ c: Gemma4Config) -> [Float] {
        var routed = x
        GK.rmsnormRowsNoWeight(&routed, d: x.count, rows: 1, eps: c.eps)
        var logits = [Float](repeating: 0, count: c.experts)
        GQ.matvec(router, x: routed, out: &logits)
        let fed = GK.rmsnorm(x, inputNorm, c.eps)
        var out = [Float](repeating: 0, count: x.count)
        for pick in Moe.route(logits, used: c.expertsUsed) {
            let row = Gemma4Experts.one(
                fed, Moe.slice(gate, pick.expert), Moe.slice(up, pick.expert),
                Moe.slice(down, pick.expert), c.activation)
            for i in 0 ..< out.count { out[i] += pick.weight * row[i] }
        }
        return GK.rmsnorm(out, outputNorm, c.eps)
    }

    private static func one(_ x: [Float], _ gate: GGUFTensor,
                            _ up: GGUFTensor, _ down: GGUFTensor,
                            _ act: GemmaActivation) -> [Float] {
        var a = [Float](repeating: 0, count: gate.dims[1])
        var b = a
        GQ.matvec(gate, x: x, out: &a)
        GQ.matvec(up, x: x, out: &b)
        for i in 0 ..< a.count { a[i] = act.apply(a[i]) * b[i] }
        var out = [Float](repeating: 0, count: x.count)
        GQ.matvec(down, x: a, out: &out)
        return out
    }
}

enum GemmaExpertSlot: Int, GraphSlot {
    case shared = 16, routed, input, logits, picks, weights, sum, routeArgs
    case eg, eu, ey, seat, share, tiles, grid, inv, bx, bg, bu, by, ones

    private static func at(_ slot: GemmaExpertSlot) -> Int { slot.rawValue }

    static let experts = MoeSlots(
        x: at(.input), logits: at(.logits), picks: at(.picks),
        weights: at(.weights), out: at(.sum), routeArgs: at(.routeArgs),
        eg: at(.eg), eu: at(.eu), ey: at(.ey), seat: at(.seat),
        share: at(.share), tiles: at(.tiles), grid: at(.grid), inv: at(.inv),
        bx: at(.bx), bg: at(.bg), bu: at(.bu), by: at(.by),
        starts: GraphVar.count)
}

struct GemmaExpertScratch {
    let buffers: KeyValuePairs<GemmaExpertSlot, MTLBuffer>

    private static func ones(_ ctx: MetalContext, _ n: Int) -> MTLBuffer {
        let out = ctx.makeU32((n + 1) / 2)
        let words = out.u32((n + 1) / 2)
        for i in 0 ..< words.count { words[i] = 0x3F80_3F80 }
        return out
    }

    init(_ ctx: MetalContext, _ c: Gemma4Config, ff: Int, rows: Int) {
        let n = c.nEmbd, used = c.expertsUsed, pairs = rows * used
        let close = GemmaExpertLayer.few * used
        let f = { (count: Int) in ctx.makeF32(count) }
        buffers = [
            .shared: f(rows * n), .routed: f(rows * n), .input: f(rows * n),
            .sum: f(rows * n), .logits: f(rows * c.experts),
            .picks: f(pairs), .weights: f(pairs),
            .routeArgs: f(3 * close * 64), .eg: f(close * ff),
            .eu: f(close * ff), .ey: f(close * n),
            .seat: f(max((rows * c.experts + 3) / 4, pairs)),
            .share: f(pairs), .tiles: f((pairs / 32 + c.experts) * 3),
            .grid: f(6), .inv: f(pairs), .bx: f(pairs * n),
            .bg: f(pairs * ff), .bu: f(pairs * ff), .by: f(pairs * n),
            .ones: GemmaExpertScratch.ones(ctx, n),
        ]
    }
}

struct GemmaExpertLayer {
    let layer: Gemma4Layer
    let experts: Gemma4Experts
    let norms: [GGUFTensor]
    let parts: MoeParts

    static let few = 8

    static func add(_ b: inout GemmaBuilder, _ il: Int, _ L: Gemma4Layer,
                    _ m: Gemma4Experts) {
        let c = b.p.model.cfg, n = b.width
        let count = b.regime.one ? 1 : b.regime.few
        let made = GemmaExpertLayer(
            layer: L, experts: m,
            norms: Gemma4Experts.norms.map { tag in
                b.named("blk.\(il).\(tag).weight")
            },
            parts: MoeParts(
                shape: MoeShape(experts: c.experts, used: c.expertsUsed,
                                width: n, ff: m.gate.dims[1],
                                curve: .geluMul),
                gate: m.gate, up: m.up, down: m.down,
                slots: GemmaExpertSlot.experts, rows: b.rows, count: count))
        if count > 0 { made.narrow(&b) } else { made.wide(&b) }
        b.batchNorm(made.norms[2], from: GemmaExpertSlot.sum,
                    to: GemmaSlot.contrib)
        let total = b.rows.times(n)
        b.g.kernel(.addInplace, [b.s(GemmaSlot.contrib, n),
                                 b.s(GemmaExpertSlot.shared, n)],
                   [total], grid: total)
    }

    private func inputs(_ b: inout GemmaBuilder) {
        let n = b.width, eps = b.p.model.cfg.eps
        b.g.kernel(.rmsnormBatchBF16,
                   [b.s(GemmaSlot.x, n), GemmaExpertSlot.ones.span(.k(n * 2)),
                    b.s(GemmaExpertSlot.routed, n)],
                   [.k(0), .k(n), .f(eps)], grid: b.rows)
        b.batchNorm(norms[1], from: GemmaSlot.x, to: GemmaExpertSlot.input)
        Emit.zeroed(&b.g, b.s(GemmaExpertSlot.sum, n),
                    count: b.rows.times(n))
    }

    private func logits(_ b: inout GemmaBuilder, exact: Bool) {
        b.g.gemm(b.w.weight(experts.router),
                 x: b.s(GemmaExpertSlot.routed, b.width),
                 out: b.s(GemmaExpertSlot.logits, parts.shape.experts),
                 n: b.rows, exact: exact)
    }

    private func wide(_ b: inout GemmaBuilder) {
        b.mlp(gate: layer.ffnGate, up: layer.ffnUp, down: layer.ffnDown,
              nFF: layer.nFF)
        b.batchNorm(norms[0], from: GemmaSlot.contrib,
                    to: GemmaExpertSlot.shared)
        inputs(&b)
        logits(&b, exact: true)
        Moe.sorted(&b.g, &b.w, parts, tiled: true)
    }

    private func narrow(_ b: inout GemmaBuilder) {
        let n = b.width, ff = layer.nFF, rows = b.rows
        let normed = b.s(GemmaSlot.normed, n)
        let gated = b.s(GemmaSlot.ffnGate, ff)
        let raised = b.s(GemmaSlot.ffnUp, ff)
        b.g.open()
        b.g.gemm(b.w.weight(layer.ffnGate), x: normed, out: gated, n: rows)
        b.g.gemm(b.w.weight(layer.ffnUp), x: normed, out: raised, n: rows)
        inputs(&b)
        b.g.shut()
        b.g.open()
        b.activate(a: gated, b: raised, n: rows.times(ff), from: 0)
        logits(&b, exact: false)
        b.g.shut()
        let down = b.w.weight(layer.ffnDown), at = b.w.window(norms[0])
        let contrib = b.s(GemmaSlot.contrib, n)
        let shared = b.s(GemmaExpertSlot.shared, n)
        let eps = b.p.model.cfg.eps
        Moe.routed(&b.g, &b.w, parts, beside: [
            { g in g.gemm(down, x: gated, out: contrib, n: rows) },
            { g in
                g.kernel(.rmsnormBatchBF16, [contrib, at.bound, shared],
                         [at.at, .k(n), .f(eps)], grid: rows)
            },
        ])
    }
}
