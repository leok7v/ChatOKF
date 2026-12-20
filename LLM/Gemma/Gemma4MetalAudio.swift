import Foundation
import Metal

package final class Gemma4MetalAudio {
    package let cfg: Gemma4AudioConfig
    private let cpu: Gemma4Audio
    private let ctx: MetalContext
    private let tower: TowerGraph

    package init(_ model: Gemma4Model, ctx: MetalContext) throws {
        let g = model.gguf
        let conf = try Gemma4AudioConfig(g)
        let oracle = try Gemma4Audio(model)
        try ctx.prewarm(KernelFamily.gemmaAudio)
        cfg = conf
        cpu = oracle
        self.ctx = ctx
        var found: [String: SRQ] = [:]
        for il in 0..<conf.layers {
            for tag in Gemma4Audio.products {
                let name = "a.blk.\(il).\(tag).weight"
                found[name] = SRQ(g, name)
            }
        }
        let layer = GemmaAudioLayer(
            c: conf, keyScale: oracle.keyScale,
            relKey: (0..<conf.layers).map { il in
                ctx.makeF32(oracle.relativeSlice(il))
            },
            qScale: (0..<conf.layers).map { il in
                ctx.makeF32(oracle.queryScales(il))
            },
            dwWeight: (0..<conf.layers).map { il in
                ctx.makeF32(Dense.floats(
                    g.known("a.blk.\(il).lconv_dw.weight")))
            })
        tower = GemmaTower(model: model, srqs: found, width: conf.embd,
                           activation: conf.activation)
            .listed(ctx, slots: GemmaAudioSlot.end, layers: conf.layers) {
                b, il in layer.add(&b, il)
            }
    }

    private func scratch(_ seed: [Float], _ n: Int) -> [MTLBuffer] {
        let e = cfg.embd, x = ctx.makeF32(seed)
        var out = SlotTable(GemmaAudioSlot.end)
        out.put(GemmaSlot.self, [
            .x: x,
            .normed: ctx.makeF32(n * e),
            .contrib: ctx.makeF32(n * e),
            .q: ctx.makeF32(n * e),
            .k: ctx.makeF32(n * e),
            .v: ctx.makeF32(n * e),
            .attnOut: ctx.makeF32(n * e),
            .ffnGate: ctx.makeF32(n * cfg.ff),
            .clamp: ctx.makeF32(n * max(cfg.ff, 2 * e)),
        ])
        out.put(GemmaAudioSlot.self, [
            .wide: ctx.makeF32(n * 2 * e),
            .glu: ctx.makeF32(n * e),
            .attn: ctx.makeF32(n * e),
        ])
        out.idle([GemmaSlot.gateNull, .ffnUp, .ple, .pleProj, .pleGate,
                  .blocks], x)
        return out.list
    }

    package func forward(mel: [Float], frames: Int, bins: Int,
                        stop: () -> Bool = { Task.isCancelled }) throws
        -> (tower: [Float], proj: [Float], count: Int) {
        let (seed, n) = cpu.subsample(mel, frames, bins)
        let held = scratch(seed, n)
        try tower.run("gemma audio", what: "the audio tower", scratch: held,
                      rows: n, stop: stop)
        let out = cpu.outputProject(
            Array(held[GemmaSlot.x.rawValue].f32(n * cfg.embd)), n)
        return (out, cpu.project(out, n), n)
    }
}
