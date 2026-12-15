import Foundation
import Metal

public final class Gemma4MetalViT {
    public let cfg: Gemma4VisionConfig
    private let cpu: Gemma4ViT
    private let ctx: MetalContext
    private let tower: TowerGraph

    public init(_ model: Gemma4Model, ctx: MetalContext) throws {
        let conf = try Gemma4VisionConfig(model.gguf)
        cfg = conf
        cpu = try Gemma4ViT(model)
        try ctx.prewarm(KernelFamily.gemmaVit)
        self.ctx = ctx
        var found: [String: SRQ] = [:]
        for il in 0..<conf.layers {
            for tag in Gemma4ViT.products {
                let name = "v.blk.\(il).\(tag).weight"
                found[name] = SRQ(model.gguf, name)
            }
        }
        tower = GemmaTower(model: model, srqs: found, width: conf.embd,
                           activation: conf.activation)
            .listed(ctx, layers: conf.layers) { b, il in
                GemmaVisionLayer.add(&b, conf, il)
            }
    }

    private func scratch(_ x: [Float], pos: [(Int, Int)], padded: [Bool])
        -> [MTLBuffer] {
        let n = pos.count, e = cfg.embd, wide = cfg.heads * cfg.headDim
        let rope = cpu.ropeForGPU(pos: pos)
        return GemmaTowerSlot.table([
            GemmaSlot.x: ctx.makeF32(x),
            GemmaSlot.normed: ctx.makeF32(n * e),
            GemmaSlot.contrib: ctx.makeF32(n * e),
            GemmaSlot.q: ctx.makeF32(n * wide),
            GemmaSlot.k: ctx.makeF32(n * wide),
            GemmaSlot.v: ctx.makeF32(n * wide),
            GemmaSlot.attnOut: ctx.makeF32(n * wide),
            GemmaSlot.ffnGate: ctx.makeF32(n * cfg.ff),
            GemmaSlot.ffnUp: ctx.makeF32(n * cfg.ff),
            GemmaSlot.clamp: ctx.makeF32(n * max(e, cfg.ff)),
            GemmaTowerSlot.cos: ctx.makeF32(rope.cos),
            GemmaTowerSlot.sin: ctx.makeF32(rope.sin),
            GemmaTowerSlot.mask: ctx.makeF32(padded.map { p in
                p ? Float(1) : Float(0)
            }),
        ])
    }

    public func forward(pixels: [Float], pos: [(Int, Int)],
                        stop: () -> Bool = { Task.isCancelled }) throws
        -> (tower: [Float], proj: [Float], count: Int) {
        let n = pos.count
        let padded = pos.map { p in p.0 < 0 && p.1 < 0 }
        precondition(padded.first == false,
                     "gemma_vit_attn needs a real patch in the first key "
                     + "tile, or its running max starts at -inf and the row "
                     + "is NaN")
        let held = scratch(cpu.embedForGPU(pixels: pixels, pos: pos),
                           pos: pos, padded: padded)
        try tower.run("gemma vit", what: "the vision tower", scratch: held,
                      rows: n, stop: stop)
        return cpu.poolAndProject(
            Array(held[GemmaSlot.x].f32(n * cfg.embd)), pos: pos,
            padded: padded)
    }
}
