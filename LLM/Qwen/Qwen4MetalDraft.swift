import Foundation
import Metal

final class Qwen4MetalDraft {
    let s: DraftShape
    private let layers: [DraftLayer]
    private let fc, encNorm, outNorm, selHidden, selPrev, selNext: GGUFTensor
    private let embed, head: GGUFTensor
    private let ctx: MetalContext
    private let map: UnsafeRawPointer
    private let vocab: Int
    private var pools: [MetalKVPool]
    private let x, nn, dyn, cin, q, k, v, att, aout, gt, up: MTLBuffer
    private let logits, gates, ids, blocks: MTLBuffer
    private var g, gn, ik, iv: MTLBuffer?

    init(_ g: GGUF, _ s: DraftShape, ctx: MetalContext,
         map: UnsafeRawPointer, embed: GGUFTensor, head: GGUFTensor) {
        self.s = s
        self.ctx = ctx
        self.map = map
        self.embed = embed
        self.head = head
        layers = (0..<s.layers).map { il in DraftLayer(g, il) }
        fc = g.tensor("dflash.fc.weight")
        encNorm = g.tensor("dflash.enc.output_norm.weight")
        outNorm = g.tensor("dflash.output_norm.weight")
        selHidden = g.tensor("dflash.selector_hidden.weight")
        selPrev = g.tensor("dflash.selector_predecessor.weight")
        selNext = g.tensor("dflash.selector_successor.weight")
        vocab = head.dims[1]
        let pages = MetalKVPool.pagesFor(g, P: 512)
        pools = (0..<s.layers).map { _ in
            MetalKVPool(device: ctx.device, P: 512, kvDim: s.kv * s.hd,
                        capacity: pages)
        }
        let rows = s.block, n = s.embd
        let ff = layers[0].gate.dims[1]
        let proj = layers[0].attnProj.dims[1]
        x = ctx.makeF32(rows * n); nn = ctx.makeF32(rows * n)
        dyn = ctx.makeF32(rows * proj); cin = ctx.makeF32(rows * n)
        q = ctx.makeF32(rows * s.heads * s.hd)
        k = ctx.makeF32(rows * s.kv * s.hd)
        v = ctx.makeF32(rows * s.kv * s.hd)
        att = ctx.makeF32(rows * s.heads * s.hd)
        aout = ctx.makeF32(rows * n)
        gt = ctx.makeF32(rows * ff); up = ctx.makeF32(rows * ff)
        logits = ctx.makeF32(rows * vocab)
        gates = ctx.makeF32(rows * s.rank)
        ids = ctx.makeU32(rows)
        blocks = ctx.makeU32(2 * (rows + 8))
    }

    var len: Int { pools[0].len }

    var stores: [Int: MetalKVPool] {
        var out: [Int: MetalKVPool] = [:]
        for (k, pool) in pools.enumerated() { out[1000 + k] = pool }
        return out
    }

    var width: Int { s.targets.count * s.embd }

    func truncate(to rows: Int) {
        for p in pools where p.len > rows { p.truncate(to: rows) }
    }

    private func off(_ t: GGUFTensor) -> WeightRef {
        ctx.window(UInt64(t.base - map))
    }

    private func grown(_ buf: MTLBuffer?, _ floats: Int) -> MTLBuffer {
        ctx.grown(buf, floats: floats, kept: false)
    }

    func inject(_ f: MetalEnc, feats: MTLBuffer, rows N: Int, pos: Int) {
        let n = s.embd, kvDim = s.kv * s.hd
        g = grown(g, N * n); gn = grown(gn, N * n)
        ik = grown(ik, N * kvDim); iv = grown(iv, N * kvDim)
        f.gemm(fc, X: feats, out: g!, off: off(fc), N: N)
        f.rmsnormBatch(x: g!, weightOff: off(encNorm), y: gn!, n: n, rows: N,
                       eps: s.eps)
        for (il, L) in layers.enumerated() {
            let pool = pools[il]
            let at = pool.len
            f.parallel {
                f.gemm(L.wk, X: gn!, out: ik!, off: off(L.wk), N: N)
                f.gemm(L.wv, X: gn!, out: iv!, off: off(L.wv), N: N)
            }
            f.rmsnormRows(x: ik!, xoff: 0, d: s.hd, rows: N * s.kv,
                          weightOff: off(L.kNorm), eps: s.eps)
            f.ropeBatch(x: ik!, headDim: s.hd, nHead: s.kv, nRot: s.hd,
                        base: s.base, basePos: pos, N: N)
            pool.appendBatch(N)
            f.kvAppendBatch(kCurN: ik!, vCurN: iv!, kAddr: pool.kAddr,
                            vAddr: pool.vAddr, pages: pool.residentPages,
                            kvDim: kvDim, basePos: at, P: pool.P, N: N)
        }
    }

    private func conv(_ f: MetalEnc, _ src: MTLBuffer, _ base: GGUFTensor,
                      _ out: MTLBuffer, side: Int) {
        f.q4Dconv(x: src, dyn: dyn, baseOff: off(base), out: out, n: s.embd,
                  group: s.group, kernel: s.kernel, side: side,
                  block: s.block, dstride: dyn.length / 4 / s.block,
                  rows: s.block)
    }

    private func layer(_ f: MetalEnc, _ L: DraftLayer, _ pool: MetalKVPool,
                       pos0: Int) {
        let n = s.embd, N = s.block, kvDim = s.kv * s.hd
        f.rmsnormBatch(x: x, weightOff: off(L.attnNorm), y: nn, n: n,
                       rows: N, eps: s.eps)
        f.gemm(L.attnProj, X: nn, out: dyn, off: off(L.attnProj), N: N)
        conv(f, nn, L.attnBase, cin, side: 0)
        f.parallel {
            f.gemm(L.wq, X: cin, out: q, off: off(L.wq), N: N)
            f.gemm(L.wk, X: cin, out: k, off: off(L.wk), N: N)
            f.gemm(L.wv, X: cin, out: v, off: off(L.wv), N: N)
        }
        f.parallel {
            f.rmsnormRows(x: q, xoff: 0, d: s.hd, rows: N * s.heads,
                          weightOff: off(L.qNorm), eps: s.eps)
            f.rmsnormRows(x: k, xoff: 0, d: s.hd, rows: N * s.kv,
                          weightOff: off(L.kNorm), eps: s.eps)
        }
        f.parallel {
            f.ropeBatch(x: q, headDim: s.hd, nHead: s.heads, nRot: s.hd,
                        base: s.base, basePos: pos0, N: N)
            f.ropeBatch(x: k, headDim: s.hd, nHead: s.kv, nRot: s.hd,
                        base: s.base, basePos: pos0, N: N)
        }
        let at = pool.len
        pool.appendBatch(N)
        f.kvAppendBatch(kCurN: k, vCurN: v, kAddr: pool.kAddr,
                        vAddr: pool.vAddr, pages: pool.residentPages,
                        kvDim: kvDim, basePos: at, P: pool.P, N: N)
        f.attnBatch(qN: q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                    pages: pool.residentPages, gateN: q, outN: att,
                    hd: s.hd, nH: s.heads, nKV: s.kv, kvDim: kvDim,
                    P: pool.P, scale: 1 / Float(s.hd).squareRoot(),
                    basePos: at, N: N, gated: 0, window: s.window,
                    blocks: blocks)
        f.gemm(L.wo, X: att, out: cin, off: off(L.wo), N: N)
        conv(f, cin, L.attnBase, aout, side: 1)
        f.add(x: aout, y: x, n: N * n)
        f.rmsnormBatch(x: aout, weightOff: off(L.ffnNorm), y: nn, n: n,
                       rows: N, eps: s.eps)
        f.gemm(L.ffnProj, X: nn, out: dyn, off: off(L.ffnProj), N: N)
        conv(f, nn, L.ffnBase, cin, side: 0)
        f.parallel {
            f.gemm(L.gate, X: cin, out: gt, off: off(L.gate), N: N)
            f.gemm(L.up, X: cin, out: up, off: off(L.up), N: N)
        }
        f.siluMul(a: gt, b: up, n: N * L.gate.dims[1])
        f.gemm(L.down, X: gt, out: cin, off: off(L.down), N: N)
        conv(f, cin, L.ffnBase, x, side: 1)
        f.add(x: x, y: aout, n: N * n)
    }

    static func bound(_ blocks: MTLBuffer, rows N: Int, at: Int,
                      causal: Bool) {
        let bp = blocks.u32(2 * (N + 8))
        for r in 0..<(N + 8) {
            let open = r < N && !causal
            bp[2 * r] = open ? UInt32(at) : 0
            bp[2 * r + 1] = open ? UInt32(at + N) : 0
        }
    }

    var floor = Float(Flags.double("q4-floor") ?? 0.5)

    func draft(_ anchor: Int32, pos0: Int) -> [Int32] {
        let N = s.block, at = len
        let idp = ids.contents().assumingMemoryBound(to: Int32.self)
        idp[0] = anchor
        for r in 1..<N { idp[r] = s.mask }
        Qwen4MetalDraft.bound(blocks, rows: N, at: at, causal: s.causal)
        let cb = ctx.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let f = MetalEnc(ctx: ctx, e: e, concurrent: true)
        f.embedBatch(ids: ids, weightOff: off(embed), out: x, nEmbd: s.embd,
                     N: N, type: embed.type)
        for (il, L) in layers.enumerated() {
            layer(f, L, pools[il], pos0: pos0)
        }
        f.rmsnormBatch(x: x, weightOff: off(outNorm), y: nn, n: s.embd,
                       rows: N, eps: s.eps)
        f.parallel {
            f.gemm(head, X: nn, out: logits, off: off(head), N: N)
            f.gemm(selHidden, X: nn, out: gates, off: off(selHidden), N: N)
        }
        e.endEncoding()
        let ok = GPUGate.shared.submit(cb, "q4.draft")
        ctx.clock.add(cb)
        truncate(to: at)
        var out: [Int32] = []
        if ok {
            out = Qwen4Draft.walk(
                anchor, s, logits: UnsafePointer(logits.f32(N * vocab)
                                                    .baseAddress!),
                gates: UnsafePointer(gates.f32(N * s.rank).baseAddress!),
                vocab: vocab, prev: selPrev, next: selNext, floor: floor)
        }
        return out
    }
}
