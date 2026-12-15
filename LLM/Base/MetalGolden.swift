import Foundation
import Metal

public enum MetalGolden {
    static func fill(_ n: Int, seed: UInt64) -> [Float] {
        var out = [Float](repeating: 0, count: n)
        var s = seed &+ 0x9E37_79B9_7F4A_7C15
        for i in 0..<n {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let bits = UInt32(truncatingIfNeeded: s >> 33)
            out[i] = Float(bits) / Float(UInt32.max) * 2 - 1
        }
        return out
    }

    private struct Case {
        let name: String
        let out: MTLBuffer
        let count: Int
        let encode: (MetalEnc) -> Void
    }

    public static func run(ggufPath: String, dir: String) throws -> String {
        let g = try GGUF(path: ggufPath)
        let ctx = try MetalContext(g)
        try ctx.prewarm(KernelFamily.all)
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)

        func first(_ ok: (GGUFTensor) -> Bool) -> GGUFTensor? {
            var found: GGUFTensor? = nil
            for name in g.tensors.keys.sorted() where found == nil {
                let t = g.tensors[name]!
                if ok(t) { found = t }
            }
            return found
        }
        func vector(_ ty: GGUFType) -> GGUFTensor? {
            first { t in
                t.type == ty && t.dims.count == 1 && t.dims[0] >= 256
            }
        }
        func matrix(_ ty: GGUFType) -> GGUFTensor? {
            first { t in
                t.type == ty && t.dims.count == 2
                    && t.dims[0] >= 256 && t.dims[1] >= 256
                    && t.dims[1] <= 8192
            }
        }
        func off(_ t: GGUFTensor) -> WeightRef {
            ctx.window(UInt64(t.base - g.map))
        }

        var cases: [Case] = []
        let eps: Float = 1e-6
        let bits = { (v: Float) in Kernels.bits(v) }
        let area = ArgArea(ctx)
        func listed(_ f: MetalEnc, _ build: (inout Sheet) -> Void) {
            var s = Sheet.loose(ctx)
            build(&s)
            s.run(f, area, owner: "a golden")
        }

        for (ty, tag) in [(GGUFType.f32, "f32"), (.bf16, "bf16")] {
            if let w = vector(ty) {
                let n = min(w.dims[0], 2048)
                let rows = 3
                let half = ty == .bf16
                let at = off(w)
                let norm = [Int(at.local), n, bits(eps)]
                let x1 = ctx.makeF32(fill(n, seed: 11))
                let o1 = ctx.makeF32(n)
                cases.append(Case(name: "rmsnorm_\(tag)", out: o1,
                                  count: n) { f in
                    f.row(half ? .rmsnormBF16 : .rmsnorm, [x1, at.buf, o1],
                          norm, grid: 1)
                })
                let x2 = ctx.makeF32(fill(rows * n, seed: 12))
                let o2 = ctx.makeF32(rows * n)
                cases.append(Case(name: "rmsnorm_batch_\(tag)", out: o2,
                                  count: rows * n) { f in
                    f.row(half ? .rmsnormBatchBF16 : .rmsnormBatch,
                          [x2, at.buf, o2], norm + (half ? [] : [n, n]),
                          grid: rows)
                })
                let d = 128, r = 4
                let x3 = ctx.makeF32(fill(d * r, seed: 13))
                cases.append(Case(name: "rmsnorm_rows_\(tag)", out: x3,
                                  count: d * r) { f in
                    f.row(half ? .rmsnormRowsBF16 : .rmsnormRows,
                          [x3, at.buf], [Int(at.local), d, 0, bits(eps)],
                          grid: r)
                })
            }
        }
        let d = 128, r = 4
        let xNo = ctx.makeF32(fill(d * r, seed: 14))
        cases.append(Case(name: "rmsnorm_rows_noweight", out: xNo,
                          count: d * r) { f in
            f.row(.rmsnormRowsNoweight, [xNo], [0, d, 0, bits(eps)], grid: r)
        })
        let xL2 = ctx.makeF32(fill(d * r, seed: 15))
        cases.append(Case(name: "l2norm_rows", out: xL2, count: d * r) { f in
            f.row(.l2normRows, [xL2], [0, d, 0, bits(eps)], grid: r)
        })
        let toks = 3, perTok = 2, stride = 512
        let xL2B = ctx.makeF32(fill(toks * stride, seed: 16))
        cases.append(Case(name: "l2norm_rows_batch", out: xL2B,
                          count: toks * stride) { f in
            f.row(.l2normRowsBatch, [xL2B], [d, perTok, stride, bits(eps)],
                  grid: toks * perTok)
        })
        let lnN = 256, lnRows = 3
        let lnX = ctx.makeF32(fill(lnRows * lnN, seed: 17))
        let lnW = ctx.makeF32(fill(lnN, seed: 18))
        let lnB = ctx.makeF32(fill(lnN, seed: 19))
        let lnY = ctx.makeF32(lnRows * lnN)
        cases.append(Case(name: "vit_layernorm", out: lnY,
                          count: lnRows * lnN) { f in
            f.row(.vitLayernorm, [lnX, lnW, lnB, lnY], [lnN, bits(eps)],
                  grid: lnRows)
        })

        let hd = 128, nH = 2
        let rNeox = ctx.makeF32(fill(hd * nH, seed: 20))
        cases.append(Case(name: "rope_neox", out: rNeox,
                          count: hd * nH) { f in
            f.row(.ropeNeox, [rNeox], [hd, nH, 64, bits(1e6), 37],
                  grid: nH * 32)
        })
        let nBat = 3
        let rBat = ctx.makeF32(fill(nBat * hd * nH, seed: 21))
        cases.append(Case(name: "rope_batch", out: rBat,
                          count: nBat * hd * nH) { f in
            f.row(.ropeBatch, [rBat], [hd, nH, 64, bits(1e6), 5, nBat],
                  grid: nBat * nH * 32)
        })
        let rGem = ctx.makeF32(fill(hd * nH, seed: 22))
        cases.append(Case(name: "rope_gemma", out: rGem,
                          count: hd * nH) { f in
            f.row(.ropeGemma, [rGem], [hd, nH, 16, bits(1e4), 37],
                  grid: nH * 16)
        })
        let rGemB = ctx.makeF32(fill(nBat * hd * nH, seed: 23))
        cases.append(Case(name: "rope_gemma_batch", out: rGemB,
                          count: nBat * hd * nH) { f in
            f.row(.ropeGemmaBatch, [rGemB], [hd, nH, 16, bits(1e4), 5, nBat],
                  grid: nBat * nH * 16)
        })
        var pos3: [Int32] = []
        for n in 0..<nBat {
            pos3 += [Int32(n + 1), Int32(n + 4), Int32(n + 9)]
        }
        let mrX = ctx.makeF32(fill(nBat * hd * nH, seed: 24))
        let mrP = ctx.makeF32(nBat * 3)
        pos3.withUnsafeBytes { src in
            mrP.contents().copyMemory(from: src.baseAddress!,
                                      byteCount: src.count)
        }
        cases.append(Case(name: "rope_mrope_batch", out: mrX,
                          count: nBat * hd * nH) { f in
            f.row(.ropeMropeBatch, [mrX, mrP], [hd, nH, 64, bits(1e6), nBat],
                  grid: nBat * nH * 32)
        })
        let vN = 4
        let vX = ctx.makeF32(fill(vN * hd * nH, seed: 25))
        let vCos = ctx.makeF32(fill(vN * hd, seed: 26))
        let vSin = ctx.makeF32(fill(vN * hd, seed: 27))
        cases.append(Case(name: "vit_rope", out: vX,
                          count: vN * hd * nH) { f in
            f.row(.vitRope, [vX, vCos, vSin], [hd * nH, 0, hd, nH, vN],
                  grid: vN * nH * (hd / 2))
        })
        let gvX = ctx.makeF32(fill(vN * hd * nH, seed: 28))
        cases.append(Case(name: "gemma_vit_rope", out: gvX,
                          count: vN * hd * nH) { f in
            f.row(.gemmaVitRope, [gvX, vCos, vSin], [hd * nH, 0, hd, nH, vN],
                  grid: vN * nH * (hd / 2))
        })

        for ty in [GGUFType.q2_0, .q2_64, .q4_0, .q8_0, .bf16, .f32]
            + QwenMetalSelfTest.gemvTypes {
            if let w = matrix(ty) {
                let K = w.dims[0], M = w.dims[1]
                let tag = "\(ty)"
                let xv = ctx.makeF32(fill(K, seed: 30))
                let ov = ctx.makeF32(M)
                cases.append(Case(name: "gemv_\(tag)", out: ov,
                                  count: M) { f in
                    f.gemv(w, x: xv, out: ov, off: off(w))
                })
                if ty == .q2_0 || ty == .q2_64
                    || ty == .q4_0 || ty == .q8_0 || ty == .iq4_nl
                    || Blocks.superBlocked(ty) {
                    for n in [8, 33] {
                        let xm = ctx.makeF32(fill(n * K, seed: 31))
                        let om = ctx.makeF32(n * M)
                        cases.append(Case(name: "gemm_\(tag)_n\(n)", out: om,
                                          count: n * M) { f in
                            f.gemm(w, X: xm, out: om, off: off(w), N: n)
                        })
                    }
                }
            }
        }

        for block in MetalEnc.hadamardBlocks.sorted() {
            let rows = 3, K = 2 * block
            let signs = ctx.makeF32(fill(K, seed: 71).map { v in
                v < 0 ? Float(-1) : 1
            })
            for inverse in [false, true] {
                let x = ctx.makeF32(fill(rows * K, seed: 70))
                let o = ctx.makeF32(rows * K)
                let nm = "hadamard_\(block)" + (inverse ? "_inv" : "")
                cases.append(Case(name: nm, out: o, count: rows * K) { f in
                    listed(f) { s in
                        Emit.hadamard(&s.g, &s.w, x: s.w.whole(x),
                                      out: s.w.whole(o), signs: signs, K: K,
                                      rows: .k(rows), block: block,
                                      inverse: inverse)
                    }
                })
            }
        }

        if let w = vector(.f32) {
            let n = min(w.dims[0], 2048) / 512 * 512
            let rows = 3
            let signs = ctx.makeF32(fill(n, seed: 73).map { v in
                v < 0 ? Float(-1) : 1
            })
            for add in [false, true] where MetalEnc.fusesHadamard(block: 512,
                                                                   K: n) {
                let x = ctx.makeF32(fill(rows * n, seed: 74))
                let r = ctx.makeF32(fill(rows * n, seed: 75))
                let y = ctx.makeF32(rows * n)
                let h = ctx.makeF32(rows * n)
                let nm = (add ? "add_" : "") + "rmsnorm_had_512"
                cases.append(Case(name: nm, out: h, count: rows * n) { f in
                    listed(f) { s in
                        Emit.rmsnormHadamard(
                            &s.g, &s.w, x: s.w.whole(x),
                            r: add ? s.w.whole(r) : nil, norm: w,
                            y: s.w.whole(y), rot: s.w.whole(h), signs: signs,
                            n: n, rows: .k(rows), eps: eps)
                    }
                })
            }
        }

        let grp = HadamardFold.Grouping(hd: 128, nk: 16, rep: 2)
        let gw = grp.hd * grp.nk * grp.rep
        let gx = ctx.makeF32(fill(3 * gw, seed: 72))
        let go = ctx.makeF32(3 * gw)
        cases.append(Case(name: "hadamard_group", out: go, count: 3 * gw) { f in
            listed(f) { s in
                Emit.hadamardGroup(&s.g, x: s.w.whole(gx),
                                   out: s.w.whole(go), rows: .k(3), grp)
            }
        })

        for hd in [256, 512] {
            let nH = 2, nKV = 1, T = 40, P = 8
            let pool = MetalKVPool(device: ctx.device, P: P, kvDim: hd * nKV)
            try pool.attachTemp()
            pool.appendBatch(T)
            let src = fill(2 * T * hd, seed: 40)
            for t in 0..<T {
                let kp = pool.kPages[t / P].contents()
                    .assumingMemoryBound(to: Float16.self)
                let vp = pool.vPages[t / P].contents()
                    .assumingMemoryBound(to: Float16.self)
                for i in 0..<hd {
                    kp[(t % P) * hd + i] = Float16(src[t * hd + i])
                    vp[(t % P) * hd + i] = Float16(src[T * hd + t * hd + i])
                }
            }
            pool.refreshTable()
            let gate = ctx.makeF32(fill(hd * nH, seed: 41))
            for (lo, gated) in [(0, 0), (12, 1)] {
                let q = ctx.makeF32(fill(hd * nH, seed: 42))
                let o = ctx.makeF32(hd * nH)
                cases.append(Case(name: "attn_head_hd\(hd)_lo\(lo)_g\(gated)",
                                  out: o, count: hd * nH) { f in
                    f.attnPaged(q: q, kAddr: pool.kAddr, vAddr: pool.vAddr,
                                pages: pool.residentPages, gate: gate,
                                out: o, hd: hd, nH: nH, nKV: nKV, T: T,
                                kvDim: hd * nKV, P: P, scale: 0.125,
                                gated: gated, lo: lo)
                })
            }
            let nq = 5
            let gateN = ctx.makeF32(fill(nq * hd * nH, seed: 43))
            for (basePos, window) in [(0, 0), (17, 16)] {
                let qN = ctx.makeF32(fill(nq * hd * nH, seed: 44))
                let oN = ctx.makeF32(nq * hd * nH)
                let nm = "attn_batch_hd\(hd)_p\(basePos)_w\(window)"
                cases.append(Case(name: nm, out: oN,
                                  count: nq * hd * nH) { f in
                    f.attnBatch(qN: qN, kAddr: pool.kAddr, vAddr: pool.vAddr,
                                pages: pool.residentPages, gateN: gateN,
                                outN: oN, hd: hd, nH: nH, nKV: nKV,
                                kvDim: hd * nKV, P: P, scale: 0.125,
                                basePos: basePos, N: nq, gated: 0,
                                window: window)
                })
            }
        }

        let aN = 40, vHd = 64, vHeads = 2
        let vE = vHd * vHeads
        let vQkv = ctx.makeF32(fill(aN * 3 * vE, seed: 50))
        let vOut = ctx.makeF32(aN * vE)
        cases.append(Case(name: "vit_attn", out: vOut,
                          count: aN * vE) { f in
            f.row(.vitAttn, [vQkv, vOut], [aN, vE, vHd, vHeads, bits(0.125)],
                  grid: (aN + 15) / 16, high: vHeads,
                  tgmem: (2 * 32 + 16) * vHd * 4)
        })
        // Gate on the tensors, not on try?: Gemma4AudioConfig force-unwraps its
        // metadata and fatals on a file without an audio tower.
        if g.maybe("a.blk.0.attn_q.weight") != nil,
           let ac = try? Gemma4AudioConfig(g) {
            let an = 4 * ac.chunk
            let ae = ac.embd
            let aq = ctx.makeF32(fill(an * ae, seed: 51))
            let ak = ctx.makeF32(fill(an * ae, seed: 52))
            let av = ctx.makeF32(fill(an * ae, seed: 53))
            let arel = ctx.makeF32(fill(ac.context * ae, seed: 54))
            let aout = ctx.makeF32(an * ae)
            cases.append(Case(name: "gemma_audio_attn", out: aout,
                              count: an * ae) { f in
                f.row(.gemmaAudioAttn, [aq, ak, av, arel, aout],
                      [an, ae, ac.heads, ac.headDim, ac.chunk, ac.context,
                       ac.pastHorizon, bits(ac.logitCap)],
                      grid: an * ac.heads)
            })
        }

        var lines = ["  weights in \(ctx.windowMB.count) windows "
                     + "\(ctx.windowMB) MB, GPU caps one at "
                     + "\(ctx.device.maxBufferLength / 1_048_576) MB"]
        var failed = 0
        var wrote = 0
        for c in cases {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            c.encode(MetalEnc(ctx: ctx, e: e))
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.error == nil,
                         "\(c.name): \(cb.error!)")
            let bytes = c.count * MemoryLayout<Float>.stride
            let got = Data(bytes: c.out.contents(), count: bytes)
            let file = (dir as NSString)
                .appendingPathComponent("\(c.name).bin")
            let old = try? Data(contentsOf: URL(fileURLWithPath: file))
            if old == nil {
                try got.write(to: URL(fileURLWithPath: file))
                wrote += 1
                lines.append("  WROTE  \(c.name) (\(c.count) floats)")
            } else if old! == got {
                lines.append("  MATCH  \(c.name)")
            } else {
                failed += 1
                lines.append("  DIFFER \(c.name)  \(describe(old!, got))")
            }
        }
        let verdict = failed == 0
            ? (wrote > 0 ? "GOLDEN WRITTEN (\(wrote) new)" : "GOLDEN MATCH")
            : "GOLDEN DIFFER (\(failed) of \(cases.count))"
        return lines.joined(separator: "\n") + "\n" + verdict
    }

    private static func describe(_ a: Data, _ b: Data) -> String {
        var out = "sizes \(a.count) vs \(b.count)"
        if a.count == b.count {
            let n = a.count / MemoryLayout<Float>.stride
            let fa = a.withUnsafeBytes { p in
                Array(p.bindMemory(to: Float.self).prefix(n))
            }
            let fb = b.withUnsafeBytes { p in
                Array(p.bindMemory(to: Float.self).prefix(n))
            }
            var firstAt = -1
            var worst: Float = 0
            var count = 0
            for i in 0..<n where fa[i].bitPattern != fb[i].bitPattern {
                if firstAt < 0 { firstAt = i }
                worst = max(worst, abs(fa[i] - fb[i]))
                count += 1
            }
            out = "\(count)/\(n) floats differ, first at \(firstAt) "
                + "(\(fa[max(firstAt, 0)]) vs \(fb[max(firstAt, 0)])), "
                + "maxAbs \(worst)"
        }
        return out
    }
}
