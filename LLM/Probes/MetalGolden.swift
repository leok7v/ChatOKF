import Foundation
import LLM

package enum MetalGolden {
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
        let job: KernelJob
        var out = 0
    }

    private static let eps: Float = 1e-6

    package static func run(ggufPath: String, dir: String) throws -> String {
        let g = try GGUF(path: ggufPath)
        let lab = try KernelLab(g, towers: true)
        try FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        let cases = try norms(g) + plainNorms() + ropes() + products(g)
            + folds(g, lab.facts.hadamardBlocks) + heads() + towers(g)
        var lines = ["  weights in \(lab.facts.windowMB.count) windows "
                     + "\(lab.facts.windowMB) MB, GPU caps one at "
                     + "\(lab.facts.bufferBytes / 1_048_576) MB"]
        var failed = 0
        var wrote = 0
        for c in cases {
            let ran = lab.run(c.job)
            precondition(ran.fault == nil, "\(c.name): \(ran.fault!)")
            let got = ran.outs[c.out].withUnsafeBytes { p in Data(p) }
            let file = (dir as NSString)
                .appendingPathComponent("\(c.name).bin")
            let old = try? Data(contentsOf: URL(fileURLWithPath: file))
            if old == nil {
                try got.write(to: URL(fileURLWithPath: file))
                wrote += 1
                lines.append("  WROTE  \(c.name) "
                             + "(\(ran.outs[c.out].count) floats)")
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

    private static func first(_ g: GGUF,
                              _ ok: (GGUFTensor) -> Bool) -> GGUFTensor? {
        var found: GGUFTensor? = nil
        for name in g.tensors.keys.sorted() where found == nil {
            let t = g.tensors[name]!
            if ok(t) { found = t }
        }
        return found
    }

    private static func vector(_ g: GGUF, _ ty: GGUFType) -> GGUFTensor? {
        first(g) { t in
            t.type == ty && t.dims.count == 1 && t.dims[0] >= 256
        }
    }

    private static func matrix(_ g: GGUF, _ ty: GGUFType) -> GGUFTensor? {
        first(g) { t in
            t.type == ty && t.dims.count == 2
                && t.dims[0] >= 256 && t.dims[1] >= 256
                && t.dims[1] <= 8192
        }
    }

    private static func signs(_ n: Int, seed: UInt64) -> [Float] {
        fill(n, seed: seed).map { v in v < 0 ? Float(-1) : 1 }
    }

    private static func norms(_ g: GGUF) -> [Case] {
        var out: [Case] = []
        for (ty, tag) in [(GGUFType.f32, "f32"), (.bf16, "bf16")] {
            if let w = vector(g, ty) {
                let n = min(w.dims[0], 2048), rows = 3, d = 128, r = 4
                let half = ty == .bf16
                let norm: [LabField] = [.offset, .int(n), .real(eps)]
                let strides: [LabField] = half ? [] : [.int(n), .int(n)]
                out.append(Case(name: "rmsnorm_\(tag)", job: .row(
                    half ? .rmsnormBF16 : .rmsnorm,
                    [.reads(fill(n, seed: 11)), .weight(w), .room(n)], norm,
                    grid: 1)))
                out.append(Case(name: "rmsnorm_batch_\(tag)", job: .row(
                    half ? .rmsnormBatchBF16 : .rmsnormBatch,
                    [.reads(fill(rows * n, seed: 12)), .weight(w),
                     .room(rows * n)], norm + strides, grid: rows)))
                out.append(Case(name: "rmsnorm_rows_\(tag)", job: .row(
                    half ? .rmsnormRowsBF16 : .rmsnormRows,
                    [.changes(fill(d * r, seed: 13)), .weight(w)],
                    [.offset, .int(d), .int(0), .real(eps)], grid: r)))
            }
        }
        return out
    }

    private static func plainNorms() -> [Case] {
        let d = 128, r = 4, toks = 3, perTok = 2, stride = 512
        let lnN = 256, lnRows = 3
        let rows: [LabField] = [.int(0), .int(d), .int(0), .real(eps)]
        return [
            Case(name: "rmsnorm_rows_noweight", job: .row(
                .rmsnormRowsNoweight, [.changes(fill(d * r, seed: 14))], rows,
                grid: r)),
            Case(name: "l2norm_rows", job: .row(
                .l2normRows, [.changes(fill(d * r, seed: 15))], rows,
                grid: r)),
            Case(name: "l2norm_rows_batch", job: .row(
                .l2normRowsBatch, [.changes(fill(toks * stride, seed: 16))],
                [.int(d), .int(perTok), .int(stride), .real(eps)],
                grid: toks * perTok)),
            Case(name: "vit_layernorm", job: .row(
                .vitLayernorm,
                [.reads(fill(lnRows * lnN, seed: 17)),
                 .reads(fill(lnN, seed: 18)), .reads(fill(lnN, seed: 19)),
                 .room(lnRows * lnN)], [.int(lnN), .real(eps)],
                grid: lnRows)),
        ]
    }

    private static func ropes() -> [Case] {
        let hd = 128, nH = 2, nBat = 3, vN = 4
        let size = hd * nH
        func spun(_ name: String, _ kernel: Kernel, _ rows: Int,
                  _ seed: UInt64, _ turned: Int, _ base: Float,
                  _ rest: [LabField], more: [LabFeed] = []) -> Case {
            Case(name: name, job: .row(
                kernel, [.changes(fill(rows * size, seed: seed))] + more,
                [.int(hd), .int(nH), .int(turned), .real(base)] + rest,
                grid: rows * nH * (turned == 64 ? 32 : 16)))
        }
        func tower(_ name: String, _ kernel: Kernel,
                   _ seed: UInt64) -> Case {
            Case(name: name, job: .row(
                kernel,
                [.changes(fill(vN * size, seed: seed)),
                 .reads(fill(vN * hd, seed: 26)),
                 .reads(fill(vN * hd, seed: 27))],
                [.int(size), .int(0), .int(hd), .int(nH), .int(vN)],
                grid: vN * nH * (hd / 2)))
        }
        let pos3: [Int32] = (0..<nBat).flatMap { n -> [Int32] in
            let at = Int32(n)
            return [at + 1, at + 4, at + 9]
        }
        return [
            spun("rope_neox", .ropeNeox, 1, 20, 64, 1e6, [.int(37)]),
            spun("rope_batch", .ropeBatch, nBat, 21, 64, 1e6,
                 [.int(5), .int(nBat)]),
            spun("rope_gemma", .ropeGemma, 1, 22, 16, 1e4, [.int(37)]),
            spun("rope_gemma_batch", .ropeGemmaBatch, nBat, 23, 16, 1e4,
                 [.int(5), .int(nBat)]),
            spun("rope_mrope_batch", .ropeMropeBatch, nBat, 24, 64, 1e6,
                 [.int(nBat)], more: [.ints(pos3)]),
            tower("vit_rope", .vitRope, 25),
            tower("gemma_vit_rope", .gemmaVitRope, 28),
        ]
    }

    private static func products(_ g: GGUF) -> [Case] {
        var out: [Case] = []
        for ty in [GGUFType.q2_0, .q2_64, .q4_0, .q8_0, .bf16, .f32]
            + QwenMetalSelfTest.gemvTypes {
            if let w = matrix(g, ty) {
                let K = w.dims[0]
                out.append(Case(name: "gemv_\(ty)", job: .multiply(
                    .gemv, w, x: fill(K, seed: 30), columns: 1)))
                for n in ty == .bf16 || ty == .f32 ? [] : [8, 33] {
                    out.append(Case(name: "gemm_\(ty)_n\(n)", job: .multiply(
                        .gemm, w, x: fill(n * K, seed: 31), columns: n)))
                }
            }
        }
        return out
    }

    private static func folds(_ g: GGUF, _ blocks: [Int]) -> [Case] {
        let rows = 3
        var out: [Case] = []
        for block in blocks {
            for inverse in [false, true] {
                let K = 2 * block
                out.append(Case(
                    name: "hadamard_\(block)" + (inverse ? "_inv" : ""),
                    job: .hadamard(x: fill(rows * K, seed: 70), width: K,
                                   block: block, signs: signs(K, seed: 71),
                                   inverse: inverse)))
            }
        }
        if let w = vector(g, .f32) {
            let n = min(w.dims[0], 2048) / 512 * 512
            for add in [false, true] where KernelLab.fuses(n) {
                out.append(Case(
                    name: (add ? "add_" : "") + "rmsnorm_had_512",
                    job: .norm(x: fill(rows * n, seed: 74),
                               plus: add ? fill(rows * n, seed: 75) : nil,
                               weight: w, signs: signs(n, seed: 73),
                               rows: rows, eps: eps, fused: true),
                    out: 1))
            }
        }
        out.append(Case(name: "hadamard_group", job: .grouped(
            x: fill(3 * 128 * 16 * 2, seed: 72), hd: 128, nk: 16, rep: 2)))
        return out
    }

    private static func heads() -> [Case] {
        var out: [Case] = []
        for hd in [256, 512] {
            let nH = 2, T = 40, nq = 5
            let src = fill(2 * T * hd, seed: 40)
            func job(_ q: [Float], _ gate: [Float],
                     _ reach: AttendReach) -> KernelJob {
                .attend(hd: hd, heads: nH, page: 8, k: Array(src[..<(T * hd)]),
                        v: Array(src[(T * hd)...]), q: q, gate: gate,
                        scale: 0.125, reach)
            }
            for (lo, gated) in [(0, 0), (12, 1)] {
                out.append(Case(
                    name: "attn_head_hd\(hd)_lo\(lo)_g\(gated)",
                    job: job(fill(hd * nH, seed: 42), fill(hd * nH, seed: 41),
                             .one(lo: lo, gated: gated == 1))))
            }
            for (basePos, window) in [(0, 0), (17, 16)] {
                out.append(Case(
                    name: "attn_batch_hd\(hd)_p\(basePos)_w\(window)",
                    job: job(fill(nq * hd * nH, seed: 44),
                             fill(nq * hd * nH, seed: 43),
                             .batch(base: basePos, rows: nq, window: window,
                                    blocks: nil, matrix: true))))
            }
        }
        return out
    }

    private static func towers(_ g: GGUF) throws -> [Case] {
        let aN = 40, vHd = 64, vHeads = 2
        let vE = vHd * vHeads
        var out = [Case(name: "vit_attn", job: .row(
            .vitAttn, [.reads(fill(aN * 3 * vE, seed: 50)), .room(aN * vE)],
            [.int(aN), .int(vE), .int(vHd), .int(vHeads), .real(0.125)],
            grid: (aN + 15) / 16, high: vHeads,
            tgmem: (2 * 32 + 16) * vHd * 4))]
        if let a = try Family.audio(g) {
            let an = 4 * a.chunk, ae = a.width
            out.append(Case(name: "gemma_audio_attn", job: .row(
                .gemmaAudioAttn,
                [.reads(fill(an * ae, seed: 51)),
                 .reads(fill(an * ae, seed: 52)),
                 .reads(fill(an * ae, seed: 53)),
                 .reads(fill(a.context * ae, seed: 54)), .room(an * ae)],
                [.int(an), .int(ae), .int(a.heads), .int(a.headDim),
                 .int(a.chunk), .int(a.context), .int(a.past),
                 .real(a.logitCap)], grid: an * a.heads)))
        }
        return out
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
