import Foundation
import LLM

package enum QwenMetalSelfTest {

    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        var m: Float = 0
        for i in 0..<min(a.count, b.count) { m = max(m, abs(a[i] - b[i])) }
        return m
    }

    private static func relDiff(_ a: [Float], _ b: [Float]) -> Float {
        let d = maxAbsDiff(a, b)
        let mag = b.reduce(Float(0)) { peak, v in max(peak, abs(v)) }
        return mag > 0 ? d / mag : d
    }

    private static func signs(_ n: Int, seed: UInt64) -> [Float] {
        MetalGolden.fill(n, seed: seed).map { v in v < 0 ? Float(-1) : 1 }
    }

    private static func columns(_ k: Int, _ n: Int, seed: Int) -> [Float] {
        (0..<n).flatMap { c in MetalGolden.fill(k, seed: UInt64(c + seed)) }
    }

    private static func seen(_ lab: KernelLab, _ job: KernelJob,
                             _ name: String) -> [[Float]] {
        let ran = lab.run(job)
        precondition(ran.fault == nil, "\(name): \(ran.fault!)")
        return ran.outs
    }

    package static func run(ggufPath: String) throws -> String {
        let model = try QwenModel(path: ggufPath)
        let facts = model.facts
        let file = facts.file
        let lab = try KernelLab(file, towers: false)
        func step(_ s: String) { print(s); fflush(stdout) }
        let hd = facts.headDim
        step("device.maxThreadgroupMemoryLength="
            + "\(lab.facts.threadgroupBytes)  "
            + "attn tgmem=\((5 * hd + 8) * 4)B (hd=\(hd), constant in T)")
        step("weights in \(lab.facts.windowMB.count) windows "
            + "\(lab.facts.windowMB) MB, GPU caps one at "
            + "\(lab.facts.bufferBytes / 1_048_576) MB")
        step(checkGemv(file, lab))
        step(checkGemm(file, lab))
        step(checkNarrow(file, lab))
        step(checkDenseTile(file, lab))
        step(checkGemvTypes(file, lab))
        step(checkVisionBlocks(lab))
        step(checkDequant(file, lab))
        step(checkHadamard(lab))
        step(checkGrouping(lab))
        step(checkNormHadamard(file, lab))
        if let fold = facts.fold { step("hadamard fold: " + fold) }
        step(try checkForward(model))
        step(try checkDecode(model))
        step(checkBookmark(model))
        step(try checkBatchedPrefill(model))
        step(try checkLongContext(model))
        step(try checkMetalPaged(model))
        step(try checkMetalBookmark(model))
        step(try checkCeiling(model))
        return "done"
    }

    private static func report(_ title: String, _ lines: [String],
                               _ failed: Int) -> String {
        "\(title) \(lines.count - failed)/\(lines.count)  "
            + (failed == 0 ? "PASS" : "FAIL")
            + (lines.isEmpty ? "" : "\n" + lines.joined(separator: "\n"))
    }

    private static func prefilled(_ e: QwenMetalEngine, _ ids: [Int32],
                                  chunk: Int) -> Int32 {
        e.look(.prefill(ids, chunk: chunk))!.ids[0]
    }

    private static func pair(_ model: QwenModel, _ ids: [Int32], _ n: Int,
                             pageP: Int = 512, chunk: Int? = nil) throws
        -> (metal: [Int32], simd: [Int32], match: Int) {
        let mEng = try QwenMetalEngine(model, pageP: pageP)
        let sEng = QwenEngine(model)
        mEng.reset(); sEng.reset()
        var mCur = chunk.map { c in prefilled(mEng, ids, chunk: c) }
            ?? mEng.extend(ids)
        var sCur = sEng.extend(ids)
        var mSeq: [Int32] = [], sSeq: [Int32] = []
        for _ in 0..<n {
            mSeq.append(mCur); sSeq.append(sCur)
            mCur = mEng.decode(mCur); sCur = sEng.decode(sCur)
        }
        return (mSeq, sSeq, zip(mSeq, sSeq).filter { a, b in a == b }.count)
    }

    private static func checkBatchedPrefill(_ model: QwenModel) throws
        -> String {
        var lines: [String] = []
        var failed = 0
        for chunk in [4, 3] {
            let r = try prefillCase(model, chunk: chunk)
            lines.append("  " + r.0)
            if !r.1 { failed += 1 }
        }
        return report("batched prefill", lines, failed)
    }

    private static func prefillCase(_ model: QwenModel, chunk: Int) throws
        -> (String, Bool) {
        let ids: [Int32] = [9707, 11, 264, 1879, 374, 13, 264, 2100, 1110, 320]
        let n = 8
        let last = ids.count % chunk == 0 ? chunk : ids.count % chunk
        let r = try pair(model, ids, n, chunk: chunk)
        return (String(format: "chunk %d, last %d  %d/%d match  %@", chunk,
                       last, r.match, n, r.match == n ? "PASS" : "FAIL")
                + "\n    metal=\(r.metal)\n    simd =\(r.simd)",
                r.match == n)
    }

    private static func spread(_ count: Int) -> [Int32] {
        (0..<count).map { i in Int32(100 + (i * 37) % 900) }
    }

    private static func checkLongContext(_ model: QwenModel) throws -> String {
        let n = 6
        let r = try pair(model, spread(150), n, chunk: 48)
        return "long-context (150 prefill, chunk 48) \(r.match)/\(n) match  "
            + (r.match == n ? "PASS" : "FAIL")
            + "\n  metal=\(r.metal)\n  simd =\(r.simd)"
    }

    private static func checkCeiling(_ model: QwenModel) throws -> String {
        let count = 9000
        let mEng = try QwenMetalEngine(model)
        mEng.reset()
        let tok = prefilled(mEng, spread(count), chunk: 512)
        _ = mEng.decode(tok)
        return "ceiling: prefilled \(count) positions + decoded past the old "
            + "~8160 cap  PASS"
    }

    private static func checkMetalPaged(_ model: QwenModel) throws -> String {
        let n = 12
        let r = try pair(model, [9707, 11, 264, 1879, 374], n, pageP: 4)
        return "metal paged P=4 \(r.match)/\(n) match  "
            + (r.match == n ? "PASS" : "FAIL")
    }

    private static func path<E: Loom>(_ e: E, _ ids: [Int32]) -> [Int32] {
        var out: [Int32] = []
        var cur = e.extend(ids)
        for _ in 0..<5 { out.append(cur); cur = e.decode(cur) }
        return out
    }

    private static func checkMetalBookmark(_ model: QwenModel) throws -> String {
        let e = try QwenMetalEngine(model, pageP: 4)
        e.reset()
        _ = e.extend([9707, 11, 264, 1879, 374, 13])
        let mark = e.bookmark()
        let a = path(e, [264, 1879])
        e.restore(mark)
        let b = path(e, [264, 1879])
        return "metal bookmark replay  \(a == b ? "identical" : "DIVERGED")"
            + "  \(a == b ? "PASS" : "FAIL")"
    }

    private static func checkBookmark(_ model: QwenModel) -> String {
        let e = QwenEngine(model)
        e.reset()
        _ = e.extend([9707, 11, 264])
        let mark = e.bookmark()
        let a = path(e, [1879, 374])
        e.restore(mark)
        let b = path(e, [1879, 374])
        let tag = a == b ? "PASS" : "FAIL"
        return "bookmark restore replay  \(a == b ? "identical" : "DIVERGED")"
            + "  \(tag)\n  a=\(a)\n  b=\(b)"
    }

    private static func checkForward(_ model: QwenModel) throws -> String {
        let mEng = try QwenMetalEngine(model)
        let sEng = QwenEngine(model)
        let tok = 9707
        mEng.reset()
        let got = mEng.look(.hidden(Int32(tok)))!
        let ml = Vectors.argmax(got.logits[0])
        sEng.reset()
        let sh = sEng.forward(token: tok, pos: 0)
        let sl = Vectors.argmax(sEng.logits(sh))
        let dh = maxAbsDiff(got.hidden, sh)
        let tag = dh < 5e-2 && ml == sl ? "PASS" : "FAIL"
        return "forward tok=\(tok)  hiddenMaxDiff=\(dh)  "
            + "argmax metal=\(ml) simd=\(sl)  \(tag)"
    }

    private static func checkDecode(_ model: QwenModel) throws -> String {
        let n = 12
        let r = try pair(model, [9707, 11, 264, 1879, 374], n)
        return "decode \(r.match)/\(n) greedy tokens match  "
            + (r.match == n ? "PASS" : "FAIL")
            + "\n  metal=\(r.metal)\n  simd =\(r.simd)"
    }

    private static func checkVisionBlocks(_ lab: KernelLab) -> String {
        var lines: [String] = []
        var failed = 0
        for basePos in [0, 8] {
            for window in [0, 12] {
                let r = visionCase(lab, basePos: basePos, window: window)
                lines.append("  " + r.0)
                if !r.1 { failed += 1 }
            }
        }
        return "vision blocks (2 blocks + text in one chunk)  "
            + (failed == 0 ? "PASS" : "FAIL (\(failed))") + "\n"
            + lines.joined(separator: "\n")
    }

    private static func visionCase(_ lab: KernelLab, basePos: Int,
                                   window: Int) -> (String, Bool) {
        let hd = 256, nH = 2, N = 37
        let scale: Float = 0.125
        let T = basePos + N
        let src = MetalGolden.fill(2 * T * hd, seed: 60).map { v in
            Float(Float16(v))
        }
        let k = Array(src[..<(T * hd)]), v = Array(src[(T * hd)...])
        let q = MetalGolden.fill(N * nH * hd, seed: 61)
        let rows = blockRows(N, basePos, [(2, 14), (15, 31)])
        let want = attendRef(q, k, v, rows, basePos: basePos, N: N, nH: nH,
                             hd: hd, window: window, scale: scale)
        func run(_ blocks: [(Int, Int)]?, _ matrix: Bool) -> [Float] {
            seen(lab, .attend(
                hd: hd, heads: nH, page: 8, k: k, v: v, q: q,
                gate: [Float](repeating: 0, count: q.count), scale: scale,
                .batch(base: basePos, rows: N, window: window,
                       blocks: blocks, matrix: matrix)), "attn_batch")[0]
        }
        let units = lab.facts.matrixUnits
        let scalar = relDiff(run(rows, false), want)
        let mm = units ? relDiff(run(rows, true), want) : 0
        let blind = relDiff(run(nil, units), want)
        let ok = scalar < 1e-4 && mm < 1e-2 && blind > 0.1
        return (String(format:
            "p%-2d w%-2d  scalar %.2e  matrix %.2e  no-table %.2e  %@",
            basePos, window, scalar, mm, blind, ok ? "PASS" : "FAIL"), ok)
    }

    private static func blockRows(_ N: Int, _ basePos: Int,
                                  _ runs: [(Int, Int)]) -> [(Int, Int)] {
        var out = [(Int, Int)](repeating: (0, 0), count: N)
        for r in runs {
            for j in r.0..<r.1 { out[j] = (basePos + r.0, basePos + r.1) }
        }
        return out
    }

    private static func attendRef(_ q: [Float], _ k: [Float], _ v: [Float],
                                  _ blocks: [(Int, Int)], basePos: Int,
                                  N: Int, nH: Int, hd: Int, window: Int,
                                  scale: Float) -> [Float] {
        var out = [Float](repeating: 0, count: N * nH * hd)
        for n in 0..<N {
            let p = basePos + n
            let t = p + 1
            let lo = window == 0 || t <= window ? 0 : t - window
            let b = blocks[n]
            let hi = p >= b.0 && p < b.1 ? max(t, b.1) : t
            for h in 0..<nH {
                let row = attendOne(q, (n * nH + h) * hd, k, v, hd, lo, hi,
                                    scale)
                for i in 0..<hd { out[(n * nH + h) * hd + i] = row[i] }
            }
        }
        return out
    }

    private static func attendOne(_ q: [Float], _ qo: Int, _ k: [Float],
                                  _ v: [Float], _ hd: Int, _ lo: Int,
                                  _ hi: Int, _ scale: Float) -> [Float] {
        var s = [Float](repeating: 0, count: hi - lo)
        var top = -Float.greatestFiniteMagnitude
        for t in lo..<hi {
            s[t - lo] = dot(q, qo, k, t * hd, hd) * scale
            top = max(top, s[t - lo])
        }
        var sum: Float = 0
        for i in 0..<s.count {
            s[i] = expf(s[i] - top)
            sum += s[i]
        }
        var out = [Float](repeating: 0, count: hd)
        for t in lo..<hi { axpy(s[t - lo] / sum, v, t * hd, &out, hd) }
        return out
    }

    private static func dot(_ a: [Float], _ ao: Int, _ b: [Float], _ bo: Int,
                            _ n: Int) -> Float {
        var s: Float = 0
        for i in 0..<n { s += a[ao + i] * b[bo + i] }
        return s
    }

    private static func axpy(_ w: Float, _ src: [Float], _ so: Int,
                             _ dst: inout [Float], _ n: Int) {
        for i in 0..<n { dst[i] += w * src[so + i] }
    }

    private static func checkGemm(_ file: GGUF, _ lab: KernelLab) -> String {
        let more = [GGUFType.q5k, .q6k, .iq4_xs, .q3k, .iq2_s, .iq3_xxs,
                    .iq3_s, .iq2_xxs, .iq2_xs, .iq1_s, .iq1_m]
            .compactMap { ty in widest(file, ty) }
        let n = lab.facts.narrowMax + 28
        var lines: [String] = []
        var failed = 0
        for w in [file.maybe("blk.0.ffn_gate.weight")!] + more {
            let k = w.dims[0], m = w.dims[1]
            let job = KernelJob.multiply(.gemm, w, x: columns(k, n, seed: 10),
                                         columns: n)
            let rel = relDiff(seen(lab, job, "gemm")[0],
                              KernelLab.oracle(job))
            let ok = rel < 2e-3
            if !ok { failed += 1 }
            lines.append("  " + String(
                format: "%@ [%d,%d]@[%d,%d]  rel %.2e  %@", "\(w.type)", n, k,
                k, m, rel, ok ? "PASS" : "FAIL"))
        }
        return report("gemm tile vs Swift oracle", lines, failed)
    }

    private static func twoWays(_ lab: KernelLab, _ w: GGUFTensor, _ n: Int,
                                seed: Int, _ name: String) -> Float {
        let x = columns(w.dims[0], n, seed: seed)
        return relDiff(
            seen(lab, .multiply(.gemm, w, x: x, columns: n), name)[0],
            seen(lab, .multiply(.gemv, w, x: x, columns: n), name)[0])
    }

    private static func line(_ ty: GGUFType, _ n: Int, _ w: GGUFTensor,
                             _ rel: Float, _ ok: Bool) -> String {
        String(format: "  %@ N=%d [%d,%d]  rel %.2e  %@", "\(ty)", n,
               w.dims[0], w.dims[1], rel, ok ? "PASS" : "FAIL")
    }

    private static func checkNarrow(_ file: GGUF, _ lab: KernelLab) -> String {
        var lines: [String] = []
        var failed = 0
        for ty in [GGUFType.q4_0, .q2_0, .q2_64, .ptq1_0] + gemvTypes {
            if let w = widest(file, ty) {
                for n in 2...lab.facts.narrowMax {
                    let rel = twoWays(lab, w, n, seed: 70, "narrow")
                    let ok = rel < 1e-5
                    if !ok { failed += 1 }
                    lines.append(line(ty, n, w, rel, ok))
                }
            }
        }
        return report("narrow gemm vs gemv", lines, failed)
    }

    private static func checkDenseTile(_ file: GGUF,
                                       _ lab: KernelLab) -> String {
        var lines: [String] = []
        var failed = 0
        let n = lab.facts.narrowMax + 28
        for ty in [GGUFType.f16, .bf16, .f32] {
            if let w = widest(file, ty), w.dims[0] % 32 == 0 {
                let rel = twoWays(lab, w, n, seed: 90, "dense tile")
                let ok = rel < 2e-3
                if !ok { failed += 1 }
                lines.append(line(ty, n, w, rel, ok))
            }
        }
        return report("dense tile vs gemv", lines, failed)
    }

    private static func widest(_ file: GGUF, _ ty: GGUFType) -> GGUFTensor? {
        var out: GGUFTensor? = nil
        for name in file.tensors.keys.sorted() {
            let t = file.tensors[name]!
            if t.type == ty && t.dims.count == 2 && t.dims[0] % 128 == 0
                && (out == nil || t.dims[1] > out!.dims[1]) {
                out = t
            }
        }
        return out
    }

    static let gemvTypes: [GGUFType] = [
        .q4k, .q5k, .q6k, .q2k, .q3k, .iq1_s, .iq1_m, .iq2_xxs,
        .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq4_xs, .iq4_nl,
    ]

    private static func checkGemvTypes(_ file: GGUF,
                                       _ lab: KernelLab) -> String {
        var lines: [String] = []
        var failed = 0
        for ty in gemvTypes {
            if let w = widest(file, ty) {
                let job = KernelJob.multiply(
                    .gemv, w, x: MetalGolden.fill(w.dims[0], seed: 21),
                    columns: 1)
                let rel = relDiff(seen(lab, job, "gemv")[0],
                                  KernelLab.oracle(job))
                let ok = rel < 1e-4
                if !ok { failed += 1 }
                lines.append(String(format: "  %@ [%d,%d]  rel %.2e  %@",
                                    "\(ty)", w.dims[0], w.dims[1], rel,
                                    ok ? "PASS" : "FAIL"))
            }
        }
        return report("gemv vs Swift oracle, per type", lines, failed)
    }

    private static func checkGemv(_ file: GGUF, _ lab: KernelLab) -> String {
        let w = file.maybe("blk.0.ffn_gate.weight")!
        let k = w.dims[0], m = w.dims[1]
        let job = KernelJob.multiply(
            .gemv, w, x: MetalGolden.fill(k, seed: 1), columns: 1)
        let ref = KernelLab.oracle(job)
        let gpu = seen(lab, job, "gemv")[0]
        let d = maxAbsDiff(ref, gpu)
        let rel = relDiff(gpu, ref)
        let tag = rel < 1e-4 ? "PASS" : "FAIL"
        return "gemv ffn_gate[\(k),\(m)]  maxAbsDiff=\(d)  rel=\(rel)  \(tag)"
    }

    private static func checkHadamard(_ lab: KernelLab) -> String {
        var lines: [String] = []
        var failed = 0
        for block in lab.facts.hadamardBlocks {
            for rows in [1, 3, 37] {
                for inverse in [false, true] {
                    let K = 2 * block
                    let job = KernelJob.hadamard(
                        x: MetalGolden.fill(rows * K,
                                            seed: UInt64(80 + block + rows)),
                        width: K, block: block, signs: signs(K, seed: 81),
                        inverse: inverse)
                    let rel = relDiff(seen(lab, job, "hadamard")[0],
                                      KernelLab.oracle(job))
                    let ok = rel < 1e-5
                    if !ok { failed += 1 }
                    lines.append(String(
                        format: "  block %d rows %d %@  rel %.2e  %@", block,
                        rows, inverse ? "inverse" : "forward", rel,
                        ok ? "PASS" : "FAIL"))
                }
            }
        }
        return report("hadamard vs Swift oracle", lines, failed)
    }

    private static func checkNormHadamard(_ file: GGUF,
                                          _ lab: KernelLab) -> String {
        let w = file.maybe("blk.0.attn_norm.weight")!
        var lines: [String] = []
        var failed = 0
        if KernelLab.fuses(w.dims[0]) {
            for rows in [1, 3] {
                for add in [false, true] {
                    let rel = normHadamardCase(lab, w, rows: rows, add: add)
                    let ok = rel < 1e-5
                    if !ok { failed += 1 }
                    lines.append(String(
                        format: "  rows %d %@  rel %.2e  %@", rows,
                        add ? "add+norm" : "norm", rel, ok ? "PASS" : "FAIL"))
                }
            }
        }
        return report("fused norm+hadamard vs the two kernels", lines, failed)
            + (lines.isEmpty ? " (width \(w.dims[0]) not fusable)" : "")
    }

    private static func normHadamardCase(_ lab: KernelLab, _ w: GGUFTensor,
                                         rows: Int, add: Bool) -> Float {
        let n = w.dims[0]
        func outs(_ fused: Bool) -> [[Float]] {
            seen(lab, .norm(
                x: MetalGolden.fill(rows * n, seed: 86),
                plus: add ? MetalGolden.fill(rows * n, seed: 87) : nil,
                weight: w, signs: signs(n, seed: 88), rows: rows, eps: 1e-6,
                fused: fused), "rmsnorm_had_512")
        }
        return zip(outs(true), outs(false)).map { a, b in relDiff(a, b) }
            .max()!
    }

    private static func checkGrouping(_ lab: KernelLab) -> String {
        let width = 128 * 16 * 2, rows = 3
        let x = MetalGolden.fill(rows * width, seed: 85)
        let job = KernelJob.grouped(x: x, hd: 128, nk: 16, rep: 2)
        let got = seen(lab, job, "hadamard_group")[0]
        let ok = got == KernelLab.oracle(job) && got != x
        return "hadamard_group vs Swift oracle, \(rows) rows of \(width)  "
            + (ok ? "PASS" : "FAIL")
    }

    private static func checkDequant(_ file: GGUF, _ lab: KernelLab) -> String {
        let t = file.maybe("token_embd.weight")!
        let job = KernelJob.dequant(t, row: 100)
        let d = maxAbsDiff(KernelLab.oracle(job),
                           seen(lab, job, "dequant")[0])
        let tag = d < 1e-4 ? "PASS" : "FAIL"
        return "dequant tok_embd row[\(t.dims[0])]  maxAbsDiff=\(d)  \(tag)"
    }
}
