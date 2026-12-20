import Foundation
import LLM
import Metal

package enum QwenMetalKernelBench {

    private static func capture(_ lab: KernelLab) -> String {
        var note = ""
        if let path = Flags.value("gpu-capture"), !path.isEmpty {
            let mgr = MTLCaptureManager.shared()
            let d = MTLCaptureDescriptor()
            d.captureObject = lab.queue
            if mgr.supportsDestination(.gpuTraceDocument) {
                d.destination = .gpuTraceDocument
                d.outputURL = URL(fileURLWithPath: path)
                try? FileManager.default.removeItem(atPath: path)
                do {
                    try mgr.startCapture(with: d)
                    note = "capturing to \(path)\n"
                } catch {
                    note = "capture refused: \(error)\n"
                }
            } else {
                note = "this device cannot write a .gputrace document; set "
                    + "MTL_CAPTURE_ENABLED=1\n"
            }
        }
        return note
    }

    package static func run(ggufPath: String) throws -> String {
        let gguf = try GGUF(path: ggufPath)
        let lab = try KernelLab(gguf, towers: false)
        let capNote = capture(lab)
        let arch = Family.architecture(ggufPath)
        let nLayer = gguf.int(arch + ".block_count") ?? 0
        var picks: [(String, GGUFTensor)] = []
        for name in ["blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
                     "blk.0.attn_qkv.weight", "blk.0.attn_q.weight",
                     "blk.0.ssm_out.weight", "blk.0.ssm_alpha.weight",
                     "per_layer_model_proj.weight",
                     "blk.\(nLayer).ffn_down.weight",
                     "blk.\(nLayer).attn_q.weight"] {
            if let t = gguf.maybe(name) { picks.append((name, t)) }
        }
        let head = gguf.maybe("output.weight")
            ?? gguf.maybe("token_embd.weight")
        if let head {
            picks.append(("lm_head", head))
        }
        if let only = Flags.value("gpu-capture-only"), !only.isEmpty {
            picks = picks.filter { p in p.0.contains(only) }
        }
        var out = "kernel bench: "
            + URL(fileURLWithPath: ggufPath).lastPathComponent + "\n"
        out += pad("tensor", 24) + pad("kernel", 10) + pad("N", 6)
            + pad("ms", 10) + pad("GB/s", 8) + "GFLOPS\n"
        for (name, t) in picks { out += table(lab, name, t) }
        out += occupancy(lab)
        if !capNote.isEmpty {
            MTLCaptureManager.shared().stopCapture()
            out += "\n" + capNote
        }
        return out
    }

    private static let packed: Set<GGUFType> = [
        .q2_0, .q2_64, .q4_0, .q8_0, .f16, .bf16, .f32,
    ]

    private static let blocked =
        Set(QwenMetalSelfTest.gemvTypes).subtracting([.iq4_nl])

    private static func table(_ lab: KernelLab, _ name: String,
                              _ t: GGUFTensor) -> String {
        let k = t.dims[0], m = t.dims[1]
        let wide = 512
        let x = seeded(wide * k)
        var out = ""
        _ = time(lab, t, x, n: 1, .gemv)
        for n in [1, 2, 3, 4, 5, 32, 128, wide] {
            for kind in ["auto", "tile"] where n <= 5 || kind == "tile"
                || !blocked.contains(t.type) {
                let product: Product = kind == "tile" ? .tile
                    : (n == 1 ? .gemv : .gemm)
                let ms = time(lab, t, x, n: n, product)
                if ms > 0 {
                    let gbs = Double(t.byteCount) / (ms / 1000) / 1e9
                    let flops = 2.0 * Double(k) * Double(m) * Double(n)
                        / (ms / 1000) / 1e9
                    out += pad(name, 24) + pad(kind, 10) + pad("\(n)", 6)
                        + pad(String(format: "%.3f", ms), 10)
                        + pad(String(format: "%.1f", gbs), 8)
                        + String(format: "%.0f", flops) + "\n"
                }
            }
        }
        return out
    }

    private static func occupancy(_ lab: KernelLab) -> String {
        var out = "\nregister pressure (maxThreads/threadgroup, "
            + "1024 = uncontended)\n"
        var names = ["q4_0_gemv", "q4_k_gemv", "iq1_s_gemv",
                     "iq3_xxs_gemv", "iq_gemm_mm_h", "q4_k_gemm_mm_h",
                     "q6_k_gemm_mm_h", "q8_0_gemm_mm_h"]
        for r in 2...5 { names.append("q4_0_gemm_nb_r\(r)") }
        for shape in ["r2s1", "r2s8", "r3s1", "r3s8", "r4s8", "r5s8"] {
            names.append("q4_k_gemm_nb_" + shape)
            names.append("q8_0_gemm_nb_" + shape)
        }
        for n in names {
            if let most = lab.threads(of: n) {
                out += pad(n, 24) + "\(most)\n"
            }
        }
        return out
    }

    private static func pad(_ s: String, _ n: Int) -> String {
        s.count >= n ? s : s + String(repeating: " ", count: n - s.count)
    }

    private static func seeded(_ n: Int) -> [Float] {
        var s: UInt64 = 0x2545_F491_4F6C_DD1D
        return (0 ..< n).map { _ in
            s ^= s << 13; s ^= s >> 7; s ^= s << 17
            return Float(Int32(truncatingIfNeeded: s)) / 2.147e9
        }
    }

    private static func time(_ lab: KernelLab, _ t: GGUFTensor, _ x: [Float],
                             n: Int, _ product: Product) -> Double {
        let tiled = packed.contains(t.type) || blocked.contains(t.type)
        var out = -1.0
        if product != .tile || tiled {
            let ran = lab.run(
                .multiply(product, t, x: Array(x.prefix(n * t.dims[0])),
                          columns: n),
                times: 20, rounds: 3)
            if ran.seconds.isFinite { out = ran.seconds * 1000 }
        }
        return out
    }
}
