import Foundation
import Testing
@testable import LLM

struct MatrixKernelTests {

    private func source(_ name: String) throws -> String {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("metal/\(name)")
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func emitted(_ text: String) -> [String] {
        var out: [String] = []
        for line in text.split(separator: "\n") {
            let s = line.trimmingCharacters(in: .whitespaces)
            if s.hasPrefix("GEMM_MM_KERNEL("),
               let open = s.firstIndex(of: "("),
               let comma = s.firstIndex(of: ",") {
                out.append(String(s[s.index(after: open) ..< comma])
                    .trimmingCharacters(in: .whitespaces))
            }
        }
        return out
    }

    @Test func everyMatrixKernelIsSkippedWithoutMatrixUnits() throws {
        var names = try emitted(source("Kernels.metal"))
        names += ["attn_batch_h128_mm", "attn_batch_h256_mm",
                  "attn_batch_h512_mm", "f16w_gemm_mm", "iq_gemm_mm_h"]
        #expect(names.count > 20)
        for name in names {
            #expect(MetalContext.needsMatrixUnits(name),
                    "\(name) would be built on a GPU without matrix units")
        }
    }

    @Test func aLightModelDraftsNothingOnAnApple10GPU() {
        let light = 3 << 30
        let heavy = 7 << 30
        #expect(MetalContext.drafts(apple9: true, apple10: false,
                                    bytes: light))
        #expect(!MetalContext.drafts(apple9: true, apple10: true,
                                     bytes: light))
        #expect(MetalContext.drafts(apple9: true, apple10: true,
                                    bytes: heavy))
        #expect(!MetalContext.drafts(apple9: false, apple10: false,
                                     bytes: heavy))
    }

    private static let matrixMarks = [
        "simdgroup_float8x8", "simdgroup_half8x8", "gemm_mm_impl",
        "gemm_mm64_impl", "simd_mm_slice", "iq_gemm_impl",
        "attn_batch_mm_impl",
    ]

    private func matrixKernels(_ text: String) -> [String] {
        var out: [String] = []
        for chunk in text.components(separatedBy: "kernel void ").dropFirst() {
            let name = String(chunk.prefix { c in c != "(" })
                .trimmingCharacters(in: .whitespaces)
            let body = chunk.components(separatedBy: "\n}\n")[0]
            let uses = MatrixKernelTests.matrixMarks.contains { mark in
                body.contains(mark)
            }
            if uses && name != "NAME" { out.append(name) }
        }
        return out
    }

    @Test func everyKernelThatReachesMatrixUnitsIsSkipped() throws {
        let names = try matrixKernels(source("Kernels.metal"))
            + matrixKernels(source("PTQ1.h"))
        #expect(names.contains("ptq1_0_gemm_mm64_h"))
        #expect(names.contains("iq_gemm_mm_h"))
        for name in names {
            #expect(MetalContext.needsMatrixUnits(name),
                    "\(name) would be built on a GPU without matrix units")
        }
    }

    @Test func plainSimdKernelsAreNotSkipped() {
        for name in ["q2_0_gemv", "rmsnorm", "attn_paged", "gdn_scan_batch",
                     "silu_mul", "rope", "embed_batch", "hadamard_512",
                     "rmsnorm_had_512", "add_rmsnorm_had_512",
                     "hadamard_4096_inv", "q2_64_gemv", "q2_64_embed_batch",
                     "q2_64_gemm_nb_r3", "ptq1_0_gemv", "ptq1_0_gemm_nb_r5",
                     "gdn_scan_batch_k4", "rope_mrope_batch"] {
            #expect(!MetalContext.needsMatrixUnits(name))
        }
    }
}
