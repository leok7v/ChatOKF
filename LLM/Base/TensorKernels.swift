import Foundation
import Metal

enum TensorKernels {

    static let rows = 64
    static let columns = 128
    static let narrow = 32
    static let narrowed = "_narrow"
    static let depth = 32
    static let simdgroups = 4

    static let types: [GGUFType] = [.ptq1_0, .q4_0, .q2_0, .q8_0, .nvfp4]

    static var threadgroupBytes: Int {
        rows * depth * MemoryLayout<Float16>.stride
    }

    static func name(_ t: GGUFType) -> String? {
        types.contains(t)
            ? MetalEnc.kernelPrefix[t].map { p in p + "_gemm_tensor" } : nil
    }

    static func wanted(_ device: MTLDevice) -> Bool {
        var out = false
        if #available(macOS 26.0, iOS 26.0, *) {
            out = Flags.on("tensor") && device.supportsFamily(.apple10)
        }
        return out
    }

    static func build(_ device: MTLDevice, wanted: Bool)
        -> [String: MTLComputePipelineState] {
        var out: [String: MTLComputePipelineState] = [:]
        if #available(macOS 26.0, iOS 26.0, *), wanted {
            let began = Date()
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            options.preprocessorMacros = [
                "TILE_ROWS": NSNumber(value: rows),
                "TILE_COLUMNS": NSNumber(value: columns),
                "TILE_DEPTH": NSNumber(value: depth),
                "TILE_SIMDGROUPS": NSNumber(value: simdgroups),
            ]
            do {
                let lib = try device.makeLibrary(source: source,
                                                 options: options)
                for kernel in lib.functionNames {
                    if let fn = lib.makeFunction(name: kernel) {
                        out[kernel] =
                            try device.makeComputePipelineState(function: fn)
                    }
                }
                options.preprocessorMacros?["TILE_COLUMNS"] =
                    NSNumber(value: narrow)
                let small = try device.makeLibrary(source: source,
                                                   options: options)
                let kernel = "nvfp4_gemm_tensor"
                if let fn = small.makeFunction(name: kernel) {
                    out[kernel + narrowed] =
                        try device.makeComputePipelineState(function: fn)
                }
                Diag.shared.report(.perf, String(
                    format: "[metal] %d tensor kernels in %.2fs", out.count,
                    Date().timeIntervalSince(began)))
            } catch {
                out = [:]
                Diag.shared.report("[metal] no tensor kernels: \(error)")
            }
        }
        return out
    }

    static let ptq1Decoder = """
    struct block_ptq1_0 { uchar qs[24]; uchar qh[2]; half d; };

    static inline ushort ptq1_pow3(ushort n) {
        return n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81;
    }

    static inline float4 ptq1_trit4(float4 u, float pw) {
        return floor(3.0f * pw * u) - 3.0f * floor(pw * u);
    }

    static inline float4 ptq1_u4(device const uchar * q) {
        return float4(*(device const uchar4 *) q) * (1.0f / 256.0f);
    }

    static inline void dq_ptq1_0_h(device const block_ptq1_0 * xb, short il,
                                   thread half4x4 & reg) {
        device const uchar * p = (device const uchar *) xb;
        const float d = (float) xb->d;
        float4 t[4];
        if (il < 5) {
            const float pw = (float) ptq1_pow3(il);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                t[i] = ptq1_trit4(ptq1_u4(p + 4 * i), pw);
            }
        } else if (il < 7) {
            const float p0 = (float) ptq1_pow3(2 * (il - 5));
            const float4 u0 = ptq1_u4(p + 16);
            const float4 u1 = ptq1_u4(p + 20);
            t[0] = ptq1_trit4(u0, p0);
            t[1] = ptq1_trit4(u1, p0);
            t[2] = ptq1_trit4(u0, 3.0f * p0);
            t[3] = ptq1_trit4(u1, 3.0f * p0);
        } else {
            const float4 u0 = ptq1_u4(p + 16);
            const float4 u1 = ptq1_u4(p + 20);
            const float h0 = (float) p[24] * (1.0f / 256.0f);
            const float h1 = (float) p[25] * (1.0f / 256.0f);
            const float4 h = float4(h0, h1, h0, h1);
            t[0] = ptq1_trit4(u0, 81.0f);
            t[1] = ptq1_trit4(u1, 81.0f);
            t[2] = floor(float4(3.0f, 3.0f, 9.0f, 9.0f) * h)
                 - 3.0f * floor(float4(1.0f, 1.0f, 3.0f, 3.0f) * h);
            t[3] = floor(float4(27.0f, 27.0f, 81.0f, 81.0f) * h)
                 - 3.0f * floor(float4(9.0f, 9.0f, 27.0f, 27.0f) * h);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) { reg[i] = half4((t[i] - 1.0f) * d); }
    }
    """

    static let q4Decoder = """
    struct block_q4_0 { half d; uchar qs[16]; };

    static inline void dq_q4_0_h(device const block_q4_0 * xb, short il,
                                 thread half4x4 & reg) {
        device const uchar * qs = xb->qs;
        const half d = xb->d;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                const uchar byte = qs[i * 4 + j];
                const uchar code = il == 0 ? (byte & 0x0F) : (byte >> 4);
                reg[i][j] = ((half) code - 8.0h) * d;
            }
        }
    }
    """

    static let q2Decoder = """
    struct block_q2_0 { half d; uchar qs[32]; };

    static inline void dq_q2_codes_h(device const uchar * qs, half d, short il,
                                     thread half4x4 & reg) {
        const int bo = il * 4;
        for (int i = 0; i < 4; i++) {
            const uchar b = qs[bo + i];
            reg[i][0] = ((half) ((b >> 0) & 3) - 1.0h) * d;
            reg[i][1] = ((half) ((b >> 2) & 3) - 1.0h) * d;
            reg[i][2] = ((half) ((b >> 4) & 3) - 1.0h) * d;
            reg[i][3] = ((half) ((b >> 6) & 3) - 1.0h) * d;
        }
    }

    static inline void dq_q2_0_h(device const block_q2_0 * xb, short il,
                                 thread half4x4 & reg) {
        dq_q2_codes_h(xb->qs, xb->d, il, reg);
    }
    """

    static let q8Decoder = """
    struct block_q8_0 { half d; char qs[32]; };

    static inline void dq_q8_0_h(device const block_q8_0 * xb, short il,
                                 thread half4x4 & reg) {
        device const char * qs = xb->qs;
        const half d = xb->d;
        const int bo = il * 16;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                reg[i][j] = (half) qs[bo + i * 4 + j] * d;
            }
        }
    }
    """

    static let nvfp4Decoder = """
    struct block_nvfp4 { uchar d[4]; uchar qs[32]; };

    constant half kvalues_nvfp4[16] = {
        0.0h, 1.0h, 2.0h, 3.0h, 4.0h, 6.0h, 8.0h, 12.0h,
        0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h
    };

    static inline half nvfp4_scale_h(uchar x) {
        const int e = (x >> 3) & 15;
        const float m = (float) (x & 7);
        const float raw = e == 0 ? ldexp(m, -9) : ldexp(1.0f + m / 8.0f, e - 7);
        return x == 0 || x == 0x7F ? 0.0h : (half) (raw * 0.5f);
    }

    static inline void dq_nvfp4_h(device const block_nvfp4 * xb, short il,
                                  thread half4x4 & reg) {
        device const uchar * qs = xb->qs + il * 8;
        const half d = nvfp4_scale_h(xb->d[il]);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                const uchar byte = qs[(i % 2) * 4 + j];
                const uchar code = i < 2 ? (byte & 0x0F) : (byte >> 4);
                reg[i][j] = kvalues_nvfp4[code] * d;
            }
        }
    }
    """

    static let denseDecoder = """
    struct block_f32x16 { float v[16]; };
    struct block_f16x16 { half v[16]; };

    static inline void dq_f32x16_h(device const block_f32x16 * xb, short il,
                                   thread half4x4 & reg) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) { reg[i][j] = (half) xb->v[i * 4 + j]; }
        }
    }

    static inline void dq_f16x16_h(device const block_f16x16 * xb, short il,
                                   thread half4x4 & reg) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) { reg[i][j] = xb->v[i * 4 + j]; }
        }
    }
    """

    static func dense(_ t: GGUFType) -> String? {
        t == .f32 ? "f32_gemm_tensor" : t == .f16 ? "f16_gemm_tensor" : nil
    }

    static let head = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;

    struct GemvArgs { ulong woff; uint K; uint M; };
    """

    static let tile = """
    template <typename Block, short NSUB, int QK,
              void (*DQ)(device const Block *, short, thread half4x4 &)>
    inline void gemm_tensor_impl(
            device const uchar * weights,
            device const float * X,
            device       float * dst,
            constant GemvArgs  & a,
            constant uint      & Nn,
            threadgroup half   * sa,
            uint3  tgpig,
            ushort tiitg,
            int    threads) {
        const int K = (int) a.K, M = (int) a.M, N = (int) Nn;
        constexpr int NRA = TILE_ROWS, NRB = TILE_COLUMNS, NKT = TILE_DEPTH;
        constexpr int CHUNKS = NKT / 16;
        const int ra = tgpig.y * NRA;
        const int rb = tgpig.x * NRB;
        const ulong rowBytes = (ulong) (K / QK) * sizeof(Block);
        device float * Xm = (device float *) X;
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode
                    ::multiply_accumulate),
            execution_simdgroups<TILE_SIMDGROUPS>> mm;
        auto shapeB = tensor(Xm, dextents<int32_t, 2>(K, N),
                             array<int, 2>({1, K}));
        auto shapeA = tensor(sa, dextents<int32_t, 2>(NKT, NRA));
        auto sum = mm.get_destination_cooperative_tensor<
            decltype(shapeB), decltype(shapeA), float>();
        for (int loop_k = 0; loop_k < K; loop_k += NKT) {
            for (int work = tiitg; work < NRA * CHUNKS; work += threads) {
                const int row = work / CHUNKS;
                const int kc = work % CHUNKS;
                const int kpos = loop_k + kc * 16;
                half4x4 t = half4x4(0.0h);
                if (ra + row < M && kpos < K) {
                    device const Block * xb = (device const Block *)
                        (weights + a.woff + rowBytes * (ra + row))
                        + kpos / QK;
                    DQ(xb, (short) ((kpos / 16) % NSUB), t);
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 16; i++) {
                    sa[row * NKT + kc * 16 + i] = t[i / 4][i % 4];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int deep = min(NKT, K - loop_k);
            auto tA = tensor(sa, dextents<int32_t, 2>(deep, NRA),
                             array<int, 2>({1, NKT}));
            auto tB = tensor(Xm + loop_k + (ulong) rb * K,
                             dextents<int32_t, 2>(deep, N - rb),
                             array<int, 2>({1, K}));
            mm.run(tB, tA, sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tD = tensor(dst + (ulong) rb * M + ra,
                         dextents<int32_t, 2>(min(NRA, M - ra),
                                              min(NRB, N - rb)),
                         array<int, 2>({1, M}));
        sum.store(tD);
    }

    #define GEMM_TENSOR_KERNEL(NAME, BLOCK, NSUB, QK, DQ)                  \\
    kernel void NAME(                                                      \\
            device const uchar * weights [[buffer(0)]],                    \\
            device const float * X       [[buffer(1)]],                    \\
            device       float * dst     [[buffer(2)]],                    \\
            constant GemvArgs  & a       [[buffer(3)]],                    \\
            constant uint      & N       [[buffer(4)]],                    \\
            threadgroup half   * sa      [[threadgroup(0)]],               \\
            uint3  tgpig [[threadgroup_position_in_grid]],                 \\
            ushort tiitg [[thread_index_in_threadgroup]],                  \\
            uint3  count [[threads_per_threadgroup]]) {                    \\
        gemm_tensor_impl<BLOCK, NSUB, QK, DQ>(                             \\
            weights, X, dst, a, N, sa, tgpig, tiitg, (int) count.x);       \\
    }

    GEMM_TENSOR_KERNEL(ptq1_0_gemm_tensor, block_ptq1_0, 8, 128, dq_ptq1_0_h)
    GEMM_TENSOR_KERNEL(q4_0_gemm_tensor, block_q4_0, 2, 32, dq_q4_0_h)
    GEMM_TENSOR_KERNEL(q2_0_gemm_tensor, block_q2_0, 8, 128, dq_q2_0_h)
    GEMM_TENSOR_KERNEL(q8_0_gemm_tensor, block_q8_0, 2, 32, dq_q8_0_h)
    GEMM_TENSOR_KERNEL(nvfp4_gemm_tensor, block_nvfp4, 4, 64, dq_nvfp4_h)
    GEMM_TENSOR_KERNEL(f32_gemm_tensor, block_f32x16, 1, 16, dq_f32x16_h)
    GEMM_TENSOR_KERNEL(f16_gemm_tensor, block_f16x16, 1, 16, dq_f16x16_h)
    """

    static var source: String {
        [head, ptq1Decoder, q4Decoder, q2Decoder, q8Decoder, nvfp4Decoder,
         denseDecoder, tile].joined(separator: "\n\n")
    }
}
