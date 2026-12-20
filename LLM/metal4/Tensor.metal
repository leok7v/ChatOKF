#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#include "../metal/Blocks.h"
#include "../metal/IQTables.h"
#include "../metal/KQuants.h"

#define TILE_ROWS 64
#define TILE_COLUMNS 128
#define TILE_NARROW 32
#define TILE_DEPTH 32
#define TILE_SIMDGROUPS 4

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

template <int NRB, typename Block, short NSUB, int QK,
          void (*DQ)(device const Block *, short, thread half4x4 &)>
inline void gemm_tensor_impl(
        device const uchar * weights,
        device const float * X,
        device       float * dst,
        GemvArgs             a,
        uint                 Nn,
        threadgroup half   * sa,
        uint3  tgpig,
        ushort tiitg,
        int    threads) {
    const int K = (int) a.K, M = (int) a.M, N = (int) Nn;
    constexpr int NRA = TILE_ROWS, NKT = TILE_DEPTH;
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
    auto sum = mm.template get_destination_cooperative_tensor<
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

#define TENSOR_TAIL                                                        \
        threadgroup half   * sa      [[threadgroup(0)]],                   \
        uint3  tgpig [[threadgroup_position_in_grid]],                     \
        ushort tiitg [[thread_index_in_threadgroup]],                      \
        uint3  count [[threads_per_threadgroup]]

#define GEMM_TENSOR_TILE(NAME, COLUMNS, BLOCK, NSUB, QK, DQ)               \
kernel void NAME(MM_TILE_HEAD, constant uint & N [[buffer(4)]],            \
                 TENSOR_TAIL) {                                            \
    gemm_tensor_impl<COLUMNS, BLOCK, NSUB, QK, DQ>(                        \
        weights, X, dst, a, N, sa, tgpig, tiitg, (int) count.x);           \
}

#define GEMM_TENSOR_KERNEL(NAME, BLOCK, NSUB, QK, DQ)                      \
GEMM_TENSOR_TILE(NAME, TILE_COLUMNS, BLOCK, NSUB, QK, DQ)                  \
GEMM_TENSOR_TILE(NAME##_narrow, TILE_NARROW, BLOCK, NSUB, QK, DQ)

#define GEMM_TENSOR_ID_KERNEL(NAME, BLOCK, NSUB, QK, DQ)                   \
kernel void NAME(MOE_TILE_HEAD, TENSOR_TAIL) {                             \
    const MoeTile t = tiles[tgpig.x];                                      \
    gemm_tensor_impl<TILE_NARROW, BLOCK, NSUB, QK, DQ>(                    \
        weights, X + (ulong) t.col * a.K, dst + (ulong) t.col * a.M,       \
        moe_args(a, stride, t), t.count, sa,                               \
        uint3(0, tgpig.y, 0), tiitg, (int) count.x);                       \
}

GEMM_TENSOR_KERNEL(ptq1_0_gemm_tensor, block_ptq1_0, 8, 128, dq_ptq1_0_h)
GEMM_TENSOR_KERNEL(q4_0_gemm_tensor, block_q4_0, 2, 32, dq_q4_0_h)
GEMM_TENSOR_KERNEL(q2_0_gemm_tensor, block_q2_0, 8, 128, dq_q2_0_h)
GEMM_TENSOR_KERNEL(q8_0_gemm_tensor, block_q8_0, 2, 32, dq_q8_0_h)
GEMM_TENSOR_KERNEL(nvfp4_gemm_tensor, block_nvfp4, 4, 64, dq_nvfp4_h)
GEMM_TENSOR_KERNEL(f32_gemm_tensor, block_f32x16, 1, 16, dq_f32x16_h)
GEMM_TENSOR_KERNEL(f16_gemm_tensor, block_f16x16, 1, 16, dq_f16x16_h)
GEMM_TENSOR_KERNEL(q4_k_gemm_tensor, block_q4_K, 16, 256, dq_q4_k_h)
GEMM_TENSOR_KERNEL(q5_k_gemm_tensor, block_q5_K, 16, 256, dq_q5_k_h)
GEMM_TENSOR_KERNEL(q6_k_gemm_tensor, block_q6_K, 16, 256, dq_q6_k_h)
GEMM_TENSOR_KERNEL(iq4_xs_gemm_tensor, block_iq4_XS, 16, 256, dq_iq4_xs_h)
GEMM_TENSOR_ID_KERNEL(q4_k_gemm_tensor_id, block_q4_K, 16, 256, dq_q4_k_h)
GEMM_TENSOR_ID_KERNEL(q5_k_gemm_tensor_id, block_q5_K, 16, 256, dq_q5_k_h)
GEMM_TENSOR_ID_KERNEL(q6_k_gemm_tensor_id, block_q6_K, 16, 256, dq_q6_k_h)
GEMM_TENSOR_ID_KERNEL(iq4_xs_gemm_tensor_id, block_iq4_XS, 16, 256,
                      dq_iq4_xs_h)
GEMM_TENSOR_ID_KERNEL(q4_0_gemm_tensor_id, block_q4_0, 2, 32, dq_q4_0_h)
GEMM_TENSOR_ID_KERNEL(q8_0_gemm_tensor_id, block_q8_0, 2, 32, dq_q8_0_h)
