struct block_ptq1_0 { uchar qs[24]; uchar qh[2]; half d; };

static inline ushort ptq1_pow3(ushort n) {
    return n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81;
}

static inline float ptq1_trit(uchar b, ushort n) {
    const uchar q = (uchar) (b * ptq1_pow3(n));
    return (float) (((ushort) q * 3) >> 8);
}

static inline float ptq1_elem(device const block_ptq1_0 * xb, int e) {
    uchar b;
    ushort n;
    if (e < 80) {
        b = xb->qs[e & 15];
        n = (ushort) (e >> 4);
    } else if (e < 120) {
        b = xb->qs[16 + ((e - 80) & 7)];
        n = (ushort) ((e - 80) >> 3);
    } else {
        b = xb->qh[(e - 120) & 1];
        n = (ushort) ((e - 120) >> 1);
    }
    return ptq1_trit(b, n) - 1.0f;
}

static inline float ptq1_trit_f(uchar b, ushort n) {
    const float u = (float) b * (1.0f / 256.0f);
    const float p = (float) ptq1_pow3(n);
    return floor(3.0f * p * u) - 3.0f * floor(p * u);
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

__attribute__((always_inline))
static inline void ptq1_coef(thread const float * y, ushort stride,
                             thread float * c) {
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < 4; k++) {
        c[k] = y[k * stride] - 3.0f * y[(k + 1) * stride];
    }
    c[4] = y[4 * stride];
}

__attribute__((always_inline))
static inline float ptq1_byte_dot(uchar b, thread const float * c) {
    const float u = (float) b * (1.0f / 256.0f);
    return floor(3.0f * u) * c[0] + floor(9.0f * u) * c[1]
         + floor(27.0f * u) * c[2] + floor(81.0f * u) * c[3]
         + floor(243.0f * u) * c[4];
}

GEMM_MM_KERNEL(ptq1_0_gemm_mm_h, block_ptq1_0, half, 8, 128, dq_ptq1_0_h)

inline void simd_mm_slice64(threadgroup const half * sa,
                            threadgroup const half * sb,
                            thread simdgroup_float8x8 (&mc)[16],
                            ushort sgitg) {
    simdgroup_half8x8 ma[4], mb[4];
    threadgroup const half * lsma = sa + 4 * 64 * (sgitg % 2);
    threadgroup const half * lsmb = sb + 4 * 64 * (sgitg / 2);
    #pragma clang loop unroll(full)
    for (short ik = 0; ik < 4; ik++) {
        simdgroup_barrier(mem_flags::mem_none);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_none);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
        }
        lsma += 8 * 64;
        lsmb += 8 * 64;
    }
}

template <typename Block, short NSUB, int QK,
          void (*DQ)(device const Block *, short, thread half4x4 &)>
inline void gemm_mm64_impl(
        device const uchar * weights,
        device const float * X,
        device       float * dst,
        constant GemvArgs  & a,
        constant uint      & N,
        threadgroup uchar  * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort sgitg) {
    const int K = (int) a.K, M = (int) a.M;
    const int NR0 = 64, NR1 = 64, NK = 32, NL0 = 2, NL1 = 2;
    threadgroup half * sa = (threadgroup half *) shmem;
    threadgroup half * sb = (threadgroup half *) (shmem + 4096);
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;
    const short nr0 = (M - r0 < NR0) ? (short) (M - r0) : NR0;
    const short nr1 = ((int) N - r1 < NR1) ? (short) ((int) N - r1) : NR1;
    const short lr0 = min((short) (tiitg / NL0), (short) (nr0 - 1));
    const short lr1 = min((short) (tiitg / NL1), (short) (nr1 - 1));
    const short il0 = tiitg % NL0;
    short il = il0;
    const ulong rowBytes = (ulong) (K / QK) * sizeof(Block);
    device const Block * x = (device const Block *)
        (weights + a.woff + rowBytes * (r0 + lr0));
    const short iy = 16 * (tiitg % NL1);
    device const float * y = X + (ulong) (r1 + lr1) * K + iy;
    simdgroup_float8x8 mc[16];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        half4x4 temp_a;
        DQ(x, il, temp_a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short ib = 8 * (2 * il0 + i / 8) + (tiitg / NL0) / 8;
            const short lx = (tiitg / NL0) % 8;
            sa[64 * ib + 8 * (i % 8) + lx] = temp_a[i / 4][i % 4];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short kk = iy + i;
            const short ib = 8 * (kk / 8) + lr1 / 8;
            sb[64 * ib + 8 * (lr1 % 8) + kk % 8] = (half) y[i];
        }
        il = (il + 2 < NSUB) ? il + 2 : il % 2;
        x = (il < 2) ? x + 1 : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simd_mm_slice64(sa, sb, mc, sgitg);
    }
    if (r0 + NR0 <= M && r1 + NR1 <= (int) N) {
        device float * C = dst + (r0 + 32 * (sgitg & 1))
            + (ulong) (r1 + 32 * (sgitg >> 1)) * M;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong) M * (i / 4),
                            M, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp = (threadgroup float *) shmem
            + 32 * (sgitg & 1) + 32 * (sgitg >> 1) * NR0;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], temp + 8 * (i % 4) + 8 * NR0 * (i / 4),
                            NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tiitg; j < nr1; j += 128) {
            device float * D = dst + r0 + (ulong) (r1 + j) * M;
            threadgroup float * C = (threadgroup float *) shmem + j * NR0;
            for (int i = 0; i < nr0; i++) { D[i] = C[i]; }
        }
    }
}

kernel void ptq1_0_gemm_mm64_h(
        device const uchar * weights [[buffer(0)]],
        device const float * X       [[buffer(1)]],
        device       float * dst     [[buffer(2)]],
        constant GemvArgs  & a       [[buffer(3)]],
        constant uint      & N       [[buffer(4)]],
        threadgroup uchar  * shmem   [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    gemm_mm64_impl<block_ptq1_0, 8, 128, dq_ptq1_0_h>(
        weights, X, dst, a, N, shmem, tgpig, tiitg, sgitg);
}

__attribute__((always_inline))
static inline float ptq1_dot_reg(device const uchar * bp,
                                 thread const float * yl, float sumy,
                                 ushort l) {
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < 2; k++) {
        const float u = (float) bp[2 * l + k] * (1.0f / 256.0f);
        thread const float * c = yl + 5 * k;
        acc += floor(3.0f * u) * c[0];
        acc += floor(9.0f * u) * c[1];
        acc += floor(27.0f * u) * c[2];
        acc += floor(81.0f * u) * c[3];
        acc += floor(243.0f * u) * c[4];
    }
    const float u = (float) bp[16 + l] * (1.0f / 256.0f);
    acc += floor(3.0f * u) * yl[10];
    acc += floor(9.0f * u) * yl[11];
    acc += floor(27.0f * u) * yl[12];
    acc += floor(81.0f * u) * yl[13];
    acc += floor(243.0f * u) * yl[14];
    const float h = (float) bp[24 + (l & 1)] * (1.0f / 256.0f);
    const float p0 = yl[16];
    acc += (floor(3.0f * p0 * h) - 3.0f * floor(p0 * h)) * yl[15];
    return (acc - sumy) * (float) (*(device const half *) (bp + 26));
}

kernel void ptq1_0_gemv(
        device const uchar * weights [[buffer(0)]],
        device const float * x       [[buffer(1)]],
        device       float * out     [[buffer(2)]],
        constant GemvArgs  & a       [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const ushort NR0 = 4;
    const uint row0 = tgpig.x * NR0;
    const uint nblk = a.K / 128;
    const ulong rowBytes = (ulong) nblk * 28;
    const ushort l = tiisg % 8;
    const ushort grp = tiisg / 8;
    device const uchar * ax[NR0];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) {
        ax[r] = weights + a.woff + (ulong) min(row0 + r, a.M - 1) * rowBytes
              + (ulong) grp * 28;
    }
    float yl[17];
    float acc[NR0];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) { acc[r] = 0.0f; }
    yl[16] = (float) ptq1_pow3(l >> 1);
    device const float * yb = x + (ulong) grp * 128;
    for (uint ib = grp; ib < nblk; ib += 4) {
        float sumy = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort k = 0; k < 2; k++) {
            float y[5];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 5; n++) {
                y[n] = yb[n * 16 + 2 * l + k];
                sumy += y[n];
            }
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; n++) {
                yl[5 * k + n] = y[n] - 3.0f * y[n + 1];
            }
            yl[5 * k + 4] = y[4];
        }
        float y[5];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 5; n++) {
            y[n] = yb[80 + n * 8 + l];
            sumy += y[n];
        }
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; n++) { yl[10 + n] = y[n] - 3.0f * y[n + 1]; }
        yl[14] = y[4];
        yl[15] = yb[120 + l];
        sumy += yl[15];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < NR0; r++) {
            acc[r] += ptq1_dot_reg(ax[r], yl, sumy, l);
            ax[r] += 4 * 28;
        }
        yb += 4 * 128;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) {
        const float s = simd_sum(acc[r]);
        if (tiisg == 0 && row0 + r < a.M) { out[row0 + r] = s; }
    }
}

template <ushort R1>
void ptq1_0_gemm_nb_impl(
        device const uchar * weights,
        device const float * X,
        device       float * out,
        constant GemvArgs  & a,
        uint3  tgpig,
        ushort tiisg) {
    const uint NR0 = 8;
    const uint row0 = tgpig.x * NR0;
    const uint nblk = a.K / 128;
    const ulong rowBytes = (ulong) nblk * 28;
    device const uchar * W = weights + a.woff;
    const ushort l = tiisg % 8;
    const ushort grp = tiisg / 8;
    const ushort hn = l >> 1;
    float acc[NR0 * R1];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < NR0 * R1; i++) { acc[i] = 0.0f; }
    for (uint ib = grp; ib < nblk; ib += 4) {
        float c0[5 * R1], c1[5 * R1], c2[5 * R1], yh[R1], sy[R1];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < R1; c++) {
            device const float * y = X + (ulong) c * a.K + (ulong) ib * 128;
            float ya[10], yb[5];
            yh[c] = y[120 + l];
            float s = yh[c];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 5; n++) {
                ya[2 * n] = y[2 * l + 16 * n];
                ya[2 * n + 1] = y[2 * l + 1 + 16 * n];
                yb[n] = y[80 + l + 8 * n];
                s += ya[2 * n] + ya[2 * n + 1] + yb[n];
            }
            sy[c] = s;
            ptq1_coef(ya, 2, c0 + 5 * c);
            ptq1_coef(ya + 1, 2, c1 + 5 * c);
            ptq1_coef(yb, 1, c2 + 5 * c);
        }
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < NR0; r++) {
            const uint row = row0 + r;
            if (row < a.M) {
                device const uchar * bp = W + row * rowBytes + (ulong) ib * 28;
                const float d = (float) (*(device const half *) (bp + 26));
                const float u0 = (float) bp[2 * l] * (1.0f / 256.0f);
                const float u1 = (float) bp[2 * l + 1] * (1.0f / 256.0f);
                const float u2 = (float) bp[16 + l] * (1.0f / 256.0f);
                const float th = ptq1_trit_f(bp[24 + (l & 1)], hn);
                float g0[5], g1[5], g2[5];
                float pw = 3.0f;
                #pragma clang loop unroll(full)
                for (ushort k = 0; k < 5; k++) {
                    g0[k] = floor(pw * u0);
                    g1[k] = floor(pw * u1);
                    g2[k] = floor(pw * u2);
                    pw *= 3.0f;
                }
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < R1; c++) {
                    float s = th * yh[c];
                    #pragma clang loop unroll(full)
                    for (ushort k = 0; k < 5; k++) {
                        s += g0[k] * c0[5 * c + k] + g1[k] * c1[5 * c + k]
                           + g2[k] * c2[5 * c + k];
                    }
                    acc[r * R1 + c] += d * (s - sy[c]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < NR0 * R1; i++) {
        const float v = simd_sum(acc[i]);
        const uint row = row0 + i / R1;
        if (tiisg == 0 && row < a.M) { out[(ulong) (i % R1) * a.M + row] = v; }
    }
}

#define PTQ1_NB_KERNEL(NAME, R1)                                       \
kernel void NAME(                                                      \
        device const uchar * weights [[buffer(0)]],                    \
        device const float * X       [[buffer(1)]],                    \
        device       float * out     [[buffer(2)]],                    \
        constant GemvArgs  & a       [[buffer(3)]],                    \
        uint3  tgpig [[threadgroup_position_in_grid]],                 \
        ushort tiisg [[thread_index_in_simdgroup]]) {                  \
    ptq1_0_gemm_nb_impl<R1>(weights, X, out, a, tgpig, tiisg);         \
}

PTQ1_NB_KERNEL(ptq1_0_gemm_nb_r2, 2)
PTQ1_NB_KERNEL(ptq1_0_gemm_nb_r3, 3)
PTQ1_NB_KERNEL(ptq1_0_gemm_nb_r4, 4)
PTQ1_NB_KERNEL(ptq1_0_gemm_nb_r5, 5)

kernel void ptq1_0_dequant_row(
        device const uchar * weights [[buffer(0)]],
        device       float * out     [[buffer(1)]],
        constant GemvArgs  & a       [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < a.K) {
        device const block_ptq1_0 * xb =
            (device const block_ptq1_0 *) (weights + a.woff) + gid / 128;
        out[gid] = ptq1_elem(xb, (int) (gid % 128)) * (float) xb->d;
    }
}

kernel void ptq1_0_embed_batch(
        device const uchar * weights [[buffer(0)]],
        device const int   * ids     [[buffer(1)]],
        device       float * out     [[buffer(2)]],
        constant EmbedArgs & a       [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < a.M * a.K) {
        const uint n = gid / a.K;
        const uint k = gid % a.K;
        device const block_ptq1_0 * xb = (device const block_ptq1_0 *)
            (weights + a.woff + (ulong) ids[n] * a.rowBytes) + k / 128;
        out[gid] = ptq1_elem(xb, (int) (k % 128)) * (float) xb->d;
    }
}
