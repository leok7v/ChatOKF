struct GemvArgs { ulong woff; uint K; uint M; };

struct MoeTile { uint expert; uint col; uint count; };

#define MM_TILE_HEAD                                                        \
        device const uchar * weights [[buffer(0)]],                         \
        device const float * X       [[buffer(1)]],                         \
        device       float * dst     [[buffer(2)]],                         \
        constant GemvArgs  & a       [[buffer(3)]]

#define MOE_TILE_HEAD MM_TILE_HEAD,                                         \
        device const MoeTile * tiles  [[buffer(4)]],                        \
        constant ulong       & stride [[buffer(5)]]

static inline GemvArgs moe_args(GemvArgs a, ulong stride, MoeTile t) {
    a.woff += stride * t.expert;
    return a;
}

static inline uchar nibble(device const uchar * qs, int at, bool high) {
    return high ? (qs[at] >> 4) : (qs[at] & 0x0F);
}

struct block_q2_0 { half d; uchar qs[32]; };
struct block_q4_0 { half d; uchar qs[16]; };
struct block_q8_0 { half d; char qs[32]; };
struct block_nvfp4 { uchar d[4]; uchar qs[32]; };
struct block_ptq1_0 { uchar qs[24]; uchar qh[2]; half d; };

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

static inline void dq_q4_0_h(device const block_q4_0 * xb, short il,
                             thread half4x4 & reg) {
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            const uchar code = nibble(xb->qs, i * 4 + j, il != 0);
            reg[i][j] = ((half) code - 8.0h) * xb->d;
        }
    }
}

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
            const uchar code = nibble(qs, (i % 2) * 4 + j, i >= 2);
            reg[i][j] = kvalues_nvfp4[code] * d;
        }
    }
}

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
