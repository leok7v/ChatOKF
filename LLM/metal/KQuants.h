inline ushort iq_u16(device const uchar *p) {
    return (ushort) p[0] | ((ushort) p[1] << 8);
}

inline float iq_f16(device const uchar *p) {
    return (float) as_type<half>(iq_u16(p));
}

__attribute__((always_inline))
inline float4 nib4(uint word) {
    return float4(as_type<uchar4>(word));
}

inline uint kq_byte(uint u, uint i) { return (u >> (8u * i)) & 0xFFu; }

__attribute__((always_inline))
inline float2 kq_sm(uint4 h, uint j) {
    const uint k = j & 3u;
    const uint u = kq_byte(h.y, k), v = kq_byte(h.z, k), t = kq_byte(h.w, k);
    const uint sc = (j < 4u) ? (u & 63u) : ((t & 15u) | ((u >> 6) << 4));
    const uint mn = (j < 4u) ? (v & 63u) : ((t >> 4) | ((v >> 6) << 4));
    return float2((float) sc, (float) mn);
}

inline float kq_f16lo(uint u) {
    return (float) as_type<half>((ushort) (u & 0xFFFFu));
}

inline float kq_f16hi(uint u) {
    return (float) as_type<half>((ushort) (u >> 16));
}

inline float2 kq_dvov(device const uchar * b, uint ib) {
    const uint4 hd = *(device const uint4 *) b;
    const float2 sm = kq_sm(hd, ib);
    return float2(kq_f16lo(hd.x) * sm.x, kq_f16hi(hd.x) * sm.y);
}

inline void kq_put(thread half4x4 & reg, uint4 n, float2 s) {
    reg[0] = half4(s.x * nib4(n.x) - s.y);
    reg[1] = half4(s.x * nib4(n.y) - s.y);
    reg[2] = half4(s.x * nib4(n.z) - s.y);
    reg[3] = half4(s.x * nib4(n.w) - s.y);
}

inline device const packed_ushort4 * q6_ql(device const uchar * b, uint ib) {
    return (device const packed_ushort4 *)
        (b + (ib / 4) * 64 + ((ib % 4) % 2) * 32);
}

inline device const packed_ushort4 * q6_qh(device const uchar * b, uint ib) {
    return (device const packed_ushort4 *) (b + 128 + (ib / 4) * 32);
}

inline float iq4xs_scale(device const uchar * b, uint ib) {
    const ushort sh = iq_u16(b + 2);
    const uchar sl = b[4 + ib / 2];
    const int ls = (int) ((sl >> (4 * (ib % 2))) & 0xF)
                 | (int) (((sh >> (2 * ib)) & 3) << 4);
    return iq_f16(b) * (float) (ls - 32);
}

struct block_q4_K { uchar b[144]; };
struct block_q5_K { uchar b[176]; };
struct block_q6_K { uchar b[210]; };
struct block_iq4_XS { uchar b[136]; };

static inline void dq_q4_k_h(device const block_q4_K * xb, short il,
                             thread half4x4 & reg) {
    device const uchar * b = xb->b;
    const uint ib = il / 2, h = il % 2;
    device const uint4 * q4 = (device const uint4 *) (b + 16 + (ib / 2) * 32);
    const uint4 v = q4[h];
    const uint sh = 4 * (ib & 1);
    kq_put(reg, (v >> sh) & 0x0F0F0F0Fu, kq_dvov(b, ib));
}

static inline void dq_q5_k_h(device const block_q5_K * xb, short il,
                             thread half4x4 & reg) {
    device const uchar * b = xb->b;
    const uint ib = il / 2, h = il % 2;
    device const uint4 * q4 = (device const uint4 *) (b + 48 + (ib / 2) * 32);
    device const uint4 * h4 = (device const uint4 *) (b + 16);
    const uint4 v = q4[h];
    const uint4 hb = h4[h];
    const uint sh = 4 * (ib & 1);
    const uint4 n = ((v >> sh) & 0x0F0F0F0Fu)
                  | (((hb >> ib) & 0x01010101u) << 4);
    kq_put(reg, n, kq_dvov(b, ib));
}

static inline void dq_q6_k_h(device const block_q6_K * xb, short il,
                             thread half4x4 & reg) {
    device const uchar * b = xb->b;
    const uint ib = il / 2, h = il % 2;
    const float d = iq_f16(b + 208);
    const uint n = ib / 4, r = ib % 4;
    device const packed_ushort4 * ql = q6_ql(b, ib);
    device const packed_ushort4 * qh = q6_qh(b, ib);
    const float s = d * (float) (int) (char) b[192 + n * 8 + 2 * r + h];
    const uint shq = (r < 2) ? 0 : 4;
    const uint shh = 2 * r;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const uint2 lw = as_type<uint2>(ushort4(ql[2 * h + i]));
        const uint2 hw = as_type<uint2>(ushort4(qh[2 * h + i]));
        const uint q0 = ((lw.x >> shq) & 0x0F0F0F0Fu)
                      | (((hw.x >> shh) & 0x03030303u) << 4);
        const uint q1 = ((lw.y >> shq) & 0x0F0F0F0Fu)
                      | (((hw.y >> shh) & 0x03030303u) << 4);
        reg[2 * i] = half4(s * (nib4(q0) - 32.0f));
        reg[2 * i + 1] = half4(s * (nib4(q1) - 32.0f));
    }
}

static inline void dq_iq4_xs_h(device const block_iq4_XS * xb, short il,
                               thread half4x4 & reg) {
    device const uchar * b = xb->b;
    const uint ib = il / 2, h = il % 2;
    const float dl = iq4xs_scale(b, ib);
    device const uint * q1 = (device const uint *) (b + 8 + ib * 16);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uchar4 q = as_type<uchar4>((q1[i] >> (4 * h)) & 0x0F0F0F0Fu);
        reg[i] = half4(dl * float4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],
                                   kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]));
    }
}
