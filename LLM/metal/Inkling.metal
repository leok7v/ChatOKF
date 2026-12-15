#include <metal_stdlib>
using namespace metal;

constant float nvfp4_values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static inline float nvfp4_scale(uchar x) {
    const int e = (x >> 3) & 15;
    const float m = (float) (x & 7);
    const float raw = e == 0 ? ldexp(m, -9) : ldexp(1.0f + m / 8.0f, e - 7);
    return x == 0 || x == 0x7F ? 0.0f : raw * 0.5f;
}

static inline uint first_key(uint base, uint window, uint token) {
    const uint at = base + token + 1;
    return window == 0 || at < window ? 0 : at - window;
}

#define INK_WHOLE_GROUP(AT)                                            \
        threadgroup float  * part   [[threadgroup(0)]],                \
        uint3  AT    [[threadgroup_position_in_grid]],                 \
        ushort tid   [[thread_index_in_threadgroup]],                  \
        ushort lane  [[thread_index_in_simdgroup]],                    \
        ushort lanes [[threads_per_simdgroup]],                        \
        uint3  all   [[threads_per_threadgroup]]

struct InkUnitArgs { uint width; uint weighted; float eps; };

kernel void ink_unit(
        device const float * src    [[buffer(0)]],
        device       float * dst    [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        constant InkUnitArgs & p    [[buffer(3)]],
        INK_WHOLE_GROUP(g)) {
    device const float * from = src + g.x * p.width;
    device float * to = dst + g.x * p.width;
    float ss = 0;
    for (uint i = tid; i < p.width; i += all.x) { ss += from[i] * from[i]; }
    ss = simd_sum(ss);
    if (lane == 0) { part[tid / lanes] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint k = 0; k < all.x / lanes; k++) { total += part[k]; }
    const float s = rsqrt(total / (float) p.width + p.eps);
    for (uint i = tid; i < p.width; i += all.x) {
        to[i] = from[i] * s * (p.weighted != 0 ? weight[i] : 1.0f);
    }
}

struct InkMixArgs { uint width; uint states; uint queries; uint s0; uint s1;
                    uint s2; uint s3; uint s4; uint normed; uint stride;
                    float scale; float mixEps; float eps; };

static inline uint pick(constant InkMixArgs & p, uint s) {
    return s == 0 ? p.s0 : s == 1 ? p.s1 : s == 2 ? p.s2 : s == 3 ? p.s3
                                                                  : p.s4;
}

static inline float state_at(device const float * base,
                             constant InkMixArgs & p, uint st, uint i,
                             float cur) {
    return st + 1 < p.states ? base[pick(p, st) * p.stride + i] : cur;
}

kernel void ink_mix(
        device const float * xs      [[buffer(0)]],
        device       float * units   [[buffer(1)]],
        device const float * queries [[buffer(2)]],
        device       float * outs    [[buffer(3)]],
        device const float * w0      [[buffer(4)]],
        device const float * w1      [[buffer(5)]],
        device const float * w2      [[buffer(6)]],
        constant InkMixArgs & p      [[buffer(7)]],
        INK_WHOLE_GROUP(g)) {
    const uint n = p.width;
    const uint groups = all.x / lanes;
    const uint mine = tid / lanes;
    device const float * x = xs + g.x * n;
    device float * base = units + g.x * n;
    device float * scratch = base + pick(p, p.states - 1) * p.stride;
    threadgroup float * dots = part + groups;
    threadgroup float * sums = dots + groups * 20;
    float ss = 0;
    for (uint i = tid; i < n; i += all.x) { ss += x[i] * x[i]; }
    ss = simd_sum(ss);
    if (lane == 0) { part[mine] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint k = 0; k < groups; k++) { total += part[k]; }
    const float s = rsqrt(total / (float) n + p.mixEps);
    float acc[20];
    for (uint j = 0; j < 20; j++) { acc[j] = 0; }
    for (uint i = tid; i < n; i += all.x) {
        const float cur = x[i] * s;
        scratch[i] = cur;
        for (uint st = 0; st < p.states; st++) {
            const float u = state_at(base, p, st, i, cur);
            for (uint q = 0; q < p.queries; q++) {
                acc[q * 5 + st] += u * queries[q * n + i];
            }
        }
    }
    for (uint j = 0; j < 20; j++) {
        const float v = simd_sum(acc[j]);
        if (lane == 0) { dots[mine * 20 + j] = v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[20];
    for (uint q = 0; q < p.queries; q++) {
        float top = -INFINITY;
        for (uint st = 0; st < p.states; st++) {
            float v = 0;
            for (uint k = 0; k < groups; k++) {
                v += dots[k * 20 + q * 5 + st];
            }
            w[q * 5 + st] = v * p.scale;
            top = max(top, v * p.scale);
        }
        float sum = 0;
        for (uint st = 0; st < p.states; st++) {
            w[q * 5 + st] = exp(w[q * 5 + st] - top);
            sum += w[q * 5 + st];
        }
        for (uint st = 0; st < p.states; st++) { w[q * 5 + st] /= sum; }
    }
    float rs[4] = { 1, 1, 1, 1 };
    if (p.normed != 0) {
        float sq[4] = { 0, 0, 0, 0 };
        for (uint i = tid; i < n; i += all.x) {
            for (uint q = 0; q < p.queries; q++) {
                float v = 0;
                for (uint st = 0; st < p.states; st++) {
                    v += w[q * 5 + st]
                        * state_at(base, p, st, i, x[i] * s);
                }
                sq[q] += v * v;
            }
        }
        for (uint q = 0; q < 4; q++) {
            const float v = simd_sum(sq[q]);
            if (lane == 0) { sums[mine * 4 + q] = v; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < p.queries; q++) {
            float t = 0;
            for (uint k = 0; k < groups; k++) { t += sums[k * 4 + q]; }
            rs[q] = rsqrt(t / (float) n + p.eps);
        }
    }
    for (uint i = tid; i < n; i += all.x) {
        for (uint q = 0; q < p.queries; q++) {
            float v = 0;
            for (uint st = 0; st < p.states; st++) {
                v += w[q * 5 + st] * state_at(base, p, st, i, x[i] * s);
            }
            device const float * wq = q == 0 ? w0 : q == 1 ? w1 : w2;
            outs[q * p.stride + g.x * n + i] =
                p.normed != 0 ? v * rs[q] * wq[i] : v;
        }
    }
}

kernel void ink_dots(
        device const float * units   [[buffer(0)]],
        device const float * queries [[buffer(1)]],
        device       float * scores  [[buffer(2)]],
        constant InkMixArgs & p      [[buffer(3)]],
        uint3  t     [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]]) {
    device const float * u = units + pick(p, t.x) * p.stride
        + t.z * p.width;
    device const float * q = queries + t.y * p.width;
    float acc = 0;
    for (uint i = lane; i < p.width; i += lanes) { acc += u[i] * q[i]; }
    acc = simd_sum(acc);
    if (lane == 0) { scores[t.z * 64 + t.y * 8 + t.x] = acc * p.scale; }
}

kernel void ink_blend(
        device const float * units  [[buffer(0)]],
        device const float * scores [[buffer(1)]],
        device       float * out    [[buffer(2)]],
        constant InkMixArgs & p     [[buffer(3)]],
        uint3 t [[thread_position_in_grid]]) {
    device const float * sc = scores + t.z * 64 + t.y * 8;
    float top = sc[0];
    for (uint s = 1; s < p.states; s++) { top = max(top, sc[s]); }
    float sum = 0;
    float acc = 0;
    for (uint s = 0; s < p.states; s++) {
        const float e = exp(sc[s] - top);
        sum += e;
        acc += e * units[pick(p, s) * p.stride + t.z * p.width + t.x];
    }
    out[t.y * p.stride + t.z * p.width + t.x] = acc / sum;
}

struct InkCtrlDownArgs { uint width; uint rank; float eps; };

kernel void ink_ctrl_down(
        device const float * curs  [[buffer(0)]],
        device const float * msgs  [[buffer(1)]],
        device const float * down  [[buffer(2)]],
        device       float * g     [[buffer(3)]],
        constant InkCtrlDownArgs & p [[buffer(4)]],
        uint3  t     [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]]) {
    device const float * cur = curs + t.y * p.width;
    device const float * msg = msgs + t.y * p.width;
    device const float * w = down + t.x * 2 * p.width;
    float a = 0;
    float b = 0;
    float sc = 0;
    float sm = 0;
    for (uint i = lane; i < p.width; i += lanes) {
        a += w[i] * cur[i];
        b += w[p.width + i] * msg[i];
        sc += cur[i] * cur[i];
        sm += msg[i] * msg[i];
    }
    a = simd_sum(a);
    b = simd_sum(b);
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if (lane == 0) {
        g[t.y * p.rank + t.x] = a * rsqrt(sc / (float) p.width + p.eps)
            + b * rsqrt(sm / (float) p.width + p.eps);
    }
}

struct InkCtrlMixArgs { uint width; uint rank; };

kernel void ink_ctrl_mix(
        device const float * cur    [[buffer(0)]],
        device const float * msg    [[buffer(1)]],
        device const float * gain   [[buffer(2)]],
        device const float * forget [[buffer(3)]],
        device const float * gs     [[buffer(4)]],
        device       float * out    [[buffer(5)]],
        constant InkCtrlMixArgs & p [[buffer(6)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint i = t.x;
    device const float * g = gs + t.y * p.rank;
    float gained = 0;
    float forgot = 0;
    for (uint r = 0; r < p.rank; r++) {
        gained += gain[i * p.rank + r] * g[r];
        forgot += forget[i * p.rank + r] * g[r];
    }
    const uint at = t.y * p.width + i;
    out[at] = cur[at] * (1.0f - tanh(forgot)) + tanh(gained) * msg[at];
}

static inline float earlier(device const float * cur,
                            device const float * past, uint width,
                            uint taps, uint c, uint token, uint lag) {
    return lag <= token ? cur[(token - lag) * width + c]
                        : past[(taps - 1 - (lag - token)) * width + c];
}

struct InkConvArgs { uint width; uint taps; uint tapped; uint heads;
                     uint rows; float scale; };

kernel void ink_conv(
        device const float * cur    [[buffer(0)]],
        device const float * weight [[buffer(1)]],
        device       float * past   [[buffer(2)]],
        device const float * taps   [[buffer(3)]],
        device       float * out    [[buffer(4)]],
        constant InkConvArgs & p    [[buffer(5)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint c = t.x;
    const uint n = p.taps;
    const float now = cur[t.y * p.width + c];
    float acc = 0;
    for (uint j = 0; j < n; j++) {
        acc += earlier(cur, past, p.width, n, c, t.y, n - 1 - j)
            * weight[j + n * c];
    }
    if (p.tapped != 0) {
        const uint h = c / (p.width / p.heads);
        device const float * mine = taps + t.y * n * p.heads + n * h;
        for (uint lag = 0; lag < n; lag++) {
            acc += earlier(cur, past, p.width, n, c, t.y, lag) * mine[lag];
        }
    }
    if (p.rows == 1) {
        for (uint j = 0; j + 2 < n; j++) {
            past[j * p.width + c] = past[(j + 1) * p.width + c];
        }
        past[(n - 2) * p.width + c] = now;
    }
    out[t.y * p.width + c] = (now + acc) * p.scale;
}

struct InkPastArgs { uint width; uint taps; uint rows; };

kernel void ink_past(
        device const float * cur  [[buffer(0)]],
        device       float * past [[buffer(1)]],
        constant InkPastArgs & p  [[buffer(2)]],
        uint c [[thread_position_in_grid]]) {
    const uint kept = p.taps - 1;
    for (uint j = 0; j < kept; j++) {
        const uint at = j + p.rows;
        past[j * p.width + c] = at < kept ? past[at * p.width + c]
                                          : cur[(at - kept) * p.width + c];
    }
}

static inline void clip_row(device const float * src,
                            device const float * scale,
                            device float * dst, uint d, uint unit,
                            uint scaled, float limit, float mult,
                            float eps) {
    float ss = 0;
    for (uint i = 0; i < d; i++) {
        const float v = src[i] * (scaled != 0 ? scale[i] : 1.0f);
        ss += v * v;
    }
    const float k = (unit != 0 ? rsqrt(ss / (float) d + eps)
                               : limit / max(sqrt(ss), limit)) * mult;
    for (uint i = 0; i < d; i++) {
        dst[i] = src[i] * (scaled != 0 ? scale[i] : 1.0f) * k;
    }
}

struct InkClipArgs { uint rows1; uint width1; uint unit1; uint scaled1;
                     uint rows2; uint width2; uint unit2; uint scaled2;
                     uint base; float limit1; float mult; float eps;
                     float limit2; float logAlpha; float logFloor; };

kernel void ink_clip(
        device const float * x1     [[buffer(0)]],
        device const float * scale1 [[buffer(1)]],
        device       float * dst1   [[buffer(2)]],
        device const float * x2     [[buffer(3)]],
        device const float * scale2 [[buffer(4)]],
        device       float * dst2   [[buffer(5)]],
        constant InkClipArgs & p    [[buffer(6)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint row = t.x;
    const float tau = p.logAlpha == 0 ? 1.0f
        : 1.0f + p.logAlpha
            * log(max(1.0f, (float) (p.base + t.y + 1) / p.logFloor));
    if (row < p.rows1) {
        const uint at = (t.y * p.rows1 + row) * p.width1;
        clip_row(x1 + at, scale1 + row * p.width1, dst1 + at, p.width1,
                 p.unit1, p.scaled1, p.limit1, p.mult * tau, p.eps);
    } else {
        const uint r = row - p.rows1;
        const uint at = (t.y * p.rows2 + r) * p.width2;
        clip_row(x2 + at, scale2 + r * p.width2, dst2 + at, p.width2,
                 p.unit2, p.scaled2, p.limit2, p.mult * tau, p.eps);
    }
}

struct InkStoreArgs { uint width; uint headDim; uint ring; uint base; };

#define INK_STORE_KERNEL(NAME, KV)                                     \
kernel void NAME(                                                      \
        device const float * k      [[buffer(0)]],                     \
        device const float * v      [[buffer(1)]],                     \
        device       KV    * keys   [[buffer(2)]],                     \
        device       KV    * values [[buffer(3)]],                     \
        constant InkStoreArgs & p   [[buffer(4)]],                     \
        uint2 t [[thread_position_in_grid]]) {                         \
    const uint head = t.x / p.headDim;                                 \
    const uint d = t.x % p.headDim;                                    \
    const uint at = (p.base + t.y) % p.ring;                           \
    keys[(head * p.ring + at) * p.headDim + d] =                       \
        (KV) k[t.y * p.width + t.x];                                   \
    values[(head * p.headDim + d) * p.ring + at] =                     \
        (KV) v[t.y * p.width + t.x];                                   \
}

INK_STORE_KERNEL(ink_store, float)
INK_STORE_KERNEL(ink_store_h, half)

struct InkKeepArgs { uint width; uint headDim; uint ring; uint back;
                     uint window; uint first; };

#define INK_KEEP_KERNEL(NAME, KV)                                      \
kernel void NAME(                                                      \
        device KV * keys   [[buffer(0)]],                              \
        device KV * values [[buffer(1)]],                              \
        device KV * saved  [[buffer(2)]],                              \
        constant InkKeepArgs & p [[buffer(3)]],                        \
        uint2 t [[thread_position_in_grid]]) {                         \
    const uint head = t.x / p.headDim;                                 \
    const uint d = t.x % p.headDim;                                    \
    const uint at = (p.first + t.y) % p.ring;                          \
    const uint key = (head * p.ring + at) * p.headDim + d;             \
    const uint value = (head * p.headDim + d) * p.ring + at;           \
    const uint row = t.y * p.width + t.x;                              \
    if (p.back == 0) {                                                 \
        saved[row] = keys[key];                                        \
        saved[p.window * p.width + row] = values[value];               \
    } else {                                                           \
        keys[key] = saved[row];                                        \
        values[value] = saved[p.window * p.width + row];               \
    }                                                                  \
}

INK_KEEP_KERNEL(ink_keep, float)
INK_KEEP_KERNEL(ink_keep_h, half)

struct InkGrowArgs { uint headDim; uint ring; uint next; };

#define INK_GROW_KERNEL(NAME, KV)                                      \
kernel void NAME(                                                      \
        device const KV * keys   [[buffer(0)]],                        \
        device const KV * values [[buffer(1)]],                        \
        device       KV * k      [[buffer(2)]],                        \
        device       KV * v      [[buffer(3)]],                        \
        constant InkGrowArgs & p [[buffer(4)]],                        \
        uint2 t [[thread_position_in_grid]]) {                         \
    const uint head = t.x / p.headDim;                                 \
    const uint d = t.x % p.headDim;                                    \
    k[(head * p.next + t.y) * p.headDim + d] =                         \
        keys[(head * p.ring + t.y) * p.headDim + d];                   \
    v[(head * p.headDim + d) * p.next + t.y] =                         \
        values[(head * p.headDim + d) * p.ring + t.y];                 \
}

INK_GROW_KERNEL(ink_grow, float)
INK_GROW_KERNEL(ink_grow_h, half)

struct InkChosenArgs { ulong off; uint words; };

kernel void ink_chosen(
        device const uchar * w   [[buffer(0)]],
        device const uint  * ids [[buffer(1)]],
        device       uint  * out [[buffer(2)]],
        constant InkChosenArgs & p [[buffer(3)]],
        uint2 t [[thread_position_in_grid]]) {
    device const uint * from = (device const uint *)
        (w + p.off + (ulong) ids[t.y] * p.words * 4);
    out[t.y * p.words + t.x] = from[t.x];
}

kernel void ink_copy(
        device const float * src [[buffer(0)]],
        device       float * dst [[buffer(1)]],
        constant uint & n        [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}

struct InkReadArgs { uint ring; uint headDim; uint per; uint nRel;
                     uint extent; uint window; uint base; uint reach;
                     uint heads; uint from; float scale; };

#define INK_SCORES_KERNEL(NAME, KV)                                    \
kernel void NAME(                                                      \
        device const float * q      [[buffer(0)]],                     \
        device const KV    * keys   [[buffer(1)]],                     \
        device const float * r      [[buffer(2)]],                     \
        device const float * table  [[buffer(3)]],                     \
        device const float * sink   [[buffer(4)]],                     \
        device       float * scores [[buffer(5)]],                     \
        constant InkReadArgs & p    [[buffer(6)]],                     \
        uint3 t [[thread_position_in_grid]]) {                         \
    const uint token = p.from + t.z;                                   \
    const uint here = p.base + token;                                  \
    const uint from = first_key(p.base, p.window, token);              \
    if (t.x < here + 1 - from) {                                       \
        const uint first = token * p.heads + t.y * p.per;              \
        const uint key = from + t.x;                                   \
        const uint cap = p.ring;                                       \
        device const KV * kv = keys                                    \
            + (t.y * cap + key % cap) * p.headDim;                     \
        device const float * qv = q + first * p.headDim;               \
        float3 dot = 0;                                                \
        for (uint i = 0; i < p.headDim; i++) {                         \
            dot += float3(qv[i], qv[p.headDim + i],                    \
                          qv[2 * p.headDim + i])                       \
                * (float) kv[i];                                       \
        }                                                              \
        const uint distance = here - key;                              \
        for (uint j = 0; j < p.per; j++) {                             \
            const uint h = first + j;                                  \
            float bias = 0;                                            \
            if (distance < p.extent) {                                 \
                for (uint n = 0; n < p.nRel; n++) {                    \
                    bias += table[n + p.nRel * distance]               \
                        * r[h * p.nRel + n];                           \
                }                                                      \
            }                                                          \
            scores[(t.z * p.heads + t.y * p.per + j) * p.reach         \
                   + t.x] = dot[j] * p.scale + bias - sink[h];         \
        }                                                              \
    }                                                                  \
}

INK_SCORES_KERNEL(ink_scores, float)
INK_SCORES_KERNEL(ink_scores_h, half)

static inline void soft_row(device float * s, uint reach, float low,
                            bool sunk, threadgroup float * part,
                            ushort tid, ushort lane, ushort lanes,
                            uint3 all) {
    const uint parts = all.x / lanes;
    float top = low;
    for (uint j = tid; j < reach; j += all.x) { top = max(top, s[j]); }
    top = simd_max(top);
    if (lane == 0) { part[tid / lanes] = top; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = low;
    for (uint k = 0; k < parts; k++) { top = max(top, part[k]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint j = tid; j < reach; j += all.x) {
        s[j] = exp(s[j] - top);
        sum += s[j];
    }
    sum = simd_sum(sum);
    if (lane == 0) { part[tid / lanes] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sunk ? exp(-top) : 0.0f;
    for (uint k = 0; k < parts; k++) { total += part[k]; }
    for (uint j = tid; j < reach; j += all.x) { s[j] /= total; }
}

kernel void ink_soft(
        device float * scores    [[buffer(0)]],
        constant InkReadArgs & p [[buffer(1)]],
        INK_WHOLE_GROUP(t)) {
    const uint token = p.from + t.x / p.heads;
    const uint reach = p.base + token + 1
        - first_key(p.base, p.window, token);
    soft_row(scores + t.x * p.reach, reach, 0.0f, true, part, tid, lane,
             lanes, all);
}

struct InkHeadArgs { uint headDim; uint heads; uint tokens; uint from; };

kernel void ink_heads(
        device const float * q   [[buffer(0)]],
        device       float * out [[buffer(1)]],
        constant InkHeadArgs & p [[buffer(2)]],
        uint3 t [[thread_position_in_grid]]) {
    out[(t.y * p.tokens + t.z) * p.headDim + t.x] =
        q[((p.from + t.z) * p.heads + t.y) * p.headDim + t.x];
}

struct InkSoftRowsArgs { uint span; uint tokens; uint nRel; uint extent;
                         uint window; uint base; uint first; uint heads;
                         uint from; float scale; };

kernel void ink_soft_rows(
        device       float * scores [[buffer(0)]],
        device const float * r      [[buffer(1)]],
        device const float * table  [[buffer(2)]],
        device const float * sink   [[buffer(3)]],
        device       float * norms  [[buffer(4)]],
        constant InkSoftRowsArgs & p [[buffer(5)]],
        uint3  t     [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]]) {
    const uint token = p.from + t.x % p.tokens;
    const uint here = p.base + token;
    const uint h = token * p.heads + t.x / p.tokens;
    const uint first = first_key(p.base, p.window, token);
    device float * s = scores + t.x * p.span;
    device const float * rel = r + h * p.nRel;
    const float mine = sink[h];
    float top = 0;
    for (uint j = lane; j < p.span; j += lanes) {
        const uint key = p.first + j;
        float out = -INFINITY;
        if (key >= first && key <= here) {
            const uint distance = here - key;
            float bias = 0;
            if (distance < p.extent) {
                for (uint n = 0; n < p.nRel; n++) {
                    bias += table[n + p.nRel * distance] * rel[n];
                }
            }
            out = s[j] * p.scale + bias - mine;
        }
        s[j] = out;
        top = max(top, out);
    }
    top = simd_max(top);
    float sum = 0;
    for (uint j = lane; j < p.span; j += lanes) {
        s[j] = exp(s[j] - top);
        sum += s[j];
    }
    sum = simd_sum(sum) + exp(-top);
    if (lane == 0) { norms[t.x] = 1.0f / sum; }
}

struct InkWindowArgs { uint span; uint ring; uint first; uint last; };

#define INK_WINDOW_KERNEL(NAME, KV)                                    \
kernel void NAME(                                                      \
        device const KV    * values [[buffer(0)]],                     \
        device       float * out    [[buffer(1)]],                     \
        constant InkWindowArgs & p  [[buffer(2)]],                     \
        uint2 t [[thread_position_in_grid]]) {                         \
    const uint key = p.first + t.x;                                    \
    out[t.y * p.span + t.x] = key < p.last                             \
        ? (float) values[t.y * p.ring + key % p.ring] : 0.0f;          \
}

INK_WINDOW_KERNEL(ink_window, float)
INK_WINDOW_KERNEL(ink_window_h, half)

struct InkNearArgs { uint headDim; uint span; uint ring; uint first;
                     uint last; };

#define INK_NEAR_KERNEL(NAME, KV)                                      \
kernel void NAME(                                                      \
        device const KV    * keys [[buffer(0)]],                       \
        device       float * out  [[buffer(1)]],                       \
        constant InkNearArgs & p  [[buffer(2)]],                       \
        uint3 t [[thread_position_in_grid]]) {                         \
    const uint key = p.first + t.y;                                    \
    out[(t.z * p.span + t.y) * p.headDim + t.x] = key < p.last         \
        ? (float) keys[(t.z * p.ring + key % p.ring) * p.headDim + t.x]\
        : 0.0f;                                                        \
}

INK_NEAR_KERNEL(ink_near, float)
INK_NEAR_KERNEL(ink_near_h, half)

kernel void ink_gate(
        device const float * src   [[buffer(0)]],
        device const float * gate  [[buffer(1)]],
        device       float * out   [[buffer(2)]],
        device const float * norms [[buffer(3)]],
        constant InkHeadArgs & p   [[buffer(4)]],
        uint3 t [[thread_position_in_grid]]) {
    const uint at = ((p.from + t.z) * p.heads + t.y) * p.headDim + t.x;
    const uint row = t.y * p.tokens + t.z;
    out[at] = src[row * p.headDim + t.x] * norms[row]
        / (1.0f + exp(-gate[at]));
}

#define INK_ATTEND_KERNEL(NAME, KV)                                    \
kernel void NAME(                                                      \
        device const float * scores [[buffer(0)]],                     \
        device const KV    * values [[buffer(1)]],                     \
        device const float * gate   [[buffer(2)]],                     \
        device       float * out    [[buffer(3)]],                     \
        constant InkReadArgs & p    [[buffer(4)]],                     \
        uint3  t     [[threadgroup_position_in_grid]],                 \
        ushort lane  [[thread_index_in_simdgroup]],                    \
        ushort lanes [[threads_per_simdgroup]]) {                      \
    const uint token = p.from + t.z;                                   \
    const uint first = token * p.heads + t.y * p.per;                  \
    const uint from = first_key(p.base, p.window, token);              \
    const uint reach = p.base + token + 1 - from;                      \
    const uint cap = p.ring;                                           \
    device const float * s = scores                                    \
        + (t.z * p.heads + t.y * p.per) * p.reach;                     \
    device const KV * v = values + (t.y * p.headDim + t.x) * cap;      \
    const uint start = from % cap;                                     \
    float3 acc = 0;                                                    \
    for (uint j = lane; j < reach; j += lanes) {                       \
        const uint at = start + j;                                     \
        acc += float3(s[j], s[p.reach + j], s[2 * p.reach + j])        \
            * (float) v[at >= cap ? at - cap : at];                    \
    }                                                                  \
    for (uint i = 0; i < p.per; i++) {                                 \
        const float sum = simd_sum(acc[i]);                            \
        const uint at = (first + i) * p.headDim + t.x;                 \
        if (lane == 0) { out[at] = sum / (1.0f + exp(-gate[at])); }    \
    }                                                                  \
}

INK_ATTEND_KERNEL(ink_attend, float)
INK_ATTEND_KERNEL(ink_attend_h, half)

kernel void ink_add(
        device const float * a   [[buffer(0)]],
        device const float * b   [[buffer(1)]],
        device       float * out [[buffer(2)]],
        constant uint & n        [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) { out[i] = a[i] + b[i]; }
}

struct InkTopArgs { uint experts; uint used; uint biased; uint scaled; };

kernel void ink_top(
        device const float * routes [[buffer(0)]],
        device const float * bias   [[buffer(1)]],
        device const float * up     [[buffer(2)]],
        device const float * down   [[buffer(3)]],
        device       uint  * ids    [[buffer(4)]],
        device       float * wts    [[buffer(5)]],
        constant InkTopArgs & p     [[buffer(6)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint i = t.x;
    device const float * logits = routes + t.y * p.experts;
    const float mine = 1.0f / (1.0f + exp(-logits[i]));
    const float key = mine + (p.biased != 0 ? bias[i] : 0.0f);
    uint rank = 0;
    for (uint j = 0; j < p.experts; j++) {
        const float other = 1.0f / (1.0f + exp(-logits[j]))
            + (p.biased != 0 ? bias[j] : 0.0f);
        rank += other > key || (other == key && j < i) ? 1 : 0;
    }
    if (rank < p.used) {
        device float * w = wts + t.y * 3 * p.used;
        ids[t.y * p.used + rank] = i;
        w[rank] = mine;
        w[p.used + rank] = p.scaled != 0 ? up[i] : 1.0f;
        w[2 * p.used + rank] = p.scaled != 0 ? down[i] : 1.0f;
    }
}

struct InkRowsArgs { ulong off; uint width; uint rows; uint pair; uint used;
                     uint token; };

#define INK_ROWS_BOUND                                                 \
        device const uchar * w   [[buffer(0)]],                        \
        device const float * x   [[buffer(1)]],                        \
        device       float * out [[buffer(2)]],                        \
        device const uint  * ids [[buffer(3)]],                        \
        constant InkRowsArgs & p [[buffer(4)]]

static inline uint rows_slot(constant InkRowsArgs & p, uint3 t) {
    return t.z * p.used + t.y;
}

static inline device const uchar * rows_weights(
        device const uchar * w, device const uint * ids,
        constant InkRowsArgs & p, uint3 t) {
    const uint blocks = p.width / 64;
    const uint slot = rows_slot(p, t);
    const ulong expert = (ulong) p.rows * blocks * 36;
    return w + p.off + ids[slot] * expert + (ulong) t.x * blocks * 36;
}

static inline float nvfp4_part(device const uchar * row,
                               device const float * v, uint u) {
    device const uchar * q = row + (u / 4) * 36;
    device const float * xb = v + u * 16;
    float part = 0;
    for (uint j = 0; j < 8; j++) {
        const uchar c = q[4 + (u % 4) * 8 + j];
        part += nvfp4_values[c & 15] * xb[j];
        part += nvfp4_values[c >> 4] * xb[j + 8];
    }
    return part * nvfp4_scale(q[u % 4]);
}

kernel void ink_rows(
        INK_ROWS_BOUND,
        uint3 t [[thread_position_in_grid]]) {
    const uint blocks = p.width / 64;
    device const uchar * row = rows_weights(w, ids, p, t);
    device const float * v = x + t.z * p.token + t.y * p.pair;
    float acc = 0;
    for (uint u = 0; u < blocks * 4; u++) { acc += nvfp4_part(row, v, u); }
    out[rows_slot(p, t) * p.rows + t.x] = acc;
}

kernel void ink_row_lanes(
        INK_ROWS_BOUND,
        uint3  t     [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]]) {
    const uint blocks = p.width / 64;
    device const uchar * row = rows_weights(w, ids, p, t);
    device const float * v = x + t.z * p.token + t.y * p.pair;
    float acc = 0;
    for (uint u = lane; u < blocks * 4; u += lanes) {
        acc += nvfp4_part(row, v, u);
    }
    acc = simd_sum(acc);
    if (lane == 0) { out[rows_slot(p, t) * p.rows + t.x] = acc; }
}

struct InkDenseArgs { ulong off; uint width; uint rows; uint bf16; };

kernel void ink_dense(
        device const uchar * w    [[buffer(0)]],
        device const float * xs   [[buffer(1)]],
        device       float * out  [[buffer(2)]],
        constant InkDenseArgs & p [[buffer(3)]],
        uint3  t     [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]]) {
    const uint row = t.x;
    device const float * x = xs + t.y * p.width;
    float acc = 0;
    if (p.bf16 != 0) {
        device const ushort * v = (device const ushort *) (w + p.off)
            + row * p.width;
        for (uint i = lane; i < p.width; i += lanes) {
            acc += as_type<float>((uint) v[i] << 16) * x[i];
        }
    } else {
        device const float * v = (device const float *) (w + p.off)
            + row * p.width;
        for (uint i = lane; i < p.width; i += lanes) { acc += v[i] * x[i]; }
    }
    acc = simd_sum(acc);
    if (lane == 0) { out[t.y * p.rows + row] = acc; }
}

struct InkGatherArgs { uint width; uint used; };

kernel void ink_gather(
        device const float * src   [[buffer(0)]],
        device const uint  * order [[buffer(1)]],
        device       float * out   [[buffer(2)]],
        constant InkGatherArgs & p [[buffer(3)]],
        uint2 t [[thread_position_in_grid]]) {
    out[t.y * p.width + t.x] = src[(order[t.y] / p.used) * p.width + t.x];
}

struct InkSituArgs { uint width; uint used; uint sorted; float beta;
                     float linear; };

kernel void ink_situ(
        device const float * both  [[buffer(0)]],
        device const float * wts   [[buffer(1)]],
        device       float * out   [[buffer(2)]],
        device const uint  * order [[buffer(3)]],
        constant InkSituArgs & p   [[buffer(4)]],
        uint3 t [[thread_position_in_grid]]) {
    const uint slot = t.z * p.used + t.y;
    const uint pair = p.sorted != 0 ? order[slot] : slot;
    const float s = wts[(pair / p.used) * 3 * p.used + p.used
                        + pair % p.used];
    const float g = both[slot * 2 * p.width + t.x] * s;
    float up = both[slot * 2 * p.width + p.width + t.x] * s;
    if (p.linear > 0) { up = p.linear * tanh(up / p.linear); }
    out[slot * p.width + t.x] =
        p.beta * tanh(g / p.beta) / (1.0f + exp(-g)) * up;
}

struct InkSumArgs { uint width; uint used; uint sorted; float scale;
                    float eps; };

kernel void ink_sum(
        device const float * downs [[buffer(0)]],
        device const float * all   [[buffer(1)]],
        device       float * out   [[buffer(2)]],
        device const uint  * place [[buffer(3)]],
        constant InkSumArgs & p    [[buffer(4)]],
        uint2 t [[thread_position_in_grid]]) {
    device const float * wts = all + t.y * 3 * p.used;
    float sum = 0;
    for (uint e = 0; e < p.used; e++) { sum += wts[e]; }
    const float k = p.scale / (sum + p.eps);
    float acc = 0;
    for (uint e = 0; e < p.used; e++) {
        const uint slot = t.y * p.used + e;
        const uint row = p.sorted != 0 ? place[slot] : slot;
        acc += wts[e] * wts[2 * p.used + e] * downs[row * p.width + t.x];
    }
    out[t.y * p.width + t.x] = acc * k;
}

struct InkFuseArgs { uint width; uint stride; float w0; float w1; float w2;
                     float w3; };

kernel void ink_fuse(
        device const float * taps [[buffer(0)]],
        device       float * out  [[buffer(1)]],
        constant InkFuseArgs & p  [[buffer(2)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint at = t.y * p.width + t.x;
    out[at] = p.w0 * taps[at] + p.w1 * taps[p.stride + at]
        + p.w2 * taps[2 * p.stride + at] + p.w3 * taps[3 * p.stride + at];
}

struct InkRopeArgs { uint headDim; uint heads; uint pairs; uint pos;
                     float base; };

kernel void ink_rope(
        device float * x         [[buffer(0)]],
        constant InkRopeArgs & p [[buffer(1)]],
        uint3 t [[thread_position_in_grid]]) {
    const uint a = (t.z * p.heads + t.y) * p.headDim + t.x;
    const float angle = (float) (p.pos + t.z) * pow(p.base, (float) t.x);
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float x0 = x[a];
    const float x1 = x[a + p.pairs];
    x[a] = x0 * c - x1 * s;
    x[a + p.pairs] = x0 * s + x1 * c;
}

struct InkDstoreArgs { uint width; uint ring; uint pos; };

kernel void ink_dstore(
        device const float * k      [[buffer(0)]],
        device const float * v      [[buffer(1)]],
        device       half  * keys   [[buffer(2)]],
        device       half  * values [[buffer(3)]],
        constant InkDstoreArgs & p  [[buffer(4)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint slot = (p.pos + t.y) % p.ring;
    keys[(ulong) slot * p.width + t.x] = (half) k[t.y * p.width + t.x];
    values[(ulong) t.x * p.ring + slot] = (half) v[t.y * p.width + t.x];
}

struct InkDscoresArgs { uint headDim; uint heads; uint per; uint kvDim;
                        uint seen; uint from; uint total; uint rows;
                        uint ring; float scale; };

kernel void ink_dscores(
        device const float * q      [[buffer(0)]],
        device const half  * past   [[buffer(1)]],
        device const float * block  [[buffer(2)]],
        device       float * scores [[buffer(3)]],
        constant InkDscoresArgs & p [[buffer(4)]],
        uint2 t [[thread_position_in_grid]]) {
    const uint heads = p.rows * p.per;
    const uint at = t.y * p.headDim;
    uint from[24];
    float dot[24];
    for (uint i = 0; i < heads; i++) {
        from[i] = ((i / p.per) * p.heads + t.y * p.per + i % p.per)
            * p.headDim;
        dot[i] = 0;
    }
    if (t.x < p.seen) {
        device const half * k = past
            + (ulong) ((p.from + t.x) % p.ring) * p.kvDim + at;
        for (uint d = 0; d < p.headDim; d++) {
            const float v = (float) k[d];
            for (uint i = 0; i < heads; i++) {
                dot[i] += q[from[i] + d] * v;
            }
        }
    } else {
        device const float * k = block + (t.x - p.seen) * p.kvDim + at;
        for (uint d = 0; d < p.headDim; d++) {
            const float v = k[d];
            for (uint i = 0; i < heads; i++) {
                dot[i] += q[from[i] + d] * v;
            }
        }
    }
    for (uint i = 0; i < heads; i++) {
        scores[(ulong) (from[i] / p.headDim) * p.total + t.x] =
            dot[i] * p.scale;
    }
}

kernel void ink_dsoft(
        device float * scores    [[buffer(0)]],
        constant uint & count    [[buffer(1)]],
        INK_WHOLE_GROUP(g)) {
    soft_row(scores + (ulong) g.x * count, count, -INFINITY, false, part,
             tid, lane, lanes, all);
}

struct InkDattendArgs { uint headDim; uint heads; uint per; uint kvDim;
                        uint seen; uint from; uint chunk; uint total;
                        uint rows; uint ring; };

kernel void ink_dattend(
        device const float * scores [[buffer(0)]],
        device const half  * past   [[buffer(1)]],
        device const float * block  [[buffer(2)]],
        device       float * parts  [[buffer(3)]],
        constant InkDattendArgs & p [[buffer(4)]],
        uint2  t   [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint col = t.y * p.headDim + tid;
    const uint heads = p.rows * p.per;
    const uint lo = t.x * p.chunk;
    const uint hi = min(p.total, lo + p.chunk);
    const uint seen = min(hi, p.seen);
    ulong row[24];
    float acc[24];
    for (uint i = 0; i < heads; i++) {
        row[i] = (ulong) ((i / p.per) * p.heads + t.y * p.per + i % p.per)
            * p.total;
        acc[i] = 0;
    }
    device const half * column = past + (ulong) col * p.ring;
    uint slot = (p.from + lo) % p.ring;
    for (uint j = lo; j < seen; j++) {
        const float v = (float) column[slot];
        slot = slot + 1 == p.ring ? 0 : slot + 1;
        for (uint i = 0; i < heads; i++) {
            acc[i] += scores[row[i] + j] * v;
        }
    }
    for (uint j = max(lo, p.seen); j < hi; j++) {
        const float v = block[(j - p.seen) * p.kvDim + col];
        for (uint i = 0; i < heads; i++) {
            acc[i] += scores[row[i] + j] * v;
        }
    }
    device float * out = parts
        + (ulong) (t.x * (p.heads / p.per) + t.y) * 24 * p.headDim + tid;
    for (uint i = 0; i < heads; i++) { out[i * p.headDim] = acc[i]; }
}

struct InkDsumArgs { uint headDim; uint heads; uint per; uint chunks; };

kernel void ink_dsum(
        device const float * parts [[buffer(0)]],
        device       float * out   [[buffer(1)]],
        constant InkDsumArgs & p   [[buffer(2)]],
        uint3 t [[thread_position_in_grid]]) {
    const uint h = (t.y / p.per) * p.heads + t.z * p.per + t.y % p.per;
    const uint heads = p.heads / p.per;
    float sum = 0;
    for (uint c = 0; c < p.chunks; c++) {
        sum += parts[((ulong) (c * heads + t.z) * 24 + t.y) * p.headDim
                     + t.x];
    }
    out[h * p.headDim + t.x] = sum;
}

kernel void ink_dsilu(
        device const float * gate [[buffer(0)]],
        device const float * up   [[buffer(1)]],
        device       float * out  [[buffer(2)]],
        constant uint & n         [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) {
        const float g = gate[i];
        out[i] = g / (1.0f + exp(-g)) * up[i];
    }
}

static inline float q8_at(device const uchar * row, uint i) {
    device const uchar * b = row + (i / 32) * 34;
    const ushort bits = (ushort) b[0] | ((ushort) b[1] << 8);
    return (float) as_type<half>(bits) * (float) (char) b[2 + i % 32];
}

struct InkMjoinArgs { ulong off; uint rank; uint width; uint step;
                      uint rowBytes; };

kernel void ink_mjoin(
        device const float * state  [[buffer(0)]],
        device const uchar * table  [[buffer(1)]],
        device const uint  * tokens [[buffer(2)]],
        device const float * hidden [[buffer(3)]],
        device const float * mark   [[buffer(4)]],
        device       float * out    [[buffer(5)]],
        constant InkMjoinArgs & p   [[buffer(6)]],
        uint i [[thread_position_in_grid]]) {
    const uint r = p.rank;
    const uint n = p.width;
    if (i < r) {
        out[i] = state[i];
    } else if (i < 2 * r) {
        out[i] = q8_at(table + p.off
                       + (ulong) tokens[p.step - 1] * p.rowBytes, i - r);
    } else if (i < 2 * r + n) {
        out[i] = hidden[p.step * n + i - 2 * r];
    } else if (i < 2 * r + 2 * n) {
        out[i] = mark[i - 2 * r - n];
    }
}

kernel void ink_mstate(
        device const float * raw    [[buffer(0)]],
        device const float * bias   [[buffer(1)]],
        device       float * state  [[buffer(2)]],
        device       float * latent [[buffer(3)]],
        constant uint & rank        [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    if (i < rank) {
        const float gate = 1.0f / (1.0f + exp(-(raw[i] + bias[i])));
        const float cand = tanh(raw[rank + i] + bias[rank + i]);
        latent[i] = tanh(raw[2 * rank + i] + bias[2 * rank + i]);
        state[i] = cand + gate * (state[i] - cand);
    }
}

struct InkMlogitsArgs { uint vocab; uint from; };

kernel void ink_mlogits(
        device const float * base [[buffer(0)]],
        device const float * bias [[buffer(1)]],
        device const float * fold [[buffer(2)]],
        device       float * out  [[buffer(3)]],
        constant InkMlogitsArgs & p [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    if (i < p.vocab) { out[i] = base[p.from + i] + bias[i] + fold[i]; }
}

struct InkMsureArgs { uint vocab; uint step; float cap; };

kernel void ink_msure(
        device const float * logits [[buffer(0)]],
        device const uint  * tokens [[buffer(1)]],
        device       float * sure   [[buffer(2)]],
        constant InkMsureArgs & p   [[buffer(3)]],
        threadgroup float  * part   [[threadgroup(0)]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort lanes [[threads_per_simdgroup]],
        uint3  all   [[threads_per_threadgroup]]) {
    const float cap = p.cap;
    const float raw = logits[tokens[p.step]];
    const float top = cap > 0 ? cap * tanh(raw / cap) : raw;
    float sum = 0;
    for (uint i = tid; i < p.vocab; i += all.x) {
        const float v = cap > 0 ? cap * tanh(logits[i] / cap)
                                : logits[i];
        sum += exp(v - top);
    }
    sum = simd_sum(sum);
    if (lane == 0) { part[tid / lanes] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0;
        for (uint k = 0; k < all.x / lanes; k++) { total += part[k]; }
        sure[p.step] = 1.0f / total;
    }
}
