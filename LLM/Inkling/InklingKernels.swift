import Foundation

enum InklingKernels {

    static let names = [
        "ink_unit", "ink_dots", "ink_blend", "ink_ctrl_down",
        "ink_ctrl_mix", "ink_conv", "ink_clip", "ink_copy", "ink_scores",
        "ink_soft", "ink_attend", "ink_add", "ink_top", "ink_rows",
        "ink_situ", "ink_sum", "ink_dense", "ink_past", "ink_row_lanes",
        "ink_gather", "ink_mix", "ink_store", "ink_heads",
        "ink_soft_rows", "ink_window", "ink_gate", "ink_near", "ink_keep",
        "ink_chosen", "ink_grow", "ink_fuse", "ink_rope", "ink_dscores",
        "ink_dsoft", "ink_dattend", "ink_dsilu", "ink_mjoin", "ink_mstate",
        "ink_mlogits", "ink_msure", "ink_dstore", "ink_dsum",
    ]

    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct A {
        uint a; uint b; uint c; uint d; uint e; uint f; uint g; uint h;
        uint n; uint m;
        float x; float y; float z; float w; float u; float v;
        ulong off;
    };

    constant float nvfp4_values[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };

    static inline float nvfp4_scale(uchar x) {
        const int e = (x >> 3) & 15;
        const float m = (float) (x & 7);
        const float raw = e == 0 ? ldexp(m, -9) : ldexp(1.0f + m / 8.0f, e - 7);
        return x == 0 || x == 0x7F ? 0.0f : raw * 0.5f;
    }

    static inline uint pick(constant A & p, uint s) {
        return s == 0 ? p.d : s == 1 ? p.e : s == 2 ? p.f : s == 3 ? p.g : p.h;
    }

    static inline uint first_key(constant A & p, uint token) {
        const uint at = p.f + token + 1;
        return p.e == 0 || at < p.e ? 0 : at - p.e;
    }

    kernel void ink_unit(
            device const float * src    [[buffer(0)]],
            device       float * dst    [[buffer(1)]],
            device const float * weight [[buffer(2)]],
            constant A         & p      [[buffer(3)]],
            threadgroup float  * part   [[threadgroup(0)]],
            uint3  g     [[threadgroup_position_in_grid]],
            ushort tid   [[thread_index_in_threadgroup]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]],
            uint3  all   [[threads_per_threadgroup]]) {
        device const float * from = src + g.x * p.a;
        device float * to = dst + g.x * p.a;
        float ss = 0;
        for (uint i = tid; i < p.a; i += all.x) { ss += from[i] * from[i]; }
        ss = simd_sum(ss);
        if (lane == 0) { part[tid / lanes] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint k = 0; k < all.x / lanes; k++) { total += part[k]; }
        const float s = rsqrt(total / (float) p.a + p.x);
        for (uint i = tid; i < p.a; i += all.x) {
            to[i] = from[i] * s * (p.c != 0 ? weight[i] : 1.0f);
        }
    }

    static inline float state_at(device const float * base, constant A & p,
                                 uint st, uint i, float cur) {
        return st + 1 < p.b ? base[pick(p, st) * p.m + i] : cur;
    }

    kernel void ink_mix(
            device const float * xs      [[buffer(0)]],
            device       float * units   [[buffer(1)]],
            device const float * queries [[buffer(2)]],
            device       float * outs    [[buffer(3)]],
            device const float * w0      [[buffer(4)]],
            device const float * w1      [[buffer(5)]],
            device const float * w2      [[buffer(6)]],
            constant A         & p       [[buffer(7)]],
            threadgroup float  * part    [[threadgroup(0)]],
            uint3  g     [[threadgroup_position_in_grid]],
            ushort tid   [[thread_index_in_threadgroup]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]],
            uint3  all   [[threads_per_threadgroup]]) {
        const uint n = p.a;
        const uint groups = all.x / lanes;
        const uint mine = tid / lanes;
        device const float * x = xs + g.x * n;
        device float * base = units + g.x * n;
        device float * scratch = base + pick(p, p.b - 1) * p.m;
        threadgroup float * dots = part + groups;
        threadgroup float * sums = dots + groups * 20;
        float ss = 0;
        for (uint i = tid; i < n; i += all.x) { ss += x[i] * x[i]; }
        ss = simd_sum(ss);
        if (lane == 0) { part[mine] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint k = 0; k < groups; k++) { total += part[k]; }
        const float s = rsqrt(total / (float) n + p.y);
        float acc[20];
        for (uint j = 0; j < 20; j++) { acc[j] = 0; }
        for (uint i = tid; i < n; i += all.x) {
            const float cur = x[i] * s;
            scratch[i] = cur;
            for (uint st = 0; st < p.b; st++) {
                const float u = state_at(base, p, st, i, cur);
                for (uint q = 0; q < p.c; q++) {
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
        for (uint q = 0; q < p.c; q++) {
            float top = -INFINITY;
            for (uint st = 0; st < p.b; st++) {
                float v = 0;
                for (uint k = 0; k < groups; k++) {
                    v += dots[k * 20 + q * 5 + st];
                }
                w[q * 5 + st] = v * p.x;
                top = max(top, v * p.x);
            }
            float sum = 0;
            for (uint st = 0; st < p.b; st++) {
                w[q * 5 + st] = exp(w[q * 5 + st] - top);
                sum += w[q * 5 + st];
            }
            for (uint st = 0; st < p.b; st++) { w[q * 5 + st] /= sum; }
        }
        float rs[4] = { 1, 1, 1, 1 };
        if (p.n != 0) {
            float sq[4] = { 0, 0, 0, 0 };
            for (uint i = tid; i < n; i += all.x) {
                for (uint q = 0; q < p.c; q++) {
                    float v = 0;
                    for (uint st = 0; st < p.b; st++) {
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
            for (uint q = 0; q < p.c; q++) {
                float t = 0;
                for (uint k = 0; k < groups; k++) { t += sums[k * 4 + q]; }
                rs[q] = rsqrt(t / (float) n + p.z);
            }
        }
        for (uint i = tid; i < n; i += all.x) {
            for (uint q = 0; q < p.c; q++) {
                float v = 0;
                for (uint st = 0; st < p.b; st++) {
                    v += w[q * 5 + st] * state_at(base, p, st, i, x[i] * s);
                }
                device const float * wq = q == 0 ? w0 : q == 1 ? w1 : w2;
                outs[q * p.m + g.x * n + i] =
                    p.n != 0 ? v * rs[q] * wq[i] : v;
            }
        }
    }

    kernel void ink_dots(
            device const float * units   [[buffer(0)]],
            device const float * queries [[buffer(1)]],
            device       float * scores  [[buffer(2)]],
            constant A         & p       [[buffer(3)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        device const float * u = units + pick(p, t.x) * p.m + t.z * p.a;
        device const float * q = queries + t.y * p.a;
        float acc = 0;
        for (uint i = lane; i < p.a; i += lanes) { acc += u[i] * q[i]; }
        acc = simd_sum(acc);
        if (lane == 0) { scores[t.z * 64 + t.y * 8 + t.x] = acc * p.x; }
    }

    kernel void ink_blend(
            device const float * units  [[buffer(0)]],
            device const float * scores [[buffer(1)]],
            device       float * out    [[buffer(2)]],
            constant A         & p      [[buffer(3)]],
            uint3 t [[thread_position_in_grid]]) {
        device const float * sc = scores + t.z * 64 + t.y * 8;
        float top = sc[0];
        for (uint s = 1; s < p.b; s++) { top = max(top, sc[s]); }
        float sum = 0;
        float acc = 0;
        for (uint s = 0; s < p.b; s++) {
            const float e = exp(sc[s] - top);
            sum += e;
            acc += e * units[pick(p, s) * p.m + t.z * p.a + t.x];
        }
        out[t.y * p.m + t.z * p.a + t.x] = acc / sum;
    }

    kernel void ink_ctrl_down(
            device const float * curs  [[buffer(0)]],
            device const float * msgs  [[buffer(1)]],
            device const float * down  [[buffer(2)]],
            device       float * g     [[buffer(3)]],
            constant A         & p     [[buffer(4)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        device const float * cur = curs + t.y * p.a;
        device const float * msg = msgs + t.y * p.a;
        device const float * w = down + t.x * 2 * p.a;
        float a = 0;
        float b = 0;
        float sc = 0;
        float sm = 0;
        for (uint i = lane; i < p.a; i += lanes) {
            a += w[i] * cur[i];
            b += w[p.a + i] * msg[i];
            sc += cur[i] * cur[i];
            sm += msg[i] * msg[i];
        }
        a = simd_sum(a);
        b = simd_sum(b);
        sc = simd_sum(sc);
        sm = simd_sum(sm);
        if (lane == 0) {
            g[t.y * p.b + t.x] = a * rsqrt(sc / (float) p.a + p.x)
                + b * rsqrt(sm / (float) p.a + p.x);
        }
    }

    kernel void ink_ctrl_mix(
            device const float * cur    [[buffer(0)]],
            device const float * msg    [[buffer(1)]],
            device const float * gain   [[buffer(2)]],
            device const float * forget [[buffer(3)]],
            device const float * gs     [[buffer(4)]],
            device       float * out    [[buffer(5)]],
            constant A         & p      [[buffer(6)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint i = t.x;
        device const float * g = gs + t.y * p.b;
        float gained = 0;
        float forgot = 0;
        for (uint r = 0; r < p.b; r++) {
            gained += gain[i * p.b + r] * g[r];
            forgot += forget[i * p.b + r] * g[r];
        }
        const uint at = t.y * p.a + i;
        out[at] = cur[at] * (1.0f - tanh(forgot)) + tanh(gained) * msg[at];
    }

    static inline float earlier(device const float * cur,
                                device const float * past, uint width,
                                uint taps, uint c, uint token, uint lag) {
        return lag <= token ? cur[(token - lag) * width + c]
                            : past[(taps - 1 - (lag - token)) * width + c];
    }

    kernel void ink_conv(
            device const float * cur    [[buffer(0)]],
            device const float * weight [[buffer(1)]],
            device       float * past   [[buffer(2)]],
            device const float * taps   [[buffer(3)]],
            device       float * out    [[buffer(4)]],
            constant A         & p      [[buffer(5)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint c = t.x;
        const uint n = p.b;
        const float now = cur[t.y * p.a + c];
        float acc = 0;
        for (uint j = 0; j < n; j++) {
            acc += earlier(cur, past, p.a, n, c, t.y, n - 1 - j)
                * weight[j + n * c];
        }
        if (p.c != 0) {
            const uint h = c / (p.a / p.d);
            device const float * mine = taps + t.y * n * p.d + n * h;
            for (uint lag = 0; lag < n; lag++) {
                acc += earlier(cur, past, p.a, n, c, t.y, lag) * mine[lag];
            }
        }
        if (p.n == 1) {
            for (uint j = 0; j + 2 < n; j++) {
                past[j * p.a + c] = past[(j + 1) * p.a + c];
            }
            past[(n - 2) * p.a + c] = now;
        }
        out[t.y * p.a + c] = (now + acc) * p.x;
    }

    kernel void ink_past(
            device const float * cur  [[buffer(0)]],
            device       float * past [[buffer(1)]],
            constant A         & p    [[buffer(2)]],
            uint c [[thread_position_in_grid]]) {
        const uint kept = p.b - 1;
        for (uint j = 0; j < kept; j++) {
            const uint at = j + p.n;
            past[j * p.a + c] = at < kept ? past[at * p.a + c]
                                          : cur[(at - kept) * p.a + c];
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

    kernel void ink_clip(
            device const float * x1     [[buffer(0)]],
            device const float * scale1 [[buffer(1)]],
            device       float * dst1   [[buffer(2)]],
            device const float * x2     [[buffer(3)]],
            device const float * scale2 [[buffer(4)]],
            device       float * dst2   [[buffer(5)]],
            constant A         & p      [[buffer(6)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint row = t.x;
        const float tau = p.u == 0 ? 1.0f
            : 1.0f + p.u * log(max(1.0f, (float) (p.m + t.y + 1) / p.v));
        if (row < p.a) {
            const uint at = (t.y * p.a + row) * p.b;
            clip_row(x1 + at, scale1 + row * p.b, dst1 + at, p.b, p.c, p.d,
                     p.x, p.y * tau, p.z);
        } else {
            const uint r = row - p.a;
            const uint at = (t.y * p.e + r) * p.f;
            clip_row(x2 + at, scale2 + r * p.f, dst2 + at, p.f, p.g, p.h,
                     p.w, p.y * tau, p.z);
        }
    }

    kernel void ink_store(
            device const float * k      [[buffer(0)]],
            device const float * v      [[buffer(1)]],
            device       KV    * keys   [[buffer(2)]],
            device       KV    * values [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint head = t.x / p.b;
        const uint d = t.x % p.b;
        const uint at = (p.f + t.y) % p.c;
        keys[(head * p.c + at) * p.b + d] = (KV) k[t.y * p.a + t.x];
        values[(head * p.b + d) * p.c + at] = (KV) v[t.y * p.a + t.x];
    }

    kernel void ink_keep(
            device KV * keys   [[buffer(0)]],
            device KV * values [[buffer(1)]],
            device KV * saved  [[buffer(2)]],
            constant A   & p      [[buffer(3)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint head = t.x / p.b;
        const uint d = t.x % p.b;
        const uint at = (p.g + t.y) % p.c;
        const uint key = (head * p.c + at) * p.b + d;
        const uint value = (head * p.b + d) * p.c + at;
        const uint row = t.y * p.a + t.x;
        if (p.d == 0) {
            saved[row] = keys[key];
            saved[p.e * p.a + row] = values[value];
        } else {
            keys[key] = saved[row];
            values[value] = saved[p.e * p.a + row];
        }
    }

    kernel void ink_grow(
            device const KV * keys   [[buffer(0)]],
            device const KV * values [[buffer(1)]],
            device       KV * k      [[buffer(2)]],
            device       KV * v      [[buffer(3)]],
            constant A      & p      [[buffer(4)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint head = t.x / p.b;
        const uint d = t.x % p.b;
        k[(head * p.d + t.y) * p.b + d] = keys[(head * p.c + t.y) * p.b + d];
        v[(head * p.b + d) * p.d + t.y] = values[(head * p.b + d) * p.c + t.y];
    }

    kernel void ink_chosen(
            device const uchar * w   [[buffer(0)]],
            device const uint  * ids [[buffer(1)]],
            device       uint  * out [[buffer(2)]],
            constant A         & p   [[buffer(3)]],
            uint2 t [[thread_position_in_grid]]) {
        device const uint * from = (device const uint *)
            (w + p.off + (ulong) ids[t.y] * p.a * 4);
        out[t.y * p.a + t.x] = from[t.x];
    }

    kernel void ink_copy(
            device const float * src [[buffer(0)]],
            device       float * dst [[buffer(1)]],
            constant A         & p   [[buffer(2)]],
            uint i [[thread_position_in_grid]]) {
        if (i < p.a) { dst[i] = src[i]; }
    }

    kernel void ink_scores(
            device const float * q      [[buffer(0)]],
            device const KV    * keys   [[buffer(1)]],
            device const float * r      [[buffer(2)]],
            device const float * table  [[buffer(3)]],
            device const float * sink   [[buffer(4)]],
            device       float * scores [[buffer(5)]],
            constant A         & p      [[buffer(6)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint token = p.m + t.z;
        const uint here = p.f + token;
        const uint from = first_key(p, token);
        if (t.x < here + 1 - from) {
            const uint first = token * p.n + t.y * p.b;
            const uint key = from + t.x;
            const uint cap = (uint) p.off;
            device const KV * kv = keys + (t.y * cap + key % cap) * p.a;
            device const float * qv = q + first * p.a;
            float3 dot = 0;
            for (uint i = 0; i < p.a; i++) {
                dot += float3(qv[i], qv[p.a + i], qv[2 * p.a + i])
                    * (float) kv[i];
            }
            const uint distance = here - key;
            for (uint j = 0; j < p.b; j++) {
                const uint h = first + j;
                float bias = 0;
                if (distance < p.d) {
                    for (uint n = 0; n < p.c; n++) {
                        bias += table[n + p.c * distance] * r[h * p.c + n];
                    }
                }
                scores[(t.z * p.n + t.y * p.b + j) * p.h + t.x] =
                    dot[j] * p.x + bias - sink[h];
            }
        }
    }

    kernel void ink_soft(
            device float * scores [[buffer(0)]],
            constant A   & p      [[buffer(1)]],
            threadgroup float * part [[threadgroup(0)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort tid   [[thread_index_in_threadgroup]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]],
            uint3  all   [[threads_per_threadgroup]]) {
        const uint token = p.m + t.x / p.n;
        const uint reach = p.f + token + 1 - first_key(p, token);
        const uint parts = all.x / lanes;
        device float * s = scores + t.x * p.h;
        float top = 0;
        for (uint j = tid; j < reach; j += all.x) { top = max(top, s[j]); }
        top = simd_max(top);
        if (lane == 0) { part[tid / lanes] = top; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        top = 0;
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
        float total = exp(-top);
        for (uint k = 0; k < parts; k++) { total += part[k]; }
        for (uint j = tid; j < reach; j += all.x) { s[j] /= total; }
    }

    kernel void ink_heads(
            device const float * q   [[buffer(0)]],
            device       float * out [[buffer(1)]],
            constant A         & p   [[buffer(2)]],
            uint3 t [[thread_position_in_grid]]) {
        out[(t.y * p.c + t.z) * p.a + t.x] =
            q[((p.m + t.z) * p.b + t.y) * p.a + t.x];
    }

    kernel void ink_soft_rows(
            device       float * scores [[buffer(0)]],
            device const float * r      [[buffer(1)]],
            device const float * table  [[buffer(2)]],
            device const float * sink   [[buffer(3)]],
            device       float * norms  [[buffer(4)]],
            constant A         & p      [[buffer(5)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        const uint token = p.m + t.x % p.b;
        const uint here = p.f + token;
        const uint h = token * p.n + t.x / p.b;
        const uint first = first_key(p, token);
        device float * s = scores + t.x * p.a;
        device const float * rel = r + h * p.c;
        const float mine = sink[h];
        float top = 0;
        for (uint j = lane; j < p.a; j += lanes) {
            const uint key = p.g + j;
            float out = -INFINITY;
            if (key >= first && key <= here) {
                const uint distance = here - key;
                float bias = 0;
                if (distance < p.d) {
                    for (uint n = 0; n < p.c; n++) {
                        bias += table[n + p.c * distance] * rel[n];
                    }
                }
                out = s[j] * p.x + bias - mine;
            }
            s[j] = out;
            top = max(top, out);
        }
        top = simd_max(top);
        float sum = 0;
        for (uint j = lane; j < p.a; j += lanes) {
            s[j] = exp(s[j] - top);
            sum += s[j];
        }
        sum = simd_sum(sum) + exp(-top);
        if (lane == 0) { norms[t.x] = 1.0f / sum; }
    }

    kernel void ink_window(
            device const KV    * values [[buffer(0)]],
            device       float * out    [[buffer(1)]],
            constant A         & p      [[buffer(2)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint key = p.g + t.x;
        out[t.y * p.a + t.x] =
            key < p.h ? (float) values[t.y * p.c + key % p.c] : 0.0f;
    }

    kernel void ink_near(
            device const KV    * keys [[buffer(0)]],
            device       float * out  [[buffer(1)]],
            constant A         & p    [[buffer(2)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint key = p.g + t.y;
        out[(t.z * p.b + t.y) * p.a + t.x] = key < p.h
            ? (float) keys[(t.z * p.c + key % p.c) * p.a + t.x] : 0.0f;
    }

    kernel void ink_gate(
            device const float * src   [[buffer(0)]],
            device const float * gate  [[buffer(1)]],
            device       float * out   [[buffer(2)]],
            device const float * norms [[buffer(3)]],
            constant A         & p     [[buffer(4)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint at = ((p.m + t.z) * p.b + t.y) * p.a + t.x;
        const uint row = t.y * p.c + t.z;
        out[at] = src[row * p.a + t.x] * norms[row]
            / (1.0f + exp(-gate[at]));
    }

    kernel void ink_attend(
            device const float * scores [[buffer(0)]],
            device const KV    * values [[buffer(1)]],
            device const float * gate   [[buffer(2)]],
            device       float * out    [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        const uint token = p.m + t.z;
        const uint first = token * p.n + t.y * p.b;
        const uint from = first_key(p, token);
        const uint reach = p.f + token + 1 - from;
        const uint cap = (uint) p.off;
        device const float * s = scores + (t.z * p.n + t.y * p.b) * p.h;
        device const KV * v = values + (t.y * p.a + t.x) * cap;
        const uint start = from % cap;
        float3 acc = 0;
        for (uint j = lane; j < reach; j += lanes) {
            const uint at = start + j;
            acc += float3(s[j], s[p.h + j], s[2 * p.h + j])
                * (float) v[at >= cap ? at - cap : at];
        }
        for (uint i = 0; i < p.b; i++) {
            const float sum = simd_sum(acc[i]);
            const uint at = (first + i) * p.a + t.x;
            if (lane == 0) { out[at] = sum / (1.0f + exp(-gate[at])); }
        }
    }

    kernel void ink_add(
            device const float * a   [[buffer(0)]],
            device const float * b   [[buffer(1)]],
            device       float * out [[buffer(2)]],
            constant A         & p   [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
        if (i < p.a) { out[i] = a[i] + b[i]; }
    }

    kernel void ink_top(
            device const float * routes [[buffer(0)]],
            device const float * bias   [[buffer(1)]],
            device const float * up     [[buffer(2)]],
            device const float * down   [[buffer(3)]],
            device       uint  * ids    [[buffer(4)]],
            device       float * wts    [[buffer(5)]],
            constant A         & p      [[buffer(6)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint i = t.x;
        device const float * logits = routes + t.y * p.a;
        const float mine = 1.0f / (1.0f + exp(-logits[i]));
        const float key = mine + (p.c != 0 ? bias[i] : 0.0f);
        uint rank = 0;
        for (uint j = 0; j < p.a; j++) {
            const float other = 1.0f / (1.0f + exp(-logits[j]))
                + (p.c != 0 ? bias[j] : 0.0f);
            rank += other > key || (other == key && j < i) ? 1 : 0;
        }
        if (rank < p.b) {
            device float * w = wts + t.y * 3 * p.b;
            ids[t.y * p.b + rank] = i;
            w[rank] = mine;
            w[p.b + rank] = p.d != 0 ? up[i] : 1.0f;
            w[2 * p.b + rank] = p.d != 0 ? down[i] : 1.0f;
        }
    }

    kernel void ink_rows(
            device const uchar * w   [[buffer(0)]],
            device const float * x   [[buffer(1)]],
            device       float * out [[buffer(2)]],
            device const uint  * ids [[buffer(3)]],
            constant A         & p   [[buffer(4)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint blocks = p.a / 64;
        const uint slot = t.z * p.d + t.y;
        const ulong expert = (ulong) p.b * blocks * 36;
        device const uchar * row = w + p.off + ids[slot] * expert
            + (ulong) t.x * blocks * 36;
        device const float * v = x + t.z * p.e + t.y * p.c;
        float acc = 0;
        for (uint u = 0; u < blocks * 4; u++) {
            device const uchar * q = row + (u / 4) * 36;
            device const float * xb = v + u * 16;
            float part = 0;
            for (uint j = 0; j < 8; j++) {
                const uchar c = q[4 + (u % 4) * 8 + j];
                part += nvfp4_values[c & 15] * xb[j];
                part += nvfp4_values[c >> 4] * xb[j + 8];
            }
            acc += part * nvfp4_scale(q[u % 4]);
        }
        out[slot * p.b + t.x] = acc;
    }

    kernel void ink_row_lanes(
            device const uchar * w   [[buffer(0)]],
            device const float * x   [[buffer(1)]],
            device       float * out [[buffer(2)]],
            device const uint  * ids [[buffer(3)]],
            constant A         & p   [[buffer(4)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        const uint blocks = p.a / 64;
        const uint slot = t.z * p.d + t.y;
        const ulong expert = (ulong) p.b * blocks * 36;
        device const uchar * row = w + p.off + ids[slot] * expert
            + (ulong) t.x * blocks * 36;
        device const float * v = x + t.z * p.e + t.y * p.c;
        float acc = 0;
        for (uint u = lane; u < blocks * 4; u += lanes) {
            device const uchar * q = row + (u / 4) * 36;
            device const float * xb = v + u * 16;
            float part = 0;
            for (uint j = 0; j < 8; j++) {
                const uchar c = q[4 + (u % 4) * 8 + j];
                part += nvfp4_values[c & 15] * xb[j];
                part += nvfp4_values[c >> 4] * xb[j + 8];
            }
            acc += part * nvfp4_scale(q[u % 4]);
        }
        acc = simd_sum(acc);
        if (lane == 0) { out[slot * p.b + t.x] = acc; }
    }

    kernel void ink_dense(
            device const uchar * w   [[buffer(0)]],
            device const float * xs  [[buffer(1)]],
            device       float * out [[buffer(2)]],
            constant A         & p   [[buffer(3)]],
            uint3  t     [[threadgroup_position_in_grid]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]]) {
        const uint row = t.x;
        device const float * x = xs + t.y * p.a;
        float acc = 0;
        if (p.c != 0) {
            device const ushort * v = (device const ushort *) (w + p.off)
                + row * p.a;
            for (uint i = lane; i < p.a; i += lanes) {
                acc += as_type<float>((uint) v[i] << 16) * x[i];
            }
        } else {
            device const float * v = (device const float *) (w + p.off)
                + row * p.a;
            for (uint i = lane; i < p.a; i += lanes) { acc += v[i] * x[i]; }
        }
        acc = simd_sum(acc);
        if (lane == 0) { out[t.y * p.b + row] = acc; }
    }

    kernel void ink_gather(
            device const float * src   [[buffer(0)]],
            device const uint  * order [[buffer(1)]],
            device       float * out   [[buffer(2)]],
            constant A         & p     [[buffer(3)]],
            uint2 t [[thread_position_in_grid]]) {
        out[t.y * p.a + t.x] = src[(order[t.y] / p.b) * p.a + t.x];
    }

    kernel void ink_situ(
            device const float * both  [[buffer(0)]],
            device const float * wts   [[buffer(1)]],
            device       float * out   [[buffer(2)]],
            device const uint  * order [[buffer(3)]],
            constant A         & p     [[buffer(4)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint slot = t.z * p.b + t.y;
        const uint pair = p.c != 0 ? order[slot] : slot;
        const float s = wts[(pair / p.b) * 3 * p.b + p.b + pair % p.b];
        const float g = both[slot * 2 * p.a + t.x] * s;
        float up = both[slot * 2 * p.a + p.a + t.x] * s;
        if (p.y > 0) { up = p.y * tanh(up / p.y); }
        out[slot * p.a + t.x] = p.x * tanh(g / p.x) / (1.0f + exp(-g)) * up;
    }

    kernel void ink_sum(
            device const float * downs [[buffer(0)]],
            device const float * all   [[buffer(1)]],
            device       float * out   [[buffer(2)]],
            device const uint  * place [[buffer(3)]],
            constant A         & p     [[buffer(4)]],
            uint2 t [[thread_position_in_grid]]) {
        device const float * wts = all + t.y * 3 * p.b;
        float sum = 0;
        for (uint e = 0; e < p.b; e++) { sum += wts[e]; }
        const float k = p.x / (sum + p.y);
        float acc = 0;
        for (uint e = 0; e < p.b; e++) {
            const uint slot = t.y * p.b + e;
            const uint row = p.c != 0 ? place[slot] : slot;
            acc += wts[e] * wts[2 * p.b + e] * downs[row * p.a + t.x];
        }
        out[t.y * p.a + t.x] = acc * k;
    }

    kernel void ink_fuse(
            device const float * taps [[buffer(0)]],
            device       float * out  [[buffer(1)]],
            constant A         & p    [[buffer(2)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint at = t.y * p.a + t.x;
        out[at] = p.x * taps[at] + p.y * taps[p.m + at]
            + p.z * taps[2 * p.m + at] + p.w * taps[3 * p.m + at];
    }

    kernel void ink_rope(
            device float * x [[buffer(0)]],
            constant A   & p [[buffer(1)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint a = (t.z * p.b + t.y) * p.a + t.x;
        const float angle = (float) (p.f + t.z) * pow(p.x, (float) t.x);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float x0 = x[a];
        const float x1 = x[a + p.c];
        x[a] = x0 * c - x1 * s;
        x[a + p.c] = x0 * s + x1 * c;
    }

    kernel void ink_dstore(
            device const float * k      [[buffer(0)]],
            device const float * v      [[buffer(1)]],
            device       half  * keys   [[buffer(2)]],
            device       half  * values [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint slot = (p.f + t.y) % p.c;
        keys[(ulong) slot * p.a + t.x] = (half) k[t.y * p.a + t.x];
        values[(ulong) t.x * p.c + slot] = (half) v[t.y * p.a + t.x];
    }

    kernel void ink_dscores(
            device const float * q      [[buffer(0)]],
            device const half  * past   [[buffer(1)]],
            device const float * block  [[buffer(2)]],
            device       float * scores [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint2 t [[thread_position_in_grid]]) {
        const uint heads = p.n * p.c;
        const uint at = t.y * p.a;
        uint from[24];
        float dot[24];
        for (uint i = 0; i < heads; i++) {
            from[i] = ((i / p.c) * p.b + t.y * p.c + i % p.c) * p.a;
            dot[i] = 0;
        }
        if (t.x < p.e) {
            device const half * k = past
                + (ulong) ((p.f + t.x) % p.m) * p.d + at;
            for (uint d = 0; d < p.a; d++) {
                const float v = (float) k[d];
                for (uint i = 0; i < heads; i++) {
                    dot[i] += q[from[i] + d] * v;
                }
            }
        } else {
            device const float * k = block + (t.x - p.e) * p.d + at;
            for (uint d = 0; d < p.a; d++) {
                const float v = k[d];
                for (uint i = 0; i < heads; i++) {
                    dot[i] += q[from[i] + d] * v;
                }
            }
        }
        for (uint i = 0; i < heads; i++) {
            scores[(ulong) (from[i] / p.a) * p.h + t.x] = dot[i] * p.x;
        }
    }

    kernel void ink_dsoft(
            device float * scores [[buffer(0)]],
            constant A   & p      [[buffer(1)]],
            threadgroup float * part [[threadgroup(0)]],
            uint3  g     [[threadgroup_position_in_grid]],
            ushort tid   [[thread_index_in_threadgroup]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]],
            uint3  all   [[threads_per_threadgroup]]) {
        const uint parts = all.x / lanes;
        device float * s = scores + (ulong) g.x * p.h;
        float top = -INFINITY;
        for (uint j = tid; j < p.h; j += all.x) { top = max(top, s[j]); }
        top = simd_max(top);
        if (lane == 0) { part[tid / lanes] = top; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        top = -INFINITY;
        for (uint k = 0; k < parts; k++) { top = max(top, part[k]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0;
        for (uint j = tid; j < p.h; j += all.x) {
            s[j] = exp(s[j] - top);
            sum += s[j];
        }
        sum = simd_sum(sum);
        if (lane == 0) { part[tid / lanes] = sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint k = 0; k < parts; k++) { total += part[k]; }
        for (uint j = tid; j < p.h; j += all.x) { s[j] /= total; }
    }

    kernel void ink_dattend(
            device const float * scores [[buffer(0)]],
            device const half  * past   [[buffer(1)]],
            device const float * block  [[buffer(2)]],
            device       float * parts  [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint2  t   [[threadgroup_position_in_grid]],
            ushort tid [[thread_index_in_threadgroup]]) {
        const uint col = t.y * p.a + tid;
        const uint heads = p.n * p.c;
        const uint lo = t.x * p.g;
        const uint hi = min(p.h, lo + p.g);
        const uint seen = min(hi, p.e);
        ulong row[24];
        float acc[24];
        for (uint i = 0; i < heads; i++) {
            row[i] = (ulong) ((i / p.c) * p.b + t.y * p.c + i % p.c) * p.h;
            acc[i] = 0;
        }
        device const half * column = past + (ulong) col * p.m;
        uint slot = (p.f + lo) % p.m;
        for (uint j = lo; j < seen; j++) {
            const float v = (float) column[slot];
            slot = slot + 1 == p.m ? 0 : slot + 1;
            for (uint i = 0; i < heads; i++) {
                acc[i] += scores[row[i] + j] * v;
            }
        }
        for (uint j = max(lo, p.e); j < hi; j++) {
            const float v = block[(j - p.e) * p.d + col];
            for (uint i = 0; i < heads; i++) {
                acc[i] += scores[row[i] + j] * v;
            }
        }
        device float * out = parts
            + (ulong) (t.x * (p.b / p.c) + t.y) * 24 * p.a + tid;
        for (uint i = 0; i < heads; i++) { out[i * p.a] = acc[i]; }
    }

    kernel void ink_dsum(
            device const float * parts [[buffer(0)]],
            device       float * out   [[buffer(1)]],
            constant A         & p     [[buffer(2)]],
            uint3 t [[thread_position_in_grid]]) {
        const uint h = (t.y / p.c) * p.b + t.z * p.c + t.y % p.c;
        const uint heads = p.b / p.c;
        float sum = 0;
        for (uint c = 0; c < (uint) p.off; c++) {
            sum += parts[((ulong) (c * heads + t.z) * 24 + t.y) * p.a + t.x];
        }
        out[h * p.a + t.x] = sum;
    }

    kernel void ink_dsilu(
            device const float * gate [[buffer(0)]],
            device const float * up   [[buffer(1)]],
            device       float * out  [[buffer(2)]],
            constant A         & p    [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
        if (i < p.a) {
            const float g = gate[i];
            out[i] = g / (1.0f + exp(-g)) * up[i];
        }
    }

    static inline float q8_at(device const uchar * row, uint i) {
        device const uchar * b = row + (i / 32) * 34;
        const ushort bits = (ushort) b[0] | ((ushort) b[1] << 8);
        return (float) as_type<half>(bits) * (float) (char) b[2 + i % 32];
    }

    kernel void ink_mjoin(
            device const float * state  [[buffer(0)]],
            device const uchar * table  [[buffer(1)]],
            device const uint  * tokens [[buffer(2)]],
            device const float * hidden [[buffer(3)]],
            device const float * mark   [[buffer(4)]],
            device       float * out    [[buffer(5)]],
            constant A         & p      [[buffer(6)]],
            uint i [[thread_position_in_grid]]) {
        const uint r = p.a;
        const uint n = p.b;
        if (i < r) {
            out[i] = state[i];
        } else if (i < 2 * r) {
            out[i] = q8_at(table + p.off + (ulong) tokens[p.c - 1] * p.d,
                           i - r);
        } else if (i < 2 * r + n) {
            out[i] = hidden[p.c * n + i - 2 * r];
        } else if (i < 2 * r + 2 * n) {
            out[i] = mark[i - 2 * r - n];
        }
    }

    kernel void ink_mstate(
            device const float * raw    [[buffer(0)]],
            device const float * bias   [[buffer(1)]],
            device       float * state  [[buffer(2)]],
            device       float * latent [[buffer(3)]],
            constant A         & p      [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
        if (i < p.a) {
            const float gate = 1.0f / (1.0f + exp(-(raw[i] + bias[i])));
            const float cand = tanh(raw[p.a + i] + bias[p.a + i]);
            latent[i] = tanh(raw[2 * p.a + i] + bias[2 * p.a + i]);
            state[i] = cand + gate * (state[i] - cand);
        }
    }

    kernel void ink_mlogits(
            device const float * base [[buffer(0)]],
            device const float * bias [[buffer(1)]],
            device const float * fold [[buffer(2)]],
            device       float * out  [[buffer(3)]],
            constant A         & p    [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
        if (i < p.a) { out[i] = base[p.m + i] + bias[i] + fold[i]; }
    }

    kernel void ink_msure(
            device const float * logits [[buffer(0)]],
            device const uint  * tokens [[buffer(1)]],
            device       float * sure   [[buffer(2)]],
            constant A         & p      [[buffer(3)]],
            threadgroup float  * part   [[threadgroup(0)]],
            ushort tid   [[thread_index_in_threadgroup]],
            ushort lane  [[thread_index_in_simdgroup]],
            ushort lanes [[threads_per_simdgroup]],
            uint3  all   [[threads_per_threadgroup]]) {
        const float cap = p.x;
        const float raw = logits[tokens[p.c]];
        const float top = cap > 0 ? cap * tanh(raw / cap) : raw;
        float sum = 0;
        for (uint i = tid; i < p.a; i += all.x) {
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
            sure[p.c] = 1.0f / total;
        }
    }
    """
}
