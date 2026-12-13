#include <metal_stdlib>
using namespace metal;

inline float q4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q4_silu(float x)    { return x / (1.0f + exp(-x)); }

inline float q4_sum(float v, threadgroup float * shmem, uint tid, uint ntg,
                    uint sgi, uint tii) {
    float s = simd_sum(v);
    if (tii == 0) { shmem[sgi] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < (ntg + 31) / 32; i++) { total += shmem[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

struct Q4NormArgs { ulong woff; uint n; uint streams; float eps; };

kernel void q4_grouped_norm(
        device const float * x       [[buffer(0)]],
        device const uchar * weights [[buffer(1)]],
        device       float * y       [[buffer(2)]],
        constant Q4NormArgs & a      [[buffer(3)]],
        threadgroup float  * shmem   [[threadgroup(0)]],
        uint  row  [[threadgroup_position_in_grid]],
        uint  tid  [[thread_position_in_threadgroup]],
        uint  ntg  [[threads_per_threadgroup]],
        uint  sgi  [[simdgroup_index_in_threadgroup]],
        uint  tii  [[thread_index_in_simdgroup]]) {
    device const float * xr = x + (ulong) row * a.n;
    device       float * yr = y + (ulong) row * a.n;
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += ntg) { ss += xr[i] * xr[i]; }
    const float sumsq = q4_sum(ss, shmem, tid, ntg, sgi, tii);
    const float scale = 1.0f / sqrt(sumsq / (float) a.n + a.eps);
    device const float * w = (device const float *) (weights + a.woff)
                           + (row % a.streams) * a.n;
    for (uint i = tid; i < a.n; i += ntg) { yr[i] = xr[i] * scale * w[i]; }
}

struct Q4LoArgs { uint width; uint rank; uint streams; uint total; };

kernel void q4_lo(device       float * li [[buffer(0)]],
                  device       float * lo [[buffer(1)]],
                  constant Q4LoArgs & a   [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint t = gid / a.width;
        const uint j = gid % a.width;
        const float v = li[gid] / (float) a.streams;
        li[gid] = v;
        if (j < a.rank) { lo[t * a.rank + j] = q4_silu(v); }
    }
}

struct Q4MixArgs { uint n; uint streams; uint total; };

kernel void q4_mix(device const float * xn   [[buffer(0)]],
                   device const float * gate [[buffer(1)]],
                   device       float * cur  [[buffer(2)]],
                   constant Q4MixArgs & a    [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint t = gid / a.n;
        const uint i = gid % a.n;
        const ulong row = (ulong) t * a.n * a.streams;
        float acc = 0.0f;
        for (uint s = 0; s < a.streams; s++) {
            const ulong at = row + s * a.n + i;
            acc += xn[at] * q4_sigmoid(gate[at]);
        }
        cur[gid] = acc / (float) a.streams;
    }
}

struct Q4CombineArgs { uint n; uint streams; uint width; uint rank;
                       uint total; };

kernel void q4_combine(device       float * r   [[buffer(0)]],
                       device const float * out [[buffer(1)]],
                       device const float * li  [[buffer(2)]],
                       constant Q4CombineArgs & a [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint wide = a.n * a.streams;
        const uint t = gid / wide;
        const uint s = (gid % wide) / a.n;
        const uint i = gid % a.n;
        const float w = 2.0f * q4_sigmoid(li[t * a.width + a.rank + s]);
        r[gid] += out[t * a.n + i] * w;
    }
}

kernel void q4_spread(device const float * x [[buffer(0)]],
                      device       float * r [[buffer(1)]],
                      constant Q4MixArgs & a [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint wide = a.n * a.streams;
        r[gid] = x[(gid / wide) * a.n + gid % a.n];
    }
}

kernel void q4_mul_sigmoid(device       float * a [[buffer(0)]],
                           device const float * b [[buffer(1)]],
                           constant uint & n      [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < n) { a[gid] *= q4_sigmoid(b[gid]); }
}

struct Q4RowsArgs { uint width; uint rows; };

kernel void q4_gather_rows(device const float * src [[buffer(0)]],
                           device const int   * idx [[buffer(1)]],
                           device       float * dst [[buffer(2)]],
                           constant Q4RowsArgs & a  [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < a.width * a.rows) {
        const uint j = gid / a.width;
        dst[gid] = src[(ulong) idx[j] * a.width + gid % a.width];
    }
}

kernel void q4_scatter_add(device const float * src [[buffer(0)]],
                           device const int   * idx [[buffer(1)]],
                           device const float * w   [[buffer(2)]],
                           device       float * dst [[buffer(3)]],
                           constant Q4RowsArgs & a  [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < a.width * a.rows) {
        const uint j = gid / a.width;
        dst[(ulong) idx[j] * a.width + gid % a.width] += src[gid] * w[j];
    }
}

struct Q4GateArgs { uint n; uint total; };

kernel void q4_gate_shared(device       float * out    [[buffer(0)]],
                           device const float * shared [[buffer(1)]],
                           device const float * s      [[buffer(2)]],
                           constant Q4GateArgs & a     [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        out[gid] = shared[gid] * q4_sigmoid(s[gid / a.n]);
    }
}

kernel void q4_ple_gate(device const float * key   [[buffer(0)]],
                        device const float * query [[buffer(1)]],
                        device const float * value [[buffer(2)]],
                        device       float * gated [[buffer(3)]],
                        constant Q4MixArgs & a     [[buffer(4)]],
                        threadgroup float * shmem  [[threadgroup(0)]],
                        uint  row  [[threadgroup_position_in_grid]],
                        uint  tid  [[thread_position_in_threadgroup]],
                        uint  ntg  [[threads_per_threadgroup]],
                        uint  sgi  [[simdgroup_index_in_threadgroup]],
                        uint  tii  [[thread_index_in_simdgroup]]) {
    const ulong at = (ulong) row * a.n;
    float d = 0.0f;
    for (uint i = tid; i < a.n; i += ntg) { d += key[at + i] * query[at + i]; }
    const float v = q4_sum(d, shmem, tid, ntg, sgi, tii)
                  / sqrt((float) a.n);
    const float mag = sqrt(max(fabs(v), 1e-6f));
    const float g = q4_sigmoid(v < 0.0f ? -mag : (v > 0.0f ? mag : 0.0f));
    device const float * val = value + (ulong) (row / a.streams) * a.n;
    for (uint i = tid; i < a.n; i += ntg) { gated[at + i] = val[i] * g; }
}

struct Q4ConvArgs { ulong woff; uint wide; uint tokens; uint cols;
                    uint kernel_; uint dilation; };

kernel void q4_ple_conv(device const float * x       [[buffer(0)]],
                        device const float * gated   [[buffer(1)]],
                        device       float * r       [[buffer(2)]],
                        device       float * hist    [[buffer(3)]],
                        device const uchar * weights [[buffer(4)]],
                        constant Q4ConvArgs & a      [[buffer(5)]],
                        uint c [[thread_position_in_grid]]) {
    if (c < a.wide) {
        device const half * w = (device const half *) (weights + a.woff)
                              + (ulong) c * a.kernel_;
        for (uint t = 0; t < a.tokens; t++) {
            float acc = 0.0f;
            for (uint k = 0; k < a.kernel_; k++) {
                const int back = (int) ((a.kernel_ - 1 - k) * a.dilation);
                const int at = (int) t - back;
                const float v = at >= 0
                    ? x[(ulong) at * a.wide + c]
                    : hist[(ulong) ((int) a.cols + at) * a.wide + c];
                acc += (float) w[k] * v;
            }
            const ulong o = (ulong) t * a.wide + c;
            r[o] += gated[o] + q4_silu(acc);
        }
        const int keep = (int) a.cols;
        const int n = (int) a.tokens;
        for (int j = 0; j < keep; j++) {
            const int src = n - keep + j;
            hist[(ulong) j * a.wide + c] = src >= 0
                ? x[(ulong) src * a.wide + c]
                : hist[(ulong) (j + n) * a.wide + c];
        }
    }
}

struct Q4IQArgs { ulong woff; uint K; uint M; uint ty; uint blk; };

struct Q4RouteArgs { ulong gate; ulong up; ulong down; ulong gateStride;
                     ulong upStride; ulong downStride; uint experts;
                     uint used; uint K; uint F; uint tyG; uint blkG;
                     uint tyU; uint blkU; uint tyD; uint blkD; };

struct Q4Top { threadgroup uint * pick; threadgroup float * best; };

inline Q4Top q4_top(float mine, uint used, threadgroup float * val,
                    uint tid, uint ntg) {
    threadgroup uint * at = (threadgroup uint *) (val + 256);
    threadgroup uint * pick = (threadgroup uint *) (val + 512);
    threadgroup float * best = val + 528;
    float left = mine;
    for (uint k = 0; k < used; k++) {
        val[tid] = left;
        at[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint half_ = ntg / 2; half_ > 0; half_ /= 2) {
            if (tid < half_) {
                const float o = val[tid + half_];
                const uint oi = at[tid + half_];
                const bool wins = o > val[tid] ||
                                  (o == val[tid] && oi < at[tid]);
                if (wins) {
                    val[tid] = o;
                    at[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            pick[k] = at[0];
            best[k] = val[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == pick[k]) { left = -INFINITY; }
    }
    return Q4Top{pick, best};
}

inline float q4_share(threadgroup const float * best, uint used, uint k) {
    float total = 0.0f;
    for (uint j = 0; j < used; j++) { total += exp(best[j] - best[0]); }
    return exp(best[k] - best[0]) / total;
}

kernel void q4_route(device const float * logits [[buffer(0)]],
                     device       float * weight [[buffer(1)]],
                     device       uchar * raw    [[buffer(2)]],
                     constant Q4RouteArgs & a    [[buffer(3)]],
                     threadgroup float * val     [[threadgroup(0)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint ntg [[threads_per_threadgroup]]) {
    const Q4Top top = q4_top(tid < a.experts ? logits[tid] : -INFINITY,
                             a.used, val, tid, ntg);
    if (tid == 0) {
        for (uint k = 0; k < a.used; k++) {
            const ulong e = top.pick[k];
            weight[k] = q4_share(top.best, a.used, k);
            *(device Q4IQArgs *) (raw + k * 256) = Q4IQArgs{
                a.gate + e * a.gateStride, a.K, a.F, a.tyG, a.blkG};
            *(device Q4IQArgs *) (raw + (a.used + k) * 256) = Q4IQArgs{
                a.up + e * a.upStride, a.K, a.F, a.tyU, a.blkU};
            *(device Q4IQArgs *) (raw + (2 * a.used + k) * 256) = Q4IQArgs{
                a.down + e * a.downStride, a.F, a.K, a.tyD, a.blkD};
        }
    }
}

struct Q4PickArgs { uint experts; uint used; uint rows; };

kernel void q4_picks(device const float * logits [[buffer(0)]],
                     device       float * weight [[buffer(1)]],
                     device       uchar * seat   [[buffer(2)]],
                     constant Q4PickArgs & a     [[buffer(3)]],
                     threadgroup float * val     [[threadgroup(0)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint ntg [[threads_per_threadgroup]]) {
    const ulong from = (ulong) row * a.experts;
    const Q4Top top = q4_top(tid < a.experts ? logits[from + tid] : -INFINITY,
                             a.used, val, tid, ntg);
    if (tid < a.used) {
        weight[row * a.used + tid] = q4_share(top.best, a.used, tid);
    }
    uint k = 0;
    while (k < a.used && top.pick[k] != tid) { k += 1; }
    if (tid < a.experts) {
        seat[(ulong) tid * a.rows + row] = k < a.used ? (uchar) (k + 1) : 0;
    }
}

struct Q4Tile { uint expert; uint col; uint count; };
struct Q4TileArgs { uint rows; uint used; uint experts; uint rowsUp;
                    uint rowsDown; };

kernel void q4_tiles(device const uchar * seat   [[buffer(0)]],
                     device const float * weight [[buffer(1)]],
                     device       int   * rows   [[buffer(2)]],
                     device       float * sorted [[buffer(3)]],
                     device       int   * inv    [[buffer(4)]],
                     device       Q4Tile * tiles [[buffer(5)]],
                     device       uint  * grid   [[buffer(6)]],
                     constant Q4TileArgs & a     [[buffer(7)]],
                     uint e [[thread_position_in_threadgroup]]) {
    threadgroup uint first[257];
    threadgroup uint tile[257];
    device const uchar * own = seat + (ulong) e * a.rows;
    uint mine = 0;
    for (uint t = 0; t < a.rows && e < a.experts; t++) {
        mine += own[t] != 0 ? 1 : 0;
    }
    first[e + 1] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        first[0] = 0;
        tile[0] = 0;
        for (uint x = 0; x < a.experts; x++) {
            const uint n = first[x + 1];
            first[x + 1] = first[x] + n;
            tile[x + 1] = tile[x] + (n + 31) / 32;
        }
        grid[0] = tile[a.experts];
        grid[1] = a.rowsUp;
        grid[2] = 1;
        grid[3] = tile[a.experts];
        grid[4] = a.rowsDown;
        grid[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < a.experts) {
        uint at = first[e];
        for (uint t = 0; t < a.rows; t++) {
            if (own[t] != 0) {
                const uint p = t * a.used + own[t] - 1;
                rows[at] = (int) t;
                sorted[at] = weight[p];
                inv[p] = (int) at;
                at += 1;
            }
        }
        for (uint c = 0; c * 32 < mine; c++) {
            tiles[tile[e] + c] = Q4Tile{e, first[e] + c * 32,
                                        min(32u, mine - c * 32)};
        }
    }
}

struct Q4SumArgs { uint n; uint used; };

kernel void q4_moe_sum(device const float * y      [[buffer(0)]],
                       device const float * weight [[buffer(1)]],
                       device       float * out    [[buffer(2)]],
                       constant Q4SumArgs & a      [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        float acc = out[i];
        for (uint k = 0; k < a.used; k++) {
            acc += y[k * a.n + i] * weight[k];
        }
        out[i] = acc;
    }
}

kernel void q4_copy(device const float * src [[buffer(0)]],
                    device       float * dst [[buffer(1)]],
                    constant uint & n        [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}

struct Q4PoolArgs { ulong woff; uint dim; uint pool; uint first; uint pos0;
                    uint carried; uint nRot; float base; float eps; };

kernel void q4_pool(device const float * raw     [[buffer(0)]],
                    device const float * carry   [[buffer(1)]],
                    device       float * pooled  [[buffer(2)]],
                    device const uchar * weights [[buffer(3)]],
                    constant Q4PoolArgs & a      [[buffer(4)]],
                    device const int   * firsts  [[buffer(5)]],
                    threadgroup float * shmem    [[threadgroup(0)]],
                    uint g   [[threadgroup_position_in_grid]],
                    uint i   [[thread_position_in_threadgroup]],
                    uint ntg [[threads_per_threadgroup]],
                    uint sgi [[simdgroup_index_in_threadgroup]],
                    uint tii [[thread_index_in_simdgroup]]) {
    const uint j = a.first + g;
    float mean = 0.0f;
    for (uint m = 0; m < a.pool; m++) {
        const int p = (int) (j * a.pool + m);
        const int r = p - (int) a.pos0;
        mean += r >= 0 ? raw[(ulong) r * a.dim + i]
                       : carry[(ulong) (r + (int) a.carried) * a.dim + i];
    }
    mean /= (float) a.pool;
    const float ss = q4_sum(mean * mean, shmem, i, ntg, sgi, tii);
    device const float * w = (device const float *) (weights + a.woff);
    threadgroup float * v = shmem + 32;
    v[i] = mean / precise::sqrt(ss / (float) a.dim + a.eps) * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hf = a.nRot / 2;
    float o = v[i];
    if (i < a.nRot) {
        const uint k = i % hf;
        const float ang = (float) firsts[(ulong) j * 3 + k % 3]
                        * precise::pow(a.base, -2.0f * (float) k
                                                / (float) a.nRot);
        const float c = precise::cos(ang), s = precise::sin(ang);
        o = i < hf ? v[i] * c - v[i + hf] * s : v[i - hf] * s + v[i] * c;
    }
    pooled[(ulong) j * a.dim + i] = o;
}

struct Q4CarryArgs { uint dim; uint pos0; uint n; uint carried; uint pool; };

kernel void q4_carry(device const float * raw  [[buffer(0)]],
                     device const float * from [[buffer(1)]],
                     device       float * to   [[buffer(2)]],
                     constant Q4CarryArgs & a  [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    const uint keep = (a.pos0 + a.n) % a.pool;
    if (gid < keep * a.dim) {
        const uint k = gid / a.dim;
        const uint i = gid % a.dim;
        const int p = (int) (a.pos0 + a.n - keep + k);
        const int r = p - (int) a.pos0;
        to[gid] = r >= 0 ? raw[(ulong) r * a.dim + i]
                         : from[(ulong) (r + (int) a.carried) * a.dim + i];
    }
}

struct Q4ScoreArgs { uint dim; uint heads; uint pool; uint pos0; uint width;
                     uint n; float scale; };

kernel void q4_score(device const float * q      [[buffer(0)]],
                     device const float * pooled [[buffer(1)]],
                     device       float * score  [[buffer(2)]],
                     constant Q4ScoreArgs & a    [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < a.width * a.n) {
        const uint t = gid / a.width;
        const uint j = gid % a.width;
        const uint nv = (a.pos0 + t + 1) / a.pool;
        float total = -1.0f;
        if (j < nv) {
            total = 0.0f;
            device const float * k = pooled + (ulong) j * a.dim;
            for (uint h = 0; h < a.heads; h++) {
                device const float * qh = q + ((ulong) t * a.heads + h)
                                        * a.dim;
                float d = 0.0f;
                for (uint i = 0; i < a.dim; i++) { d += qh[i] * k[i]; }
                total += max(d, 0.0f) * a.scale;
            }
        }
        score[gid] = total;
    }
}

struct Q4SelectArgs { uint pool; uint top; uint pos0; uint width;
                      uint stride; };

kernel void q4_select(device const float * score [[buffer(0)]],
                      device       int   * cells [[buffer(1)]],
                      device       int   * count [[buffer(2)]],
                      constant Q4SelectArgs & a  [[buffer(3)]],
                      threadgroup uint * tg      [[threadgroup(0)]],
                      uint t   [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_uint * hist = (threadgroup atomic_uint *) tg;
    threadgroup uint * ties = tg + 256;
    threadgroup uint * state = tg + 256 + 1024;
    threadgroup atomic_uint * slot = (threadgroup atomic_uint *) (state + 4);
    const uint pos = a.pos0 + t;
    const uint nv = (pos + 1) / a.pool;
    device const uint * u = (device const uint *) (score + (ulong) t * a.width);
    device int * out = cells + (ulong) t * a.stride;
    const bool all = nv <= a.top;
    if (tid == 0) {
        state[0] = 0;
        state[1] = 0;
        state[2] = all ? nv : a.top;
        atomic_store_explicit(slot, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int shift = 24; shift >= 0 && !all; shift -= 8) {
        for (uint b = tid; b < 256; b += ntg) {
            atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = state[0], mask = state[1];
        for (uint j = tid; j < nv; j += ntg) {
            if ((u[j] & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(u[j] >> shift) & 255], 1,
                                          memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint need = state[2];
            int b = 255;
            uint got = atomic_load_explicit(&hist[b], memory_order_relaxed);
            while (b > 0 && got < need) {
                need -= got;
                b -= 1;
                got = atomic_load_explicit(&hist[b], memory_order_relaxed);
            }
            state[0] = prefix | ((uint) b << shift);
            state[1] = mask | (255u << shift);
            state[2] = need;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = state[0];
    const uint need = state[2];
    const uint chunk = (nv + ntg - 1) / ntg;
    const uint lo = min(tid * chunk, nv), hi = min(lo + chunk, nv);
    uint mine = 0;
    for (uint j = lo; j < hi; j++) { mine += (!all && u[j] == T) ? 1 : 0; }
    ties[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        for (uint k = 0; k < ntg; k++) {
            const uint c = ties[k];
            ties[k] = run;
            run += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = ties[tid];
    uint rank = base;
    uint takes = 0;
    for (uint j = lo; j < hi; j++) {
        bool take = all || u[j] > T;
        if (!all && u[j] == T) {
            take = rank < need;
            rank += 1;
        }
        takes += take ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ties[tid] = takes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        for (uint k = 0; k < ntg; k++) {
            const uint c = ties[k];
            ties[k] = run;
            run += c;
        }
        atomic_store_explicit(slot, run, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = ties[tid];
    rank = base;
    for (uint j = lo; j < hi; j++) {
        bool take = all || u[j] > T;
        if (!all && u[j] == T) {
            take = rank < need;
            rank += 1;
        }
        if (take) {
            for (uint m = 0; m < a.pool; m++) {
                out[at * a.pool + m] = (int) (j * a.pool + m);
            }
            at += 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint picked = atomic_load_explicit(slot, memory_order_relaxed);
        const uint tail = (pos + 1) % a.pool;
        for (uint k = 0; k < tail; k++) {
            out[picked * a.pool + k] = (int) (pos - k);
        }
        count[t] = (int) (picked * a.pool + tail);
    }
}

struct Q4BitsArgs { uint stride; uint words; uint pool; };

kernel void q4_bits(device const int    * cells [[buffer(0)]],
                    device const int    * count [[buffer(1)]],
                    device atomic_uint  * bits  [[buffer(2)]],
                    constant Q4BitsArgs & a     [[buffer(3)]],
                    uint t   [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]],
                    uint ntg [[threads_per_threadgroup]]) {
    device atomic_uint * row = bits + (ulong) t * a.words;
    for (uint w = tid; w < a.words; w += ntg) {
        atomic_store_explicit(&row[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    device const int * list = cells + (ulong) t * a.stride;
    for (int i = (int) tid; i < count[t]; i += (int) ntg) {
        const uint b = (uint) list[i] / a.pool;
        atomic_fetch_or_explicit(&row[b / 32], 1u << (b % 32),
                                 memory_order_relaxed);
    }
}

struct Q4MeanArgs { uint n; uint streams; uint stride; uint off; uint total; };

kernel void q4_mean(device const float * r   [[buffer(0)]],
                    device       float * dst [[buffer(1)]],
                    constant Q4MeanArgs & a  [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint t = gid / a.n;
        const uint i = gid % a.n;
        float acc = 0.0f;
        for (uint s = 0; s < a.streams; s++) {
            acc += r[((ulong) t * a.streams + s) * a.n + i];
        }
        dst[(ulong) t * a.stride + a.off + i] = acc / (float) a.streams;
    }
}

struct Q4DconvArgs {
    ulong woff; uint n; uint group; uint taps; uint side; uint block;
    uint dstride; uint total;
};

kernel void q4_dconv(device const float * x       [[buffer(0)]],
                     device const float * dyn     [[buffer(1)]],
                     device const uchar * weights [[buffer(2)]],
                     device       float * out     [[buffer(3)]],
                     constant Q4DconvArgs & a     [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint p = gid / a.n;
        const uint c = gid % a.n;
        const uint groups = a.n / a.group;
        device const float * base =
            (device const float *) (weights + a.woff);
        const uint inside = p % a.block;
        float acc = 0.0f;
        for (uint tap = 0; tap < a.taps && tap <= inside; tap++) {
            const float w =
                dyn[(ulong) p * a.dstride + (a.side * a.taps + tap) * groups
                    + c / a.group]
                + base[(a.side * a.taps + tap) * a.n + c];
            acc += w * x[(ulong) (p - tap) * a.n + c];
        }
        out[(ulong) p * a.n + c] = acc;
    }
}

struct Q4HistArgs { uint wide; uint cols; uint m; };

kernel void q4_ple_hist(device const float * x    [[buffer(0)]],
                        device const float * old  [[buffer(1)]],
                        device       float * hist [[buffer(2)]],
                        constant Q4HistArgs & a   [[buffer(3)]],
                        uint c [[thread_position_in_grid]]) {
    if (c < a.wide) {
        for (uint j = 0; j < a.cols; j++) {
            const int src = (int) a.m - (int) a.cols + (int) j;
            hist[(ulong) j * a.wide + c] = src >= 0
                ? x[(ulong) src * a.wide + c]
                : old[(ulong) (j + a.m) * a.wide + c];
        }
    }
}

struct Q4PairArgs { uint n; uint used; uint total; };

kernel void q4_pair_sum(device const float * y      [[buffer(0)]],
                        device const float * weight [[buffer(1)]],
                        device const int   * inv    [[buffer(2)]],
                        device       float * out    [[buffer(3)]],
                        constant Q4PairArgs & a     [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < a.total) {
        const uint t = gid / a.n;
        const uint i = gid % a.n;
        float acc = out[gid];
        for (uint k = 0; k < a.used; k++) {
            const int p = inv[t * a.used + k];
            acc += weight[p] * y[(ulong) p * a.n + i];
        }
        out[gid] = acc;
    }
}
