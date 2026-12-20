#include <metal_stdlib>
using namespace metal;

struct MoeRowsArgs { uint width; uint rows; };

kernel void moe_gather_rows(device const float * src [[buffer(0)]],
                            device const int   * idx [[buffer(1)]],
                            device       float * dst [[buffer(2)]],
                            constant MoeRowsArgs & a [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < a.width * a.rows) {
        const uint j = gid / a.width;
        dst[gid] = src[(ulong) idx[j] * a.width + gid % a.width];
    }
}

kernel void moe_scatter_add(device const float * src [[buffer(0)]],
                            device const int   * idx [[buffer(1)]],
                            device const float * w   [[buffer(2)]],
                            device       float * dst [[buffer(3)]],
                            constant MoeRowsArgs & a [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < a.width * a.rows) {
        const uint j = gid / a.width;
        dst[(ulong) idx[j] * a.width + gid % a.width] += src[gid] * w[j];
    }
}

struct MoeIQArgs { ulong woff; uint K; uint M; uint ty; uint blk; };

struct MoeRouteArgs { ulong gate; ulong up; ulong down; ulong gateStride;
                      ulong upStride; ulong downStride; uint experts;
                      uint used; uint K; uint F; uint tyG; uint blkG;
                      uint tyU; uint blkU; uint tyD; uint blkD; };

struct MoeTop { threadgroup uint * pick; threadgroup float * best; };

inline MoeTop moe_top(float mine, uint used, threadgroup float * val,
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
    return MoeTop{pick, best};
}

inline float moe_share(threadgroup const float * best, uint used, uint k) {
    float total = 0.0f;
    for (uint j = 0; j < used; j++) { total += exp(best[j] - best[0]); }
    return exp(best[k] - best[0]) / total;
}

kernel void moe_route(device const float * logits [[buffer(0)]],
                      device       float * weight [[buffer(1)]],
                      device       uchar * raw    [[buffer(2)]],
                      constant MoeRouteArgs & a   [[buffer(3)]],
                      threadgroup float * val     [[threadgroup(0)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    const MoeTop top = moe_top(tid < a.experts ? logits[tid] : -INFINITY,
                               a.used, val, tid, ntg);
    if (tid == 0) {
        for (uint k = 0; k < a.used; k++) {
            const ulong e = top.pick[k];
            weight[k] = moe_share(top.best, a.used, k);
            *(device MoeIQArgs *) (raw + k * 256) = MoeIQArgs{
                a.gate + e * a.gateStride, a.K, a.F, a.tyG, a.blkG};
            *(device MoeIQArgs *) (raw + (a.used + k) * 256) = MoeIQArgs{
                a.up + e * a.upStride, a.K, a.F, a.tyU, a.blkU};
            *(device MoeIQArgs *) (raw + (2 * a.used + k) * 256) = MoeIQArgs{
                a.down + e * a.downStride, a.F, a.K, a.tyD, a.blkD};
        }
    }
}

struct MoePickArgs { uint experts; uint used; uint rows; };

kernel void moe_picks(device const float * logits [[buffer(0)]],
                      device       float * weight [[buffer(1)]],
                      device       uchar * seat   [[buffer(2)]],
                      constant MoePickArgs & a    [[buffer(3)]],
                      threadgroup float * val     [[threadgroup(0)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    const ulong from = (ulong) row * a.experts;
    const MoeTop top = moe_top(
        tid < a.experts ? logits[from + tid] : -INFINITY, a.used, val, tid,
        ntg);
    if (tid < a.used) {
        weight[row * a.used + tid] = moe_share(top.best, a.used, tid);
    }
    uint k = 0;
    while (k < a.used && top.pick[k] != tid) { k += 1; }
    if (tid < a.experts) {
        seat[(ulong) tid * a.rows + row] = k < a.used ? (uchar) (k + 1) : 0;
    }
}

struct MoeSpan { uint expert; uint col; uint count; };
struct MoeTileArgs { uint rows; uint used; uint experts; uint rowsUp;
                     uint rowsDown; };

kernel void moe_tiles(device const uchar * seat   [[buffer(0)]],
                      device const float * weight [[buffer(1)]],
                      device       int   * rows   [[buffer(2)]],
                      device       float * sorted [[buffer(3)]],
                      device       int   * inv    [[buffer(4)]],
                      device       MoeSpan * tiles [[buffer(5)]],
                      device       uint  * grid   [[buffer(6)]],
                      constant MoeTileArgs & a    [[buffer(7)]],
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
            tiles[tile[e] + c] = MoeSpan{e, first[e] + c * 32,
                                         min(32u, mine - c * 32)};
        }
    }
}

struct MoeSumArgs { uint n; uint used; };

kernel void moe_sum(device const float * y      [[buffer(0)]],
                    device const float * weight [[buffer(1)]],
                    device       float * out    [[buffer(2)]],
                    constant MoeSumArgs & a     [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        float acc = out[i];
        for (uint k = 0; k < a.used; k++) {
            acc += y[k * a.n + i] * weight[k];
        }
        out[i] = acc;
    }
}

struct MoePairArgs { uint n; uint used; uint total; };

kernel void moe_pair_sum(device const float * y      [[buffer(0)]],
                         device const float * weight [[buffer(1)]],
                         device const int   * inv    [[buffer(2)]],
                         device       float * out    [[buffer(3)]],
                         constant MoePairArgs & a    [[buffer(4)]],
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
