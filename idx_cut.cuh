static __device__ unsigned sm86_candidates[8][8192];

template<int Threads = 256>
static __global__ void __launch_bounds__(Threads) sm86_cut_local(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos) { QE_IDLE_PROBE_SITE;
    static_assert(Threads == 256 && IDX_R == 4 && IDX_TOPB == 512);
    constexpr int Segment = 2048, Items = Segment / Threads;
    const int row = blockIdx.y, seg = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (pos[row] + 1) / IDX_R, first = seg * Segment;
    if (n <= IDX_TOPB || first >= n) return;
    const int count = min(Segment, n - first);
    const int base = warp * Items * 32 + lane;
    unsigned key[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = base + 32 * j;
        const unsigned x = i < count ? __float_as_uint(scores[(size_t)row * stride + first + i]) : 0u;
        key[j] = i < count ? (x & 0x80000000u ? ~x : x | 0x80000000u) : 0u;
    }
    unsigned* out = sm86_candidates[row] + seg * IDX_TOPB;
    if (count <= IDX_TOPB) {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = base + 32 * j;
            if (i < IDX_TOPB) out[i] = i < count ? key[j] : 0u;
        }
        return;
    }
    __shared__ __align__(16) unsigned hist[4][256];
    __shared__ uint2 part[4];
    __shared__ unsigned gt, eq;
    reinterpret_cast<uint4*>(hist)[tid] = {};
    __syncthreads();
    unsigned prefix = 0u, k = IDX_TOPB;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = pass == 0 ? 0u : 0xffffffffu << (shift + 8);
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const unsigned x = key[j], digit = (x >> shift) & 255u;
            const bool use = base + 32 * j < count && (x & mask) == prefix;
            const unsigned active = __ballot_sync(0xffffffffu, use);
            if (use) {
                const unsigned peers = __match_any_sync(active, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[pass][digit], __popc(peers));
            }
        }
        __syncthreads();
        if (!warp) sm86_radix(hist[pass], k, part + pass);
        __syncthreads();
        const uint2 p = part[pass];
        prefix |= p.x << shift;
        k = p.y;
    }
    if (!tid) gt = eq = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned hits = __ballot_sync(0xffffffffu, base + 32 * j < count && key[j] > prefix);
        unsigned at = 0;
        if (!lane && hits) at = atomicAdd(&gt, __popc(hits));
        at = __shfl_sync(0xffffffffu, at, 0);
        if (hits & (1u << lane)) out[at + __popc(hits & ((1u << lane) - 1u))] = key[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned hits = __ballot_sync(0xffffffffu, base + 32 * j < count && key[j] == prefix);
        unsigned at = 0;
        if (!lane && hits) at = atomicAdd(&eq, __popc(hits));
        at = __shfl_sync(0xffffffffu, at, 0) + gt;
        if (hits & (1u << lane)) {
            const unsigned i = at + __popc(hits & ((1u << lane) - 1u));
            if (i < IDX_TOPB) out[i] = prefix;
        }
    }
}

template<int Items>
static __global__ void __launch_bounds__(1024) sm86_cut_finish(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos, int* __restrict__ ids, int* __restrict__ counts, unsigned* seq) { QE_IDLE_PROBE_SITE;
    static_assert(Items == 8 || Items == 16 || Items == 32);
    constexpr int Segment = 2048;
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (pos[row] + 1) / IDX_R;
    if (!row && !tid) ++*seq;
    if (n <= IDX_TOPB) {
        if (!tid) counts[row] = -1;
        return;
    }
    const int nc = ((n + Segment - 1) / Segment) * IDX_TOPB;
    __shared__ unsigned cand[Items * 256];
    __shared__ __align__(16) unsigned hist[4][256];
    __shared__ uint2 part[4];
    __shared__ int sizes[32];
    const int base = warp * Items * 32 + lane;
    unsigned key[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = base + 32 * j;
        const unsigned x = i < n ? __float_as_uint(scores[(size_t)row * stride + i]) : 0u;
        key[j] = i < n ? (x & 0x80000000u ? ~x : x | 0x80000000u) : 0u;
    }
    const unsigned* src = sm86_candidates[row];
    for (int i = tid; i < nc; i += 1024) cand[i] = src[i];
    if (tid < 256) reinterpret_cast<uint4*>(hist)[tid] = {};
    __syncthreads();
    unsigned prefix = 0u, k = IDX_TOPB;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = pass == 0 ? 0u : 0xffffffffu << (shift + 8);
        for (int i = tid; i < nc; i += 1024) {
            const unsigned x = cand[i], digit = (x >> shift) & 255u;
            const bool use = (x & mask) == prefix;
            const unsigned active = __ballot_sync(0xffffffffu, use);
            if (use) {
                const unsigned peers = __match_any_sync(active, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[pass][digit], __popc(peers));
            }
        }
        __syncthreads();
        if (!warp) sm86_radix(hist[pass], k, part + pass);
        __syncthreads();
        const uint2 p = part[pass];
        prefix |= p.x << shift;
        k = p.y;
    }
    int offset[Items], sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const bool hit = base + 32 * j < n && key[j] >= prefix;
        const unsigned hits = __ballot_sync(0xffffffffu, hit);
        offset[j] = hit ? sum + __popc(hits & ((1u << lane) - 1u)) : -1;
        sum += __popc(hits);
    }
    if (!lane) sizes[warp] = sum;
    __syncthreads();
    const int preceding = __reduce_add_sync(0xffffffffu, lane < warp ? sizes[lane] : 0);
    if (tid == 1024 - 32) counts[row] = preceding + sum;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (offset[j] >= 0) ids[(size_t)row * stride + preceding + offset[j]] = base + 32 * j;
}

static bool sm86_cut_parallel(int m, const float* scores, int stride, const int* pos,
                              int* ids, int* counts, unsigned* seq, cudaStream_t st) {
    if (m > 8 || stride < 8192 || stride > 32768) return false;
    const int segments = (stride + 2047) / 2048;
    sm86_cut_local<><<<dim3(segments, m), 256, 0, st>>>(scores, stride, pos);
    if (stride <= 8192) sm86_cut_finish<8><<<m, 1024, 0, st>>>(scores, stride, pos, ids, counts, seq);
    else if (stride <= 16384) sm86_cut_finish<16><<<m, 1024, 0, st>>>(scores, stride, pos, ids, counts, seq);
    else sm86_cut_finish<32><<<m, 1024, 0, st>>>(scores, stride, pos, ids, counts, seq);
    return true;
}
