// All CTAs use the same sample and the same inclusive admission key. The
// consumer starts after this grid and clears its per-slot counter for reuse.
constexpr int IdxPack = 3584;
static __device__ struct {
    uint2 pair[IdxPack];
    unsigned size;
} idx_stripe[8];

template<int Items, int Policy>
static __global__ void __launch_bounds__(512) sm86_idx_admit(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos) { QE_IDLE_PROBE_SITE;
    constexpr int N = 512;
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.y;
    const int n = (pos[row] + 1) / IDX_R, base = blockIdx.x * N * Items;
    if (n <= IDX_TOPB || base >= n) return;
    const float* a = scores + size_t(row) * stride;
    const int sample = ((tid >> 2) * (n / 4) / 128) * 4 + (tid & 3);
    unsigned x = sm86_long_key(a[sample]);
    unsigned key[Items];
#pragma unroll
    for (int j = 0; j < Items; j++) {
        const int i = base + N*j + tid;
        key[j] = i < n ? sm86_long_key(a[i]) : 0;
    }
    __shared__ __align__(16) unsigned hist[256];
    __shared__ uint2 digit;
    __shared__ unsigned bias;
    unsigned prefix = 0, k = min(506, 2 + (N * 1280 + n - 1) / n);
    if constexpr (Policy) {
        if (tid < 256) hist[tid] = 0;
        if (tid < 32) {
            const unsigned top = __reduce_max_sync(0xffffffffu, x >> 17);
            if (!tid) bias = top > 128 ? top - 128 : 0;
        }
        __syncthreads();
        const unsigned bin = min(255u, (max(x >> 17, bias) - bias));
        sm86_long_hist_add(hist, bin, true);
        __syncthreads();
        if (tid < 32) sm86_bin<false>(hist, k, &digit);
        __syncthreads();
        prefix = digit.x ? (bias + digit.x) << 17 : 0;
    } else {
#pragma unroll
        for (int shift = 24; shift >= 16; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            sm86_long_hist_add(hist, (x >> shift) & 255u, shift == 24 || (x & 0xff000000u) == prefix);
            __syncthreads();
            if (tid < 32) sm86_bin<false>(hist, k, &digit);
            __syncthreads();
            prefix |= digit.x << shift;
            k = digit.y;
            if (!k) break;
        }
    }
    auto& buf = idx_stripe[row];
    unsigned masks[Items], count = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        masks[j] = __ballot_sync(0xffffffffu, base + N*j + tid < n && key[j] >= prefix);
        count += __popc(masks[j]);
    }
    if (!count) return;
    unsigned start = lane ? 0 : atomicAdd(&buf.size, count);
    start = __shfl_sync(0xffffffffu, start, 0);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned off = start + __popc(masks[j] & ((1u << lane) - 1u));
        if ((masks[j] & (1u << lane)) && off < IdxPack) buf.pair[off] = make_uint2(key[j], base + N*j + tid);
        start += __popc(masks[j]);
    }
}
