template<bool Group>
static __device__ __forceinline__ void sm86_bin(const unsigned* h, unsigned kth, uint2* result) {
    const int lane = threadIdx.x & 31;
    const uint4 p = reinterpret_cast<const uint4*>(h)[63 - 2 * lane];
    const uint4 q = reinterpret_cast<const uint4*>(h)[62 - 2 * lane];
    unsigned group = ((p.x + p.y) + (p.z + p.w)) + ((q.x + q.y) + (q.z + q.w));
    unsigned inc = group;
    if constexpr (Group) {
        const unsigned warp = threadIdx.x / 32;
        const unsigned preceding = __reduce_add_sync(0xffffffffu, lane < warp ? group : 0u);
        if (lane != warp) return;
        inc += preceding;
    } else {
#pragma unroll
    for (int off = 1; off < 32; off *= 2) {
        const unsigned prev = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += prev;
    }
    }
    if (inc - group < kth && inc >= kth) {
        unsigned rem = kth - (inc - group);
        const unsigned hi = p.x + p.y + p.z + p.w;
        int digit = 255 - lane * 8;
        const uint4 r = rem <= hi ? p : q;
        if (rem > hi) { rem -= hi; digit -= 4; }
        const unsigned pair = r.w + r.z;
        const unsigned first = rem <= pair ? r.w : r.y;
        if (rem > pair) { rem -= pair; digit -= 2; }
        if (rem > first) { rem -= first; --digit; }
        const unsigned count = digit & 2 ? (digit & 1 ? r.w : r.z) : (digit & 1 ? r.y : r.x);
        *result = make_uint2(digit, rem == count ? 0u : rem);
    }
}

template<int Items, bool Group, int Shift, bool Prefill>
static __global__ void __launch_bounds__(1024) sm86_threshold(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos, int* __restrict__ ids, int* __restrict__ counts, unsigned* seq) { QE_IDLE_PROBE_SITE;
    constexpr int Threads = 1024;
    static_assert(IDX_R == 4 && IDX_TOPB == 512);
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (Prefill ? (*pos + row + 1) : (pos[row] + 1)) / IDX_R;
    if (!row && !tid) ++*seq;
    if (n <= IDX_TOPB) {
        if (!tid) counts[row] = -1;
        return;
    }
    const int begin = warp * Items * 32 + lane;
    unsigned key[Items];
    __shared__ __align__(16) unsigned hist[5][256];
    __shared__ uint2 part[5];
    __shared__ int low;
    __shared__ int sizes[32];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = begin + j * 32;
        const unsigned x = i < n ? __float_as_uint(scores[row * stride + i]) : 0;
        key[j] = i < n ? (x & 0x80000000u ? ~x : x | 0x80000000u) : 0;
    }
    if (tid < 256) reinterpret_cast<uint4*>(hist)[tid] = {};
    if constexpr (Shift) {
        if (tid < 256) hist[4][tid] = 0;
        if (!warp) {
            unsigned a = __reduce_max_sync(0xffffffffu, key[0]);
            if (!tid) low = int(a >> Shift) - 128;
        }
    }
    __syncthreads();
    unsigned prefix = 0, k = IDX_TOPB;
    auto quantile = [&](int which) {
        __syncthreads();
        if (Group || !warp) sm86_bin<Group>(hist[which], k, part + which);
        __syncthreads();
        return part[which];
    };
    int remaining = 32;
    if constexpr (Shift) {
        const int lo = low;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int v = max(0, min(255, int(key[j] >> Shift) - lo));
            if (begin + j * 32 < n) atomicAdd(&hist[4][v], 1u);
        }
        const uint2 b = quantile(4);
        // The two saturated bins span multiple prefixes. Refine those from the full keys.
        if (b.x != 0 && b.x != 255) {
            prefix = unsigned(lo + b.x) << Shift;
            remaining = Shift;
            k = b.y;
        }
    }
    // k == 0 means the entire boundary bucket is wanted, including all ties.
#pragma unroll 1
    for (int pass = 0; k && remaining > 0; ++pass) {
        const int bits = min(8,remaining);
        const unsigned mask = remaining == 32 ? 0 : 0xffffffffu << remaining;
        remaining -= bits;
        const unsigned keep = (1u << bits) - 1u;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const unsigned x = key[j], v = (x >> remaining) & keep;
            if ((x & mask) == prefix && begin + j * 32 < n) atomicAdd(&hist[pass][v], 1u);
        }
        const uint2 b = quantile(pass);
        prefix |= b.x << remaining;
        k = b.y;
    }
    int offset[Items], sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const bool hit = key[j] >= prefix && begin + j * 32 < n;
        const unsigned hits = __ballot_sync(0xffffffffu, hit);
        offset[j] = hit ? sum + __popc(hits & ((1u << lane) - 1)) : -1;
        sum += __popc(hits);
    }
    if (!lane) sizes[warp] = sum;
    __syncthreads();
    const int base = __reduce_add_sync(0xffffffffu, lane < warp ? sizes[lane] : 0);
    if (tid == Threads - 32) counts[row] = base + sum;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (offset[j] >= 0) ids[row * stride + base + offset[j]] = begin + j * 32;
}

