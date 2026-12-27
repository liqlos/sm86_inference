static __device__ __forceinline__ void sm86_long_hist_add(unsigned* hist, unsigned digit, bool active) {
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (active) {
        const unsigned peers = __match_any_sync(mask, digit);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(hist + digit, __popc(peers));
    }
}

static __device__ __forceinline__ unsigned sm86_long_key(float f) {
    const unsigned x = __float_as_uint(f);
    return x & 0x80000000u ? ~x : x | 0x80000000u;
}

template<bool Prefill>
static __global__ void __launch_bounds__(512) sm86_long_kernel(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos, int* __restrict__ ids, int* __restrict__ counts, unsigned* seq) { QE_IDLE_PROBE_SITE;
    constexpr int Threads = 512, Warps = Threads / 32, Capacity = 8192;
    static_assert(IDX_R == 4 && IDX_TOPB == 512);
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = ((Prefill ? *pos + row : pos[row]) + 1) / IDX_R;
    if (!row && !tid) ++*seq;
    if (n <= IDX_TOPB) {
        if (!tid) counts[row] = -1;
        return;
    }
    const float* src = scores + (size_t)row * stride;
    __shared__ __align__(16) unsigned hist[256];
    __shared__ unsigned candidates[Capacity], used;
    __shared__ uint2 digit;
    __shared__ int totals[Warps], offsets[Warps];
    if (tid < 256) hist[tid] = 0;
    if (!tid) used = 0;
    __syncthreads();
    for (int base = warp * 32; base < n; base += Threads) {
        const int i = base + lane;
        const unsigned key = i < n ? sm86_long_key(src[i]) : 0;
        sm86_long_hist_add(hist, key >> 24, i < n);
    }
    __syncthreads();
    if (!warp) sm86_bin<false>(hist, IDX_TOPB, &digit);
    __syncthreads();
    const unsigned high = digit.x;
    unsigned k = digit.y;
    unsigned prefix = high << 24;
    if (k) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int base = warp * 32; base < n; base += Threads) {
            const int i = base + lane;
            const unsigned key = i < n ? sm86_long_key(src[i]) : 0;
            const bool hit = i < n && key >> 24 == high;
            sm86_long_hist_add(hist, (key >> 16) & 255u, hit);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            unsigned start = 0;
            if (mask) {
                const int leader = __ffs(mask) - 1;
                if (lane == leader) start = atomicAdd(&used, __popc(mask));
                start = __shfl_sync(0xffffffffu, start, leader);
                if (hit) {
                    const unsigned at = start + __popc(mask & ((1u << lane) - 1u));
                    if (at < Capacity) candidates[at] = key;
                }
            }
        }
        __syncthreads();
        const unsigned size = used;
        if (!warp) sm86_bin<false>(hist, k, &digit);
        __syncthreads();
        prefix |= digit.x << 16;
        k = digit.y;
#pragma unroll
        for (int shift = 8; shift >= 0 && k; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            const unsigned mask = 0xffffffffu << (shift + 8);
            if (size <= Capacity) {
                for (int base = warp * 32; base < (int)size; base += Threads) {
                    const int i = base + lane;
                    const unsigned key = i < (int)size ? candidates[i] : 0;
                    sm86_long_hist_add(hist, (key >> shift) & 255u, i < (int)size && (key & mask) == prefix);
                }
            } else {
                for (int base = warp * 32; base < n; base += Threads) {
                    const int i = base + lane;
                    const unsigned key = i < n ? sm86_long_key(src[i]) : 0;
                    sm86_long_hist_add(hist, (key >> shift) & 255u, i < n && (key & mask) == prefix);
                }
            }
            __syncthreads();
            if (!warp) sm86_bin<false>(hist, k, &digit);
            __syncthreads();
            prefix |= digit.x << shift;
            k = digit.y;
            if (!k) break;
        }
    }
    const int chunks = (n + 31) / 32;
    const int lo = (chunks * warp / Warps) * 32;
    const int hi = min(n, (chunks * (warp + 1) / Warps) * 32);
    int count = 0;
    for (int base = lo; base < hi; base += 32) {
        const int i = base + lane;
        const bool hit = i < hi && sm86_long_key(src[i]) >= prefix;
        count += __popc(__ballot_sync(0xffffffffu, hit));
    }
    if (!lane) totals[warp] = count;
    __syncthreads();
    if (tid < Warps) {
        int preceding = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) if (w < tid) preceding += totals[w];
        offsets[tid] = preceding;
    }
    __syncthreads();
    int out = offsets[warp];
    for (int base = lo; base < hi; base += 32) {
        const int i = base + lane;
        const bool hit = i < hi && sm86_long_key(src[i]) >= prefix;
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (hit) ids[(size_t)row * stride + out + __popc(mask & ((1u << lane) - 1u))] = i;
        out += __popc(mask);
    }
    if (!tid) counts[row] = offsets[Warps - 1] + totals[Warps - 1];
}

#include "idx_grid.cuh"
#include "idx_sample.cuh"

static void sm86_long_select(int mode, bool prefill, int m, const float* scores, int stride,
        const int* pos, int* sel, int* nsel, unsigned* seq, cudaStream_t st) {
    if (mode >= 9) {
        auto run = [&]<int Map>() {
            if (!prefill && m <= 8) {
                sm86_idx_admit<4,1><<<dim3((stride+2047)/2048,m),512,0,st>>>(scores,stride,pos);
                sm86_sample_idx<false,8,true,Map><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
            } else if (prefill) sm86_sample_idx<true,8,false,Map><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
            else sm86_sample_idx<false,8,false,Map><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
        };
        if (mode == 9) run.template operator()<1>();
        else if (mode == 10) run.template operator()<2>();
        else if (mode == 11) run.template operator()<3>();
        else if (mode == 12) run.template operator()<5>();
        else if (mode == 13) run.template operator()<7>();
        else if (mode == 14) run.template operator()<11>();
        else if (mode == 16) run.template operator()<27>();
#ifdef SM86_BENCH_RADIX
        else if (mode == 15) run.template operator()<19>();
        else if (mode == 17) run.template operator()<35>();
        else if (mode == 18) run.template operator()<43>();
        else if (mode == 19) run.template operator()<59>();
        else if (mode == 20) run.template operator()<75>();
        else if (mode == 21) run.template operator()<107>();
        else if (mode == 22) run.template operator()<139>();
        else if (mode == 23) run.template operator()<155>();
        else if (mode == 24) run.template operator()<267>();
        else if (mode == 25) run.template operator()<283>();
#endif
        else CHECK(false, "sm86 sample index mode");
    } else if (mode >= 5 && !prefill && m <= 8) {
        CHECK(mode <= 8, "sm86 index grid mode");
        auto grid = [&]<int Items, int Policy>() {
            constexpr int stripe = Items * 512;
            sm86_idx_admit<Items,Policy><<<dim3((stride+stripe-1)/stripe,m),512,0,st>>>(scores,stride,pos);
        };
        if (mode == 5) grid.template operator()<4,0>();
        else if (mode == 6) grid.template operator()<4,1>();
        else if (mode == 7) grid.template operator()<8,1>();
        else grid.template operator()<16,1>();
        sm86_sample_idx<false,8,true><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
    } else if (mode >= 2) {
        auto go = [&]<int U>() {
            if (prefill) sm86_sample_idx<true, U><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
            else sm86_sample_idx<false, U><<<m,1024,0,st>>>(scores,stride,pos,sel,nsel,seq);
        };
        if (mode == 2) go.template operator()<4>();
        else if (mode == 3 || mode >= 5) go.template operator()<8>();
        else go.template operator()<16>();
    } else if (prefill) sm86_long_kernel<true><<<m, 512, 0, st>>>(scores, stride, pos, sel, nsel, seq);
    else sm86_long_kernel<false><<<m, 512, 0, st>>>(scores, stride, pos, sel, nsel, seq);
}
