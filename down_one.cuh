template<bool Shared, int Schedule, bool Shuffle>
static __device__ __forceinline__ void single_span(const MoeJob* jobs, const __half* act,
        int base, int size, unsigned long long ptr, float sum[4]) {
    const int lane = threadIdx.x & 31, row = blockIdx.x, g = lane / 4;
    constexpr int N = Shared ? 4 : 5;
#pragma unroll
    for (int start = 0; start < N; start += Schedule) {
        if (start >= size) break;
        Fragment<Shared> f[Schedule];
#pragma unroll
        for (int i = 0; i < Schedule; ++i) {
            const int j = start + i;
            if (j >= size || j >= N) break;
            const auto* q = Shuffle ? reinterpret_cast<const uint4*>(__shfl_sync(0xffffffffu, ptr, j))
                                    : jobs[base + j].dq;
            const uint4* w = q + row * (Shared ? 128 : 64) + lane;
#pragma unroll
            for (int z = 0; z < (Shared ? 4 : 2); ++z) f[i].w[z] = __ldg(w + z * 32);
            if constexpr (Shared) {
                const bf16* s = reinterpret_cast<const bf16*>(q + SH8_DQ / 16) + row * 16 + g;
                f[i].s0 = __bfloat162float(s[0]) * (16.f * kXhScale);
                f[i].s8 = __bfloat162float(s[8]) * (16.f * kXhScale);
            } else {
                const __half* s = reinterpret_cast<const __half*>(q + GD_Q / 16) + row * 16 + g;
                f[i].s0 = __half2float(s[0]) * kXhScale;
                f[i].s8 = __half2float(s[8]) * kXhScale;
            }
            const uint4* x = reinterpret_cast<const uint4*>(act + (base + j) * MAXM * GRP + (lane & 3) * 16);
            f[i].x[0] = x[0]; f[i].x[1] = x[1]; f[i].x[2] = x[8]; f[i].x[3] = x[9];
        }
#pragma unroll
        for (int i = 0; i < Schedule; ++i)
            if (start + i < N && start + i < size) f[i].accumulate(sum);
    }
}

template<int Hint>
static __device__ __forceinline__ void sm86_dn_fetch(const uint4* next) {
    constexpr int lines = HCD_ROWS * RW / 128, per = lines / (H / 16);
    static_assert(per == 136);
    constexpr int shape = (Hint >> 2) & 3;
    const int i = shape == 0 ? blockIdx.x * per + threadIdx.x :
                  shape == 1 ? blockIdx.x * 256 + threadIdx.x :
                  shape == 2 ? blockIdx.x * per + 2 * threadIdx.x :
                               blockIdx.x * per + 4 * threadIdx.x;
    if (shape == 1 ? i < lines : threadIdx.x < (per >> (shape == 2 ? 1 : shape == 3 ? 2 : 0))) {
        if constexpr (Hint & 32) {
            unsigned val;
            asm volatile("ld.global.nc.L1::no_allocate.L2::128B.u32 %0, [%1];" : "=r"(val) : "l"(next + i * 8));
        } else if constexpr (Hint & 16)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(next + i * 8));
        else asm volatile("prefetch.global.L2 [%0];" :: "l"(next + i * 8));
    }
}

template<int Routed, int Shared, bool Shuffle, int Min, int Hint = 0>
static __global__ void __launch_bounds__(256, Min) sm86_dn_single(const MoeJob* __restrict__ jobs,
        const __half* __restrict__ act, float* __restrict__ out, const uint4* next = nullptr) { QE_IDLE_PROBE_SITE;
    static_assert(TOPK * NGRP == 32 && NGRP == 4);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    const int base = warp * 36 / 8, size = warp == 7 ? 1 : 4 + (warp & 1);
    const auto p = Shuffle && lane < size ? reinterpret_cast<unsigned long long>(jobs[base + lane].dq) : 0ull;
    const auto h = Shuffle && warp == 7 && lane < 4 ? reinterpret_cast<unsigned long long>(jobs[32 + lane].dq) : 0ull;
    float sum[4] = {};
    if constexpr ((Hint & 3) == 1) sm86_dn_fetch<Hint>(next);
    single_span<false, Routed, Shuffle>(jobs, act, base, size, p, sum);
    if constexpr ((Hint & 3) == 2) sm86_dn_fetch<Hint>(next);
    if (warp == 7) single_span<true, Shared, Shuffle>(jobs, act, 32, 4, h, sum);
    __shared__ float2 part[8][8];
    if (!(lane & 3)) part[warp][g] = make_float2(sum[0], sum[2]);
    if constexpr ((Hint & 3) == 3) sm86_dn_fetch<Hint>(next);
    __syncthreads();
    if (warp || (lane & 3)) return;
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        const float2 x = part[w][g];
        sum[0] += x.x;
        sum[2] += x.y;
    }
    out[blockIdx.x * 16 + g] = sum[0] + 0.f;
    out[blockIdx.x * 16 + g + 8] = sum[2] + 0.f;
}

static void sm86_down_single(int mode, const MoeJob* j, const __half* x, float* o, cudaStream_t st) {
    auto run = [&]<int R, int S, bool Shuffle, int Min = 2>() {
        sm86_dn_single<R, S, Shuffle, Min><<<H / 16, 256, 0, st>>>(j, x, o);
    };
    if (mode == 25) run.template operator()<1, 1, true>();
    if (mode == 26) run.template operator()<2, 2, true>();
    if (mode == 27) run.template operator()<3, 2, true>();
    if (mode == 28) run.template operator()<2, 2, false>();
    if (mode == 29) run.template operator()<5, 4, false, 1>();
    if (mode == 30) run.template operator()<3, 2, false, 1>();
    if (mode == 31) run.template operator()<2, 1, false, 3>();
    if (mode == 32) run.template operator()<3, 2, true, 3>();
}
