#define QE_FLASH_DEV_TU
#include "idle_probe.cuh"
#include "flash/flash.h"
#include "kernels/gemv_h16.cuh"
#include <cstdlib>

namespace flash {

static_assert(H == 2048 && GRP == 128 && NGRP == 4 && MAXM == 64);
static __device__ float scratch[8 * H];

template<bool Shared>
struct Fragment {
    uint4 w[Shared ? 4 : 2], x[4];
    float s0, s8;

    __device__ __forceinline__ void load(const MoeJob& job, const __half* row, int r, int lane) {
        const int g = lane / 4;
        const uint4* q = job.dq + r * (Shared ? 128 : 64) + lane;
        const uint4* a = reinterpret_cast<const uint4*>(row + (lane % 4) * 16);
#pragma unroll
        for (int i = 0; i < (Shared ? 4 : 2); ++i) w[i] = __ldg(q + i * 32);
        if constexpr (Shared) {
            const bf16* scale = reinterpret_cast<const bf16*>(job.ds) + r * 16 + g;
            s0 = __bfloat162float(scale[0]) * (16.f * kXhScale);
            s8 = __bfloat162float(scale[8]) * (16.f * kXhScale);
        } else {
            const __half* scale = job.ds + r * 16 + g;
            s0 = __half2float(scale[0]) * kXhScale;
            s8 = __half2float(scale[8]) * kXhScale;
        }
        x[0] = a[0]; x[1] = a[1]; x[2] = a[8]; x[3] = a[9];
    }

    __device__ __forceinline__ void accumulate(float sum[4]) const {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t h[2] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                if constexpr (Shared) {
                    const uint4 p = w[2 * c + i / 2];
                    xh_dequant_w8(i % 2 ? p.z : p.x, i % 2 ? p.w : p.y, a);
                } else {
                    const uint4 p = w[c];
                    const uint32_t q[4] = {p.x, p.y, p.z, p.w};
                    xh_dequant_kf(q[i], a);
                }
                const uint4 b = x[2 * c + i / 2];
                xh_mma(h, a, i % 2 ? b.z : b.x, i % 2 ? b.w : b.y);
            }
            xh_flush(sum, h, s0, s8);
        }
    }
};

template<int Depth, bool Shared>
__device__ __forceinline__ void span(const MoeJob* jobs, const __half* row, int begin, int end,
                                     int r, int lane, float sum[4]) {
    for (int j = begin; j < end; j += Depth) {
        Fragment<Shared> f[Depth];
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) f[i].load(jobs[j + i], row + (j + i) * MAXM * GRP, r, lane);
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) f[i].accumulate(sum);
    }
}

template<int Depth>
__global__ void __launch_bounds__(256, 2) sm86_dn(const MoeJob* __restrict__ jobs,
        const int* __restrict__ count, const __half* __restrict__ act, float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, n = *count;
    const int begin = warp * n / 8, end = (warp + 1) * n / 8;
    int split = end;
    while (split > begin && job_s8<5>(jobs[split - 1].gq)) --split;
    const __half* row = act + (g < m ? g : 0) * GRP;
    float sum[4] = {};
    span<Depth, false>(jobs, row, begin, split, r, lane, sum);
    span<1, true>(jobs, row, split, end, r, lane, sum);

    __shared__ float partial[8][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[warp][lane][i] = sum[i];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int w = 1; w < 8; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] += partial[w][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = (lane % 4) * 2 + i % 2;
        if (token < m) (out ? out : scratch)[token * H + r * 16 + g + (i / 2) * 8] = sum[i] + 0.f;
    }
}

struct Stats {
    unsigned long long launches, mismatches, nonfinite;
};
static __device__ Stats stats[4][9];

static __global__ void check_bits(int depth, const float* ref, int m) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Stats& s = stats[depth - 1][m];
    if (!i) atomicAdd(&s.launches, 1ull);
    const unsigned a = __float_as_uint(ref[i]), b = __float_as_uint(scratch[i]);
    if (a != b) atomicAdd(&s.mismatches, 1ull);
    if ((a & 0x7fffffff) >= 0x7f800000 || (b & 0x7fffffff) >= 0x7f800000) atomicAdd(&s.nonfinite, 1ull);
    scratch[i] = __uint_as_float(0x7fc00000);
}

extern "C" int sm86_stats(Stats* dst) {
    return cudaMemcpyFromSymbol(dst, stats, sizeof(stats));
}

#include "../state/residual.cuh"
#include "down_fast.cuh"
#include "down_shuffle.cuh"
#include "down_tail.cuh"
#include "down_one.cuh"
#ifdef SM86_PARALLEL_TEST
#include "down_parallel.cuh"
#endif

void sm86_down(int mode, const MoeJob* jobs, const int* count, const __half* act, float* out,
               int m, cudaStream_t stream) {
#ifdef SM86_PARALLEL_TEST
    if (mode >= 33 && m == 1) return sm86_down_parallel(mode, jobs, act, out, stream);
#endif
    if (mode >= 25 && mode <= 32) {
        if (m == 1) return sm86_down_single(mode, jobs, act, out, stream);
        mode = 17;
    }
    if (mode >= 15) return sm86_down_shuffle(mode, jobs, count, act, out, m, stream);
    if (mode >= 9) return sm86_down_tail(mode, jobs, count, act, out, m, stream);
    if (mode >= 5) return sm86_down_fast(mode, jobs, count, act, out, m, stream);
    auto launch = [&]<int D>() {
        if (mode != -1 && mode != D) return;
        sm86_dn<D><<<H / 16, 256, 0, stream>>>(jobs, count, act, mode == -1 ? nullptr : out, m);
        if (mode == -1) check_bits<<<m * H / 256, 256, 0, stream>>>(D, out, m);
    };
    if (mode != -1 && (mode < 1 || mode > 4)) std::abort();
    launch.template operator()<1>();
    launch.template operator()<2>();
    launch.template operator()<3>();
    launch.template operator()<4>();
}

}
