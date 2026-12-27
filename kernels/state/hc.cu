#define QE_FLASH_DEV_TU
#include "idle_probe.cuh"
#include "flash/flash.h"
#include "kernels/gemv_h16.cuh"
#include <cuda_fp16.h>
#include <cooperative_groups.h>

namespace flash {

static constexpr int NP = H / 256;
static_assert(H == 2048 && HC == 4 && NP == 8);
static __device__ uint4 hc_pack[RW];
static __device__ uint4 hh_pack[256];

__half* sm86_hc_buffer() {
    void* ptr = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&ptr, hc_pack));
    return static_cast<__half*>(ptr);
}

template<bool Pack, bool Update, int Blocks = 0, bool Early = false>
static __global__ void __launch_bounds__(512) sm86_norm(float* __restrict__ R, const float* __restrict__ inj,
        const float* __restrict__ y, float* __restrict__ rinv, float* __restrict__ copy,
        const uint4* weights = nullptr) { QE_IDLE_PROBE_SITE;
    const int tid = threadIdx.x, n = int(blockIdx.x) - (Early ? Blocks : 0), row = n / HC;
    if constexpr (Blocks > 0) {
        const int rows = int(gridDim.x) - Blocks;
        if (n < 0 || n >= rows) {
            const int slot = Early ? n + Blocks : n - rows;
            for (int i = slot * 512 + tid; i < HCD_ROWS * RW / 128; i += Blocks * 512)
                asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(weights + i * 8));
            return;
        }
    }
    float* rr = R + n * H;
    float v[4], add[4];
    const float w = Update ? inj[n] : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = rr[tid + j * 512];
        if (Update) add[j] = y[row * H + tid + j * 512];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = tid + j * 512;
        float a = v[j];
        if (Update) {
            a = __fmaf_rn(w, add[j], a);
            if (copy) copy[n * H + d] = a;
            else rr[d] = a;
        }
        if (Pack) {
            const int c = (n % HC) * H + d;
            const int off = (c / 32) * 256 + row * 32 + (c / 2 % 4) * 8 + (c / 8 % 4) * 2 + (c & 1);
            reinterpret_cast<__half*>(hc_pack)[off] = __float2half_rn(a);
        }
        ss = __fmaf_rn(a, a, ss);
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    __shared__ float partial[16];
    if ((tid & 31) == 0) partial[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) total += partial[i];
        rinv[n] = rsqrtf(total / H + EPS);
    }
}

template<int Sel, int Layout = 0>
static __device__ __forceinline__ unsigned hc_pair(unsigned w) {
    unsigned v;
    if constexpr (Layout < 2) v = __byte_perm(w, 0x64646464u, Sel);
    else if constexpr (Sel == 0x4140) v = (w & 0x00ff00ffu) | 0x64006400u;
    else if constexpr (Layout == 2) v = __byte_perm(w, 0x64646464u, 0x4341);
    else v = ((w >> 8) & 0x00ff00ffu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<unsigned*>(&h);
}

template<int Layout = 0>
static __device__ __forceinline__ void hc_mma(float c[4], unsigned lo, unsigned hi, unsigned b0, unsigned b1) {
    if constexpr (Layout == 0) {
        lo ^= 0x80808080u;
        hi ^= 0x80808080u;
    }
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(hc_pair<0x4140, Layout>(lo)), "r"(hc_pair<0x4342, Layout>(lo)),
          "r"(hc_pair<0x4140, Layout>(hi)), "r"(hc_pair<0x4342, Layout>(hi)), "r"(b0), "r"(b1));
}

#include "hcd_staged.cuh"
#include "hc_band.cuh"
#include "hcu_packed.cuh"
#include "hc_grid.cuh"
#include "hc_groups.cuh"
#include "hc_warp_up.cuh"
#include "hc_lane.cuh"
#include "hc_multi.cuh"

template<bool L1 = false>
static __device__ __forceinline__ void blend(int row, int d, const float* __restrict__ p, const float* __restrict__ rinv,
        __half* __restrict__ hh, float* __restrict__ inj, bool pack = false) {
    if (d >= LOWRANK + HC) return;
    float parts[HC][NP];
#pragma unroll
    for (int i = 0; i < HC; ++i)
#pragma unroll
        for (int j = 0; j < NP; ++j)
            parts[i][j] = L1 ? __ldg(p + ((row * HC + i) * NP + j) * HCD_ROWS + d)
                             : __ldcg(p + ((row * HC + i) * NP + j) * HCD_ROWS + d);
    float z = 0.f;
#pragma unroll
    for (int i = 0; i < HC; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < NP; ++j) acc += parts[i][j];
        z = __fmaf_rn(acc, rinv[row * HC + i], z);
    }
    z /= HC;
    const float den = 1.f + __expf(-z);
    if (d < LOWRANK) {
        const __half v = __float2half_rn(z / den);
        hh[row * LOWRANK + d] = v;
        if (pack) {
            const int index = d / 32 * 256 + row * 32 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + d % 2;
            reinterpret_cast<__half*>(hh_pack)[index] = v;
        }
    }
    else if (inj) inj[row * HC + d - LOWRANK] = 2.f * (1.f / den);
}

#include "../moe/mix.cuh"

static __device__ unsigned arrivals[HCD_ROWS / 16];

template<int Warps, bool Last>
static __global__ void __launch_bounds__(Warps * 32) sm86_proj(const uint4* __restrict__ q, const bf16* __restrict__ scales,
        float* __restrict__ P, int m, const float* __restrict__ rinv, __half* hh, float* inj) { QE_IDLE_PROBE_SITE;
    const int tile = blockIdx.x, lane = threadIdx.x & 31, wi = blockIdx.y * Warps + threadIdx.x / 32;
    const int g = lane >> 2, t = lane & 3;
    const uint4* w = q + tile * RW + wi * 256 + lane;
    const bf16* s = scales + tile * (RW / 128) * 16 + wi * 32 + g;
    uint4 weights[8], b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = __ldg(w + j * 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = __ldg(hc_pack + wi * 256 + j * 32 + lane);
    float a[4] = {};
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
        float c[4] = {};
        const float s0 = __bfloat162float(s[gi * 16]), s8 = __bfloat162float(s[gi * 16 + 8]);
#pragma unroll
        for (int i = gi * 4; i < gi * 4 + 4; ++i) {
            hc_mma(c, weights[i].x, weights[i].y, b[i].x, b[i].y);
            hc_mma(c, weights[i].z, weights[i].w, b[i].z, b[i].w);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = __fmaf_rn(c[i], i & 2 ? s8 : s0, a[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = t * 2 + i % 2;
        if (row < m) P[(row * HC * NP + wi) * HCD_ROWS + tile * 16 + g + (i / 2) * 8] = a[i];
    }
    if constexpr (Last) {
        __shared__ bool last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicInc(arrivals + tile, gridDim.y - 1) == gridDim.y - 1;
        __syncthreads();
        if (last)
            for (int i = threadIdx.x; i < m * 16; i += Warps * 32)
                blend(i / 16, tile * 16 + i % 16, P, rinv, hh, inj);
    }
}

template<int Threads, bool Pack, bool L1>
static __global__ void sm86_mix(const float* __restrict__ p, const float* __restrict__ rinv,
        __half* __restrict__ hh, float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    blend<L1>(blockIdx.y, blockIdx.x * Threads + threadIdx.x, p, rinv, hh, inj, Pack);
}

void sm86_shadow_norm(float* R, int m, const float* y, const float* inj, float* rinv, float* dst, cudaStream_t st) {
    if (y) sm86_norm<false, true><<<m * HC, 512, 0, st>>>(R, inj, y, rinv, dst);
    else sm86_norm<false, false><<<m * HC, 512, 0, st>>>(R, inj, nullptr, rinv, nullptr);
}

void sm86_hc_start(int mode, const HcW& w, float* R, float* P, int m, const float* y,
                   const float* inj, float* rinv, __half* hh, float* next, cudaStream_t st) {
    auto prefetch = [&]<int B, bool Early>() {
        sm86_norm<true, true, B, Early><<<B + m * HC, 512, 0, st>>>(R, inj, y, rinv, nullptr, w.fd.q);
    };
    if (y && mode == 21) prefetch.template operator()<16, false>();
    else if (y && mode == 22) prefetch.template operator()<16, true>();
    else if (y && mode == 23) prefetch.template operator()<34, false>();
    else if (y && mode == 24) prefetch.template operator()<34, true>();
    else if (y) sm86_norm<true, true><<<m * HC, 512, 0, st>>>(R, inj, y, rinv, nullptr);
    else sm86_norm<true, false><<<m * HC, 512, 0, st>>>(R, inj, nullptr, rinv, nullptr);
    auto run = [&]<int Warps, bool Last = false>() {
        sm86_proj<Warps, Last><<<dim3(HCD_ROWS / 16, HC * NP / Warps), Warps * 32, 0, st>>>(w.fd.q, w.fd.s, P, m, rinv, hh, next);
    };
    if (mode == 4 || mode >= 21) run.template operator()<2>();
    else if (mode == 5) run.template operator()<8>();
    else if (mode == 8) run.template operator()<2, true>();
    else if (mode == 9) run.template operator()<4, true>();
    else if (mode == 10) run.template operator()<8, true>();
    else run.template operator()<4>();
}

void sm86_hc_ready(const HcW& w, float* p, int m, cudaStream_t st) {
    sm86_proj<2, false><<<dim3(HCD_ROWS / 16, HC * NP / 2), 64, 0, st>>>(w.fd.q, w.fd.s, p, m,
                                                                         nullptr, nullptr, nullptr);
}

void sm86_hc_end(int mode, int up, int mid, const uint4* uq, const float* P, const float* rinv, __half* hh, float* inj, int m, cudaStream_t st) {
    if (mid >= 3) return sm86_run_mix(mid, (up >= 3 && (up < 8 || (up >= 18 && m != 1))), uq, P, rinv, hh, inj, m, st);
    auto run = [&]<int Threads, bool Pack = false, bool L1 = false>() {
        sm86_mix<Threads, Pack, L1><<<dim3((LOWRANK + HC + Threads - 1) / Threads, m), Threads, 0, st>>>(P, rinv, hh, inj);
    };
    if (mid == 1) {
        if ((up >= 3 && (up < 8 || (up >= 18 && m != 1)))) run.template operator()<32, true, true>();
        else run.template operator()<32, false, true>();
    } else if (mid == 2) {
        if ((up >= 3 && (up < 8 || (up >= 18 && m != 1)))) run.template operator()<64, true, true>();
        else run.template operator()<64, false, true>();
    } else if ((up >= 3 && (up < 8 || (up >= 18 && m != 1)))) run.template operator()<32, true>();
    else if (mode == 6) run.template operator()<128>();
    else run.template operator()<32>();
}

}
