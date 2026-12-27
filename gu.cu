#define QE_FLASH_DEV_TU
#include "idle_probe.cuh"
#include "flash/flash.h"
#include "kernels/gemv_h16.cuh"

namespace flash {

static __device__ float shared_gate[8 * INTER];

template<bool Shared, bool Stream, int Copies = 0, bool Linear = false, int Unroll = 8>
static __device__ __forceinline__ void gate_up(float a[4], const uint4* q, const __half* s,
                                                const __half* x, int row, int m) {
    const int lane = threadIdx.x % 32, warp = (threadIdx.x / 32) & 3, g = lane / 4;
    const int first = (row * 16 + warp * 4);
    const uint4* w = q + first * (Shared ? 128 : 64) + lane;
    const uint4* b = reinterpret_cast<const uint4*>(x + (g < m ? g : 0) * H + (lane & 3) * 16 + warp * 512);
    uint4 weights[Shared ? 16 : 8];
    float scales[4][2];
#pragma unroll
    for (int i = 0; i < (Shared ? 16 : 8); ++i) {
        if constexpr (Stream) {
            uint4& r = weights[i];
            asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(w + i * 32));
        } else weights[i] = __ldg(w + i * 32);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half* sp = s + (first + i) * 16 + g;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if constexpr (Shared)
                scales[i][j] = __bfloat162float(reinterpret_cast<const bf16*>(sp)[j * 8]) * (kXhScale * 16.f);
            else scales[i][j] = __half2float(sp[j * 8]) * kXhScale;
        }
    }
    const uint32_t* lut = nullptr;
    if constexpr (Copies) {
        __shared__ uint32_t pairs[256 * Copies];
        auto half_bits = [](unsigned i) {
            const unsigned low = qe_prmt(kKfLo0, kKfLo1, i & 7) & 255;
            const unsigned high = qe_prmt(kKfHi0, kKfHi1, i & 7) & 255;
            return low | (high << 8) | ((i & 8) << 12);
        };
        const int tid = threadIdx.x;
        if constexpr (Linear) {
#pragma unroll
            for (int i = tid; i < 128 * Copies; i += 128) {
                const unsigned n = i / Copies;
                const unsigned p = half_bits(n) | (half_bits(n >> 4) << 16);
                pairs[i] = p;
                pairs[128 * Copies + i] = p | 0x80000000u;
            }
        } else {
            const unsigned p = half_bits(tid) | (half_bits(tid >> 4) << 16);
#pragma unroll
            for (int r = 0; r < Copies; ++r) {
                pairs[tid * Copies + r] = p;
                pairs[(tid + 128) * Copies + r] = p | 0x80000000u;
            }
        }
        lut = pairs + (lane & (Copies - 1));
        __syncthreads();
    }
#pragma unroll Unroll
    for (int c = 0; c < 8; ++c) {
        const uint4 b0 = b[8 * c], b1 = b[8 * c + 1];
        unsigned h[2] = {};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            unsigned u[4];
            if constexpr (Shared) {
                const uint4 r = weights[c * 2 + f / 2];
                xh_dequant_w8(f & 1 ? r.z : r.x, f & 1 ? r.w : r.y, u);
            } else {
                const uint4 r = weights[c];
                unsigned words[4] = {r.x, r.y, r.z, r.w};
                if constexpr (Copies) {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        u[i] = lut[((words[f] >> (8 * i)) & 255) * Copies];
                } else xh_dequant_kf(words[f], u);
            }
            const uint4 v = f < 2 ? b0 : b1;
            xh_mma(h, u, f & 1 ? v.z : v.x, f & 1 ? v.w : v.y);
        }
        xh_flush(a, h, scales[c / 2][0], scales[c / 2][1]);
    }
}

template<bool Pair = false, int Layout = 0>
static __device__ __forceinline__ void finish_gu(float a[4], int job, float* tmp,
        const float* jw, __half* acth, int m, int tile = -1) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float4 parts[4][32];
    parts[warp][lane] = make_float4(a[0], a[1], a[2], a[3]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int w = 1; w < 4; ++w) {
        const auto v = parts[w][lane];
        a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w;
    }
    const int d = (tile < 0 ? blockIdx.x : tile) * 8 + lane / 4;
    if constexpr (Pair) {
        const int tok = (lane & 3) * 2;
        unsigned word = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = tok + i;
            if (row < m) {
                const float v = (a[i] / (1.f + __expf(-a[i]))) * a[i + 2];
                word |= unsigned(__half_as_ushort(to_xh(v * jw[job * MAXM + row]))) << (16 * i);
            }
        }
        const unsigned b = __shfl_xor_sync(0xffffffffu, word, 4);
        if constexpr (Layout >= 2) {
            const int row = tok + (d & 1), k = d / 8, sub = (d / 2) % 4;
            constexpr int pitch = Layout == 5 ? 4 : 32;
            constexpr int v = Layout == 2 ? 4 : Layout == 3 ? 2 : 1;
            const unsigned value = d & 1 ? __byte_perm(b, word, 0x7632) : __byte_perm(word, b, 0x5410);
            const int index = ((job * 16 + k / v * v) * pitch + (row * 4 + sub) * v + k % v);
            if (row < m) reinterpret_cast<unsigned*>(acth)[index] = value;
        } else if (!(d & 1)) {
            unsigned* p = reinterpret_cast<unsigned*>(acth + (job * (Layout ? 8 : MAXM) + tok) * GRP + xh_pos(d));
            if (tok < m) p[0] = __byte_perm(word, b, 0x5410);
            if (tok + 1 < m) p[GRP / 2] = __byte_perm(word, b, 0x7632);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = (lane % 4) * 2 + i;
        if (row >= m) continue;
        const float v = (a[i] / (1.f + __expf(-a[i]))) * a[i + 2];
        if (tmp) tmp[row * INTER + job * GRP + d] = v;
        else store_xh(acth + (job * MAXM + row) * GRP, d, v * jw[job * MAXM + row]);
    }
}

static __global__ void __launch_bounds__(128) sm86_shared(const int* __restrict__ gmap, const __half* __restrict__ x, int m) { QE_IDLE_PROBE_SITE;
    MoeJob jb{};
    sh8_fix(jb, gmap, blockIdx.y);
    float a[4] = {};
    gate_up<true, true>(a, job_untag(jb.gq), jb.gs, x, blockIdx.x, m);
    finish_gu(a, blockIdx.y, shared_gate, nullptr, nullptr, m);
}

template<bool Early, bool Stream, int Min, int Pf, bool Pair, int Layout = 0>
static __global__ void __launch_bounds__(128, Min) sm86_gate(const MoeJob* __restrict__ jobs,
        const int* __restrict__ njobs, const float* __restrict__ jw, const __half* __restrict__ x,
        __half* __restrict__ acth, int m) { QE_IDLE_PROBE_SITE;
    const int n = *njobs;
    const int j = blockIdx.y;
    if (j >= n) return;
    const int job = j < NGRP ? n - NGRP + j : j - NGRP;
    float a[4] = {};
    if (j < NGRP) {
        if constexpr (Early) {
            const int row = threadIdx.x / 8, d = blockIdx.x * 8 + threadIdx.x % 8;
            if (row < m) {
                const float v = shared_gate[row * INTER + j * GRP + d];
                store_xh(acth + (job * MAXM + row) * GRP, d, v * jw[job * MAXM + row]);
            }
            return;
        } else {
            const MoeJob jb = jobs[job];
            gate_up<true, Stream>(a, job_untag(jb.gq), jb.gs, x, blockIdx.x, m);
        }
    } else {
        const MoeJob jb = jobs[job];
        gate_up<false, Stream>(a, jb.gq, jb.gs, x, blockIdx.x, m);
    }
    if constexpr (Pf) {
        const int idx = (j - n + 16) * 16 + blockIdx.x;
        const int lane = threadIdx.x % 32;
        if ((Pf & 1) && idx >= 0 && idx < n && threadIdx.x < 32) {
            const char* p = reinterpret_cast<const char*>(jobs[idx].ds);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + lane * 128));
        }
        if ((Pf & 2) && idx >= 0 && threadIdx.x >= 32 && threadIdx.x < 64) {
            const int first = (idx / 32) * n / 8;
            const char* p = reinterpret_cast<const char*>(jobs[first].dq);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + ((idx % 32) * 32 + lane) * 128));
        }
    }
    finish_gu<Pair, Layout>(a, job, nullptr, jw, acth, m);
}

struct GuPtrs { const char* base[NGRP]; };

template<int Sel>
static __device__ __forceinline__ unsigned sh8_pair(unsigned w) {
    unsigned v = __byte_perm(w, 0x54545454u, Sel);
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(72.f));
    return *reinterpret_cast<unsigned*>(&h);
}

template<int Split, bool Fast, bool Direct, bool Stream>
static __global__ void __launch_bounds__(128 * Split) sm86_sh8(GuPtrs groups,
        const __half* __restrict__ x, int m) { QE_IDLE_PROBE_SITE;
    const int lane = threadIdx.x % 32, g = lane / 4;
    const int warp = threadIdx.x / 32, wi = warp & 3, z = warp / 4;
    const char* base = groups.base[blockIdx.y];
    const auto* q = reinterpret_cast<const uint4*>(base);
    const auto* s = reinterpret_cast<const bf16*>(base + SH8_GQ);
    float a[4] = {};
    if constexpr (Direct) {
        gate_up<true, Stream>(a, q, reinterpret_cast<const __half*>(s), x, blockIdx.x, m);
    } else {
        const int first = blockIdx.x * 16 + wi * 4;
        const uint4* w = q + first * 128 + lane;
        const uint4* b = reinterpret_cast<const uint4*>(x + (g < m ? g : 0) * H + (lane & 3) * 16 + wi * 512);
        uint4 weights[16 / Split], inputs[16 / Split];
        float scale[4][2];
#pragma unroll
        for (int i = 0; i < 16 / Split; ++i) {
            const int k = (i / 2 * Split + z) * 2 + i % 2;
            if constexpr (Stream) {
                uint4& r = weights[i];
                asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(w + k * 32));
            } else weights[i] = __ldg(w + k * 32);
            inputs[i] = __ldg(b + (k / 2) * 8 + k % 2);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                scale[i][j] = __bfloat162float(s[(first + i) * 16 + g + j * 8]) * (kXhScale * 16.f);
        __shared__ uint2 carry[Split == 1 ? 1 : 4 * 8 * 32];
#pragma unroll
        for (int c = 0; c < 8 / Split; ++c) {
            unsigned h[2] = {};
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint4 r = weights[c * 2 + f / 2], v = inputs[c * 2 + f / 2];
                const unsigned lo = f & 1 ? r.z : r.x, hi = f & 1 ? r.w : r.y;
                unsigned u[4];
                if constexpr (Fast) {
                    const unsigned p = lo ^ 0x80808080u, qh = hi ^ 0x80808080u;
                    u[0] = sh8_pair<0x4140>(p); u[1] = sh8_pair<0x4342>(p);
                    u[2] = sh8_pair<0x4140>(qh); u[3] = sh8_pair<0x4342>(qh);
                } else xh_dequant_w8(lo, hi, u);
                xh_mma(h, u, f & 1 ? v.z : v.x, f & 1 ? v.w : v.y);
            }
            if constexpr (Split == 1) xh_flush(a, h, scale[c / 2][0], scale[c / 2][1]);
            else carry[(wi * 8 + c * Split + z) * 32 + lane] = make_uint2(h[0], h[1]);
        }
        if constexpr (Split > 1) {
            __syncthreads();
            if (z) return;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint2 v = carry[(wi * 8 + c) * 32 + lane];
                unsigned h[2] = {v.x, v.y};
                xh_flush(a, h, scale[c / 2][0], scale[c / 2][1]);
            }
        }
    }
    finish_gu(a, blockIdx.y, shared_gate, nullptr, nullptr, m);
}

void sm86_shared_gate(int mode, char* const* groups, const int* map, const __half* x, int m, cudaStream_t st) {
    const GuPtrs p{{groups[0], groups[1], groups[2], groups[3]}};
    auto run = [&]<int Split, bool Fast = true, bool Direct = false, bool Stream = false>() {
        sm86_sh8<Split, Fast, Direct, Stream><<<dim3(16, NGRP), 128 * Split, 0, st>>>(p, x, m);
    };
    if (mode == 1) return run.template operator()<1, false, true, true>();
    if (mode == 2) return run.template operator()<1, false, true>();
    if (mode == 3) return run.template operator()<1>();
    if (mode == 4) return run.template operator()<1, true, false, true>();
    if (mode == 5) return run.template operator()<2, false>();
    if (mode == 6) return run.template operator()<2>();
    if (mode == 7) return run.template operator()<2, true, false, true>();
    if (mode == 8) return run.template operator()<4>();
    if (mode == 9) return run.template operator()<4, true, false, true>();
    sm86_shared<<<dim3(16, NGRP), 128, 0, st>>>(map, x, m);
}

template<bool One, int Order, int Min, bool Stream, bool Pair, int Copies = 0, bool Linear = false>
static __global__ void __launch_bounds__(128, Min) sm86_gate_groups(const MoeJob* __restrict__ jobs,
        const int* __restrict__ njobs, const float* __restrict__ jw, const __half* __restrict__ x,
        __half* __restrict__ acth, int m) { QE_IDLE_PROBE_SITE;
    constexpr int Fixed = TOPK * NGRP;
    const int groups = One ? Fixed : *njobs - NGRP;
    const int block = blockIdx.x;
    const int rows = One ? 1 : m;
    const int shared = rows * NGRP;
    const int r = block - (Order == 1 ? shared : 0);
    if ((Order == 1 ? block < shared : block >= gridDim.x - shared)) {
        const int idx = Order == 1 ? block : block - (int(gridDim.x) - shared);
        const int t = idx / NGRP, j = idx % NGRP, d = threadIdx.x;
        const int dst = (groups + j) * MAXM + t;
        const float v = shared_gate[t * INTER + j * GRP + d];
        store_xh(acth + dst * GRP, d, v * jw[dst]);
        return;
    }
    const int j = Order == 2 ? (r % Fixed) : Order == 3 ? (r & 3) + (r / 64) * 4 : r / 16;
    const int tile = Order == 2 ? (r / Fixed) : Order == 3 ? ((r / 4) & 15) : r % 16;
    if (!One && j >= groups) return;
    const uint4* q = jobs[j].gq;
    float a[4] = {};
    gate_up<false, Stream, Copies, Linear>(a, q, reinterpret_cast<const __half*>(q + GG_Q / 16), x, tile, rows);
    finish_gu<Pair>(a, j, nullptr, jw, acth, rows, tile);
}

void sm86_gate_up(int layout, int mode, int maxj, const MoeJob* jobs, const int* nj, const float* jw,
                  const __half* x, __half* acth, int m, cudaStream_t st) {
    auto run = [&]<bool Early, bool Stream, int Min, int Pf = 0, bool Pair = false, int L = 0>() {
        sm86_gate<Early, Stream, Min, Pf, Pair, L><<<dim3(16, maxj), 128, 0, st>>>(jobs, nj, jw, x, acth, m);
    };
    auto packed = [&]<int L>() {
        if (mode == 3 || mode == 11) run.template operator()<true, false, 8, 0, true, L>();
        else run.template operator()<true, true, 8, 0, true, L>();
    };
    if (mode >= 13) {
        auto launch = [&]<int Order, int Min, bool Stream, bool Pair>() {
            if (m == 1) {
                sm86_gate_groups<true, Order, Min, Stream, Pair><<<TOPK * NGRP * 16 + NGRP, 128, 0, st>>>(jobs, nj, jw, x, acth, m);
            } else {
                sm86_gate_groups<false, Order == 2 ? 3 : Order, Min, Stream, Pair>
                    <<<(maxj - NGRP) * 16 + NGRP * m, 128, 0, st>>>(jobs, nj, jw, x, acth, m);
            }
        };
        if (mode == 13) launch.template operator()<0, 8, false, false>();
        else if (mode == 14) launch.template operator()<1, 8, false, false>();
        else if (mode == 15) launch.template operator()<2, 8, false, false>();
        else if (mode == 16) launch.template operator()<3, 8, false, false>();
        else if (mode == 17) launch.template operator()<0, 6, true, false>();
        else if (mode == 18) launch.template operator()<1, 8, true, true>();
        else if (mode == 19) launch.template operator()<0, 8, false, true>();
        else if (mode == 20) launch.template operator()<3, 6, true, true>();
        else std::abort();
    }
    else if (layout == 1) packed.template operator()<1>();
    else if (layout == 2) packed.template operator()<2>();
    else if (layout == 3) packed.template operator()<3>();
    else if (layout == 4) packed.template operator()<4>();
    else if (layout == 5) packed.template operator()<5>();
    else if (mode == 1) run.template operator()<false, false, 5>();
    else if (mode == 2) run.template operator()<false, true, 6>();
    else if (mode == 3) run.template operator()<true, false, 8>();
    else if (mode == 4) run.template operator()<true, true, 8>();
    else if (mode == 5) run.template operator()<true, false, 6>();
    else if (mode == 6) run.template operator()<true, true, 6>();
    else if (mode == 7) run.template operator()<true, true, 8, 1>();
    else if (mode == 8) run.template operator()<true, true, 8, 2>();
    else if (mode == 9) run.template operator()<true, true, 8, 3>();
    else if (mode == 10) run.template operator()<true, true, 8, 0, true>();
    else if (mode == 11) run.template operator()<true, false, 8, 0, true>();
    else if (mode == 12) run.template operator()<true, true, 8, 1, true>();
    else std::abort();
}

}
