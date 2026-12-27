#define QE_FLASH_DEV_TU
#include "flash/flash.h"
#include "idle_probe.cuh"
#include "kernels/gemv.cuh"
#include <cuda_fp16.h>

namespace flash {

static __device__ uint4 packed_x[4096];

__half* sm86_packed_addr() {
    void* p = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&p, packed_x));
    return static_cast<__half*>(p);
}

static __device__ __forceinline__ unsigned xpair(const bf16* x) {
    float2 v = __bfloat1622float2(*reinterpret_cast<const bf162*>(x));
    __half2 f = __floats2half2_rn(v.x, v.y);
    return *reinterpret_cast<const unsigned*>(&f);
}

static __global__ void pack_x(const bf16* __restrict__ x, int ld, int m) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int t = i % 4, row = (i / 4) % 8, k = (i / 32) * 32;
    uint4 b = {};
    if (row < m) {
        const bf16* xr = x + row * ld + k + 2 * t;
        b = make_uint4(xpair(xr), xpair(xr + 8), xpair(xr + 16), xpair(xr + 24));
    }
    packed_x[i] = b;
}

template<int Sel>
static __device__ __forceinline__ unsigned pair_w(unsigned w) {
    unsigned v = __byte_perm(w, 0x64646464u, Sel);
    __half2 f = __hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const unsigned*>(&f);
}

static __device__ __forceinline__ void multiply(float c[4], unsigned lo, unsigned hi, unsigned b0, unsigned b1) {
    lo ^= 0x80808080u;
    hi ^= 0x80808080u;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(pair_w<0x4140>(lo)), "r"(pair_w<0x4342>(lo)),
          "r"(pair_w<0x4140>(hi)), "r"(pair_w<0x4342>(hi)), "r"(b0), "r"(b1));
}

#include "route_regs.cuh"
#include "../projection/dense_split.cuh"
#include "../state/residual.cuh"
#include "../projection/dense_tail.cuh"

template<int K, int NW, int Depth, bool Packed, int MinBlocks, int One = 0>
static __global__ void __launch_bounds__(32 * NW, MinBlocks) sm86_dense(
        const uint4* __restrict__ q, const bf16* __restrict__ s, const bf16* __restrict__ x,
        int ld, float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int g = lane / 4, t = lane % 4;
    constexpr int groups = K / 128;
    const int first = warp * groups / NW, end = (warp + 1) * groups / NW;
    const uint4* qp = q + r * (K / 32) * 32 + lane;
    const bf16* sp = s + r * groups * 16 + g;
    const bf16* xp = x + (g < m ? g : 0) * ld + t * 2;
    float acc[4] = {};
#pragma unroll 1
    for (int j = first; j < end; j += Depth) {
        uint4 weights[Depth][4];
        float sc[Depth][2];
#pragma unroll
        for (int d = 0; d < Depth; ++d) {
            if (j + d >= end) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                auto& w = weights[d][i];
                asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                    : "l"(qp + ((j + d) * 4 + i) * 32));
            }
            sc[d][0] = __bfloat162float(sp[(j + d) * 16]);
            sc[d][1] = __bfloat162float(sp[(j + d) * 16 + 8]);
        }
#pragma unroll
        for (int d = 0; d < Depth; ++d) {
            if (j + d >= end) break;
            float c[4] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 w = weights[d][i];
                const int ch = (j + d) * 4 + i;
                uint4 b;
                if constexpr (Packed) {
                    // For one token only the first four B lanes feed an observable column.
                    b = __ldg(packed_x + ch * 32 + ((One & 1) ? t : lane));
                } else {
                    const bf16* xr = xp + ch * 32;
                    b = g < m ? make_uint4(xpair(xr), xpair(xr + 8), xpair(xr + 16), xpair(xr + 24)) : uint4{};
                }
                multiply(c, w.x, w.y, b.x, b.y);
                multiply(c, w.z, w.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 4; i += (One & 2) ? 2 : 1) acc[i] = __fmaf_rn(c[i], sc[d][i / 2], acc[i]);
        }
    }
    if constexpr (One & 2) {
        __shared__ float2 parts[NW][8];
        if (!t) parts[warp][g] = make_float2(acc[0],acc[2]);
        __syncthreads();
        if (warp || t) return;
#pragma unroll
        for (int j = 1; j < NW; ++j) {
            acc[0] += parts[j][g].x;
            acc[2] += parts[j][g].y;
        }
        y[r*16 + g] = acc[0];
        y[r*16 + g + 8] = acc[2];
    } else {
        __shared__ float red[NW][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int j = 1; j < NW; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] += red[j][lane][i];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + i % 2;
            if (row < m) y[row * ldy + r * 16 + g + i / 2 * 8] = acc[i];
        }
    }
}

static int sm86_single_style(int m) {
    static const int mask = env_int("FLASH_SM86_W8", 0);
    return m == 1 ? mask : 0;
}

void sm86_qkv_span(const W8& w, const bf16* x, float* y, int m, int pieces, cudaStream_t st) {
    CHECK(w.n == 9216 && w.k == 2048 && pick_warps(576, 16, true, true) == 4, "sm86 QKV geometry");
    const int n = 576 / pieces;
    auto kernel = sm86_single_style(m) & 1 ? sm86_dense<2048,4,1,true,2,1> : sm86_dense<2048,4,1,true,2>;
    for (int first = 0; first < 576; first += n)
        kernel<<<n,128,0,st>>>(w.q + first * 2048, w.s + first * 256, x, 2048, y + first * 16, 9216, m);
}

void sm86_gdn_span(const W8& w, const bf16* x, float* y, int m, int first, int tiles, cudaStream_t st) {
    CHECK(w.n == 12288 && w.k == 2048 && pick_warps(768, 16, true, true) == 3, "sm86 GDN geometry");
    auto kernel = sm86_single_style(m) & 2 ? sm86_dense<2048,3,1,true,2,3> : sm86_dense<2048,3,1,true,2>;
    kernel<<<tiles,96,0,st>>>(w.q + first * 2048, w.s + first * 256, x, 2048, y + first * 16, 12288, m);
}

void sm86_w8(int mode, const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    const int tiles = w.n / 16, nw = pick_warps(tiles, w.k / 128, true, true);
    auto launch = [&]<int K, int NW>() {
        CHECK(nw == NW && w.k == K && m > 0 && m <= 8, "unsupported W8 geometry");
#ifdef SM86_ONE_W8
        if (mode >= 101) {
            CHECK(m == 1, "single-row trial");
            pack_x<<<K / 128, 128, 0, st>>>(x, ldx, m);
            auto single = [&]<int Style, int Depth>() {
                if constexpr (K == 4096)
                    sm86_dense_tail<3,true,(Depth == 2),false,0,Style><<<128,320,0,st>>>(w.q,w.s,y,m);
                else
                    sm86_dense<K,NW,Depth,true,2,Style><<<tiles,NW*32,0,st>>>(w.q,w.s,x,ldx,y,ldy,m);
            };
            if (mode == 101) single.template operator()<1,1>();
            if (mode == 102) single.template operator()<2,1>();
            if (mode == 103) single.template operator()<3,1>();
            if (mode == 104) single.template operator()<1,2>();
            if (mode == 105) single.template operator()<2,2>();
            if (mode == 106) single.template operator()<3,2>();
            return;
        }
#endif
        if constexpr (K == 4096) {
            if (mode == 22 && (sm86_single_style(m) & 4)) {
                sm86_dense_tail<3,true,false,false,0,3><<<128,320,0,st>>>(w.q,w.s,y,m);
                return;
            }
        }
        if (mode >= 3 && mode != 8 && mode < 18) pack_x<<<K / 128, 128, 0, st>>>(x, ldx, m);
        auto run = [&]<int D, bool Packed, int B>() {
            sm86_dense<K, NW, D, Packed, B><<<tiles, NW * 32, 0, st>>>(w.q, w.s, x, ldx, y, ldy, m);
        };
        switch (mode) {
            case 1: run.template operator()<2, false, 2>(); break;
            case 2: run.template operator()<3, false, 2>(); break;
            case 8:
            case 3: run.template operator()<1, true, 2>(); break;
            case 4: run.template operator()<2, true, 2>(); break;
            case 5: run.template operator()<3, true, 2>(); break;
            case 6: run.template operator()<2, true, 24 / NW>(); break;
            case 7: run.template operator()<4, true, 2>(); break;
            default: {
                const int choice = mode >= 18 ? mode - 9 : mode;
                if (choice >= 12) dense_tail(choice, w, y, m, st);
                else dense_split(choice, w, y, ldy, m, st);
            }
        }
    };
    if (tiles == 768) launch.template operator()<2048, 3>();
    else if (tiles == 576) launch.template operator()<2048, 4>();
    else if (tiles == 128) launch.template operator()<4096, 5>();
    else std::abort();
}
}
