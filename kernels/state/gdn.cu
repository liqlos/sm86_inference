#define QE_FLASH_DEV_TU
#include "idle_probe.cuh"
#include "flash/flash.h"
#include <cuda_fp16.h>

namespace flash {

static constexpr int pitch = 258;

struct GdnKey {
    float v[8];
};

template<int Rows, bool Stage, bool Stream, bool Flip = false>
static __global__ void __launch_bounds__(128) sm86_gdn_cols(const float* __restrict__ cv, const float* __restrict__ qk,
        const float* __restrict__ gb, float* const* __restrict__ states, float* const* __restrict__ pending,
        const int* __restrict__ slots, const int* __restrict__ counts, const unsigned* __restrict__ steps, float* __restrict__ out) {
    QE_IDLE_PROBE_SITE;
    const int hv = Flip ? blockIdx.y : blockIdx.x, cg = Flip ? blockIdx.x : blockIdx.y, r = blockIdx.z;
    const int slot = slots[r], n = counts[r], t = threadIdx.x;
    const int k = t & 15, kb = k * 8, h = t >> 4;
    const int start = cg * 8 * Rows + h;
    const unsigned pi = steps[slot] & 1u;
    float* ptr = pending[slot] + hv * pitch;
    const float* prev = ptr + (1 - pi) * MAXP * 32 * pitch;
    float* next = ptr + pi * MAXP * 32 * pitch;
    const float* q = qk + r * 4096 + hv / 2 * 128;
    const float* key = q + 2048;
    const float decay = gb[r * 64 + hv], beta = gb[r * 64 + 32 + hv];
    uint4* state = reinterpret_cast<uint4*>(states[slot]) + (hv * 128 + start) * 16 + k;
    const int idx = hv * 128 + start;
    float v[Rows], s[Rows][8];
    uint4 raw[Rows];
#pragma unroll
    for (int c = 0; c < Rows; ++c) {
        const uint4* a = state + c * 128;
        if constexpr (Stream) {
            asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(raw[c].x),"=r"(raw[c].y),"=r"(raw[c].z),"=r"(raw[c].w) : "l"(a));
        } else raw[c] = *a;
        v[c] = cv[r * 8192 + 4096 + idx + 8 * c];
    }
    __shared__ __align__(16) float sh[Stage ? 3 : 1][Stage ? 16 : 1][Stage ? 12 : 1];
    if constexpr (Stage) {
        const int i = t >> 3, j = t & 7;
        sh[0][i][j] = q[t];
        sh[1][i][j] = key[t];
        if (n == 1) sh[2][i][j] = prev[t];
    }
    if (!cg) {
        next[t] = key[t];
        if (!t) *reinterpret_cast<float2*>(next + 256) = make_float2(beta, decay);
    }
    if (!k) {
#pragma unroll
        for (int c = 0; c < Rows; ++c) next[128 + start + c * 8] = v[c];
    }
    if constexpr (Stage) __syncthreads();
    auto key_load = [&](int which, const float* src) {
        GdnKey y;
        const auto* a = reinterpret_cast<const float4*>(Stage ? &sh[which][k][0] : src + kb);
        const float4 x0 = a[0], x1 = a[1];
        y = {{x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w}};
        return y;
    };
    const GdnKey xq = key_load(0,q), xk = key_load(1,key);
#pragma unroll
    for (int c = 0; c < Rows; ++c) {
        const auto* z = reinterpret_cast<const __half2*>(&raw[c]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 x = __half22float2(z[j]);
            s[c][2*j] = x.x; s[c][2*j+1] = x.y;
        }
    }
    auto update = [&](const GdnKey& pk, const float* values, float a, float b) {
        float m[Rows] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int c = 0; c < Rows; ++c) {
                s[c][i] *= a;
                m[c] = __fmaf_rn(s[c][i],pk.v[i],m[c]);
            }
#pragma unroll
        for (int j = 8; j; j >>= 1)
#pragma unroll
            for (int c = 0; c < Rows; ++c) m[c] += __shfl_xor_sync(0xffffffffu,m[c],j);
#pragma unroll
        for (int c = 0; c < Rows; ++c) {
            const float delta = (values[c] - m[c]) * b;
#pragma unroll
            for (int i = 0; i < 8; ++i) s[c][i] = __fmaf_rn(pk.v[i],delta,s[c][i]);
        }
    };
    auto commit = [&](int j, bool from_shared) {
        const float* a = prev + j * 32 * pitch;
        const float2 g = *reinterpret_cast<const float2*>(a + 256);
        float old[Rows];
#pragma unroll
        for (int c = 0; c < Rows; ++c) old[c] = a[128 + start + c * 8];
        GdnKey pk;
        if (Stage && from_shared) pk = key_load(2,a);
        else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = reinterpret_cast<const float2*>(a + kb)[i];
                pk.v[i*2] = f.x;
                pk.v[i*2+1] = f.y;
            }
        }
        update(pk,old,g.y,g.x);
    };
    if (n == 1) commit(0,true);
    else for (int j = 0; j < n; ++j) commit(j,false);
#pragma unroll
    for (int c = 0; c < Rows; ++c) {
        uint4 u;
        auto* z = reinterpret_cast<__half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            z[i] = __floats2half2_rn(s16_sat(s[c][i*2]),s16_sat(s[c][i*2+1]));
        if constexpr (Stream)
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::
                         "l"(state + c * 128),"r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w) : "memory");
        else state[c * 128] = u;
    }
    update(xk,v,decay,beta);
    float result[Rows] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int c = 0; c < Rows; ++c)
            result[c] = __fmaf_rn(s[c][i],xq.v[i],result[c]);
#pragma unroll
    for (int j = 8; j; j >>= 1)
#pragma unroll
        for (int c = 0; c < Rows; ++c)
            result[c] += __shfl_xor_sync(0xffffffffu,result[c],j);
    if (!k) {
#pragma unroll
        for (int c = 0; c < Rows; ++c) out[r * 4096 + idx + 8 * c] = result[c];
    }
}

void sm86_gdn(int mode, int m, const float* cv, const float* qk, const float* gb, float* const* states,
              float* const* pending, const int* slots, const int* counts, const unsigned* steps,
              float* out, cudaStream_t st) {
    auto run = [&]<int R, bool Stage, bool Stream, bool Flip = false>() {
        dim3 blocks = Flip ? dim3(16/R,32,m) : dim3(32,16/R,m);
        sm86_gdn_cols<R,Stage,Stream,Flip><<<blocks,128,0,st>>>(cv,qk,gb,states,pending,slots,counts,steps,out);
    };
    switch (mode) {
        case 12: return run.template operator()<1,false,false>();
        case 13: return run.template operator()<1,true,false>();
        case 14: return run.template operator()<1,false,true>();
        case 15: return run.template operator()<1,true,true>();
        case 16: return run.template operator()<2,false,false>();
        case 17: return run.template operator()<2,true,false>();
        case 18: return run.template operator()<2,false,true>();
        case 19: return run.template operator()<2,true,true>();
        case 20: return run.template operator()<2,false,false,true>();
        case 21: return run.template operator()<2,true,false,true>();
        case 22: return run.template operator()<4,true,false>();
        case 23: return run.template operator()<4,false,false>();
    }
}
}
