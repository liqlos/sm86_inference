#pragma once

namespace flash {

#include "pp_gate_stream.cuh"
#include "pp_gate_exact.cuh"

template<bool SharedTile, int Mode = 0, int Split = 0, bool Fine = false>
__global__ void __launch_bounds__(Mode >= 7 ? 512 : 256, 1) sm86_prefill_gu(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
        const int* __restrict__ tl, const float* __restrict__ wl, const int8_t* __restrict__ xq,
        const float2* __restrict__ xqs, __half* __restrict__ act) {
    constexpr int xb = GQ_NST * GQ_TT * GQ_KS;
    constexpr int sb = GQ_NST * GQ_TT * (GQ_KS / 64) * sizeof(float2);
    extern __shared__ __align__(16) unsigned char mem[];
    auto* xs = reinterpret_cast<int8_t (*)[GQ_TT][GQ_KS]>(mem);
    auto* ss = reinterpret_cast<float2 (*)[GQ_TT][GQ_KS / 64]>(mem + xb);
    auto* tile = reinterpret_cast<__half*>(mem + xb + sb);
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < nj; jb += gridDim.x) {
        const int job = nj - 1 - jb;
        PfJob pj = jobs[job];
        if constexpr (Split < 0) {
            if (pj.n > -Split || job_s8<5>(pj.w.gq)) continue;
        } else if constexpr (Split > 0) {
            if (pj.n <= Split && !job_s8<5>(pj.w.gq)) continue;
        }
        const int off = pj.aoff;
        pj.aoff = 0;
        __half* dst = act + (size_t)off * GRP;
        __half* tmp = SharedTile ? tile : dst;
        if constexpr (Mode >= 4) {
            if (Split >= 0 && job_s8<5>(pj.w.gq)) {
                if constexpr (Mode >= 7)
                    sm86_stream_job<8,Mode == 33 ? 27 : Mode,true>(pj,tl,wl,xq,xqs,tmp,xs,ss,nullptr);
                else {
#pragma unroll 1
                    for (int h = 0; h < 2; ++h)
                        gu_q_job<64, 8, 1, false, true, 2>(pj, h, tl, wl, xq, xqs, tmp, xs, ss, 0);
                }
            } else {
                auto go = [&]<int N>() {
                    if constexpr (Mode == 33)
                        sm86_exact_job<N>(pj,tl,wl,xq,xqs,tmp,xs,ss,reinterpret_cast<float*>(tile + 8192));
                    else sm86_stream_job<N,Mode>(pj,tl,wl,xq,xqs,tmp,xs,ss,reinterpret_cast<uint4*>(tile));
                };
                constexpr int low = Split > 0 ? Split : 0;
                constexpr int high = Split < 0 ? -Split : 64;
                if (Fine && low < 8 && pj.n <= 8) go.template operator()<1>();
                else if (low < 16 && pj.n <= 16) go.template operator()<2>();
                else if (Fine && low < 24 && high >= 24 && pj.n <= 24) go.template operator()<3>();
                else if (low < 32 && high >= 32 && pj.n <= 32) go.template operator()<4>();
                else if (Fine && low < 40 && high >= 40 && pj.n <= 40) go.template operator()<5>();
                else if (low < 48 && high >= 48 && pj.n <= 48) go.template operator()<6>();
                else if (Fine && high >= 56 && pj.n <= 56) go.template operator()<7>();
                else if (high == 64) go.template operator()<8>();
            }
        } else {
            if (job_s8<5>(pj.w.gq))
                gu_q_any<64, 2, false, true, 2>(pj, 0, tl, wl, xq, xqs, tmp, xs, ss, 0);
            else
                gu_q_any<64, 2, false, true, 3>(pj, 0, tl, wl, xq, xqs, tmp, xs, ss, 0);
        }
        __syncthreads();
        const int i = threadIdx.x & 7;
        for (int r = threadIdx.x >> 3; r < pj.n; r += blockDim.x / 8) {
            const unsigned mask = 255u << (threadIdx.x & 24);
            const unsigned char* row = reinterpret_cast<const unsigned char*>(tmp + (size_t)r * GRP);
            const uint4* src = reinterpret_cast<const uint4*>(row + 32 * i);
            const uint4 p0 = src[0], p1 = src[1];
            const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            float v[16];
            float mx = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
                v[2 * e] = f.x; v[2 * e + 1] = f.y;
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, o));
            const float sc = q_scale(mx), inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
            uint32_t o4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q0 = __float2int_rn(v[4 * j] * inv), q1 = __float2int_rn(v[4 * j + 2] * inv);
                const int q2 = __float2int_rn(v[4 * j + 1] * inv), q3 = __float2int_rn(v[4 * j + 3] * inv);
                o4[j] = (uint32_t)(q0 & 255) | ((uint32_t)(q1 & 255) << 8) |
                        ((uint32_t)(q2 & 255) << 16) | ((uint32_t)(q3 & 255) << 24);
            }
            __syncwarp(mask);
            unsigned char* out = reinterpret_cast<unsigned char*>(dst + (size_t)r * GRP);
            *reinterpret_cast<uint4*>(out + 16 * i) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
            if (!i) {
                const float sx = sc * kXhScale;
                *reinterpret_cast<float2*>(out + GRP) = make_float2(sx, -kQMagic * sx);
            }
        }
        __syncthreads();
    }
}

inline void sm86_prefill_gate(int mode, int blocks, const PfJob* jobs, const int* count, const int* tl,
        const float* wl, const int8_t* xq, const float2* xqs, __half* act, cudaStream_t st) {
    constexpr size_t stages = (size_t)GQ_NST * GQ_TT * (GQ_KS + (GQ_KS / 64) * sizeof(float2));
    auto run = [&]<int Mode, int Split = 0, bool Fine = false>() {
        constexpr size_t bytes = stages + (Mode == 6 || Mode == 9 ? 49152 : Mode == 33 ? 32768 : Split < 0 ? -Split * 256 : 16384);
        static const bool configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(sm86_prefill_gu<true,Mode,Split,Fine>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return true;
        }();
        (void)configured;
        sm86_prefill_gu<true,Mode,Split,Fine><<<blocks, Mode >= 7 ? 512 : 256, bytes, st>>>(jobs, count, tl, wl, xq, xqs, act);
    };
    if (mode == 4) run.template operator()<4>();
    else if (mode == 5) run.template operator()<5>();
    else if (mode == 6) run.template operator()<6>();
    else if (mode == 7) run.template operator()<7>();
    else if (mode == 8) run.template operator()<8>();
    else if (mode == 9) run.template operator()<9>();
#ifdef SM86_KF_DIRECT
    else if (mode == 27) run.template operator()<31>();
    else if (mode == 34) run.template operator()<31,0,true>();
#else
    else if (mode == 27) run.template operator()<27>();
    else if (mode == 34) run.template operator()<27,0,true>();
#endif
#ifdef SM86_GATE_PROBE
    else if (mode == 39) run.template operator()<39,0,true>();
    else if (mode == 40) run.template operator()<40,0,true>();
    else if (mode == 41) run.template operator()<41,0,true>();
    else if (mode == 42) run.template operator()<42,0,true>();
    else if (mode == 43) run.template operator()<43,0,true>();
    else if (mode == 44) run.template operator()<44,0,true>();
    else if (mode == 45) run.template operator()<45,0,true>();
    else if (mode == 26) run.template operator()<26>();
    else if (mode == 28) run.template operator()<28>();
    else if (mode == 29) run.template operator()<29>();
    else if (mode == 30) run.template operator()<30>();
    else if (mode == 31) run.template operator()<31>();
    else if (mode == 32) run.template operator()<32>();
    else if (mode == 33) run.template operator()<33>();
    else if (mode == 35) {
        run.template operator()<27,16>();
        run.template operator()<27,-16>();
    } else if (mode == 36) {
        run.template operator()<27,32>();
        run.template operator()<27,-32>();
    } else if (mode == 37) {
        run.template operator()<27,32,true>();
        run.template operator()<27,-32,true>();
    } else if (mode == 38) {
        run.template operator()<27,16>();
        run.template operator()<27,-16,true>();
    }
#endif
    else if (mode == 1) {
        constexpr size_t bytes = stages + (size_t)GQ_TT * GRP * sizeof(__half);
        static const bool configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(sm86_prefill_gu<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return true;
        }();
        (void)configured;
        sm86_prefill_gu<true><<<blocks, 256, bytes, st>>>(jobs, count, tl, wl, xq, xqs, act);
    } else {
        sm86_prefill_gu<false><<<blocks, 256, stages, st>>>(jobs, count, tl, wl, xq, xqs, act);
    }
}

}
