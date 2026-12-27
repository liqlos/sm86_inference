#pragma once

namespace flash {

template<int N, int U, bool PrefetchScale, bool S8 = false>
static __device__ __forceinline__ void sm86_kft2_job(const PfJob& pj, const int* tl, const float* wl,
        const int8_t* xq, const float2* xqs, __half* tmp, int8_t (*xs)[64][128],
        float2 (*ss)[64][2], uint4* wg = nullptr) {
    constexpr bool wide = true;
    constexpr int W = wide ? 1 : 2, NW = S8 ? 4 : 2;
    constexpr bool async_w = false;
    constexpr int stages = async_w ? 3 : 4;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane / 4, t = lane & 3;
    const int r = tid / (wide ? 8 : 4), m = pj.n;
    const int8_t* xr = xq + tl[pj.off + min(m - 1, r)] * XQ_LD;
    const float2* sr = xqs + tl[pj.off + min(m - 1, tid)] * XQS_LD;
    const uint4* qp = job_untag(pj.w.gq) + warp * (W * NW * 512) + lane;
    const __half* sp = pj.w.gs + warp * (W * 256) + g;
    auto copy = [&](void* dst, const void* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
    };
    auto stage = [&](int k) {
        const int b = k % stages;
        if (r < N * 8) {
#pragma unroll
            for (int u = 0; u < (wide ? 1 : 2); ++u) {
                const int off = wide ? tid % 8 : t * 2 + u;
                copy(&xs[b][r][16 * (off ^ ((r & 1) * 4))], xr + k * 128 + off * 16);
            }
        }
        if (tid < N * 8) copy(&ss[b][tid][0], sr + k * 2);
        if constexpr (async_w) {
#pragma unroll
            for (int a = 0; a < W; ++a)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    copy(wg + b * 1024 + (a * 2 + j) * (wide ? 512 : 256) + tid, qp + a * 1024 + 64 * k + 32 * j);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[W][N][4] = {};
#pragma unroll
    for (int k = 0; k < stages - 1; ++k) stage(k);
    uint4 next[W][NW];
    constexpr bool look = !S8;
    if constexpr (look) {
#pragma unroll
        for (int a = 0; a < W; ++a)
#pragma unroll
            for (int j = 0; j < 2; ++j) next[a][j] = __ldg(qp + a * 1024 + 32 * j);
    }
    auto get_scale = [&](int k, int a, int i) {
        const __half value = sp[a * 256 + 16 * k + i * 8];
        return S8 ? __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(value))) : __half2float(value) * kNf4Pf;
    };
    float scale_next[W][2];
    if constexpr (PrefetchScale) {
#pragma unroll
        for (int a = 0; a < W; ++a)
#pragma unroll
            for (int i = 0; i < 2; ++i) scale_next[a][i] = get_scale(0, a, i);
    }
#pragma unroll 1
    for (int group = 0; group < 16 / U; ++group) {
#pragma unroll
      for (int sub = 0; sub < U; ++sub) {
        const int k = group * U + sub;
        const int b = k % stages;
        uint4 w[W][NW];
        float sc[W][2];
#pragma unroll
        for (int a = 0; a < W; ++a) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (PrefetchScale) {
                    sc[a][i] = scale_next[a][i];
                    if (k != 15) scale_next[a][i] = get_scale(k + 1, a, i);
                } else sc[a][i] = get_scale(k, a, i);
            }
            if constexpr (!async_w) {
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const uint4* ptr = qp + a * (NW * 512) + k * (NW * 32) + j * 32;
                    if constexpr (look) {
                        w[a][j] = next[a][j];
                        if (k != 15) next[a][j] = __ldg(ptr + 64);
                    } else w[a][j] = __ldg(ptr);
                }
            }
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(stages - 2) : "memory");
        __syncthreads();
        if (k + stages - 1 < 16) stage(k + stages - 1);
        else asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t A[W][2][4];
#pragma unroll
            for (int a = 0; a < W; ++a) {
                if constexpr (S8) {
                    q_dequant_w8(w[a][2 * j], A[a][0]);
                    q_dequant_w8(w[a][2 * j + 1], A[a][1]);
                } else {
                    const uint4 z = async_w ? wg[b * 1024 + (2 * a + j) * (wide ? 512 : 256) + tid] : w[a][j];
                    q_dequant_kf(z.x,z.y,A[a][0]);
                    q_dequant_kf(z.z,z.w,A[a][1]);
                }
            }
#pragma unroll
            for (int i = 0; i < N; ++i) {
                unsigned ci[W][4];
                const int col = 16 * ((j * 4 + t) ^ ((g & 1) << 2));
                const uint4 bx = *reinterpret_cast<const uint4*>(&xs[b][8 * i + g][col]);
                const float2 s0 = ss[b][8 * i + 2 * t][j], s1 = ss[b][8 * i + 2 * t + 1][j];
#pragma unroll
                for (int a = 0; a < W; ++a) q_mma_init(ci[a], A[a][0], bx.x,bx.y);
#pragma unroll
                for (int a = 0; a < W; ++a) q_mma(ci[a], A[a][1], bx.z,bx.w);
#pragma unroll
                for (int a = 0; a < W; ++a) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 v = e & 1 ? s1 : s0;
                        float z = __fmaf_rn(__uint_as_float(ci[a][e]), v.x, v.y);
                        acc[a][i][e] = __fmaf_rn(z,sc[a][e >> 1],acc[a][i][e]);
                    }
                }
            }
        }
    }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r0 = 8 * i + t * 2 + e;
            if (r0 < m) {
                const float coeff = wl[pj.off + r0];
#pragma unroll
                for (int a = 0; a < W; ++a)
                    store_xh(tmp + r0 * GRP, (W * warp + a) * 8 + g,
                             silu(acc[a][i][e]) * acc[a][i][e + 2] * coeff);
            }
        }
    }
}

template<int U, bool PrefetchScale>
__global__ void __launch_bounds__(512, 1) sm86_kft2_kernel(
        const PfJob* __restrict__ jobs, const int* __restrict__ njobs, const int* __restrict__ tl,
        const float* __restrict__ wl, const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
        __half* __restrict__ act) {
    constexpr int xb = GQ_NST * GQ_TT * GQ_KS;
    constexpr int sb = GQ_NST * GQ_TT * (GQ_KS / 64) * sizeof(float2);
    extern __shared__ __align__(16) unsigned char mem[];
    auto* xs = reinterpret_cast<int8_t (*)[64][128]>(mem);
    auto* ss = reinterpret_cast<float2 (*)[64][2]>(mem + xb);
    auto* tmp = reinterpret_cast<__half*>(mem + xb + sb);
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < nj; jb += gridDim.x) {
        PfJob pj = jobs[nj - 1 - jb];
        __half* dst = act + (size_t)pj.aoff * GRP;
        pj.aoff = 0;
        if (job_s8<5>(pj.w.gq)) sm86_kft2_job<8, U, PrefetchScale, true>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 16) sm86_kft2_job<2, U, PrefetchScale, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 32) sm86_kft2_job<4, U, PrefetchScale, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 48) sm86_kft2_job<6, U, PrefetchScale, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else sm86_kft2_job<8, U, PrefetchScale, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        __syncthreads();
        const int i = threadIdx.x & 7;
        for (int r = threadIdx.x >> 3; r < pj.n; r += blockDim.x / 8) {
            const unsigned mask = 255u << (threadIdx.x & 24);
            const unsigned char* row = reinterpret_cast<const unsigned char*>(tmp + (size_t)r * GRP);
            const uint4* src = reinterpret_cast<const uint4*>(row + 32 * i);
            const uint4 p0 = src[0], p1 = src[1];
            const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            float v[16], mx = 0.f;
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

inline void sm86_prefill_kft2(int mode, int blocks, const PfJob* jobs, const int* count, const int* tl,
        const float* wl, const int8_t* xq, const float2* xqs, __half* act, cudaStream_t st) {
    constexpr size_t bytes = (size_t)GQ_NST * GQ_TT * (GQ_KS + (GQ_KS / 64) * sizeof(float2)) +
                             (size_t)GQ_TT * GRP * sizeof(__half);
    auto run = [&]<int U, bool PrefetchScale>() {
        static const bool configured = [] {
            CUDA_CHECK((cudaFuncSetAttribute(sm86_kft2_kernel<U, PrefetchScale>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)));
            return true;
        }();
        (void)configured;
        sm86_kft2_kernel<U, PrefetchScale><<<blocks, 512, bytes, st>>>(jobs, count, tl, wl, xq, xqs, act);
    };
    if (mode == 1) run.template operator()<2, false>();
    else if (mode == 2) run.template operator()<4, false>();
    else if (mode == 3) run.template operator()<4, true>();
}

}
