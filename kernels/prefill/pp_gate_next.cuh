#pragma once

namespace flash {

template<int N, bool S8>
static __device__ __forceinline__ void sm86_ng_job(const PfJob& pj, const int* tl, const float* wl,
        const int8_t* xq, const float2* xqs, __half* tmp, int8_t (*xs)[64][128], float2 (*ss)[64][2]) {
    constexpr int NW = S8 ? 4 : 2, stages = 4;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r = tid >> 3, m = pj.n;
    const int8_t* xr = xq + (size_t)tl[pj.off + min(m - 1, r)] * XQ_LD;
    const float2* sr = xqs + (size_t)tl[pj.off + min(m - 1, tid)] * XQS_LD;
    const uint4* qp = job_untag(pj.w.gq) + warp * (NW * 512) + lane;
    const __half* sp = pj.w.gs + warp * 256 + g;
    auto stage = [&](int k) {
        const int b = k % stages;
        if (r < N * 8) {
            const int off = tid & 7;
            const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][r][16 * (off ^ ((r & 1) << 2))]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(dst), "l"(xr + k * 128 + off * 16) : "memory");
        }
        if (tid < N * 8) {
            const unsigned dst = (unsigned)__cvta_generic_to_shared(&ss[b][tid][0]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(sr + k * 2) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[N][4] = {};
#pragma unroll
    for (int k = 0; k < stages - 1; ++k) stage(k);
    uint4 next[NW];
    if constexpr (!S8) {
#pragma unroll
        for (int j = 0; j < NW; ++j) next[j] = __ldg(qp + j * 32);
    }
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        const int b = k % stages;
        uint4 w[NW];
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            if constexpr (S8) w[j] = __ldg(qp + k * NW * 32 + j * 32);
            else {
                w[j] = next[j];
                if (k != 15) next[j] = __ldg(qp + (k + 1) * NW * 32 + j * 32);
            }
        }
        float s0, s8;
        if constexpr (S8) {
            s0 = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sp[16 * k])));
            s8 = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sp[16 * k + 8])));
        } else {
            s0 = __half2float(sp[16 * k]) * kNf4Pf;
            s8 = __half2float(sp[16 * k + 8]) * kNf4Pf;
        }
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        if (k + 3 < 16) stage(k + 3);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        uint32_t a[2][2][4];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if constexpr (S8) {
                q_dequant_w8(w[2 * c], a[c][0]);
                q_dequant_w8(w[2 * c + 1], a[c][1]);
            } else {
                q_dequant_kf(w[c].x, w[c].y, a[c][0]);
                q_dequant_kf(w[c].z, w[c].w, a[c][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float4 x0 = *reinterpret_cast<const float4*>(&ss[b][8 * i + 2 * t][0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&ss[b][8 * i + 2 * t + 1][0]);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int pc = (c * 4 + t) ^ ((g & 1) << 2);
                const uint4 v = *reinterpret_cast<const uint4*>(&xs[b][8 * i + g][pc * 16]);
                uint32_t ci[4];
                q_mma_init(ci, a[c][0], v.x, v.y);
                q_mma(ci, a[c][1], v.z, v.w);
                const float2 y0 = c ? make_float2(x0.z, x0.w) : make_float2(x0.x, x0.y);
                const float2 y1 = c ? make_float2(x1.z, x1.w) : make_float2(x1.x, x1.y);
                const float f0 = __fmaf_rn(__uint_as_float(ci[0]), y0.x, y0.y);
                const float f1 = __fmaf_rn(__uint_as_float(ci[1]), y1.x, y1.y);
                const float f2 = __fmaf_rn(__uint_as_float(ci[2]), y0.x, y0.y);
                const float f3 = __fmaf_rn(__uint_as_float(ci[3]), y1.x, y1.y);
                acc[i][0] = __fmaf_rn(f0, s0, acc[i][0]);
                acc[i][1] = __fmaf_rn(f1, s0, acc[i][1]);
                acc[i][2] = __fmaf_rn(f2, s8, acc[i][2]);
                acc[i][3] = __fmaf_rn(f3, s8, acc[i][3]);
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
            if (r0 < m)
                store_xh(tmp + (size_t)r0 * GRP, warp * 8 + g,
                         silu(acc[i][e]) * acc[i][e + 2] * wl[pj.off + r0]);
        }
    }
}

__global__ void __launch_bounds__(512, 1) sm86_prefill_gate_next_kernel(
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
        if (job_s8<5>(pj.w.gq)) sm86_ng_job<8, true>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 16) sm86_ng_job<2, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 32) sm86_ng_job<4, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else if (pj.n <= 48) sm86_ng_job<6, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
        else sm86_ng_job<8, false>(pj,tl,wl,xq,xqs,tmp,xs,ss);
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

inline void sm86_prefill_gate_next(int mode, int blocks, const PfJob* jobs, const int* count, const int* tl,
        const float* wl, const int8_t* xq, const float2* xqs, __half* act, cudaStream_t st) {
    constexpr size_t bytes = (size_t)GQ_NST * GQ_TT * (GQ_KS + (GQ_KS / 64) * sizeof(float2)) +
                             (size_t)GQ_TT * GRP * sizeof(__half);
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(sm86_prefill_gate_next_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        return true;
    }();
    (void)configured;
    if (mode) sm86_prefill_gate_next_kernel<<<blocks, 512, bytes, st>>>(jobs, count, tl, wl, xq, xqs, act);
}

}
