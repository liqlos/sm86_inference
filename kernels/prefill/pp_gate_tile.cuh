#pragma once

namespace flash {

template<int NTT, int WJ>
__device__ __forceinline__ void sm86_pg_tile(const PfJob& pj, int rh, const int* __restrict__ tl,
        const float* __restrict__ wl, const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
        __half* __restrict__ act, int8_t (*xs)[GQ_TT][GQ_KS], float2 (*ss)[GQ_TT][GQ_KS / 64]) {
    constexpr int NKS = H / 128, NW = WJ == 2 ? 4 : 2, NST = GQ_NST;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int tw = 8 * rh + warp, m = pj.n;
    const int sr = threadIdx.x >> 2, sh = threadIdx.x & 3;
    const int8_t* xr = xq + (size_t)tl[pj.off + (sr < m ? sr : m - 1)] * XQ_LD;
    const float2* sc = xqs + (size_t)tl[pj.off + ((int)threadIdx.x < m ? (int)threadIdx.x : m - 1)] * XQS_LD;
    auto stage = [&](int ks) {
        const int b = ks % NST;
        if (sr < 8 * NTT) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int p = 2 * sh + j, ps = p ^ ((sr & 1) << 2);
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][sr][ps * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(xr + ks * 128 + p * 16));
            }
        }
        if ((int)threadIdx.x < 8 * NTT) {
            const unsigned dst = (unsigned)__cvta_generic_to_shared(&ss[b][threadIdx.x][0]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(sc + 2 * ks));
        }
        asm volatile("cp.async.commit_group;");
    };
    const uint4* wp;
    if constexpr (WJ == 2) wp = job_untag(pj.w.gq) + (size_t)tw * (H / 32) * 32 + lane;
    else wp = pj.w.gq + (size_t)tw * (H >> 6) * 32 + lane;
    const __half* sp = pj.w.gs + (size_t)tw * (H >> 7) * 16;
    float acc[NTT][4];
#pragma unroll
    for (int j = 0; j < NTT; ++j)
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int s = 0; s < NST - 1; ++s) stage(s);
    uint4 next[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) next[i] = __ldg(wp + i * 32);
    for (int ks = 0; ks < NKS; ++ks) {
        uint4 w[NW];
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            w[i] = next[i];
            if (ks + 1 < NKS) next[i] = __ldg(wp + (size_t)(NW * (ks + 1) + i) * 32);
        }
        float s0, s8;
        if constexpr (WJ == 2) {
            s0 = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sp[ks * 16 + g])));
            s8 = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sp[ks * 16 + g + 8])));
        } else {
            s0 = __half2float(sp[ks * 16 + g]) * kNf4Pf;
            s8 = __half2float(sp[ks * 16 + g + 8]) * kNf4Pf;
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(NST - 2));
        __syncthreads();
        if (ks + NST - 1 < NKS) stage(ks + NST - 1);
        else asm volatile("cp.async.commit_group;");
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t a0[4], a1[4];
            if constexpr (WJ == 2) {
                q_dequant_w8(w[2 * c], a0);
                q_dequant_w8(w[2 * c + 1], a1);
            } else {
                q_dequant_kf(w[c].x, w[c].y, a0);
                q_dequant_kf(w[c].z, w[c].w, a1);
            }
#pragma unroll
            for (int j = 0; j < NTT; ++j) {
                const int row = 8 * j + g, pc = (c * 4 + t4) ^ ((row & 1) << 2);
                const uint4 b = *reinterpret_cast<const uint4*>(&xs[ks % NST][row][pc * 16]);
                uint32_t ci[4];
                q_mma_init(ci, a0, b.x, b.y);
                q_mma(ci, a1, b.z, b.w);
                const float2 x0 = ss[ks % NST][8 * j + 2 * t4][c];
                const float2 x1 = ss[ks % NST][8 * j + 2 * t4 + 1][c];
                const float f0 = __fmaf_rn(__uint_as_float(ci[0]), x0.x, x0.y);
                const float f1 = __fmaf_rn(__uint_as_float(ci[1]), x1.x, x1.y);
                const float f2 = __fmaf_rn(__uint_as_float(ci[2]), x0.x, x0.y);
                const float f3 = __fmaf_rn(__uint_as_float(ci[3]), x1.x, x1.y);
                acc[j][0] = __fmaf_rn(f0, s0, acc[j][0]);
                acc[j][1] = __fmaf_rn(f1, s0, acc[j][1]);
                acc[j][2] = __fmaf_rn(f2, s8, acc[j][2]);
                acc[j][3] = __fmaf_rn(f3, s8, acc[j][3]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const int col = tw * 8 + g;
#pragma unroll
    for (int j = 0; j < NTT; ++j) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) store_xh(act + (size_t)(pj.aoff + n0) * GRP, col, silu(acc[j][0]) * acc[j][2] * wl[pj.off + n0]);
        if (n1 < m) store_xh(act + (size_t)(pj.aoff + n1) * GRP, col, silu(acc[j][1]) * acc[j][3] * wl[pj.off + n1]);
    }
}

template<int WJ>
__device__ __forceinline__ void sm86_pg_dispatch(const PfJob& pj, int rh, const int* tl, const float* wl,
        const int8_t* xq, const float2* xqs, __half* act, int8_t (*xs)[GQ_TT][GQ_KS],
        float2 (*ss)[GQ_TT][GQ_KS / 64]) {
    if (pj.n <= 8) sm86_pg_tile<1, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
    else if (pj.n <= 16) sm86_pg_tile<2, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
    else if (pj.n <= 32) sm86_pg_tile<4, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
    else sm86_pg_tile<8, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
}

__global__ void __launch_bounds__(256, 1) sm86_prefill_gate_tile_kernel(
        const PfJob* __restrict__ jobs, const int* __restrict__ njobs, const int* __restrict__ tl,
        const float* __restrict__ wl, const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
        __half* __restrict__ act) {
    __shared__ __align__(16) int8_t xs[GQ_NST][GQ_TT][GQ_KS];
    __shared__ __align__(16) float2 ss[GQ_NST][GQ_TT][GQ_KS / 64];
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < 2 * nj; jb += gridDim.x) {
        const int job = nj - 1 - jb / 2, rh = jb & 1;
        const PfJob pj = jobs[job];
        if (job_s8<5>(pj.w.gq)) sm86_pg_dispatch<2>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
        else sm86_pg_dispatch<3>(pj, rh, tl, wl, xq, xqs, act, xs, ss);
    }
}

inline void sm86_prefill_gate_tile(int mode, int blocks, const PfJob* jobs, const int* count, const int* tl,
        const float* wl, const int8_t* xq, const float2* xqs, __half* act, cudaStream_t st) {
    if (mode) sm86_prefill_gate_tile_kernel<<<blocks, 256, 0, st>>>(jobs, count, tl, wl, xq, xqs, act);
}

}
