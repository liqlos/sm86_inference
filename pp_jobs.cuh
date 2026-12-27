#pragma once

static __device__ int job_offsets[3 * NE];

// Launch build and scatter on the same stream. Slot placement inside an expert
// is unordered, as in k_jobs_pf. inv preserves the original (row, top-k) mapping.
__global__ void __launch_bounds__(NE) pp_jobs_build(int C, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                 ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                 const float* __restrict__ gw, const float* __restrict__ gsh,
                                                 PfJob* __restrict__ jobs, int* __restrict__ tl, float* __restrict__ wl,
                                                 int* __restrict__ njobs) { QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE + 1], off[NE + 1], jbase[NE + 1], abase[NE + 1], nloc[NE];
    __shared__ int wtot[NWE], wtot2[NWE], wtot3[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (e == 0) cnt[NE] = C;
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int ng = 0;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) { gm[g] = gmap[e * NGRP + g]; ng += (gm[g] >= 0 && cnt[e] > 0); }
    nloc[e] = ng;
    // exclusive scans: token-list offsets (count) and job indices (local groups)
    const int ar = ng * cnt[e];  // activation rows of the expert's local groups
    const int nq = (cnt[e] + PF_SHJ - 1) / PF_SHJ;  // row chunks of the expert (jobs = chunks x local groups)
    int a = cnt[e], b = ng * nq, c3 = ar;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int na = __shfl_up_sync(0xffffffffu, a, o), nb = __shfl_up_sync(0xffffffffu, b, o), nc = __shfl_up_sync(0xffffffffu, c3, o);
        if (lane >= o) { a += na; b += nb; c3 += nc; }
    }
    if (lane == 31) { wtot[warp] = a; wtot2[warp] = b; wtot3[warp] = c3; }
    __syncthreads();
    int ba = 0, bb = 0, bc = 0, ta = 0, tb = 0, tc = 0;
    for (int w2 = 0; w2 < NWE; w2++) {
        if (w2 < warp) { ba += wtot[w2]; bb += wtot2[w2]; bc += wtot3[w2]; }
        ta += wtot[w2]; tb += wtot2[w2]; tc += wtot3[w2];
    }
    off[e] = ba + a - cnt[e];
    jbase[e] = bb + b - ng * nq;
    abase[e] = bc + c3 - ar;
    if (e == 0) { off[NE] = ta; jbase[NE] = tb; abase[NE] = tc; }
    __syncthreads();
    job_offsets[e] = off[e];
    job_offsets[NE + e] = 0;
    job_offsets[2 * NE + e] = nloc[e];
    for (int i = e; i < C; i += NE) { tl[ta + i] = i; wl[ta + i] = gsh[i]; }
    auto mk = [&](int li, int shg = -1) { return grp_job(groups, li, ndev, ct, nullptr, gmap, shg); };
    if (cnt[e] > 0) {
        int j = jbase[e];
        for (int q = 0; q < nq; q++) {
            int k = 0;
            for (int g = 0; g < NGRP; g++)
                if (gm[g] >= 0) {
                    PfJob pj; pj.w = mk(gm[g]); pj.off = off[e] + q * PF_SHJ; pj.n = min(PF_SHJ, cnt[e] - q * PF_SHJ);
                    pj.aoff = abase[e] + k * cnt[e] + q * PF_SHJ; pj.ng = k == 0 ? ng : 0;
                    jobs[j++] = pj; k++;
                }
        }
    }
    if (e == 0) {
        // shared expert: every row; jobs of PF_SHJ rows (many blocks instead of a few long ones at the end of the grid),
        // the local groups of one row chunk consecutive (k_moe_dn_pf merges them: ng on the chunk's first job)
        int nl = 0, lis[NGRP], lgs[NGRP];
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[NE * NGRP + g];
            if (li >= 0) { lgs[nl] = g; lis[nl++] = li; }
        }
        int j = tb;
        for (int q = 0; q * PF_SHJ < C; q++)
            for (int k = 0; k < nl; k++) {
                PfJob pj; pj.w = mk(lis[k], lgs[k]); pj.off = ta + q * PF_SHJ; pj.n = min(PF_SHJ, C - q * PF_SHJ);
                pj.aoff = tc + k * C + q * PF_SHJ; pj.ng = k == 0 ? nl : 0; jobs[j++] = pj;
            }
        *njobs = j;
    }
}

__global__ void pp_jobs_scatter(int C, const int* __restrict__ gsel, const float* __restrict__ gw,
                                int* __restrict__ tl, float* __restrict__ wl, int* __restrict__ inv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * TOPK) return;
    const int ex = gsel[i];
    const int slot = job_offsets[ex] + atomicAdd(job_offsets + NE + ex, 1);
    tl[slot] = i / TOPK;
    wl[slot] = gw[i];
    if (inv) inv[i] = job_offsets[2 * NE + ex] > 0 ? slot : -1;
}

inline void pp_jobs_pf(int C, const int* gmap, const char* groups, ColdTab ct, int ndev,
                       const int* gsel, const float* gw, const float* gsh, PfJob* jobs,
                       int* tl, float* wl, int* njobs, int* inv, cudaStream_t st) {
    pp_jobs_build<<<1, NE, 0, st>>>(C, gmap, groups, ct, ndev, gsel, gw, gsh, jobs, tl, wl, njobs);
    pp_jobs_scatter<<<(C * TOPK + 255) / 256, 256, 0, st>>>(C, gsel, gw, tl, wl, inv);
}

template<int Cache>
__device__ __forceinline__ uint4 pp_slot_load(SlotBuf slots, int slot, int col) {
    const uint4* p = reinterpret_cast<const uint4*>(slots.row(slot)) + col;
    uint4 v;
    if constexpr (Cache == 1) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    } else if constexpr (Cache == 2) {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    } else v = *p;
    return v;
}

__device__ __forceinline__ void pp_add_slot(float a[8], uint4 v, bool first) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f = __half22float2(h[q]);
        if (first) { a[2 * q] = f.x; a[2 * q + 1] = f.y; }
        else { a[2 * q] += f.x; a[2 * q + 1] += f.y; }
    }
}

template<int Cache>
__global__ void __launch_bounds__(H / 8) pp_moe_sum(SlotBuf slots, const int* __restrict__ inv, int shoff,
                                                   float* __restrict__ part) {
    const int t = blockIdx.x, col = threadIdx.x, lane = col & 31;
    int x = lane < TOPK ? inv[t * TOPK + lane] : shoff + t;
    uint4 values[TOPK + 1];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int slot = __shfl_sync(0xffffffffu, x, k);
        values[k] = pp_slot_load<Cache>(slots, slot, col);
    }
    values[TOPK] = pp_slot_load<Cache>(slots, shoff + t, col);
    float a[8];
    pp_add_slot(a, values[TOPK], true);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) pp_add_slot(a, values[k], false);
    float4* out = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * col;
    const float4 v0 = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
    const float4 v1 = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
    out[0] = v0;
    out[1] = v1;
}
