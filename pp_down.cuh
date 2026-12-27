template<int Mode>
struct PPScaleType { using type = float4; };

template<>
struct PPScaleType<2> { using type = float2; };

template<int Mode>
using PPScale = typename PPScaleType<Mode>::type;

template<int Mode>
__device__ __forceinline__ int pp_piece(int row, int piece) {
    return piece ^ ((row & 1) << 2);
}

template <int NTT, int WJ, int Mode>
__device__ __forceinline__ void pp_dn2_job(const PfJob* __restrict__ jobs, int job, int ngj, const __half* __restrict__ act,
                                        const SlotBuf& slots, unsigned char* xs, PPScale<Mode>* xsc, const PfJob* pjs) {
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const unsigned char* actb = reinterpret_cast<const unsigned char*>(act);
    constexpr int R = 8 * NTT;
    for (int i = threadIdx.x; i < ngj * R * 8; i += blockDim.x) {
        const int k = i / (R * 8), r = (i >> 3) % R, p = i & 7;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + p * 16;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + (k * DN2_TT + r) * 128 + (pp_piece<Mode>(r, p) * 16));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
    }
    for (int i = threadIdx.x; i < ngj * R; i += blockDim.x) {
        const int k = i / R, r = i % R;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + GRP;
        if constexpr (Mode == 1) {
            const unsigned dst = (unsigned)__cvta_generic_to_shared(xsc + k * DN2_TT + r);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 8;" ::"r"(dst), "l"(src));
        } else {
            unsigned a, b;
            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "l"(src));
            *reinterpret_cast<uint2*>(xsc + k * DN2_TT + r) = make_uint2(a, b);
        }
    }
    asm volatile("cp.async.commit_group;");

    constexpr int NT = H / 16, TPW = NT / 8;
    const int nst = TPW * ngj;
    uint4 wx2 = make_uint4(0, 0, 0, 0), wx3 = wx2, wn2 = wx2, wn3 = wx2;
    uint2 hx0 = make_uint2(0u, 0u), hx1 = hx0, hm0 = hx0, hm1 = hx0;
    auto ldw = [&](int it, uint4& w0, uint4& w1, uint4& w2, uint4& w3, float& s0, float& s8) {
        const int tile = warp + 8 * (it / ngj), k = it % ngj;
        if constexpr (WJ == 2) {
            const uint4* qp = pjs[k].w.dq + (size_t)tile * 4 * 32 + lane;
            w0 = __ldg(qp); w1 = __ldg(qp + 32); w2 = __ldg(qp + 64); w3 = __ldg(qp + 96);
            const bf16* sb = reinterpret_cast<const bf16*>(pjs[k].w.ds);
            s0 = __bfloat162float(sb[tile * 16 + g]);
            s8 = __bfloat162float(sb[tile * 16 + g + 8]);
        } else {
            (void)w2; (void)w3;
            const uint4* qp = pjs[k].w.dq + (size_t)tile * 2 * 32 + lane;
            w0 = __ldg(qp); w1 = __ldg(qp + 32);
            s0 = __half2float(pjs[k].w.ds[tile * 16 + g]);
            s8 = __half2float(pjs[k].w.ds[tile * 16 + g + 8]);
            if constexpr (WJ == 1 || WJ == 3) { s0 *= kNf4Pf; s8 *= kNf4Pf; }
            else if constexpr (WJ == 4) {
                s0 *= kI6Pf; s8 *= kI6Pf;
                const uint2* hq = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pjs[k].w.dq) + I6_DH_OFF) + (size_t)tile * 2 * 32 + lane;
                hm0 = __ldg(hq); hm1 = __ldg(hq + 32);
            }
            else if constexpr (kQW16) { s0 *= 0.0625f; s8 *= 0.0625f; }
        }
    };
    uint4 wn0, wn1;
    float sn0, sn8;
    ldw(0, wn0, wn1, wn2, wn3, sn0, sn8);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float acc[NTT][4];
    for (int it = 0; it < nst; it++) {
        const int k = it % ngj;
        const uint4 w0 = wn0, w1 = wn1;
        if constexpr (WJ == 2) { wx2 = wn2; wx3 = wn3; }
        if constexpr (WJ == 4) { hx0 = hm0; hx1 = hm1; }
        const float s0 = sn0, s8 = sn8;
        if (it + 1 < nst) ldw(it + 1, wn0, wn1, wn2, wn3, sn0, sn8);
        if (k == 0)
#pragma unroll
            for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        const unsigned char* xk = xs + k * DN2_TT * 128;
        uint32_t ci[NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[2][4];
            if constexpr (WJ == 2) {
                q_dequant_w8(c ? wx2 : w0, A[0]);
                q_dequant_w8(c ? wx3 : w1, A[1]);
            } else if constexpr (WJ == 1) {
                q_dequant_nf4(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant_nf4(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else if constexpr (WJ == 3) {
                q_dequant_kf(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant_kf(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else if constexpr (WJ == 4) {
                q_dequant_i6(c ? w1.x : w0.x, c ? w1.y : w0.y, c ? hx1.x : hx0.x, A[0]);
                q_dequant_i6(c ? w1.z : w0.z, c ? w1.w : w0.w, c ? hx1.y : hx0.y, A[1]);
            } else if constexpr (kQW16) {
                q_dequant16(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant16(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else {
                q_dequant(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            }
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const uint4 bq = *reinterpret_cast<const uint4*>(xk + (8 * j + g) * 128 + (pp_piece<Mode>(g, 4 * c + t4) * 16));
#pragma unroll
                for (int s2 = 0; s2 < 2; s2++) {
                    const uint32_t b0 = s2 ? bq.z : bq.x, b1 = s2 ? bq.w : bq.y;
                    if (c == 0 && s2 == 0) q_mma_init(ci[j], A[0], b0, b1);
                    else q_mma(ci[j], A[s2], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const auto x0 = xsc[k * DN2_TT + 8 * j + 2 * t4], x1 = xsc[k * DN2_TT + 8 * j + 2 * t4 + 1];
            acc[j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][0]), x0.x, x0.y), s0, acc[j][0]);
            acc[j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][1]), x1.x, x1.y), s0, acc[j][1]);
            acc[j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][2]), x0.x, x0.y), s8, acc[j][2]);
            acc[j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][3]), x1.x, x1.y), s8, acc[j][3]);
        }
        if (k == ngj - 1) {
            const int row0 = (warp + 8 * (it / ngj)) * 16;
            const bool ev = (g & 1) == 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int n0 = 8 * j + 2 * t4;
                const __half h0 = __float2half_rn(acc[j][0] * (1.f / kSlotScale));
                const __half h1 = __float2half_rn(acc[j][1] * (1.f / kSlotScale));
                const __half h2 = __float2half_rn(acc[j][2] * (1.f / kSlotScale));
                const __half h3 = __float2half_rn(acc[j][3] * (1.f / kSlotScale));
                const unsigned u0 = __half_as_ushort(ev ? h1 : h0), u1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, u0 | (u1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short)(r & 0xffffu)), q1 = __ushort_as_half((unsigned short)(r >> 16));
                const int n = ev ? n0 : n0 + 1, c0 = row0 + (g & ~1);
                if (n < pn) {
                    __half* o = slots.row(poff + n) + c0;
                    *reinterpret_cast<__half2*>(o) = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *reinterpret_cast<__half2*>(o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    }
}
template <int Mode>
static __global__ void __launch_bounds__(256, 2) pp_moe_dn_q2(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const __half* __restrict__ act, SlotBuf slots) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) unsigned char xs[NGRP * DN2_TT * 128];
    __shared__ __align__(16) PPScale<Mode> xsc[NGRP * DN2_TT];
    __shared__ PfJob pjs[NGRP];
    const int job = blockIdx.x;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    SlotBuf sb = slots;
    if (sb.cut) {
        const int lo = sb.cut[sb.p], o = jobs[job].off;
        if (o < lo || o >= sb.cut[sb.p + 1]) return;
        sb.lo = lo;
    }
    if (threadIdx.x < ngj) pjs[threadIdx.x] = jobs[job + threadIdx.x];
    __syncthreads();
    const bool q8 = job_s8<5>(pjs[0].w.gq);
#define PP_DN_CASE(n) case n: if (q8) pp_dn2_job<n, 2, Mode>(jobs, job, ngj, act, sb, xs, xsc, pjs); else pp_dn2_job<n, 3, Mode>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
    switch ((jobs[job].n + 7) >> 3) {
        PP_DN_CASE(1) PP_DN_CASE(2) PP_DN_CASE(3) PP_DN_CASE(4)
        PP_DN_CASE(5) PP_DN_CASE(6) PP_DN_CASE(7)
        default: if (q8) pp_dn2_job<8, 2, Mode>(jobs, job, ngj, act, sb, xs, xsc, pjs); else pp_dn2_job<8, 3, Mode>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
    }
#undef PP_DN_CASE
}

inline void pp_down(int mode, int grid, const PfJob* jobs, const int* count, const __half* act,
                    SlotBuf slots, cudaStream_t stream) {
    if (mode == 1) pp_moe_dn_q2<1><<<grid, 256, 0, stream>>>(jobs, count, act, slots);
    else if (mode == 2) pp_moe_dn_q2<2><<<grid, 256, 0, stream>>>(jobs, count, act, slots);
    else std::abort();
}
