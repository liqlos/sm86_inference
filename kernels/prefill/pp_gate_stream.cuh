#include "pp_kf_register.cuh"

template<int N, int Mode, bool S8 = false>
static __device__ __forceinline__ void sm86_stream_job(const PfJob& pj, const int* tl, const float* wl,
        const int8_t* xq, const float2* xqs, __half* tmp, int8_t (*xs)[64][128],
        float2 (*ss)[64][2], uint4* wg) {
    constexpr bool wide = Mode >= 7;
    constexpr int W = wide ? 1 : 2, NW = S8 ? 4 : 2;
    constexpr bool async_w = !S8 && (Mode == 6 || Mode == 9);
    constexpr int stages = async_w || Mode == 43 ? 3 : Mode == 44 ? 2 : 4;
    constexpr bool zero_x = Mode >= 39 && Mode != 40;
    constexpr bool zero_s = Mode == 40 || Mode == 41 || Mode == 42;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane / 4, t = lane & 3;
    const int r = tid / (wide ? 8 : 4), m = pj.n;
    const int8_t* xr = xq + tl[pj.off + min(m - 1, r)] * XQ_LD;
    const float2* sr = xqs + tl[pj.off + min(m - 1, tid)] * XQS_LD;
    const uint4* qp = job_untag(pj.w.gq) + warp * (W * NW * 512) + lane;
    const __half* sp = pj.w.gs + warp * (W * 256) + g;
    auto fetch = [&]<bool Zero>(void* dst, const void* src, int row) {
        if constexpr (Zero) {
            if constexpr (Mode == 42)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                        "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(row < m ? 16 : 0) : "memory");
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                        "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(row < m ? 16 : 0) : "memory");
        } else
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
    };
    auto stage = [&](int k) {
        const int b = k % stages;
        if (r < N * 8) {
#pragma unroll
            for (int u = 0; u < (wide ? 1 : 2); ++u) {
                const int off = wide ? tid % 8 : t * 2 + u;
                fetch.template operator()<zero_x>(&xs[b][r][16 * (off ^ ((r & 1) * 4))], xr + k * 128 + off * 16, r);
            }
        }
        if (tid < N * 8) fetch.template operator()<zero_s>(&ss[b][tid][0], sr + k * 2, tid);
        if constexpr (async_w) {
#pragma unroll
            for (int a = 0; a < W; ++a)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    fetch.template operator()<false>(wg + b * 1024 + (a * 2 + j) * (wide ? 512 : 256) + tid, qp + a * 1024 + 64 * k + 32 * j, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[W][N][4] = {};
#pragma unroll
    for (int k = 0; k < stages - 1; ++k) stage(k);
    uint4 next[W][NW];
    constexpr bool look = !S8 && (Mode == 4 || Mode == 8 || (Mode >= 26 && Mode != 45));
    if constexpr (look) {
#pragma unroll
        for (int a = 0; a < W; ++a)
#pragma unroll
            for (int j = 0; j < 2; ++j) next[a][j] = __ldg(qp + a * 1024 + 32 * j);
    }
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        const int b = k % stages;
        uint4 w[W][NW];
        float sc[W][2];
#pragma unroll
        for (int a = 0; a < W; ++a) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half value = sp[a * 256 + 16 * k + i * 8];
                sc[a][i] = S8 ? __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(value))) : __half2float(value) * kNf4Pf;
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
                    if constexpr (Mode >= 26) {
                        sm86_kf_reg<(Mode >= 39 ? 27 : Mode)>(z.x, A[a][0][0], A[a][0][1]);
                        sm86_kf_reg<(Mode >= 39 ? 27 : Mode)>(z.y, A[a][0][2], A[a][0][3]);
                        sm86_kf_reg<(Mode >= 39 ? 27 : Mode)>(z.z, A[a][1][0], A[a][1][1]);
                        sm86_kf_reg<(Mode >= 39 ? 27 : Mode)>(z.w, A[a][1][2], A[a][1][3]);
                    } else {
                        q_dequant_kf(z.x,z.y,A[a][0]);
                        q_dequant_kf(z.z,z.w,A[a][1]);
                    }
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
