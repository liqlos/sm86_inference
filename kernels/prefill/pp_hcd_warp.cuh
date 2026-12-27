template <bool UPD, int MINB, int MODE = 0>
__global__ void __launch_bounds__(32 * (HCD_ROWS / 16), MINB) sm86_hcd_warp(const uint4* __restrict__ q, const bf16* __restrict__ s, float* __restrict__ R,
                                                               const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ u, int C, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    constexpr int NQ = 2, NW = HCD_ROWS / 16;
    __shared__ __align__(16) __half act[32][HKS + 8];
    int x = blockIdx.x, y0 = blockIdx.y;
    if constexpr (MODE & 32) {
        // Consecutive CTAs sharing a weight tile. Leave partial bands in grid order.
        if ((y0 | 15) < gridDim.y) {
            const int id = (y0 & 15) * 8 + x;
            x = id / 16;
            y0 = (y0 & ~15) + (id & 15);
        }
    }
    if constexpr (MODE & 64) x = 2 * (x & 3) + (x >> 2);
    const int br = x >> 1, ks = x & 1, t0 = y0 * 32;
    unsigned long long last, first;
    if constexpr (MODE & 8) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(last));
    if constexpr (MODE & 16) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = warp;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    constexpr int RPW = (32 + NW - 1) / NW;  // rows per warp in the staging
    float sq[RPW];
#pragma unroll
    for (int ri = 0; ri < RPW; ri++) sq[ri] = 0.f;
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r >= 32) break;
            float a = 0.f;
            float injv = 0.f;
            if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) {
                    float4* rp = reinterpret_cast<float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                    if constexpr (MODE & 16)
                        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(rp), "l"(first) : "memory");
                    else v = *rp;
                    if (UPD) {
                        const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + (kbase - br * H) + c4 * 4);
                        v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        if constexpr (MODE & 16)
                            asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                                         :: "l"(rp), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(first) : "memory");
                        else *rp = v;
                    }
                }
                if constexpr (MODE & 2) {
                    *reinterpret_cast<uint2*>(&act[r][c4 * 4]) = make_uint2(f2h2(v.x, v.y), f2h2(v.z, v.w));
                } else {
                    *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                    *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                }
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            sq[ri] += a;
        }
        __syncthreads();
        const int g0 = kbase >> 7;
#pragma unroll (MODE == 0 ? 4 : 1)
        for (int gi = g0; gi < g0 + HKS / 128; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint4* p = qp + (size_t)(gi * 4 + i) * 32;
                if constexpr (MODE & 8)
                    asm("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                        : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "l"(p), "l"(last));
                else if constexpr (MODE & 4) w[i] = __ldcg(p);
                else w[i] = __ldg(p);
            }
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
                    if constexpr (MODE & 1) {
#pragma unroll
                        for (int j = 0; j < 4; j += 2) {
                            const unsigned addr = (unsigned)__cvta_generic_to_shared(&act[8 * j + (lane & 7) + ((lane >> 4) << 3)][kl + (lane & 8)]);
                            uint32_t b[4];
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
                            mma16(c[j], aa, b[0], b[1]);
                            mma16(c[j+1], aa, b[2], b[3]);
                        }
                    } else
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r < 32 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
        }
    }
    const int row0 = T * 16;
    float* ub = u + br * HCD_ROWS;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
