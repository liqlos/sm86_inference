template<int Warps>
__global__ void __launch_bounds__(Warps * 32, 1) sm86_hcu_kernel(
    const HcW w, const float* __restrict__ R, bf16* __restrict__ x, __half* __restrict__ xh,
    int m, float* __restrict__ yzero, const __half* __restrict__ hh, const float* __restrict__ rinvg,
    __half* __restrict__ packed, const char* pf, size_t pfb) { QE_IDLE_PROBE_SITE;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * Warps + warp;
    if (yzero)
        for (int i = (blockIdx.x * blockDim.x + tid) * 4; i < m * H; i += gridDim.x * blockDim.x * 4)
            *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (T >= HCU_TILES) return;
    const uint4* qp = w.uq + (size_t)T * (HCU_KS / 2) * 32 + lane;
    uint4 wv0[HCU_KS / 2];
    float rr[1][4];
#pragma unroll
    for (int i = 0; i < HCU_KS / 2; i++) wv0[i] = __ldg(qp + (size_t)i * 32);
    const int g0 = lane >> 2, t40 = lane & 3, i0 = g0 & 3;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int dd = (e >> 1) * 2 + (g0 >> 2), tok = 2 * t40 + (e & 1);
        rr[0][e] = tok < m ? R[(size_t)tok * RW + i0 * H + T * 4 + dd] : 0.f;
    }
    const int g = lane >> 2, t4 = lane & 3;
    const __half* sp = w.us + (size_t)T * HCU_G * 16;
    float acc[1][4];
#pragma unroll
    for (int j = 0; j < 1; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int gi = 0; gi < HCU_G; gi++) {
        float c[1][4];
#pragma unroll
        for (int j = 0; j < 1; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint4 wv = wv0[gi * 2 + i];
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 64 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < 1; j++) {
                    const bool valid = g < m && k0 < LOWRANK;
                    const uint32_t b0 = valid ? *reinterpret_cast<const uint32_t*>(hh + (size_t)g * LOWRANK + k0 + 2 * t4) : 0u;
                    const uint32_t b1 = valid ? *reinterpret_cast<const uint32_t*>(hh + (size_t)g * LOWRANK + k0 + 8 + 2 * t4) : 0u;
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
        const float sg = __half2float(sp[gi * 16 + g]), sg8 = __half2float(sp[gi * 16 + g + 8]);
#pragma unroll
        for (int j = 0; j < 1; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    const int i = g & 3;
#pragma unroll
    for (int j = 0; j < 1; j++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int dd = (e >> 1) * 2 + (g >> 2), tok = 2 * t4 + (e & 1);
            const int d = T * 4 + dd;
            const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
            v[e] = tok < m ? gate * rr[j][e] * rinvg[tok * HC + i] * (1.f + __bfloat162float(w.norm[i * H + d])) : 0.f;
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
        }
        if (i == 0) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 2 * t4 + (e & 1);
                if (tok >= m) continue;
                const int d = T * 4 + dd;
                const float xv = v[e] * (1.f / HC);
                const bf16 b = __float2bfloat16(xv);
                x[(size_t)tok * H + d] = b;
                if (packed) put_packed(packed, tok, d, b);
                if (xh) store_xh(xh + (size_t)tok * H, d, xv);
            }
        }
    }
    tail_prefetch_l2(pf, pfb);
}

void sm86_hcu_v2(int, const HcW&, const float*, bf16*, __half*, int, float*, const float*,
                 cudaStream_t, __half*, const char*, size_t, const __half*);

inline void sm86_hcu(int mode, const HcW& w, const float* R, bf16* x, __half* xh, int m,
                     float* yzero, const __half* hh, const float* rinv, cudaStream_t st,
                     __half* packed, const char* pf, size_t pfb) {
    if (mode >= 3) sm86_hcu_v2(mode, w, R, x, xh, m, yzero, rinv, st, packed, pf, pfb, hh);
    else if (mode == 1)
        sm86_hcu_kernel<4><<<(HCU_TILES + 3) / 4, 128, 0, st>>>(w, R, x, xh, m, yzero, hh, rinv, packed, pf, pfb);
    else if (mode == 2)
        sm86_hcu_kernel<2><<<(HCU_TILES + 1) / 2, 64, 0, st>>>(w, R, x, xh, m, yzero, hh, rinv, packed, pf, pfb);
}
