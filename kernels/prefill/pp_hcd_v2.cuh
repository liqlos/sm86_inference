template <bool UPD, int MinBlocks = 2>
__global__ void __launch_bounds__(32 * (HCD_ROWS / 16), MinBlocks) sm86_hcd_v2(const uint4* __restrict__ q, const bf16* __restrict__ s, float* __restrict__ R,
                                                               const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ u, int C, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    constexpr int NQ = 2, NW = HCD_ROWS / 16;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 1, ks = blockIdx.x & 1, t0 = blockIdx.y * 32;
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
    float4 next[RPW][HKS / (4 * 32)];
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r >= 32) break;
            float a = 0.f;
            float injv = 0.f;
            if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
#pragma unroll
            for (int ci = 0; ci < HKS / (4 * 32); ci++) {
                const int c4 = lane + ci * 32;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (qq == 0) {
                    if (r < m) {
                        const float4* rp = reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                        v = *rp;
                        if (UPD) {
                            const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + kbase - br * H + c4 * 4);
                            v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        }
                    }
                } else v = next[ri][ci];
                if (UPD && r < m) *reinterpret_cast<float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4) = v;
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                // Preserve the installed sm_86 instruction order even when
                // moving loads changes which product nvcc chooses to fuse.
                const float xy = __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y));
                a += __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, xy));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            sq[ri] += a;
        }
        __syncthreads();
        if (qq == 0) {
#pragma unroll
            for (int ri = 0; ri < RPW; ri++) {
                const int r = warp + ri * NW;
                float injv = 0.f;
                if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
#pragma unroll
                for (int ci = 0; ci < HKS / (4 * 32); ci++) {
                    const int c4 = lane + ci * 32, kb = kbase + HKS + c4 * 4;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (r < m) {
                        v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kb);
                        if (UPD) {
                            const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + kb - br * H);
                            v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        }
                    }
                    next[ri][ci] = v;
                }
            }
        }
        const int g0 = kbase >> 7;
#pragma unroll 1
        for (int gi = g0; gi < g0 + HKS / 128; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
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
