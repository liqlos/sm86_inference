template<int Warps>
__global__ void __launch_bounds__(32 * Warps) sm86_hcd_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s,
        const float* __restrict__ R, float* __restrict__ P, int m, const float* __restrict__ y, const float* __restrict__ injp) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.y * Warps + warp, gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    const uint4* qp = q + (size_t)r * (RW >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * (RW >> 7) * 16;
    const bool act = g < m;
    const float ij = y && act ? injp[g * HC + br] : 0.f;
    const float* xr = R + (size_t)(act ? g : 0) * RW + 2 * t4;
    const float* yr = y ? y + (size_t)(act ? g : 0) * H + 2 * t4 : nullptr;
    float acc[4] = {};
#pragma unroll
    for (int a = 0; a < HCD_GPW; ++a) {
        const int gi = gi0 + a;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 w = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k = gi * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
                float2 x0 = act ? *reinterpret_cast<const float2*>(xr + k) : make_float2(0.f, 0.f);
                float2 x1 = act ? *reinterpret_cast<const float2*>(xr + k + 8) : make_float2(0.f, 0.f);
                if (y && act) {
                    const float2 y0 = *reinterpret_cast<const float2*>(yr + (k - br * H)), y1 = *reinterpret_cast<const float2*>(yr + (k - br * H) + 8);
                    x0.x += ij * y0.x; x0.y += ij * y0.y; x1.x += ij * y1.x; x1.y += ij * y1.y;
                }
                mma16(c, aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
            }
        }
        acc[0] += c[0] * sg; acc[1] += c[1] * sg; acc[2] += c[2] * sg8; acc[3] += c[3] * sg8;
    }
    const int n0 = 2 * t4, n1 = n0 + 1;
    if (n0 < m) {
        float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + r * 16;
        pb[g] = acc[0]; pb[g + 8] = acc[2];
    }
    if (n1 < m) {
        float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + r * 16;
        pb[g] = acc[1]; pb[g + 8] = acc[3];
    }
}

inline void sm86_hcd(int mode, const HcW& w, const float* R, float* P, int m, const float* y, const float* inj, cudaStream_t st) {
    if (mode == 1)
        sm86_hcd_kernel<4><<<dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, 0, st>>>(w.fd.q, w.fd.s, R, P, m, y, inj);
    else
        sm86_hcd_kernel<2><<<dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 2), 64, 0, st>>>(w.fd.q, w.fd.s, R, P, m, y, inj);
}
