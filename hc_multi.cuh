template<int Load, int Unroll>
static __global__ void __launch_bounds__(256, 1) sm86_hcd_multi(const uint4* __restrict__ q,
        const bf16* __restrict__ sc, const float* __restrict__ R, float* __restrict__ p,
        const float* __restrict__ y, const float* __restrict__ inj, int m) { QE_IDLE_PROBE_SITE;
    const int tile = blockIdx.x % 17, branch = blockIdx.x / 17;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane & 3;
    const int wi = branch * 8 + warp, off = tile * 32 + wi;
    const uint4* w = q + off * 256 + lane;
    const bf16* s = sc + off * 32 + g;
    uint4 weight[8];
    float s0[2], s8[2];
#pragma unroll
    for (int k = 0; k < 8; ++k) weight[k] = __ldg(w + k * 32);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        s0[j] = __bfloat162float(s[j * 16]);
        s8[j] = __bfloat162float(s[j * 16 + 8]);
    }
    __shared__ __align__(16) unsigned x[Load == 2 ? 1 : 8][8][132];
    __shared__ float h[8][8][16];
    if constexpr (Load != 2) {
#pragma unroll Unroll
        for (int k = 0; k < 16; ++k) {
            const int r = k >> 1;
            if (r >= m) break;
            const int d = (k & 1) * 32 + lane;
            float4 v = __ldg(reinterpret_cast<const float4*>(R + r * RW + wi * 256) + d);
            if (y) {
                const float f = inj[r * HC + branch];
                const float4 a = __ldg(reinterpret_cast<const float4*>(y + r * H + warp * 256) + d);
                v.x = __fmaf_rn(f, a.x, v.x);
                v.y = __fmaf_rn(f, a.y, v.y);
                v.z = __fmaf_rn(f, a.z, v.z);
                v.w = __fmaf_rn(f, a.w, v.w);
            }
            __half2 u = __floats2half2_rn(v.x, v.y), v2 = __floats2half2_rn(v.z, v.w);
            *reinterpret_cast<uint2*>(&x[warp][r][d*2]) = make_uint2(*reinterpret_cast<unsigned*>(&u), *reinterpret_cast<unsigned*>(&v2));
        }
        __syncwarp();
    }
    const unsigned* a = &x[Load == 2 ? 0 : warp][g < m ? g : 0][t];
    const unsigned* ld = &x[Load == 2 ? 0 : warp][lane % 8 < m ? lane % 8 : 0][(lane / 8) * 4];
    float out[4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float c[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = j * 4 + k;
            const uint4 z = weight[i];
            if constexpr (Load == 0) {
                hc_mma(c, z.x, z.y, a[i * 16], a[i * 16 + 4]);
                hc_mma(c, z.z, z.w, a[i * 16 + 8], a[i * 16 + 12]);
            } else {
                uint4 v = Load == 2 ? __ldg(hc_pack + wi * 256 + i * 32 + lane) : hc_ldmatrix(ld + i * 16);
                hc_mma(c, z.x, z.y, v.x, v.y);
                hc_mma(c, z.z, z.w, v.z, v.w);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = __fmaf_rn(c[k], k < 2 ? s0[j] : s8[j], out[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = t * 2 + (k & 1), d = g + k / 2 * 8;
        h[warp][r][d] = out[k];
        if (p && r < m) p[(r * 32 + wi) * HCD_ROWS + tile * 16 + d] = out[k];
    }
    __syncthreads();
    const int r = threadIdx.x >> 4, d = lane & 15;
    if (r < m) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += h[j][r][d];
        hc_part[r * HC + branch][tile * 16 + d] = acc;
    }
}

void sm86_multi_down(int mode, const HcW& w, const float* R, float* p, const float* y, const float* inj,
                     int m, cudaStream_t st) {
    auto run = [&]<int Load, int Unroll>() {
        sm86_hcd_multi<Load, Unroll><<<68,256,0,st>>>(w.fd.q, w.fd.s, R, p, y, inj, m);
    };
    if (mode >= 65) run.template operator()<2, 1>();
    else if (mode == 55) run.template operator()<1, 2>();
    else if (mode == 56) run.template operator()<1, 4>();
    else if (mode == 57) run.template operator()<1, 8>();
    else if (mode == 58) run.template operator()<0, 16>();
    else run.template operator()<1, 16>();
}

void sm86_multi_up(int mode, const HcW& w, const float* R, bf16* x, __half* xh, float* y,
                   const float* rinv, cudaStream_t st, __half* packed, const char* pf, size_t pfb,
                   float* inj, __half* saved, int m) {
    auto run = [&]<int W, int Ld, bool V>() {
        sm86_hcu_packed<W, V, false, Ld><<<512 / W, W * 32, 0, st>>>(w.uq, w.us, w.norm, R, x, xh,
                                                               m, y, rinv, packed, pf, pfb, nullptr, inj, saved);
    };
    if (mode == 60 || mode == 66) run.template operator()<4, 7, false>();
    else if (mode == 61 || mode == 67) run.template operator()<16, 7, false>();
    else if (mode == 62 || mode == 68) run.template operator()<8, 6, false>();
    else if (mode == 63 || mode == 69) run.template operator()<8, 7, true>();
    else if (mode == 64 || mode == 70) run.template operator()<16, 6, true>();
    else run.template operator()<8, 7, false>();
}
