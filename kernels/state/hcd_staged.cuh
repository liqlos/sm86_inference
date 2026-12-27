static __device__ __forceinline__ uint4 hc_ldmatrix(const void* row) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(row))));
    return v;
}

template<int Warps, bool Single, bool Shuffle, int Matrix = 0>
static __global__ void __launch_bounds__(32 * Warps, 2) sm86_hcd_stage(const uint4* __restrict__ q,
        const bf16* __restrict__ scales, const float* __restrict__ R, float* __restrict__ p,
        int m, const float* __restrict__ y, const float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    constexpr int tiles = HCD_ROWS / 16;
    constexpr int copies = Single ? 1 : (512 + Warps * 32 - 1) / (Warps * 32);
    static_assert(HCD_ROWS == 272 && RW == 8192 && H == 2048);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sub = lane & 3, g = lane >> 2;
    const int wi = blockIdx.x, tile = Warps * blockIdx.y + warp;
    const int branch = wi / 8;
    const bool live = tile < tiles;
    const uint4* w = q + ((live ? tile : 0) * 32 + wi) * 256 + lane;
    const bf16* s = scales + ((live ? tile : 0) * 32 + wi) * 32 + g;
    uint4 weight[8];
    float s0[2], s8[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) weight[i] = __ldg(w + i * 32);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        s0[j] = __bfloat162float(s[j * 16]);
        s8[j] = __bfloat162float(s[j * 16 + 8]);
    }
    float4 xv[copies], yv[copies];
    float ij[copies];
    __shared__ __align__(16) unsigned x[Single ? 1 : 8][132];
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        const int idx = tid + i * 32 * Warps, row = idx >> 6, k = (idx & 63) * 4;
        if (row >= (Single ? 1 : m)) break;
        xv[i] = __ldg(reinterpret_cast<const float4*>(R + row * RW + wi * 256 + k));
        if (y) {
            yv[i] = __ldg(reinterpret_cast<const float4*>(y + row * H + (wi % 8) * 256 + k));
            ij[i] = inj[row * HC + branch];
        }
    }
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        const int idx = tid + i * 32 * Warps, row = idx >> 6, k = (idx & 63) * 2;
        if (row >= (Single ? 1 : m)) break;
        float4 v = xv[i];
        if (y) {
            v.x = __fmaf_rn(ij[i], yv[i].x, v.x);
            v.y = __fmaf_rn(ij[i], yv[i].y, v.y);
            v.z = __fmaf_rn(ij[i], yv[i].z, v.z);
            v.w = __fmaf_rn(ij[i], yv[i].w, v.w);
        }
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(&x[row][k]) = make_uint2(*reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1));
    }
    __syncthreads();
    if (!live) return;
    const unsigned* b = &x[Single || g >= m ? 0 : g][sub];
    const unsigned* ld = &x[Single || lane % 8 >= m ? 0 : lane % 8][(lane / 8) * 4];
    uint4 inputs[8];
    if constexpr (Matrix == 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) inputs[i] = hc_ldmatrix(ld + i * 16);
    }
    float a[4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float c[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = j * 4 + k;
            const uint4 z = weight[i];
            if constexpr (Matrix) {
                const uint4 v = Matrix == 2 ? inputs[i] : hc_ldmatrix(ld + i * 16);
                hc_mma(c, z.x, z.y, v.x, v.y);
                hc_mma(c, z.z, z.w, v.z, v.w);
            } else {
                hc_mma(c, z.x, z.y, b[i * 16], b[i * 16 + 4]);
                hc_mma(c, z.z, z.w, b[i * 16 + 8], b[i * 16 + 12]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k += Single ? 2 : 1) a[k] = __fmaf_rn(c[k], k < 2 ? s0[j] : s8[j], a[k]);
    }
    if constexpr (Shuffle) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int src = (lane % 8) * 4 + lane / 8;
            const float v = __shfl_sync(0xffffffffu, a[k], src);
            const int tok = lane / 8 * 2 + (k & 1);
            if (tok < m) p[(tok * 32 + wi) * HCD_ROWS + tile * 16 + lane % 8 + k / 2 * 8] = v;
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; k += Single ? 2 : 1) {
            const int t = sub * 2 + (k & 1);
            if (t < (Single ? 1 : m)) p[(t * 32 + wi) * HCD_ROWS + tile * 16 + g + k / 2 * 8] = a[k];
        }
    }
}

void sm86_hcd_stage_launch(int mode, const HcW& w, const float* R, float* p, int m,
                           const float* y, const float* inj, cudaStream_t st) {
    auto run = [&]<int W, bool One = false, bool Shuffle = false, int Matrix = 0>() {
        sm86_hcd_stage<W, One, Shuffle, Matrix><<<dim3(32, (17 + W - 1) / W), W * 32, 0, st>>>(w.fd.q, w.fd.s, R, p, m, y, inj);
    };
    if (mode == 25) run.template operator()<2, false, false, 1>();
    else if (mode == 26) run.template operator()<3, false, false, 1>();
    else if (mode == 27) run.template operator()<4, false, false, 1>();
    else if (mode == 28) run.template operator()<5, false, false, 1>();
    else if (mode == 29) run.template operator()<6, false, false, 1>();
    else if (mode == 30) run.template operator()<8, false, false, 1>();
    else if (mode == 31) run.template operator()<4, false, false, 2>();
    else if (mode == 32) run.template operator()<6, false, false, 2>();
    else if (mode == 33 && m == 1) run.template operator()<2, true, false, 1>();
    else if (mode == 34 && m == 1) run.template operator()<3, true, false, 1>();
    else if (mode == 35 && m == 1) run.template operator()<4, true, false, 1>();
    else if (mode == 36) run.template operator()<6, false, true, 1>();
    else if (mode == 13) run.template operator()<4>();
    else if (mode == 14) run.template operator()<6>();
    else if (mode == 15) run.template operator()<8>();
    else if (mode == 16) run.template operator()<3>();
    else if (mode == 17) run.template operator()<4, false, true>();
    else if (m == 1 && mode == 18) run.template operator()<2, true>();
    else if (m == 1 && mode == 19) run.template operator()<4, true>();
    else run.template operator()<5>();
}
