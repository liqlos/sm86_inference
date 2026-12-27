template<int Warps, bool Fresh, int NT = 1>
static __global__ void __launch_bounds__(Warps * 32 * NT) sm86_split_kernel(
        const uint4* __restrict__ q, const __half* __restrict__ scales, const bf16* __restrict__ norm,
        const float* __restrict__ R, bf16* __restrict__ x, __half* __restrict__ xh,
        float* __restrict__ y, const float* __restrict__ rinv, __half* __restrict__ packed,
        float* __restrict__ inj, __half* __restrict__ saved) {
    const int local = threadIdx.x / (32 * Warps);
    const int tile = blockIdx.x * NT + local, lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) % Warps;
    const int g = lane >> 2, sub = lane & 3, i = g & 3, d0 = tile * 4 + (g >> 2);
    const uint4* qp = q + tile * 256 + lane;
    uint4 w[4 / Warps][2];
    float s0[4 / Warps], s8[4 / Warps];
#pragma unroll
    for (int n = 0; n < 4 / Warps; ++n) {
        const int group = warp + n * Warps;
        w[n][0] = __ldg(qp + group * 64);
        w[n][1] = __ldg(qp + group * 64 + 32);
        s0[n] = __half2float(scales[tile * 64 + group * 16 + g]);
        s8[n] = __half2float(scales[tile * 64 + group * 16 + g + 8]);
    }
    float rv[2], nv[2], ri[2];
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(R + i * H + tile * 4));
            rv[j] = (g >> 2) ? (j ? v.w : v.y) : (j ? v.z : v.x);
            nv[j] = 1.f + __bfloat162float(norm[i * H + d0 + j * 2]);
            ri[j] = Fresh ? __ldcg(rinv + i) : rinv[i];
        }
    }
    __shared__ __align__(16) __half h[256];
    __shared__ float partial[NT][4][32][2];
    __shared__ float scale[NT][4][32][2];
    for (int d = threadIdx.x; d < 256; d += NT * Warps * 32) {
        const float z = hc_z<Fresh>(rinv, d);
        const __half v = __float2half_rn(z / (1.f + __expf(-z)));
        h[d] = v;
        if (blockIdx.x == 0 && saved) saved[d] = v;
    }
    if (blockIdx.x == 0) {
        if (inj && threadIdx.x < HC) {
            const int d = LOWRANK + threadIdx.x;
            const float z = hc_z<Fresh>(rinv, d);
            inj[threadIdx.x] = 2.f * (1.f / (1.f + __expf(-z)));
        }
        if (y)
            for (int d = threadIdx.x * 4; d < H; d += NT * Warps * 32 * 4)
                *reinterpret_cast<float4*>(y + d) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4 / Warps; ++n) {
        const int group = warp + n * Warps;
        float c[4] = {};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 v = hc_ldmatrix(h + (group * 2 + k) * 32 + (lane / 8) * 8);
            hc_mma(c, w[n][k].x, w[n][k].y, v.x, v.y);
            hc_mma(c, w[n][k].z, w[n][k].w, v.z, v.w);
        }
        partial[local][group][lane][0] = c[0];
        partial[local][group][lane][1] = c[2];
        scale[local][group][lane][0] = s0[n];
        scale[local][group][lane][1] = s8[n];
    }
    __syncthreads();
    if (warp != 0) return;
    float a[2] = {};
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const float s0 = scale[local][group][lane][0];
        const float s8 = scale[local][group][lane][1];
        a[0] = __fmaf_rn(partial[local][group][lane][0], s0, a[0]);
        a[1] = __fmaf_rn(partial[local][group][lane][1], s8, a[1]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = d0 + j * 2;
        float v = (1.f / (1.f + __expf(-a[j]))) * rv[j] * ri[j] * nv[j];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        if (i == 0 && sub == 0) {
            const float xv = v * .25f;
            const bf16 val = __float2bfloat16(xv);
            x[d] = val;
            if (xh) store_xh(xh, d, xv);
            if (packed) {
                const int off = d / 32 * 256 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + d % 2;
                packed[off] = __float2half_rn(__bfloat162float(val));
            }
        }
    }
}

void sm86_split_up(int mode, const HcW& w, const float* R, bf16* x, __half* xh, float* y,
                   const float* rinv, cudaStream_t st, __half* packed, const char* pf, size_t pfb,
                   float* inj, __half* saved) {
    auto run = [&]<int W, bool Fresh, int N>() {
        sm86_split_kernel<W, Fresh, N><<<512 / N, 32 * W * N, 0, st>>>(w.uq, w.us, w.norm, R, x, xh, y, rinv, packed, inj, saved);
    };
    if (mode == 71) run.template operator()<4, true, 1>();
    else if (mode == 72) run.template operator()<2, true, 1>();
    else if (mode == 73) run.template operator()<4, false, 1>();
    else if (mode == 74) run.template operator()<2, false, 1>();
    else if (mode == 75) run.template operator()<4, false, 2>();
    else if (mode == 76) run.template operator()<2, false, 2>();
    else if (mode == 77) run.template operator()<4, false, 4>();
    else if (mode == 78) run.template operator()<2, false, 4>();
    else if (mode == 79) run.template operator()<2, false, 8>();
    else if (mode == 80) run.template operator()<4, false, 8>();
}
