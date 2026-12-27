template<int Warps, bool FastR, bool One, int Ld, bool Stage, bool Reg = false>
static __device__ __forceinline__ void hc_up_body(const uint4* __restrict__ q,
        const __half* __restrict__ scales, const bf16* __restrict__ norm, const float* __restrict__ R,
        bf16* __restrict__ x, __half* __restrict__ xh, int m, float* __restrict__ y,
        const float* __restrict__ rinv, __half* __restrict__ packed, const char* pf, size_t pfb, const __half* hh, float* inj, __half* saved, const uint4* stage) {
    constexpr int n = 256;
    static_assert(LOWRANK == n && RW == 8192 && HC == 4);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int T = tid / 32, lane = tid % 32, g = lane / 4, sub = lane % 4, i = g % 4;
    const int b = One ? sub : (g < m ? lane : sub);
    const int d0 = T * 4 + (g / 4);
    __shared__ __align__(16) __half tile[Ld ? (One ? 1 : 8) : 1][Ld ? 264 : 8];
    if constexpr (Ld && Ld < 4) {
        const int warp = threadIdx.x >> 5;
#pragma unroll
        for (int j = 0; j < (One ? 1 : 8); j += Warps) {
            const int row = j + warp;
            if (row >= (One ? 1 : m)) break;
            const __half* src = hh + row * 256 + lane * 8;
            __half* dst = &tile[row][lane * 8];
            if constexpr (Ld == 3)
                *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
        }
        if constexpr (Ld < 3) asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const uint4* qp = q + T * n + lane;
    const __half* sp = scales + T * 64 + g;
    uint4 w[8], h[8];
    float s0[4], s8[4], rv[4], nv[2], ri[2];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = Reg ? stage[j] : Stage ? stage[(threadIdx.x / 32) * 256 + j * 32 + lane] : __ldg(qp + j * 32);
    if constexpr (Ld == 4 || Ld == 5) {
        static_assert(One);
#pragma unroll
        for (int k = 0; k < 256; k += 32 * Warps) {
            const int d = threadIdx.x + k;
            const float z = hc_z<Stage>(rinv, d);
            const __half v = __float2half_rn(z / (1.f + __expf(-z)));
            tile[0][d] = v;
            if (!blockIdx.x && saved) saved[d] = v;
        }
        if (inj && tid < HC) {
            const float z = hc_z<Stage>(rinv, LOWRANK + tid);
            inj[tid] = 2.f * (1.f / (1.f + __expf(-z)));
        }
    }
    if constexpr (Ld == 6 || Ld == 7) {
        for (int k = threadIdx.x; k < m * LOWRANK; k += Warps * 32) {
            const int r = k / LOWRANK;
            const float z = hc_z(rinv, k % LOWRANK, r);
            const __half v = __float2half_rn(z / (1.f + __expf(-z)));
            tile[r][k % LOWRANK] = v;
            if (!blockIdx.x && saved) saved[k] = v;
        }
        if (inj && tid < m * HC) {
            const float z = hc_z(rinv, LOWRANK + tid % HC, tid / HC);
            inj[tid] = 2.f * (1.f / (1.f + __expf(-z)));
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) if (!Ld) h[j] = __ldg(hh_pack + j * 32 + b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s0[j] = __half2float(sp[j * 16]);
        s8[j] = __half2float(sp[j * 16 + 8]);
    }
    if (y && tid < (One ? 1 : m) * (H / 4)) reinterpret_cast<float4*>(y)[tid] = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 2; ++j) nv[j] = 1.f + __bfloat162float(norm[i * H + d0 + j * 2]);
#pragma unroll
    for (int j = 0; j < (One ? 1 : 2); ++j) {
        const int row = One ? 0 : 2 * sub + j;
        const int live = row < m ? row : 0;
        ri[j] = Stage ? __ldcg(rinv + live * HC + i) : rinv[live * HC + i];
        const float* z = R + live * RW + i * H + T * 4;
        if constexpr (Stage) {
            rv[j] = __ldcg(z + g / 4);
            rv[j+2] = __ldcg(z + g / 4 + 2);
        } else if constexpr (FastR) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(z));
            rv[j] = g / 4 ? v.y : v.x;
            rv[j + 2] = g / 4 ? v.w : v.z;
        } else {
            rv[j] = z[g / 4];
            rv[j + 2] = z[g / 4 + 2];
        }
    }
    const int src_row = One || lane % 8 >= m ? 0 : lane % 8;
    if constexpr (Ld) {
        if constexpr (Ld < 3) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (Ld != 2 && Ld != 5 && Ld != 7) {
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = hc_ldmatrix(&tile[src_row][j * 32 + (lane / 8) * 8]);
        }
    }
    float a[4] = {};
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        float c[4] = {};
#pragma unroll
        for (int j = group * 2; j < group * 2 + 2; ++j) {
            if constexpr (Ld == 2 || Ld == 5 || Ld == 7) h[j] = hc_ldmatrix(&tile[src_row][j * 32 + (lane / 8) * 8]);
            hc_mma(c, w[j].x, w[j].y, h[j].x, h[j].y);
            hc_mma(c, w[j].z, w[j].w, h[j].z, h[j].w);
        }
#pragma unroll
        for (int j = 0; j < 4; j += One ? 2 : 1) a[j] = __fmaf_rn(c[j], j < 2 ? s0[group] : s8[group], a[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; j += One ? 2 : 1) {
        const int r = 2 * sub + j % 2;
        const int d = d0 + (j / 2) * 2;
        float v = (1.f / (1.f + __expf(-a[j]))) * rv[j] * ri[j & 1] * nv[j / 2];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        if (!i && r < (One ? 1 : m)) {
            const float xv = v * .25f;
            const bf16 val = __float2bfloat16(xv);
            x[r * H + d] = val;
            if (xh) store_xh(xh + r * H, d, xv);
            if (packed) {
                const int off = d / 32 * 256 + r * 32 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + d % 2;
                packed[off] = __float2half_rn(__bfloat162float(val));
            }
        }
    }
    if (pf)
        for (size_t off = (size_t)tid * 128; off < pfb; off += (size_t)gridDim.x * blockDim.x * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + off));
}

template<int Warps, bool FastR, bool One, int Ld = 0>
static __global__ void __launch_bounds__(Warps * 32) sm86_hcu_packed(const uint4* __restrict__ q,
        const __half* __restrict__ scales, const bf16* __restrict__ norm, const float* __restrict__ R,
        bf16* __restrict__ x, __half* __restrict__ xh, int m, float* __restrict__ y,
        const float* __restrict__ rinv, __half* __restrict__ packed, const char* pf, size_t pfb, const __half* hh, float* inj = nullptr, __half* saved = nullptr) { QE_IDLE_PROBE_SITE;
    hc_up_body<Warps, FastR, One, Ld, false>(q, scales, norm, R, x, xh, m, y, rinv, packed, pf, pfb, hh, inj, saved, nullptr);
}

void sm86_hcu_v2(int mode, const HcW& w, const float* R, bf16* x, __half* xh, int m,
                 float* y, const float* rinv, cudaStream_t st, __half* packed, const char* pf, size_t pfb, const __half* hh) {
    auto launch = [&]<int W, bool V, bool One, int Ld = 0>() {
        sm86_hcu_packed<W, V, One, Ld><<<512 / W, 32 * W, 0, st>>>(w.uq, w.us, w.norm, R, x, xh,
                                                             m, y, rinv, packed, pf, pfb, hh);
    };
    if (mode == 8) launch.template operator()<2, false, false, 1>();
    else if (mode == 9) launch.template operator()<4, false, false, 1>();
    else if (mode == 10) launch.template operator()<8, false, false, 1>();
    else if (mode == 11) launch.template operator()<2, true, false, 1>();
    else if (mode == 12) launch.template operator()<4, true, false, 1>();
    else if (mode == 13) launch.template operator()<2, false, false, 2>();
    else if (mode == 14) launch.template operator()<4, false, false, 2>();
    else if (mode == 15) launch.template operator()<8, false, false, 2>();
    else if (mode == 16) launch.template operator()<2, false, false, 3>();
    else if (mode == 17) launch.template operator()<4, false, false, 3>();
    else if (mode == 18 && m == 1) launch.template operator()<2, true, true, 1>();
    else if (mode == 19 && m == 1) launch.template operator()<4, true, true, 2>();
    else if (mode == 3) launch.template operator()<4, false, false>();
    else if (mode == 4) launch.template operator()<2, false, false>();
    else if (mode == 5) launch.template operator()<1, false, false>();
    else if (mode == 6) launch.template operator()<2, true, false>();
    else if (m == 1) launch.template operator()<2, true, true>();
    else launch.template operator()<1, true, false>();
}

void sm86_band_up(int mode, const HcW& w, const float* R, bf16* x, __half* xh, float* y,
                  const float* rinv, cudaStream_t st, __half* packed, const char* pf, size_t pfb,
                  float* inj, __half* saved) {
    auto run = [&]<int W, int Ld, bool V = true>() {
        sm86_hcu_packed<W, V, true, Ld><<<512 / W, W * 32, 0, st>>>(w.uq, w.us, w.norm, R, x, xh,
                                                               1, y, rinv, packed, pf, pfb, nullptr, inj, saved);
    };
    if (mode <= 38) run.template operator()<4, 4>();
    else if (mode <= 40) run.template operator()<8, 4>();
    else if (mode <= 42) run.template operator()<2, 4>();
    else if (mode <= 44) run.template operator()<4, 5, false>();
    else run.template operator()<8, 5, false>();
}
