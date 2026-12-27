static __device__ __forceinline__ uint4 hfr_load(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __global__ void __launch_bounds__(256) hfr_kernel(const bf16* __restrict__ w, const bf16* __restrict__ x,
        const int* __restrict__ cand, int m, int R, float* __restrict__ ex, unsigned long long full, int rmin) { QE_IDLE_PROBE_SITE;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= m * R) return;
    const int r = gw / R, j = gw - r * R;
    const int id = j < ((full >> r & 1ull) ? R : rmin) ? cand[gw] : -1;
    float s = 0.f;
    if (id >= 0) {
        const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)id * 2048);
        const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * 2048);
        uint4 weights[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) weights[k] = hfr_load(wr + lane + 32 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint4 a = weights[k], b = xr[lane + 32 * k];
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 fa = __bfloat1622float2(pa[e]), fb = __bfloat1622float2(pb[e]);
                s = fmaf(fa.x, fb.x, s);
                s = fmaf(fa.y, fb.y, s);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (lane == 0) ex[gw] = id >= 0 ? s : -INFINITY;
}

static void sm86_head_rescore(int mode, const bf16* w, const bf16* x, int H, int m, int R, const H4Ws& ws,
                              cudaStream_t st, unsigned long long full = ~0ull, int rmin = 0) {
    CHECK(H == 2048 && m > 0 && m <= 8 && R > 0 && R <= 64, "sm86 head rescore shape");
    const int threads = mode == 1 ? 256 : mode == 2 ? 64 : 32;
    hfr_kernel<<<(m * R * 32 + threads - 1) / threads, threads, 0, st>>>(w, x, ws.cand, m, R, ws.ex, full, rmin);
}
