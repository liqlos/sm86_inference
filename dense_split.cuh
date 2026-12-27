template<int NW>
static __global__ void __launch_bounds__(32 * NW) dense_split_kernel(
        const uint4* __restrict__ q, const bf16* __restrict__ s,
        float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * 4096 + lane;
    const bf16* sp = s + (size_t)r * 32 * 16;
    __shared__ float4 groups[32][32];
    __shared__ float scales[32][16];
    __shared__ float4 partial[5][32];

#pragma unroll
    for (int j = warp; j < 32; j += NW) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w)
                : "l"(qp + (j * 4 + i) * 32));
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 b = __ldg(packed_x + (j * 4 + i) * 32 + lane);
            multiply(c, w[i].x, w[i].y, b.x, b.y);
            multiply(c, w[i].z, w[i].w, b.z, b.w);
        }
        groups[j][lane] = make_float4(c[0], c[1], c[2], c[3]);
        if (lane < 16) scales[j][lane] = __bfloat162float(sp[j * 16 + lane]);
    }
    __syncthreads();

    if (warp < 5) {
        const int first = warp * 32 / 5, end = (warp + 1) * 32 / 5;
        float a[4] = {};
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            const int j = first + i;
            if (j < end) {
                const float4 c = groups[j][lane];
                const float s0 = scales[j][g], s1 = scales[j][g + 8];
                a[0] = __fmaf_rn(c.x, s0, a[0]);
                a[1] = __fmaf_rn(c.y, s0, a[1]);
                a[2] = __fmaf_rn(c.z, s1, a[2]);
                a[3] = __fmaf_rn(c.w, s1, a[3]);
            }
        }
        partial[warp][lane] = make_float4(a[0], a[1], a[2], a[3]);
    }
    __syncthreads();
    if (warp) return;
    float4 a = partial[0][lane];
#pragma unroll
    for (int v = 1; v < 5; ++v) {
        const float4 b = partial[v][lane];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    const int row = 2 * t;
    if (row < m) {
        y[(size_t)row * ldy + r * 16 + g] = a.x;
        y[(size_t)row * ldy + r * 16 + g + 8] = a.z;
    }
    if (row + 1 < m) {
        y[(size_t)(row + 1) * ldy + r * 16 + g] = a.y;
        y[(size_t)(row + 1) * ldy + r * 16 + g + 8] = a.w;
    }
}

static void dense_split(int mode, const W8& w, float* y, int ldy, int m, cudaStream_t st) {
    CHECK(w.n == 2048 && w.k == 4096 && m > 0 && m <= 8, "unsupported split W8 geometry");
    switch (mode) {
        case 9: dense_split_kernel<8><<<128, 256, 0, st>>>(w.q, w.s, y, ldy, m); break;
        case 10: dense_split_kernel<16><<<128, 512, 0, st>>>(w.q, w.s, y, ldy, m); break;
        case 11: dense_split_kernel<32><<<128, 1024, 0, st>>>(w.q, w.s, y, ldy, m); break;
        default: std::abort();
    }
}
