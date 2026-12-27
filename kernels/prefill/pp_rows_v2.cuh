template <int Stages>
constexpr size_t sm86_rows_v2_smem = Stages * (128 * 128 + 128 * 4 + 128 * 2 + 16);

__device__ __forceinline__ uint4 sm86_rows_v2_ldx(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

template <int KFixed, int Stages = 5, bool Preload = true>
__global__ void __launch_bounds__(256, 1) sm86_rows_v2(const uint4* __restrict__ wq, const bf16* __restrict__ ws,
                                                      int K, int N, const int8_t* __restrict__ xq,
                                                      const float2* __restrict__ xsc, float* __restrict__ y,
                                                      int ldy, int m) {
    static_assert(KFixed == 2048 || KFixed == 4096);
    static_assert(Stages == 4 || Stages == 5);
    constexpr int nks = KFixed / 128, gl = KFixed / 32;
    constexpr int WBytes = 128 * 128, XScaleBytes = 128 * 4, WScaleBytes = 128 * 2;
    constexpr int Stage = WBytes + XScaleBytes + WScaleBytes;
    extern __shared__ __align__(16) unsigned char rv2_sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3, wn = warp & 1, wt = warp >> 1;
    const int t0 = blockIdx.x * 128, nb0 = blockIdx.y * 8;
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(rv2_sm);
    const unsigned bar0 = sm0 + Stages * Stage;
    if (tid == 0)
        for (int b = 0; b < Stages; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar0 + 8 * b), "r"(256));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar0 + 8 * (Stages + b)), "r"(8));
        }
    const uint4* wsrc[4];
    unsigned wdst[4];
    const uint4* xsrc[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int pc = tid + 256 * i, T = nb0 + (pc >> 7);
        wsrc[i] = wq + (size_t)T * gl * 32 + (pc & 127);
        wdst[i] = sm0 + pc * 16;
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int cp = 0; cp < 2; cp++) {
            const int r = min(t0 + 32 * wt + 8 * j + g, m - 1);
            xsrc[j][cp] = reinterpret_cast<const uint4*>(xq + (size_t)r * K + (cp * 4 + t4) * 16);
        }
    const float* ssrc = reinterpret_cast<const float*>(xsc + (size_t)min(t0 + (tid & 127), m - 1) * nks);
    const unsigned sdst = sm0 + WBytes + (tid & 127) * 4;
    const bf16* wssrc = ws + (size_t)(nb0 + ((tid - 240) >> 1)) * nks * 16 + 8 * (tid & 1);
    __syncthreads();
    auto stage = [&](int ks, int b) {
        const unsigned bo = b * Stage;
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(wdst[i] + bo), "l"(wsrc[i] + ks * 128));
        if (tid < 128)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sdst + bo), "l"(ssrc + 2 * ks));
        if (tid >= 240)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm0 + bo + WBytes + XScaleBytes + (tid - 240) * 16),
                         "l"(wssrc + ks * 16));
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar0 + 8 * b) : "memory");
    };
    float acc[4][4][4] = {};
#pragma unroll
    for (int b = 0; b < Stages - 1; b++) stage(b, b);
    auto step = [&]<int B>(int ks, unsigned phase) {
        uint4 bx[4][2];
        auto load_x = [&]() {
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int cp = 0; cp < 2; cp++) bx[j][cp] = sm86_rows_v2_ldx(xsrc[j][cp] + ks * 8);
        };
        if constexpr (Preload) load_x();
        rm_wait(bar0 + 8 * B, phase, 0);
        if constexpr (!Preload) load_x();
        const unsigned char* wsm = rv2_sm + B * Stage;
        const float* ssm = reinterpret_cast<const float*>(wsm + WBytes);
        const bf16* wsm2 = reinterpret_cast<const bf16*>(wsm + WBytes + XScaleBytes);
        uint32_t A[4][4][4];
        float sw0[4], sw8[4];
        float2 sx[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
            sw0[a] = __bfloat162float(wsm2[(4 * wn + a) * 16 + g]);
            sw8[a] = __bfloat162float(wsm2[(4 * wn + a) * 16 + g + 8]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint4 u = *reinterpret_cast<const uint4*>(wsm + ((size_t)(4 * wn + a) * 128 + q * 32 + lane) * 16);
                A[a][q][0] = __byte_perm(u.x, u.y, 0x5410);
                A[a][q][1] = __byte_perm(u.x, u.y, 0x7632);
                A[a][q][2] = __byte_perm(u.z, u.w, 0x5410);
                A[a][q][3] = __byte_perm(u.z, u.w, 0x7632);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
            sx[j] = *reinterpret_cast<const float2*>(ssm + 32 * wt + 8 * j + 2 * t4);
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (Stages + B)) : "memory");
        if (ks + Stages - 1 < nks) {
            constexpr int prev = (B + Stages - 1) % Stages;
            if (ks != 0) rm_wait(bar0 + 8 * (Stages + prev), phase ^ unsigned(B == 0), 0);
            stage(ks + Stages - 1, prev);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float m0 = -kQMagic * sx[j].x, m1 = -kQMagic * sx[j].y;
#pragma unroll
            for (int a = 0; a < 4; a++) {
                uint32_t ci[4];
                q_mma_init(ci, A[a][0], bx[j][0].x, bx[j][0].y);
                q_mma(ci, A[a][1], bx[j][0].z, bx[j][0].w);
                q_mma(ci, A[a][2], bx[j][1].x, bx[j][1].y);
                q_mma(ci, A[a][3], bx[j][1].z, bx[j][1].w);
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[0]), sx[j].x, m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[1]), sx[j].y, m1), sw0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[2]), sx[j].x, m0), sw8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[3]), sx[j].y, m1), sw8[a], acc[a][j][3]);
            }
        }
    };
    int ks = 0;
    for (; ks + Stages <= nks; ks += Stages) {
        const unsigned phase = (ks / Stages) & 1;
        step.template operator()<0>(ks, phase);
        step.template operator()<1>(ks + 1, phase);
        step.template operator()<2>(ks + 2, phase);
        step.template operator()<3>(ks + 3, phase);
        if constexpr (Stages == 5) step.template operator()<4>(ks + 4, phase);
    }
    if constexpr (nks % Stages >= 1) step.template operator()<0>(ks, (ks / Stages) & 1);
    if constexpr (nks % Stages >= 2) step.template operator()<1>(ks + 1, (ks / Stages) & 1);
    if constexpr (nks % Stages >= 3) step.template operator()<2>(ks + 2, (ks / Stages) & 1);
    if constexpr (nks % Stages >= 4) step.template operator()<3>(ks + 3, (ks / Stages) & 1);
#pragma unroll
    for (int a = 0; a < 4; a++) {
        const int row0 = (nb0 + 4 * wn + a) * 16;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n0 = t0 + 32 * wt + 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[a][j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[a][j][2]; }
            if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[a][j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[a][j][3]; }
        }
    }
}
