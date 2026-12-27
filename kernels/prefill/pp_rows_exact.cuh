// Transposed MMA. Keep the original K-group fold and the original W/X layouts.
template <int KFixed>
__global__ void __launch_bounds__(256, 1) sm86_rows_exact(
    const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
    const int8_t* __restrict__ xq, const float2* __restrict__ xsc,
    float* __restrict__ y, int ldy, int m) {
    static_assert(KFixed == 2048 || KFixed == 4096);
    constexpr int nks = KFixed / 128, gl = KFixed / 32, NST = RM_NST;
    extern __shared__ __align__(16) unsigned char re_smem[];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int wn = (tid >> 5) & 3, wt = (tid >> 5) >> 2;
    const int t0 = blockIdx.x * RQ_TB, nb0 = blockIdx.y * 8;
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(re_smem);
    const unsigned wss0 = sm0 + NST * RM_STAGE, bar0 = wss0 + NST * RM_WSS;
    if (tid == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * b), "r"(256));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * (NST + b)), "r"(8));
        }
    const uint4* wsrc[4];
    unsigned wdst[4], xdst[4];
    const int8_t* xsrc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int pc = tid + 256 * i, T = nb0 + (pc >> 7), r = pc >> 3, p = pc & 7;
        wsrc[i] = wq + (size_t)T * gl * 32 + (pc & 127);
        wdst[i] = sm0 + pc * 16;
        xsrc[i] = xq + (size_t)min(t0 + r, m - 1) * K + p * 16;
        xdst[i] = sm0 + 128 * 128 + r * 128 + (p ^ ((r & 1) << 2)) * 16;
    }
    const float* ssrc = reinterpret_cast<const float*>(xsc + (size_t)min(t0 + (tid & 127), m - 1) * nks);
    const unsigned sdst = sm0 + 128 * 128 + RQ_TB * 128 + (tid & 127) * 4;
    const bf16* wssrc = ws + (size_t)(nb0 + ((tid - 240) >> 1)) * nks * 16 + 8 * (tid & 1);
    __syncthreads();
    auto stage = [&](int ks, int slot) {
        const unsigned bo = slot * RM_STAGE;
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wdst[i] + bo), "l"(wsrc[i] + ks * 128));
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xdst[i] + bo), "l"(xsrc[i] + ks * 128));
        if (tid < RQ_TB) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sdst + bo), "l"(ssrc + 2 * ks));
        if (tid >= 240)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(wss0 + slot * unsigned(RM_WSS) + (tid - 240) * 16),
                         "l"(wssrc + ks * 16));
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar0 + 8 * slot) : "memory");
    };
    float acc[4][4][4] = {};
    stage(0, 0);
    stage(1, 1);
    auto step = [&]<int B>(int ks, unsigned phase) {
        constexpr int prev = (B + 2) % NST;
        const unsigned char* wsm = re_smem + B * RM_STAGE;
        const unsigned char* xsm = wsm + 128 * 128;
        const float* ssm = reinterpret_cast<const float*>(xsm + RQ_TB * 128);
        const bf16* wsm2 = reinterpret_cast<const bf16*>(re_smem + NST * RM_STAGE + B * RM_WSS);
        rm_wait(bar0 + 8 * B, phase, 0);
        uint32_t wb[2][4][2][2];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint4 u = *reinterpret_cast<const uint4*>(wsm + ((size_t)(2 * wn + a) * 128 + q * 32 + lane) * 16);
                wb[a][q][0][0] = __byte_perm(u.x, u.y, 0x5410);
                wb[a][q][1][0] = __byte_perm(u.x, u.y, 0x7632);
                wb[a][q][0][1] = __byte_perm(u.z, u.w, 0x5410);
                wb[a][q][1][1] = __byte_perm(u.z, u.w, 0x7632);
            }
        float sw0[4], sw1[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
            const int o = (2 * wn + a / 2) * 16 + (a & 1) * 8 + 2 * t4;
            sw0[a] = __bfloat162float(wsm2[o]);
            sw1[a] = __bfloat162float(wsm2[o + 1]);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int r = 64 * wt + 16 * j + g;
            uint4 bx[2][2];
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int cp = 0; cp < 2; cp++) {
                    const int r = 64 * wt + 16 * j + g + 8 * h, p = (cp * 4 + t4) ^ ((r & 1) << 2);
                    bx[h][cp] = *reinterpret_cast<const uint4*>(xsm + r * 128 + p * 16);
                }
            const float sx0 = ssm[r], sx1 = ssm[r + 8];
            const float m0 = -kQMagic * sx0, m1 = -kQMagic * sx1;
#pragma unroll
            for (int a = 0; a < 4; a++) {
                uint32_t ci[4], av[4];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const uint4 u = bx[0][q >> 1], v = bx[1][q >> 1];
                    av[0] = (q & 1) ? u.z : u.x;
                    av[1] = (q & 1) ? v.z : v.x;
                    av[2] = (q & 1) ? u.w : u.y;
                    av[3] = (q & 1) ? v.w : v.y;
                    if (q == 0) q_mma_init(ci, av, wb[a / 2][q][a & 1][0], wb[a / 2][q][a & 1][1]);
                    else q_mma(ci, av, wb[a / 2][q][a & 1][0], wb[a / 2][q][a & 1][1]);
                }
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[0]), sx0, m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[1]), sx0, m0), sw1[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[2]), sx1, m1), sw0[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[3]), sx1, m1), sw1[a], acc[a][j][3]);
            }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar0 + 8 * (NST + B)) : "memory");
        if (ks + 2 < nks) {
            if (ks != 0) rm_wait(bar0 + 8 * (NST + prev), phase ^ unsigned(B == 0), 0);
            stage(ks + 2, prev);
        }
    };
    int ks = 0;
    for (; ks + 2 < nks; ks += 3) {
        const unsigned phase = (ks / 3) & 1;
        step.template operator()<0>(ks, phase);
        step.template operator()<1>(ks + 1, phase);
        step.template operator()<2>(ks + 2, phase);
    }
    if constexpr (nks % 3 >= 1) step.template operator()<0>(ks, (ks / 3) & 1);
    if constexpr (nks % 3 >= 2) step.template operator()<1>(ks + 1, (ks / 3) & 1);
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int r = t0 + 64 * wt + 16 * j + g;
            const int c = nb0 * 16 + 32 * wn + 8 * a + 2 * t4;
            if (r < m) { y[(size_t)r * ldy + c] = acc[a][j][0]; y[(size_t)r * ldy + c + 1] = acc[a][j][1]; }
            if (r + 8 < m) { y[(size_t)(r + 8) * ldy + c] = acc[a][j][2]; y[(size_t)(r + 8) * ldy + c + 1] = acc[a][j][3]; }
        }
}
