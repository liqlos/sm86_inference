template <int KFixed, int WN = 4, int Stripe = 0, bool Packed = false, int Skew = 0>
__global__ void __launch_bounds__(256, 1) sm86_rows_tile(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                       const int8_t* __restrict__ xq, const float2* __restrict__ xsc,
                                                       float* __restrict__ y, int ldy, int m) {
    static_assert(KFixed == 2048 || KFixed == 4096);
    static_assert(WN == 2 || WN == 4);
    constexpr int TA = 8 / WN, J = 2 * WN, NB = 128, NST = RM_NST;
    constexpr int nks = KFixed >> 7, gl = KFixed >> 5;
    extern __shared__ __align__(16) unsigned char rq_smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int wn = warp % WN, wt = warp / WN;
    int tx = blockIdx.x, ny = blockIdx.y;
    if constexpr (Stripe) {
        // Enumerate a band of activation tiles before moving to the next band.
        const unsigned ordinal = blockIdx.y * gridDim.x + blockIdx.x;
        const unsigned span = Stripe * gridDim.y, group = ordinal / span;
        const unsigned first = group * Stripe, inside = ordinal - group * span;
        const unsigned width = min((unsigned)Stripe, gridDim.x - first);
        tx = first + inside % width;
        ny = inside / width;
    }
    if constexpr (Skew) tx = (tx + Skew * ny) % gridDim.x;
    const int t0 = tx * RQ_TB, nb0 = ny * (NB / 16);
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(rq_smem);
    const unsigned wss0 = sm0 + NST * RM_STAGE;
    const unsigned bar0 = wss0 + NST * RM_WSS;
    if (threadIdx.x == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * b), "r"(256));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * (NST + b)), "r"(256/32));
        }
    const uint4* wsrc[4];
    unsigned wdst[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int pc = threadIdx.x + 256 * i, T = nb0 + (pc >> 7);
        wsrc[i] = wq + (size_t)T * gl * 32 + (pc & 127);
        wdst[i] = sm0 + pc * 16;
    }
    const int8_t* xsrc[4];
    unsigned xdst[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int pc = threadIdx.x + 256 * i, r = pc >> 3, p = pc & 7, t = min(t0 + r, m - 1);
        xsrc[i] = xq + (size_t)t * K + p * 16;
        xdst[i] = sm0 + NB * 128 + r * 128 + ((p ^ ((r & 1) << 2)) * 16);
    }
    const float* ssrc = reinterpret_cast<const float*>(xsc + (size_t)min(t0 + (int)(threadIdx.x & 127), m - 1) * nks);
    const unsigned sdst = sm0 + NB * 128 + RQ_TB * 128 + (threadIdx.x & 127) * 4;
    const bf16* wssrc = ws + (size_t)(nb0 + ((threadIdx.x - (256 - 16)) >> 1)) * nks * 16 + 8 * (threadIdx.x & 1);
    __syncthreads();
    auto stage = [&](int ks, int slot) {
        const unsigned bo = (unsigned)(slot * RM_STAGE);
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wdst[i] + bo), "l"(wsrc[i] + ks * 128));
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xdst[i] + bo), "l"(xsrc[i] + ks * 128));
        if (threadIdx.x < RQ_TB) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sdst + bo), "l"(ssrc + 2 * ks));
        if (threadIdx.x >= 256 - 16)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(wss0 + (unsigned)(slot * RM_WSS) + (threadIdx.x - (256 - 16)) * 16),
                         "l"(wssrc + ks * 16));
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar0 + 8 * slot) : "memory");
    };
    float acc[TA][J][4] = {};
    stage(0, 0);
    stage(1, 1);
    auto step = [&]<int B>(int ks, unsigned phase) {
        constexpr int prev = (B + 2) % NST;
        rm_wait(bar0 + 8 * B, phase, 0);
        const unsigned char* wsm = rq_smem + B * RM_STAGE;
        const unsigned char* xsm = wsm + NB * 128;
        const float* ssm = reinterpret_cast<const float*>(xsm + RQ_TB * 128);
        const bf16* wsm2 = reinterpret_cast<const bf16*>(rq_smem + NST * RM_STAGE + B * RM_WSS);
        float sw0[TA], sw8[TA];
        uint32_t A[TA][4][4];
#pragma unroll
        for (int a = 0; a < TA; a++) {
            sw0[a] = __bfloat162float(wsm2[(TA * wn + a) * 16 + g]);
            sw8[a] = __bfloat162float(wsm2[(TA * wn + a) * 16 + g + 8]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint4 u = *reinterpret_cast<const uint4*>(wsm + ((size_t)(TA * wn + a) * 128 + q * 32 + lane) * 16);
                if constexpr (Packed) {
                    A[a][q][0] = u.x; A[a][q][1] = u.y;
                    A[a][q][2] = u.z; A[a][q][3] = u.w;
                    continue;
                }
                A[a][q][0] = __byte_perm(u.x, u.y, 0x5410);
                A[a][q][1] = __byte_perm(u.x, u.y, 0x7632);
                A[a][q][2] = __byte_perm(u.z, u.w, 0x5410);
                A[a][q][3] = __byte_perm(u.z, u.w, 0x7632);
            }
        }
#pragma unroll
        for (int j = 0; j < J; j++) {
            uint4 bx[2];
#pragma unroll
            for (int cp = 0; cp < 2; cp++) {
                const int r = (8 * J) * wt + 8 * j + g, p = (cp * 4 + t4) ^ ((r & 1) << 2);
                bx[cp] = *reinterpret_cast<const uint4*>(xsm + r * 128 + p * 16);
            }
            const float2 sx = *reinterpret_cast<const float2*>(ssm + (8 * J) * wt + 8 * j + 2 * t4);
            const float m0 = -kQMagic * sx.x, m1 = -kQMagic * sx.y;
#pragma unroll
            for (int a = 0; a < TA; a++) {
                uint32_t ci[4];
                q_mma_init(ci, A[a][0], bx[0].x, bx[0].y);
                q_mma(ci, A[a][1], bx[0].z, bx[0].w);
                q_mma(ci, A[a][2], bx[1].x, bx[1].y);
                q_mma(ci, A[a][3], bx[1].z, bx[1].w);
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[0]), sx.x, m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[1]), sx.y, m1), sw0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[2]), sx.x, m0), sw8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[3]), sx.y, m1), sw8[a], acc[a][j][3]);
            }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (NST + B)) : "memory");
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
    for (int a = 0; a < TA; a++) {
        const int row0 = (nb0 + TA * wn + a) * 16;
#pragma unroll
        for (int j = 0; j < J; j++) {
            const int n0 = t0 + (8 * J) * wt + 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[a][j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[a][j][2]; }
            if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[a][j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[a][j][3]; }
        }
    }
}

inline bool sm86_rows_tile_launch(int mode, const uint4* wq, const bf16* ws, int k, int n,
                                  const int8_t* xq, const float2* xsc, float* y, int ldy, int m, cudaStream_t st) {
    if ((mode != 1 && mode != 2) || (k != 2048 && k != 4096) || n % 128 || m <= 0) return false;
    const dim3 grid((m + 127) / 128, n / 128);
    if (k == 2048) {
        if (mode == 1) sm86_rows_tile<2048, 4><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
        else sm86_rows_tile<2048, 2><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
    } else {
        if (mode == 1) sm86_rows_tile<4096, 4><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
        else sm86_rows_tile<4096, 2><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
    }
    return true;
}
