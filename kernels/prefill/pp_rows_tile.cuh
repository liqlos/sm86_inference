__device__ __forceinline__ uint4 sm86_rows_tile_permute(uint4 u) {
    return make_uint4(__byte_perm(u.x, u.y, 0x5410), __byte_perm(u.x, u.y, 0x7632),
                      __byte_perm(u.z, u.w, 0x5410), __byte_perm(u.z, u.w, 0x7632));
}

__global__ void sm86_rows_tile_repack(uint4* q, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) q[i] = sm86_rows_tile_permute(q[i]);
}

__global__ void sm86_w4_to_rows_tile_kernel(const uint32_t* __restrict__ src, int N, int K, uint8_t* __restrict__ q) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * K / 8) return;
    const int j = idx & 3, lane = (idx >> 2) & 31;
    const size_t chunk_id = idx >> 7;
    const int chunks = K >> 6;
    const int r = chunk_id / chunks, c = chunk_id % chunks;
    const int g = lane >> 2, t = lane & 3;
    const int k0 = c * 64 + j * 16 + 2 * t;
    const int row0 = r * 16 + g;
    const uint32_t v = src[idx];
    const int dr[8] = {0, 8, 0, 8, 0, 8, 0, 8}, dk[8] = {0, 0, 8, 8, 1, 1, 9, 9};
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int row = row0 + dr[n], kk = k0 + dk[n];
        const int rt = row >> 4, rr = row & 15;
        const int ks = kk >> 4, col = kk & 15;
        const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
        const int ln = (rr & 7) * 4 + tq;
        const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
        const size_t base = (((size_t)rt * (K >> 5) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8;
        q[base + ((ai & ~6) | ((ai & 2) << 1) | ((ai & 4) >> 1))] = (uint8_t)(int8_t)((int)((v >> (4 * n)) & 15u) - 8);
    }
}

template <int KFixed>
__global__ void __launch_bounds__(256, 1) sm86_rows_tile(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                   const int8_t* __restrict__ xq, const float2* __restrict__ xsc,
                                                   float* __restrict__ y, int ldy, int m) {
    constexpr int TA = 4, NB = 128, NST = RM_NST;
    extern __shared__ __align__(16) unsigned char rq_smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int wn = warp & 1, wt = warp >> 1;
    const int t0 = blockIdx.x * RQ_TB, nb0 = blockIdx.y * (NB / 16);
    static_assert(KFixed == 2048 || KFixed == 4096);
    constexpr int nks = KFixed >> 7, gl = KFixed >> 5;
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(rq_smem);
    const unsigned wss0 = sm0 + NST * RM_STAGE;
    const unsigned bar0 = wss0 + NST * RM_WSS;
    if (threadIdx.x == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * b), "r"(256));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * (NST + b)), "r"(8));
        }
    const uint4* wsrc[TA];
    unsigned wdst[TA];
#pragma unroll
    for (int i = 0; i < TA; i++) {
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
    const bf16* wssrc = ws + (size_t)(nb0 + ((threadIdx.x - 240) >> 1)) * nks * 16 + 8 * (threadIdx.x & 1);
    __syncthreads();
    auto stage = [&](int ks, int slot) {
        const unsigned bo = (unsigned)(slot * RM_STAGE);
#pragma unroll
        for (int i = 0; i < TA; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wdst[i] + bo), "l"(wsrc[i] + ks * 128));
#pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xdst[i] + bo), "l"(xsrc[i] + ks * 128));
        if (threadIdx.x < RQ_TB) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sdst + bo), "l"(ssrc + 2 * ks));
        if (threadIdx.x >= 240)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(wss0 + (unsigned)(slot * RM_WSS) + (threadIdx.x - 240) * 16),
                         "l"(wssrc + ks * 16));
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar0 + 8 * slot) : "memory");
    };
    float acc[TA][4][4];
#pragma unroll
    for (int a = 0; a < TA; a++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
    stage(0, 0);
    stage(1, 1);
    auto step = [&]<int B>(int ks, unsigned phase) {
        constexpr int prev = (B + 2) % NST;
        const int b = B;
        float sw0[TA], sw8[TA];
        rm_wait(bar0 + 8 * b, phase, 0);
        uint32_t ci[TA][4][4];
        const unsigned char* wsm = rq_smem + b * RM_STAGE;
        const unsigned char* xsm = wsm + NB * 128;
#pragma unroll
        for (int cp = 0; cp < 2; cp++) {
            uint32_t bx[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = 32 * wt + 8 * j + g, p = (cp * 4 + t4) ^ ((r & 1) << 2);
                const uint4 u = *reinterpret_cast<const uint4*>(xsm + r * 128 + p * 16);
                bx[j][0] = u.x; bx[j][1] = u.y; bx[j][2] = u.z; bx[j][3] = u.w;
            }
#pragma unroll
            for (int kb = 0; kb < 2; kb++) {
                uint32_t A[TA][4];
#pragma unroll
                for (int a = 0; a < TA; a++) {
                    const uint4 u = *reinterpret_cast<const uint4*>(wsm + ((size_t)(TA * wn + a) * 128 + (2 * cp + kb) * 32 + lane) * 16);
                    A[a][0] = u.x;
                    A[a][1] = u.y;
                    A[a][2] = u.z;
                    A[a][3] = u.w;
                }
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int a = 0; a < TA; a++) {
                        if (cp == 0 && kb == 0) q_mma_init(ci[a][j], A[a], bx[j][0], bx[j][1]);
                        else q_mma(ci[a][j], A[a], bx[j][2 * kb], bx[j][2 * kb + 1]);
                    }
            }
        }
        const float* ssm = reinterpret_cast<const float*>(xsm + RQ_TB * 128);
        {
            const bf16* wsm2 = reinterpret_cast<const bf16*>(rq_smem + NST * RM_STAGE + b * RM_WSS);
#pragma unroll
            for (int a = 0; a < TA; a++) {
                sw0[a] = __bfloat162float(wsm2[(TA * wn + a) * 16 + g]);
                sw8[a] = __bfloat162float(wsm2[(TA * wn + a) * 16 + g + 8]);
            }
        }
        float sx0[4], sx1[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 v = *reinterpret_cast<const float2*>(ssm + 32 * wt + 8 * j + 2 * t4);
            sx0[j] = v.x; sx1[j] = v.y;
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar0 + 8 * (NST + b)) : "memory");
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float m0 = -kQMagic * sx0[j], m1 = -kQMagic * sx1[j];
#pragma unroll
            for (int a = 0; a < TA; a++) {
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][0]), sx0[j], m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][1]), sx1[j], m1), sw0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][2]), sx0[j], m0), sw8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][3]), sx1[j], m1), sw8[a], acc[a][j][3]);
            }
        }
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
        const int T = nb0 + TA * wn + a;
        const int row0 = T * 16;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n0 = t0 + 32 * wt + 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[a][j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[a][j][2]; }
            if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[a][j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[a][j][3]; }
        }
    }
}

inline bool sm86_rows_tile_launch(const uint4* wq, const bf16* ws, int k, int n,
                                   const int8_t* xq, const float2* xsc, float* y, int ldy, int m, cudaStream_t st) {
    if ((k != 2048 && k != 4096) || n % 128 || m <= 0) return false;
    const dim3 grid((m + RQ_TB - 1) / RQ_TB, n / 128);
    if (k == 2048) sm86_rows_tile<2048><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
    else sm86_rows_tile<4096><<<grid, 256, RM_SMEM, st>>>(wq, ws, k, n, xq, xsc, y, ldy, m);
    return true;
}

inline void sm86_rows_tile_convert(const uint32_t* src, int n, int k, uint4* dst, cudaStream_t st) {
    const size_t words = (size_t)n * k / 8;
    sm86_w4_to_rows_tile_kernel<<<(unsigned)((words + 255) / 256), 256, 0, st>>>(src, n, k, reinterpret_cast<uint8_t*>(dst));
}
