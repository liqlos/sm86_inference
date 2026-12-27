#include "pp_rows_producer.cuh"

template <int KFixed, int WN = 4, int Stripe = 0, bool Packed = false, int Skew = 0, int Loaders = 0, int Backoff = 0, int Shape = 0, int Pad = 0, int Pipe = 0, int Mix = 0>
__global__ void __launch_bounds__(256 + Loaders*32, Shape && Shape <= 2 ? 2 : 1) sm86_rows_tile(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                       const int8_t* __restrict__ xq, const float2* __restrict__ xsc,
                                                       float* __restrict__ y, int ldy, int m) {
    static_assert(KFixed == 2048 || KFixed == 4096);
    static_assert(WN == 2 || WN == 4);
    static_assert(!Shape || !Loaders);
    static_assert(!Pipe || (!Shape && !Loaders && RM_NST == 3));
    constexpr int TB = Shape & 1 ? 64 : 128, NB = Shape && !(Shape & 1) ? 64 : 128;
    constexpr int TA = NB / (16 * WN), J = TB * WN / 64, NST = Shape ? 2 : RM_NST;
    constexpr int Stage = (TB + NB) * 128 + TB * 4, Scale = NB * 2;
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
    const int offset = tx * TB;
    const int t0 = Pad == 3 ? min(offset, max(0,m-TB)) : offset, nb0 = ny * (NB / 16);
    auto src = [&](int row) {
        if constexpr (Pad == 1 || Pad == 3) return row < m ? row : (m >= TB ? row - TB : row % m);
        return min(row,m-1);
    };
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(rq_smem);
    const unsigned wss0 = sm0 + NST * Stage;
    const unsigned bar0 = wss0 + NST * Scale;
    constexpr int Producers = Loaders ? 32*Loaders : 256;
    if (!Shape && !Pipe && threadIdx.x == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * b), "r"(Producers));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar0 + 8 * (NST + b)), "r"(256/32));
        }
    if constexpr (Loaders) {
        __syncthreads();
        if (warp >= 8) {
            sm86_stage_row_bands<KFixed,Producers,Backoff>(sm0,wq,ws,nb0,xq,xsc,t0,m);
            return;
        }
    }
    const uint4* wsrc[NB/32];
    unsigned wdst[NB/32];
#pragma unroll
    for (int i = 0; i < NB/32; i++) {
        const int pc = threadIdx.x + 256 * i, T = nb0 + (pc >> 7);
        wsrc[i] = wq + (size_t)T * gl * 32 + (pc & 127);
        wdst[i] = sm0 + pc * 16;
    }
    const int8_t* xsrc[TB/32];
    unsigned xdst[TB/32];
#pragma unroll
    for (int i = 0; i < TB/32; i++) {
        const int pc = threadIdx.x + 256 * i, r = pc >> 3, p = pc & 7, t = Pad == 4 ? min(t0+r,m-1) : src(t0+r);
        xsrc[i] = xq + (size_t)t * K + p * 16;
        xdst[i] = sm0 + NB * 128 + r * 128 + ((p ^ ((r & 1) << 2)) * 16);
    }
    const int sr = t0 + (threadIdx.x & (TB-1));
    const float* ssrc = reinterpret_cast<const float*>(xsc + (size_t)src(sr) * nks);
    const unsigned sdst = sm0 + NB * 128 + TB * 128 + (threadIdx.x & (TB-1)) * 4;
    const bf16* wssrc = ws + (size_t)(nb0 + ((threadIdx.x - (256 - NB/8)) >> 1)) * nks * 16 + 8 * (threadIdx.x & 1);
    if constexpr (!Loaders && !Shape && !Pipe) __syncthreads();
    auto stage = [&](int ks, int slot) {
        const unsigned bo = (unsigned)(slot * Stage);
#pragma unroll
        for (int i = 0; i < NB/32; i++)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wdst[i] + bo), "l"(wsrc[i] + ks * 128));
#pragma unroll
        for (int i = 0; i < TB/32; i++) {
            if constexpr (Pad == 2 || Pad == 5)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                    "r"(xdst[i] + bo), "l"(xsrc[i] + ks * 128), "r"(t0 + int(threadIdx.x/8) + i*32 < m ? 16 : 0));
            else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xdst[i] + bo), "l"(xsrc[i] + ks * 128));
        }
        if (threadIdx.x < TB) {
            if constexpr (Pad == 2 || Pad == 4)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
                    "r"(sdst + bo), "l"(ssrc + 2 * ks), "r"(sr < m ? 4 : 0));
            else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sdst + bo), "l"(ssrc + 2 * ks));
        }
        if (threadIdx.x >= 256 - NB/8)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(wss0 + (unsigned)(slot * Scale) + (threadIdx.x - (256 - NB/8)) * 16),
                         "l"(wssrc + ks * 16));
        if constexpr (Shape || Pipe) asm volatile("cp.async.commit_group;" ::: "memory");
        else asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar0 + 8 * slot) : "memory");
    };
    float acc[TA][J][4] = {};
    if constexpr (!Loaders) { stage(0, 0); stage(1, 1); }
    auto step = [&]<int B>(int ks, unsigned phase) {
        constexpr int prev = (B + 2) % NST;
        auto next = [&]() {
            if (ks + 2 < nks) stage(ks + 2, prev);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if constexpr (Shape || Pipe) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        } else rm_wait(bar0 + 8 * B, phase, Backoff);
        // The CTA barrier for k also retires all readers of k-1. Its
        // slot in the three-stage ring is now free to receive k+2.
        if constexpr (Pipe == 1) next();
        const unsigned char* wsm = rq_smem + B * Stage;
        const unsigned char* xsm = wsm + NB * 128;
        const float* ssm = reinterpret_cast<const float*>(xsm + TB * 128);
        const bf16* wsm2 = reinterpret_cast<const bf16*>(rq_smem + NST * Stage + B * Scale);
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
        if constexpr (Pipe == 2) next();
#pragma unroll
        for (int j = 0; j < J; j++) {
            if constexpr (Pipe == 3) if (j == J/2) next();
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
                if constexpr (Mix > 0) if (j >= Mix)
                    asm volatile("" : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3]) :
                        "f"(acc[a][j-Mix][0]) : "memory");
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[0]), sx.x, m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[1]), sx.y, m1), sw0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[2]), sx.x, m0), sw8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[3]), sx.y, m1), sw8[a], acc[a][j][3]);
            }
        }
        if constexpr (Pipe) {
            if constexpr (Pipe == 4) next();
            return;
        }
        if constexpr (Shape) {
            __syncthreads();
            if (ks + 2 < nks) stage(ks + 2, B);
            else asm volatile("cp.async.commit_group;" ::: "memory");
            return;
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8 * (NST + B)) : "memory");
        if (!Loaders && ks + 2 < nks) {
            if (ks != 0) rm_wait(bar0 + 8 * (NST + prev), phase ^ unsigned(B == 0), 0);
            stage(ks + 2, prev);
        }
    };
    int ks = 0;
    if constexpr (Shape) {
        for (; ks < nks; ks += 2) {
            step.template operator()<0>(ks, 0);
            step.template operator()<1>(ks + 1, 0);
        }
    } else {
        for (; ks + 2 < nks; ks += 3) {
            const unsigned phase = (ks / 3) & 1;
            step.template operator()<0>(ks, phase);
            step.template operator()<1>(ks + 1, phase);
            step.template operator()<2>(ks + 2, phase);
        }
        if constexpr (nks % 3 >= 1) step.template operator()<0>(ks, (ks / 3) & 1);
        if constexpr (nks % 3 >= 2) step.template operator()<1>(ks + 1, (ks / 3) & 1);
    }
#pragma unroll
    for (int a = 0; a < TA; a++) {
        const int row0 = (nb0 + TA * wn + a) * 16;
#pragma unroll
        for (int j = 0; j < J; j++) {
            const int n0 = t0 + (8 * J) * wt + 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m && (Pad != 3 || n0 >= offset)) { y[(size_t)n0 * ldy + row0 + g] = acc[a][j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[a][j][2]; }
            if (n1 < m && (Pad != 3 || n1 >= offset)) { y[(size_t)n1 * ldy + row0 + g] = acc[a][j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[a][j][3]; }
        }
    }
}

inline bool sm86_rows_tile_launch(int mode, const uint4* wq, const bf16* ws, int k, int n,
                                  const int8_t* xq, const float2* xsc, float* y, int ldy, int m, cudaStream_t st) {
    if ((mode < 1 || mode > 3) || (k != 2048 && k != 4096) || n % 128 || m <= 0) return false;
    if (mode == 3) {
        const bool compact = m <= (k == 4096 ? 320 : 192);
        if (compact || (m < 2048 && m % 128)) {
            auto run = [&]<int K, bool Small>() {
                constexpr int tb = Small ? 64 : 128;
                constexpr int bytes = Small ? 2*(192*128 + 512) : RM_SMEM;
                static const bool ready = [] {
                    CUDA_CHECK(cudaFuncSetAttribute((sm86_rows_tile<K,4,Small?8:0,false,0,0,0,Small?1:0,Small?2:5>),
                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
                    return true;
                }();
                (void)ready;
                sm86_rows_tile<K,4,Small?8:0,false,0,0,0,Small?1:0,Small?2:5>
                    <<<dim3((m+tb-1)/tb,n/128),256,bytes,st>>>(wq,ws,k,n,xq,xsc,y,ldy,m);
            };
            if (k == 2048 && compact) run.template operator()<2048,true>();
            else if (k == 4096 && compact) run.template operator()<4096,true>();
            else if (k == 2048) run.template operator()<2048,false>();
            else run.template operator()<4096,false>();
            return true;
        }
        mode = 1;
    }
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
