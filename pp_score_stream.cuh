template<int Warps, int Columns, bool KeyFirst, bool Rotate, bool Flip, int Stream, int Blocks>
static __global__ void __launch_bounds__(Warps*32, Blocks) sm86_stream_mma(const bf16* __restrict__ ikb,
        const uint4* __restrict__ frag, const int* __restrict__ pos0, int lbmax, int m,
        float* __restrict__ scores, const int* __restrict__ kvb0) {
    static_assert(IDX_NH == 4 && IDX_HD == 128 && IDX_R == 4 && IDX_TOPB == 512);
    static_assert(Columns * 16 % (Warps * 32) == 0);
    const int b0 = (KeyFirst ? blockIdx.y : blockIdx.x) * Columns;
    const int r0 = (KeyFirst ? blockIdx.x : blockIdx.y) * (4 * Warps);
    const int pos = *pos0, nlbl = (pos + min(m,r0+4*Warps)) / IDX_R;
    if (nlbl <= IDX_TOPB || b0 >= nlbl) return;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane >> 2;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    extern __shared__ __align__(16) unsigned char frag_k[];
    constexpr int Pitch = Rotate ? 16 : 17;
    auto* sk = reinterpret_cast<uint4*>(frag_k);
#pragma unroll
    for (int i = tid; i < Columns * 16; i += Warps * 32) {
        const int b = i >> 4, c = i & 15;
        const int at = b * Pitch + (Rotate ? (c ^ (b & 7)) : c);
        const auto sh = (unsigned)__cvta_generic_to_shared(sk + at);
        const int bytes = b0 + b < min(nlbl,lbmax) ? 16 : 0;
        // A zero source size pads the tail of the last visible tile.
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
            "r"(sh), "l"(ikb + (size_t)b0*IDX_HD + i*8), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const int u = r0 / 4 + warp, ra = 4 * u + (Flip ? ((lane >> 1) & 1) : (g >> 2)), rb = ra + 2;
    const uint4* fq = frag + ((u * 4 < m ? u : 0) * 16 * 32 + lane);
    const int na = (pos + ra + 1) / IDX_R, nb = (pos + rb + 1) / IDX_R;
    const int enda = na > IDX_TOPB && ra < m ? na : 0, endb = nb > IDX_TOPB && rb < m ? nb : 0;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const float rs = rsqrtf(float(IDX_HD));
    constexpr int Tiles = Columns / 16;
    // Keep the partial scores live across K instead of all 64 query registers.
    float acc[Tiles][2][4] = {};
    auto step = [&](int kg, int kk, const uint4& hi, const uint4& lo) {
        auto& c = acc[kg];
        const int row = kg * 16 + (Flip ? (lane & 15) : (lane & 7) + ((lane >> 4) << 3));
        const int col = 2 * kk + (Flip ? lane >> 4 : ((lane >> 3) & 1));
        uint32_t b[4];
        ta_ldsm4(b, sk + row * Pitch + (Rotate ? (col ^ (lane & 7)) : col));
        const uint32_t* h = reinterpret_cast<const uint32_t*>(&hi);
        const uint32_t* l = reinterpret_cast<const uint32_t*>(&lo);
        if constexpr (Flip) {
            mma_bf(c[0], b, h[0], h[2]);
            mma_bf(c[1], b, h[1], h[3]);
            mma_bf(c[0], b, l[0], l[2]);
            mma_bf(c[1], b, l[1], l[3]);
        } else {
            mma_bf(c[0], h, b[0], b[1]);
            mma_bf(c[1], h, b[2], b[3]);
            mma_bf(c[0], l, b[0], b[1]);
            mma_bf(c[1], l, b[2], b[3]);
        }
    };
#pragma unroll Stream
    for (int kk = 0; kk < 8; ++kk) {
        const uint4 hi = __ldg(fq + 64 * kk), lo = __ldg(fq + 64 * kk + 32);
#pragma unroll
        for (int kg = 0; kg < Tiles; ++kg) step(kg,kk,hi,lo);
    }
#pragma unroll
    for (int kg = 0; kg < Tiles; ++kg) {
        auto& c = acc[kg];
        if constexpr (Flip) {
            // With K in fragment A, adjacent heads share a lane. Keep
            // (h0+h1)+(h2+h3) but exchange just the second partial sum.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = fmaxf(c[j][2 * e], 0.f) + fmaxf(c[j][2 * e + 1], 0.f);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    const int i = b0 + 16 * kg + 8 * e + g;
                    if (!(lane & 1) && i < (j ? endb : enda))
                        scores[(size_t)(j ? rb : ra) * lbmax + i] = v * rs;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = fmaxf(c[j][e],0.f);
                    v += __shfl_xor_sync(0xffffffffu,v,4);
                    v += __shfl_xor_sync(0xffffffffu,v,8);
                    c[j][e] = v * rs;
                }
            if (!(g & 3)) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = b0 + 16 * kg + 8 * j + 2 * (lane & 3);
                    if (i < enda) scores[(size_t)ra*lbmax+i] = c[j][0];
                    if (i+1 < enda) scores[(size_t)ra*lbmax+i+1] = c[j][1];
                    if (i < endb) scores[(size_t)rb*lbmax+i] = c[j][2];
                    if (i+1 < endb) scores[(size_t)rb*lbmax+i+1] = c[j][3];
                }
            }
        }
    }
}

static void sm86_score_stream(int mode, const bf16* ikb, const float* iq, const int* pos,
        int lbmax, int m, float* scores, const int* base, uint4* frag, cudaStream_t st) {
    sm86_pp_qfrag<<<dim3((m+31)/32,8),256,0,st>>>(iq,m,frag);
    auto run = [&]<int W,int C,bool KF,bool R,bool F,int S,int N>() {
        const int nx = (lbmax+C-1)/C, ny = (m+4*W-1)/(4*W);
        const dim3 grid = KF ? dim3(ny,nx) : dim3(nx,ny);
        sm86_stream_mma<W,C,KF,R,F,S,N><<<grid,32*W,C*(R ? 16 : 17)*16,st>>>(ikb,frag,pos,lbmax,m,scores,base);
    };
    if (mode == 39) run.template operator()<8,128,true,true,true,8,2>();
#ifdef SM86_SCORE_SWEEP
    if (mode == 23) run.template operator()<8,64,false,true,false,8,3>();
    if (mode == 24) run.template operator()<8,64,true,true,false,8,3>();
    if (mode == 25) run.template operator()<8,64,true,true,true,8,3>();
    if (mode == 26) run.template operator()<8,64,true,true,false,2,4>();
    if (mode == 27) run.template operator()<8,64,true,true,true,4,4>();
    if (mode == 28) run.template operator()<12,96,true,true,false,8,2>();
    if (mode == 29) run.template operator()<12,96,true,true,true,8,2>();
    if (mode == 30) run.template operator()<8,96,true,true,false,8,3>();
    if (mode == 31) run.template operator()<8,80,true,true,false,8,3>();
    if (mode == 32) run.template operator()<8,48,true,true,false,8,4>();
    if (mode == 33) run.template operator()<8,96,true,true,true,8,3>();
    if (mode == 34) run.template operator()<8,96,true,true,true,8,2>();
    if (mode == 35) run.template operator()<8,96,true,true,false,8,2>();
    if (mode == 36) run.template operator()<8,96,true,true,true,2,3>();
    if (mode == 37) run.template operator()<8,80,true,true,true,8,3>();
    if (mode == 38) run.template operator()<8,112,true,true,true,8,2>();
    if (mode == 40) run.template operator()<8,128,true,true,false,8,2>();
    if (mode == 41) run.template operator()<8,128,false,true,true,8,2>();
    if (mode == 42) run.template operator()<8,128,false,true,false,8,2>();
    if (mode == 43) run.template operator()<8,96,false,true,true,8,3>();
    if (mode == 44) run.template operator()<8,96,false,true,false,8,3>();
#endif
}
