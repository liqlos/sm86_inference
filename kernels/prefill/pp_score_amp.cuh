// Multiple query tiles per warp reuse each LDSM key fragment. Each output
// keeps the same BF16 high/low MMA sequence and head-reduction order as
// sm86_frag_mma<..., false>.
template<int Warps, int Rows, bool KeyFirst, bool Rotate>
static __global__ void __launch_bounds__(Warps*32) sm86_score_amp_mma(
        const bf16* __restrict__ ikb, const uint4* __restrict__ frag,
        const int* __restrict__ pos0, int lbmax, int m,
        float* __restrict__ scores, const int* __restrict__ kvb0) {
    static_assert(IDX_NH == 4 && IDX_HD == 128 && IDX_R == 4 && IDX_TOPB == 512);
    static_assert(Rows == 2 || Rows == 3 || Rows == 4);
    constexpr int Columns = 128, Pitch = Rotate ? 16 : 17;
    const int b0 = (KeyFirst ? blockIdx.y : blockIdx.x) * Columns;
    const int r0 = (KeyFirst ? blockIdx.x : blockIdx.y) * (4 * Warps * Rows);
    const int pos = *pos0, nlbl = (pos + min(m, r0 + 4*Warps*Rows)) / IDX_R;
    if (nlbl <= IDX_TOPB || b0 >= nlbl) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    extern __shared__ __align__(16) unsigned char amp_score_sm[];
    auto* sk = reinterpret_cast<uint4*>(amp_score_sm);
#pragma unroll
    for (int i = tid; i < Columns * 16; i += Warps * 32) {
        const int b = i >> 4, c = i & 15;
        const int at = b * Pitch + (Rotate ? (c ^ (b & 7)) : c);
        const auto sh = (unsigned)__cvta_generic_to_shared(sk + at);
        const int bytes = b0 + b < min(nlbl, lbmax) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
            "r"(sh), "l"(ikb + (size_t)b0*IDX_HD + i*8), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    uint4 q[Rows][16];
    int ra[Rows], rb[Rows], enda[Rows], endb[Rows];
#pragma unroll
    for (int z = 0; z < Rows; ++z) {
        const int u = r0/4 + warp*Rows + z;
        ra[z] = 4*u + (g >> 2);
        rb[z] = ra[z] + 2;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
            q[z][kk] = __ldg(frag + (((u*4 < m) ? u : 0)*16 + kk)*32 + lane);
        const int na = (pos + ra[z] + 1) / IDX_R, nb = (pos + rb[z] + 1) / IDX_R;
        enda[z] = na > IDX_TOPB && ra[z] < m ? na : 0;
        endb[z] = nb > IDX_TOPB && rb[z] < m ? nb : 0;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const float rs = rsqrtf(float(IDX_HD));
#pragma unroll 2
    for (int kg = 0; kg < Columns/16; ++kg) {
        float c[Rows][2][4] = {};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int row = kg*16 + (lane & 7) + ((lane >> 4) << 3);
            const int col = 2*kk + ((lane >> 3) & 1);
            uint32_t b[4];
            ta_ldsm4(b, sk + row*Pitch + (Rotate ? (col ^ (lane & 7)) : col));
#pragma unroll
            for (int z = 0; z < Rows; ++z) {
                const uint32_t* h = reinterpret_cast<const uint32_t*>(&q[z][2*kk]);
                const uint32_t* l = reinterpret_cast<const uint32_t*>(&q[z][2*kk+1]);
                mma_bf(c[z][0], h, b[0], b[1]);
                mma_bf(c[z][1], h, b[2], b[3]);
                mma_bf(c[z][0], l, b[0], b[1]);
                mma_bf(c[z][1], l, b[2], b[3]);
            }
        }
#pragma unroll
        for (int z = 0; z < Rows; ++z) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = fmaxf(c[z][j][e], 0.f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    c[z][j][e] = v * rs;
                }
            if (!(g & 3)) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = b0 + 16*kg + 8*j + 2*(lane & 3);
                    if (i < enda[z]) scores[(size_t)ra[z]*lbmax+i] = c[z][j][0];
                    if (i+1 < enda[z]) scores[(size_t)ra[z]*lbmax+i+1] = c[z][j][1];
                    if (i < endb[z]) scores[(size_t)rb[z]*lbmax+i] = c[z][j][2];
                    if (i+1 < endb[z]) scores[(size_t)rb[z]*lbmax+i+1] = c[z][j][3];
                }
            }
        }
    }
}

static void sm86_score_amp(int mode, const bf16* ikb, const float* iq, const int* pos,
        int lbmax, int m, float* scores, const int* base, uint4* frag, cudaStream_t st) {
    sm86_pp_qfrag<<<dim3((m+31)/32,8),256,0,st>>>(iq,m,frag);
    auto run = [&]<int W,int R,bool KF,bool Rot>() {
        const int nx = (lbmax+127)/128, ny = (m+4*W*R-1)/(4*W*R);
        const dim3 grid = KF ? dim3(ny,nx) : dim3(nx,ny);
        sm86_score_amp_mma<W,R,KF,Rot><<<grid,32*W,128*(Rot ? 16 : 17)*16,st>>>(
            ikb,frag,pos,lbmax,m,scores,base);
    };
    if (mode == 1) run.template operator()<4,2,false,false>();
    if (mode == 2) run.template operator()<4,2,false,true>();
    if (mode == 3) run.template operator()<4,2,true,true>();
    if (mode == 4) run.template operator()<8,2,false,false>();
    if (mode == 5) run.template operator()<8,2,false,true>();
    if (mode == 6) run.template operator()<4,3,false,false>();
    if (mode == 7) run.template operator()<4,3,false,true>();
    if (mode == 8) run.template operator()<4,4,false,true>();
    if (mode == 9) run.template operator()<2,2,false,true>();
}
