// The eighth partial sum includes one KF4 group followed by the four
// INT8 groups. Produce their MMA fragments in parallel. The eight FP32
// scale operations must still extend the KF4 value in order.
template<int Extra, int Depth, bool Join, int Blocks>
static __global__ void __launch_bounds__((8+Extra-Join)*32, Blocks)
sm86_dn_parallel(const MoeJob* __restrict__ jobs, const __half* __restrict__ act, float* __restrict__ out) {
    constexpr int First = 8 - Join;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 2;
    __shared__ float part[8][16], factors[4][16], h16[8][16];
    if (warp < 8) {
        const int base = warp * 36 / 8, size = warp == 7 ? 1 : 4 + (warp & 1);
        float sum[4] = {};
        single_span<false,Depth,false>(jobs,act,base,size,0,sum);
        if (!(lane & 3)) {
            part[warp][g] = sum[0];
            part[warp][g+8] = sum[2];
        }
    }
    if (warp >= First) {
        constexpr int Span = 4 / Extra;
        Fragment<true> f[Span];
#pragma unroll
        for (int i = 0; i < Span; i++) {
            const int j = 32 + (warp - First) * Span + i;
            f[i].load(jobs[j],act + j*MAXM*GRP,blockIdx.x,lane);
        }
#pragma unroll
        for (int i = 0; i < Span; i++) {
            const int j = (warp - First) * Span + i;
            if (!(lane & 3)) {
                factors[j][g] = f[i].s0;
                factors[j][g+8] = f[i].s8;
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                unsigned h[2] = {};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint4 w = f[i].w[2*c + k/2], x = f[i].x[2*c + k/2];
                    unsigned a[4];
                    xh_dequant_w8(k & 1 ? w.z : w.x,k & 1 ? w.w : w.y,a);
                    xh_mma(h,a,k & 1 ? x.z : x.x,k & 1 ? x.w : x.y);
                }
                if (!(lane & 3)) {
                    h16[2*j+c][g] = __half2float(__ushort_as_half(h[0]));
                    h16[2*j+c][g+8] = __half2float(__ushort_as_half(h[1]));
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x >= 16) return;
    float v = part[0][lane], last = part[7][lane];
#pragma unroll
    for (int i = 1; i < 7; i++) v += part[i][lane];
#pragma unroll
    for (int i = 0; i < 8; i++) last = __fmaf_rn(h16[i][lane],factors[i/2][lane],last);
    out[blockIdx.x*16 + lane] = (v + last) + 0.f;
}

static void sm86_down_parallel(int mode, const MoeJob* j, const __half* x, float* o, cudaStream_t st) {
    auto run = [&]<int E, int D, bool Join, int B>() {
        sm86_dn_parallel<E,D,Join,B><<<128,32*(8+E-Join),0,st>>>(j,x,o);
    };
    if (mode == 33) run.template operator()<2,2,false,2>();
    if (mode == 34) run.template operator()<4,2,false,2>();
    if (mode == 35) run.template operator()<2,2,true,2>();
    if (mode == 36) run.template operator()<4,2,true,2>();
    if (mode == 37) run.template operator()<2,3,false,2>();
    if (mode == 38) run.template operator()<4,3,false,2>();
    if (mode == 39) run.template operator()<2,2,true,1>();
    if (mode == 40) run.template operator()<4,3,true,1>();
    if (mode == 41) run.template operator()<1,2,false,2>();
    if (mode == 42) run.template operator()<2,1,false,3>();
}
