// One cooperative CTA per SM or less. The second half can issue its
// independent weight loads while the first computes the 4 x 272 partials.
// The benchmark serializes all grids on one stream. Every CTA publishes
// exactly once in a generation. Cooperative launch guarantees residency.
static __device__ unsigned hc_published[72];

template<int Down, int Up, bool Swap, int Target, int Flags>
static __global__ void __launch_bounds__(512, Target) sm86_hc_partition(
        const __grid_constant__ HcW w, const float* R, float* dst, float* y, float* inj,
        float* rinv, float* p, __half* hh, bf16* x, __half* xh, __half* packed) { QE_IDLE_PROBE_SITE;
    const int b = blockIdx.x;
    const bool writer = threadIdx.y == int(Swap);
    auto prepare = [&](auto weights) {
        unsigned generation;
        if constexpr (Flags) generation = __ldcg(hc_published + b) + 1;
        if (writer) {
            if (b < 68) hc_band_body<true,Down | 2048,true>(w.fd.q,w.fd.s,R,p,y,inj);
            else hc_grid_norm<true>(b-68,R,y,inj,rinv,dst);
        } else if (b < 64) weights();
        if constexpr (Flags) {
            __syncthreads();
            if (writer && !threadIdx.x)
                asm volatile("st.release.gpu.global.u32 [%0],%1;" :: "l"(hc_published+b),"r"(generation) : "memory");
            if (!writer && b < 64) {
                for (int j = int(threadIdx.x); j < 72; j += 256) {
                    unsigned stamp;
                    do {
                        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(stamp) : "l"(hc_published+j) : "memory");
                        if constexpr (Flags == 2) if (stamp != generation) __nanosleep(64);
                    } while (stamp != generation);
                }
            }
            __syncthreads();
        } else cooperative_groups::this_grid().sync();
    };
    hc_lane_body<8,Up | 2048,true>(w.uq,w.us,w.norm,dst,x,xh,y,rinv,packed,inj,hh,
                                  writer ? 64 : b,prepare);
}

static void hc_partition_run(int mode, const HcW& w, const float* R, float* dst, float* y, float* inj,
        float* rinv, float* p, __half* hh, bf16* x, __half* xh, __half* packed, cudaStream_t st) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(256,2);
    cfg.gridDim = dim3(72);
    cfg.stream = st;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto run = [&]<int D, int U, bool Swap, int Blocks, int Flags = 0>() {
        CUDA_CHECK(cudaLaunchKernelEx(&cfg,sm86_hc_partition<D,U,Swap,Blocks,Flags>,
                   w,R,dst,y,inj,rinv,p,hh,x,xh,packed));
    };
    switch (mode) {
        case 154: run.template operator()<104,5,false,1>(); break;
        case 155: run.template operator()<104,13,false,1>(); break;
        case 156: run.template operator()<104,5,true,1>(); break;
        case 157: run.template operator()<104,13,true,1>(); break;
        case 158: run.template operator()<104,5,false,2>(); break;
        case 159: run.template operator()<104,13,false,2>(); break;
        case 160: run.template operator()<104,21,false,1>(); break;
        case 161: run.template operator()<0,4,false,1>(); break;
        case 162: run.template operator()<8,5,false,1>(); break;
        case 163: run.template operator()<104,29,false,1>(); break;
        case 164: run.template operator()<104,5,false,1,1>(); break;
        case 165: run.template operator()<104,13,false,1,1>(); break;
        case 166: run.template operator()<104,13,true,1,1>(); break;
        case 167: run.template operator()<104,13,false,1,2>(); break;
        case 168: run.template operator()<104,13,true,1,2>(); break;
        case 169: run.template operator()<104,29,false,1,1>(); break;
    }
}
