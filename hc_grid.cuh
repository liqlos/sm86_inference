template<bool Partition = false>
static __device__ __forceinline__ void hc_grid_norm(int b, const float* R, const float* y,
        const float* inj, float* rinv, float* dst) {
    const int t = threadIdx.x;
    const float mult = y ? inj[b] : 0.f;
    __shared__ float partial[16];
    float ss[2] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = t + i * 256 + k * 512;
            float v = R[b * H + d];
            if (y) {
                v = __fmaf_rn(mult,y[d],v);
                dst[b * H + d] = v;
            }
            ss[i] = __fmaf_rn(v,v,ss[i]);
        }
#pragma unroll
    for (int off = 16; off; off >>= 1)
#pragma unroll
        for (int i = 0; i < 2; ++i) ss[i] += __shfl_xor_sync(0xffffffffu,ss[i],off);
    if (!(t & 31)) {
        partial[t / 32] = ss[0];
        partial[t / 32 + 8] = ss[1];
    }
    if constexpr (Partition) asm volatile("bar.sync 5, 256;" ::: "memory");
    else __syncthreads();
    if (!t) {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += partial[i];
        rinv[b] = rsqrtf(sum / H + EPS);
    }
}

template<int When, bool Aligned>
static __global__ void __launch_bounds__(256) sm86_grid_hc(const __grid_constant__ HcW w,
        const float* R, float* dst, float* y, float* inj, float* rinv, float* p, __half* hh,
        bf16* x, __half* xh, __half* packed, bool inject) { QE_IDLE_PROBE_SITE;
    constexpr bool reg = When >= 3;
    __shared__ __align__(16) uint4 staged[reg ? 1 : 2048];
    uint4 up[8];
    auto copy = [&] {
        if (blockIdx.x < 64) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = threadIdx.x + j * 256;
                const unsigned ptr = (unsigned)__cvta_generic_to_shared(staged + d);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(ptr), "l"(w.uq + blockIdx.x * 2048 + d) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    auto fill = [&] {
        const int t = threadIdx.x;
        if (blockIdx.x < 64) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = (t >> 5) * 256 + j * 32 + (t & 31);
                const uint4* a = w.uq + blockIdx.x * 2048 + d;
                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(up[j].x), "=r"(up[j].y), "=r"(up[j].z), "=r"(up[j].w) : "l"(a));
            }
        }
    };
    if constexpr (When == 3) fill();
    if constexpr (When == 1) copy();
    if (blockIdx.x < 68) hc_band_body<Aligned>(w.fd.q, w.fd.s, R, p, y, inj);
    else hc_grid_norm(blockIdx.x-68, R, y, inj, rinv, dst);
    if constexpr (When == 2) copy();
    if constexpr (When == 4) fill();
    if constexpr (!reg && When) asm volatile("cp.async.wait_group 0;" ::: "memory");
    cooperative_groups::this_grid().sync();
    if (blockIdx.x < 64) {
        if constexpr (!When) {
            copy();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        hc_up_body<8,false,true,5,true,reg>(w.uq,w.us,w.norm,y ? dst : R,x,xh,1,y,rinv,packed,
                                       nullptr,0,nullptr,inject ? inj : nullptr,hh,reg ? up : staged);
    }
}

void sm86_hc_joint(int mode, const HcW& w, const float* R, float* dst, float* y, float* inj, float* rinv,
                   float* p, __half* hh, bf16* x, __half* xh, __half* packed, bool inject, cudaStream_t st) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(72);
    cfg.blockDim = dim3(256);
    cfg.stream = st;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto fn = mode == 51 ? sm86_grid_hc<1,true> : mode == 52 ? sm86_grid_hc<1,false> :
              mode == 53 ? sm86_grid_hc<2,true> : mode == 54 ? sm86_grid_hc<0,true> :
              mode == 55 ? sm86_grid_hc<3,true> : mode == 56 ? sm86_grid_hc<3,false> :
              mode == 57 ? sm86_grid_hc<4,true> : sm86_grid_hc<4,false>;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg,fn,w,R,dst,y,inj,rinv,p,hh,x,xh,packed,inject));
}
