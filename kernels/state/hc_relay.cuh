// Stagger the load of the up weights relative to the grid-wide dependency.
template<int When, bool Separate, bool Aligned>
static __global__ void __launch_bounds__(256, 2) sm86_hc_relay_kernel(
        const __grid_constant__ HcW w, const float* R, float* dst, float* y, float* inj,
        float* rinv, float* p, __half* hh, bf16* x, __half* xh, __half* packed, bool inject) { QE_IDLE_PROBE_SITE;
    const int b = blockIdx.x;
    const int up = Separate ? (b < 72 ? 64 : b - 72) : b;
    auto prepare = [&](auto weights) {
        auto grid = cooperative_groups::this_grid();
        if constexpr (When == 0) if (up < 64) weights();
        if (b < 68) hc_band_body<Aligned,0,true>(w.fd.q,w.fd.s,R,p,y,inj);
        else if (b < 72) hc_grid_norm(b - 68,R,y,inj,rinv,dst);
        if constexpr (When == 1) if (up < 64) weights();
        if constexpr (When == 2) {
            auto token = grid.barrier_arrive();
            if (up < 64) weights();
            grid.barrier_wait(static_cast<decltype(token)&&>(token));
        } else grid.sync();
        if constexpr (When == 3) if (up < 64) weights();
    };
    hc_lane_body<8,5,true>(w.uq,w.us,w.norm,y ? dst : R,x,xh,y,rinv,packed,inject ? inj : nullptr,hh,up,prepare);
}

static void sm86_hc_relay(int mode, const HcW& w, const float* R, float* dst, float* y, float* inj,
        float* rinv, float* p, __half* hh, bf16* x, __half* xh, __half* packed, bool inject, cudaStream_t st) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(256);
    cfg.stream = st;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto run = [&]<int T,bool Separate,bool Aligned>() {
        cfg.gridDim = dim3(Separate ? 136 : 72);
        CUDA_CHECK(cudaLaunchKernelEx(&cfg,sm86_hc_relay_kernel<T,Separate,Aligned>,
                   w,R,dst,y,inj,rinv,p,hh,x,xh,packed,inject));
    };
    if (mode == 101) run.template operator()<0,false,true>();
    if (mode == 102) run.template operator()<1,false,true>();
    if (mode == 103) run.template operator()<2,false,true>();
    if (mode == 104) run.template operator()<3,false,true>();
    if (mode == 105) run.template operator()<0,true,true>();
    if (mode == 106) run.template operator()<2,true,true>();
    if (mode == 107) run.template operator()<0,true,false>();
    if (mode == 108) run.template operator()<2,true,false>();
}
