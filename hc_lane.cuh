template<bool Aligned, int Hint>
static __global__ void __launch_bounds__(256,2) sm86_joined_hcd(const uint4* w, const bf16* scale,
        const float* R, float* dst, const float* y, const float* inj, float* rinv, float* part, const uint4* up) { QE_IDLE_PROBE_SITE;
    if (blockIdx.x < 68) hc_band_body<Aligned,Hint>(w,scale,R,part,y,inj,up);
    else hc_grid_norm(blockIdx.x - 68,R,y,inj,rinv,dst);
}

template<int Warps, int Mode, bool Joint, class Prepare>
static __device__ __forceinline__ void hc_lane_body(const uint4* __restrict__ q,
        const __half* __restrict__ sc, const bf16* __restrict__ norm, const float* __restrict__ R,
        bf16* __restrict__ x, __half* __restrict__ xh, float* __restrict__ y,
        const float* __restrict__ rinv, __half* __restrict__ packed, float* inj, __half* saved, int block, Prepare prepare) {
    constexpr int Count = H / 4;
    const int tid = block * blockDim.x + threadIdx.x, tn = tid >> 5;
    const int lane = tid & 31, g = lane / 4, t = lane & 3, br = g & 3;
    const int T = Warps == 8 || Warps == 4 ? tn : min(tn, Count-1);
    const int d0 = T*4 + g/4;
    __shared__ __align__(16) __half values[256];
    uint4 w[8];
    float scale[4][2];
    auto fetch = [&]<int Begin, int End>() {
#pragma unroll
        for (int k = Begin; k < End; ++k) {
            const uint4* p = q + T * 256 + k * 32 + lane;
            if constexpr (Mode & 1)
                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" :
                    "=r"(w[k].x),"=r"(w[k].y),"=r"(w[k].z),"=r"(w[k].w) : "l"(p));
            else w[k] = __ldg(p);
        }
    };
    constexpr int first = (Mode & 8) ? 4 : 8;
    auto weights = [&]() { fetch.template operator()<0,first>(); };
    float rv[2], nv[2];
    if constexpr (Joint) {
        prepare(weights);
        if (block >= 64) return;
    } else if constexpr (!(Mode & 2)) weights();
    auto params = [&]() {
        if constexpr (Mode & 512) {
            const uint4 s = __ldg(reinterpret_cast<const uint4*>(sc) + T*8 + g);
            const unsigned packed[4] = {s.x,s.y,s.z,s.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 z = __half22float2(*reinterpret_cast<const __half2*>(&packed[j]));
                scale[j][0] = z.x;
                scale[j][1] = z.y;
            }
        } else if constexpr (Mode & 1024) {
            const unsigned s = __ldg(reinterpret_cast<const unsigned*>(sc) + T*32 + lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned p = __shfl_sync(0xffffffffu,s,j*8 + i*4 + g/2);
                    scale[j][i] = __half2float(__ushort_as_half((unsigned short)(p >> (16*(g&1)))));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scale[j][0] = __half2float(sc[T * 64 + j * 16 + g]);
                scale[j][1] = __half2float(sc[T * 64 + j * 16 + 8 + g]);
            }
        }
        if constexpr (Mode & 32) {
            const int pos = br * H + T * 4;
            const float4 v = __ldg(reinterpret_cast<const float4*>(R + pos));
            const uint2 n = __ldg(reinterpret_cast<const uint2*>(norm + pos));
            const bf16* b = reinterpret_cast<const bf16*>(&n);
            rv[0] = g < 4 ? v.x : v.y;
            rv[1] = g < 4 ? v.z : v.w;
            nv[0] = 1.f + __bfloat162float(b[g/4]);
            nv[1] = 1.f + __bfloat162float(b[g/4 + 2]);
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int d = br * H + d0 + 2*i;
                rv[i] = Joint ? __ldcg(R + d) : R[d];
                nv[i] = 1.f + __bfloat162float(norm[d]);
            }
        }
    };
    if constexpr (Mode & 16) params();
    const float inv = Joint ? __ldcg(rinv + br) : rinv[br];
#pragma unroll
    for (int k = threadIdx.x; k < 256; k += 32 * Warps) {
        const float z = hc_z<Joint>(rinv,k);
        const __half v = __float2half_rn(z / (1.f + __expf(-z)));
        values[k] = v;
        if (!block && saved) saved[k] = v;
    }
    if constexpr (Mode & 2) weights();
    if constexpr (!(Mode & 64)) fetch.template operator()<first,8>();
    if (tid < HC && inj) {
        const float z = hc_z<Joint>(rinv, LOWRANK + tid);
        inj[tid] = 2.f * (1.f / (1.f + __expf(-z)));
    }
    if (y && tid < H / 4) reinterpret_cast<float4*>(y)[tid] = make_float4(0,0,0,0);
    if constexpr (!(Mode & 16)) params();
    if constexpr (Mode & 64) fetch.template operator()<first,8>();
    if constexpr (Mode & 2048) asm volatile("bar.sync 6, 256;" ::: "memory");
    else __syncthreads();
    if (tn >= Count) return;
    float acc[2] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = j*2+i;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(values + k*32) + t;
            if constexpr (Mode & 4) {
                uint4 h = hc_ldmatrix(values + k*32 + (lane >> 3)*8);
                hc_mma<((Mode >> 7) & 3)>(c,w[k].x,w[k].y,h.x,h.y);
                hc_mma<((Mode >> 7) & 3)>(c,w[k].z,w[k].w,h.z,h.w);
            } else {
                hc_mma<((Mode >> 7) & 3)>(c,w[k].x,w[k].y,src[0],src[4]);
                hc_mma<((Mode >> 7) & 3)>(c,w[k].z,w[k].w,src[8],src[12]);
            }
        }
        acc[0] = __fmaf_rn(c[0],scale[j][0],acc[0]);
        acc[1] = __fmaf_rn(c[2],scale[j][1],acc[1]);
    }
    if (t) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float v = (1.f / (1.f + __expf(-acc[j]))) * rv[j] * inv * nv[j];
        v += __shfl_xor_sync(0x11111111u,v,4);
        v += __shfl_xor_sync(0x11111111u,v,8);
        if (!br) {
            const int d = d0+2*j;
            const float xv = v*.25f;
            const bf16 b = __float2bfloat16(xv);
            x[d] = b;
            if (xh) store_xh(xh,d,xv);
            if (packed) packed[d/32*256 + (d/2%4)*8 + (d/8%4)*2 + d%2] = __float2half_rn(__bfloat162float(b));
        }
    }
}

template<int Warps, int Mode>
static __global__ void __launch_bounds__(Warps*32) sm86_lane_up(const uint4* __restrict__ q,
        const __half* __restrict__ sc, const bf16* __restrict__ norm, const float* __restrict__ R,
        bf16* __restrict__ x, __half* __restrict__ xh, float* __restrict__ y,
        const float* __restrict__ rinv, __half* __restrict__ packed, float* inj, __half* saved) { QE_IDLE_PROBE_SITE;
    hc_lane_body<Warps,Mode,false>(q,sc,norm,R,x,xh,y,rinv,packed,inj,saved,blockIdx.x,nullptr);
}

void sm86_lane_down(int mode, const HcW& w, const float* R, float* dst, const float* y,
        const float* inj, float* rinv, float* p, cudaStream_t st) {
    auto run = [&]<bool Aligned,int Hint>() {
        sm86_joined_hcd<Aligned,Hint><<<72,256,0,st>>>(w.fd.q,w.fd.s,R,dst,y,inj,rinv,p,w.uq);
    };
    if (mode == 165 || mode == 184)
        sm86_hcd_groups<1><<<72,512,0,st>>>(w.fd.q,w.fd.s,R,dst,y,inj,rinv,p);
    else if (mode == 110) run.template operator()<true,8>();
    else if (mode == 111) run.template operator()<true,16>();
    else if (mode == 112) run.template operator()<true,24>();
    else if (mode == 113) run.template operator()<true,32>();
    else if (mode == 114) run.template operator()<true,40>();
    else if (mode == 115) run.template operator()<true,80>();
    else if (mode == 116) run.template operator()<true,88>();
    else if (mode == 117) run.template operator()<true,96>();
    else if (mode >= 118) run.template operator()<true,104>();
    else if (mode == 82) run.template operator()<false,0>();
    else if (mode == 83) run.template operator()<true,1>();
    else if (mode == 84) run.template operator()<true,2>();
    else run.template operator()<true,0>();
}

void sm86_lane_mix(int mode, const HcW& w, const float* R, bf16* x, __half* xh,
        float* y, const float* rinv, cudaStream_t st, __half* packed, float* inj, __half* saved) {
    auto launch = [&]<int W,int M>() {
        sm86_lane_up<W,M><<<(512+W-1)/W,W*32,0,st>>>(w.uq,w.us,w.norm,R,x,xh,y,rinv,packed,inj,saved);
    };
    if (mode == 184)
        sm86_hcu_warp<4,1,1><<<512,128,0,st>>>(w.uq,w.us,w.norm,R,x,xh,y,rinv,packed,inj,saved);
    else if (mode <= 84) sm86_band_up(46,w,R,x,xh,y,rinv,st,packed,nullptr,0,inj,saved);
    else if (mode == 85) launch.template operator()<8,0>();
    else if (mode == 86) launch.template operator()<8,1>();
    else if (mode == 87) launch.template operator()<8,2>();
    else if (mode == 88) launch.template operator()<8,3>();
    else if (mode == 89) launch.template operator()<8,4>();
    else if (mode == 119 || mode == 165) launch.template operator()<8,13>();
    else if (mode == 120) launch.template operator()<8,21>();
    else if (mode == 121) launch.template operator()<8,29>();
    else if (mode == 122) launch.template operator()<8,37>();
    else if (mode == 123) launch.template operator()<8,45>();
    else if (mode == 124) launch.template operator()<8,53>();
    else if (mode == 125) launch.template operator()<8,61>();
    else if (mode == 126) launch.template operator()<8,77>();
    else if (mode == 127) launch.template operator()<8,93>();
    else if (mode == 128) launch.template operator()<8,109>();
    else if (mode == 129) launch.template operator()<8,125>();
    else if (mode == 90 || mode >= 110) launch.template operator()<8,5>();
    else if (mode == 91) launch.template operator()<8,6>();
    else if (mode == 92) launch.template operator()<8,7>();
    else if (mode == 93) launch.template operator()<7,4>();
    else if (mode == 94) launch.template operator()<6,4>();
    else if (mode == 95) launch.template operator()<4,4>();
    else if (mode == 96) launch.template operator()<7,0>();
    else if (mode == 97) launch.template operator()<6,0>();
    else launch.template operator()<4,0>();
}
