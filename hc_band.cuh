static __device__ float hc_part[8 * HC][HCD_ROWS];

template<bool Aligned, int Hint = 0, bool Joint = false>
static __device__ __forceinline__ void hc_band_body(const uint4* __restrict__ q,
        const bf16* __restrict__ sc, const float* __restrict__ R, float* __restrict__ p,
        const float* __restrict__ y, const float* __restrict__ inj, const uint4* up = nullptr) {
    const int tile = blockIdx.x % 17, branch = blockIdx.x / 17;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane & 3;
    const int wi = branch * 8 + warp, off = tile * 32 + wi;
    const uint4* w = q + off * 256 + lane;
    const bf16* s = sc + off * 32 + g;
    auto fetch = [&]() {
        const unsigned line = blockIdx.x * 256 + threadIdx.x;
        if (line < 16384) {
            if constexpr (Hint < 3)
                asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(up + line * 8));
            else asm volatile("prefetch.global.L2 [%0];" :: "l"(up + line * 8));
        }
    };
    if constexpr ((Hint & 7) & 1) fetch();
    uint4 weight[8];
    float s0[2], s8[2];
    auto load = [&]<int Begin, int End>() {
#pragma unroll
        for (int k = Begin; k < End; ++k) {
            if constexpr (Hint & 8)
                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" :
                    "=r"(weight[k].x),"=r"(weight[k].y),"=r"(weight[k].z),"=r"(weight[k].w) : "l"(w + k*32));
            else weight[k] = __ldg(w + k*32);
        }
    };
    constexpr int first = (Hint & 16) ? 0 : (Hint & 32) ? 4 : 8;
    load.template operator()<0,first>();
    if constexpr (Hint & 512) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(sc) + off*8 + g);
        const bf16* packed = reinterpret_cast<const bf16*>(&p);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s0[j] = __bfloat162float(packed[j*2]);
            s8[j] = __bfloat162float(packed[j*2+1]);
        }
    } else if constexpr (Hint & 1024) {
        const float s = __bfloat162float(sc[off*32+lane]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s0[j] = __shfl_sync(0xffffffffu,s,j*16+g);
            s8[j] = __shfl_sync(0xffffffffu,s,j*16+g+8);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s0[j] = __bfloat162float(s[j * 16]);
            s8[j] = __bfloat162float(s[j * 16 + 8]);
        }
    }
    if constexpr ((Hint & 7) > 0 && !(Hint & 1)) fetch();
    if constexpr (!(Hint & 64)) load.template operator()<first,8>();
    const float f = y ? (Joint ? __ldcg(inj + branch) : inj[branch]) : 0.f;
    __shared__ __align__(16) unsigned x[8][128];
    __shared__ float h[8][16];
    float4 xv[2], yv[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        xv[k] = __ldg(reinterpret_cast<const float4*>(R + wi * 256) + k * 32 + lane);
        if (y) {
            const float4* v = reinterpret_cast<const float4*>(y + warp * 256) + k * 32 + lane;
            yv[k] = Joint ? __ldcg(v) : __ldg(v);
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k == 0 && (Hint & 64)) load.template operator()<first,8>();
        float4 v = xv[k];
        if (y) {
            v.x = __fmaf_rn(f, yv[k].x, v.x);
            v.y = __fmaf_rn(f, yv[k].y, v.y);
            v.z = __fmaf_rn(f, yv[k].z, v.z);
            v.w = __fmaf_rn(f, yv[k].w, v.w);
        }
        __half2 b0 = __floats2half2_rn(v.x, v.y);
        __half2 b1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(&x[warp][k * 64 + lane * 2]) = make_uint2(*reinterpret_cast<unsigned*>(&b0), *reinterpret_cast<unsigned*>(&b1));
    }
    __syncwarp();
    const unsigned* b = &x[warp][t];
    float a0 = 0.f, a8 = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float c[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = 4 * j + k;
            const uint4 z = weight[i];
            if constexpr (Aligned) {
                uint4 v = hc_ldmatrix(&x[warp][i * 16 + lane / 8 * 4]);
                hc_mma<((Hint >> 7) & 3)>(c, z.x, z.y, v.x, v.y);
                hc_mma<((Hint >> 7) & 3)>(c, z.z, z.w, v.z, v.w);
            } else {
                hc_mma<((Hint >> 7) & 3)>(c, z.x, z.y, b[i * 16], b[i * 16 + 4]);
                hc_mma<((Hint >> 7) & 3)>(c, z.z, z.w, b[i * 16 + 8], b[i * 16 + 12]);
            }
        }
        a0 = __fmaf_rn(c[0], s0[j], a0);
        a8 = __fmaf_rn(c[2], s8[j], a8);
    }
    if (!t) {
        h[warp][g] = a0;
        h[warp][g + 8] = a8;
        if (p) {
            p[wi * HCD_ROWS + tile * 16 + g] = a0;
            p[wi * HCD_ROWS + tile * 16 + g + 8] = a8;
        }
    }
    if constexpr (Hint & 2048) asm volatile("bar.sync 5, 256;" ::: "memory");
    else __syncthreads();
    if (threadIdx.x < 16) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += h[j][lane];
        hc_part[branch][tile * 16 + lane] = acc;
    }
}

template<int W, bool Aligned>
static __global__ void __launch_bounds__(W * 32, 2) sm86_band(const uint4* __restrict__ q,
        const bf16* __restrict__ sc, const float* __restrict__ R, float* __restrict__ p,
        const float* __restrict__ y, const float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    hc_band_body<Aligned>(q,sc,R,p,y,inj);
}

template<bool Fresh = false>
static __device__ __forceinline__ float hc_z(const float* __restrict__ rinv, int d, int row = 0) {
    float z = 0.f;
#pragma unroll
    for (int i = 0; i < HC; ++i) {
        const float a = Fresh ? __ldcg(hc_part[row * HC + i] + d) : hc_part[row * HC + i][d];
        const float b = Fresh ? __ldcg(rinv + row * HC + i) : rinv[row * HC + i];
        z = __fmaf_rn(a,b,z);
    }
    return z * .25f;
}

template<int Hint>
static __global__ void __launch_bounds__(256, 2) sm86_band_fetch(const uint4* q, const bf16* sc, const float* R,
        float* p, const float* y, const float* inj, const uint4* up) { QE_IDLE_PROBE_SITE;
    hc_band_body<true,Hint>(q,sc,R,p,y,inj,up);
}

void sm86_band_launch(int mode, const HcW& w, const float* R, float* p, const float* y, const float* inj, cudaStream_t st) {
    auto run = [&]<int Hint>() {
        sm86_band_fetch<Hint><<<68, 256, 0, st>>>(w.fd.q, w.fd.s, R, p, y, inj, w.uq);
    };
    if (mode == 47) run.template operator()<1>();
    else if (mode == 48) run.template operator()<2>();
    else if (mode == 49) run.template operator()<3>();
    else if (mode == 50) run.template operator()<4>();
    else if (mode & 1) sm86_band<8, false><<<68, 256, 0, st>>>(w.fd.q, w.fd.s, R, p, y, inj);
    else sm86_band<8, true><<<68, 256, 0, st>>>(w.fd.q, w.fd.s, R, p, y, inj);
}
