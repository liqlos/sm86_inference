template<int Mode>
static __global__ void __launch_bounds__(512, 2) sm86_hcd_groups(const uint4* __restrict__ q,
        const bf16* __restrict__ sc, const float* __restrict__ R, float* dst,
        const float* __restrict__ y, const float* __restrict__ inj, float* rinv, float* p) {
    if (blockIdx.x >= 68) {
        if (threadIdx.x < 256) hc_grid_norm<true>(blockIdx.x - 68,R,y,inj,rinv,dst);
        return;
    }
    const int tile = blockIdx.x % 17, branch = blockIdx.x / 17;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
    const int pair = (Mode & 1) ? warp & 7 : warp >> 1;
    const int half_k = (Mode & 1) ? warp >> 3 : warp & 1;
    const int stripe = pair * 2 + half_k;
    const int index = branch * 16 + stripe;
    const int off = tile * 64 + index;
    uint4 w[4];
    auto fetch = [&]<int Begin,int End>() {
#pragma unroll
        for (int k = Begin; k < End; ++k) {
            const uint4* src = q + off * 128 + k * 32 + lane;
            if constexpr (Mode & 2) w[k] = __ldg(src);
            else asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(w[k].x),"=r"(w[k].y),"=r"(w[k].z),"=r"(w[k].w) : "l"(src));
        }
    };
    constexpr int before = (Mode & 4) ? 2 : 4;
    fetch.template operator()<0,before>();
    float4 xv = __ldg(reinterpret_cast<const float4*>(R) + index * 32 + lane);
    const float s0 = __bfloat162float(sc[off * 16 + g]), s8 = __bfloat162float(sc[off * 16 + g + 8]);
    if (y) {
        const float4 yv = __ldg(reinterpret_cast<const float4*>(y) + stripe * 32 + lane);
        const float f = inj[branch];
        xv.x = __fmaf_rn(f, yv.x, xv.x);
        xv.y = __fmaf_rn(f, yv.y, xv.y);
        xv.z = __fmaf_rn(f, yv.z, xv.z);
        xv.w = __fmaf_rn(f, yv.w, xv.w);
    }
    fetch.template operator()<before,4>();
    __shared__ __align__(16) unsigned x[16][64];
    const __half2 lo = __floats2half2_rn(xv.x,xv.y), hi = __floats2half2_rn(xv.z,xv.w);
    reinterpret_cast<uint2*>(x[warp])[lane] = make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    __syncwarp();
    float c[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 v = hc_ldmatrix(x[warp] + 16*i + lane/8*4);
        hc_mma(c,w[i].x,w[i].y,v.x,v.y);
        hc_mma(c,w[i].z,w[i].w,v.z,v.w);
    }
    __shared__ float first[8][16];
    __shared__ float2 second[8][16];
    if (!(lane & 3)) {
        if (half_k == 0) {
            first[pair][g] = __fmaf_rn(c[0],s0,0.f);
            first[pair][g + 8] = __fmaf_rn(c[2],s8,0.f);
        } else {
            second[pair][g] = make_float2(c[0],s0);
            second[pair][g + 8] = make_float2(c[2],s8);
        }
    }
    __syncthreads();
    if constexpr (Mode & 8) {
        if (threadIdx.x < 128) {
            const int h = threadIdx.x >> 4, d = threadIdx.x & 15;
            const float2 b = second[h][d];
            const float z = __fmaf_rn(b.x,b.y,first[h][d]);
            first[h][d] = z;
            if (p) p[(branch * 8 + h)*HCD_ROWS + tile*16 + d] = z;
        }
        __syncthreads();
    }
    if (threadIdx.x < 16) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float z = first[j][lane];
            if constexpr (!(Mode & 8)) {
                const float2 b = second[j][lane];
                z = __fmaf_rn(b.x,b.y,z);
                if (p) p[(branch * 8 + j)*HCD_ROWS + tile*16 + lane] = z;
            }
            acc += z;
        }
        hc_part[branch][tile*16 + lane] = acc;
    }
}
