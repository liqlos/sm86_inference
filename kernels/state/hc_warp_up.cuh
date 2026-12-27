template<int Groups, int Tiles, int Mode>
static __global__ void __launch_bounds__(Groups * Tiles * 32) sm86_hcu_warp(const uint4* __restrict__ q,
        const __half* __restrict__ scales, const bf16* __restrict__ norm, const float* __restrict__ R,
        bf16* __restrict__ x, __half* __restrict__ xh, float* __restrict__ y, const float* __restrict__ rinv,
        __half* __restrict__ packed, float* __restrict__ inj, __half* __restrict__ saved) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, t = lane & 3, g = lane / 4;
    const int piece = (Mode & 2) ? (warp & (Groups-1)) : (Mode & 1) ? warp / Tiles : warp % Groups;
    const int local = (Mode & 2) ? warp / Groups : (Mode & 1) ? warp % Tiles : warp / Groups;
    constexpr bool compact = Mode & 8;
    const int final_g = compact ? (lane & 7) : g;
    const int tile = blockIdx.x * Tiles + local, br = final_g & 3, d0 = tile * 4 + (final_g >> 2);
    constexpr int Parts = 4 / Groups;
    uint4 w[Parts][2];
    float s[Parts][2];
#pragma unroll
    for (int j = 0; j < Parts; ++j) {
        const int k = piece + Groups * j;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4* p = q + tile * 256 + k * 64 + i * 32 + lane;
            if constexpr (Mode & 16) w[j][i] = __ldg(p);
            else asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(w[j][i].x),"=r"(w[j][i].y),"=r"(w[j][i].z),"=r"(w[j][i].w) : "l"(p));
            s[j][i] = __half2float(scales[tile * 64 + k * 16 + 8 * i + g]);
        }
    }
    float rv[2], nv[2];
    const float inv = rinv[br];
    if (!piece) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            rv[i] = R[br * H + d0 + i * 2];
            nv[i] = 1.f + __bfloat162float(norm[br * H + d0 + i * 2]);
        }
    }
    __shared__ float4 result[Tiles][4][8];
#pragma unroll
    for (int j = 0; j < Parts; ++j) {
        const int k = piece + Groups * j;
        const int col = k * 64 + lane * 2;
        float v[2] = {};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 a = __ldg(reinterpret_cast<const float2*>(hc_part[b] + col));
            const float r = rinv[b];
            v[0] = __fmaf_rn(a.x,r,v[0]);
            v[1] = __fmaf_rn(a.y,r,v[1]);
        }
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            const float z = v[d] * .25f;
            v[d] = z / (1.f + __expf(-z));
        }
        const __half2 pair = __floats2half2_rn(v[0],v[1]);
        const unsigned h = *reinterpret_cast<const unsigned*>(&pair);
        if (!tile && saved) *reinterpret_cast<__half2*>(saved + col) = pair;
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned u[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                // Only N=0 is observed, so the first four lanes supply B.
                if constexpr (Mode & 4) u[l] = i || l ? __shfl_down_sync(0xffffffffu,h,i*16+l*4) : h;
                else u[l] = __shfl_sync(0xffffffffu,h,i*16+l*4+t);
            }
            const uint4 a = w[j][i];
            hc_mma(c,a.x,a.y,u[0],u[1]);
            hc_mma(c,a.z,a.w,u[2],u[3]);
        }
        if (!t) result[local][k][g] = make_float4(c[0],c[2],s[j][0],s[j][1]);
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < HC && inj) {
        const float z = hc_z<false>(rinv, LOWRANK + tid);
        inj[tid] = 2.f * (1.f / (1.f + __expf(-z)));
    }
    if (y && tid < H / 4) reinterpret_cast<float4*>(y)[tid] = make_float4(0,0,0,0);
    __syncthreads();
    if (piece || (compact ? lane >= 8 : t != 0)) return;
    float acc[2] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = result[local][j][final_g];
        acc[0] = __fmaf_rn(v.x,v.z,acc[0]);
        acc[1] = __fmaf_rn(v.y,v.w,acc[1]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float v = (1.f / (1.f + __expf(-acc[j]))) * rv[j] * inv * nv[j];
        v += __shfl_xor_sync(compact ? 0xffu : 0x11111111u,v,compact ? 1 : 4);
        v += __shfl_xor_sync(compact ? 0xffu : 0x11111111u,v,compact ? 2 : 8);
        if (!br) {
            const int d = d0 + 2*j;
            const float xv = v * .25f;
            const bf16 b = __float2bfloat16(xv);
            x[d] = b;
            if (xh) store_xh(xh,d,xv);
            if (packed) packed[d/32*256 + (d/2%4)*8 + (d/8%4)*2 + d%2] = __float2half_rn(__bfloat162float(b));
        }
    }
}
