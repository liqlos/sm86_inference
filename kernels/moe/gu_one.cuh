template<int Pack, int Min, bool Stream, int Order = 3, int Unroll = 8>
static __global__ void __launch_bounds__(128, Min) sm86_gu_one(const MoeJob* __restrict__ jobs,
        const float* __restrict__ jw, const __half* __restrict__ x, __half* __restrict__ act, int offset = 0) {
    const int block = blockIdx.x + offset, tid = threadIdx.x;
    constexpr int Fixed = TOPK * NGRP;
    if (block >= Fixed * 16) {
        const int i = block - Fixed * 16, dst = (Fixed + i) * MAXM;
        store_xh(act + dst * GRP, tid, shared_gate[i * GRP + tid] * jw[dst]);
        return;
    }
    const int j = Order == 3 ? (block & 3) + (block / 64) * 4 : Order == 2 ? block % Fixed : block / 16;
    const int tile = Order == 3 ? ((block / 4) & 15) : Order == 2 ? block / Fixed : block % 16;
    const int lane = tid & 31, warp = tid >> 5, g = lane / 4;
    const uint4* q = jobs[j].gq;
    const float coef = jw[j * MAXM];
    float a[4] = {};
    gate_up<false,Stream,0,false,Unroll>(a,q,reinterpret_cast<const __half*>(q + GG_Q / 16),x,tile,1);
    constexpr int Width = Pack == 0 ? 32 : 8;
    const int col = Pack == 0 ? lane : g;
    __shared__ float2 parts[4][Width];
    if ((Pack == 0 || !(lane & 3)) && (Pack < 2 || warp))
        parts[warp][col] = make_float2(a[0],a[2]);
    __syncthreads();
    if (warp || (lane & 3)) return;
    float gate = a[0], up = a[2];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
        const float2 v = parts[w][col];
        gate += v.x;
        up += v.y;
    }
    const float v = (gate / (1.f + __expf(-gate))) * up;
    store_xh(act + j * MAXM * GRP, tile * 8 + g, v * coef);
}
