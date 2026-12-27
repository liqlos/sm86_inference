// A cut on a stock warp boundary keeps every MMA, group and addition in its original place.
template<int First, int Last, bool Finish>
static __global__ void sm86_dn_range(const MoeJob* __restrict__ jobs, const __half* __restrict__ act,
        float2* __restrict__ tmp, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, warp = First + (threadIdx.x >> 5), g = lane / 4;
    const int base = warp * 36 / 8, size = warp == 7 ? 1 : 4 + (warp & 1);
    float sum[4] = {};
    single_span<false,2,false>(jobs,act,base,size,0,sum);
    if constexpr (Last == 8)
        if (warp == 7) single_span<true,1,false>(jobs,act,32,4,0,sum);
    const int pos = blockIdx.x * 64 + g;
    if constexpr (!Finish) {
        if (!(lane & 3)) tmp[pos + warp * 8] = make_float2(sum[0],sum[2]);
    } else {
        __shared__ float2 sm[Last - First][8];
        if (!(lane & 3)) sm[warp - First][g] = make_float2(sum[0],sum[2]);
        __syncthreads();
        if (warp != First || (lane & 3)) return;
        float2 val = First ? tmp[pos] : sm[0][g];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float2 v = w >= First && w < Last ? sm[w - First][g] : tmp[pos + w * 8];
            val.x += v.x;
            val.y += v.y;
        }
        out[blockIdx.x * 16 + g] = val.x + 0.f;
        out[blockIdx.x * 16 + g + 8] = val.y + 0.f;
    }
}

template<int Cut, bool Reverse, bool Concurrent>
void sm86_overlap(const MoeJob* j, const float* w, const __half* x, __half* a, float* o,
        float2* tmp, cudaStream_t st, cudaStream_t side, cudaEvent_t start, cudaEvent_t done) {
    constexpr int left = (Cut * 36 / 8) * 16, total = 516;
    constexpr int m = Reverse ? Cut : 0, n = Reverse ? 8 : Cut;
    constexpr int r = Reverse ? 0 : Cut, s = Reverse ? Cut : 8;
    sm86_gu_one<2,8,false,0><<<Reverse ? total-left : left,128,0,st>>>(j,w,x,a,Reverse ? left : 0);
    if constexpr (Concurrent) {
        CUDA_CHECK(cudaEventRecord(start,st));
        CUDA_CHECK(cudaStreamWaitEvent(side,start));
    }
    sm86_gu_one<2,8,false,0><<<Reverse ? left : total-left,128,0,st>>>(j,w,x,a,Reverse ? 0 : left);
    sm86_dn_range<m,n,false><<<128,(n-m)*32,0,Concurrent ? side : st>>>(j,a,tmp,o);
    if constexpr (Concurrent) {
        CUDA_CHECK(cudaEventRecord(done,side));
        CUDA_CHECK(cudaStreamWaitEvent(st,done));
    }
    sm86_dn_range<r,s,true><<<128,(s-r)*32,0,st>>>(j,a,tmp,o);
}
