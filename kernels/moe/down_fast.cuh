template<bool Shared>
struct DownWeight {
    uint4 w[Shared ? 4 : 2];
    float s0, s8;

    __device__ __forceinline__ void load(const MoeJob& job, int r, int lane) {
        const int g = lane / 4;
        const uint4* q = job.dq + r * (Shared ? 128 : 64) + lane;
#pragma unroll
        for (int i = 0; i < (Shared ? 4 : 2); ++i) w[i] = __ldg(q + i * 32);
        if constexpr (Shared) {
            const bf16* s = reinterpret_cast<const bf16*>(job.ds) + r * 16 + g;
            s0 = __bfloat162float(s[0]) * (16.f * kXhScale);
            s8 = __bfloat162float(s[8]) * (16.f * kXhScale);
        } else {
            const __half* s = job.ds + r * 16 + g;
            s0 = __half2float(s[0]) * kXhScale;
            s8 = __half2float(s[8]) * kXhScale;
        }
    }

    __device__ __forceinline__ void apply(const __half* row, int lane, float sum[4]) const {
        Fragment<Shared> f;
#pragma unroll
        for (int i = 0; i < (Shared ? 4 : 2); ++i) f.w[i] = w[i];
        f.s0 = s0;
        f.s8 = s8;
        const uint4* a = reinterpret_cast<const uint4*>(row + (lane % 4) * 16);
        f.x[0] = a[0]; f.x[1] = a[1]; f.x[2] = a[8]; f.x[3] = a[9];
        f.accumulate(sum);
    }
};

template<int Depth, bool Shared>
__device__ __forceinline__ void down_weights(const MoeJob* jobs, const __half* row, int begin, int end,
                                             int r, int lane, float sum[4]) {
    for (int j = begin; j < end; j += Depth) {
        DownWeight<Shared> w[Depth];
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) w[i].load(jobs[j + i], r, lane);
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) w[i].apply(row + (j + i) * MAXM * GRP, lane, sum);
    }
}

template<int Mode>
__global__ void __launch_bounds__(256, 2) sm86_dn_fast_kernel(const MoeJob* __restrict__ jobs,
        const int* __restrict__ count, const __half* __restrict__ act, float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, n = *count;
    const int begin = warp * n / 8, end = (warp + 1) * n / 8;
    const int split = n - NGRP;
    const int routed_end = min(end, split);
    const __half* row = act + (g < m ? g : 0) * GRP;
    float sum[4] = {};
    const MoeJob* local = jobs;
    if constexpr (Mode == 8) {
        __shared__ __align__(16) MoeJob staged[(8 * TOPK + 1) * NGRP];
        const uint4* src = reinterpret_cast<const uint4*>(jobs);
        uint4* dst = reinterpret_cast<uint4*>(staged);
        for (int i = threadIdx.x; i < 2 * n; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        local = staged;
    }
    if constexpr (Mode == 7) {
        if (n == 36) {
            if (warp == 7) {
                DownWeight<false> w;
                w.load(local[begin], r, lane);
                w.apply(row + begin * MAXM * GRP, lane, sum);
            } else {
                DownWeight<false> w[5];
#pragma unroll
                for (int i = 0; i < 4; ++i) w[i].load(local[begin + i], r, lane);
                if (warp & 1) w[4].load(local[begin + 4], r, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) w[i].apply(row + (begin + i) * MAXM * GRP, lane, sum);
                if (warp & 1) w[4].apply(row + (begin + 4) * MAXM * GRP, lane, sum);
            }
        } else if (begin < routed_end) {
            down_weights<2, false>(local, row, begin, routed_end, r, lane, sum);
        }
    } else {
        if (begin < routed_end) {
            if constexpr (Mode == 6) down_weights<3, false>(local, row, begin, routed_end, r, lane, sum);
            else if constexpr (Mode == 8) down_weights<4, false>(local, row, begin, routed_end, r, lane, sum);
            else down_weights<2, false>(local, row, begin, routed_end, r, lane, sum);
        }
    }
    if (end > split) {
        if constexpr (Mode == 6) down_weights<2, true>(local, row, max(begin, split), end, r, lane, sum);
        else {
            DownWeight<true> w[NGRP];
            const int first = max(begin, split);
            const int size = end - first;
#pragma unroll
            for (int i = 0; i < NGRP; ++i)
                if (i < size) w[i].load(local[first + i], r, lane);
#pragma unroll
            for (int i = 0; i < NGRP; ++i)
                if (i < size) w[i].apply(row + (first + i) * MAXM * GRP, lane, sum);
        }
    }
    __shared__ float partial[8][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[warp][lane][i] = sum[i];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int w = 1; w < 8; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] += partial[w][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = (lane % 4) * 2 + i % 2;
        if (token < m) out[token * H + r * 16 + g + (i / 2) * 8] = sum[i] + 0.f;
    }
}

void sm86_down_fast(int mode, const MoeJob* jobs, const int* count, const __half* act, float* out,
                    int m, cudaStream_t stream) {
    auto launch = [&]<int M>() {
        sm86_dn_fast_kernel<M><<<H / 16, 256, 0, stream>>>(jobs, count, act, out, m);
    };
    switch (mode) {
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        default: std::abort();
    }
}
