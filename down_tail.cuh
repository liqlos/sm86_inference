template<int Extra, int Depth, bool Single>
static __global__ void __launch_bounds__(32 * (8 + Extra), 2) sm86_dn_tail(const MoeJob* __restrict__ jobs,
        const int* __restrict__ count, const __half* __restrict__ act, float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = Single ? 36 : *count, g = lane / 4;
    const __half* x = act + (Single || g >= m ? 0 : g * GRP);
    __shared__ float4 partial[8][32];
    __shared__ uint4 pairs[NGRP][32];
    __shared__ float2 scales[NGRP][32];
    if (warp < 8) {
        float a[4] = {};
        const int start = warp * n / 8;
        const int end = warp == 7 ? n - NGRP : (warp + 1) * n / 8;
        span<Depth, false>(jobs, x, start, end, r, lane, a);
        partial[warp][lane] = make_float4(a[0], a[1], a[2], a[3]);
    } else {
#pragma unroll
        for (int s = warp - 8; s < NGRP; s += Extra) {
            const int j = n - NGRP + s;
            Fragment<true> z;
            z.load(jobs[j], x + j * MAXM * GRP, r, lane);
            scales[s][lane] = make_float2(z.s0, z.s8);
            unsigned h[4] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t a[4];
                const uint4 w = z.w[i / 2], b = z.x[i / 2];
                xh_dequant_w8(i & 1 ? w.z : w.x, i & 1 ? w.w : w.y, a);
                xh_mma(h + (i / 4) * 2, a, i & 1 ? b.z : b.x, i & 1 ? b.w : b.y);
            }
            pairs[s][lane] = make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
    __syncthreads();
    if (warp || (Single && lane % 4)) return;
    const float4 v0 = partial[0][lane], v7 = partial[7][lane];
    float base[4] = {v0.x, v0.y, v0.z, v0.w};
    float tail[4] = {v7.x, v7.y, v7.z, v7.w};
#pragma unroll
    for (int i = 1; i < 7; ++i) {
        const float4 v = partial[i][lane];
        base[0] += v.x; base[1] += v.y; base[2] += v.z; base[3] += v.w;
    }
#pragma unroll
    for (int i = 0; i < NGRP; ++i) {
        const uint4 h = pairs[i][lane];
        const float2 s = scales[i][lane];
        unsigned l[2] = {h.x, h.y}, u[2] = {h.z, h.w};
        xh_flush(tail, l, s.x, s.y);
        xh_flush(tail, u, s.x, s.y);
    }
#pragma unroll
    for (int i = 0; i < 4; i += Single ? 2 : 1) {
        const int row = lane % 4 * 2 + i % 2;
        if (Single || row < m) out[row * H + r * 16 + g + (i / 2) * 8] = (base[i] + tail[i]) + 0.f;
    }
}

static void sm86_down_tail(int mode, const MoeJob* j, const int* n, const __half* x, float* o, int m, cudaStream_t st) {
    auto run = [&]<int W, int D, bool S = false>() {
        sm86_dn_tail<W, D, S><<<H / 16, 32 * (8 + W), 0, st>>>(j, n, x, o, m);
    };
    if (mode == 9) run.template operator()<4, 2>();
    else if (mode == 10) run.template operator()<2, 2>();
    else if (mode == 11) run.template operator()<4, 1>();
    else if (mode == 12 && m == 1) run.template operator()<4, 1, true>();
    else if (mode == 13 && m == 1) run.template operator()<2, 2, true>();
    else run.template operator()<2, 3>();
}
