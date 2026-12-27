template<int Depth, bool Stream, bool Direct, int Min, int Fuse = 0, int Layout = 0, int Pf = 0, int Cache = 0, int Step = 1>
static __global__ void __launch_bounds__(256, Min) sm86_dn_shuffle(const MoeJob* __restrict__ jobs,
        const int* __restrict__ count, const __half* __restrict__ act, float* __restrict__ out, int m, Sm86Residual res = {}, const uint4* pre = nullptr) { QE_IDLE_PROBE_SITE;
    const int r = (blockIdx.x * Step) & 127, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint64_t first = 0, last = 0;
    if constexpr (Cache & 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
    if constexpr (Cache & 2) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(last));
    const int g = lane / 4, n = *count;
    const int begin = warp * n / 8, end = (warp + 1) * n / 8;
    const int split = min(n - NGRP, end);
    const __half* row = act + (g < m ? g : 0) * GRP;
    float sum[4] = {};
    for (int section = begin; section < split; section += 32) {
        const int lim = min(split, section + 32);
        const auto ptr = section + lane < lim ? reinterpret_cast<unsigned long long>(jobs[section + lane].dq) : 0ull;
        for (int i = section; i < lim; i += Depth) {
            Fragment<false> z[Depth];
#pragma unroll
            for (int d = 0; d < Depth; ++d) {
                if (i + d >= lim) break;
                const uint4* base = reinterpret_cast<const uint4*>(__shfl_sync(0xffffffffu, ptr, i + d - section));
                const uint4* q = base + r * 64 + lane;
                const __half* s = reinterpret_cast<const __half*>(base + GD_Q / 16) + r * 16 + g;
                const uint4* a = reinterpret_cast<const uint4*>(row + (i + d) * (Layout ? 8 : MAXM) * GRP + (lane % 4) * 16);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    uint4& v = z[d].w[k];
                    if constexpr (Cache & 1) {
                        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q + k * 32), "l"(first));
                    } else if constexpr (Cache & 4) {
                        asm("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q + k * 32));
                    } else if constexpr (Stream) {
                        asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q + k * 32));
                    } else v = __ldg(q + k * 32);
                }
                z[d].s0 = __half2float(__ldg(s)) * kXhScale;
                z[d].s8 = __half2float(__ldg(s + 8)) * kXhScale;
                if constexpr (Cache & 10) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint4& v = z[d].x[k];
                        if constexpr (Cache & 2)
                            asm("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + (k & 1) + 8 * (k >> 1)), "l"(last));
                        else
                            asm("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + (k & 1) + 8 * (k >> 1)));
                    }
                } else if constexpr (Layout <= 1) {
                    z[d].x[0] = a[0]; z[d].x[1] = a[1]; z[d].x[2] = a[8]; z[d].x[3] = a[9];
                } else {
                    constexpr int pitch = Layout == 5 ? 4 : 32;
                    constexpr int v = Layout == 2 ? 4 : Layout == 3 ? 2 : 1;
                    const int idx = Layout == 5 ? lane % 4 : (g < m ? lane : lane % 4);
                    const unsigned* src = reinterpret_cast<const unsigned*>(act) + (i + d) * pitch * 16 + idx * v;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const unsigned* p = src + k * 4 * pitch;
                        if constexpr (v == 4) z[d].x[k] = *reinterpret_cast<const uint4*>(p);
                        if constexpr (v == 2) {
                            const uint2 x = *reinterpret_cast<const uint2*>(p);
                            const uint2 y = *reinterpret_cast<const uint2*>(p + 2 * pitch);
                            z[d].x[k] = make_uint4(x.x, x.y, y.x, y.y);
                        }
                        if constexpr (v == 1) z[d].x[k] = make_uint4(p[0], p[pitch], p[pitch * 2], p[pitch * 3]);
                    }
                }
            }
#pragma unroll
            for (int d = 0; d < Depth; ++d)
                if (i + d < lim) z[d].accumulate(sum);
        }
    }
    auto prefetch = [&]() {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < HCD_ROWS * RW / 128)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(pre + i * 8));
    };
    if constexpr (Pf == 1) prefetch();
    if constexpr (Direct) span<2, true>(jobs, row, split, end, r, lane, sum);
    else span<1, true>(jobs, row, split, end, r, lane, sum);
    __shared__ float4 partial[8][32];
    partial[warp][lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    if constexpr (Pf == 2) prefetch();
    __syncthreads();
    if constexpr (Pf == 3) prefetch();
    if (warp >= (Fuse == 1 ? 4 : 1)) return;
    if constexpr (Fuse == 1) {
        const float4 v = partial[0][lane];
        sum[0] = v.x; sum[1] = v.y; sum[2] = v.z; sum[3] = v.w;
    }
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float4 s = partial[i][lane];
        sum[0] += s.x; sum[1] += s.y; sum[2] += s.z; sum[3] += s.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = lane % 4 * 2 + i % 2;
        if (t < m) {
            const int d = r * 16 + g + (i / 2) * 8;
            const float y = sum[i] + 0.f;
            if (!warp) out[t * H + d] = y;
            if constexpr (Fuse == 1) res.write(warp, t, d, y);
            if constexpr (Fuse == 2) {
#pragma unroll
                for (int j = 0; j < HC; ++j) res.write(j, t, d, y);
            }
        }
    }
}

static void sm86_down_shuffle(int mode, const MoeJob* j, const int* n, const __half* x, float* o, int m, cudaStream_t st) {
    auto run = [&]<int Depth, bool Stream, bool Direct, int Min = 2>() {
        sm86_dn_shuffle<Depth, Stream, Direct, Min><<<H / 16, 256, 0, st>>>(j, n, x, o, m);
    };
    auto cached = [&]<int C, int S = 1, int D = 2>() {
        sm86_dn_shuffle<D, true, false, 2, 0, 0, 0, C, S><<<H / 16, 256, 0, st>>>(j, n, x, o, m);
    };
    if (mode == 33) cached.template operator()<1>();
    else if (mode == 34) cached.template operator()<2>();
    else if (mode == 35) cached.template operator()<3>();
    else if (mode == 36) cached.template operator()<4>();
    else if (mode == 37) cached.template operator()<8>();
    else if (mode == 38) cached.template operator()<9>();
    else if (mode == 39) cached.template operator()<12>();
    else if (mode == 40) cached.template operator()<0, 3>();
    else if (mode == 41) cached.template operator()<0, 5>();
    else if (mode == 42) cached.template operator()<0, 9>();
    else if (mode == 43) cached.template operator()<0, 17>();
    else if (mode == 44) cached.template operator()<0, 33>();
    else if (mode == 45) cached.template operator()<0, 63>();
    else if (mode == 46) cached.template operator()<0, 81>();
    else if (mode == 47) cached.template operator()<0, 127>();
    else if (mode == 15) run.template operator()<1, false, false>();
    else if (mode == 16) run.template operator()<2, false, false>();
    else if (mode == 17) run.template operator()<2, true, false>();
    else if (mode == 18) run.template operator()<2, true, true>();
    else if (mode == 19) run.template operator()<3, true, true>();
    else if (mode == 20) run.template operator()<2, false, true, 3>();
    else std::abort();
}


void sm86_down_commit(int mode, const MoeJob* j, const int* n, const __half* x, float* o, int m,
                      cudaStream_t st, Sm86Residual res) {
    auto run = [&]<int D, int Fuse>() {
        sm86_dn_shuffle<D, D == 2, false, 2, Fuse><<<H / 16, 256, 0, st>>>(j, n, x, o, m, res);
    };
    if (mode == 21) run.template operator()<1, 1>();
    else if (mode == 22) run.template operator()<2, 1>();
    else if (mode == 23) run.template operator()<1, 2>();
    else run.template operator()<2, 2>();
}

void sm86_compact_down(int layout, int mode, const MoeJob* j, const int* n, const __half* x, float* o, int m, cudaStream_t st) {
    auto run = [&]<int L>() {
        if (mode == 15) sm86_dn_shuffle<1, false, false, 2, 0, L><<<128, 256, 0, st>>>(j, n, x, o, m);
        else sm86_dn_shuffle<2, true, false, 2, 0, L><<<128, 256, 0, st>>>(j, n, x, o, m);
    };
    if (layout == 1) run.template operator()<1>();
    if (layout == 2) run.template operator()<2>();
    if (layout == 3) run.template operator()<3>();
    if (layout == 4) run.template operator()<4>();
    if (layout == 5) run.template operator()<5>();
}

void sm86_dn_warm(int pf, int mode, const MoeJob* j, const int* n, const __half* x, float* o,
                  int m, cudaStream_t st, const uint4* pre) {
    auto run = [&]<int P>() {
        if (mode == 15) sm86_dn_shuffle<1, false, false, 2, 0, 0, P><<<128, 256, 0, st>>>(j, n, x, o, m, {}, pre);
        else sm86_dn_shuffle<2, true, false, 2, 0, 0, P><<<128, 256, 0, st>>>(j, n, x, o, m, {}, pre);
    };
    if (pf == 1) run.template operator()<1>();
    else if (pf == 2) run.template operator()<2>();
    else run.template operator()<3>();
}
