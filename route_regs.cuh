static __device__ __forceinline__ unsigned sm86_key(float v) {
    const unsigned u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

static __device__ __forceinline__ float sm86_unkey(unsigned u) {
    return __uint_as_float(u & 0x80000000u ? u & 0x7fffffffu : ~u);
}

template<int Algo>
static __device__ __forceinline__ void sm86_elect(const float* p, bool remote, unsigned& id, float& value, float& peak) {
    const int lane = threadIdx.x & 31;
    unsigned keys[8], original[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = remote ? __ldcg(p + i * 32 + lane) : p[i * 32 + lane];
        original[i] = keys[i] = sm86_key(v);
    }
    if constexpr (Algo >= 3) {
        // A prefix can decide the order only when every selected bin contains one entry.
        // Any collision, including one spanning the cutoff, uses the original 32-bit keys.
        unsigned a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            a[j] = (original[j] & 0xffffff00u) | (255u - lane - 32u * j);
        if constexpr (Algo == 4) {
            auto pair = [&](int i, int j) {
                unsigned v = a[i];
                a[i] = max(v, a[j]); a[j] = min(v, a[j]);
            };
            pair(0,2); pair(1,3); pair(4,6); pair(5,7);
            pair(0,4); pair(1,5); pair(2,6); pair(3,7);
            pair(0,1); pair(2,3); pair(4,5); pair(6,7);
            pair(2,4); pair(3,5);
            pair(1,4); pair(3,6);
            pair(1,2); pair(3,4); pair(5,6);
        }
        unsigned prev = 0xffffffffu, index = 0;
        bool exact = true;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            unsigned best = a[0];
            if constexpr (Algo != 4)
                best = max(max(max(a[0],a[1]),max(a[2],a[3])),max(max(a[4],a[5]),max(a[6],a[7])));
            const unsigned win = __reduce_max_sync(0xffffffffu, best);
            const unsigned prefix = win & 0xffffff00u;
            exact &= prev > prefix;
            prev = prefix;
            if (lane == k) index = 255u - (win & 255u);
            if constexpr (Algo == 4) {
                const bool pop = best == win;
#pragma unroll
                for (int j = 0; j < 7; ++j) a[j] = pop ? a[j + 1] : a[j];
                if (pop) a[7] = 0;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) if (win == a[j]) a[j] = 0;
            }
        }
        const unsigned left = max(max(max(a[0],a[1]),max(a[2],a[3])),max(max(a[4],a[5]),max(a[6],a[7])));
        if (__all_sync(0xffffffffu, exact && left < prev)) {
            id = index;
            value = remote ? __ldcg(p + index) : p[index];
            peak = __shfl_sync(0xffffffffu, value, 0);
            return;
        }
    }
    if constexpr (Algo == 1 || Algo == 2) {
        unsigned arg0 = 0, arg1 = 0, selected = 0, hi = 0, threshold = 0;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const unsigned u = max(max(max(keys[0], keys[1]), max(keys[2], keys[3])),
                                   max(max(keys[4], keys[5]), max(keys[6], keys[7])));
            unsigned top = __reduce_max_sync(0xffffffffu, u);
            if (!k) hi = top;
            if (lane == k) selected = top;
            unsigned ix = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if constexpr (Algo == 1) {
                    if (keys[j] == top) ix = lane + 32 * j;
                }
                keys[j] = keys[j] == top ? 0u : keys[j];
            }
            if constexpr (Algo == 2) {
                unsigned x0 = (original[0] == top ? 1 : 0) | (original[1] == top ? 2 : 0);
                unsigned x1 = (original[2] == top ? 4 : 0) | (original[3] == top ? 8 : 0);
                unsigned x2 = (original[4] == top ? 16 : 0) | (original[5] == top ? 32 : 0);
                unsigned x3 = (original[6] == top ? 64 : 0) | (original[7] == top ? 128 : 0);
                ix = u == top ? lane + (__ffs(x0 | x1 | x2 | x3) - 1) * 32 : 0;
            }
            if (k < 4) arg0 |= ix << (8 * k);
            else arg1 |= ix << (8 * (k - 4));
            threshold = top;
        }
        int count = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) count += original[j] >= threshold;
        const unsigned a0 = __reduce_or_sync(0xffffffffu, arg0), a1 = __reduce_or_sync(0xffffffffu, arg1);
        if (__reduce_add_sync(0xffffffffu, count) == TOPK) {
            id = ((lane < 4 ? a0 : a1) >> (8 * (lane & 3))) & 255;
            value = sm86_unkey(selected);
            peak = sm86_unkey(hi);
            return;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) keys[j] = original[j];
    }
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        unsigned u = max(max(max(keys[0], keys[1]), max(keys[2], keys[3])),
                         max(max(keys[4], keys[5]), max(keys[6], keys[7])));
        const unsigned top = __reduce_max_sync(0xffffffffu, u);
        unsigned idx = 0xffffffffu;
#pragma unroll
        for (int i = 7; i >= 0; --i) if (keys[i] == top) idx = lane + i * 32;
        const unsigned winner = __reduce_min_sync(0xffffffffu, idx);
        if (!k) peak = sm86_unkey(top);
        if (lane == k) { id = winner; value = sm86_unkey(top); }
#pragma unroll
        for (int i = 0; i < 8; ++i) if (winner == i * 32 + lane) keys[i] = 0;
    }
}

static __device__ __forceinline__ bool sm86_last(unsigned* cnt, unsigned blocks) {
    unsigned was;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(was) : "l"(cnt) : "memory");
    return was == blocks - 1;
}

static __device__ unsigned route_time[4096][10], route_row;
static __device__ __forceinline__ unsigned rt_timer() {
    unsigned ticks;
    asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(ticks) :: "memory");
    return ticks;
}

extern "C" int sm86_rt_probe(unsigned* dst) {
    if (!dst) {
        unsigned zero = 0;
        CUDA_CHECK(cudaMemcpyToSymbol(route_row, &zero, 4));
        return 0;
    }
    unsigned count = 0;
    CUDA_CHECK(cudaMemcpyFromSymbol(&count, route_row, 4));
    count = std::min(count, 4096u);
    CUDA_CHECK(cudaMemcpyFromSymbol(dst, route_time, count * 40));
    return (int)count;
}

template<int Tiles, bool Fast, bool Direct, int Algo = -1, bool Merged = false, bool Probe = false>
static __global__ void __launch_bounds__(512) sm86_route_packed(const uint4* __restrict__ q, const bf16* __restrict__ s,
        int m, float* __restrict__ part, unsigned* __restrict__ cnt, float* __restrict__ lg,
        int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh, int* __restrict__ stats,
        const int* __restrict__ gmap, const char* __restrict__ groups, MoeJob* __restrict__ jobs,
        float* __restrict__ jw, int* __restrict__ njobs, ColdTab ct = {}, int ndev = 0, unsigned* coldcnt = nullptr) { QE_IDLE_PROBE_SITE;
    unsigned t0, t1, t2, t3, t4, t5, t6, t7;
    if constexpr (Probe) t0 = rt_timer();
    static_assert(NE == 256 && H == 2048 && RROWS == 272 && TOPK == 8 && NGRP == 4);
    constexpr int tiles = RROWS / 16;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int a = lane / 4, sub = lane % 4;
    const int tile = Merged ? blockIdx.x : blockIdx.x * Tiles + warp / 4, gi = Merged ? warp : blockIdx.y * 4 + warp % 4;
    const bool work = warp < 4 * Tiles && tile < tiles;
    __shared__ float4 partial[Tiles * 4][32];
    __shared__ float2 scale[Tiles * 4][32];
    __shared__ unsigned last;
    if (work) {
        const int k = tile * 16 + gi;
        const int l = a < m ? lane : sub;
        uint4 w[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(q + (k * 4 + i) * 32 + lane);
            b[i] = __ldg(packed_x + (gi * 4 + i) * 32 + l);
        }
        const float s0 = __bfloat162float(s[k * 16 + a]);
        const float s8 = __bfloat162float(s[k * 16 + a + 8]);
        float c[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            multiply(c, w[i].x, w[i].y, b[i].x, b[i].y);
            multiply(c, w[i].z, w[i].w, b[i].z, b[i].w);
        }
        partial[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
        scale[warp][lane] = make_float2(s0, s8);
    }
    __syncthreads();
    if constexpr (Probe) t1 = rt_timer();
    if (work && !(warp & 3)) {
        float4 acc = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 v = partial[warp + j][lane];
            const float2 z = scale[warp + j][lane];
            acc.x = __fmaf_rn(v.x, z.x, acc.x);
            acc.y = __fmaf_rn(v.y, z.x, acc.y);
            acc.z = __fmaf_rn(v.z, z.y, acc.z);
            acc.w = __fmaf_rn(v.w, z.y, acc.w);
        }
        if constexpr (Merged) partial[warp][lane] = acc;
        else reinterpret_cast<float4*>(part)[(blockIdx.y * tiles + tile) * 32 + lane] = acc;
    }
    __syncthreads();
    if constexpr (Merged) {
        if (!warp) {
            float4 v = partial[0][lane];
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                const float4 z = partial[4 * i][lane];
                v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
            }
            const int e = tile * 16 + a, r = sub * 2;
            if (r < m) {
                lg[r * RROWS + e] = v.x; lg[r * RROWS + e + 8] = v.z;
            }
            if (r + 1 < m) {
                lg[(r + 1) * RROWS + e] = v.y; lg[(r + 1) * RROWS + e + 8] = v.w;
            }
        }
        __syncthreads();
    }
    if constexpr (Probe) t2 = rt_timer();
    if (!t) last = sm86_last(cnt, gridDim.x * gridDim.y);
    __syncthreads();
    if (!last) return;
    if constexpr (Probe) t3 = rt_timer();
    __shared__ float vals[8][RROWS];
    __shared__ __align__(16) float coeff[NE + 1][8];
    __shared__ unsigned hits[8];
    const int ex = t / 2;
    int4 gi4 = __ldg(reinterpret_cast<const int4*>(gmap) + ex);
    if (t < 8) {
        hits[t] = 0;
        coeff[NE][t] = 0.f;
    }
    reinterpret_cast<float4*>(coeff)[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (!Merged) {
#pragma unroll
    for (int it = t; it < tiles * 32; it += 512) {
        float4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __ldcg(reinterpret_cast<const float4*>(part) + j * tiles * 32 + it);
        float4 out = v[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            out.x += v[j].x; out.y += v[j].y; out.z += v[j].z; out.w += v[j].w;
        }
        const int e = (it / 32) * 16 + a, r = sub * 2;
        if (r < m) {
            vals[r][e] = out.x; vals[r][e + 8] = out.z;
            lg[r * RROWS + e] = out.x; lg[r * RROWS + e + 8] = out.z;
        }
        if (r + 1 < m) {
            vals[r + 1][e] = out.y; vals[r + 1][e + 8] = out.w;
            lg[(r + 1) * RROWS + e] = out.y; lg[(r + 1) * RROWS + e + 8] = out.w;
        }
    }
    }
    __syncthreads();
    if constexpr (Probe) t4 = rt_timer();
    if (warp < m) {
        unsigned id = 0;
        float value = 0.f, peak = 0.f;
        if constexpr (Algo == -1) {
        unsigned keys[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) keys[i] = sm86_key(vals[warp][i * 32 + lane]);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            unsigned u;
            if constexpr (Fast) {
                u = max(max(max(keys[0], keys[1]), max(keys[2], keys[3])),
                        max(max(keys[4], keys[5]), max(keys[6], keys[7])));
            } else {
                u = keys[0];
#pragma unroll
                for (int i = 1; i < 8; ++i) u = max(u, keys[i]);
            }
            const unsigned top = __reduce_max_sync(0xffffffffu, u);
            unsigned idx = 0xffffffffu;
#pragma unroll
            for (int i = 7; i >= 0; --i)
                if (keys[i] == top) idx = lane + i * 32;
            const unsigned winner = __reduce_min_sync(0xffffffffu, idx);
            if (k == 0) peak = sm86_unkey(top);
            if (lane == k) {
                id = winner;
                value = sm86_unkey(top);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (winner == i * 32 + lane) keys[i] = 0;
        }
        } else sm86_elect<Algo>(Merged ? lg + warp * RROWS : vals[warp], Merged, id, value, peak);
        if constexpr (Probe) t5 = rt_timer();
        const float v = lane < TOPK ? __expf(value - peak) : 0.f;
        float tot = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane < TOPK) {
            const float z = v / tot;
            gsel[warp * TOPK + lane] = id;
            gw[warp * TOPK + lane] = z;
            coeff[id][warp] = z;
            atomicOr(hits + id / 32, 1u << (id % 32));
            if (stats) atomicAdd(stats + id, 1);
        }
        if (lane == 0) {
            const float z = 1.f / (1.f + __expf(-(0.f + (Merged ? __ldcg(lg + warp * RROWS + NE) : vals[warp][NE]))));
            coeff[NE][warp] = z;
            gsh[warp] = z;
        }
    }
    __syncthreads();
    if constexpr (Probe) t6 = rt_timer();
    unsigned masks[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) masks[i] = hits[i];
    int total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += __popc(masks[i]);
    if (t < 4) {
        MoeJob shared;
        sh8_fix(shared, gmap, t);
        const int j = total * 4 + t;
        jobs[j] = shared;
        *reinterpret_cast<float4*>(jw + j * MAXM) = *reinterpret_cast<const float4*>(coeff[NE]);
        *reinterpret_cast<float4*>(jw + j * MAXM + 4) = *reinterpret_cast<const float4*>(coeff[NE] + 4);
        if (t == 0) {
            *njobs = (total + 1) * 4;
            *cnt = 0;
        }
    }
    const unsigned bits = hits[ex / 32];
    if (bits & (1u << (ex % 32))) {
        int rank = __popc(bits & ((1u << (ex % 32)) - 1));
#pragma unroll
        for (int i = 0; i < 7; ++i) rank += i < ex / 32 ? __popc(masks[i]) : 0;
        const float4 lo = *reinterpret_cast<const float4*>(coeff[ex]);
        const float4 hi = *reinterpret_cast<const float4*>(coeff[ex] + 4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = rank * 4 + (t & 1) + k * 2;
            const int li = k ? (t & 1 ? gi4.w : gi4.z) : (t & 1 ? gi4.y : gi4.x);
            const char* p = Direct ? groups + size_t(li) * GRP_BYTES4 : grp_ptr(groups, li, ndev, ct, coldcnt);
            MoeJob job;
            job.gq = reinterpret_cast<const uint4*>(p);
            job.gs = reinterpret_cast<const __half*>(p + GG_Q);
            job.dq = reinterpret_cast<const uint4*>(p + GG_Q + GG_S);
            job.ds = reinterpret_cast<const __half*>(p + GG_Q + GG_S + GD_Q);
            jobs[j] = job;
            *reinterpret_cast<float4*>(jw + j * MAXM) = lo;
            *reinterpret_cast<float4*>(jw + j * MAXM + 4) = hi;
        }
    }
    if constexpr (Probe) {
        t7 = rt_timer();
        __syncthreads();
        if (!t) {
            const unsigned t8 = rt_timer(), r = atomicAdd(&route_row, 1u);
            if (r < 4096) {
                unsigned* a = route_time[r];
                a[0] = blockIdx.x; a[1] = blockIdx.y;
                a[2] = t1 - t0; a[3] = t2 - t1; a[4] = t3 - t2; a[5] = t4 - t3;
                a[6] = t5 - t4; a[7] = t6 - t5; a[8] = t7 - t6; a[9] = t8 - t7;
            }
        }
    }
}

void sm86_route_regs(int mode, const uint4* q, const bf16* s, const bf16* x, int m,
        float* part, unsigned* cnt, float* lg, int* gsel, float* gw, float* gsh, int* stats, const int* gmap,
        const char* groups, ColdTab ct, int ndev, MoeJob* jobs, float* jw, int* njobs, unsigned* coldcnt, cudaStream_t st) {
    if (mode >= 28) {
        auto cold = [&]<int T, bool Merged>() {
            dim3 grid = Merged ? dim3(17) : dim3((17 + T - 1) / T, 4);
            sm86_route_packed<T, true, false, 1, Merged><<<grid, 512, 0, st>>>(q, s, m, part, cnt, lg,
                      gsel, gw, gsh, stats, gmap, groups, jobs, jw, njobs, ct, ndev, coldcnt);
        };
        if (mode == 28) cold.template operator()<2, false>();
        else if (mode == 29) cold.template operator()<4, false>();
        else cold.template operator()<4, true>();
        return;
    }
    CHECK(ndev >= NE * NGRP, "sm86 direct routing requires all groups resident");
    auto run = [&]<int T, bool F>() {
        sm86_route_packed<T, F, true><<<dim3((17 + T - 1) / T, 4), 512, 0, st>>>(q, s, m, part, cnt, lg,
                  gsel, gw, gsh, stats, gmap, groups, jobs, jw, njobs);
    };
    auto alt = [&]<int T, int Algo, bool Merged = false>() {
        dim3 grid = Merged ? dim3(17) : dim3((17 + T - 1) / T, 4);
        sm86_route_packed<T, true, true, Algo, Merged><<<grid, 512, 0, st>>>(q, s, m, part, cnt, lg,
                  gsel, gw, gsh, stats, gmap, groups, jobs, jw, njobs);
    };
    if (mode == 22) sm86_route_packed<2, true, true, 1, false, true><<<dim3(9,4), 512, 0, st>>>(q,s,m,part,cnt,lg,
                  gsel,gw,gsh,stats,gmap,groups,jobs,jw,njobs);
    else if (mode == 23) alt.template operator()<2, 3>();
    else if (mode == 24) alt.template operator()<2, 4>();
    else if (mode == 25) alt.template operator()<1, 3>();
    else if (mode == 26) alt.template operator()<4, 3>();
    else if (mode == 27) alt.template operator()<4, 3, true>();
    else if (mode == 14) alt.template operator()<2, 0>();
    else if (mode == 15) alt.template operator()<2, 1>();
    else if (mode == 16) alt.template operator()<2, 2>();
    else if (mode == 17) alt.template operator()<4, 1>();
    else if (mode == 18) alt.template operator()<1, 1>();
    else if (mode == 19) alt.template operator()<4, 0, true>();
    else if (mode == 20) alt.template operator()<4, 1, true>();
    else if (mode == 21) alt.template operator()<4, 2, true>();
    else if (mode == 10) run.template operator()<1, true>();
    else if (mode == 11) run.template operator()<2, true>();
    else if (mode == 12) run.template operator()<4, true>();
    else run.template operator()<2, false>();
}
