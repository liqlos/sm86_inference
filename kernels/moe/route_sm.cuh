template<int Tiles>
__global__ void __launch_bounds__(512) sm86_route_sm_tiles(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                 const bf16* __restrict__ x, int m, float* __restrict__ part,
                                                 unsigned* __restrict__ cnt, float* __restrict__ lg,
                                                 int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh,
                                                 int* __restrict__ stats, const int* __restrict__ gmap,
                                                 const char* __restrict__ groups, ColdTab ct, int ndev,
                                                 MoeJob* __restrict__ jobs, float* __restrict__ jw,
                                                 int* __restrict__ njobs, unsigned* __restrict__ coldcnt) {
    QE_IDLE_PROBE_SITE;
    constexpr int K = H, groupsK = K >> 7;
    __shared__ float cs[16][32][4];
    __shared__ float sgs[16][32][2];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const int g = lane >> 2, t = lane & 3;
    {
        const int tile = blockIdx.x * Tiles + (warp >> 2), gi = blockIdx.y * 4 + (warp & 3);
        if ((warp >> 2) < Tiles && tile < RF_TILES) {
            const uint4* qp = q + (size_t)tile * (K >> 5) * 32 + lane;
            const bf16* sp = s + (size_t)tile * groupsK * 16;
            const bool act = g < m;
            const bf16* xr = x + (size_t)(act ? g : 0) * H + 2 * t;
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t a[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], a);


                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0 + 8));
                    const uint32_t b0 = act ? f2h2(f0.x, f0.y) : 0u, b1 = act ? f2h2(f1.x, f1.y) : 0u;
                    mma16(c, a, b0, b1);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) cs[warp][lane][i] = c[i];
            sgs[warp][lane][0] = __bfloat162float(sp[gi * 16 + g]);
            sgs[warp][lane][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
        __syncthreads();
        if ((warp >> 2) < Tiles && tile < RF_TILES && (warp & 3) == 0) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float sg = sgs[warp + j][lane][0], sg8 = sgs[warp + j][lane][1];
                acc[0] += cs[warp + j][lane][0] * sg;
                acc[1] += cs[warp + j][lane][1] * sg;
                acc[2] += cs[warp + j][lane][2] * sg8;
                acc[3] += cs[warp + j][lane][3] * sg8;
            }
            *reinterpret_cast<float4*>(part + (((size_t)blockIdx.y * RF_TILES + tile) * 32 + lane) * 4) =
                make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
}
template<bool Sorted>
__global__ void __launch_bounds__(512) sm86_route_sm_finish(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                 const bf16* __restrict__ x, int m, float* __restrict__ part,
                                                 unsigned* __restrict__ cnt, float* __restrict__ lg,
                                                 int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh,
                                                 int* __restrict__ stats, const int* __restrict__ gmap,
                                                 const char* __restrict__ groups, ColdTab ct, int ndev,
                                                 MoeJob* __restrict__ jobs, float* __restrict__ jw,
                                                 int* __restrict__ njobs, unsigned* __restrict__ coldcnt) {
    QE_IDLE_PROBE_SITE;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    constexpr bool Parallel = true;
    __shared__ float lgs[8][RROWS];
    __shared__ float wsel[8][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[8];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    __shared__ __align__(8) signed char ksel[NE][8];
    constexpr bool RF_ALL = NE == 512;
    const bool eh = RF_ALL || e < NE;
    int gm[NGRP];
#pragma unroll
    for (int gg = 0; gg < NGRP; gg++) gm[gg] = eh ? gmap[e * NGRP + gg] : -1;
    if (eh) {
        hitm[e] = 0;
        *reinterpret_cast<unsigned long long*>(ksel[e]) = ~0ull;
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    constexpr int RF_IT = (RF_TILES * 32 + 511) / 512;
    float4 pv[RF_IT][RF_SPLIT];
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it < RF_TILES * 32)
#pragma unroll
            for (int ks = 0; ks < RF_SPLIT; ks++)
                pv[u][ks] = __ldcg(reinterpret_cast<const float4*>(part + ((size_t)ks * RF_TILES * 32 + it) * 4));
    }
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it >= RF_TILES * 32) continue;
        const int tile = it >> 5, ln = it & 31;
        float4 a = pv[u][0];
#pragma unroll
        for (int ks = 1; ks < RF_SPLIT; ks++) {
            const float4 b = pv[u][ks];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const int gg = ln >> 2, tt = ln & 3, n0 = 2 * tt, n1 = 2 * tt + 1, r0 = tile * 16 + gg;
        if (n0 < m) { lgs[n0][r0] = a.x; lgs[n0][r0 + 8] = a.z; lg[(size_t)n0 * RROWS + r0] = a.x; lg[(size_t)n0 * RROWS + r0 + 8] = a.z; }
        if (n1 < m) { lgs[n1][r0] = a.y; lgs[n1][r0 + 8] = a.w; lg[(size_t)n1 * RROWS + r0] = a.y; lg[(size_t)n1 * RROWS + r0 + 8] = a.w; }
    }
    __syncthreads();
    if (warp < m) {
        const int tr = warp;
        unsigned key[NWE];
#pragma unroll
        for (int i = 0; i < NWE; i++) key[i] = fkey(lgs[tr][lane + 32 * i]);
        float myv = 0.f, top = 0.f;
        int myi = 0;
        if constexpr (Sorted) {
            int idx[NWE];
#pragma unroll
            for (int i = 0; i < NWE; ++i) idx[i] = i;
#pragma unroll
            for (int size = 2; size <= NWE; size <<= 1) {
#pragma unroll
                for (int d = size >> 1; d > 0; d >>= 1) {
#pragma unroll
                    for (int i = 0; i < NWE; ++i) {
                        const int j = i ^ d;
                        if (j > i) {
                            const bool descending = (i & size) == 0;
                            const bool greater = key[i] > key[j] || (key[i] == key[j] && idx[i] < idx[j]);
                            if (descending ? !greater : greater) {
                                const unsigned v = key[i]; key[i] = key[j]; key[j] = v;
                                const int z = idx[i]; idx[i] = idx[j]; idx[j] = z;
                            }
                        }
                    }
                }
            }
            int pos = 0;
            for (int k = 0; k < TOPK; ++k) {
                unsigned lm = 0u;
                int li = 0;
#pragma unroll
                for (int i = 0; i < NWE; ++i)
                    if (pos == i) { lm = key[i]; li = idx[i]; }
                const unsigned M = __reduce_max_sync(0xffffffffu, lm);
                const unsigned I = __reduce_min_sync(0xffffffffu, lm == M ? (unsigned)(lane + 32 * li) : 0xffffffffu);
                if (k == 0) top = kfloat(M);
                if (lane == k) { myv = kfloat(M); myi = (int)I; }
                if (lane == (int)(I & 31)) ++pos;
            }
        } else {
            unsigned lm = key[0];
            int li = 0;
#pragma unroll
            for (int i = 1; i < NWE; ++i) if (key[i] > lm) { lm = key[i]; li = i; }
            for (int k = 0; k < TOPK; ++k) {
                const unsigned M = __reduce_max_sync(0xffffffffu, lm);
                const unsigned I = __reduce_min_sync(0xffffffffu, lm == M ? (unsigned)(lane + 32 * li) : 0xffffffffu);
                if (k == 0) top = kfloat(M);
                if (lane == k) { myv = kfloat(M); myi = (int)I; }
                if (lane == (int)(I & 31)) {
#pragma unroll
                    for (int i = 0; i < NWE; ++i) if (i == li) key[i] = 0u;
                    lm = key[0]; li = 0;
#pragma unroll
                    for (int i = 1; i < NWE; ++i) if (key[i] > lm) { lm = key[i]; li = i; }
                }
            }
        }
        const float v = lane < TOPK ? __expf(myv - top) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane < TOPK) {
            const float wgt = v / tot;
            gsel[tr * TOPK + lane] = myi;
            gw[tr * TOPK + lane] = wgt;
            wsel[tr][lane] = wgt;
            hitm[myi] = 1;
            ksel[myi][tr] = (signed char)lane;
            if (stats) atomicAdd(stats + myi, 1);
        }
        if (lane == 0) {
            const float sh = sigm(0.f + lgs[tr][NE]);
            gsh[tr] = sh;
            shw[tr] = sh;
        }
    }
    __syncthreads();
    int c = 0;
    if (eh && hitm[e])
#pragma unroll
        for (int gg = 0; gg < NGRP; gg++) c += gm[gg] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    const int wt = lane < 16 ? wtot[lane] : 0;
    int prefix = wt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += v;
    }
    base = warp ? __shfl_sync(0xffffffffu, prefix, warp - 1) : 0;
    total = __shfl_sync(0xffffffffu, prefix, 15);
    if constexpr (Parallel) {
        __shared__ int offsets[NE];
        if (eh) offsets[e] = base + inc - c;
        __syncthreads();
        const int ex = e / 2;
        if (ex < NE && hitm[ex]) {
            for (int gg = e % 2; gg < NGRP; gg += 2) {
                const int li = gmap[ex * NGRP + gg];
                if (li < 0) continue;
                int j = offsets[ex];
                for (int h = 0; h < gg; ++h) j += gmap[ex * NGRP + h] >= 0;
                jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, -1);
                for (int tt = 0; tt < m; ++tt) {
                    const int k = ksel[ex][tt];
                    jw[j * MAXM + tt] = k >= 0 ? wsel[tt][k] : 0.f;
                }
            }
        }
        if (e < NGRP && shg[e] >= 0) {
            int j = total;
            for (int h = 0; h < e; ++h) j += shg[h] >= 0;
            jobs[j] = grp_job(groups, shg[e], ndev, ct, coldcnt, gmap, e);
            for (int tt = 0; tt < m; ++tt) jw[j * MAXM + tt] = shw[tt];
        }
        if (e == 0) {
            int ns = 0;
            for (int gg = 0; gg < NGRP; ++gg) ns += shg[gg] >= 0;
            *njobs = total + ns;
            *cnt = 0u;
        }
    } else {
        auto emit = [&](int ex, int j, bool shared) {
            for (int gg = 0; gg < NGRP; gg++) {
                const int li = shared ? shg[gg] : gm[gg];
                if (li < 0) continue;
                MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? gg : -1);
                jobs[j] = jb;
                for (int tt = 0; tt < m; tt++) {
                    float w = 0.f;
                    if (shared) w = shw[tt];
                    else if (ksel[ex][tt] >= 0) w = wsel[tt][ksel[ex][tt]];
                    jw[j * MAXM + tt] = w;
                }
                j++;
            }
        };
        if (c) emit(e, base + inc - c, false);
        if (e == 0) {
            int ns = 0;
            for (int gg = 0; gg < NGRP; gg++) ns += shg[gg] >= 0;

            emit(NE, total, true);
            *njobs = total + ns;
        
        *cnt = 0u;
    }

    }
}

inline void sm86_route_sm(int mode, const uint4* q, const bf16* s, const bf16* x, int m,
                       float* part, unsigned* cnt, float* lg, int* gsel, float* gw, float* gsh,
                       int* stats, const int* gmap, const char* groups, ColdTab ct, int ndev,
                       MoeJob* jobs, float* jw, int* njobs, unsigned* coldcnt, cudaStream_t st) {
    auto tiles = [&]<int T>() {
        sm86_route_sm_tiles<T><<<dim3((RF_TILES + T - 1) / T, RF_SPLIT), 512, 0, st>>>(q, s, x, m, part, cnt, lg, gsel, gw, gsh, stats, gmap, groups, ct, ndev, jobs, jw, njobs, coldcnt);
    };
    if (mode == 7) tiles.template operator()<2>();
    else if (mode == 8) tiles.template operator()<1>();
    else tiles.template operator()<4>();
    if (mode == 9) sm86_route_sm_finish<true><<<1, 512, 0, st>>>(q, s, x, m, part, cnt, lg, gsel, gw, gsh, stats, gmap, groups, ct, ndev, jobs, jw, njobs, coldcnt);
    else sm86_route_sm_finish<false><<<1, 512, 0, st>>>(q, s, x, m, part, cnt, lg, gsel, gw, gsh, stats, gmap, groups, ct, ndev, jobs, jw, njobs, coldcnt);
}
