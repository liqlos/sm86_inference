#pragma once

template<int Mode>
constexpr size_t SM86_PP_RETAIN_SMEM = (size_t)4 * (Mode == 1 ? 1 : 2) * QD_KEYS * HD + 2 * (NQ / NKV) * HD * sizeof(__half);

template<int Mode, int Tweak = 0>
__global__ void __launch_bounds__(128, Mode == 1 ? 3 : 2) sm86_rowp_retain(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
        const uint8_t* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
        const int* __restrict__ pos0, const __grid_constant__ AttnDst dst, Plan p, const __grid_constant__ Xchg xq,
        const int* __restrict__ sel, const int* __restrict__ nsel, int lbmax, int m, const int* __restrict__ rbase, KvMap km = KvMap{}, bool q16 = false) {
    constexpr int HPG = NQ / NKV, Pitch = HD;
    static_assert(HPG == 8 && IDX_R == 4 && HD == 256);
    static_assert(Mode == 1 || Mode == 2);
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ int lst[2 * RP_CAP], s_n[3], s_wc[3][4];
    __shared__ float kss[2][4][QD_KEYS], vss[2][4][QD_KEYS];
    const int kvh = blockIdx.y, t0 = 2 * blockIdx.x, warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const bool two = t0 + 1 < m;
    int ns[2], nb[2], rc[2], tl[2];
    for (int r = 0; r < 2; ++r) {
        const int t = two || r == 0 ? t0 + r : t0;
        const int pos = *pos0 + t;
        rc[r] = IDX_R * ((pos + 1) / IDX_R);
        ns[r] = sel ? nsel[t] : -1;
        nb[r] = ns[r] < 0 ? rc[r] / IDX_R : ns[r];
        tl[r] = pos + 1 - rc[r];
    }
    if (!two) { nb[1] = 0; tl[1] = 0; }
    auto blk = [&](int r, int i) { return ns[r] < 0 ? i : sel[(size_t)(t0 + r) * lbmax + i]; };
    constexpr int MaxBitmapBlocks = 131072;
    static_assert((MaxBitmapBlocks / 32) * sizeof(unsigned) <= SM86_PP_RETAIN_SMEM<Mode>);
    const int pitch = (lbmax + 31) / 32;
    const bool fit = lbmax <= MaxBitmapBlocks && nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
    }
    if (fit) {
        unsigned* bits = reinterpret_cast<unsigned*>(qd_sm);
        // A 524288-token window needs 16 KiB per bitmap. Reuse one
        // bitmap for both directions so Mode 1 also fits at full length.
        constexpr int Items = RP_CAP / 128;
        unsigned common[2] = {};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            for (int i = threadIdx.x; i < pitch; i += 128) bits[i] = 0;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                if (k < nb[1 - r]) {
                    const int b = blk(1 - r, k);
                    atomicOr(bits + (b >> 5), 1u << (b & 31));
                }
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                if (k < nb[r]) {
                    const int b = blk(r, k);
                    common[r] |= ((bits[b >> 5] >> (b & 31)) & 1u) << i;
                }
            }
            __syncthreads();
        }
        const unsigned lower = (1u << lane) - 1u;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int r = c == 2;
            int count = 0;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                const int b = k < nb[r] ? blk(r, k) : -1;
                const bool shared = (common[r] >> i) & 1u;
                count += __popc(__ballot_sync(0xffffffffu, b >= 0 && shared == (c == 0)));
            }
            if (!lane) s_wc[c][warp] = count;
        }
        __syncthreads();
        if (threadIdx.x < 3) {
            const int c = threadIdx.x;
            s_n[c] = s_wc[c][0] + s_wc[c][1] + s_wc[c][2] + s_wc[c][3];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int r = c == 2;
            int base = c == 0 ? 0 : c == 1 ? s_n[0] : nb[0];
#pragma unroll
            for (int w = 0; w < 4; ++w) if (w < warp) base += s_wc[c][w];
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                const int b = k < nb[r] ? blk(r, k) : -1;
                const bool shared = (common[r] >> i) & 1u;
                const bool use = b >= 0 && shared == (c == 0);
                const unsigned mask = __ballot_sync(0xffffffffu, use);
                if (use) lst[base + __popc(mask & lower)] = b;
                base += __popc(mask);
            }
        }
    }
    __syncthreads();
    const int both = fit ? s_n[0] : 0;
    const int nb0 = fit ? s_n[1] : nb[0], nb1 = fit ? s_n[2] : nb[1];
    const int nk[3] = {both * IDX_R, nb0 * IDX_R + tl[0], nb1 * IDX_R + tl[1]};
    auto key_count = [&](int s) {
        if constexpr (Tweak & 1) return s == 0 ? nk[0] : s == 1 ? nk[1] : nk[2];
        else return nk[s];
    };
    auto key_pos = [&](int s, int i) {
        const int blocks = s == 0 ? both : s == 1 ? nb0 : nb1;
        if (i >= blocks * IDX_R) return (s == 1 ? rc[0] : rc[1]) + i - blocks * IDX_R;
        const int b = fit ? lst[(s == 0 ? 0 : s == 1 ? both : nb[0]) + i / IDX_R] : s == 1 ? blk(0, i / IDX_R) : blk(1, i / IDX_R);
        return b * IDX_R + i % IDX_R;
    };
    const int nt[3] = {(nk[0] + QD_KEYS - 1) / QD_KEYS, (nk[1] + QD_KEYS - 1) / QD_KEYS,
                       (nk[2] + QD_KEYS - 1) / QD_KEYS};
    constexpr int Slots = Mode == 1 ? 1 : 2;
    uint32_t* qsm = reinterpret_cast<uint32_t*>(qd_sm + (size_t)4 * Slots * QD_KEYS * Pitch);
    for (int i = threadIdx.x; i < 2 * (HD / 16) * 2 * 32; i += 128) {
        const int laneq = i & 31, part = (i >> 5) & 1, kk = (i >> 6) % (HD / 16), r = i / ((HD / 16) * 64);
        const int t = t0 + (two ? r : 0), h = kvh * HPG + (laneq >> 2);
        const int c = kk * 16 + (laneq & 3) * 2 + part * 8;
        const float2 q = __ldcg(reinterpret_cast<const float2*>(qb + ((size_t)t * (NQ + 4) + h) * HD + c));
        const int at = Tweak & 2048 ? ((kk*2 + r) * 32 + laneq)*2 + part : Tweak & 2 ? (kk * 32 + laneq) * 4 + 2 * r + part : i;
        qsm[at] = f2h2(q.x * (1.f / 16.f), q.y * (1.f / 16.f));
    }
    __syncthreads();
    if (rbase) kv_region<false>((size_t)rbase[t0], kc, vc, ks, vs);
    RpRow R[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < HD / 16; ++j)
            R[r].o[j][0] = R[r].o[j][1] = R[r].o[j][2] = R[r].o[j][3] = 0.f;
    unsigned char* buf = qd_sm + (size_t)warp * Slots * QD_KEYS * Pitch;
    auto stream = [&](int t) { return t < nt[0] ? 0 : t < nt[0] + nt[1] ? 1 : 2; };
    auto start = [&](int t, int s) { return (t - (s == 0 ? 0 : s == 1 ? nt[0] : nt[0] + nt[1])) * QD_KEYS; };
    constexpr bool early_v = Tweak & 8192, reg_scale = Tweak & 16384, row_load = Tweak & 32768;
    static_assert(!(early_v || reg_scale || row_load) || Mode == 2);
    float next_k = 0.f, next_v = 0.f;
    auto stage = [&](int t, bool value, int slot) {
        const int s = stream(t), k0 = start(t, s), k = k0 + (lane >> (row_load ? 4 : 3)) * 4;
        const int first = k < key_count(s) ? key_pos(s, k) : 0;
        const int second = row_load && k + 8 < key_count(s) ? key_pos(s, k + 8) : 0;
        unsigned char* out = buf + (size_t)slot * QD_KEYS * Pitch;
        const uint8_t* srcbuf = value ? vc : kc;
        constexpr int policy = (Tweak >> 7) & 7;
        unsigned long long hint = 0;
        if constexpr (policy >= 1 && policy <= 4) {
            unsigned long long keep, stream_hint;
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(stream_hint));
            if constexpr (policy == 1) hint = s == 0 ? keep : stream_hint;
            if constexpr (policy == 2) hint = first < 2048 ? keep : stream_hint;
            if constexpr (policy == 3) hint = stream_hint;
            if constexpr (policy == 4) hint = keep;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int key = k - k0 + j + (row_load ? 8 * h : 0);
                const bool ok = k0 + key < key_count(s);
                const size_t row = ok ? (size_t)((row_load && h ? second : first) + j) : 0;
                const uint8_t* src = srcbuf + (row * NKV + kvh) * HD;
                const int col = row_load ? (lane & 15) * 16 : (lane & 7) * 16 + h * 128;
                const unsigned addr = (unsigned)__cvta_generic_to_shared(out + key * Pitch + (col ^ ((key & 7) * 16)));
                if constexpr (policy >= 1 && policy <= 4)
                    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::
                        "r"(addr), "l"(src + col), "r"(ok ? 16 : 0), "l"(hint) : "memory");
                else if constexpr (policy == 5)
                    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" ::
                        "r"(addr), "l"(src + col), "r"(ok ? 16 : 0) : "memory");
                else if constexpr (policy == 6)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                        "r"(addr), "l"(src + col), "r"(ok ? 16 : 0) : "memory");
                else
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                        "r"(addr), "l"(src + col), "r"(ok ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if constexpr (reg_scale) {
            if (!value) {
                const int i = k0 + (lane & 15);
                const size_t row = (size_t)(i < key_count(s) ? key_pos(s,i) : 0) * NKV + kvh;
                next_k = i < key_count(s) ? ks[row] * 256.f : 0.f;
                next_v = i < key_count(s) ? vs[row] * 256.f : 0.f;
            }
        } else if (!value && lane < QD_KEYS) {
            const int i = k0 + lane;
            const size_t row = (size_t)(i < key_count(s) ? key_pos(s, i) : 0) * NKV + kvh;
            kss[(t >> 2) & 1][warp][lane] = i < key_count(s) ? ks[row] * 256.f : 0.f;
            vss[(t >> 2) & 1][warp][lane] = i < key_count(s) ? vs[row] * 256.f : 0.f;
        }
    };
    const int total = nt[0] + nt[1] + nt[2];
    if constexpr (Mode == 2) {
        if (warp < total) { stage(warp, false, 0); stage(warp, true, 1); }
    }
    auto cycle = [&]<int Part>(int t) {
        const int s = Part < 0 ? stream(t) : Part, k0 = start(t, s);
        const bool r0 = s != 2, r1 = s != 1, next = t + 4 < total;
        if constexpr (Mode == 1) stage(t, false, 0);
        if constexpr (Mode == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
        unsigned tile[4];
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            uint32_t a[4], b0[2], b1[2];
            if constexpr (Tweak & 16) {
                constexpr bool twice = Tweak & 64;
                if (!twice || !(kk & 1)) {
                    const int key = lane & 15;
                    const int col = (kk + (twice ? lane >> 4 : 0)) ^ (key & 7);
                    const unsigned addr = (unsigned)__cvta_generic_to_shared(buf + key * Pitch + 16 * col);
                    if constexpr (twice)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(tile[0]), "=r"(tile[1]), "=r"(tile[2]), "=r"(tile[3]) : "r"(addr) : "memory");
                    else
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(tile[0]), "=r"(tile[1]) : "r"(addr) : "memory");
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned x = tile[h + (twice ? (kk & 1) * 2 : 0)];
                    if constexpr (Tweak & 32) sm86_pair_bits(x, a[h], a[h+2]);
                    else {
                        a[h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                        a[h+2] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                    }
                }
            } else if constexpr (Tweak & 524288) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int key = g + h * 8;
                    const int col = (kk * 16 + (t4 & 1) * 8 + (t4 >> 1) * 4) ^ ((key & 7) * 16);
                    const unsigned w = *reinterpret_cast<const unsigned*>(buf + key * Pitch + col);
                    const unsigned peer = __shfl_xor_sync(0xffffffffu,w,1);
                    const unsigned x = __byte_perm(w,peer,(t4&1) ? 0x3726 : 0x5140);
                    a[h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                    a[h+2] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                }
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int key = g + h * 8, col = (kk * 16 + t4 * 2) ^ ((key & 7) * 16);
                    const auto* q = reinterpret_cast<const unsigned short*>(buf + key * Pitch + col);
                    if constexpr (Tweak & 4) {
                        auto unpack = [](unsigned word) {
                            const unsigned x = __byte_perm(word, 0, 0x1100);
                            return ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                        };
                        a[h] = unpack(q[0]);
                        a[h + 2] = unpack(q[4]);
                    } else f8x4_h(unsigned(q[0]) | (unsigned(q[4]) << 16), a[h], a[h + 2]);
                }
            }
            if constexpr (Tweak & 2048) {
                const uint2* src = reinterpret_cast<const uint2*>(qsm) + kk * 64 + lane;
                if (r0) { const uint2 q = src[0]; b0[0] = q.x; b0[1] = q.y; }
                if (r1) { const uint2 q = src[32]; b1[0] = q.x; b1[1] = q.y; }
            } else if constexpr (Tweak & 2) {
                uint4 q;
                if constexpr (Tweak & 4096) {
                    const unsigned addr = __cvta_generic_to_shared(qsm + 4*(kk*32 + lane));
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" :
                        "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "r"(addr));
                } else q = reinterpret_cast<const uint4*>(qsm)[kk * 32 + lane];
                b0[0] = q.x; b0[1] = q.y; b1[0] = q.z; b1[1] = q.w;
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    b0[h] = qsm[((kk * 2 + h) * 32) + lane];
                    b1[h] = qsm[(((HD / 16 + kk) * 2 + h) * 32) + lane];
                }
            }
            if (r0) mma16(sc0, a, b0[0], b0[1]);
            if (r1) mma16(sc1, a, b1[0], b1[1]);
        }
        __syncwarp();
        const float kg = next_k, vg = next_v;
        if constexpr (Mode == 1) stage(t, true, 0);
        else if (next) stage(t + 4, false, 0);
        uint32_t pb[2][2] = {};
        if constexpr (reg_scale) {
            const float ka = __shfl_sync(0xffffffffu,kg,g), kb = __shfl_sync(0xffffffffu,kg,g+8);
            const float va = __shfl_sync(0xffffffffu,vg,g), vb = __shfl_sync(0xffffffffu,vg,g+8);
            if (r0) sm86_tile_values<((Tweak >> 16) & 7)>(R[0],sc0,ka,kb,va,vb,k0,key_count(s),g,pb[0]);
            if (r1) sm86_tile_values<((Tweak >> 16) & 7)>(R[1],sc1,ka,kb,va,vb,k0,key_count(s),g,pb[1]);
        } else {
            if (r0) sm86_tile_reg(R[0], sc0, kss[(t >> 2) & 1][warp], vss[(t >> 2) & 1][warp], k0, key_count(s), g, t4, pb[0]);
            if (r1) sm86_tile_reg(R[1], sc1, kss[(t >> 2) & 1][warp], vss[(t >> 2) & 1][warp], k0, key_count(s), g, t4, pb[1]);
        }
        if constexpr (Mode == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else if (next) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        auto read_v = [&](int dp, unsigned* val) {
            const int key = lane & 15, col = (dp * 16 + (lane >> 4) * 16) ^ ((key & 7) * 16);
            const unsigned addr = (unsigned)__cvta_generic_to_shared(buf + (Mode == 1 ? 0 : QD_KEYS * Pitch) + key * Pitch + col);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3]) : "r"(addr));
        };
        unsigned values[HD / 32][4];
        if constexpr (early_v) {
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp += 2) read_v(dp,values[dp/2]);
            __syncwarp();
            if (next) stage(t + 4,true,1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp += 2) {
            unsigned* val = values[dp/2];
            if constexpr (!early_v) read_v(dp,val);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t a[4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned x = val[pair * 2 + h];
                    if constexpr (Tweak & 32) sm86_pair_bits(x, a[2*h], a[2*h+1]);
                    else {
                        a[2 * h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                        a[2 * h + 1] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                    }
                }
                if (r0) mma16(R[0].o[dp + pair], a, pb[0][0], pb[0][1]);
                if (r1) mma16(R[1].o[dp + pair], a, pb[1][0], pb[1][1]);
            }
        }
        __syncwarp();
        if constexpr (Mode == 2 && !early_v) { if (next) stage(t + 4, true, 1); }
    };
    int t = warp;
    if constexpr (Tweak & 1024) {
        for (; t < nt[0]; t += 4) cycle.template operator()<0>(t);
        for (; t < nt[0] + nt[1]; t += 4) cycle.template operator()<1>(t);
        for (; t < total; t += 4) cycle.template operator()<2>(t);
    } else {
        for (; t < total; t += 4) cycle.template operator()<-1>(t);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        R[r].la += __shfl_xor_sync(0xffffffffu, R[r].la, 8);
        R[r].lb += __shfl_xor_sync(0xffffffffu, R[r].lb, 8);
        R[r].la += __shfl_xor_sync(0xffffffffu, R[r].la, 16);
        R[r].lb += __shfl_xor_sync(0xffffffffu, R[r].lb, 16);
        if (g == 0) {
            wm[warp][8 * r + 2 * t4] = R[r].ma; wm[warp][8 * r + 2 * t4 + 1] = R[r].mb;
            wl[warp][8 * r + 2 * t4] = R[r].la; wl[warp][8 * r + 2 * t4 + 1] = R[r].lb;
        }
    }
    __syncthreads();
    float fa[2], fb[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float ma = -INFINITY, mb = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) { ma = fmaxf(ma, wm[w][8 * r + 2 * t4]); mb = fmaxf(mb, wm[w][8 * r + 2 * t4 + 1]); }
        fa[r] = R[r].ma == -INFINITY ? 0.f : __expf(R[r].ma - ma);
        fb[r] = R[r].mb == -INFINITY ? 0.f : __expf(R[r].mb - mb);
    }
    __syncthreads();
    const int active = two ? 2 : 1;
    if constexpr (Tweak & 8) {
        constexpr int Pitch2 = HD / 2 + 2;
        constexpr int Stride = HPG * Pitch2;
        static_assert(4 * Stride * sizeof(float2) <= SM86_PP_RETAIN_SMEM<Mode>);
        float2* tmp = reinterpret_cast<float2*>(qd_sm);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r && !two) break;
#pragma unroll
            for (int dp = 0; dp < HD / 16; ++dp)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float f = e ? fb[r] : fa[r];
                    tmp[warp * Stride + (2 * t4 + e) * Pitch2 + dp * 8 + g] =
                        make_float2(__fmul_rn(R[r].o[dp][e], f), __fmul_rn(R[r].o[dp][2 + e], f));
                }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < HPG; ++h) {
                const int k = h * Pitch2 + threadIdx.x;
                float2 z = tmp[k];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    const float2 t = tmp[k + w * Stride];
                    z.x = __fadd_rn(z.x, t.x); z.y = __fadd_rn(z.y, t.y);
                }
                float* out = dst.o[0] + ((size_t)(t0 + r) * NQ + kvh * HPG + h) * (HD + 2);
                reinterpret_cast<float2*>(out)[threadIdx.x] = z;
            }
            __syncthreads();
        }
    } else {
        float* acc = reinterpret_cast<float*>(qd_sm);
        for (int w = 0; w < 4; ++w) {
            if (warp == w) {
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int dp = 0; dp < HD / 16; ++dp)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int d = dp * 16 + 2 * g + (e >> 1), h = 8 * r + 2 * t4 + (e & 1);
                            float* dstp = acc + (size_t)h * QD_MS + d;
                            float a = __fmul_rn(R[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
                            if (w != 0) a = __fadd_rn(*dstp, a);
                            *dstp = a;
                        }
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < active * HPG * HD; i += 128) {
            const int row = i / HD, d = i % HD, r = row / HPG;
            dst.o[0][((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = acc[(size_t)row * QD_MS + d];
        }
    }
    if (threadIdx.x < active * HPG) {
        const int row = threadIdx.x, r = row / HPG;
        float ma = -INFINITY, l = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) ma = fmaxf(ma, wm[w][row]);
#pragma unroll
        for (int w = 0; w < 4; ++w) if (wm[w][row] != -INFINITY) l += __expf(wm[w][row] - ma) * wl[w][row];
        float* out = dst.o[0] + ((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2);
        out[HD] = ma; out[HD + 1] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0; *xq.seq = s_s;
            __threadfence();
        }
    }
}
