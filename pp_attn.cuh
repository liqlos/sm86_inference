template<int Rescale = 0>
__device__ __forceinline__ void sm86_tile_values(RpRow& R, float sc[4], float kg, float kg8, float vg, float vg8,
        int k0, int nk, int g, uint32_t* result) {
    // sc: S^T of 16 keys (rows g / g + 8) x heads 2 t4 (+1); keys k0 + key valid while < nk
    const bool okg = k0 + g < nk, okg8 = k0 + g + 8 < nk;
    {
        sc[0] = okg ? sc[0] * kg : -INFINITY;
        sc[1] = okg ? sc[1] * kg : -INFINITY;
        sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
        sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
    }
    float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) {
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
    }
    const float nma = fmaxf(R.ma, mxa), nmb = fmaxf(R.mb, mxb);
    const float ca = nma == -INFINITY ? 1.f : __expf(R.ma - nma);
    const float cb = nmb == -INFINITY ? 1.f : __expf(R.mb - nmb);
    sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
    sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
    sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
    sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
    {
        const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
        const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
        float lsa = 0.f, lsb = 0.f;
        lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
        lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
        R.la = R.la * ca + lsa;
        R.lb = R.lb * cb + lsb;
    }
    R.ma = nma;
    R.mb = nmb;
    if constexpr (Rescale >= 3) {
        if (Rescale == 3 ? __any_sync(0xffffffffu,ca != 1.f) : ca != 1.f) {
#pragma unroll
            for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][2] *= ca; }
        }
        if (Rescale == 3 ? __any_sync(0xffffffffu,cb != 1.f) : cb != 1.f) {
#pragma unroll
            for (int j = 0; j < HD / 16; j++) { R.o[j][1] *= cb; R.o[j][3] *= cb; }
        }
    } else if (Rescale == 0 || (Rescale == 1 ? ca != 1.f || cb != 1.f : __any_sync(0xffffffffu,ca != 1.f || cb != 1.f))) {
#pragma unroll
        for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb; }
    }
    const __half2 u = __floats2half2_rn(sc[0] * vg, sc[1] * vg);
    const __half2 v = __floats2half2_rn(sc[2] * vg8, sc[3] * vg8);
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result[0]) : "r"(*reinterpret_cast<const uint32_t*>(&u)));
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result[1]) : "r"(*reinterpret_cast<const uint32_t*>(&v)));
}
__device__ __forceinline__ void sm86_tile_reg(RpRow& R, float sc[4], const float* kss, const float* vss, int k0, int nk, int g, int t4,
                                        uint32_t* result, float factor = 1.f) {
    sm86_tile_values(R,sc,kss[g]*factor,kss[g+8]*factor,vss[g]*factor,vss[g+8]*factor,k0,nk,g,result);
}
static __device__ __forceinline__ void sm86_pair_bits(unsigned a, unsigned& first, unsigned& second) {
    first = a & 0xbf80bf80u;
    second = ((a & 0x007f007fu) << 7) | ((a & 0x40004000u) << 1);
}

template<int Mode>
__global__ void __launch_bounds__(128, 2) sm86_rowp(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                     Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                     int lbmax, int m, const int* __restrict__ rbase, KvMap km, bool q16 = false) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowp: 8 q heads per kv head");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[Mode >= 4 ? 1 : 4][2][16][8 + 2];
    __shared__ int lst[3][RP_CAP];  // block ids: both, only row 0, only row 1
    __shared__ int s_n[3], s_wc[3][4];
    constexpr int Rows = Mode == 3 || Mode == 13 ? 1 : 2;
    const int rr = Rows == 1 ? (Mode == 13 ? blockIdx.x : blockIdx.y) & 1 : 0;
    constexpr bool group = Mode == 8 || Mode == 10 || Mode == 12 || Mode >= 13;
    const int kvh = group ? blockIdx.y : blockIdx.x, t0 = Rows == 1 ? ((group ? blockIdx.x : blockIdx.y) & ~1) : 2 * (group ? blockIdx.x : blockIdx.y);
    const bool two = t0 + 1 < m;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int pos[2], ns[2], nb[2], rc[2], tl[2];
    for (int r = 0; r < 2; r++) {
        const int t = two || r == 0 ? t0 + r : t0;
        pos[r] = *pos0 + t;
        const int nbg = (pos[r] + 1) / IDX_R;
        ns[r] = sel ? nsel[t] : -1;
        rc[r] = IDX_R * nbg;
        nb[r] = ns[r] < 0 ? rc[r] / IDX_R : ns[r];  // no selection: every complete block
        tl[r] = pos[r] + 1 - rc[r];
    }
    if (!two) { nb[1] = 0; tl[1] = 0; }
    auto blk = [&](int r, int i) { return ns[r] < 0 ? i : sel[(size_t)(t0 + r) * lbmax + i]; };
    constexpr int MaxBitmapBlocks = 131072;
    static_assert(2 * (MaxBitmapBlocks / 32) * sizeof(unsigned) <=
                  4 * QD_KEYS * 2 * (HD + 16) + 4 * 2 * QD_KEYS * 4);
    const int Pitch = (lbmax + 31) / 32;
    const bool fit = lbmax <= MaxBitmapBlocks && nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
    }
    if (fit) {
        constexpr int Items = RP_CAP / 128;
        unsigned* bits = reinterpret_cast<unsigned*>(qd_sm);
        for (int id = threadIdx.x; id < Pitch; id += 128) {
            bits[id] = 0;
            bits[Pitch + id] = 0;
        }
        __syncthreads();
        int blocks[2][Items];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                int b = k < nb[r] ? blk(r, k) : -1;
                blocks[r][i] = b;
                if (b >= 0) atomicOr(bits + r * Pitch + (b >> 5), 1u << (b & 31));
            }
        }
        __syncthreads();
        int offsets[3][Items];
        const unsigned lower = (1u << lane) - 1u;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            constexpr unsigned mask = 0xffffffffu;
            const int r = c == 2;
            int total = 0;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int b = blocks[r][i];
                const bool shared = b >= 0 && ((bits[(1 - r) * Pitch + (b >> 5)] >> (b & 31)) & 1);
                const bool use = b >= 0 && shared == (c == 0);
                const unsigned msk = __ballot_sync(mask, use);
                offsets[c][i] = use ? total + __popc(msk & lower) : -1;
                total += __popc(msk);
            }
            if (!lane) s_wc[c][warp] = total;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int base = __reduce_add_sync(0xffffffffu, lane < warp ? s_wc[c][lane] : 0);
            if (threadIdx.x == 96) s_n[c] = base + s_wc[c][3];
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int off = offsets[c][i];
                if (off >= 0) lst[c][base + off] = blocks[c == 2][i];
            }
        }
    }
    __syncthreads();
    // key streams: 0 both, 1 only row 0 (+ its tail), 2 only row 1 (+ its tail)
    const int nbo = fit ? s_n[0] : 0;
    const int nk[3] = {nbo * IDX_R, (fit ? s_n[1] : nb[0]) * IDX_R + tl[0], (fit ? s_n[2] : nb[1]) * IDX_R + tl[1]};
    const int nbs[3] = {nbo, fit ? s_n[1] : nb[0], fit ? s_n[2] : nb[1]};
    auto key_pos = [&](int st, int it) {
        if constexpr (Mode >= 5) {
            const int n = (st == 0 ? nbs[0] : st == 1 ? nbs[1] : nbs[2]) * 4;
            if (it >= n) return (st == 1 ? rc[0] : rc[1]) + it - n;
            const int i = it / 4;
            const int b = fit ? lst[st][i] : st == 1 ? blk(0,i) : blk(1,i);
            return b * 4 + it % 4;
        }
        if (it < nbs[st] * IDX_R) {
            const int i = it / IDX_R;
            const int b = fit ? lst[st][i] : blk(st - 1, i);
            return b * IDX_R + it % IDX_R;
        }
        return rc[st - 1] + it - nbs[st] * IDX_R;
    };
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    constexpr bool async_scale = Mode >= 19 && Mode <= 22;
    constexpr bool pair_k = Mode == 24 || Mode == 26 || Mode == 27;
    constexpr bool pair_v = Mode == 25 || Mode == 26 || Mode == 27;
    float* kss = reinterpret_cast<float*>(qd_sm + 4 * QD_KEYS * 2 * (HD + 16)) + warp * (async_scale ? 4 : 2) * QD_KEYS;
    float* vss = kss + QD_KEYS;
    uint32_t qf[Rows][HD / 16][2];
#pragma unroll
    for (int r = 0; r < Rows; r++)
        rp_qfrag(qf[r], qb, p, xq, false, s_s, t0 + (two ? r + rr : 0), kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t0] : 0;
    if (rbase) kv_region<false>(rb0, kc, vc, ks, vs);
    RpRow st[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++)
#pragma unroll
        for (int j = 0; j < HD / 16; j++)
            st[r].o[j][0] = st[r].o[j][1] = st[r].o[j][2] = st[r].o[j][3] = 0.f;
    const int nt0 = (nk[0] + QD_KEYS - 1) / QD_KEYS, nt1 = (nk[1] + QD_KEYS - 1) / QD_KEYS, nt2 = (nk[2] + QD_KEYS - 1) / QD_KEYS;
    auto next_t = [&](int t) {
        if constexpr (Mode == 13) {
            if (!rr && t >= nt0 + nt1) return nt0 + nt1 + nt2;
            if (rr && t >= nt0 && t < nt0 + nt1) return t + ((nt0 + nt1 - t + 3) & ~3);
        }
        return t;
    };
    auto scales = [&](int t, int sm, int k0, int nks) {
        if constexpr (async_scale) {
            const int key = lane & 15, it = k0 + key;
            const size_t p = size_t(it < nks ? key_pos(sm,it) : 0) * NKV + kvh;
            const float* src = ((lane & 16) ? vs : ks) + p;
            const unsigned addr = unsigned(__cvta_generic_to_shared(kss + lane + ((t >> 2) & 1) * 32));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(addr), "l"(src), "r"(it < nks ? 4 : 0) : "memory");
        }
    };
    const int first_t = next_t(warp);
    auto look = [&](int T) {
        if (T >= nt0 + nt1 + nt2) return;
        const int sm = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int start = (T - (sm == 0 ? 0 : sm == 1 ? nt0 : nt0 + nt1)) * QD_KEYS;
        const int it = start + (lane & 15);
        const int len = sm == 0 ? nk[0] : sm == 1 ? nk[1] : nk[2];
        const size_t p = size_t(it < len ? key_pos(sm, it) : 0) * NKV + kvh;
        if constexpr (Mode == 14 || Mode == 15 || Mode == 16) {
            const float scale = (lane & 16) ? vs[p] : ks[p];
            kss[lane] = it < len ? scale * 256.f : 0.f;
        }
        if constexpr (Mode >= 15) {
            const size_t off = p * HD + (lane >> 4) * 128;
            if (it < len) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(vc + off));
                if constexpr (Mode >= 16) asm volatile("prefetch.global.L2 [%0];" :: "l"(kc + off));
            }
        }
    };
    if constexpr (Mode >= 14 && Mode <= 16) look(first_t);
    for (int T = first_t; T < nt0 + nt1 + nt2; T = next_t(T + 4)) {
        const int sm = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int k0 = (T - (sm == 0 ? 0 : sm == 1 ? nt0 : nt0 + nt1)) * QD_KEYS;
        if constexpr (Rows == 1) {
            if (sm && sm != 1 + rr) continue;
        }
        const int nks = Mode >= 5 ? (sm == 0 ? nk[0] : sm == 1 ? nk[1] : nk[2]) : nk[sm];
        const uint4* vrow = nullptr;
        bool vok = false;
        constexpr int Pitch = HD + 16;
        unsigned char* kbuf = qd_sm + warp * (QD_KEYS * Pitch * 2);
        unsigned char* vbuf = kbuf + QD_KEYS * Pitch;
        if constexpr (Mode == 1) {
        {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nks;
            const int r = ok ? key_pos(sm, it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(KvMap{}, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        } else {
            const int start = k0 + (lane >> 3) * 4;
            const int key0 = start < nks ? key_pos(sm, start) : 0;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                if constexpr (Mode >= 6) if (!v && T != first_t) continue;
                if (!v) scales(T, sm, k0, nks);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = (lane >> 3) * 4 + j;
                    const int r = start + j < nks ? key0 + j : 0;
                    const size_t p = (size_t)r * NKV + kvh;
                    const unsigned char* src = (v ? vc : kc) + p * HD;
                    unsigned char* dst = (v ? vbuf : kbuf) + key * Pitch;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int c = (lane & 7) * 16 + h * 128;
                        const unsigned addr = (unsigned)__cvta_generic_to_shared(dst + c);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src + c), "r"(start + j < nks ? 16 : 0) : "memory");
                    }
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if constexpr (!async_scale && (Mode < 14 || Mode > 16)) if (lane < QD_KEYS) {
                const int it = k0 + lane;
                const int r = it < nks ? key_pos(sm, it) : 0;
                const size_t p = (size_t)r * NKV + kvh;
                kss[lane] = it < nks ? ks[p] * 256.f : 0.f;
                vss[lane] = it < nks ? vs[p] * 256.f : 0.f;
            }
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        const bool r0 = Rows == 1 || sm != 2, r1 = Rows == 2 && sm != 1;  // rows that use this tile
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            if constexpr (Mode == 1) {
                ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            } else if constexpr (Mode == 9 || Mode == 10 || Mode == 21 || Mode == 22 || pair_k) {
                const auto addr = (unsigned)__cvta_generic_to_shared(kbuf + (lane & 15) * Pitch + kk * 16);
                unsigned val[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(val[0]), "=r"(val[1]) : "r"(addr));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if constexpr (pair_k) { sm86_pair_bits(val[h],a[h],a[h+2]); continue; }
                    a[h] = ((val[h] << 7) & 0x3f803f80u) | ((val[h] << 8) & 0x80008000u);
                    a[h + 2] = ((val[h] >> 1) & 0x3f803f80u) | (val[h] & 0x80008000u);
                }
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const auto* q = reinterpret_cast<const unsigned short*>(kbuf + (g + h * 8) * Pitch + kk * 16 + t4 * 2);
                    f8x4_h(unsigned(q[0]) | (unsigned(q[4]) << 16), a[h], a[h+2]);
                }
            }
            if (r0) mma16(sc0, a, qf[0][kk][0], qf[0][kk][1]);
            if (r1) mma16(sc1, a, qf[1][kk][0], qf[1][kk][1]);
        }
        if constexpr (Mode >= 6) {
            __syncwarp();
            const int t = next_t(T + 4);
            if constexpr (Mode == 17 || Mode == 18) look(next_t(T + (Mode == 17 ? 4 : 8)));
            if (t < nt0 + nt1 + nt2) {
                const int smt = t < nt0 ? 0 : t < nt0 + nt1 ? 1 : 2;
                const int start = (t - (smt == 0 ? 0 : smt == 1 ? nt0 : nt0 + nt1)) * QD_KEYS + (lane >> 3) * 4;
                const int len = smt == 0 ? nk[0] : smt == 1 ? nk[1] : nk[2];
                const int key0 = start < len ? key_pos(smt, start) : 0;
                scales(t, smt, start - (lane >> 3) * 4, len);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = (lane >> 3) * 4 + j;
                    const bool ok = start + j < len;
                    const size_t p = (size_t)(ok ? key0 + j : 0) * NKV + kvh;
                    const unsigned char* src = kc + p * HD;
                    unsigned char* dst = kbuf + key * Pitch;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int c = (lane & 7) * 16 + h * 128;
                        const unsigned addr = (unsigned)__cvta_generic_to_shared(dst + c);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src + c), "r"(ok ? 16 : 0) : "memory");
                        if constexpr (Mode == 7 || Mode == 20 || Mode == 22)
                            if (ok && !(lane & 7)) asm volatile("prefetch.global.L2 [%0];" :: "l"(vc + p * HD + c));
                    }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const int soff = async_scale ? ((T >> 2) & 1) * 32 : 0;
        uint32_t pb[Rows][2] = {};
        if constexpr (Mode >= 4) {
            if (r0) sm86_tile_reg(st[0], sc0, kss + soff, vss + soff, k0, nks, g, t4, pb[0], async_scale ? 256.f : 1.f);
            if (r1) sm86_tile_reg(st[1], sc1, kss + soff, vss + soff, k0, nks, g, t4, pb[1], async_scale ? 256.f : 1.f);
        } else {
        if (r0) rp_tile(st[0], sc0, kss, vss, k0, nks, g, t4, ps[warp][0]);
        if (r1) rp_tile(st[1], sc1, kss, vss, k0, nks, g, t4, ps[warp][1]);
        __syncwarp();
        }
        if constexpr (Mode == 1) {
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        } else {
            if constexpr (Mode >= 6) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();
        if constexpr (Mode < 4) {
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            const __half2 x0 = __halves2half2(ps[warp][r][2 * t4][g], ps[warp][r][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][r][2 * t4 + 8][g], ps[warp][r][2 * t4 + 9][g]);
            pb[r][0] = *reinterpret_cast<const uint32_t*>(&x0);
            pb[r][1] = *reinterpret_cast<const uint32_t*>(&x1);
        }
        }
        if constexpr (Mode >= 14 && Mode <= 16) look(next_t(T + 4));
        if constexpr (Mode == 12 || Mode == 27) {
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp += 2) {
            const auto addr = (unsigned)__cvta_generic_to_shared(vbuf + (lane & 15) * Pitch + dp * 16 + (lane >> 4) * 16);
            unsigned val[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3]) : "r"(addr));
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t a[4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned x = val[pair * 2 + h];
                    if constexpr (pair_v) { sm86_pair_bits(x,a[2*h],a[2*h+1]); continue; }
                    a[2 * h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                    a[2 * h + 1] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                }
                if (r0) mma16(st[0].o[dp + pair], a, pb[0][0], pb[0][1]);
                if (r1) mma16(st[1].o[dp + pair], a, pb[1][0], pb[1][1]);
            }
        }
        } else {
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            if constexpr (Mode == 1) {
                ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            } else {
                const auto addr = (unsigned)__cvta_generic_to_shared(vbuf + (lane & 15) * Pitch + dp * 16);
                unsigned val[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(val[0]), "=r"(val[1]) : "r"(addr));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if constexpr (pair_v) { sm86_pair_bits(val[h],a[2*h],a[2*h+1]); continue; }
                    if constexpr (Mode >= 8) {
                        a[2 * h] = ((val[h] << 7) & 0x3f803f80u) | ((val[h] << 8) & 0x80008000u);
                        a[2 * h + 1] = ((val[h] >> 1) & 0x3f803f80u) | (val[h] & 0x80008000u);
                        continue;
                    }
                    const uint32_t x = __byte_perm(val[h], 0, 0x4240);
                    const uint32_t y = __byte_perm(val[h], 0, 0x4341);
                    a[2 * h] = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
                    a[2 * h + 1] = ((y & 0x007F007Fu) << 7) | ((y & 0x00800080u) << 8);
                }
            }
            if (r0) mma16(st[0].o[dp], a, pb[0][0], pb[0][1]);
            if (r1) mma16(st[1].o[dp], a, pb[1][0], pb[1][1]);
        }
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 8);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 8);
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 16);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 16);
        if (g == 0) {
            wm[warp][8 * r + 2 * t4] = st[r].ma; wm[warp][8 * r + 2 * t4 + 1] = st[r].mb;
            wl[warp][8 * r + 2 * t4] = st[r].la; wl[warp][8 * r + 2 * t4 + 1] = st[r].lb;
        }
    }
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [row * 8 + head][QD_MS]
    float fa[Rows], fb[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        float Ma = -INFINITY, Mb = -INFINITY;
        for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][8 * r + 2 * t4]); Mb = fmaxf(Mb, wm[w][8 * r + 2 * t4 + 1]); }
        fa[r] = st[r].ma == -INFINITY ? 0.f : __expf(st[r].ma - Ma);
        fb[r] = st[r].mb == -INFINITY ? 0.f : __expf(st[r].mb - Mb);
    }
    __syncthreads();
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int r = 0; r < Rows; r++)
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = dp * 16 + (Mode == 1 ? g + (e >> 1) * 8 : 2 * g + (e >> 1)), h = 8 * r + 2 * t4 + (e & 1);
                        float* q = acc_s + (size_t)h * QD_MS + d;
                        float a = __fmul_rn(st[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
                        if (w != 0) a = __fadd_rn(*q, a);
                        *q = a;
                    }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    const int active = Rows == 1 ? 1 : (two ? 2 : 1);
    for (int idx = threadIdx.x; idx < active * HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD, r = row / HPG;
        out[((size_t)(t0 + rr + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < active * HPG) {
        const int row = threadIdx.x, r = row / HPG;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)(t0 + rr + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD] = M;
        out[((size_t)(t0 + rr + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }

}

#include "pp_attn_retain.cuh"

static void sm86_pp_attention(int mode, const float* qb, const uint8_t* kc, const uint8_t* vc, const float* ks,
        const float* vs, const int* pos, AttnDst dst, Plan p, Xchg xq, const int* sel, const int* nsel,
        int lbmax, int m, const int* rbase, cudaStream_t st) {
    if (mode == 34 || mode == 35 || mode == 39 || mode == 49 || mode == 53 || mode == 59 || mode == 66) {
        const dim3 grid((m + 1) / 2, NKV);
        auto run = [&]<int Stages, int Tweak = 3>() {
            sm86_rowp_retain<Stages,Tweak><<<grid, 128, int(SM86_PP_RETAIN_SMEM<Stages>), st>>>(
                qb, kc, vc, ks, vs, pos, dst, p, xq, sel, nsel, lbmax, m, rbase);
        };
        if (mode == 34) run.template operator()<1>();
        else if (mode == 39) run.template operator()<2,15>();
        else if (mode == 49) run.template operator()<2,783>();
        else if (mode == 53) run.template operator()<2,3855>();
        else if (mode == 59) run.template operator()<2,28431>();
#ifdef SM86_KV_PAIRS
        else if (mode == 66) run.template operator()<2,20351>();
#endif
        else run.template operator()<2>();
        return;
    }
    const bool group = mode == 8 || mode == 10 || mode == 12 || mode >= 13;
    const dim3 grid = group ? dim3(mode == 13 ? m : (m + 1) / 2, NKV) : dim3(NKV, mode == 3 ? m : (m + 1) / 2);
    const size_t bytes = 4 * QD_KEYS * 2 * (HD + 16) + 4 * (mode >= 19 ? 4 : 2) * QD_KEYS * 4;
    auto kern = mode == 1 ? sm86_rowp<1> : mode == 2 ? sm86_rowp<2> :
                mode == 3 ? sm86_rowp<3> : mode == 4 ? sm86_rowp<4> :
                mode == 5 ? sm86_rowp<5> : mode == 6 ? sm86_rowp<6> : mode == 7 ? sm86_rowp<7> :
                #ifdef SM86_PP_BENCH
                mode == 8 ? sm86_rowp<8> : mode == 9 ? sm86_rowp<9> : mode == 10 ? sm86_rowp<10> : mode == 12 ? sm86_rowp<12> : mode == 13 ? sm86_rowp<13> :
                mode == 14 ? sm86_rowp<14> : mode == 15 ? sm86_rowp<15> : mode == 16 ? sm86_rowp<16> :
                mode == 17 ? sm86_rowp<17> : mode == 18 ? sm86_rowp<18> :
                mode == 19 ? sm86_rowp<19> : mode == 20 ? sm86_rowp<20> : mode == 21 ? sm86_rowp<21> :
                mode == 22 ? sm86_rowp<22> : mode == 24 ? sm86_rowp<24> : mode == 25 ? sm86_rowp<25> :
                mode == 26 ? sm86_rowp<26> : mode == 27 ? sm86_rowp<27> : sm86_rowp<11>;
#else
                sm86_rowp<8>;
#endif
    kern<<<grid, 128, bytes, st>>>(qb, kc, vc, ks, vs, pos, dst, p, xq, sel, nsel, lbmax, m, rbase, KvMap{}, false);
}
