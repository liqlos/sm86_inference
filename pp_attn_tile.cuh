#pragma once

constexpr size_t SM86_PP_TILE_SMEM = (size_t)4 * 2 * 8 * (HD + 4) * sizeof(float);

__global__ void __launch_bounds__(128, 2) sm86_rowp_tile(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
        const uint8_t* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
        const int* __restrict__ pos0, const __grid_constant__ AttnDst dst, Plan p, const __grid_constant__ Xchg xq,
        const int* __restrict__ sel, const int* __restrict__ nsel, int lbmax, int m, const int* __restrict__ rbase) {
    constexpr int HPG = NQ / NKV, Pitch = HD + 16;
    static_assert(HPG == 8 && IDX_R == 4 && HD == 256);
    static_assert((size_t)4 * 3 * QD_KEYS * Pitch <= SM86_PP_TILE_SMEM);
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16], scale[4][2][2][16];
    __shared__ int lst[3][RP_CAP], s_n[3], s_wc[3][4];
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
    static_assert(2 * (MaxBitmapBlocks / 32) * sizeof(unsigned) <= SM86_PP_TILE_SMEM);
    const int pitch = (lbmax + 31) / 32;
    const bool fit = lbmax <= MaxBitmapBlocks && nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
    }
    if (fit) {
        unsigned* bits = reinterpret_cast<unsigned*>(qd_sm);
        for (int i = threadIdx.x; i < pitch; i += 128) {
            bits[i] = 0;
            bits[pitch + i] = 0;
        }
        __syncthreads();
        constexpr int Items = RP_CAP / 128;
        int blocks[2][Items], offsets[3][Items];
        const unsigned lower = (1u << lane) - 1u;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int k = (warp * Items + i) * 32 + lane;
                const int b = k < nb[r] ? blk(r, k) : -1;
                blocks[r][i] = b;
                if (b >= 0) atomicOr(bits + r * pitch + (b >> 5), 1u << (b & 31));
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int r = c == 2;
            int total = 0;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int b = blocks[r][i];
                const bool shared = b >= 0 && ((bits[(1 - r) * pitch + (b >> 5)] >> (b & 31)) & 1);
                const bool use = b >= 0 && shared == (c == 0);
                const unsigned mask = __ballot_sync(0xffffffffu, use);
                offsets[c][i] = use ? total + __popc(mask & lower) : -1;
                total += __popc(mask);
            }
            if (!lane) s_wc[c][warp] = total;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int base = __reduce_add_sync(0xffffffffu, lane < warp ? s_wc[c][lane] : 0);
            if (threadIdx.x == 96) s_n[c] = base + s_wc[c][3];
#pragma unroll
            for (int i = 0; i < Items; ++i)
                if (offsets[c][i] >= 0) lst[c][base + offsets[c][i]] = blocks[c == 2][i];
        }
    }
    __syncthreads();
    const int both = fit ? s_n[0] : 0;
    const int nb0 = fit ? s_n[1] : nb[0], nb1 = fit ? s_n[2] : nb[1];
    const int nk[3] = {both * IDX_R, nb0 * IDX_R + tl[0], nb1 * IDX_R + tl[1]};
    auto key_pos = [&](int s, int i) {
        const int blocks = s == 0 ? both : s == 1 ? nb0 : nb1;
        if (i >= blocks * IDX_R) return (s == 1 ? rc[0] : rc[1]) + i - blocks * IDX_R;
        const int b = fit ? lst[s][i / IDX_R] : s == 1 ? blk(0, i / IDX_R) : blk(1, i / IDX_R);
        return b * IDX_R + i % IDX_R;
    };
    const int nt[3] = {(nk[0] + QD_KEYS - 1) / QD_KEYS, (nk[1] + QD_KEYS - 1) / QD_KEYS,
                       (nk[2] + QD_KEYS - 1) / QD_KEYS};
    uint32_t qf[2][HD / 16][2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
        rp_qfrag(qf[r], qb, p, xq, false, s_s, t0 + (two ? r : 0), kvh * HPG + g, t4);
    if (rbase) kv_region<false>((size_t)rbase[t0], kc, vc, ks, vs);
    RpRow R[2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < HD / 16; ++j)
            R[r].o[j][0] = R[r].o[j][1] = R[r].o[j][2] = R[r].o[j][3] = 0.f;
    unsigned char* buf = qd_sm + (size_t)warp * 3 * QD_KEYS * Pitch;
    auto stream = [&](int t) { return t < nt[0] ? 0 : t < nt[0] + nt[1] ? 1 : 2; };
    auto start = [&](int t, int s) { return (t - (s == 0 ? 0 : s == 1 ? nt[0] : nt[0] + nt[1])) * QD_KEYS; };
    auto stage = [&](int t, int slot, bool value) {
        const int s = stream(t), k0 = start(t, s), k = k0 + (lane >> 3) * 4;
        const int first = k < nk[s] ? key_pos(s, k) : 0;
        unsigned char* out = buf + (size_t)slot * QD_KEYS * Pitch;
        const uint8_t* srcbuf = value ? vc : kc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = (lane >> 3) * 4 + j;
            const bool ok = k + j < nk[s];
            const size_t row = ok ? (size_t)(first + j) : 0;
            const uint8_t* src = srcbuf + (row * NKV + kvh) * HD;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (lane & 7) * 16 + h * 128;
                const unsigned addr = (unsigned)__cvta_generic_to_shared(out + key * Pitch + col);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src + col), "r"(ok ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (!value && lane < QD_KEYS) {
            const int i = k0 + lane;
            const size_t row = (size_t)(i < nk[s] ? key_pos(s, i) : 0) * NKV + kvh;
            const int si = (t >> 2) & 1;
            scale[warp][si][0][lane] = i < nk[s] ? ks[row] * 256.f : 0.f;
            scale[warp][si][1][lane] = i < nk[s] ? vs[row] * 256.f : 0.f;
        }
    };
    const int total = nt[0] + nt[1] + nt[2];
    int kslot = 0, vslot = 1, spare = 2;
    if (warp < total) {
        stage(warp, kslot, false);
        stage(warp, vslot, true);
    }
    for (int t = warp; t < total; t += 4) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        const int s = stream(t), k0 = start(t, s), si = (t >> 2) & 1;
        const bool r0 = s != 2, r1 = s != 1, next = t + 4 < total;
        if (next) stage(t + 4, spare, false);
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char* kbuf = buf + (size_t)kslot * QD_KEYS * Pitch;
        const unsigned char* vbuf = buf + (size_t)vslot * QD_KEYS * Pitch;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            uint32_t a[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto* q = reinterpret_cast<const unsigned short*>(kbuf + (g + h * 8) * Pitch + kk * 16 + t4 * 2);
                f8x4_h(unsigned(q[0]) | (unsigned(q[4]) << 16), a[h], a[h + 2]);
            }
            if (r0) mma16(sc0, a, qf[0][kk][0], qf[0][kk][1]);
            if (r1) mma16(sc1, a, qf[1][kk][0], qf[1][kk][1]);
        }
        __syncwarp();
        if (next) stage(t + 4, kslot, true);
        uint32_t pb[2][2] = {};
        if (r0) sm86_tile_reg(R[0], sc0, scale[warp][si][0], scale[warp][si][1], k0, nk[s], g, t4, pb[0]);
        if (r1) sm86_tile_reg(R[1], sc1, scale[warp][si][0], scale[warp][si][1], k0, nk[s], g, t4, pb[1]);
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp += 2) {
            const unsigned addr = (unsigned)__cvta_generic_to_shared(vbuf + (lane & 15) * Pitch + dp * 16 + (lane >> 4) * 16);
            unsigned val[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3]) : "r"(addr));
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t a[4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned x = val[pair * 2 + h];
                    a[2 * h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                    a[2 * h + 1] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                }
                if (r0) mma16(R[0].o[dp + pair], a, pb[0][0], pb[0][1]);
                if (r1) mma16(R[1].o[dp + pair], a, pb[1][0], pb[1][1]);
            }
        }
        __syncwarp();
        if (next) {
            const int old = vslot;
            vslot = kslot; kslot = spare; spare = old;
        }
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
    float* acc = reinterpret_cast<float*>(qd_sm);
    constexpr int stride = HD + 4;
    static_assert(sizeof(float) * 4 * 2 * HPG * stride <= SM86_PP_TILE_SMEM);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int dp = 0; dp < HD / 16; ++dp)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = dp * 16 + 2 * g + (e >> 1), h = 8 * r + 2 * t4 + (e & 1);
                acc[(warp * 2 * HPG + h) * stride + d] = __fmul_rn(R[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
            }
    __syncthreads();
    const int active = two ? 2 : 1;
    for (int i = threadIdx.x; i < active * HPG * HD; i += 128) {
        const int row = i / HD, d = i % HD, r = row / HPG;
        float a = acc[row * stride + d];
#pragma unroll
        for (int w = 1; w < 4; ++w) a = __fadd_rn(a, acc[(w * 2 * HPG + row) * stride + d]);
        dst.o[0][((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = a;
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

static void sm86_pp_attention_tile(const float* qb, const uint8_t* kc, const uint8_t* vc, const float* ks,
        const float* vs, const int* pos, AttnDst dst, Plan p, Xchg xq, const int* sel, const int* nsel,
        int lbmax, int m, const int* rbase, cudaStream_t st) {
    sm86_rowp_tile<<<dim3((m + 1) / 2, NKV), 128, SM86_PP_TILE_SMEM, st>>>(qb, kc, vc, ks, vs, pos, dst, p, xq,
                                                                        sel, nsel, lbmax, m, rbase);
}
