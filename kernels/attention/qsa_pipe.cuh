#pragma once

constexpr size_t QD_PIPE_SMEM = (size_t)4 * 2 * QD_KEYS * (HD + 16);
static_assert(IDX_R == 4 && HD == 256);

__device__ __forceinline__ void sm86_pipe_tile(RpRow& R, float sc[4], float kg, float kg8, float vg, float vg8, int k0, int nk, int g, int t4,
                                        uint32_t* result) {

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
        R.la = __fmaf_rn(R.la, ca, lsa);
        R.lb = __fmaf_rn(R.lb, cb, lsb);
    }
    R.ma = nma;
    R.mb = nmb;
#pragma unroll
    for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb; }
    const __half2 u = __floats2half2_rn(sc[0] * vg, sc[1] * vg);
    const __half2 v = __floats2half2_rn(sc[2] * vg8, sc[3] * vg8);
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result[0]) : "r"(*reinterpret_cast<const uint32_t*>(&u)));
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result[1]) : "r"(*reinterpret_cast<const uint32_t*>(&v)));
}

template<int Tweak = 0, int MinTiles = 0>
__global__ void __launch_bounds__(128) sm86_k_qsa_pipe(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                  const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                  const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                  Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                  int lbmax, const int* __restrict__ rpos, const int* __restrict__ rbase, KvMap km) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowt: 8 q heads per kv head (the N of m16n8k16)");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile0 = (nit + QD_KEYS - 1) / QD_KEYS;
    int tile0 = 0, tile1 = 0;
    if constexpr (MinTiles) {
        const int parts = max(1, min(int(gridDim.z), ntile0 / MinTiles));
        if (blockIdx.z < parts) {
            tile0 = blockIdx.z * ntile0 / parts;
            tile1 = (blockIdx.z + 1) * ntile0 / parts;
        }
    } else {
        tile0 = blockIdx.z * ntile0 / gridDim.z;
        tile1 = (blockIdx.z + 1) * ntile0 / gridDim.z;
    }
    if (tile0 == tile1 && gridDim.z > 1) {
        for (int idx = threadIdx.x; idx < HPG * HD; idx += 128)
            dst.o[blockIdx.z][((size_t)t * NQ + kvh * HPG + idx / HD) * (HD + 2) + idx % HD] = 0.f;
        if (threadIdx.x < HPG) {
            float* o = dst.o[blockIdx.z] + ((size_t)t * NQ + kvh * HPG + threadIdx.x) * (HD + 2);
            o[HD] = -INFINITY;
            o[HD + 1] = 0.f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned s = *xq.seq + 1;
            __threadfence();
            if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
                *xq.done = 0;
                *xq.seq = s;
                __threadfence();
            }
        }
        return;
    }
    constexpr int Pitch = Tweak ? HD : HD + 16;
    unsigned char* kbuf = qd_sm + (size_t)warp * 2 * QD_KEYS * Pitch;
    unsigned char* vbuf = kbuf + QD_KEYS * Pitch;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();

    uint32_t qf[HD / 16][2];
    rp_qfrag(qf, qb, p, xq, false, s_s, t, kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };

    auto stage = [&](bool v, int tile) {
        const int start = tile * QD_KEYS + (lane >> 3) * 4;
        const int first = start < nit ? key_row(start) : 0;
        unsigned char* dstbuf = v ? vbuf : kbuf;
        const uint8_t* srcbuf = v ? vc : kc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = (lane >> 3) * 4 + j;
            const bool ok = start + j < nit;
            const size_t row = ok ? (size_t)(first + j) : 0;
            const uint8_t* src = srcbuf + (row * NKV + kvh) * HD;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c = (lane & 7) * 16 + h * 128;
                const unsigned addr = (unsigned)__cvta_generic_to_shared(dstbuf + key * Pitch + (Tweak ? c ^ ((key & 7) * 16) : c));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src + c), "r"(ok ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    RpRow R;
#pragma unroll
    for (int j = 0; j < HD / 16; j++) R.o[j][0] = R.o[j][1] = R.o[j][2] = R.o[j][3] = 0.f;
    if (tile0 + warp < tile1) {
        stage(false, tile0 + warp);
        stage(true, tile0 + warp);
    }
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        if constexpr (!Tweak) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        const int k0 = tile * QD_KEYS;
        const int i0 = k0 + g, i8 = k0 + g + 8;
        const size_t p0 = i0 < nit ? (size_t)key_row(i0) * NKV + kvh : 0;
        const size_t p8 = i8 < nit ? (size_t)key_row(i8) * NKV + kvh : 0;
        const float kg = i0 < nit ? ks[p0] * 256.f : 0.f;
        const float kg8 = i8 < nit ? ks[p8] * 256.f : 0.f;
        const float vg = i0 < nit ? vs[p0] * 256.f : 0.f;
        const float vg8 = i8 < nit ? vs[p8] * 256.f : 0.f;
        if constexpr (Tweak) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (kk * 16 + t4 * 2) ^ (Tweak ? g * 16 : 0);
                const auto* q = reinterpret_cast<const unsigned short*>(kbuf + (g + h * 8) * Pitch + col);
                if constexpr (Tweak) {
                    auto expand = [](unsigned word) {
                        const unsigned x = __byte_perm(word, 0, 0x1100);
                        return ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                    };
                    a[h] = expand(q[0]);
                    a[h + 2] = expand(q[4]);
                } else f8x4_h(unsigned(q[0]) | (unsigned(q[4]) << 16), a[h], a[h + 2]);
            }
            mma16(sc, a, qf[kk][0], qf[kk][1]);
        }
        __syncwarp();
        const bool next = tile + 4 < tile1;
        if (next) stage(false, tile + 4);
        uint32_t pb[2];
        if constexpr (Tweak & 2) sm86_pipe_tile(R, sc, kg, kg8, vg, vg8, k0, nit, g, t4, pb);
        if (next) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();
        if constexpr (!(Tweak & 2)) sm86_pipe_tile(R, sc, kg, kg8, vg, vg8, k0, nit, g, t4, pb);
        if constexpr (Tweak) {
            auto read_v = [&](int dp, unsigned* val) {
                const int key = lane & 15, col = (dp * 16 + (lane >> 4) * 16) ^ ((key & 7) * 16);
                const unsigned addr = __cvta_generic_to_shared(vbuf + key * Pitch + col);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3]) : "r"(addr));
            };
            unsigned val[HD / 32][4];
            if constexpr (Tweak & 4) {
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp += 2) read_v(dp, val[dp / 2]);
                __syncwarp();
                if (next) stage(true, tile + 4);
            }
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp += 2) {
                if constexpr (!(Tweak & 4)) read_v(dp, val[dp / 2]);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t a[4];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned x = val[dp / 2][pair * 2 + h];
                        a[2 * h] = ((x << 7) & 0x3f803f80u) | ((x << 8) & 0x80008000u);
                        a[2 * h + 1] = ((x >> 1) & 0x3f803f80u) | (x & 0x80008000u);
                    }
                    mma16(R.o[dp + pair], a, pb[0], pb[1]);
                }
            }
        } else {
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            const unsigned addr = (unsigned)__cvta_generic_to_shared(vbuf + (lane & 15) * Pitch + dp * 16);
            unsigned val[2], a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(val[0]), "=r"(val[1]) : "r"(addr));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t x = __byte_perm(val[h], 0, 0x4240), y = __byte_perm(val[h], 0, 0x4341);
                a[2 * h] = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
                a[2 * h + 1] = ((y & 0x007F007Fu) << 7) | ((y & 0x00800080u) << 8);
            }
            mma16(R.o[dp], a, pb[0], pb[1]);
        }
        }
        if constexpr (!(Tweak & 4)) {
            __syncwarp();
            if (next) stage(true, tile + 4);
        }
    }
    R.la += __shfl_xor_sync(0xffffffffu, R.la, 8);
    R.lb += __shfl_xor_sync(0xffffffffu, R.lb, 8);
    R.la += __shfl_xor_sync(0xffffffffu, R.la, 16);
    R.lb += __shfl_xor_sync(0xffffffffu, R.lb, 16);
    if (g == 0) { wm[warp][2 * t4] = R.ma; wm[warp][2 * t4 + 1] = R.mb; wl[warp][2 * t4] = R.la; wl[warp][2 * t4 + 1] = R.lb; }
    __syncthreads();
    float Ma = -INFINITY, Mb = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][2 * t4]); Mb = fmaxf(Mb, wm[w][2 * t4 + 1]); }
    const float fa = R.ma == -INFINITY ? 0.f : __expf(R.ma - Ma), fb = R.mb == -INFINITY ? 0.f : __expf(R.mb - Mb);
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);
    float* out = dst.o[blockIdx.z];
    {
        constexpr int stride = HD + 4;
        static_assert(sizeof(float) * 4 * HPG * stride <= QD_PIPE_SMEM);
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = dp * 16 + 2 * g + (e >> 1), h = 2 * t4 + (e & 1);
                acc_s[(warp * HPG + h) * stride + d] = __fmul_rn(R.o[dp][e], (e & 1) ? fb : fa);
            }
        __syncthreads();
        for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
            const int row = idx / HD, d = idx % HD;
            float a = acc_s[row * stride + d];
#pragma unroll
            for (int w = 1; w < 4; ++w) a = __fadd_rn(a, acc_s[(w * HPG + row) * stride + d]);
            out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = a;
        }
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}


inline bool sm86_qsa_pipe(int mode, const float* qb, const uint8_t* kc, const uint8_t* vc,
                          const float* ks, const float* vs, const int* pos0, AttnDst dst, Plan p, Xchg xq,
                          const int* sel, const int* nsel, int lbmax, const int* rpos, const int* rbase,
                          bool q16, KvMap km, const int* psel, int mint, int m, int splits, cudaStream_t st) {
    if (mode != 4 || p.ngpu != 1 || p.own0 != 0 || p.own != p.period || km.pt || psel || (mint != 0 && mint != 16)) return false;
    (mint ? sm86_k_qsa_pipe<0, 16> : sm86_k_qsa_pipe<0, 0>)<<<dim3(NKV, m, splits), 128, QD_PIPE_SMEM, st>>>(
        qb, kc, vc, ks, vs, pos0, dst, p, xq, sel, nsel, lbmax, rpos, rbase, km);
    return true;
}
