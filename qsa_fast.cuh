#pragma once

template<bool Parallel>
__global__ void __launch_bounds__(128) sm86_k_qsa_fast(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                  const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                  const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                  Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                  int lbmax, const int* __restrict__ rpos, const int* __restrict__ rbase, KvMap km) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowt: 8 q heads per kv head (the N of m16n8k16)");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][16][8 + 2];
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile0 = (nit + QD_KEYS - 1) / QD_KEYS;
    const int tile0 = blockIdx.z * ntile0 / gridDim.z, tile1 = (blockIdx.z + 1) * ntile0 / gridDim.z;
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
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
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

    float o[HD / 16][4];
#pragma unroll
    for (int j = 0; j < HD / 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;
        bool vok = false;
        {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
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
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            mma16(sc, a, qf[kk][0], qf[kk][1]);
        }
        const bool okg = k0 + g < nit, okg8 = k0 + g + 8 < nit;
        {
            const float kg = kss[g], kg8 = kss[g + 8];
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
        const float nma = fmaxf(ma, mxa), nmb = fmaxf(mb, mxb);
        const float ca = nma == -INFINITY ? 1.f : __expf(ma - nma);
        const float cb = nmb == -INFINITY ? 1.f : __expf(mb - nmb);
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
            la = __fmaf_rn(la, ca, lsa);
            lb = __fmaf_rn(lb, cb, lsb);
        }
        ma = nma;
        mb = nmb;
#pragma unroll
        for (int j = 0; j < HD / 16; j++) { o[j][0] *= ca; o[j][1] *= cb; o[j][2] *= ca; o[j][3] *= cb; }
        {
            const float vg = vss[g], vg8 = vss[g + 8];
            ps[warp][g][2 * t4] = __float2half_rn(sc[0] * vg);
            ps[warp][g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
            ps[warp][g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
            ps[warp][g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
        }
        __syncwarp();
        {
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb0, pb1;
        {
            const __half2 x0 = __halves2half2(ps[warp][2 * t4][g], ps[warp][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][2 * t4 + 8][g], ps[warp][2 * t4 + 9][g]);
            pb0 = *reinterpret_cast<const uint32_t*>(&x0);
            pb1 = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            mma16(o[dp], a, pb0, pb1);
        }
        __syncwarp();
    }

    la += __shfl_xor_sync(0xffffffffu, la, 8);
    lb += __shfl_xor_sync(0xffffffffu, lb, 8);
    la += __shfl_xor_sync(0xffffffffu, la, 16);
    lb += __shfl_xor_sync(0xffffffffu, lb, 16);
    if (g == 0) { wm[warp][2 * t4] = ma; wm[warp][2 * t4 + 1] = mb; wl[warp][2 * t4] = la; wl[warp][2 * t4 + 1] = lb; }
    __syncthreads();
    float Ma = -INFINITY, Mb = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][2 * t4]); Mb = fmaxf(Mb, wm[w][2 * t4 + 1]); }
    const float fa = ma == -INFINITY ? 0.f : __expf(ma - Ma), fb = mb == -INFINITY ? 0.f : __expf(mb - Mb);
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);
    float* out = dst.o[blockIdx.z];
    if constexpr (Parallel) {
        constexpr int stride = HD + 4;
        static_assert(sizeof(float) * 4 * HPG * stride <= QD_SMEM1);
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = dp * 16 + g + (e >> 1) * 8, h = 2 * t4 + (e & 1);
                acc_s[(warp * HPG + h) * stride + d] = __fmul_rn(o[dp][e], (e & 1) ? fb : fa);
            }
        __syncthreads();
        for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
            const int row = idx / HD, d = idx % HD;
            float a = acc_s[row * stride + d];
#pragma unroll
            for (int w = 1; w < 4; ++w) a = __fadd_rn(a, acc_s[(w * HPG + row) * stride + d]);
            out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = a;
        }
    } else {
        for (int w = 0; w < 4; w++) {
            if (warp == w) {
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = dp * 16 + g + (e >> 1) * 8, h = 2 * t4 + (e & 1);
                        float* r = acc_s + (size_t)h * QD_MS + d;
                        float a = __fmul_rn(o[dp][e], (e & 1) ? fb : fa);
                        if (w != 0) a = __fadd_rn(*r, a);
                        *r = a;
                    }
            }
            __syncthreads();
        }
        for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
            const int row = idx / HD, d = idx % HD;
            out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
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

inline void sm86_qsa_fast(int mode, const float* qb, const uint8_t* kc, const uint8_t* vc,
                           const float* ks, const float* vs, const int* pos0, AttnDst dst, Plan p, Xchg xq,
                           const int* sel, const int* nsel, int lbmax, const int* rpos, const int* rbase,
                           bool q16, KvMap km, const int* psel, int mint, int m, int splits, cudaStream_t st) {
    if (mode >= 2 && p.ngpu == 1 && !psel && mint == 0) {
        auto fn = mode == 2 ? sm86_k_qsa_fast<false> : sm86_k_qsa_fast<true>;
        fn<<<dim3(NKV, m, splits), 128, QD_SMEM1, st>>>(qb, kc, vc, ks, vs, pos0, dst, p, xq, sel, nsel,
                                                                    lbmax, rpos, rbase, km);
    } else {
        k_qsa_dec<false><<<dim3(NKV, m, splits), 128, QD_SMEM, st>>>(qb, kc, vc, ks, vs, pos0, dst, p, xq, sel, nsel,
                                                                    lbmax, rpos, rbase, q16, km, psel, mint, false);
    }
}
