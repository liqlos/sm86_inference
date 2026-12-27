__global__ void __launch_bounds__(kPrepThreads, 1) sm86_pp_gdn_prep(int ch, DeltaShape s, int m,
                                                                      __half* __restrict__ scr, float* __restrict__ gcs,
                                                                      DnConvIn ci) {
    extern __shared__ __align__(128) unsigned char smraw[];
    __half* Kf = reinterpret_cast<__half*>(smraw);
    __half* Qf = Kf + C * DK;
    float* Xs = reinterpret_cast<float*>(smraw);
    float* Tm = reinterpret_cast<float*>(Qf);
    __half* K2s = Kf;
    __half* V2s = Qf;
    float* Lm = reinterpret_cast<float*>(Qf + C * DK);
    __half* Th = reinterpret_cast<__half*>(Lm);
    float* g = Lm + C * C;
    float* be = g + C;
    float* gam = be + C;
    const int h = blockIdx.x, c = blockIdx.y, nch = gridDim.y, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, gq = lane >> 2, tq = lane & 3;
    const int kh = s.v2k[h];
    const int t0 = c * C, n = min(C, m - t0);
    __half* out = scr + ((size_t)h * nch + c) * kPer;
    __half* Wg = out;
    __half* Qg = Wg + kMat;
    __half* Kg = Qg + kMat;
    __half* Ug = Kg + kMat;
    __half* Ag = Ug + kMat;
    if (t < C) {
        const bool ok = t < n;
        float dec = 1.f, bet = 0.f;
        if (ok) {
            const int ldab = 2 * s.ab_pad;
            float bb = 0.f, aa = ci.dt_bias[h];
            for (int sp = 0; sp < s.ab_splits; sp++) {
                const float* abs = ci.ab + (size_t)sp * s.ab_rows * ldab + (size_t)(t0 + t) * ldab;
                bb += abs[h];
                aa += abs[s.ab_pad + h];
            }
            const float sp_a = aa > 20.f ? aa : log1pf(__expf(aa));
            dec = __expf(ci.A[h] * sp_a);
            bet = sigmoid_c(bb);
        }
        g[t] = ok ? __logf(fmaxf(dec, 1e-30f)) : 0.f;
        be[t] = ok ? bet : 0.f;
    }
    uint32_t wq[3][4][2];
    float xw[3][4][3];
    int chn[3];
    chn[0] = kh * DK + lane;
    chn[1] = s.nk * DK + kh * DK + lane;
    chn[2] = 2 * s.nk * DK + h * DK + lane;
    {
        const int r0 = t0 + warp * 8;
        const int np = r0 < 3 ? *ci.pn : 0;
#pragma unroll
        for (int a = 0; a < 3; a++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c2 = chn[a] + 32 * j;
                const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ci.w + c2 * 4));
                wq[a][j][0] = wv.x;
                wq[a][j][1] = wv.y;
                if (r0 >= 3) {
                    const bool live = r0 - 1 < m;
                    xw[a][j][0] = live ? ci.proj[(size_t)(r0 - 3) * ci.ld + c2] : 0.f;
                    xw[a][j][1] = live ? ci.proj[(size_t)(r0 - 2) * ci.ld + c2] : 0.f;
                    xw[a][j][2] = live ? ci.proj[(size_t)(r0 - 1) * ci.ld + c2] : 0.f;
                } else {
                    float h0 = ci.hist32[c2], h1 = ci.hist32[ch + c2], h2v = ci.hist32[2 * ch + c2];
                    for (int r = 0; r < np; r++) {
                        const float x = ci.pend[(size_t)r * ch + c2];
                        h0 = h1; h1 = h2v; h2v = x;
                    }
                    xw[a][j][0] = h0; xw[a][j][1] = h1; xw[a][j][2] = h2v;
                }
            }
    }
    const float* pr = ci.proj + chn[0];
    const int ofs1 = chn[1] - chn[0], ofs2 = chn[2] - chn[0];
    auto ldrow = [&](float (&x)[3][4], int i) {
        const bool ok = i < n;
        const float* q = pr + (size_t)(t0 + i) * ci.ld;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[0][j] = ok ? ldin(q + 32 * j) : 0.f;
            x[1][j] = ok ? ldin(q + ofs1 + 32 * j) : 0.f;
            x[2][j] = ok ? ldin(q + ofs2 + 32 * j) : 0.f;
        }
    };
    float xc[3][4], xn[3][4];
    if constexpr (false) ldrow(xc, warp * 8);
    if constexpr (false) ldrow(xn, warp * 8 + 1);
    __syncthreads();
    if (t < 32) {
        const float a = g[2 * t], b = a + g[2 * t + 1];
        float x = b;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffffu, x, o);
            if (t >= o) x += y;
        }
        g[2 * t] = x - b + a;
        g[2 * t + 1] = x;
    }
    __syncthreads();
    if (t < C) gam[t] = __expf(g[t]);
    __syncthreads();
    const float gl = g[C - 1];
    uint32_t k2r[true ? 8 : 1][2], v2r[true ? 8 : 1][2];
    {
        const float r128 = rsqrtf(128.f);
        uint64_t pol = 0;
        if (DNF_HINT & 4) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
        for (int it = 0; it < 8; it++) {
            const int i = warp * 8 + it;
            const bool ok = i < n;
            float xf[3][4];
            ldrow(xf, false ? i + 2 : false ? i + 1 : i);
            if constexpr (true) {
#pragma unroll
                for (int a = 0; a < 3; a++)
#pragma unroll
                    for (int j = 0; j < 4; j++) xc[a][j] = xf[a][j];
            }
            float y[3][4];
#pragma unroll
            for (int a = 0; a < 3; a++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float x0 = xc[a][j];
                    const uint2 wv = make_uint2(wq[a][j][0], wq[a][j][1]);
                    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
                    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
                    y[a][j] = silu_c(w0 * xw[a][j][0] + w1 * xw[a][j][1] + w2 * xw[a][j][2] + w3 * x0);
                    xw[a][j][0] = xw[a][j][1];
                    xw[a][j][1] = xw[a][j][2];
                    xw[a][j][2] = x0;
                    if constexpr (false) { xc[a][j] = xn[a][j]; xn[a][j] = xf[a][j]; }
                    else if constexpr (false) xc[a][j] = xf[a][j];
                }
            float sq[4], sk[4];
#pragma unroll
            for (int j = 0; j < 4; j++) { sq[j] = y[0][j] * y[0][j]; sk[j] = y[1][j] * y[1][j]; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    sq[j] += __shfl_xor_sync(0xffffffffu, sq[j], o);
                    sk[j] += __shfl_xor_sync(0xffffffffu, sk[j], o);
                }
            float qq = 0.f, kk = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { qq += sq[j]; kk += sk[j]; }
            const float rq = rsqrtf(qq + 1e-6f), rk = rsqrtf(kk + 1e-6f);
            const float gi = gam[i], kc = __expf(gl - g[i]), bg = be[i] * gi, bi = be[i];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = lane + 32 * j;
                const float qv = ok ? y[0][j] * rq * r128 : 0.f, kv = ok ? y[1][j] * rk : 0.f, vv = ok ? y[2][j] : 0.f;
                *at<DK>(Kf, i, k) = __float2half_rn(kv);
                *at<DK>(Qf, i, k) = __float2half_rn(qv);
                if constexpr (true) {
                    *at<DK>(reinterpret_cast<__half*>(Lm), i, k) = __float2half_rn(bg * kv);
                    const uint32_t hvv = __half_as_ushort(__float2half_rn(bi * vv));
                    if (j & 1) v2r[it][j >> 1] |= hvv << 16;
                    else v2r[it][j >> 1] = hvv;
                } else {
                    stpark(Wg + i * DK + k, __float2half_rn(bg * kv), pol);
                    stpark(Ug + i * DK + k, __float2half_rn(bi * vv), pol);
                }
                sth(Qg + i * DK + k, __float2half_rn(gi * qv));
                sth(Kg + i * DK + k, __float2half_rn(kc * kv));
            }
        }
    }
    __syncthreads();
    if constexpr (true) {
#pragma unroll
        for (int it = 0; it < 8; it++)
#pragma unroll
            for (int j = 0; j < 4; j += 2)
                k2r[it][j >> 1] = (uint32_t)__half_as_ushort(*at<DK>(reinterpret_cast<const __half*>(Lm), warp * 8 + it, lane + 32 * j)) |
                                  ((uint32_t)__half_as_ushort(*at<DK>(reinterpret_cast<const __half*>(Lm), warp * 8 + it, lane + 32 * j + 32)) << 16);
        __syncthreads();
    }
    {
        const int r0 = (warp & 3) * 16;
        const bool isq = warp >= 4;
        constexpr int NH = true ? 2 : 1;
#pragma unroll 1
        for (int nh = 0; nh < NH; nh++) {
        float kk[8 / NH][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t a[4];
            frag_a<DK>(a, isq ? Qf : Kf, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < 4 / NH; np++) {
                uint32_t b[4];
                frag_b_nk<DK>(b, Kf, (nh * (4 / NH) + np) * 16, k0, lane);
                mma(kk[np * 2], a, b[0], b[1]);
                mma(kk[np * 2 + 1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int nl = 0; nl < 8 / NH; nl++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int nt = nh * (8 / NH) + nl;
                const int i = r0 + gq + hf * 8, j = nt * 8 + 2 * tq;
                const float d0 = j <= i ? __expf(g[i] - g[j]) : 0.f;
                const float d1 = j + 1 <= i ? __expf(g[i] - g[j + 1]) : 0.f;
                const float x0 = kk[nl][hf * 2], x1 = kk[nl][hf * 2 + 1];
                if (isq) {
                    stw(Ag + i * C + j, h2(d0 * x0, d1 * x1));
                } else {
                    Lm[lsw(i, j)] = j < i ? be[i] * d0 * x0 : 0.f;
                    Lm[lsw(i, j + 1)] = j + 1 < i ? be[i] * d1 * x1 : 0.f;
                }
            }
        }
    }
    __syncthreads();
    if (warp < 4) {
        const int b0 = warp * 16, jj = lane & 15;
        float tc[16];
#pragma unroll
        for (int ii = 0; ii < 16; ii++) {
            float acc = 0.f;
#pragma unroll
            for (int l = 0; l < ii; l++)
                acc += Lm[lsw(b0 + ii, b0 + l)] * tc[l];
            tc[ii] = jj == ii ? 1.f : (jj < ii ? -acc : 0.f);
        }
        for (int e = lane; e < 16 * C; e += 32) {
            const int i = b0 + e / C, j = e % C;
            Tm[i * C + j] = 0.f;
        }
        __syncwarp();
        if (lane < 16)
#pragma unroll
            for (int ii = 0; ii < 16; ii++) Tm[(b0 + ii) * C + b0 + jj] = tc[ii];
    }
    __syncthreads();
    for (int d = 1; d < 4; d++) {
        if (warp < 4 - d) {
            const int J = warp, I = warp + d;
            const int r = lane & 15, c0 = (lane >> 4) * 8;
            float x[8] = {};
            for (int K = J; K < I; K++)
#pragma unroll
                for (int kk = 0; kk < 16; kk++) {
                    const float l = Lm[lsw(16 * I + r, 16 * K + kk)];
                    const float4 ta = *reinterpret_cast<const float4*>(Tm + (16 * K + kk) * C + 16 * J + c0);
                    const float4 tb = *reinterpret_cast<const float4*>(Tm + (16 * K + kk) * C + 16 * J + c0 + 4);
                    x[0] += l * ta.x; x[1] += l * ta.y; x[2] += l * ta.z; x[3] += l * ta.w;
                    x[4] += l * tb.x; x[5] += l * tb.y; x[6] += l * tb.z; x[7] += l * tb.w;
                }
            float* X = Xs + warp * 256;
            *reinterpret_cast<float4*>(X + r * 16 + c0) = make_float4(x[0], x[1], x[2], x[3]);
            *reinterpret_cast<float4*>(X + r * 16 + c0 + 4) = make_float4(x[4], x[5], x[6], x[7]);
            __syncwarp();
            float y[8] = {};
#pragma unroll
            for (int q2 = 0; q2 < 16; q2++) {
                const float tv = Tm[(16 * I + r) * C + 16 * I + q2];
                const float4 x0 = *reinterpret_cast<const float4*>(X + q2 * 16 + c0);
                const float4 x1 = *reinterpret_cast<const float4*>(X + q2 * 16 + c0 + 4);
                y[0] += tv * x0.x; y[1] += tv * x0.y; y[2] += tv * x0.z; y[3] += tv * x0.w;
                y[4] += tv * x1.x; y[5] += tv * x1.y; y[6] += tv * x1.z; y[7] += tv * x1.w;
            }
            *reinterpret_cast<float4*>(Tm + (16 * I + r) * C + 16 * J + c0) = make_float4(-y[0], -y[1], -y[2], -y[3]);
            *reinterpret_cast<float4*>(Tm + (16 * I + r) * C + 16 * J + c0 + 4) = make_float4(-y[4], -y[5], -y[6], -y[7]);
        }
        __syncthreads();
    }
    for (int e = t; e < C * C; e += kPrepThreads) {
        const int i = e / C, j = e % C;
        *at<C>(Th, i, j) = __float2half_rn(Tm[e]);
    }
    __syncthreads();
    if constexpr (true) {
#pragma unroll
        for (int it = 0; it < 8; it++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int sh = (j & 1) * 16;
                *at<DK>(K2s, warp * 8 + it, lane + 32 * j) = __ushort_as_half((unsigned short)(k2r[it][j >> 1] >> sh));
                *at<DK>(V2s, warp * 8 + it, lane + 32 * j) = __ushort_as_half((unsigned short)(v2r[it][j >> 1] >> sh));
            }
    } else {
        for (int e = t; e < C * DK / 8; e += kPrepThreads) {
            const int i = e / (DK / 8), k = (e % (DK / 8)) * 8;
            cp_async16(at<DK>(K2s, i, k), Wg + i * DK + k);
            cp_async16(at<DK>(V2s, i, k), Ug + i * DK + k);
        }
        cp_commit();
        cp_wait0();
    }
    __syncthreads();
    {
        const int r0 = (warp & 3) * 16;
        uint32_t a[4][4];
#pragma unroll
        for (int k0 = 0; k0 < C; k0 += 16) frag_a<C>(a[k0 / 16], Th, r0, k0, lane);
        const int which = warp >> 2;
        const __half* B = which ? V2s : K2s;
        __half* O = which ? Ug : Wg;
#pragma unroll
        for (int np = 0; np < DK / 16; np++) {
            float acc[2][4] = {};
#pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                uint32_t b[4];
                frag_b_kn<DK>(b, B, np * 16, k0, lane);
                mma(acc[0], a[k0 / 16], b[0], b[1]);
                mma(acc[1], a[k0 / 16], b[2], b[3]);
            }
#pragma unroll
            for (int x = 0; x < 2; x++) {
                const int col = np * 16 + x * 8 + 2 * tq;
                stw(O + (r0 + gq) * DK + col, h2(acc[x][0], acc[x][1]));
                stw(O + (r0 + gq + 8) * DK + col, h2(acc[x][2], acc[x][3]));
            }
        }
    }
    if (t == 0) gcs[(size_t)h * nch + c] = __expf(gl);
}
inline void sm86_pp_gdn(int ch, DeltaShape s, int m, __half* scr, float* gcs, DnConvIn ci, int nch, cudaStream_t st) {
    CUDA_CHECK(cudaFuncSetAttribute(sm86_pp_gdn_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPrep2Smem));
    CUDA_CHECK(cudaFuncSetAttribute(sm86_pp_gdn_prep, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    sm86_pp_gdn_prep<<<dim3(s.nv, nch), kPrepThreads, kPrep2Smem, st>>>(ch, s, m, scr, gcs, ci);
}
