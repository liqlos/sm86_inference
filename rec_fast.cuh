template<int Variant>
__global__ void __launch_bounds__(128, Variant == 5 ? 4 : 0) sm86_rec_pipelined(const float* __restrict__ cv, const float* __restrict__ ab, const float* __restrict__ A,
                                                  const float* __restrict__ dtb, float* const* __restrict__ tS,
                                                  float* const* __restrict__ tp, const int* __restrict__ rslot,
                                                  const int* __restrict__ bpn, const unsigned* __restrict__ stepcs,
                                                  float* __restrict__ o, const int* __restrict__ srow) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) float qs[16 * 12], ks[16 * 12];
    __shared__ float red[8];
    constexpr int kl = 16, vl = 32, ch = 8192, k_first = 0, v_first = 0;
    const int hv = blockIdx.x, cg = blockIdx.y, sg = blockIdx.z, t = threadIdx.x;
    const int r0 = srow[sg], slot = rslot[r0];
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8, kbp = (t & 15) * 12;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = stepcs[slot] & 1u;
    float* pend = tp[slot];
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    const size_t soff = ((size_t)hv * 128 + col) * 128 + kb;
    const float* row0 = cv + (size_t)r0 * ch;
    float q0 = 0.f, k0 = 0.f, a0 = 0.f, b0 = 0.f, v0 = 0.f;
    if constexpr (Variant >= 4) {
        q0 = __ldg(row0 + kh * 128 + t);
        k0 = __ldg(row0 + kl * 128 + kh * 128 + t);
        a0 = __ldg(ab + (size_t)r0 * dn_ab_ld(vl) + vl + hv);
        b0 = __ldg(ab + (size_t)r0 * dn_ab_ld(vl) + hv);
        v0 = __ldg(row0 + 2 * kl * 128 + hv * 128 + col);
    }
    float s[8];
    s_load8<1>(tS[slot], soff, s);
    const int n = bpn[sg];
    if (n == 1) {
        const int r = 0;
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * pr[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += pr[kb + i] * delta;
    } else for (int r = 0; r < n; r++) {
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * pr[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += pr[kb + i] * delta;
    }
    s_store8<1>(tS[slot], soff, s, stepcs[slot] * 0x632BE5ABu ^ (unsigned)((size_t)tS >> 3) * 0x85EBCA77u);
    const float Ah = A[hv], dt = dtb[hv];
    {
        const int rr = 0;
        const int r = r0 + rr;
        const float* row = cv + (size_t)r * ch;
        const float q = Variant >= 4 ? q0 : row[kh * 128 + t];
        const float k = Variant >= 4 ? k0 : row[kl * 128 + kh * 128 + t];
        float qq = q * q, kk = k * k;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, off);
            kk += __shfl_xor_sync(0xffffffffu, kk, off);
        }
        const int lane = t & 31, warp = t >> 5;
        if (lane == 0) { red[warp] = qq; red[4 + warp] = kk; }
        __syncthreads();
        qq = kk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { qq += red[i]; kk += red[4 + i]; }
        qs[DNP(t)] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[DNP(t)] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = Variant >= 4 ? b0 : ab[(size_t)r * dn_ab_ld(vl) + hv];
        const float a = Variant >= 4 ? a0 : ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        const float v = Variant >= 4 ? v0 : row[2 * kl * 128 + hv * 128 + col];
        {
            float* pw = pnew + ((size_t)rr * vl + hv) * DREC;
            if (cg == 0) {
                pw[t] = ks[DNP(t)];
                if (t == 0) { pw[256] = beta; pw[257] = decay; }
            }
            if ((t & 15) == 0) pw[128 + col] = v;
        }
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kbp + i] * delta; out += s[i] * qs[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
    }
}

inline void sm86_rec_fast(int mode, int m, const float* cv, const float* ab, const float* A, const float* dtb,
                          float* const* tS, float* const* tp, const int* rslot, const int* bpn,
                          const unsigned* stepcs, float* o, const int* srow, float* dnqk, float* dngb, cudaStream_t st) {
    const dim3 grid(32, 16, m);
    if (mode == 3) sm86_rec_pipelined<3><<<grid, 128, 0, st>>>(cv, ab, A, dtb, tS, tp, rslot, bpn, stepcs, o, srow);
    if (mode == 4) sm86_rec_pipelined<4><<<grid, 128, 0, st>>>(cv, ab, A, dtb, tS, tp, rslot, bpn, stepcs, o, srow);
    if (mode == 5) sm86_rec_pipelined<5><<<grid, 128, 0, st>>>(cv, ab, A, dtb, tS, tp, rslot, bpn, stepcs, o, srow);
}
