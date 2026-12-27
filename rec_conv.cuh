static __device__ float* sm86_cp[8];
static __device__ float2 sm86_pre[8 * 8192];
template<bool Prep, int Stage = 0, int Offset = 0>
static __global__ void sm86_conv(const float* __restrict__ proj, const bf16* __restrict__ cw,
        float* const* __restrict__ th, float* const* __restrict__ tp, const int* __restrict__ rslot,
        const int* __restrict__ bpn, float* __restrict__ cv, const float* __restrict__ ab,
        const float* __restrict__ A, const float* __restrict__ dtb, float* __restrict__ qk,
        float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    constexpr int ch = 8192;
    const int r = blockIdx.y, t = threadIdx.x, c = (Offset + blockIdx.x) * 128 + t;
    if constexpr (Prep) {
        if (Offset + blockIdx.x == 64) {
            if (t < 32) {
                const float a = ab[r * dn_ab_ld(32) + 32 + t], b = ab[r * dn_ab_ld(32) + t];
                const float xa = a + dtb[t];
                gb[r * 64 + t] = __expf(A[t] * (xa > 20.f ? xa : log1pf(__expf(xa))));
                gb[r * 64 + 32 + t] = sigm(b);
            }
            return;
        }
    }
    float v;
    if constexpr (Stage == 2) {
        const float x = proj[r * 12288 + c];
        const float2 b = sm86_pre[r * ch + c];
        sm86_cp[r][c] = x;
        v = silu(b.x + b.y * x);
    } else {
        const int slot = rslot[r], n = bpn[r];
        const float x = Stage == 1 ? 0.f : proj[r * 12288 + c];
        const uint2 wi = __ldg(reinterpret_cast<const uint2*>(cw) + c);
        const bf16* w = reinterpret_cast<const bf16*>(&wi);
        float* hist = th[slot] + c;
        float* pend = tp[slot] + c;
        float h0, h1, h2;
        if (n == 1) {
            h0 = hist[ch]; h1 = hist[ch * 2]; h2 = pend[0];
        } else {
            h0 = hist[0]; h1 = hist[ch]; h2 = hist[ch * 2];
            for (int i = 0; i < n; ++i) {
                h0 = h1; h1 = h2; h2 = pend[i * ch];
            }
        }
        hist[0] = h0; hist[ch] = h1; hist[ch * 2] = h2;
        if constexpr (Stage == 1) {
            const float a = __bfloat162float(w[0]) * h0 + __bfloat162float(w[1]) * h1 + __bfloat162float(w[2]) * h2;
            sm86_pre[r * ch + c] = make_float2(a, __bfloat162float(w[3]));
            if (c == 0) sm86_cp[r] = pend;
            return;
        }
        pend[0] = x;
        v = silu(__bfloat162float(w[0]) * h0 + __bfloat162float(w[1]) * h1
                           + __bfloat162float(w[2]) * h2 + __bfloat162float(w[3]) * x);
    }
    cv[r * ch + c] = v;
    if constexpr (Prep) {
        if (c < 4096) {
            __shared__ float sums[4];
            float ss = v * v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (!(t & 31)) sums[t >> 5] = ss;
            __syncthreads();
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) a += sums[i];
            const float norm = v * rsqrtf(a + 1e-6f);
            qk[r * 4096 + c] = c < 2048 ? norm * rsqrtf(128.f) : norm;
        }
    }
}

template<int Mode, int NT>
static __global__ void __launch_bounds__(NT) sm86_rec_ready(const float* __restrict__ cv,
        const float* __restrict__ qk, const float* __restrict__ gb, float* const* __restrict__ tS,
        float* const* __restrict__ tp, const int* __restrict__ rslot, const int* __restrict__ bpn,
        const unsigned* __restrict__ stepcs, float* __restrict__ o) { QE_IDLE_PROBE_SITE;
    constexpr int nc = NT / 16;
    const int hv = Mode == 8 ? blockIdx.x : blockIdx.y, cg = Mode == 8 ? blockIdx.y : blockIdx.x;
    const int row = blockIdx.z, t = threadIdx.x;
    const int col = cg * nc + t / 16, kb = (t & 15) * 8;
    const int slot = rslot[row], n = bpn[row], idx = row * 4096 + hv * 128 + col;
    const float* qp = qk + row * 4096 + hv / 2 * 128;
    const float* kp = qp + 2048;
    const float v = cv[row * 8192 + 4096 + hv * 128 + col];
    const float decay = gb[row * 64 + hv], beta = gb[row * 64 + 32 + hv];
    const unsigned par = stepcs[slot] & 1u;
    float* base = tS[slot];
    float* pending = tp[slot] + hv * DREC;
    const int soff = (hv * 128 + col) * 128 + kb;
    float s[8];
    s_load8<1>(base, soff, s);
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp + kb));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + kb + 4));
    const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp + kb));
    const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + kb + 4));
    float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float kv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    auto commit = [&](int j) {
        const float* old = pending + ((1 - par) * MAXP + j) * 32 * DREC;
        const float prev = old[128 + col];
        const float2 gb0 = *reinterpret_cast<const float2*>(old + 256);
        float2 prevk[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prevk[i] = reinterpret_cast<const float2*>(old + kb)[i];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] *= gb0.y;
            mem += s[i] * (i & 1 ? prevk[i / 2].y : prevk[i / 2].x);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (prev - mem) * gb0.x;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += (i & 1 ? prevk[i / 2].y : prevk[i / 2].x) * delta;
    };
    if (n == 1) commit(0);
    else for (int j = 0; j < n; ++j) commit(j);
    s_store8<1>(base, soff, s);
    float* next = pending + par * MAXP * 32 * DREC;
    if (!cg && t < 128) {
        next[t] = kp[t];
        if (!t) *reinterpret_cast<float2*>(next + 256) = make_float2(beta, decay);
    }
    if ((t & 15) == 0) next[128 + col] = v;
    float mem = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s[i] *= decay; mem += s[i] * kv[i]; }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
    const float delta = (v - mem) * beta;
    float out = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s[i] += kv[i] * delta; out += s[i] * qv[i]; }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
    if ((t & 15) == 0) o[idx] = out;
}
