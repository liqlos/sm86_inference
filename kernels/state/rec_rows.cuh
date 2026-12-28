static __global__ void __launch_bounds__(128) sm86_conv_rows(const float* __restrict__ proj, const bf16* __restrict__ cw,
        float* const* __restrict__ th, float* const* __restrict__ tp, const int* __restrict__ rslot,
        const int* __restrict__ bpn, const int* __restrict__ srow, float* __restrict__ cv, const float* __restrict__ ab,
        const float* __restrict__ A, const float* __restrict__ dtb, float* __restrict__ qk,
        float* __restrict__ gb) { QE_IDLE_PROBE_SITE;
    constexpr int ch = 8192;
    const int s = blockIdx.y, t = threadIdx.x, c = blockIdx.x * 128 + t, r0 = srow[s], r1 = srow[s + 1];
    if (blockIdx.x == 64) {
        if (t >= 32) return;
        for (int r = r0; r < r1; ++r) {
            const float a = ab[r * dn_ab_ld(32) + 32 + t], b = ab[r * dn_ab_ld(32) + t];
            const float xa = a + dtb[t];
            gb[r * 64 + t] = __expf(A[t] * (xa > 20.f ? xa : log1pf(__expf(xa))));
            gb[r * 64 + 32 + t] = sigm(b);
        }
        return;
    }
    __shared__ float sums[4];
    const int slot = rslot[r0], n = bpn[s];
    const uint2 wi = __ldg(reinterpret_cast<const uint2*>(cw) + c);
    const bf16* w = reinterpret_cast<const bf16*>(&wi);
    const float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
    float* hist = th[slot] + c;
    float* pend = tp[slot] + c;
    float h0 = hist[0], h1 = hist[ch], h2 = hist[ch * 2];
    for (int i = 0; i < n; ++i) {
        h0 = h1; h1 = h2; h2 = pend[i * ch];
    }
    hist[0] = h0; hist[ch] = h1; hist[ch * 2] = h2;
    for (int r = r0; r < r1; ++r) {
        const float x = proj[r * 12288 + c];
        pend[(r - r0) * ch] = x;
        const float v = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
        cv[r * ch + c] = v;
        if (c >= 4096) continue;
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
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(128) sm86_rec_rows(const float* __restrict__ cv,
        const float* __restrict__ qk, const float* __restrict__ gb, float* const* __restrict__ tS,
        float* const* __restrict__ tp, const int* __restrict__ rslot, const int* __restrict__ bpn,
        const unsigned* __restrict__ stepcs, const int* __restrict__ srow, float* __restrict__ o) { QE_IDLE_PROBE_SITE;
    const int hv = blockIdx.x, cg = blockIdx.y, seg = blockIdx.z, t = threadIdx.x;
    const int col = cg * 8 + t / 16, kb = (t & 15) * 8;
    const int r0 = srow[seg], r1 = srow[seg + 1], slot = rslot[r0], n = bpn[seg];
    const unsigned par = stepcs[slot] & 1u;
    float* base = tS[slot];
    float* pending = tp[slot] + hv * DREC;
    const int soff = (hv * 128 + col) * 128 + kb;
    float s[8];
    s_load8<1>(base, soff, s);
    const float* old = pending + (1 - par) * MAXP * 32 * DREC;
    for (int j = 0; j < n; ++j, old += 32 * DREC) {
        const float prev = old[128 + col];
        const float2 g = *reinterpret_cast<const float2*>(old + 256);
        float2 k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = reinterpret_cast<const float2*>(old + kb)[i];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] *= g.y;
            mem += s[i] * (i & 1 ? k[i / 2].y : k[i / 2].x);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (prev - mem) * g.x;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += (i & 1 ? k[i / 2].y : k[i / 2].x) * delta;
    }
    s_store8<1>(base, soff, s);
    float* next = pending + par * MAXP * 32 * DREC;
    for (int r = r0; r < r1; ++r, next += 32 * DREC) {
        const float* qp = qk + r * 4096 + hv / 2 * 128;
        const float* kp = qp + 2048;
        const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp + kb));
        const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + kb + 4));
        const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp + kb));
        const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + kb + 4));
        const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const float kv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v = cv[r * 8192 + 4096 + hv * 128 + col];
        const float decay = gb[r * 64 + hv], beta = gb[r * 64 + 32 + hv];
        if (!cg) {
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
        if ((t & 15) == 0) o[r * 4096 + hv * 128 + col] = out;
    }
}
