template<int Mode, int NT>
static __global__ void __launch_bounds__(NT) sm86_rec_finish(const float* __restrict__ cv,
        const float* __restrict__ qk, const float* __restrict__ gb, float* const* __restrict__ tS,
        float* const* __restrict__ tp, const int* __restrict__ rslot, const int* __restrict__ bpn,
        const unsigned* __restrict__ stepcs, float* __restrict__ o,
        const float* __restrict__ z, const bf16* __restrict__ w, bf16* __restrict__ outb,
        __half* __restrict__ packed, unsigned* __restrict__ ctr, int m) { QE_IDLE_PROBE_SITE;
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
    __shared__ unsigned last;
    __shared__ float red[32];
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(ctr + hv, 1u) == 16 * m - 1;
    __syncthreads();
    if (last) {
        if (t == 0) atomicExch(ctr + hv, 0u);
        for (int r = 0; r < m; ++r) {
            const int j = r * 4096 + hv * 128 + t;
            const float x = __ldcg(o + j);
            const float ss = block_sum<128>(x * x, red);
            const float n = __bfloat162float(__float2bfloat16(x * rsqrtf(ss / 128.f + EPS)));
            const float value = __bfloat162float(w[t]) * n * sigm(z[r * 12288 + hv * 128 + t]);
            const bf16 b = __float2bfloat16(value);
            outb[j] = b;
            put_packed(packed, r, hv * 128 + t, b);
        }
    }
}

inline void sm86_gdn_next(int m, const float* cv, const float* qk, const float* gb, float* const* tS,
                          float* const* tp, const int* rslot, const int* bpn, const unsigned* stepcs,
                          float* o, const float* z, const bf16* norm, bf16* outb, __half* packed,
                          unsigned* counters, cudaStream_t st) {
    sm86_rec_finish<8, 128><<<dim3(32, 16, m), 128, 0, st>>>(cv, qk, gb, tS, tp, rslot, bpn, stepcs,
                                                            o, z, norm, outb, packed, counters, m);
}
