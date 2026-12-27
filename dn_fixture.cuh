static __global__ void init_dn(MoeJob* jobs, __half* act, uint4* weights, int* counts,
                               int nj, int m) {
    const int job = blockIdx.x, t = threadIdx.x;
    const bool shared = job % nj >= nj - 4;
    uint4* p = weights + job * ((GD_Q + GD_S) / 16) + (job / nj * 4 + max(job % nj - (nj - 4), 0)) * (GD_Q / 16);
    __half* s = reinterpret_cast<__half*>(p + (shared ? SH8_DQ : GD_Q) / 16);
    if (t == 0) {
        MoeJob j{};
        j.gq = reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) + int(shared));
        j.dq = p;
        j.ds = s;
        jobs[job] = j;
        if (job < Layers) counts[job] = nj;
    }
    unsigned seed = (job * 109931u + t) * 2654435761u;
    for (int k = t; k < (shared ? SH8_DQ : GD_Q) / 16; k += blockDim.x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        p[k] = make_uint4(seed, ~seed, seed * 21379u, seed ^ (seed << 8));
    }
    for (int k = t; k < H; k += blockDim.x) {
        const float a = (1 + (seed + k) % 79) * 0.00001f;
        if (shared) reinterpret_cast<bf16*>(s)[k] = __float2bfloat16(a);
        else s[k] = __float2half_rn(a);
    }
    for (int k = t; k < m * GRP; k += blockDim.x) {
        int val = int((seed + k) % 1001) - 500;
        act[job * MAXM * GRP + k] = __float2half_rn(((seed >> (k % 16)) % 3 == 0) ? val * 1.e-4f : 0.f);
    }
}
