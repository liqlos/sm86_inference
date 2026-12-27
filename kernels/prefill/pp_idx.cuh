static __device__ __forceinline__ void pp_idx_hist(unsigned* hist, unsigned digit, unsigned active) {
    const unsigned peers = __match_any_sync(active, digit);
    if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(hist + digit, __popc(peers));
}

__global__ void __launch_bounds__(512) sm86_pp_idx_select(const float* __restrict__ scores,
        const int* __restrict__ pos0, Plan p, int lbmax, const __grid_constant__ Xchg xc,
        int* __restrict__ sel, int* __restrict__ nsel) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned short h16[];
    __shared__ unsigned hist[256], digit, rem;
    __shared__ int counts[16];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        const float* sr = scores + (size_t)t * lbmax;
        unsigned thr = 0u;
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
#pragma unroll
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
                __syncthreads();
                if (shift == 24) {
                    for (int b = warp * 32; b < nlb; b += blockDim.x) {
                        const int i = b + lane;
                        const unsigned active = __ballot_sync(0xffffffffu, i < nlb);
                        if (i < nlb) {
                            const unsigned kk = fkey(sr[i]);
                            h16[i] = (unsigned short)(kk >> 16);
                            pp_idx_hist(hist, kk >> 24, active);
                        }
                    }
                } else if (shift == 16) {
                    for (int b = warp * 32; b < nlb; b += blockDim.x) {
                        const int i = b + lane;
                        const unsigned kk = i < nlb ? (unsigned)h16[i] << 16 : 0u;
                        const bool use = i < nlb && (kk & mask) == prefix;
                        const unsigned active = __ballot_sync(0xffffffffu, use);
                        if (use) pp_idx_hist(hist, (kk >> 16) & 255u, active);
                    }
                } else {
                    for (int b = warp * 32; b < nlb; b += blockDim.x) {
                        const int i = b + lane;
                        const bool candidate = i < nlb && h16[i] == (prefix >> 16);
                        const unsigned kk = candidate ? fkey(sr[i]) : 0u;
                        const bool use = candidate && (kk & mask) == prefix;
                        const unsigned active = __ballot_sync(0xffffffffu, use);
                        if (use) pp_idx_hist(hist, (kk >> shift) & 255u, active);
                    }
                }
                __syncthreads();
                if (warp == 0) radix_digit_w(hist, k, &digit, &rem);
                __syncthreads();
                prefix |= digit << shift;
                mask |= 255u << shift;
                k = rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const unsigned t16 = thr >> 16;
        int run = 0;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + tid;
            bool f = false;
            if (i < nlb) {
                if (nlb <= IDX_TOPB) f = fkey(sr[i]) >= thr;
                else {
                    const unsigned hh = h16[i];
                    f = hh > t16 || (hh == t16 && fkey(sr[i]) >= thr);
                }
            }
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) counts[warp] = __popc(bal);
            __syncthreads();
            int base = run, total = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                const int c = counts[w];
                if (w < warp) base += c;
                total += c;
            }
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            run += total;
            __syncthreads();
        }
        if (tid == 0) nsel[t] = min(run, lbmax);
    } else if (tid == 0) {
        nsel[t] = -1;
    }
    if (tid == 0) {
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}

static bool sm86_pp_idx_launch(const float* scores, const int* pos0, Plan p, int lbmax,
                               const Xchg& xc, int* sel, int* nsel, int cap, int m, cudaStream_t st) {
    if (p.ngpu != 1 || lbmax <= 0 || lbmax > cap || lbmax > 22528) return false;
    sm86_pp_idx_select<<<m, 512, (size_t)lbmax * sizeof(unsigned short), st>>>(scores, pos0, p, lbmax, xc, sel, nsel);
    return true;
}

static __global__ void sm86_equal_idx(const int* sel, const int* counts, const int* ref, const int* nref, int stride) {
    const int row = blockIdx.x;
    const int n = counts[row];
    if (n != nref[row] || n > stride) {
        if (!threadIdx.x) atomicAdd(pp_words + 13, 1ull);
        return;
    }
    if (!threadIdx.x) atomicAdd(pp_words + 5, (unsigned long long)max(n, 0) + 1);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (sel[row * stride + i] != ref[row * stride + i]) atomicAdd(pp_words + 13, 1ull);
}
