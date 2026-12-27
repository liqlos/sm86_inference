__global__ void __launch_bounds__(512) sm86_idx_select_seg(const float* __restrict__ scores, const unsigned* __restrict__ loc,
                                                        const int* __restrict__ pos0, Plan p, int lbmax, int S,
                                                        const __grid_constant__ Xchg xc, int* __restrict__ sel,
                                                        int* __restrict__ nsel, unsigned* __restrict__ cnt,
                                                        unsigned* __restrict__ rowdone, const int* __restrict__ rpos = nullptr,
                                                        const unsigned* __restrict__ thr_in = nullptr) { QE_IDLE_PROBE_SITE;
    static_assert(IDX_TOPB == 512);
    __shared__ unsigned keys[16];
    __shared__ int wcnt[16];
    __shared__ int s_n, s_base;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const bool on = nbg > IDX_TOPB;
    const int nlb = on ? owned_upto(p, IDX_R * nbg - 1) / IDX_R : 0;
    const int sr = on ? max(1, min(S, (nlb + IDX_SEG - 1) / IDX_SEG)) : 1;
    if (s < sr && on) {
        const unsigned key = loc[(size_t)t * IDX_TOPB + threadIdx.x];
        const unsigned wmin = __reduce_min_sync(0xffffffffu, key);
        if (lane == 0) keys[wid] = wmin;
        __syncthreads();
        if (wid == 0) {
            const unsigned v = lane < nw ? keys[lane] : 0xffffffffu;
            const unsigned bmin = __reduce_min_sync(0xffffffffu, v);
            if (lane == 0) keys[0] = bmin;
        }
        __syncthreads();
        const unsigned thr = keys[0];
        const int lo = s * IDX_SEG, hi = min(nlb, lo + IDX_SEG);
        // pass 1: count
        int c = 0;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) c += fkey(scores[(size_t)t * lbmax + i]) >= thr;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) wcnt[wid] = c;
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int w = 0; w < nw; w++) n += wcnt[w];
            s_n = n;
            __threadfence();
            atomicExch(cnt + (size_t)t * S + s, (unsigned)n + 1u);
            int base = 0;  // the lower segments' counts (published by blocks of the same launch)
            for (int q = 0; q < s; q++) {
                unsigned v;
                while ((v = atomicAdd(cnt + (size_t)t * S + q, 0u)) == 0u) qe_wsleep(32);
                base += (int)v - 1;
            }
            s_base = base;
        }
        __syncthreads();
        // pass 2: ordered writes (as k_idx_select's compaction, from this segment's base)
        int run = s_base;
        for (int b0 = lo; b0 < hi; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < hi && fkey(scores[(size_t)t * lbmax + i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = run;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            int tot = 0;
            for (int w = 0; w < nw; w++) tot += wcnt[w];
            run += tot;
            __syncthreads();
        }
    }
    // row completion: the row's last block (of its sr) writes nsel and clears the counts
    if (threadIdx.x == 0) {
        __threadfence();
        if (s < sr) {
            s_last = atomicAdd(rowdone + t, 1u) == (unsigned)(sr - 1);
            if (s_last) {
                rowdone[t] = 0u;
                if (on) {
                    int tot = 0;
                    for (int q = 0; q < sr; q++) { tot += (int)atomicAdd(cnt + (size_t)t * S + q, 0u) - 1; cnt[(size_t)t * S + q] = 0u; }
                    nsel[t] = min(tot, lbmax);
                } else {
                    nsel[t] = -1;  // no selection: every visible key
                }
            }
        }
        const unsigned s0 = *xc.seq + 1;  // (one rank: no peer flags to wait for)
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s0;
            __threadfence();
        }
    }
}
