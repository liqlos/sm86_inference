#pragma once
// Single greedy row of the existing H4R=16 screen.
static __device__ __forceinline__ unsigned sm86_hkey(float f) {
    const unsigned u = f == 0.f ? 0u : __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template<int N, int Stripe = 256*N>
static __global__ void sm86_h4_max(const float* __restrict__ logit, H4Ws ws) {
    const int t = threadIdx.x;
    static_assert(Stripe % N == 0 && (256*N) % Stripe == 0);
    const int id = (t * N / Stripe * gridDim.x + blockIdx.x) * Stripe + t * N % Stripe;
    float best = -INFINITY;
    if (id < 248320) {
#pragma unroll
        for (int j = 0; j < N; j += 4) {
            const float4 v = *reinterpret_cast<const float4*>(logit + id + j);
            best = fmaxf(best, fmaxf(fmaxf(v.x,v.y), fmaxf(v.z,v.w)));
        }
    }
    __shared__ unsigned part[8];
    unsigned m = __reduce_max_sync(0xffffffffu, sm86_hkey(best));
    if (!(t & 31)) part[t >> 5] = m;
    __syncthreads();
    if (t < 32) {
        m = __reduce_max_sync(0xffffffffu, t < 8 ? part[t] : 0u);
        if (!t) {
            ws.hist[blockIdx.x] = m;
            if (!blockIdx.x) ws.cnt[0] = 0;
        }
    }
}

template<int N, bool Tight = false>
static __global__ void sm86_h4_candidates(const float* __restrict__ logit, H4Ws ws) {
    const int t = threadIdx.x, lane = t & 31;
    const int id = blockIdx.x * N * 256 + t * N;
    float4 values[N/4];
#pragma unroll
    for (int i = 0; i < N/4; ++i)
        if (id < 248320) values[i] = *reinterpret_cast<const float4*>(logit + id + i*4);
    // At least one entry in each disjoint class reaches this bound.
    // Keep equality so that ascending ID can break all ties afterwards.
    unsigned best = 0;
#pragma unroll
    for (int i = 0; i < 1024/N; i += 32) best = max(best, ws.hist[i + lane]);
    unsigned floor;
    if constexpr (Tight) {
        // The sixteenth largest class maximum is a lower bound on the global sixteenth.
#pragma unroll
        for (int n = 2; n <= 32; n *= 2) {
#pragma unroll
            for (int k = n/2; k; k /= 2) {
                const unsigned v = __shfl_xor_sync(0xffffffffu, best, k);
                best = (!(lane & n) == !(lane & k)) ? min(best,v) : max(best,v);
            }
        }
        floor = __shfl_sync(0xffffffffu, best, 16);
    } else {
        best = max(best, __shfl_xor_sync(0xffffffffu, best, 16));
        floor = __reduce_min_sync(0xffffffffu, best);
    }
#pragma unroll
    for (int i = 0; i < N/4; ++i) {
        const float4 v = id < 248320 ? values[i] : make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY);
        const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool yes = a[j] != -INFINITY && sm86_hkey(a[j]) >= floor;
            const unsigned bits = __ballot_sync(0xffffffffu, yes);
            if (bits) {
                const int base = lane ? 0 : atomicAdd(ws.cnt,__popc(bits));
                const int slot = __shfl_sync(0xffffffffu,base,0) + __popc(bits & ((1u << lane) - 1));
                if (yes && slot < 256) {
                    ws.ci[slot] = id + i * 4 + j;
                    ws.cv[slot] = a[j];
                }
            }
        }
    }
}

static __device__ __noinline__ void sm86_h4_full(const float* logit, H4Ws ws) {
    __shared__ unsigned keys[8];
    __shared__ int ids[8];
    const int t = threadIdx.x, lane = t & 31;
    unsigned last = 0xffffffffu;
    int prior = -1;
    for (int slot = 0; slot < 16; ++slot) {
        unsigned best = 0;
        int id = 248320;
#pragma unroll 4
        for (int i = t; i < 248320; i += 256) {
            const float f = logit[i];
            const unsigned k = sm86_hkey(f);
            if (f != -INFINITY && (k < last || (k == last && i > prior)) && k > best) {
                best = k;
                id = i;
            }
        }
        unsigned win = __reduce_max_sync(0xffffffffu, best);
        int wid = __reduce_min_sync(0xffffffffu, best == win ? id : 248320);
        if (lane == 0) { keys[t >> 5] = win; ids[t >> 5] = wid; }
        __syncthreads();
        if (t < 32) {
            unsigned k = lane < 8 ? keys[lane] : 0u;
            win = __reduce_max_sync(0xffffffffu,k);
            wid = __reduce_min_sync(0xffffffffu,lane < 8 && k == win ? ids[lane] : 248320);
            if (!lane) {
                keys[0] = win;
                ids[0] = wid;
                ws.cand[slot] = wid < 248320 ? wid : -1;
                ws.cq[slot] = wid < 248320 ? logit[wid] : -INFINITY;
            }
        }
        __syncthreads();
        last = keys[0];
        prior = ids[0];
        __syncthreads();
    }
}

template<bool Warp>
static __global__ void sm86_h4_rank(const float* logit, H4Ws ws) {
    const int n = *ws.cnt, t = threadIdx.x;
    if (n > 256) {
        sm86_h4_full(logit, ws);
        return;
    }
    if constexpr (Warp) {
        if (t >= 32) return;
        unsigned keys[8];
        int ids[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + 32 * j;
            keys[j] = i < n ? sm86_hkey(ws.cv[i]) : 0;
            ids[j] = i < n ? ws.ci[i] : 248320;
        }
#pragma unroll
        for (int slot = 0; slot < 16; ++slot) {
            unsigned best = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) best = max(best, keys[j]);
            best = __reduce_max_sync(0xffffffffu, best);
            int id = 248320;
#pragma unroll
            for (int j = 0; j < 8; ++j) if (best == keys[j]) id = min(id, ids[j]);
            id = __reduce_min_sync(0xffffffffu,id);
            if (t == slot) {
                ws.cand[t] = id == 248320 ? -1 : id;
                ws.cq[t] = id == 248320 ? -INFINITY : logit[id];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) if (ids[j] == id) keys[j] = 0, ids[j] = 248320;
        }
    } else {
        __shared__ unsigned sk[256];
        __shared__ int si[256];
        const int id = t < n ? ws.ci[t] : -1;
        const float f = t < n ? ws.cv[t] : -INFINITY;
        const unsigned key = sm86_hkey(f);
        sk[t] = key;
        si[t] = id;
        __syncthreads();
        if (t < n) {
            int rank = 0;
#pragma unroll 8
            for (int i = 0; i < n; ++i) rank += sk[i] > key || (sk[i] == key && si[i] < id);
            if (rank < 16) {
                ws.cand[rank] = id;
                ws.cq[rank] = f;
            }
        } else if (t < 16) {
            ws.cand[t] = -1;
            ws.cq[t] = -INFINITY;
        }
    }
}

static void sm86_h4_select(int mode, const float* logits, H4Ws ws, cudaStream_t stream) {
    if (mode >= 5) {
        if (mode <= 6) sm86_h4_max<4,128><<<256,256,0,stream>>>(logits, ws);
        else if (mode <= 8) sm86_h4_max<4,32><<<256,256,0,stream>>>(logits, ws);
        else if (mode <= 10) sm86_h4_max<4,4><<<256,256,0,stream>>>(logits, ws);
        else sm86_h4_max<4><<<256,256,0,stream>>>(logits, ws);
        if (mode == 5 || mode == 7 || mode == 9)
            sm86_h4_candidates<4><<<256,256,0,stream>>>(logits, ws);
        else sm86_h4_candidates<4,true><<<256,256,0,stream>>>(logits, ws);
    } else if (mode > 2) {
        sm86_h4_max<8><<<128,256,0,stream>>>(logits, ws);
        sm86_h4_candidates<8><<<128,256,0,stream>>>(logits, ws);
    } else {
        sm86_h4_max<4><<<256,256,0,stream>>>(logits, ws);
        sm86_h4_candidates<4><<<256,256,0,stream>>>(logits, ws);
    }
    if (mode >= 5 || (mode & 1)) sm86_h4_rank<false><<<1,256,0,stream>>>(logits, ws);
    else sm86_h4_rank<true><<<1,256,0,stream>>>(logits, ws);
}
