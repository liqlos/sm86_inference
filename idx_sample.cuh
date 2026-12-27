// Sample ranks set an admission threshold only. Certify it over the entire
// score row before using it. The final bitset keeps ties and original order.
template<bool Prefill, int Unroll, bool Grid = false, int Map = 0>
static __global__ void __launch_bounds__(1024) sm86_sample_idx(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos, int* __restrict__ ids, int* __restrict__ counts, unsigned* seq) { QE_IDLE_PROBE_SITE;
    constexpr int N = 1024, Cap = 3584, Words = 4096;
    const int tid = threadIdx.x, row = blockIdx.x, warp = tid / 32, lane = tid % 32;
    const int n = ((Prefill ? *pos + row : pos[row]) + 1) / IDX_R;
    if (!(row | tid)) ++*seq;
    if (n <= IDX_TOPB) {
        if (!tid) counts[row] = -1;
        return;
    }
    const float* src = scores + size_t(row) * stride;
    __shared__ __align__(16) unsigned hist[256], bits[Words];
    __shared__ uint2 packed[Cap], digit;
    __shared__ unsigned admitted, totals[32];
    constexpr bool vector = Map & 1, preload = Map & 2, all_warps = Map & 4;
    constexpr int Edge = Map & 256 ? 64 : Map & 128 ? 32 : 0;
    __shared__ unsigned final_keys[Edge + 1];
    if constexpr (Edge) if (!tid) final_keys[Edge] = 0;
    unsigned prefix = 0, k = IDX_TOPB;
    for (int j = tid; j < Words; j += N) bits[j] = 0;
    const int sample = ((tid >> 3) * (n / 8) / 128) * 8 + (tid & 7);
    auto start = [&] {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
    };
    auto finish = [&] (int shift) {
        __syncthreads();
        if (all_warps || !warp) sm86_bin<all_warps>(hist, k, &digit);
        __syncthreads();
        prefix |= digit.x << shift;
        k = digit.y;
    };
    if constexpr (Grid) {
        static_assert(!Prefill && Cap == IdxPack);
        auto& buf = idx_stripe[row];
        if (!tid) { admitted = buf.size; buf.size = 0; }
        __syncthreads();
        if (admitted <= Cap)
            for (int j = tid; j < admitted; j += N) packed[j] = buf.pair[j];
    } else {
        unsigned x = sm86_long_key(src[sample]);
        k = min(1000, 5 + (N * 1280 + n - 1) / n);
        if (!tid) admitted = 0;
        if constexpr (Map & 32) {
            if (tid < 256) hist[tid] = 0;
            if (!warp) {
                unsigned top = __reduce_max_sync(0xffffffffu, x >> 17);
                if (!lane) digit.x = max(top, 128u) - 128u;
            }
            __syncthreads();
            unsigned bias = digit.x;
            sm86_long_hist_add(hist, min(255u, max(x >> 17, bias) - bias), true);
            finish(17);
            prefix = digit.x ? (bias + digit.x) << 17 : 0;
        } else
#pragma unroll
        for (int shift = 24; shift >= 16; shift -= 8) {
            start();
            sm86_long_hist_add(hist, (x >> shift) & 255u, shift == 24 || (x & 0xff000000u) == prefix);
            finish(shift);
            if (!k) break;
        }
        for (int off = 0; off < n; off += Unroll * N) {
            unsigned keys[Unroll];
#pragma unroll
            for (int j = 0; j < Unroll; ++j) {
                const int i = off + j*N + tid;
                keys[j] = i < n ? sm86_long_key(src[i]) : 0;
            }
            if constexpr (Map & 16) {
                unsigned masks[Unroll], count = 0;
#pragma unroll
                for (int j = 0; j < Unroll; ++j) {
                    masks[j] = __ballot_sync(0xffffffffu, off + j*N + tid < n && keys[j] >= prefix);
                    count += __popc(masks[j]);
                }
                if (count) {
                    unsigned base = !lane ? atomicAdd(&admitted, count) : 0;
                    base = __shfl_sync(0xffffffffu, base, 0);
#pragma unroll
                    for (int j = 0; j < Unroll; ++j) {
                        const unsigned at = base + __popc(masks[j] & ((1u << lane) - 1u));
                        if ((masks[j] & (1u << lane)) && at < Cap)
                            packed[at] = make_uint2(keys[j], off + j*N + tid);
                        base += __popc(masks[j]);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < Unroll; ++j) {
                    const int i = off + j*N + tid;
                    const bool accept = i < n && keys[j] >= prefix;
                    const unsigned mask = __ballot_sync(0xffffffffu, accept);
                    if (mask) {
                        unsigned base = !lane ? atomicAdd(&admitted, __popc(mask)) : 0;
                        base = __shfl_sync(0xffffffffu, base, 0);
                        const unsigned at = base + __popc(mask & ((1u << lane) - 1u));
                        if (accept && at < Cap) packed[at] = make_uint2(keys[j], i);
                    }
                }
            }
        }
    }
    __syncthreads();
    const int got = admitted;
    const bool fit = got >= IDX_TOPB && got <= Cap;
    const int size = fit ? got : n;
    unsigned vreg[4];
    if constexpr (preload) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j*N;
            vreg[j] = fit && i < got ? packed[i].x : 0;
        }
    }
    prefix = 0;
    k = IDX_TOPB;
    int first = 24;
    if constexpr (preload && (Map & 8)) {
        if (fit) {
            // Only interior bins encode an exact high half. Either saturated edge
            // restarts the full radix pass, including all ties.
            const unsigned bias = max(128u, packed[0].x >> 16) - 128u;
            start();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned bin = min(255u, max(vreg[j] >> 16, bias) - bias);
                sm86_long_hist_add(hist, bin, tid + j*N < size);
            }
            finish(16);
            if (digit.x > 0 && digit.x < 255) {
                prefix += bias << 16;
                first = 8;
                if constexpr (Edge) {
                    const unsigned count = hist[digit.x];
                    __syncthreads();
                    if (k && count <= Edge) {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (tid + j*N < size && (vreg[j] & 0xffff0000u) == prefix)
                                final_keys[atomicAdd(final_keys + Edge,1u)] = vreg[j];
                        __syncthreads();
                        // One warp per possible crossing key. Only the first
                        // occurrence publishes when multiple keys tie at k.
                        for (int j = warp; j < int(count); j += 32) {
                            const unsigned a = final_keys[j];
                            unsigned above = 0, equal = 0, prior = 0;
#pragma unroll
                            for (int z = 0; z < Edge; z += 32) {
                                const int i = lane + z;
                                const unsigned v = i < count ? final_keys[i] : 0;
                                above += __popc(__ballot_sync(0xffffffffu, v > a));
                                equal += __popc(__ballot_sync(0xffffffffu, v == a));
                                prior |= __ballot_sync(0xffffffffu, i < j && v == a);
                            }
                            if (!lane && !prior && above < k && k <= above + equal) digit.y = a;
                        }
                        __syncthreads();
                        prefix = digit.y;
                        k = 0;
                    }
                }
            } else {
                prefix = 0;
                k = IDX_TOPB;
            }
        }
    }
#pragma unroll 1
    for (int shift = first; shift >= 0 && k; shift -= 8) {
        const unsigned keep = shift == 24 ? 0 : 0xffffffffu << (shift + 8);
        start();
        if (preload && fit) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = vreg[j];
                const bool active = tid + j*N < size && (v & keep) == prefix;
                if constexpr (Map & 64) {
                    if (active) atomicAdd(hist + ((v >> shift) & 255u), 1u);
                } else sm86_long_hist_add(hist, (v >> shift) & 255u, active);
            }
        } else {
            for (int off = 0; off < size; off += N) {
                const int i = off + tid;
                const unsigned v = i >= size ? 0 : fit ? packed[i].x : sm86_long_key(src[i]);
                sm86_long_hist_add(hist, (v >> shift) & 255u, i < size && (v & keep) == prefix);
            }
        }
        finish(shift);
    }
    if (fit) {
        for (int i = tid; i < size; i += N) {
            const uint2 a = packed[i];
            if (a.x >= prefix) atomicOr(bits + (a.y >> 5), 1u << (a.y & 31));
        }
    } else {
        for (int off = 0; off < n; off += N) {
            const int i = off + tid;
            const unsigned mask = __ballot_sync(0xffffffffu, i < n && sm86_long_key(src[i]) >= prefix);
            if (!lane) bits[i >> 5] = mask;
        }
    }
    __syncthreads();
    unsigned v[4], rank[4], count = 0;
    if constexpr (vector) {
        const uint4 mask = reinterpret_cast<const uint4*>(bits)[tid];
        v[0] = mask.x; v[1] = mask.y; v[2] = mask.z; v[3] = mask.w;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rank[j] = count;
            count += __popc(v[j]);
        }
        unsigned inc = count;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const unsigned prev = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += prev;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) rank[j] += inc - count;
        count = __shfl_sync(0xffffffffu, inc, 31);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = bits[(warp*4 + j)*32 + lane];
            const unsigned amount = __popc(v[j]);
            unsigned inc = amount;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const unsigned prev = __shfl_up_sync(0xffffffffu, inc, d);
                if (lane >= d) inc += prev;
            }
            rank[j] = count + inc - amount;
            count += __shfl_sync(0xffffffffu, inc, 31);
        }
    }
    if (!lane) totals[warp] = count;
    __syncthreads();
    const int base = __reduce_add_sync(0xffffffffu, lane < warp ? totals[lane] : 0);
    if (tid == N - 32) counts[row] = base + count;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int dst = base + rank[j];
        for (unsigned s = v[j]; s; s &= s-1) {
            const int id = (vector ? tid*4+j : (warp*4+j)*32+lane)*32 + (__ffs(s) - 1);
            // All reads, including the full pass on ties, precede the mask barrier.
            if constexpr (Prefill && Map == 27) {
                if (!ids) {
                    const_cast<float*>(src)[dst++] = __int_as_float(id);
                    continue;
                }
            }
            ids[size_t(row)*stride + dst++] = id;
        }
    }
}
