constexpr int Sm86MoeRows = 16, Sm86RowExperts = 32;
static_assert(H == 2048 && GRP == 128 && NGRP == 4 && TOPK == 8);
static __device__ float sm86_shared_rows[Sm86MoeRows * INTER];

static __device__ __forceinline__ uint4 sm86_stream(const uint4* p) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

template<bool Shared>
static __device__ __forceinline__ void sm86_rows_mma(unsigned h[2], uint4 w0, uint4 w1, uint4 b0, uint4 b1) {
    const unsigned word[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        unsigned a[4];
        if constexpr (Shared) xh_dequant_w8(word[2 * f], word[2 * f + 1], a);
        else xh_dequant_kf(word[f], a);
        const uint4 v = f < 2 ? b0 : b1;
        xh_mma(h, a, f & 1 ? v.z : v.x, f & 1 ? v.w : v.y);
    }
}

template<bool Shared>
static __device__ __forceinline__ void sm86_rows_gate(const uint4* q, const __half* s, const uint4* const x[2],
                                                      int tile, int tiles, float acc[2][4]) {
    constexpr int Words = Shared ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, first = tile * 16 + warp * 4;
    const uint4* w = q + first * 64 * Words + lane;
    uint4 weight[8 * Words];
    float scale[4][2];
#pragma unroll
    for (int i = 0; i < 8 * Words; ++i) weight[i] = sm86_stream(w + i * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const __half* p = s + (first + i) * 16 + g + j * 8;
            if constexpr (Shared) scale[i][j] = __bfloat162float(*reinterpret_cast<const bf16*>(p)) * (16.f * kXhScale);
            else scale[i][j] = __half2float(*p) * kXhScale;
        }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j >= tiles) break;
            const uint4* b = x[j] + (warp * 8 + c) * 8;
            unsigned h[2] = {};
            sm86_rows_mma<Shared>(h, weight[c * Words], weight[c * Words + Words - 1], b[0], b[1]);
            xh_flush(acc[j], h, scale[c / 2][0], scale[c / 2][1]);
        }
    }
}

static __device__ __forceinline__ void sm86_rows_reduce(float4 (*part)[2][32], int tiles, float acc[2][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (j < tiles) part[warp][j][lane] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= tiles) break;
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            const float4 v = part[i][j][lane];
            acc[j][0] += v.x; acc[j][1] += v.y; acc[j][2] += v.z; acc[j][3] += v.w;
        }
    }
}

static __global__ void __launch_bounds__(128) sm86_shared_gate_rows(const char* g0, const char* g1,
        const char* g2, const char* g3, const __half* __restrict__ x, int m) {
    QE_IDLE_PROBE_SITE;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, tiles = (m + 7) >> 3;
    const char* base = blockIdx.y < 2 ? (blockIdx.y ? g1 : g0) : (blockIdx.y == 2 ? g2 : g3);
    const uint4* row[2];
    float acc[2][4] = {};
    __shared__ float4 part[4][2][32];
#pragma unroll
    for (int j = 0; j < 2; ++j)
        row[j] = reinterpret_cast<const uint4*>(x + (8 * j + g < m ? 8 * j + g : 0) * H + t4 * 16);
    sm86_rows_gate<true>(reinterpret_cast<const uint4*>(base), reinterpret_cast<const __half*>(base + SH8_GQ), row,
                         blockIdx.x, tiles, acc);
    sm86_rows_reduce(part, tiles, acc);
    if (threadIdx.x >= 32) return;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = 8 * j + 2 * t4 + i;
            if (r < m) sm86_shared_rows[r * INTER + blockIdx.y * GRP + blockIdx.x * 8 + g] = silu(acc[j][i]) * acc[j][i + 2];
        }
}

template<int Min>
static __global__ void __launch_bounds__(128, Min) sm86_gate_rows(const MoeJob* __restrict__ jobs,
        const int* __restrict__ njobs, const int* __restrict__ jrow, const float* __restrict__ jw,
        const __half* __restrict__ x, __half* __restrict__ act, int stride, int m) { QE_IDLE_PROBE_SITE;
    const int groups = *njobs - NGRP, block = int(blockIdx.x) - NGRP;
    if (block < 0) {
        const int g = block + NGRP;
        for (int r = 0; r < m; ++r) {
            const int slot = (groups + g) * MAXM + r;
            store_xh(act + (size_t)slot * GRP, threadIdx.x, sm86_shared_rows[r * INTER + g * GRP + threadIdx.x] * jw[slot]);
        }
        return;
    }
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, tile = (block >> 2) & 15;
    __shared__ float4 part[4][2][32];
    for (int job = (block & 3) + (block >> 6) * 4; job < groups; job += stride) {
        const uint4* q = jobs[job].gq;
        const int* list = jrow + job * (MAXM + 1);
        const int count = list[0], tiles = (count + 7) >> 3;
        const uint4* row[2];
        float acc[2][4] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int slot = 8 * j + g;
            row[j] = reinterpret_cast<const uint4*>(x + (size_t)list[1 + (slot < count ? slot : 0)] * H + t4 * 16);
        }
        sm86_rows_gate<false>(q, reinterpret_cast<const __half*>(q + GG_Q / 16), row, tile, tiles, acc);
        sm86_rows_reduce(part, tiles, acc);
        if (threadIdx.x < 32) {
            const int d = tile * 8 + g;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (j >= tiles) break;
                const int slot = 8 * j + 2 * t4;
                unsigned word = 0;
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    if (slot + i < count)
                        word |= unsigned(__half_as_ushort(to_xh(silu(acc[j][i]) * acc[j][i + 2] * jw[job * MAXM + slot + i]))) << (16 * i);
                const unsigned next = __shfl_xor_sync(0xffffffffu, word, 4);
                if (!(d & 1)) {
                    unsigned* p = reinterpret_cast<unsigned*>(act + ((size_t)job * MAXM + slot) * GRP + xh_pos(d));
                    if (slot < count) p[0] = __byte_perm(word, next, 0x5410);
                    if (slot + 1 < count) p[GRP / 2] = __byte_perm(word, next, 0x7632);
                }
            }
        }
        if (job + stride >= groups) break;
        __syncthreads();
    }
}

template<bool Shared>
struct Sm86RowJob {
    uint4 w[Shared ? 4 : 2], x[4];
    float s0, s8;
    int count, row[2];

    __device__ __forceinline__ void load(const uint4* q, const __half* act, const int* list, int job) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, r = blockIdx.x;
#pragma unroll
        for (int i = 0; i < (Shared ? 4 : 2); ++i) w[i] = sm86_stream(q + (r * (Shared ? 4 : 2) + i) * 32 + lane);
        if constexpr (Shared) {
            const bf16* s = reinterpret_cast<const bf16*>(q + SH8_DQ / 16) + r * 16 + g;
            s0 = __bfloat162float(s[0]) * (16.f * kXhScale);
            s8 = __bfloat162float(s[8]) * (16.f * kXhScale);
        } else {
            const __half* s = reinterpret_cast<const __half*>(q + GD_Q / 16) + r * 16 + g;
            s0 = __half2float(s[0]) * kXhScale;
            s8 = __half2float(s[8]) * kXhScale;
        }
        list += job * (MAXM + 1);
        count = list[0];
        row[0] = list[1 + 2 * t4];
        row[1] = list[2 + 2 * t4];
        // Unused MMA columns can share row zero's cache sectors.
        input(act, job, g < count ? g : 0);
    }

    __device__ __forceinline__ void input(const __half* act, int job, int slot) {
        const uint4* a = reinterpret_cast<const uint4*>(act + ((size_t)job * MAXM + slot) * GRP + (threadIdx.x & 3) * 16);
        x[0] = a[0]; x[1] = a[1]; x[2] = a[8]; x[3] = a[9];
    }

    __device__ __forceinline__ void apply(float (*sum)[16], int first) const {
        const int lane = threadIdx.x & 31, g = lane >> 2, slot = first + 2 * (lane & 3);
        const bool on[2] = {slot < count, slot + 1 < count};
        float acc[4] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (on[i]) { acc[i] = sum[row[i]][g]; acc[i + 2] = sum[row[i]][g + 8]; }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            unsigned h[2] = {};
            if constexpr (Shared) sm86_rows_mma<true>(h, w[2 * c], w[2 * c + 1], x[2 * c], x[2 * c + 1]);
            else sm86_rows_mma<false>(h, w[c], w[c], x[2 * c], x[2 * c + 1]);
            xh_flush(acc, h, s0, s8);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (on[i]) { sum[row[i]][g] = acc[i]; sum[row[i]][g + 8] = acc[i + 2]; }
        __syncwarp();
    }

    __device__ __forceinline__ void run(float (*sum)[16], const __half* act, const int* list, int job) {
        apply(sum, 0);
        if (count <= 8) return;
        const int lane = threadIdx.x & 31, slot = 8 + (lane >> 2);
        list += job * (MAXM + 1);
        row[0] = list[9 + 2 * (lane & 3)];
        row[1] = list[10 + 2 * (lane & 3)];
        input(act, job, slot < count ? slot : 0);
        apply(sum, 8);
    }
};

template<bool Shared, int Depth>
static __device__ __forceinline__ void sm86_rows_span(const MoeJob* jobs, const int* jrow, const __half* act,
                                                      int begin, int end, float (*sum)[16]) {
    const int lane = threadIdx.x & 31;
    for (int section = begin; section < end; section += 32) {
        const int stop = min(end, section + 32);
        const auto ptr = section + lane < stop ? reinterpret_cast<unsigned long long>(jobs[section + lane].dq) : 0ull;
        for (int i = section; i < stop; i += Depth) {
            Sm86RowJob<Shared> job[Depth];
#pragma unroll
            for (int d = 0; d < Depth; ++d)
                if (i + d < stop)
                    job[d].load(reinterpret_cast<const uint4*>(__shfl_sync(0xffffffffu, ptr, i + d - section)), act, jrow, i + d);
#pragma unroll
            for (int d = 0; d < Depth; ++d)
                if (i + d < stop) job[d].run(sum, act, jrow, i + d);
        }
    }
}

template<int Depth, int Min>
static __global__ void __launch_bounds__(256, Min) sm86_down_rows(const MoeJob* __restrict__ jobs,
        const int* __restrict__ njobs, const int* __restrict__ jrow, const __half* __restrict__ act,
        float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    __shared__ float sum[8][Sm86MoeRows][16];
    const int t = threadIdx.x, warp = t >> 5;
#pragma unroll
    for (int i = t; i < 8 * Sm86MoeRows * 16; i += 256) (&sum[0][0][0])[i] = 0.f;
    __syncthreads();
    const int n = *njobs, warps = g_moe_dn_1w ? 1 : 8;
    const int begin = warp < warps ? warp * n / warps : 0, end = warp < warps ? (warp + 1) * n / warps : 0;
    const int routed = n - NGRP;
    sm86_rows_span<false, Depth>(jobs, jrow, act, begin, min(end, routed), sum[warp]);
    sm86_rows_span<true, 1>(jobs, jrow, act, max(begin, routed), end, sum[warp]);
    __syncthreads();
    const int row = t >> 4, col = t & 15;
    if (row >= m) return;
    float v = sum[0][row][col];
#pragma unroll
    for (int i = 1; i < 8; ++i) v += sum[i][row][col];
    out[(size_t)row * H + blockIdx.x * 16 + col] = v;
}

static void sm86_shared_rows_launch(char* const* groups, const __half* x, int m, cudaStream_t st) {
    CHECK(m > 8 && m <= Sm86MoeRows, "sm86 shared gate rows");
    sm86_shared_gate_rows<<<dim3(16, NGRP), 128, 0, st>>>(groups[0], groups[1], groups[2], groups[3], x, m);
}

static void sm86_gate_rows_launch(const MoeJob* jobs, const int* njobs, const int* jrow, const float* jw,
                                  const __half* x, __half* act, int maxj, int m, cudaStream_t st) {
    CHECK(m > 8 && m <= Sm86MoeRows && maxj > NGRP, "sm86 gate rows");
    const int stride = std::min((maxj - NGRP + 3) / 4 * 4, 320);
    sm86_gate_rows<6><<<NGRP + stride * 16, 128, 0, st>>>(jobs, njobs, jrow, jw, x, act, stride, m);
}

static void sm86_down_rows_launch(const MoeJob* jobs, const int* njobs, const int* jrow, const __half* act,
                                  float* out, int m, cudaStream_t st) {
    CHECK(m > 8 && m <= Sm86MoeRows, "sm86 down rows");
    sm86_down_rows<2, 2><<<H / 16, 256, 0, st>>>(jobs, njobs, jrow, act, out, m);
}
