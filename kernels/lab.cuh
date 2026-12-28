#include "state/residual.cuh"

static __half* hc_pack_address = nullptr;
static bool residual_ready = false;
__half* sm86_hc_buffer();
void sm86_down_commit(int, const MoeJob*, const int*, const __half*, float*, int, cudaStream_t, Sm86Residual);
void sm86_dense_commit(int, const W8&, float*, int, cudaStream_t, Sm86Residual);
void sm86_hc_ready(const HcW&, float*, int, cudaStream_t);

void sm86_score_launch(int, int, const bf16*, const float*, const int*, const int*, int, float*, cudaStream_t);
void sm86_choose(int, int, const float*, int, const int*, int*, int*, unsigned*, cudaStream_t);

struct Arm {
    int id, dense_in, dense_out, hd, hu, mid, route, rec, gu, dn, pf, side, att, sh, layout, idx, scr, audit, rows, pgu, ptest, patt, phd, pdn, pjobs, pidx, ix, ab, phu, ce;
};

static Arm arm{};
static const char* sm86_blocked = nullptr;

static bool sm86_single_gpu(const Plan& p) {
    // Each pipeline stage can have a tensor-parallel width of one.
    return p.ngpu == 1 && !p.pp() && p.first() && p.last();
}

static int sm86_idx_rows(const Plan& p, int normal) {
    if (!sm86_single_gpu(p)) return normal;
    static const int rows = env_int("FLASH_SM86_IDX_ROWS", 0);
    // Borrowing DECM rows for the final tail must leave a prefill-sized first chunk.
    CHECK(!rows || (rows >= 3 * DECM && rows <= 512 && rows % DECM == 0),
          "sm86 index rows must be 0 or a multiple of 32 in 96..512");
    return rows ? std::min(rows, normal) : normal;
}
void sm86_lane_down(int, const HcW&, const float*, float*, const float*, const float*, float*, float*, cudaStream_t);
void sm86_lane_mix(int, const HcW&, const float*, bf16*, __half*, float*, const float*, cudaStream_t, __half*, float*, __half*);
static std::map<std::pair<int, long long>, long long> pp_keys;
static __device__ unsigned long long pp_words[16];

static void sm86_sample_lists(const int* sel, const int* counts, const int* pos, int stride, int m, cudaStream_t st) {
    static const char* path = std::getenv("FLASH_SM86_INDEX_FILE");
    static int calls = 0;
    if (!path || !sel || m < 2 || stride < IDX_TOPB || ++calls % 127) return;
    std::vector<int> n(m), data(2 + m * IDX_TOPB);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), pos, sizeof(int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(n.data(), counts, m * sizeof(int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int size : n) if (size != IDX_TOPB) return;
    data[1] = m;
    CUDA_CHECK(cudaMemcpy2DAsync(data.data()+2, IDX_TOPB * sizeof(int), sel, stride * sizeof(int),
                                 IDX_TOPB * sizeof(int), m, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    static FILE* f = fopen(path,"wbx");
    CHECK(f && fwrite(data.data(), sizeof(int), data.size(), f) == data.size() && !fflush(f), "cannot save sampled attention indices");
}

extern "C" int sm86_pp_counts(unsigned long long* dst) {
    return cudaMemcpyFromSymbol(dst, pp_words, sizeof(pp_words));
}

struct Sm86Warm {
    const char* p[5];
    int router;
};
static Sm86Warm warm;
static const uint4* dn_next;
static int warm_mode;
void sm86_dn_warm(int, int, const MoeJob*, const int*, const __half*, float*, int, cudaStream_t, const uint4*);

static __global__ void sm86_fetch(Sm86Warm data, int mask) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (data.router) {
        if ((mask & 16) && i < RROWS * H / 128)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(data.p[4] + i * 128));
        if ((mask & 8) && i < NGRP * SH8_GQ / 128)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(data.p[i / (SH8_GQ / 128)] + i % (SH8_GQ / 128) * 128));
    } else if ((mask & 32) && i < 16384)
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(data.p[4] + i * 128));
}

static __device__ float shadow[8 * RW];
static float* other_r = nullptr;
void sm86_shadow_norm(float*, int, const float*, const float*, float*, float*, cudaStream_t);
static bool pack_input = false, gdn_packed = false;
static __half* packed_device = nullptr;
__half* sm86_packed_addr();

static __device__ __forceinline__ void put_packed(__half* packed, int tok, int d, bf16 v) {
    const int off = (d / 32) * 256 + tok * 32 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + (d & 1);
    packed[off] = __float2half_rn(__bfloat162float(v));
}

static __global__ void sm86_pack_out(const float* __restrict__ o, const float* __restrict__ z, int ldz,
        const bf16* __restrict__ w, int vl, bf16* __restrict__ out, __half* __restrict__ packed, const uint4* pf) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int index = (t * vl + hv) * 128 + j;
    if (pf)
        for (int i = index; i < 16384; i += vl * 128 * gridDim.y)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(pf + i * 8));
    const float v = o[index];
    const float ss = block_sum<128>(v * v, red);
    const float n = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
    const float r = __bfloat162float(w[j]) * n * sigm(z[t * ldz + hv * 128 + j]);
    const bf16 b = __float2bfloat16(r);
    out[index] = b;
    put_packed(packed, t, hv * 128 + j, b);
}
static bool measuring = false;
static unsigned char* trace_buf = nullptr;
static constexpr size_t trace_cap = 384ull << 20;
static std::vector<std::pair<const char*, size_t>> trace_fields;
static size_t trace_size = 0;

extern "C" int sm86_arm(const Arm* a) {
    if (sm86_blocked) {
        if (!a->id) return 0;
        fprintf(stderr, "[sm86] profile rejected: %s\n", sm86_blocked);
        return -1;
    }
#ifdef SM86_KV_PAIRS
    if (a->id && (a->patt != 66 || a->att != 5 || !(a->side & 4))) return -1;
#else
    if (a->patt == 66) return -1;
#endif
    arm = *a;
    if (arm.ptest) {
        const unsigned long long zeros[16] = {};
        CUDA_CHECK(cudaMemcpyToSymbol(pp_words, zeros, sizeof(zeros)));
    }
    if (!hc_pack_address && ((arm.dn >= 21 && arm.dn <= 24) || arm.dense_out >= 27)) hc_pack_address = sm86_hc_buffer();
    if (arm.hd >= 11 && !other_r) CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&other_r), shadow));
    if (!packed_device && (arm.dense_in == 8 || arm.dense_out == 8 || arm.dense_out >= 18 || arm.route >= 10)) packed_device = sm86_packed_addr();
    if (arm.audit && !trace_buf) return cudaMalloc(&trace_buf, trace_cap);
    return 0;
}

extern "C" int sm86_free() {
    if (!trace_buf) return 0;
    cudaError_t rc = cudaFree(trace_buf);
    trace_buf = nullptr;
    return rc;
}

static void* reserve_trace(const char* label, size_t bytes) {
    CHECK(trace_size + bytes <= trace_cap, "sm86 trace full");
    auto* dst = trace_buf + trace_size;
    trace_size += bytes;
    trace_fields.emplace_back(label, trace_size);
    return dst;
}

template<typename T>
static void observe(const char* label, const T* src, size_t n, cudaStream_t st) {
    if (!measuring || !arm.audit || !src) return;
    if (arm.audit == 3 && strcmp(label, "split") && strcmp(label, "qsa")) return;
    CUDA_CHECK(cudaMemcpyAsync(reserve_trace(label, n * sizeof(T)), src, n * sizeof(T), cudaMemcpyDeviceToDevice, st));
}

extern "C" size_t sm86_trace(void* dst) {
    if (!dst) return trace_size;
    CUDA_CHECK(cudaMemcpy(dst, trace_buf, trace_size, cudaMemcpyDeviceToHost));
    return trace_size;
}

extern "C" const char* sm86_field(int i, size_t* end) {
    if (i < 0 || size_t(i) >= trace_fields.size()) return nullptr;
    *end = trace_fields[i].second;
    return trace_fields[i].first;
}

static __global__ void collect_jobs(const MoeJob* jobs, const int* nj, const float* jw,
        const __half* act, int m, unsigned* dest, int layout) { QE_IDLE_PROBE_SITE;
    const int j = blockIdx.x;
    const int width = act ? m * GRP / 2 : 8 + m;
    const void* src = act ? (const void*)(act + j * MAXM * GRP) : (const void*)(jobs + j);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        unsigned x = 0;
        if (j < *nj) x = !act && i >= 8 ? __float_as_uint(jw[j * MAXM + i - 8]) : static_cast<const unsigned*>(src)[i];
        if (act && layout && j < *nj - NGRP) {
            const int row = i / 64, sub = i / 8 % 4, k = i % 8 + (i / 32 % 2) * 8;
            const int v = 1 << max(0, 4 - layout);
            int at;
            if (layout == 1) at = j * 512 + i;
            else if (layout == 5) at = j * 64 + k * 4 + sub;
            else at = j * 512 + (k / v * 32 + row * 4 + sub) * v + k % v;
            x = reinterpret_cast<const unsigned*>(act)[at];
        }
        dest[j * width + i] = x;
    }
}

static void observe_jobs(const MoeJob* jobs, const int* nj, const float* jw, const __half* act, int m, cudaStream_t st) {
    if (!measuring || !arm.audit || arm.audit == 3) return;
    static_assert(sizeof(MoeJob) == 32);
    const int n = (TOPK * m + 1) * NGRP;
    auto* dst = static_cast<unsigned*>(reserve_trace(act ? "gu" : "jobs", n * (act ? m * GRP / 2 : 8 + m) * 4));
    collect_jobs<<<n, 128, 0, st>>>(jobs, nj, jw, act, m, dst, arm.layout);
}

static constexpr int state_words = LNV * DK * DV / 2;
static constexpr int pending_words = LNV * DREC;

static __global__ void collect_state(float* const* states, float* const* pending, const unsigned* stepcs,
                                      const int* slots, unsigned* data) { QE_IDLE_PROBE_SITE;
    const int row = blockIdx.y, slot = slots[row];
    const unsigned* state = reinterpret_cast<const unsigned*>(states[slot]);
    const unsigned* next = reinterpret_cast<const unsigned*>(pending[slot]) + (stepcs[slot] & 1u) * MAXP * pending_words;
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int width = state_words + pending_words;
    if (pos < width) data[row * width + pos] = pos < state_words ? state[pos] : next[pos - state_words];
}

static void observe_state(float* const* states, float* const* pending, const unsigned* stepcs,
                          const int* slots, int m, cudaStream_t st) {
    if (!measuring || arm.audit != 2) return;
    constexpr int width = state_words + pending_words;
    auto* dst = static_cast<unsigned*>(reserve_trace("state", size_t(m) * width * 4));
    collect_state<<<dim3((width + 255) / 256, m), 256, 0, st>>>(states, pending, stepcs, slots, dst);
}

void sm86_bf(int, const W16&, const bf16*, float*, int, cudaStream_t);
void sm86_qkv_span(const W8&, const bf16*, float*, int, int, cudaStream_t);
void sm86_gdn_span(const W8&, const bf16*, float*, int, int, int, cudaStream_t);
void sm86_w8(int mode, const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st);
void sm86_down(int, const MoeJob*, const int*, const __half*, float*, int, cudaStream_t);
void sm86_hc_start(int, const HcW&, float*, float*, int, const float*, const float*, float*, __half*, float*, cudaStream_t);
void sm86_hc_end(int, int, int, const uint4*, const float*, const float*, __half*, float*, int, cudaStream_t);
void sm86_shared_gate(int, char* const*, const int*, const __half*, int, cudaStream_t);
void sm86_compact_down(int, int, const MoeJob*, const int*, const __half*, float*, int, cudaStream_t);
void sm86_gate_up(int, int, int, const MoeJob*, const int*, const float*, const __half*, __half*, int, cudaStream_t);

void sm86_route_regs(int mode, const uint4* q, const bf16* s, const bf16* x, int m,
        float* part, unsigned* cnt, float* lg, int* gsel, float* gw, float* gsh, int* stats, const int* gmap,
        const char* groups, ColdTab ct, int ndev, MoeJob* jobs, float* jw, int* njobs, unsigned* coldcnt, cudaStream_t st);
void sm86_hcd_stage_launch(int, const HcW&, const float*, float*, int, const float*, const float*, cudaStream_t);

void sm86_band_launch(int, const HcW&, const float*, float*, const float*, const float*, cudaStream_t);
void sm86_band_up(int, const HcW&, const float*, bf16*, __half*, float*, const float*, cudaStream_t, __half*, const char*, size_t, float*, __half*);

void sm86_gdn(int, int, const float*, const float*, const float*, float* const*, float* const*, const int*, const int*, const unsigned*, float*, cudaStream_t);
