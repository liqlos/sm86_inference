#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_profiler_api.h>
#include "common/env.h"
#include "common/idle_probe.cuh"
#include "common/qe_log.h"
#define QE_FLASH_DEV_TU
#include "models/qfn/engine.h"
#include "models/qfn/kernels.cuh"

[[noreturn]] void qe_fatal_cuda(int code, const char* file, int line) {
    fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
[[noreturn]] void qe_fatal_check() { std::abort(); }
void qe_wd_register(void (*)(const QeWdDev&)) {}

using namespace flash;
static_assert(H == 2048 && NE == 256 && TOPK == 8 && NGRP == 4 && RROWS == 272);

static std::vector<void*> allocations;
template<class T> static T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    allocations.push_back(p);
    return p;
}
static void release(cudaStream_t s) {
    CUDA_CHECK(cudaStreamDestroy(s));
    for (void* p : allocations) CUDA_CHECK(cudaFree(p));
}

__device__ static unsigned mix(unsigned v) {
    v ^= v >> 16; v *= 0x85ebca6bu; v ^= v >> 13; v *= 0xc2b2ae35u;
    return v ^ (v >> 16);
}

// mode 0 is finite random, 1 gives repeated logits, 2 makes the input zero.
__global__ static void initialize(uint4* q, bf16* scales, bf16* x, __half* packed, unsigned seed, int mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    for (int j = i; j < RROWS * H / 16; j += stride) {
        const unsigned a = mix(unsigned(j) ^ seed);
        q[j] = mode == 1 ? make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u)
                         : make_uint4(a, mix(a + 1), mix(a + 2), mix(a + 3));
    }
    for (int j = i; j < RROWS * H / 128; j += stride) {
        const unsigned a = mix(unsigned(j) + seed);
        const int row = (j / (H / 128 * 16)) * 16 + j % 16;
        float v = mode == 1 ? 0.002f * (1 + row % 4) : 0.002f + float(a % 1024) * 0.000006f;
        scales[j] = __float2bfloat16(v);
    }
    for (int d = i; d < H; d += stride) {
        const unsigned a = mix(unsigned(d) + seed * 17u);
        const float f = mode == 2 ? 0.f : float(int(a % 2001) - 1000) * 0.001f;
        const bf16 v = __float2bfloat16(f);
        x[d] = v;
        const int off = (d / 32) * 256 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + (d & 1);
        packed[off] = __float2half_rn(__bfloat162float(v));
    }
}

struct Arm {
    float *logits, *weights, *shared, *jw;
    int *selected, *stats, *njobs;
    MoeJob* jobs;
    unsigned *count, *cold;
};
static Arm make_arm() {
    return {alloc<float>(RROWS), alloc<float>(TOPK), alloc<float>(1), alloc<float>(MAXJOB * MAXM),
            alloc<int>(TOPK), alloc<int>(NE), alloc<int>(1), alloc<MoeJob>(MAXJOB), alloc<unsigned>(1), alloc<unsigned>(1)};
}
static void reset(Arm a, cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(a.count, 0, sizeof(unsigned), s));
    CUDA_CHECK(cudaMemsetAsync(a.cold, 0, sizeof(unsigned), s));
    CUDA_CHECK(cudaMemsetAsync(a.stats, 0, NE * sizeof(int), s));
    CUDA_CHECK(cudaMemsetAsync(a.njobs, 0, sizeof(int), s));
    CUDA_CHECK(cudaMemsetAsync(a.jobs, 0xa5, MAXJOB * sizeof(MoeJob), s));
    CUDA_CHECK(cudaMemsetAsync(a.jw, 0xa5, MAXJOB * MAXM * sizeof(float), s));
}
static void launch(int arm, Arm a, const uint4* q, const bf16* scales, const bf16* x, const __half* packed,
                   float* part, const int* map, const char* groups, cudaStream_t s, bool stats = true) {
    int* stat = stats ? a.stats : nullptr;
    if (arm == 0)
        k_route_f<><<<dim3((RF_TILES + 3) / 4, RF_SPLIT), 512, 0, s>>>(
            q, scales, x, 1, part, a.count, a.logits, a.selected, a.weights, a.shared, stat,
            map, groups, ColdTab{}, (NE + 1) * NGRP, a.jobs, a.jw, a.njobs, a.cold, nullptr);
    else if (arm == 1)
        k_route_f<true><<<RF_TILES, 512, 0, s>>>(
            q, scales, x, 1, part, a.count, a.logits, a.selected, a.weights, a.shared, stat,
            map, groups, ColdTab{}, (NE + 1) * NGRP, a.jobs, a.jw, a.njobs, a.cold, nullptr);
    else
        k_route_f<true, true><<<RF_TILES, 512, 0, s>>>(
            q, scales, x, 1, part, a.count, a.logits, a.selected, a.weights, a.shared, stat,
            map, groups, ColdTab{}, (NE + 1) * NGRP, a.jobs, a.jw, a.njobs, a.cold, reinterpret_cast<const uint4*>(packed));
    CUDA_CHECK(cudaGetLastError());
}
template<class T> static std::vector<T> read(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template<class T> static bool equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

struct Result {
    std::vector<float> logits, weights, shared, jw;
    std::vector<int> selected, stats, count;
    std::vector<unsigned> counters;
    std::vector<MoeJob> jobs;
};
static Result collect(Arm a, cudaStream_t s) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    Result r;
    r.count = read(a.njobs, 1);
    if (r.count[0] < 0 || r.count[0] > MAXJOB) {
        fprintf(stderr, "invalid job count %d\n", r.count[0]); std::exit(1);
    }
    r.logits = read(a.logits, RROWS); r.selected = read(a.selected, TOPK);
    r.weights = read(a.weights, TOPK); r.shared = read(a.shared, 1); r.stats = read(a.stats, NE);
    r.counters = read(a.count, 1);
    const auto cold = read(a.cold, 1);
    if (r.counters[0] || cold[0]) { fprintf(stderr, "counter did not reset\n"); std::exit(1); }
    r.jobs = read(a.jobs, r.count[0]);
    auto all_jw = read(a.jw, (size_t)r.count[0] * MAXM);
    for (int j = 0; j < r.count[0]; ++j) r.jw.push_back(all_jw[(size_t)j * MAXM]);
    return r;
}
static bool compare(const Result& a, const Result& b) {
    bool ok = true;
    auto check = [&](const char* name, const auto& x, const auto& y) {
        if (!equal(x, y)) { fprintf(stderr, "different %s\n", name); ok = false; }
    };
    check("logits", a.logits, b.logits); check("selected", a.selected, b.selected);
    check("weights", a.weights, b.weights); check("shared", a.shared, b.shared);
    check("stats", a.stats, b.stats); check("count", a.count, b.count);
    check("counters", a.counters, b.counters); check("jobs", a.jobs, b.jobs); check("jw", a.jw, b.jw);
    return ok;
}
static bool contract(const Result& r, const std::vector<int>& map, const char* groups, const char* shared, bool sh8) {
    std::vector<int> chosen(NE, -1);
    for (int k = 0; k < TOPK; ++k) {
        int e = r.selected[k];
        if (e < 0 || e >= NE || chosen[e] >= 0) return false;
        chosen[e] = k;
    }
    int j = 0;
    for (int e = 0; e <= NE; ++e) {
        if (e < NE && chosen[e] < 0) continue;
        for (int g = 0; g < NGRP; ++g) {
            const int li = map[e * NGRP + g];
            if (li < 0) continue;
            if (j >= r.count[0]) return false;
            const bool record = e == NE && sh8;
            uintptr_t p = record ? uintptr_t(shared) + (size_t)g * SH8_BYTES
                                 : uintptr_t(groups) + (size_t)li * GRP_BYTES;
            const MoeJob& job = r.jobs[j];
            if (uintptr_t(job.gq) != (p | uintptr_t(record)) ||
                uintptr_t(job.gs) != p + (record ? SH8_GQ : GG_Q) ||
                uintptr_t(job.dq) != p + (record ? SH8_GQ + SH8_GS : GG_Q + GG_S) ||
                uintptr_t(job.ds) != p + (record ? SH8_GQ + SH8_GS + SH8_DQ : GG_Q + GG_S + GD_Q)) return false;
            const float expected = e == NE ? r.shared[0] : r.weights[chosen[e]];
            if (memcmp(&expected, &r.jw[j], sizeof(float))) return false;
            ++j;
        }
    }
    if (j != r.count[0]) return false;
    for (int e = 0; e < NE; ++e) if (r.stats[e] != (chosen[e] >= 0)) return false;
    return true;
}

int main(int argc, char** argv) {
    bool sanity = false;
    int profile = -1, iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--sanity")) sanity = true;
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) {
            const char* p = argv[++i]; profile = !strcmp(p, "stock") ? 0 : !strcmp(p, "merged") ? 1 : !strcmp(p, "packed") ? 2 : -2;
        } else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else { fprintf(stderr, "usage: %s [--sanity] [--profile stock|merged|packed] [--iters N]\n", argv[0]); return 2; }
    }
    if (profile == -2 || iters < 1 || (sanity && profile >= 0)) return 2;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 6) { fprintf(stderr, "SM86 required\n"); return 2; }
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t s; CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto* q = alloc<uint4>((size_t)RROWS * H / 16);
    auto* scales = alloc<bf16>((size_t)RROWS * H / 128);
    auto* x = alloc<bf16>(H);
    auto* packed = alloc<__half>((size_t)H * 8);
    auto* part = alloc<float>((size_t)RF_SPLIT * RF_TILES * 32 * 4);
    auto* dmap = alloc<int>(kGmapBytes / sizeof(int));
    auto* groups = alloc<char>((size_t)(NE + 1) * NGRP * GRP_BYTES);
    auto* shared = alloc<char>((size_t)NGRP * SH8_BYTES);
    Arm arms[3] = {make_arm(), make_arm(), make_arm()};
    struct Case { unsigned seed; int mode, sparse; bool sh8; };
    const Case cases[] = {{17,0,0,true}, {991,0,0,true}, {4241,0,1,true}, {83,0,2,false},
                          {12,1,0,true}, {12,1,1,false}, {73,2,0,true}};
    for (const Case& c : cases) {
        std::vector<int> map(kGmapBytes / sizeof(int), -1);
        for (int e = 0; e <= NE; ++e) for (int g = 0; g < NGRP; ++g) {
            const bool keep = e == NE || c.sparse == 0 || (c.sparse == 1 && (e + g) % 3 != 0) ||
                              (c.sparse == 2 && e % 7 == 0 && g < 2);
            if (keep) map[e * NGRP + g] = e * NGRP + g;
        }
        std::fill(map.begin() + kSh8Off, map.end(), 0);
        if (c.sh8) for (int g = 0; g < NGRP; ++g) {
            uintptr_t p = uintptr_t(shared) + (size_t)g * SH8_BYTES;
            memcpy(map.data() + kSh8Off + 2 * g, &p, sizeof(p));
        }
        CUDA_CHECK(cudaMemcpyAsync(dmap, map.data(), kGmapBytes, cudaMemcpyHostToDevice, s));
        initialize<<<128, 256, 0, s>>>(q, scales, x, packed, c.seed, c.mode);
        CUDA_CHECK(cudaGetLastError());
        Result result[3];
        for (int a = 0; a < 3; ++a) {
            reset(arms[a], s);
            launch(a, arms[a], q, scales, x, packed, part, dmap, groups, s);
            result[a] = collect(arms[a], s);
        }
        bool ok = compare(result[0], result[1]) && compare(result[1], result[2]) &&
                  contract(result[2], map, groups, shared, c.sh8);
        if (c.mode == 2) for (int k = 0; k < TOPK; ++k) ok &= result[2].selected[k] == k;
        printf("seed=%u mode=%d sparse=%d sh8=%d jobs=%d %s\n",
               c.seed, c.mode, c.sparse, c.sh8, result[2].count[0], ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }
    if (sanity) { release(s); return 0; }
    // Restore an ordinary full-map case before profiling or timing.
    std::vector<int> map(kGmapBytes / sizeof(int), -1);
    for (int i = 0; i < (NE + 1) * NGRP; ++i) map[i] = i;
    for (int g = 0; g < NGRP; ++g) {
        uintptr_t p = uintptr_t(shared) + (size_t)g * SH8_BYTES;
        memcpy(map.data() + kSh8Off + 2 * g, &p, sizeof(p));
    }
    CUDA_CHECK(cudaMemcpyAsync(dmap, map.data(), kGmapBytes, cudaMemcpyHostToDevice, s));
    initialize<<<128, 256, 0, s>>>(q, scales, x, packed, 17, 0);
    CUDA_CHECK(cudaGetLastError());
    for (int a : {0, 1, 2}) {
        reset(arms[a], s);
        for (int i = 0; i < 20; ++i) launch(a, arms[a], q, scales, x, packed, part, dmap, groups, s, false);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (profile >= 0) {
        CUDA_CHECK(cudaProfilerStart());
        launch(profile, arms[profile], q, scales, x, packed, part, dmap, groups, s, false);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaProfilerStop());
        release(s);
        return 0;
    }
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    for (int a : {0, 1, 2}) {
        CUDA_CHECK(cudaEventRecord(start, s));
        for (int i = 0; i < iters; ++i) launch(a, arms[a], q, scales, x, packed, part, dmap, groups, s, false);
        CUDA_CHECK(cudaEventRecord(stop, s)); CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        printf("%s us/route=%.3f (%d iterations, warm cache)\n", a == 0 ? "stock" : a == 1 ? "merged" : "packed", ms * 1000.f / iters, iters);
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop)); release(s);
    return 0;
}
