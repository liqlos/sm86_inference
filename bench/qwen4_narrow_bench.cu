#include <algorithm>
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

void qe_fatal_cuda(int code, const char* file, int line) {
    fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
void qe_fatal_check() { std::abort(); }
void qe_wd_register(void (*)(const QeWdDev&)) {}

namespace flash {
namespace narrow {
using namespace ::flash;
#include "narrow/src/models/qfn/kernels/moe.cuh"
}
namespace smallgu {
using namespace ::flash;
#include "smallgu/src/models/qfn/kernels/moe.cuh"
}

constexpr int Layers = 4, Jobs = (TOPK + 1) * NGRP;
constexpr size_t ActBytes = (size_t)Jobs * MAXM * GRP * sizeof(__half);
constexpr size_t OutBytes = (size_t)H * sizeof(float);
static_assert(H == 2048 && GRP == 128 && NGRP == 4 && TOPK == 8 && Jobs == 36);

template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

static __global__ void init_weights(char* pool, int shared, unsigned seed) {
    const size_t bytes = shared ? SH8_BYTES : GRP_BYTES4;
    for (int group = blockIdx.x; group < (shared ? NGRP : TOPK * NGRP); group += gridDim.x) {
        char* p = pool + group * bytes;
        unsigned* words = reinterpret_cast<unsigned*>(p);
        for (int i = threadIdx.x; i < (int)(bytes / 4); i += blockDim.x) {
            unsigned v = (unsigned)i * 2654435761u + seed + group * 11939u;
            v ^= v >> 16; v *= 0x85ebca6bu; v ^= v >> 13; v *= 0xc2b2ae35u; v ^= v >> 16;
            words[i] = v;
        }
        __syncthreads();
        if (shared) {
            auto* gs = reinterpret_cast<bf16*>(p + SH8_GQ);
            auto* ds = reinterpret_cast<bf16*>(p + SH8_GQ + SH8_GS + SH8_DQ);
            for (int i = threadIdx.x; i < (int)(SH8_GS / 2); i += blockDim.x)
                gs[i] = __float2bfloat16(.00003f * (1 + (i * 31 + group * 17) % 71));
            for (int i = threadIdx.x; i < (int)(SH8_DS / 2); i += blockDim.x)
                ds[i] = __float2bfloat16(.00002f * (1 + (i * 37 + group * 13) % 67));
        } else {
            auto* gs = reinterpret_cast<__half*>(p + GG_Q);
            auto* ds = reinterpret_cast<__half*>(p + GG_Q + GG_S + GD_Q);
            for (int i = threadIdx.x; i < (int)(GG_S / 2); i += blockDim.x)
                gs[i] = __float2half_rn(.0007f * (1 + (i * 31 + group * 17) % 71));
            for (int i = threadIdx.x; i < (int)(GD_S / 2); i += blockDim.x)
                ds[i] = __float2half_rn(.0005f * (1 + (i * 37 + group * 13) % 67));
        }
        __syncthreads();
    }
}

struct Step {
    MoeJob* jobs = alloc<MoeJob>(Jobs);
    int* count = alloc<int>(1);
    float* weights = alloc<float>((size_t)Jobs * MAXM);
    __half* input = alloc<__half>(H);
    char* routed = alloc<char>((size_t)TOPK * NGRP * GRP_BYTES4);
    char* shared = alloc<char>((size_t)NGRP * SH8_BYTES);

    void init(unsigned seed) {
        init_weights<<<TOPK * NGRP, 256>>>(routed, 0, seed);
        init_weights<<<NGRP, 256>>>(shared, 1, seed + 1);
        std::vector<MoeJob> j(Jobs);
        std::vector<float> w((size_t)Jobs * MAXM);
        std::vector<__half> x(H);
        for (int i = 0; i < H; ++i)
            x[i] = __float2half_rn(((int)((i * 73u + seed * 19u) % 601) - 300) / 2000.f);
        for (int i = 0; i < Jobs; ++i) {
            const bool sh = i >= TOPK * NGRP;
            const int group = sh ? i - TOPK * NGRP : i;
            const char* p = sh ? shared + (size_t)group * SH8_BYTES : routed + (size_t)group * GRP_BYTES4;
            j[i].gq = reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) | (sh ? 1u : 0u));
            j[i].gs = reinterpret_cast<const __half*>(p + (sh ? SH8_GQ : GG_Q));
            j[i].dq = reinterpret_cast<const uint4*>(p + (sh ? SH8_GQ + SH8_GS : GG_Q + GG_S));
            j[i].ds = reinterpret_cast<const __half*>(p + (sh ? SH8_GQ + SH8_GS + SH8_DQ : GG_Q + GG_S + GD_Q));
            w[(size_t)i * MAXM] = sh ? .5f : (float)(group / NGRP + 1) / 36.f;
        }
        const int n = Jobs;
        CUDA_CHECK(cudaMemcpy(jobs, j.data(), j.size() * sizeof(MoeJob), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(weights, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(input, x.data(), x.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice));
    }
};

struct Result {
    __half* act = alloc<__half>(ActBytes / sizeof(__half));
    float* out = alloc<float>(H);
};

enum Arm { Stock, Narrow, SmallGu };

static void gate(Arm arm, const Step& s, Result& r) {
    if (arm == SmallGu) {
        smallgu::k_moe_gu<1, 5, true><<<(Jobs - NGRP + 3) / 4 * 64, 128>>>(s.jobs, s.count, s.weights, s.input, r.act, 1);
        smallgu::k_moe_gu_sh8_sm86<<<dim3(16, NGRP), 256>>>(s.jobs, s.count, s.weights, s.input, r.act, 1);
    } else {
        k_moe_gu<1, 5><<<dim3(2 * GRP / 16, Jobs), 128>>>(s.jobs, s.count, s.weights, s.input, r.act, 1);
    }
}

static void down(Arm arm, const Step& s, const __half* act, float* out) {
    if (arm == Narrow) narrow::k_moe_dn_kf_sm86<true><<<H / 16, 256>>>(s.jobs, s.count, act, out, 1);
    else k_moe_dn<1, false, false, 5><<<H / 16, 256>>>(s.jobs, s.count, act, out, 1);
}

static void run(Arm arm, const Step& s, Result& r) {
    gate(arm, s, r);
    down(arm, s, r.act, r.out);
}

static size_t differences(const void* a, const void* b, size_t bytes, size_t* live = nullptr) {
    std::vector<unsigned char> x(bytes), y(bytes);
    CUDA_CHECK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t bad = 0, nz = 0;
    for (size_t i = 0; i < bytes; ++i) { bad += x[i] != y[i]; nz += x[i] != 0; }
    if (live) *live += nz;
    return bad;
}

static int main_bench(int rounds, const char* profile) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major != 8 || prop.minor != 6) {
        fprintf(stderr, "This benchmark requires SM86.\n");
        return 2;
    }
    std::vector<Step> steps(Layers);
    for (int i = 0; i < Layers; ++i) steps[i].init(71 + i * 13);
    Result stock, candidate;
    size_t bad = 0, live = 0;
    for (const auto& s : steps) {
        CUDA_CHECK(cudaMemset(stock.act, 0, ActBytes));
        CUDA_CHECK(cudaMemset(candidate.act, 0, ActBytes));
        run(Stock, s, stock);
        run(SmallGu, s, candidate);
        bad += differences(stock.act, candidate.act, ActBytes, &live);
        bad += differences(stock.out, candidate.out, OutBytes);
        down(Narrow, s, stock.act, candidate.out);
        bad += differences(stock.out, candidate.out, OutBytes, &live);
    }
    CUDA_CHECK(cudaGetLastError());
    printf("checked_layers=%d different_bytes=%zu nonzero_reference_bytes=%zu\n", Layers, bad, live);
    if (bad || !live) return 1;
    for (int i = 0; i < 5; ++i)
        for (Arm arm : {Stock, Narrow, SmallGu})
            for (const auto& s : steps) run(arm, s, candidate);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (profile) {
        Arm arm;
        if (!strcmp(profile, "stock")) arm = Stock;
        else if (!strcmp(profile, "narrow")) arm = Narrow;
        else if (!strcmp(profile, "smallgu")) arm = SmallGu;
        else return 2;
        CUDA_CHECK(cudaProfilerStart());
        run(arm, steps[0], candidate);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
        return 0;
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> times[3];
    for (int i = 0; i < rounds; ++i) {
        for (Arm arm : {Stock, Narrow, SmallGu, SmallGu, Narrow, Stock}) {
            CUDA_CHECK(cudaEventRecord(begin));
            for (const auto& s : steps) run(arm, s, candidate);
            CUDA_CHECK(cudaEventRecord(end));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
            times[arm].push_back(ms * 1000.f / Layers);
        }
    }
    const char* names[] = {"stock", "narrow", "smallgu"};
    for (int arm = 0; arm < 3; ++arm) {
        auto& v = times[arm];
        std::sort(v.begin(), v.end());
        printf("%s median_gate_down_us=%.3f\n", names[arm], v[v.size() / 2]);
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "--profile"))
        return argc == 3 ? flash::main_bench(1, argv[2]) : 2;
    return flash::main_bench(argc > 1 ? std::max(1, atoi(argv[1])) : 25, nullptr);
}
