#include "../kernels/moe/down.cu"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace flash {

static constexpr int Layers = 12;
static constexpr int MaxJobs = (TOPK * 8 + 1) * NGRP;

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

static void bench_dn(int m, int nj, const std::vector<int>& variants) {
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const size_t jobs_count = nj * Layers, output = m * H * Layers;
    MoeJob* jobs;
    __half* act;
    uint4* weights;
    int* counts;
    float* out;
    CUDA_CHECK(cudaMalloc(&jobs, sizeof(MoeJob) * jobs_count));
    CUDA_CHECK(cudaMalloc(&act, jobs_count * MAXM * GRP * 2));
    CUDA_CHECK(cudaMalloc(&weights, (jobs_count + Layers * 4) * GD_Q + jobs_count * GD_S));
    CUDA_CHECK(cudaMalloc(&counts, Layers * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out, output * sizeof(float)));
    init_dn<<<jobs_count, 256, 0, st>>>(jobs, act, weights, counts, nj, m);
    if (std::getenv("DN_SINGLE")) {
        std::vector<unsigned> ref(m * H), actual(m * H);
        for (int mode : variants) {
            sm86_down(mode, jobs, counts, act, out, m, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(actual.data(), out, m * H * 4, cudaMemcpyDeviceToHost));
            if (mode == 2) ref = actual;
            CHECK(ref == actual, "DN_SINGLE %d", mode);
        }
        return;
    }
    int n = variants.size();
    std::vector<cudaGraphExec_t> graphs(n);
    std::vector<int> order(n);
    std::vector<unsigned> gold(output), actual(output);
    std::vector<std::vector<float>> results(n);
    for (int j = 0; j < n; ++j) {
        order[j] = j;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < Layers; ++l)
            sm86_down(variants[j], jobs + l * nj, counts + l, act + l * nj * MAXM * GRP, out + l * m * H, m, st);
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graphs[j], g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaMemsetAsync(out, 255, output * sizeof(float), st));
        CUDA_CHECK(cudaGraphLaunch(graphs[j], st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(actual.data(), out, output * sizeof(float), cudaMemcpyDeviceToHost));
        if (j == 0) gold = actual;
        for (size_t i = 0; i < output; ++i)
            CHECK(actual[i] == gold[i] && (actual[i] & 0x7fffffff) < 0x7f800000, "dn%d, word %zu: %08x vs %08x",
                  variants[j], i, actual[i], gold[i]);
    }
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::mt19937 gen(3090);
    if (getenv("DN_PROFILE")) {
        for (int j = 0; j < 32; ++j) CUDA_CHECK(cudaGraphLaunch(graphs[0], st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaProfilerStart());
        for (auto g : graphs) CUDA_CHECK(cudaGraphLaunch(g, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaProfilerStop());
    } else {
        constexpr int repeat = 18;
        for (int i = -3; i < 11; ++i) {
            std::shuffle(order.begin(), order.end(), gen);
            for (int j : order) {
                CUDA_CHECK(cudaEventRecord(a, st));
                for (int k = 0; k < repeat; ++k) CUDA_CHECK(cudaGraphLaunch(graphs[j], st));
                CUDA_CHECK(cudaEventRecord(b, st));
                CUDA_CHECK(cudaEventSynchronize(b));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
                if (i >= 0) results[j].push_back(ms * 1000.f / (repeat * Layers));
            }
        }
        for (int j = 0; j < n; ++j) {
            auto& v = results[j];
            std::sort(v.begin(), v.end());
            const int bytes = nj * (GD_Q + GD_S) + 4 * GD_Q;
            printf("DN,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.2f\n", m, nj, variants[j], output,
                   v[2], v[5], v[8], bytes / v[5] * .001);
        }
    }
    for (auto g : graphs) CUDA_CHECK(cudaGraphExecDestroy(g));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaFree(jobs));
    CUDA_CHECK(cudaFree(act));
    CUDA_CHECK(cudaFree(weights));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaStreamDestroy(st));
}

}

int main(int argc, char** argv) {
    std::vector<int> variants = {2};
    for (int i = 1; i < argc; ++i) variants.push_back(atoi(argv[i]));
    if (const char* n = getenv("DN_N")) {
        CHECK(atoi(n) >= 36 && atoi(n) <= flash::MaxJobs, "invalid job count");
        flash::bench_dn(atoi(n) == 36 ? 1 : 6, atoi(n), variants);
    } else {
        flash::bench_dn(1, 36, variants);
        flash::bench_dn(4, 116, variants);
        flash::bench_dn(6, 156, variants);
        flash::bench_dn(8, 204, variants);
    }
}
