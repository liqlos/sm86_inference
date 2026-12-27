#ifdef SM86_ONE_W8
#include "../kernels/moe/w8.cu"
#else
#include "kernels/gemv.cuh"
#endif
#include <cuda_profiler_api.h>
#include <array>
#include <cstdio>
#include <random>
#include <vector>

namespace flash {
void sm86_w8(int, const W8&, const bf16*, int, float*, int, int, cudaStream_t);
}

static constexpr int rows = 8, layers = 16, repeats = 12, rounds = 9;

__global__ void fill_data(uint4* q, bf16* scales, bf16* x, int nk, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a = i * 174721127u + 17u;
    a = (a ^ (a >> 13)) * 2654435761u;
    if (i < nk / 16) q[i] = make_uint4(a, ~a, a * 21379u, a ^ (a << 8));
    if (i < nk / 128) scales[i] = __float2bfloat16((float)(1 + (a % 255)) / 8192.f);
    if (i < nx) x[i] = __float2bfloat16((float)(int(a % 4096) - 2048) * (i % 7 == 0 ? 1.e-9f : .0021f));
}

static void bench(int n, int k, int m, cudaStream_t stream) {
    const int nk = n * k, nx = k * m, ny = n * m;
    uint4* q;
    bf16 *scales, *x;
    float *out, *ref;
    CUDA_CHECK(cudaMalloc(&q, layers * nk));
    CUDA_CHECK(cudaMalloc(&scales, layers * nk / 128 * 2));
    CUDA_CHECK(cudaMalloc(&x, layers * nx * 2));
    CUDA_CHECK(cudaMalloc(&out, layers * ny * 4));
    CUDA_CHECK(cudaMalloc(&ref, layers * ny * 4));
    fill_data<<<layers * nk / (16 * 256), 256, 0, stream>>>(q, scales, x, layers * nk, layers * nx);
    const int arms = 8;
#ifdef SM86_ONE_W8
    const bool split = true;
    const int modes[arms] = {0, n == 2048 ? 13 : 3, 101,102,103,104,105,106};
#else
    const bool split = getenv("SPLIT_W8") && n == 2048;
    const int old[arms] = {0, 1, 2, 3, 4, 9, 10, 11};
    const int newer[arms] = {0, 3, 12, 13, 14, 15, 16, 17};
    const int* modes = getenv("W8_TAIL") ? newer : old;
#endif
    std::array<cudaGraphExec_t, arms> graphs;
    std::array<int, arms> order;
    std::vector<unsigned> gold(layers * ny), actual(layers * ny);
    for (int arm = 0; arm < arms; ++arm) {
        order[arm] = arm;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < layers; ++i) {
            const W8 w{q + i * nk / 16, scales + i * nk / 128, n, k};
            if (arm) flash::sm86_w8(split ? modes[arm] : arm, w, x + i * nx, k, out + i * ny, n, m, stream);
            else gemv_w8(w, x + i * nx, k, ref + i * ny, n, m, stream);
        }
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graphs[arm], g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaMemsetAsync(out, 255, layers * ny * 4, stream));
        CUDA_CHECK(cudaGraphLaunch(graphs[arm], stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!arm) CUDA_CHECK(cudaMemcpy(gold.data(), ref, layers * ny * 4, cudaMemcpyDeviceToHost));
        else {
            CUDA_CHECK(cudaMemcpy(actual.data(), out, layers * ny * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < layers * ny; ++i)
                CHECK(gold[i] == actual[i] && (actual[i] & 0x7fffffff) < 0x7f800000, "arm %d idx %d %08x vs %08x", arm, i, gold[i], actual[i]);
        }
    }
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 rng(3090);
    std::array<std::array<float, rounds>, arms> times;
    if (getenv("MEASURE_W8")) {
        for (int i = 0; i < 32; ++i) CUDA_CHECK(cudaGraphLaunch(graphs[0], stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaProfilerStart());
#ifdef SM86_ONE_W8
        for (int a : {1, 2, 3, 4}) CUDA_CHECK(cudaGraphLaunch(graphs[a], stream));
#else
        for (int a : {0, 3}) CUDA_CHECK(cudaGraphLaunch(graphs[a], stream));
#endif
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaProfilerStop());
        return;
    }
    for (int rep = -2; rep < rounds; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int arm : order) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            for (int j = 0; j < repeats; ++j) CUDA_CHECK(cudaGraphLaunch(graphs[arm], stream));
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (rep >= 0) times[arm][rep] = ms * 1000.f / (repeats * layers);
        }
    }
    for (int a = 0; a < arms; ++a) {
        auto& v = times[a];
        std::sort(v.begin(), v.end());
        printf("W8,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f\n", n, k, m, split ? modes[a] : a, layers * ny, v[2], v[4], v[6]);
        CUDA_CHECK(cudaGraphExecDestroy(graphs[a]));
    }
    CUDA_CHECK(cudaFree(q));
    CUDA_CHECK(cudaFree(scales));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(ref));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main() {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#ifdef SM86_ONE_W8
    bench(12288,2048,1,stream);
    bench(9216,2048,1,stream);
    bench(2048,4096,1,stream);
#else
    if (getenv("MEASURE_W8")) {
        bench(12288, 2048, 6, stream);
        return 0;
    }
    puts("W8,N,K,m,arm,words,p25_us,median_us,p75_us");
    for (int m : {1, 4, 6, rows}) {
        if (!getenv("SPLIT_W8")) {
            bench(12288, 2048, m, stream);
            bench(9216, 2048, m, stream);
        }
        bench(2048, 4096, m, stream);
    }
#endif
    CUDA_CHECK(cudaStreamDestroy(stream));
}
