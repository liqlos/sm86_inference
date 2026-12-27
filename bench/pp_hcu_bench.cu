#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include "flash/flash_kernels.cuh"

using namespace flash;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        exit(1);
    }
}

template<class T> T* alloc(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

__global__ void fill32(uint32_t* p, size_t n, unsigned seed, int kind) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned u = mix((unsigned)i ^ seed);
        if (kind == 0) p[i] = u;
        else if (kind == 1) {
            unsigned a = 0x3000u + (u & 0x7ffu), b = 0x3000u + ((u >> 11) & 0x7ffu);
            p[i] = a | (b << 16);
        } else if (kind == 2) {
            unsigned a = 0x3e00u + (u & 0x1ffu), b = 0x3e00u + ((u >> 11) & 0x1ffu);
            p[i] = a | (b << 16);
        } else {
            float v = ((int)(u & 65535) - 32768) * (1.f / 32768.f);
            p[i] = __float_as_uint(v);
        }
    }
}

__global__ void compare(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* errors) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned local = 0;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) local += a[i] != b[i];
    if (local) atomicAdd(errors, (unsigned long long)local);
}

static void init(void* p, size_t bytes, unsigned seed, int kind) {
    fill32<<<256, 256>>>((uint32_t*)p, bytes / 4, seed, kind);
    check(cudaGetLastError());
}

struct Arm {
    int y, minb;
};

template<int B>
static void launch(int gy, const uint4* q, const __half* s, const __half* hh, const float* ri,
                   const float* r, const bf16* nw, bf16* x, __half* xh, int m) {
    constexpr int sm = hcu3_smem<2, 2>();
    k_hcu_pf3<2, 2, B, true><<<dim3(HCU_TILES / 8, gy), 256, sm>>>(q, s, hh, ri, r, nw, x, xh, m);
    check(cudaGetLastError());
}

int main(int argc, char** argv) {
    const int m = argc > 1 ? atoi(argv[1]) : 4096;
    const int gy = argc > 2 ? atoi(argv[2]) : 0;
    const int minb = argc > 3 ? atoi(argv[3]) : 2;
    const bool profile = getenv("PROFILE") && atoi(getenv("PROFILE"));
    if (m < 2 || m > 65536 || gy < 0 || gy > 2048 || minb < 1 || minb > 3 || (profile && !gy)) return 2;
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H);
    static_assert(hcu3_smem<2, 2>() <= 48 * 1024);
    auto q = alloc<uint4>((size_t)HCU_TILES * (HCU_KS / 2) * 32);
    auto s = alloc<__half>((size_t)HCU_TILES * HCU_G * 16);
    auto hh = alloc<__half>((size_t)m * LOWRANK);
    auto ri = alloc<float>((size_t)m * HC);
    auto r = alloc<float>((size_t)m * RW);
    auto nw = alloc<bf16>((size_t)HC * H);
    auto x0 = alloc<bf16>((size_t)m * H);
    auto h0 = alloc<__half>((size_t)m * H);
    auto x1 = alloc<bf16>((size_t)m * H);
    auto h1 = alloc<__half>((size_t)m * H);
    auto err = alloc<unsigned long long>(1);
    init(q, (size_t)HCU_TILES * (HCU_KS / 2) * 32 * sizeof(uint4), 13, 0);
    init(s, (size_t)HCU_TILES * HCU_G * 16 * sizeof(__half), 29, 1);
    init(hh, (size_t)m * LOWRANK * sizeof(__half), 31, 1);
    init(ri, (size_t)m * HC * sizeof(float), 37, 3);
    init(r, (size_t)m * RW * sizeof(float), 41, 3);
    init(nw, (size_t)HC * H * sizeof(bf16), 43, 2);
    auto run = [&](Arm a, bf16* x, __half* h) {
        if (a.minb == 1) launch<1>(a.y, q, s, hh, ri, r, nw, x, h, m);
        else if (a.minb == 2) launch<2>(a.y, q, s, hh, ri, r, nw, x, h, m);
        else launch<3>(a.y, q, s, hh, ri, r, nw, x, h, m);
    };
    Arm baseline{std::min(2, (m + 15) / 16), 2};
    run(baseline, x0, h0);
    check(cudaDeviceSynchronize());
    if (profile) {
        Arm a{gy, minb};
        for (int i = 0; i < 10; ++i) run(a, x1, h1);
        check(cudaDeviceSynchronize());
        check(cudaProfilerStart());
        run(a, x1, h1);
        check(cudaDeviceSynchronize());
        check(cudaProfilerStop());
        printf("profile m=%d y=%d minb=%d\n", m, gy, minb);
        return 0;
    }
    std::vector<Arm> arms;
    if (gy) arms.push_back({gy, minb});
    else {
        for (int y : {1, 2, 3, 4, 5, 6, 8, 10})
            for (int b : {1, 2, 3})
                if (y <= (m + 15) / 16) arms.push_back({y, b});
    }
    size_t bytes = (size_t)m * H * sizeof(bf16);
    for (auto a : arms) {
        check(cudaMemset(x1, 0xa5, bytes));
        check(cudaMemset(h1, 0xa5, bytes));
        run(a, x1, h1);
        check(cudaMemset(err, 0, sizeof(*err)));
        compare<<<256, 256>>>((const uint32_t*)x0, (const uint32_t*)x1, bytes / 4, err);
        compare<<<256, 256>>>((const uint32_t*)h0, (const uint32_t*)h1, bytes / 4, err);
        unsigned long long n;
        check(cudaMemcpy(&n, err, sizeof(n), cudaMemcpyDeviceToHost));
        printf("parity m=%d y=%d minb=%d mismatched_words=%llu\n", m, a.y, a.minb, n);
        if (n) return 1;
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::mt19937 rng(1234);
    std::vector<std::vector<float>> times(arms.size());
    std::vector<int> order(arms.size());
    std::iota(order.begin(), order.end(), 0);
    for (int rep = 0; rep < 17; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int i : order) {
            for (int w = 0; w < 3; ++w) run(arms[i], x1, h1);
            check(cudaEventRecord(start));
            for (int k = 0; k < 20; ++k) run(arms[i], x1, h1);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            times[i].push_back(ms * 1000.f / 20);
        }
    }
    for (size_t i = 0; i < arms.size(); ++i) {
        auto v = times[i];
        std::sort(v.begin(), v.end());
        printf("timing m=%d y=%d minb=%d n=%zu us_q25=%.3f us_median=%.3f us_q75=%.3f\n",
               m, arms[i].y, arms[i].minb, v.size(), v[4], v[8], v[12]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(q)); check(cudaFree(s)); check(cudaFree(hh)); check(cudaFree(ri));
    check(cudaFree(r)); check(cudaFree(nw)); check(cudaFree(x0)); check(cudaFree(h0));
    check(cudaFree(x1)); check(cudaFree(h1)); check(cudaFree(err));
}
