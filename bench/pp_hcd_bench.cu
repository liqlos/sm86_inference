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

#include "../kernels/prefill/pp_hcd_warp.cuh"
#include "../kernels/prefill/pp_hcd_v2.cuh"

template<bool UPD>
static void launch(int mode, const uint4* q, const bf16* s, float* r, const float* y,
                   const float* inj, float* u, int m, float* ss) {
    dim3 grid(HC * 2, (m + 31) / 32);
    constexpr int threads = 32 * (HCD_ROWS / 16);
    if (mode == 0) k_hcd_pf1<UPD><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 1) sm86_hcd_warp<UPD, 1><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 2) sm86_hcd_warp<UPD, 2><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 3) sm86_hcd_warp<UPD, 2, 1><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 4) sm86_hcd_warp<UPD, 2, 2><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 5) sm86_hcd_warp<UPD, 2, 3><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 6) sm86_hcd_warp<UPD, 2, 4><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 7) sm86_hcd_warp<UPD, 2, 5><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 8) sm86_hcd_warp<UPD, 2, 6><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 9) sm86_hcd_warp<UPD, 2, 7><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 10) sm86_hcd_warp<UPD, 2, 8><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 11) sm86_hcd_warp<UPD, 2, 16><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 12) sm86_hcd_warp<UPD, 2, 24><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 13) sm86_hcd_warp<UPD, 2, 32><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 14) sm86_hcd_warp<UPD, 2, 40><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 15) sm86_hcd_warp<UPD, 2, 48><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 16) sm86_hcd_warp<UPD, 2, 56><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 17) sm86_hcd_warp<UPD, 2, 64><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 18) sm86_hcd_warp<UPD, 2, 72><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 19) sm86_hcd_warp<UPD, 2, 80><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 20) sm86_hcd_warp<UPD, 2, 88><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 21) sm86_hcd_warp<UPD, 2, 96><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 22) sm86_hcd_warp<UPD, 2, 104><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 23) sm86_hcd_warp<UPD, 2, 112><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 26) sm86_hcd_v2<UPD,1><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 25) sm86_hcd_v2<UPD><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    else if (mode == 24) sm86_hcd_warp<UPD, 2, 120><<<grid, threads>>>(q, s, r, y, inj, u, m, ss);
    check(cudaGetLastError());
}

int main(int argc, char** argv) {
    int m = argc > 1 ? atoi(argv[1]) : 2048;
    int selected = argc > 2 ? atoi(argv[2]) : -1;
    int upd = argc > 3 ? atoi(argv[3]) : 1;
    bool profile = getenv("PROFILE") && atoi(getenv("PROFILE"));
    if (m < 1 || m > 65536 || selected < -1 || selected > 26 || upd < 0 || upd > 1 || (profile && selected < 0)) return 2;
    size_t nr = (size_t)m * RW, ny = (size_t)m * H, ni = (size_t)m * HC;
    size_t nu = (size_t)m * HC * HCD_ROWS;
    auto q = alloc<uint4>((size_t)(HCD_ROWS / 16) * (RW / 32) * 32);
    auto s = alloc<bf16>((size_t)(HCD_ROWS / 16) * (RW / 128) * 16);
    auto base = alloc<float>(nr);
    auto r0 = alloc<float>(nr);
    auto r1 = alloc<float>(nr);
    auto y = alloc<float>(ny);
    auto inj = alloc<float>(ni);
    auto u0 = alloc<float>(nu);
    auto u1 = alloc<float>(nu);
    auto ss0 = alloc<float>(ni);
    auto ss1 = alloc<float>(ni);
    auto err = alloc<unsigned long long>(1);
    init(q, (size_t)(HCD_ROWS / 16) * (RW / 32) * 32 * sizeof(uint4), 13, 0);
    init(s, (size_t)(HCD_ROWS / 16) * (RW / 128) * 16 * sizeof(bf16), 29, 2);
    init(base, nr * 4, 41, 3);
    init(y, ny * 4, 43, 3);
    init(inj, ni * 4, 47, 3);
    auto reset = [&](float* r, float* u, float* ss) {
        check(cudaMemcpyAsync(r, base, nr * 4, cudaMemcpyDeviceToDevice));
        check(cudaMemsetAsync(u, 0, nu * 4));
        check(cudaMemsetAsync(ss, 0, ni * 4));
    };
    auto run = [&](int mode, float* r, float* u, float* ss) {
        if (upd) launch<true>(mode, q, s, r, y, inj, u, m, ss);
        else launch<false>(mode, q, s, r, nullptr, nullptr, u, m, ss);
    };
    reset(r0, u0, ss0);
    run(0, r0, u0, ss0);
    check(cudaDeviceSynchronize());
    std::vector<int> modes;
    if (selected < 0) {
        for (int i = 0; i <= 26; ++i) modes.push_back(i);
    }
    else modes = {selected};
    for (int mode : modes) {
        reset(r1, u1, ss1);
        run(mode, r1, u1, ss1);
        check(cudaMemset(err, 0, sizeof(*err)));
        compare<<<256, 256>>>((const uint32_t*)r0, (const uint32_t*)r1, nr, err);
        compare<<<256, 256>>>((const uint32_t*)u0, (const uint32_t*)u1, nu, err);
        compare<<<256, 256>>>((const uint32_t*)ss0, (const uint32_t*)ss1, ni, err);
        unsigned long long n;
        check(cudaMemcpy(&n, err, sizeof(n), cudaMemcpyDeviceToHost));
        printf("parity m=%d upd=%d mode=%d mismatched_words=%llu\n", m, upd, mode, n);
        if (n) return 1;
    }
    if (profile) {
        for (int i = 0; i < 10; ++i) {
            reset(r1, u1, ss1);
            run(selected, r1, u1, ss1);
        }
        reset(r1, u1, ss1);
        check(cudaDeviceSynchronize());
        check(cudaProfilerStart());
        run(selected, r1, u1, ss1);
        check(cudaDeviceSynchronize());
        check(cudaProfilerStop());
        printf("profile m=%d upd=%d mode=%d\n", m, upd, selected);
        return 0;
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::mt19937 rng(1234);
    std::vector<std::vector<float>> times(modes.size());
    for (int rep = 0; rep < 21; ++rep) {
        std::shuffle(modes.begin(), modes.end(), rng);
        for (int mode : modes) {
            reset(r1, u1, ss1);
            run(mode, r1, u1, ss1);
            float total = 0.f;
            for (int i = 0; i < 10; ++i) {
                reset(r1, u1, ss1);
                check(cudaEventRecord(start));
                run(mode, r1, u1, ss1);
                check(cudaEventRecord(stop));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                total += ms * 1000.f;
            }
            int idx = selected < 0 ? mode : 0;
            times[idx].push_back(total / 10);
        }
    }
    for (int mode : modes) {
        auto v = times[selected < 0 ? mode : 0];
        std::sort(v.begin(), v.end());
        printf("timing m=%d upd=%d mode=%d n=%zu us_q25=%.3f us_median=%.3f us_q75=%.3f\n",
               m, upd, mode, v.size(), v[5], v[10], v[15]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(q)); check(cudaFree(s)); check(cudaFree(base)); check(cudaFree(r0)); check(cudaFree(r1));
    check(cudaFree(y)); check(cudaFree(inj)); check(cudaFree(u0)); check(cudaFree(u1));
    check(cudaFree(ss0)); check(cudaFree(ss1)); check(cudaFree(err));
}
