#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

static long faults() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return r.ru_minflt;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    constexpr size_t unit = 64u << 20, length = 16 * unit;
    unsigned char* device = nullptr;
    check(cudaMalloc(&device, unit));
    check(cudaMemset(device, 177, unit));
    check(cudaDeviceSynchronize());
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    for (int round = 0; round < 3; ++round) {
        const int modes = std::getenv("WITH_POPULATE") ? 14 : 6;
        for (int step = 0; step < modes; ++step) {
            const int mode = (step + (modes == 6 ? 2 : 5) * round) % modes;
            if ((mode == 1 || mode == 4) && !std::getenv("WITH_THP")) continue;
            auto* x = static_cast<unsigned char*>(mmap(nullptr, length, PROT_READ | PROT_WRITE,
                                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            if (x == MAP_FAILED) return 2;
            auto transfer = [&] {
                for (size_t off = 0; off < length; off += unit)
                    check(cudaMemcpyAsync(x + off, device, unit, cudaMemcpyDefault));
                check(cudaDeviceSynchronize());
            };
            const long f = faults();
            const auto start = Clock::now();
            if ((mode == 1 || mode == 4) && madvise(x, length, MADV_HUGEPAGE)) return 3;
            if (mode >= 2 && mode <= 4) {
                const int n = mode == 2 ? 1 : 6;
                auto touch = [&](int i) {
                    for (size_t a = i * unit; a < length; a += n * unit)
                        for (size_t j = 0; j < unit; j += 4096) x[a + j] = 0;
                };
                std::vector<std::thread> workers;
                for (int i = 1; i < n; ++i) workers.emplace_back(touch, i);
                touch(0);
                for (auto& w : workers) w.join();
            }
            if (mode == 5) check(cudaHostRegister(x, length, cudaHostRegisterPortable));
            std::vector<std::thread> workers;
            std::atomic<bool> prepared[length / unit]{};
            const bool overlap = mode >= 10;
            if (mode >= 6) {
                const int n = mode == 6 ? 1 : mode == 7 || mode == 10 || mode == 12 ? 4 : mode == 9 ? 8 : 6;
                for (int k = 0; k < n; ++k) workers.emplace_back([&,k,n] {
                    for (size_t b = k; b < length / unit; b += n) {
                        unsigned char* p = x + b * unit;
                        if (mode < 12) {
                            if (madvise(p, unit, MADV_POPULATE_WRITE)) {
                                perror("MADV_POPULATE_WRITE");
                                std::exit(6);
                            }
                        } else {
                            for (size_t j = 0; j < unit; j += 4096) p[j] = 0;
                        }
                        prepared[b].store(true, std::memory_order_release);
                        prepared[b].notify_one();
                    }
                });
                if (!overlap) for (auto& w : workers) w.join();
            }
            const auto ready = Clock::now();
            if (overlap) {
                for (size_t b = 0; b < length / unit; ++b) {
                    prepared[b].wait(false, std::memory_order_acquire);
                    check(cudaMemcpyAsync(x + b * unit, device, unit, cudaMemcpyDefault));
                }
                check(cudaDeviceSynchronize());
                for (auto& w : workers) w.join();
            } else transfer();
            const auto first = Clock::now();
            const long nf = faults() - f;
            transfer();
            const auto warm = Clock::now();
            if (mode == 5) check(cudaHostUnregister(x));
            const auto finish = Clock::now();
            for (size_t a = 0; a < length; a += 4096) if (x[a] != 177 || x[a + 4095] != 177) return 4;
            std::printf("ARCH,%d,%d,%ld,%.3f,%.3f,%.3f,%.3f,%.3f\n", round, mode, nf,
                        Ms(ready-start).count(), Ms(first-ready).count(), Ms(first-start).count(),
                        Ms(warm-first).count(), Ms(finish-warm).count());
            if (munmap(x, length)) return 5;
        }
    }
    check(cudaFree(device));
}
