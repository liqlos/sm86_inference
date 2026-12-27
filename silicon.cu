#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define OK(expr) do { cudaError_t rc = (expr); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(rc)); std::exit(2); } } while (0)

struct Stamp {
    unsigned long long cycles, ns;
    unsigned sm, value;
};

__device__ __forceinline__ unsigned smid() {
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

template<bool Cg>
__global__ void chase(const unsigned* __restrict__ p, unsigned first, int repeats, Stamp* stamp, int block = 0) {
    if (blockIdx.x != block) return;
    unsigned k = first;
    const unsigned s = smid();
    const unsigned long long t0 = now(), c0 = clock64();
#pragma unroll 1
    for (int i = 0; i < repeats; ++i) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if constexpr (Cg) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(k) : "l"(p + k) : "memory");
            else asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(k) : "l"(p + k) : "memory");
        }
    }
    __syncwarp();
    const unsigned long long c1 = clock64(), t1 = now();
    if (threadIdx.x == 0 && stamp) *stamp = {c1 - c0, t1 - t0, s, k};
}

template<int Op, int Streams>
__global__ void chain(Stamp* stamp, unsigned seed) {
    const unsigned lane = threadIdx.x;
    unsigned a[Streams][4];
#pragma unroll
    for (int j = 0; j < Streams; ++j)
#pragma unroll
        for (int f = 0; f < 4; ++f) a[j][f] = Op == 4 ? seed ^ (lane * 13 + j) : seed;
    const unsigned x = seed ^ lane;
    const unsigned s = smid();
    const unsigned long long t0 = now(), c0 = clock64();
#pragma unroll 1
    for (int i = 0; i < 512; ++i) {
#pragma unroll
        for (int r = 0; r < 16 / Streams; ++r) {
#pragma unroll
            for (int j = 0; j < Streams; ++j) {
                unsigned* b = a[j];
                if constexpr (Op == 0)
                    asm volatile("prmt.b32 %0,%0,%1,0x4140;" : "+r"(b[0]) : "r"(x));
                if constexpr (Op == 1)
                    asm volatile("fma.rn.ftz.f32 %0,%0,%1,%1;" : "+r"(b[0]) : "r"(x));
                if constexpr (Op == 2)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%2,%2,%2},{%2,%2},{%0,%1};"
                                 : "+r"(b[0]), "+r"(b[1]) : "r"(x));
                if constexpr (Op == 3)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
                                 : "+r"(b[0]), "+r"(b[1]), "+r"(b[2]), "+r"(b[3]) : "r"(x));
                if constexpr (Op == 4)
                    asm volatile("shfl.sync.idx.b32 %0,%0,%1,31,0xffffffff;" : "+r"(b[0]) : "r"((lane * 5 + (seed >> 13)) & 31));
            }
        }
    }
    __syncwarp();
    const unsigned long long c1 = clock64(), t1 = now();
    unsigned d = 0;
#pragma unroll
    for (int j = 0; j < Streams; ++j) d ^= a[j][0];
    if (lane == 0) *stamp = {c1 - c0, t1 - t0, s, d};
}

constexpr int groups = 256;
constexpr int max_pitch = 512 * 1024;
constexpr int bytes = groups * max_pitch;

template<int Hint, int Swizzle>
__global__ void read_down(const uint4* __restrict__ data, int stride, int n, const int* __restrict__ jobs,
                          unsigned* __restrict__ dst) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int begin = warp * n / 8, end = (warp + 1) * n / 8;
    const int job = begin + lane < end ? jobs[begin + lane] : 0;
    unsigned acc = 0;
#pragma unroll 2
    for (int j = begin; j < end; ++j) {
        const int ix = __shfl_sync(0xffffffffu, job, j - begin);
        const int row = (blockIdx.x * (Swizzle ? 37 : 1)) & 127;
        const uint4* p = data + ix * stride + 16896 + row * 64 + lane;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint4 a;
            if constexpr (Hint == 0) asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p + k * 32));
            if constexpr (Hint == 1) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p + k * 32));
            if constexpr (Hint == 2) asm volatile("ld.global.cg.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p + k * 32));
            acc ^= (a.x ^ a.y) ^ (a.z ^ a.w);
        }
    }
    dst[blockIdx.x * 256 + threadIdx.x] = acc;
}

int main() {
    cudaDeviceProp prop{};
    OK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 6) return 3;
    std::printf("DEVICE,%s,%d,%d\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize);
    unsigned* data;
    unsigned* out;
    int* jobs;
    Stamp* stamp;
    OK(cudaMalloc(&data, bytes));
    OK(cudaMalloc(&out, 128 * 256 * sizeof(unsigned)));
    OK(cudaMalloc(&jobs, sizeof(int) * groups));
    OK(cudaMalloc(&stamp, sizeof(Stamp)));
    std::mt19937 rng(3090);
    std::array<int, groups> ids;
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    OK(cudaMemcpy(jobs, ids.data(), sizeof(ids), cudaMemcpyHostToDevice));
    std::vector<unsigned> values(bytes / 4);
    for (auto& v : values) v = rng();
    OK(cudaMemcpy(data, values.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b));
    for (int i = 0; i < 320; ++i) read_down<1,0><<<128,256>>>(reinterpret_cast<uint4*>(data), 405504 / 16, 160, jobs, out);
    OK(cudaDeviceSynchronize());
    if (std::getenv("SM_CHASE")) {
        size_t persisting = 0;
        OK(cudaDeviceGetLimit(&persisting, cudaLimitPersistingL2CacheSize));
        std::printf("PERSIST,%zu,%d\n", persisting, prop.persistingL2CacheMaxSize);
        const int blocks = prop.multiProcessorCount;
        std::vector<int> blocks_to_test;
        for (int i = 0; i < blocks; i += 7) blocks_to_test.push_back(i);
        std::vector<int> sizes = {1024, 2048, 3072, 4096, 5120, 6144, 8192};
        std::shuffle(sizes.begin(), sizes.end(), rng);
        for (int kb : sizes) {
            for (int pitch : {32,64,128,256}) {
                const int lines = kb * 1024 / pitch, stride = pitch / 4;
                std::vector<unsigned> sequence(lines);
                std::iota(sequence.begin(), sequence.end(), 0u);
                std::shuffle(sequence.begin(), sequence.end(), rng);
                for (int i = 0; i < lines; ++i) values[sequence[i] * stride] = sequence[(i + 1) % lines] * stride;
                const unsigned first = sequence[0] * stride;
                OK(cudaMemcpy(data, values.data(), kb * 1024, cudaMemcpyHostToDevice));
                std::shuffle(blocks_to_test.begin(), blocks_to_test.end(), rng);
                for (int block : blocks_to_test) {
                    for (int i = -1; i < 2; ++i) {
                        chase<true><<<blocks,32>>>(data, first, lines / 16, stamp, block);
                        Stamp h;
                        OK(cudaMemcpy(&h, stamp, sizeof(h), cudaMemcpyDeviceToHost));
                        if (h.value != first) return 4;
                        if (i >= 0) std::printf("SM,%d,%d,%u,%llu,%llu,%d\n", kb, pitch, h.sm, h.cycles, h.ns, lines);
                    }
                }
            }
        }
        return 0;
    }
    if (std::getenv("CHASE_ONLY")) {
        std::vector<int> offsets = {0, 64, 256, 512, 768, 1024, 1536, 2048, 3072, 3840, 8192, 32768};
        std::vector<int> sizes = {1024, 2048, 3072, 3584, 4096, 4608, 5120, 5632, 6144, 8192};
        std::shuffle(sizes.begin(), sizes.end(), rng);
        for (int kb : sizes) {
            const int lines = kb * 8;
            std::vector<unsigned> sequence(lines);
            std::iota(sequence.begin(), sequence.end(), 0u);
            std::shuffle(sequence.begin(), sequence.end(), rng);
            for (int i = 0; i < lines; ++i) values[sequence[i] * 32] = sequence[(i + 1) % lines] * 32;
            const unsigned first = sequence[0] * 32;
            std::shuffle(offsets.begin(), offsets.end(), rng);
            for (int off : offsets) {
                unsigned* ptr = data + off * 256;
                OK(cudaMemcpy(ptr, values.data(), kb * 1024, cudaMemcpyHostToDevice));
                for (int i = -2; i < 5; ++i) {
                    chase<true><<<1,32>>>(ptr, first, lines / 16, stamp);
                    Stamp h;
                    OK(cudaMemcpy(&h, stamp, sizeof(h), cudaMemcpyDeviceToHost));
                    if (h.value != first) return 4;
                    if (i >= 0) std::printf("OFFSET,%d,%d,%u,%llu,%llu,%d\n", kb, off, h.sm, h.cycles, h.ns, lines);
                }
            }
        }
        return 0;
    }
    const auto runs = [&]<int Op, int N>() {
        for (int i = 0; i < 9; ++i) {
            chain<Op,N><<<1,32>>>(stamp, 0x20002000u);
            Stamp h;
            OK(cudaMemcpy(&h, stamp, sizeof(h), cudaMemcpyDeviceToHost));
            if (i) std::printf("ALU,%d,%d,%u,%llu,%llu,8192\n", Op, N, h.sm, h.cycles, h.ns);
        }
    };
    const auto op = [&]<int Id>() {
        runs.template operator()<Id,1>(); runs.template operator()<Id,2>();
        runs.template operator()<Id,4>(); runs.template operator()<Id,8>();
    };
    op.template operator()<0>(); op.template operator()<1>(); op.template operator()<2>();
    op.template operator()<3>(); op.template operator()<4>();
    std::vector<int> order(6 * 5 * 3);
    std::iota(order.begin(), order.end(), 0);
    for (int r = -2; r < 13; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int key : order) {
            const int pitch = std::array<int,5>{405504,405632,409600,425984,524288}[key / 6 % 5];
            const int n = std::array<int,3>{32,152,224}[key / 30];
            const int mode = key % 6;
            auto run = [&]<int H, int S>() {
                for (int i = 0; i < 32; ++i)
                    read_down<H,S><<<128,256>>>(reinterpret_cast<uint4*>(data), pitch / 16, n, jobs, out);
            };
            OK(cudaEventRecord(a));
            switch (mode) {
                case 0: run.template operator()<0,0>(); break;
                case 1: run.template operator()<1,0>(); break;
                case 2: run.template operator()<2,0>(); break;
                case 3: run.template operator()<0,1>(); break;
                case 4: run.template operator()<1,1>(); break;
                case 5: run.template operator()<2,1>(); break;
            }
            OK(cudaEventRecord(b)); OK(cudaEventSynchronize(b));
            float ms;
            OK(cudaEventElapsedTime(&ms, a, b));
            if (r >= 0) std::printf("READ,%d,%d,%d,%d,%.5f,%.4f\n", n, pitch, mode, r, ms * 1000 / 32, n * 131072. * 32 / (1e6 * ms));
        }
    }
    for (int kb : {16,64,128,256,1024,2048,4096,6144,8192,16384,65536,131072}) {
        const int lines = kb * 8;
        std::vector<unsigned> sequence(lines);
        std::iota(sequence.begin(), sequence.end(), 0u);
        std::shuffle(sequence.begin(), sequence.end(), rng);
        for (int i = 0; i < lines; ++i) values[sequence[i] * 32] = sequence[(i + 1) % lines] * 32;
        OK(cudaMemcpy(data, values.data(), kb * 1024, cudaMemcpyHostToDevice));
        const unsigned first = sequence[0] * 32;
        for (int cg : {0,1}) {
            const int count = std::min(lines, 131072);
            for (int i = -2; i < 7; ++i) {
                if (cg) chase<true><<<1,32>>>(data, first, count / 16, stamp);
                else chase<false><<<1,32>>>(data, first, count / 16, stamp);
                Stamp h;
                OK(cudaMemcpy(&h, stamp, sizeof(h), cudaMemcpyDeviceToHost));
                if (h.value != sequence[count % lines] * 32) return 4;
                if (i >= 0) std::printf("CHASE,%d,%d,%u,%llu,%llu,%d\n", kb, cg, h.sm, h.cycles, h.ns, count);
            }
        }
    }
    OK(cudaDeviceSynchronize());
}
