#include <cuda_runtime.h>
#ifdef PROBE_KERNEL
static __device__ __forceinline__ unsigned tick() {
    unsigned t;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(t) :: "memory");
    return t;
}

extern "C" __global__ void bank_timing(const float4* __restrict__ src, float* out, unsigned* cycles, int reps) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    float4 v[24];
    float r[32];
#pragma unroll
    for (int i = 0; i < 24; ++i) v[i] = src[i * 32 + tid % 32];
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] = reinterpret_cast<float*>(v + 3 * (i / 4) + 2)[i % 4];
    unsigned elapsed = 0;
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < reps; ++k) {
        unsigned a = tick();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float *q = reinterpret_cast<float*>(v + 3 * i);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                asm volatile("fma.rn.f32 %0,%1,%2,%0;" : "+f"(r[4*i+j]) : "f"(q[j]), "f"(q[j+4]));
        }
        unsigned b = tick();
        elapsed += b - a;
    }
    cycles[tid] = elapsed;
#pragma unroll
    for (int i = 0; i < 32; ++i) out[tid * 32 + i] = r[i];
}
#else
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(CUresult r, const char *call) {
    if (r == CUDA_SUCCESS) return;
    const char* s;
    cuGetErrorString(r, &s);
    fprintf(stderr, "%s failed with %s\n", call, s);
    exit(2);
}
#define C(x) check((x), #x)

int main(int argc, char **argv) {
    if (argc < 3 || atoi(argv[1]) < 1) return 2;
    CUdevice gpu;
    CUcontext ctx;
    C(cuInit(0));
    C(cuDeviceGet(&gpu, 0));
    C(cuDevicePrimaryCtxRetain(&ctx, gpu));
    C(cuCtxSetCurrent(ctx));
    int nsm, major, minor;
    C(cuDeviceGetAttribute(&nsm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, gpu));
    C(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu));
    C(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu));
    if (major != 8 || minor != 6 || nsm != 82) return 3;
    const int cap = 256 * nsm;
    std::vector<CUmodule> modules(argc - 2);
    std::vector<CUfunction> fn(argc - 2);
    std::vector<int> order;
    for (int i = 0; i < argc - 2; ++i) {
        C(cuModuleLoad(&modules[i], argv[i+2]));
        C(cuModuleGetFunction(&fn[i], modules[i], "bank_timing"));
        order.push_back(i);
    }
    int reps = 1024;
    std::mt19937 rng(311);
    std::uniform_real_distribution<float> u(-3.f, 3.f);
    std::vector<float> host(24 * 32 * 4), ref(32 * 32);
    for (float& x : host) x = u(rng);
    for (int t = 0; t < 32; ++t)
        for (int i = 0; i < 32; ++i) {
            float* p = host.data() + (i/4 * 3 * 32 + t) * 4 + i%4;
            float acc = p[256];
            for (int k = 0; k < reps; ++k) acc = std::fma(p[0], p[128], acc);
            ref[t * 32 + i] = acc;
        }
    CUdeviceptr src, out, clock;
    C(cuMemAlloc(&src, 4*host.size()*4));
    C(cuMemAlloc(&out, cap*32*4));
    C(cuMemAlloc(&clock, cap*4));
    for (int flip = 0; flip < 4; ++flip) {
        auto layout = host;
        for (int q = 0; q < 24; ++q) {
            if (!(flip & (1 << (q % 3)))) continue;
            for (int p = q * 128; p < (q + 1) * 128; p += 2) std::swap(layout[p], layout[p+1]);
        }
        C(cuMemcpyHtoD(src + flip * host.size()*4, layout.data(), layout.size()*4));
    }
    CUdeviceptr input;
    void *args[] = {&input, &out, &clock, &reps};
    for (int threads : {32, 128, 256}) {
        int blocks = nsm;
        int n = threads * blocks;
        std::vector<unsigned> count(n);
        std::vector<float> result(n * 32);
        for (int rep = -1; rep < atoi(argv[1]); ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                auto file = strrchr(argv[i+2], '/');
                file = file ? file+1 : argv[i+2];
                int flip, run;
                if (sscanf(file, "bank-%d-%d.cubin", &flip, &run) != 2 || flip < 0 || flip > 3) return 2;
                input = src + flip * host.size()*4;
                C(cuMemsetD32(out, 0, n * 32));
                C(cuLaunchKernel(fn[i], blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr));
                C(cuMemcpyDtoH(result.data(), out, n * 32 * 4));
                for (int w = 0; w < n/32; ++w) {
                    if (memcmp(ref.data(), result.data() + 1024 * w, 4096)) {
                        fprintf(stderr, "mismatch variant=%d warp=%d\n", i, w);
                        return 4;
                    }
                }
                C(cuMemcpyDtoH(count.data(), clock, n * 4));
                std::sort(count.begin(), count.end());
                if (rep >= 0) printf("BANK,%d,%d,%d,%d,%u,%u,%u,%d\n", threads, flip, run, rep,
                                     count[n/4], count[n/2], count[3*n/4], reps);
            }
        }
    }
}
#endif
