#include <cstdint>
struct Timing {
    uint32_t sm, physical, wall0, wall1, start, half, end;
};

#ifdef PROBE_KERNEL
#include <cuda_runtime.h>
static __device__ __forceinline__ unsigned timestamp() {
    unsigned x;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(x) :: "memory");
    return x;
}
static __device__ __forceinline__ unsigned wall() {
    unsigned x;
    asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(x) :: "memory");
    return x;
}
static __device__ __forceinline__ void run8(unsigned (&a)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        asm volatile("mad.lo.u32 %0, %0, 1664525, %1;" : "+r"(a[i]) : "r"(a[(i + 4) % 8]));
}

extern "C" __global__ void warp_timing(Timing *times, unsigned *check, int mode, int rounds) {
    unsigned sm, physical;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(physical));
    unsigned tid = threadIdx.x;
    unsigned warp = tid >> 5;
    unsigned i = blockIdx.x * blockDim.x + tid;
    unsigned a[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = (i + 13 * k) * 0x31415927u;
    __syncthreads();
    if (!mode && warp != 0 && warp != 4) return;
    unsigned wall0 = wall();
    unsigned start = timestamp();
    if (!warp) {
        run8(a);
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
            asm volatile("mad.lo.u32 %0, %0, 22695477, %1;" : "+r"(a[k]) : "r"(a[(k + 4) % 8]));
    }
#pragma unroll 1
    for (int j = 0; j < rounds; ++j) {
#pragma unroll
        for (int k = 0; k < 8; ++k) run8(a);
    }
    unsigned half = timestamp();
#pragma unroll
    for (int k = 0; k < 8; ++k) run8(a);
    unsigned end = timestamp();
    unsigned wall1 = wall();
#pragma unroll
    for (int k = 0; k < 8; ++k) check[8 * i + k] = a[k];
    if (!(tid & 31)) times[i >> 5] = {sm, physical, wall0, wall1, start, half, end};
}
#else
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void test(CUresult r, const char* call) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    fprintf(stderr, "%s: %s\n", call, s);
    exit(2);
}
#define C(x) test((x), #x)

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int repeat = atoi(argv[1]);
    C(cuInit(0));
    CUdevice gpu;
    C(cuDeviceGet(&gpu, 0));
    CUcontext ctx;
    C(cuDevicePrimaryCtxRetain(&ctx, gpu));
    C(cuCtxSetCurrent(ctx));
    int nsm, arch;
    C(cuDeviceGetAttribute(&nsm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, gpu));
    C(cuDeviceGetAttribute(&arch, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu));
    if (arch != 6 || nsm != 82 || repeat < 1) return 3;
    std::vector<CUmodule> modules(argc - 2);
    std::vector<CUfunction> fn(modules.size());
    std::vector<int> order;
    for (int i = 0; i < int(modules.size()); ++i) {
        C(cuModuleLoad(&modules[i], argv[i+2]));
        C(cuModuleGetFunction(&fn[i], modules[i], "warp_timing"));
        order.push_back(i);
    }
    CUdeviceptr times, check;
    CUevent start, end;
    C(cuEventCreate(&start, 0));
    C(cuEventCreate(&end, 0));
    const int threads = 256, warps = threads / 32;
    int cap = nsm * 12 * threads;
    C(cuMemAlloc(&times, cap / 32 * sizeof(Timing)));
    C(cuMemAlloc(&check, cap * 8 * 4));
    std::mt19937 rng(41);
    for (int mode : {0,1,2,3}) {
        int blocks = mode == 0 || mode == 1 ? nsm : (mode == 2 ? nsm * 6 : nsm * 12);
        int shared = mode == 3 ? 32768 : 0;
        int rounds = mode ? 80 : 12;
        int count = blocks * threads;
        std::vector<Timing> t(count / 32);
        std::vector<unsigned> out(count * 8), ref(count * 8);
        for (int i = 0; i < count; ++i) {
            int warp = i % threads / 32;
            if (!mode && warp != 0 && warp != 4) continue;
            unsigned* a = &ref[i*8];
            for (int k = 0; k < 8; ++k) a[k] = (i + 13 * k) * 0x31415927u;
            for (int j = 0; j < 1 + 8 * (rounds + 1); ++j)
                for (int k = 0; k < 8; ++k) a[k] = a[k] * (j == 0 && warp ? 22695477u : 1664525u) + a[(k+4)%8];
        }
        void* args[] = {&times, &check, &mode, &rounds};
        for (int step = -2; step < repeat; ++step) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                C(cuMemsetD32Async(check, 0, out.size(), 0));
                C(cuEventRecord(start, 0));
                C(cuLaunchKernel(fn[i], blocks,1,1, threads,1,1, shared, nullptr, args, nullptr));
                C(cuEventRecord(end, 0));
                C(cuEventSynchronize(end));
                float ms;
                C(cuEventElapsedTime(&ms, start, end));
                C(cuMemcpyDtoH(out.data(), check, out.size()*4));
                if (ref != out) { fprintf(stderr,"arithmetic mismatch mode=%d index=%d\n",mode,i); return 4; }
                if (step < 0) continue;
                C(cuMemcpyDtoH(t.data(), times, t.size()*sizeof(Timing)));
                std::vector<int> delta, len0, len4;
                for (int b = 0; b < blocks; ++b) {
                    auto& a = t[b*warps];
                    auto& z = t[b*warps+4];
                    if (a.sm != z.sm) return 5;
                    delta.push_back((int)(z.half - a.half));
                    len0.push_back((int)(a.half - a.start));
                    len4.push_back((int)(z.half - z.start));
                    if (step) continue;
                    for (int w = 0; w < warps; ++w) {
                        if (!mode && w != 0 && w != 4) continue;
                        auto& v = t[b*warps+w];
                        printf("CTA,%d,%d,%d,%d,%u,%u,%u,%u,%u,%u,%u\n",mode,i,b,w,
                               v.sm,v.physical,v.wall0,v.wall1,v.start,v.half,v.end);
                    }
                }
                auto median = [](auto& values) {
                    std::sort(values.begin(), values.end());
                    return values[values.size() / 2];
                };
                printf("WARP,%d,%d,%d,%d,%.3f,%d,%d,%d,%zu\n",mode,i,step,blocks,ms*1e3f,
                       median(len0),median(len4),median(delta),out.size());
            }
        }
    }
    for (auto m : modules) C(cuModuleUnload(m));
    C(cuMemFree(check));
    C(cuMemFree(times));
    C(cuDevicePrimaryCtxRelease(gpu));
}
#endif
