#include "../kernels/state/gdn.cu"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace flash {
constexpr int layers = 12, batch = 8, lines = layers * batch;
constexpr int elems = 4096 * 128, delayed = 2 * MAXP * 32 * pitch;

__global__ void init_gdn(float* cv, float* qk, float* gb, __half* s, float* p, float** st, float** pend,
                         int* slot, int* counts, unsigned* steps) {
    const int i = blockIdx.x, t = threadIdx.x;
    if (t == 0) {
        slot[i] = (i % batch) * 5 % batch;
        counts[i] = 1;
        steps[i] = i;
        st[i] = reinterpret_cast<float*>(s + i * elems);
        pend[i] = p + i * delayed;
    }
    unsigned u = 32131 * (i * 892141u + t + 96u);
    auto rnd = [&] {
        u ^= u << 13; u ^= u >> 17; u ^= u << 5;
        return (int(u & 65535u) - 32768) * (1.f / 262144.f);
    };
    for (int j = t; j < 8192; j += 256) cv[i*8192 + j] = rnd();
    for (int j = t; j < 4096; j += 256) qk[i*4096 + j] = rnd();
    if (t < 64) gb[i*64 + t] = (t < 32 ? .85f : .55f) + rnd();
    for (int j = t; j < elems; j += 256) s[i*elems+j] = __float2half_rn(rnd());
    for (int j = t; j < delayed; j += 256) p[i*delayed+j] = (j % pitch == 257 ? .85f : 0.f) + rnd();
}

template<typename T> T* arrays(int size) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(T) * size));
    return p;
}

int gdn_experiment(int argc, char** argv) {
    auto* cv = arrays<float>(lines * 8192);
    auto* qk = arrays<float>(lines * 4096);
    auto* gb = arrays<float>(lines * 64);
    auto* a = arrays<__half>(lines * elems);
    auto* b = arrays<float>(lines * delayed);
    auto* st = arrays<float*>(lines);
    auto* pend = arrays<float*>(lines);
    auto* slot = arrays<int>(lines);
    auto* n = arrays<int>(lines);
    auto* steps = arrays<unsigned>(lines);
    auto* o = arrays<float>(lines * 4096);
    init_gdn<<<lines,256>>>(cv,qk,gb,a,b,st,pend,slot,n,steps);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t x,y;
    CUDA_CHECK(cudaEventCreate(&x));
    CUDA_CHECK(cudaEventCreate(&y));
    std::mt19937 gen(860);
    std::vector<int> modes;
    for (int i = 1; i < argc; ++i) modes.push_back(atoi(argv[i]));
    if (modes.empty()) for (int i = 12; i <= 23; ++i) modes.push_back(i);
    int sel = getenv("BATCH") ? atoi(getenv("BATCH")) : 0;
    for (int m : {1,6,8}) {
        if (sel && m != sel) continue;
        std::vector<cudaGraphExec_t> gs;
        for (int mode : modes) {
            auto run = [&](int i) {
                const int r = batch * i;
                sm86_gdn(mode,m,cv+8192*r,qk+4096*r,gb+r*64,st+r,pend+r,slot+r,n+r,steps+r,o+r*4096,stream);
            };
            if (getenv("PROFILE")) {
                CUDA_CHECK(cudaProfilerStart());
                run(0);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaProfilerStop());
            }
            cudaGraph_t g;
            cudaGraphExec_t ex;
            CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < layers; ++i) run(i);
            CUDA_CHECK(cudaStreamEndCapture(stream,&g));
            CUDA_CHECK(cudaGraphInstantiate(&ex,g,nullptr,nullptr,0));
            CUDA_CHECK(cudaGraphDestroy(g));
            gs.push_back(ex);
        }
        std::vector<int> order(modes.size());
        std::iota(order.begin(),order.end(),0);
        std::vector<std::vector<float>> times(modes.size());
        for (int trial = -3; trial < 13; ++trial) {
            std::shuffle(order.begin(),order.end(),gen);
            for (int k : order) {
                CUDA_CHECK(cudaEventRecord(x,stream));
                for (int j = 0; j < 8; ++j) CUDA_CHECK(cudaGraphLaunch(gs[k], stream));
                CUDA_CHECK(cudaEventRecord(y,stream));
                CUDA_CHECK(cudaEventSynchronize(y));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms,x,y));
                if (trial >= 0) times[k].push_back(ms * 1000.f / (8 * layers));
            }
        }
        for (int k : order) {
            auto& t = times[k];
            std::sort(t.begin(),t.end());
            printf("GDN,%d,%d,%.4f,%.4f,%.4f\n",m,modes[k],t[3],t[6],t[9]);
            CUDA_CHECK(cudaGraphExecDestroy(gs[k]));
        }
    }
    return 0;
}
}
int main(int argc, char** argv) { return flash::gdn_experiment(argc,argv); }
