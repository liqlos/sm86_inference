#include "flash/flash_kernels.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <vector>

namespace flash {
#include "../kernels/prefill/pp_score.cuh"
#include "../kernels/prefill/pp_score_frag.cuh"
#include "../kernels/prefill/pp_score_amp.cuh"
#define SM86_SCORE_SWEEP
#include "../kernels/prefill/pp_score_stream.cuh"
}
using namespace flash;

template<class T> static T* alloc(size_t n) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

__global__ static void fill_score(bf16* keys, float* q, int len, int nq) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x) {
        unsigned x = (i + 521u) * 0xB5297A4Du;
        x = (x ^ (x >> 16)) * 0x68E31DA4u;
        x = (x ^ (x >> 12)) * 0x1B56C4E9u;
        keys[i] = __float2bfloat16(int(x) * 0x1.0p-30f);
        if (i < nq) q[i] = int(x ^ (x << 7)) * 0x1.0p-28f;
    }
}

__global__ static void compare_score(int* bad, const float* a, const float* b, int len) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x)
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(bad, 1);
}

int main(int argc, char** argv) {
    Plan p{};
    p.ngpu = 1;
    p.q1 = NQ;
    p.period = p.own = 512;
    constexpr int BW = 131072, B = 512, Shift = 128;
    auto* keys = alloc<bf16>((BW + Shift) * IDX_HD);
    auto* q = alloc<float>(B * IDX_NH * IDX_HD);
    auto* frag = alloc<uint4>(B * 128);
    auto* ref = alloc<float>(B * BW);
    auto* out = alloc<float>(B * BW);
    auto* pos = alloc<int>(2);
    auto* bad = alloc<int>(1);
    fill_score<<<1024,256>>>(keys, q, (BW + Shift) * IDX_HD, B * IDX_NH * IDX_HD);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    const bool prof = getenv("PROFILE");
    for (int e : {2105, 16385, 65534, 171742, 224585, 413717, 524288}) {
        if (prof && e != 224585) continue;
        const int pitch = ((e + 8191) / 8192) * 2048;
        for (int m : {1, 31, 33, 63, 65, 127, 160, 256, 511, 512}) {
            if (prof && m != 512) continue;
            const int meta[2] = {e - m, (m & 1) * IDX_R * Shift};
            CUDA_CHECK(cudaMemcpy(pos, meta, sizeof(meta), cudaMemcpyHostToDevice));
            auto launch = [&](int mode, float* buf) {
                if (!mode)
                    k_idx_score_mma<<<dim3((pitch + 127) / 128, (m + 31) / 32), 256, IT_SMEM>>>(keys, q, pos, p, pitch, m, buf, pos+1);
                else if (mode >= 23) sm86_score_stream(mode,keys,q,pos,pitch,m,buf,pos+1,frag,nullptr);
                else if (mode >= 14) sm86_score_amp(mode - 13,keys,q,pos,pitch,m,buf,pos+1,frag,nullptr);
                else if (mode >= 3) sm86_score_frag(mode, keys,q,pos,pitch,m,buf,pos+1,frag,nullptr);
                else sm86_pp_score(mode, keys, q, pos, p, pitch, m, buf, pos+1, nullptr);
            };
            const int len = std::min(m+1,B) * pitch;
            CUDA_CHECK(cudaMemset(ref, 0x5a, len * sizeof(float)));
            launch(0,ref);
            for (int j = 1; j < argc; j++) {
                const int mode = atoi(argv[j]);
                CUDA_CHECK(cudaMemset(out, 0x5a, len * sizeof(float)));
                launch(mode,out);
                CUDA_CHECK(cudaMemset(bad,0,sizeof(int)));
                compare_score<<<1024,256>>>(bad,ref,out,len);
                int err;
                CUDA_CHECK(cudaMemcpy(&err,bad,sizeof(err),cudaMemcpyDeviceToHost));
                if (err) { printf("SCORE,FAIL,%d,%d,%d,%d\n",e,m,mode,err); return 1; }
                if (m != 512 && m != 256 && m != 160 && m != 33) continue;
                if (prof) {
                    CUDA_CHECK(cudaProfilerStart());
                    launch(mode,out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaProfilerStop());
                }
                std::vector<float> t;
                for (int r = 0; r < 36; r++) {
                    CUDA_CHECK(cudaEventRecord(a));
                    launch(mode,out);
                    CUDA_CHECK(cudaEventRecord(b));
                    CUDA_CHECK(cudaEventSynchronize(b));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
                    if (r >= 5) t.push_back(ms*1e3f);
                }
                std::sort(t.begin(),t.end());
                printf("SCORE,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f\n",e,m,pitch,mode,err,t[7],t[15],t[23]);
            }
        }
    }
}
