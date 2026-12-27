#include "flash/flash_kernels.cuh"
#include <cuda_profiler_api.h>

namespace flash {
#include "../kernels/attention/qsa_fast.cuh"
#include "../kernels/attention/qsa_pipe.cuh"
}

using namespace flash;
constexpr int m = 8, splits = 8, capacity = 4096;
constexpr int words = m * NQ * (HD + 2);
constexpr int kv_words = m * capacity * NKV * HD;

__global__ void fill_attention(unsigned seed, float* q, uint8_t* k, uint8_t* v,
        float* ks, float* vs, int* pos, int* base, int size) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned a = (i * 239881u + seed * 854097u + 337u) * 0x9e3779b9u;
    a = (a ^ (a >> 15)) * 0x85ebca6bu;
    a = (a ^ (a >> 16)) * 0x97829735u;
    if (i < m) {
        pos[i] = size - 1;
        base[i] = i * capacity;
    }
    if (i < m * (NQ + 4) * HD) q[i] = float(int(a & 16383u) - 8192) * 0.000244140625f;
    if (i < m * capacity * NKV) {
        ks[i] = float((a & 255u) + 1) * 0.000071f;
        vs[i] = float(((a >> 8) & 255u) + 1) * 0.000066f;
    }
    k[i] = (a & 128u) | ((a >> 8) % 127u);
    v[i] = ((a >> 16) & 128u) | ((a ^ (a >> 13)) % 127u);
}

template<class T> static T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

int main() {
    float* q = alloc<float>(m * (NQ + 4) * HD);
    auto* k = alloc<uint8_t>(kv_words);
    auto* v = alloc<uint8_t>(kv_words);
    float* ks = alloc<float>(kv_words / HD);
    float* vs = alloc<float>(kv_words / HD);
    int* pos = alloc<int>(m);
    int* base = alloc<int>(m);
    Xchg xq{};
    xq.done = alloc<unsigned>(1);
    xq.seq = alloc<unsigned>(1);
    Plan plan;
    plan.ngpu = 1;
    plan.q1 = NQ;
    plan.period = plan.own = 512;
    AttnDst d{};
    float* data = alloc<float>(words * splits);
    for (int i = 0; i < splits; ++i) d.o[i] = data + i * words;
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    std::vector<unsigned> gold(words * splits), got(words * splits);
    int failures = 0;
    const int trials = getenv("TRIALS") ? atoi(getenv("TRIALS")) : 4;
    for (int size : {33, 67, 127, 255, 511, 512, 513, 1019, 1025, 2048, 2049, 2051, 3071, 4096}) {
        for (int rep = 0; rep < trials; ++rep) {
            fill_attention<<<kv_words / 256, 256>>>(rep, q, k, v, ks, vs, pos, base, size);
            for (int mode : {0, 1, 2, 3, 4}) {
                CUDA_CHECK(cudaMemset(data, 0, 4 * words * splits));
                if (mode == 4) {
                    if (!sm86_qsa_pipe(mode, q, k, v, ks, vs, pos, d, plan, xq, nullptr, nullptr, 0,
                                       pos, base, false, KvMap(), nullptr, 0, m, splits, nullptr)) return 2;
                } else if (mode >= 2)
                    sm86_qsa_fast(mode, q, k, v, ks, vs, pos, d, plan, xq, nullptr, nullptr, 0, pos, base,
                                  false, KvMap(), nullptr, 0, m, splits, nullptr);
                else {
                    auto fn = mode ? k_qsa_dec<true> : k_qsa_dec<false>;
                    fn<<<dim3(NKV, m, splits), 128, mode ? QD_SMEM1 : QD_SMEM>>>(q, k, v, ks, vs, pos, d, plan,
                            xq, nullptr, nullptr, 0, pos, base, false, KvMap(), nullptr, 0, false);
                }
                CUDA_CHECK(cudaMemcpy(mode ? got.data() : gold.data(), data, 4 * words * splits, cudaMemcpyDeviceToHost));
                if (!mode || gold == got) continue;
                int count[3] = {}, first[3] = {-1, -1, -1};
                for (int i = 0; i < words * splits; ++i) if (gold[i] != got[i]) {
                    int f = i % (HD + 2), kind = f < HD ? 0 : f - HD + 1;
                    ++count[kind];
                    if (first[kind] == -1) first[kind] = i;
                }
                for (int t = 0; t < 3; ++t) if (count[t]) {
                    const int i = first[t];
                    printf("DIFF size=%d rep=%d mode=%d kind=%d words=%d idx=%d ref=%08x got=%08x\n",
                           size, rep, mode, t, count[t], i, gold[i], got[i]);
                }
                ++failures;
            }
        }
    }
    printf("QSA failures=%d trials=%d\n", failures, trials * 14 * 4);
    CUDA_CHECK(cudaDeviceReset());
    return failures != 0;
}
