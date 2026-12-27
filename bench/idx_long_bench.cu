#define SM86_BENCH_RADIX
#include "../kernels/attention/idx.cu"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static unsigned key_order(unsigned x) { return x >> 31 ? ~x : x ^ 0x80000000u; }

static unsigned next_word(unsigned& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static unsigned test_word(int kind, int i, int n, unsigned& state) {
    const unsigned x = next_word(state);
    switch (kind) {
    case 0: return x;
    case 1: return 0x3f800000u | (x & 0x7fffffu);
    case 2: return 0x41234567u;
    case 3: return x & 0x80000000u;
    case 4: return 0x42000000u + (x & 31u);
    case 5: return 0x7f700000u + (x & 8191u);
    case 6: return (i < 32 || i >= n - 32 ? 0x7f000000u : 0x3f000000u) + (x & 65535u);
    default: return 0xff700000u + (x & 8191u);
    }
}

template<int Batch>
static bool check_case(int mode, bool prefill, int stride, int kind, int start,
                       const std::vector<unsigned>& words, const int* lengths,
                       const std::vector<int>& expected, const int* ref,
                       float* score, int* pos, int* ids, int* counts, unsigned* seq) {
    const size_t bytes = words.size() * sizeof(unsigned);
    CUDA_CHECK(cudaMemcpy(score, words.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pos, lengths, Batch * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ids, 0xff, bytes));
    CUDA_CHECK(cudaMemset(counts, 0x80, Batch * sizeof(int)));
    CUDA_CHECK(cudaMemset(seq, 0, sizeof(unsigned)));
    flash::sm86_long_select(mode, prefill, Batch, score, stride, pos, ids, counts, seq, nullptr);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int> got(expected.size());
    int actual[Batch];
    unsigned s = 0;
    CUDA_CHECK(cudaMemcpy(got.data(), ids, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(actual, counts, sizeof(actual), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&s, seq, sizeof(s), cudaMemcpyDeviceToHost));
    if (got != expected || s != 1 || !std::equal(ref, ref + Batch, actual)) {
        const size_t off = std::mismatch(got.begin(), got.end(), expected.begin()).first - got.begin();
        std::printf("LONG,FAIL,mode=%d,prefill=%d,stride=%d,kind=%d,start=%d,offset=%zu,seq=%u\n",
                    mode, prefill, stride, kind, start, off, s);
        for (int r = 0; r < Batch; ++r)
            if (actual[r] != ref[r]) std::printf("LONG,COUNT,row=%d,got=%d,expected=%d\n", r, actual[r], ref[r]);
        return false;
    }
    if (mode == 16 && prefill) {
        CUDA_CHECK(cudaMemset(counts, 0x80, Batch * sizeof(int)));
        CUDA_CHECK(cudaMemset(seq, 0, sizeof(unsigned)));
        flash::sm86_long_select(mode, true, Batch, score, stride, pos, nullptr, counts, seq, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(got.data(), score, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(actual, counts, sizeof(actual), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&s, seq, sizeof(s), cudaMemcpyDeviceToHost));
        if (s != 1 || !std::equal(ref, ref + Batch, actual)) return false;
        for (int r = 0; r < Batch; ++r)
            for (int j = 0; j < stride; ++j) {
                const size_t k = size_t(r)*stride+j;
                const unsigned goal = j < ref[r] ? unsigned(expected[k]) : words[k];
                if (unsigned(got[k]) != goal) return false;
            }
    }
    return true;
}

template<int Batch>
static bool correctness(const std::vector<int>& modes) {
    constexpr int MaxStride = 131072;
    float* score;
    int *pos, *ids, *counts;
    unsigned* seq;
    CUDA_CHECK(cudaMalloc(&score, (size_t)Batch * MaxStride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ids, (size_t)Batch * MaxStride * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&pos, Batch * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&counts, Batch * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&seq, sizeof(unsigned)));
    unsigned state = 0x12345678u;
    for (int stride : {32769, 49152, 65535, 65536, 65537, 106496, 131072}) {
        std::vector<unsigned> words((size_t)Batch * stride);
        std::vector<int> expected(words.size());
        for (bool prefill : {false, true}) {
            for (int start = 0; start < (prefill ? 3 : 1); ++start) {
                int lengths[Batch], ref[Batch];
                for (int r = 0; r < Batch; ++r) {
                    const int sizes[] = {1, 512, 513, stride - 1, stride - 63, stride / 2 + 1, stride, stride};
                    lengths[r] = prefill ? (start == 0 ? 512 * 4 - 2 :
                                             start == 1 ? (stride - Batch / 4) * 4 : stride * 2) : sizes[r % 8] * 4 - 1;
                }
                for (int kind = 0; kind < 8; ++kind) {
                    std::fill(expected.begin(), expected.end(), -1);
                    for (int r = 0; r < Batch; ++r) {
                        const int n = ((prefill ? lengths[0] + r : lengths[r]) + 1) / 4;
                        std::vector<unsigned> keys;
                        keys.reserve(n);
                        for (int i = 0; i < stride; ++i) {
                            const unsigned x = test_word(kind, i, n, state);
                            words[(size_t)r * stride + i] = x;
                            if (i < n) keys.push_back(key_order(x));
                        }
                        ref[r] = -1;
                        if (n > 512) {
                            std::nth_element(keys.begin(), keys.end() - 512, keys.end());
                            const unsigned threshold = keys[n - 512];
                            ref[r] = 0;
                            for (int i = 0; i < n; ++i)
                                if (key_order(words[(size_t)r * stride + i]) >= threshold)
                                    expected[(size_t)r * stride + ref[r]++] = i;
                        }
                    }
                    for (int mode : modes)
                        if (!check_case<Batch>(mode, prefill, stride, kind, start, words, lengths, expected, ref,
                                        score, pos, ids, counts, seq)) return false;
                }
            }
        }
        std::printf("LONG,check,stride=%d,rows=%d,ok\n", stride, Batch);
    }
    CUDA_CHECK(cudaFree(score));
    CUDA_CHECK(cudaFree(ids));
    CUDA_CHECK(cudaFree(pos));
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaFree(seq));
    return true;
}

static void timing(const std::vector<int>& modes) {
    std::mt19937 rng(86);
    std::normal_distribution<float> normal(0.f, 1.f);
    constexpr int Table = 65536;
    std::vector<float> table(Table);
    for (float& x : table) {
        x = 0.f;
        for (int h = 0; h < 4; ++h) x += std::max(0.f, normal(rng));
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    for (int stride : {32769, 65536, 106496}) {
        for (bool prefill : {false, true}) {
            const int m = prefill ? 512 : 1;
            const size_t elements = (size_t)m * stride;
            std::vector<float> host(elements);
            unsigned state = 12345u;
            for (float& x : host) x = table[next_word(state) & (Table - 1)];
            std::vector<int> hp(m);
            for (int r = 0; r < m; ++r) hp[r] = (stride - 128) * 4 + (prefill ? 0 : r * 4);
            float* score;
            int *pos, *ids, *counts;
            unsigned* seq;
            CUDA_CHECK(cudaMalloc(&score, elements * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&ids, elements * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&pos, m * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&counts, m * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&seq, sizeof(unsigned)));
            CUDA_CHECK(cudaMemcpy(score, host.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pos, hp.data(), m * sizeof(int), cudaMemcpyHostToDevice));
            for (int mode : modes) {
            CUDA_CHECK(cudaMemset(seq, 0, sizeof(unsigned)));
                flash::sm86_long_select(mode, prefill, m, score, stride, pos, ids, counts, seq, nullptr);
                CUDA_CHECK(cudaGetLastError());
                const bool profile = std::getenv("PROFILE") && stride == 106496;
                if (profile) CUDA_CHECK(cudaProfilerStart());
                const int repeats = profile ? 2 : prefill ? 11 : 31;
                std::vector<float> samples;
                for (int it = 0; it < repeats; ++it) {
                    CUDA_CHECK(cudaMemsetAsync(seq, 0, sizeof(unsigned), nullptr));
                    CUDA_CHECK(cudaEventRecord(begin, nullptr));
                    flash::sm86_long_select(mode, prefill, m, score, stride, pos, ids, counts, seq, nullptr);
                    CUDA_CHECK(cudaEventRecord(end, nullptr));
                    CUDA_CHECK(cudaEventSynchronize(end));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                    samples.push_back(ms);
                }
                if (profile) CUDA_CHECK(cudaProfilerStop());
                std::sort(samples.begin(), samples.end());
                std::printf("LONG,time,mode=%d,prefill=%d,m=%d,stride=%d,median_ms=%.6f,min_ms=%.6f\n",
                            mode, prefill, m, stride, samples[samples.size() / 2], samples.front());
            }
            CUDA_CHECK(cudaFree(score));
            CUDA_CHECK(cudaFree(ids));
            CUDA_CHECK(cudaFree(pos));
            CUDA_CHECK(cudaFree(counts));
            CUDA_CHECK(cudaFree(seq));
        }
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
    std::vector<int> modes;
    for (int i = 1; i < argc; ++i) modes.push_back(std::atoi(argv[i]));
    if (modes.empty()) modes = {1, 2};
    if (!std::getenv("PROFILE") && (!correctness<8>(modes) || !correctness<12>(modes))) return 1;
    timing(modes);
    return 0;
}
