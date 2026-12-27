#include "kernels/head4r.cu"
#include "../kernels/projection/head_select.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>

[[noreturn]] void qe_fatal_cuda(int err, const char* file, int line) {
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString((cudaError_t)err), file, line);
    exit(1);
}

[[noreturn]] void qe_fatal_check() { exit(1); }

constexpr int V = 248320, R = 16, Cases = 20;

static unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static float value(int which, int i) {
    unsigned h = mix(unsigned(i) + 0x9e3779b9u * unsigned(which + 1));
    unsigned h2 = mix(h + 0x6a09e667u);
    float u = float(h & 65535u) / 65536.f;
    float z = u + float(h >> 16) / 65536.f + float(h2 & 65535u) / 65536.f +
              float(h2 >> 16) / 65536.f - 2.f;
    const float neginf = -std::numeric_limits<float>::infinity();
    switch (which) {
        case 0: return 12.f * z;
        case 1: return 8.f * z + 0.125f * float(h & 1u);
        case 2: return float(int(h % 33u) - 16);
        case 3: return float(int(h % 3u) - 1);
        case 4: return i & 1 ? -0.f : 0.f;
        case 5: return i % 13 == 0 ? neginf : float(int(h % 9u) - 4);
        case 6: return i < 7 ? float(i - 3) : neginf;
        case 7: return i % 17011 == 0 ? float(int(h % 21u) - 10) : neginf;
        case 8: return neginf;
        case 9: return float(i) / float(V);
        case 10: return -float(i) / float(V);
        case 11: return i % 3 == 0 ? 1.f : -float(h & 1023u);
        case 12: return float(int(h % 4096u) - 2048) * 0.00001f + 10.f;
        case 13: return float(int(h % 256u) - 128) / 128.f - 20.f;
        case 14: return i % 7 == 0 ? neginf : 20.f * z - 5.f;
        case 15: return i < V / 2 ? -0.f : 0.f;
        case 16: return i >= V - 17 ? float(i - V + 17) : neginf;
        case 17: return float(h % 256u) * 0.000001f - 1.f;
        case 18: return i % 997 == 0 ? 100.f : -100.f;
        default: return i % 4 == 0 ? neginf : 7.f * z;
    }
}

template<class T> static T* device(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

int main(int argc, char** argv) {
    const char* file = getenv("H4_HEAD");
    const int Arrays = file ? atoi(getenv("H4_ROWS") ? getenv("H4_ROWS") : "0") : 24;
    if (Arrays < 1 || Arrays > 4096) return 2;
    FILE* head = file ? fopen(file, "rb") : nullptr;
    FILE* screen = file && getenv("H4_SCREEN") ? fopen(getenv("H4_SCREEN"), "rb") : nullptr;
    if (file && (!head || !screen)) return 2;
    std::vector<int> counts(Arrays);
    std::vector<int> modes{0};
    for (int i = 1; i < argc; ++i) {
        int mode = atoi(argv[i]);
        if (mode <= 0) return 2;
        modes.push_back(mode);
    }
    if (modes.size() == 1) return 2;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    void* base0 = device<unsigned char>(h4_ws_bytes(kH4MaxRows));
    void* base1 = device<unsigned char>(h4_ws_bytes(kH4MaxRows));
    H4Ws ws0 = h4_ws(base0, kH4MaxRows), ws1 = h4_ws(base1, kH4MaxRows);
    float* logits = device<float>(size_t(V) * (Cases + Arrays));
    std::vector<float> host(V);
    for (int c = 0; c < Cases + Arrays; ++c) {
        if (!file || c < Cases) for (int i = 0; i < V; ++i) {
            if (c < Cases) host[i] = value(c, i);
            else {
                unsigned h = mix(unsigned(i) + unsigned(c) * 0x9e3779b9u);
                unsigned h2 = mix(h + 0x6a09e667u);
                float z = float(h & 65535u) + float(h >> 16) +
                          float(h2 & 65535u) + float(h2 >> 16);
                host[i] = (z / 65536.f - 2.f) * 12.f;
            }
        }
        if (file && c >= Cases) {
            int row = c - Cases;
            std::array<int, R> ids;
            std::array<float, R> cq;
            if (fread(host.data(), sizeof(float), V, head) != V ||
                fseek(head, 4L * (row == 0 ? V : 8192), SEEK_CUR) ||
                fread(&counts[row], 4, 1, screen) != 1 ||
                fread(ids.data(), 4, R, screen) != R || fread(cq.data(), 4, R, screen) != R) return 2;
            for (int j = 0; j < R; ++j) {
                if (ids[j] < 0 || ids[j] >= V) return 2;
                host[ids[j]] = cq[j];
            }
        }
        CUDA_CHECK(cudaMemcpy(logits + size_t(c) * V, host.data(), V * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (head) {
        fclose(head);
        fclose(screen);
    }
    auto run = [&](int mode, int index) {
        const float* p = logits + size_t(index) * V;
        if (mode == 0) h4_select(p, V, 1, R, ws0, stream);
        else sm86_h4_select(mode, p, ws1, stream);
    };
    const bool profile = getenv("PROFILE") != nullptr;
    if (!profile) {
        std::array<int, R> ref_id, got_id;
        std::array<unsigned, R> ref_bits, got_bits;
        int failures = 0;
        std::vector<std::vector<int>> sizes(modes.size());
        const int tests = Cases + (file ? Arrays : 0);
        for (int c = 0; c < tests; ++c) {
            CUDA_CHECK(cudaMemsetAsync(base0, 0xa5, h4_ws_bytes(kH4MaxRows), stream));
            run(0, c);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(ref_id.data(), ws0.cand, R * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_bits.data(), ws0.cq, R * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t m = 1; m < modes.size(); ++m) {
                CUDA_CHECK(cudaMemsetAsync(base1, 0x5a, h4_ws_bytes(kH4MaxRows), stream));
                run(modes[m], c);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(got_id.data(), ws1.cand, R * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_bits.data(), ws1.cq, R * sizeof(float), cudaMemcpyDeviceToHost));
                if (c >= Cases) {
                    int n;
                    CUDA_CHECK(cudaMemcpy(&n, ws1.cnt, sizeof(n), cudaMemcpyDeviceToHost));
                    if (modes[m] == 1 && counts[c - Cases] != n) ++failures;
                    sizes[m].push_back(n);
                }
                for (int j = 0; j < R; ++j) {
                    if (ref_id[j] != got_id[j] || ref_bits[j] != got_bits[j]) {
                        if (failures++ < 12) fprintf(stderr, "HSEL_DIFF,case=%d,mode=%d,slot=%d\n", c, modes[m], j);
                    }
                }
            }
        }
        printf("HSEL_CHECK,%d,%zu,%d\n", tests, modes.size() - 1, failures);
        for (size_t m = 1; m < modes.size() && file; ++m) {
            auto& ns = sizes[m];
            std::sort(ns.begin(), ns.end());
            printf("HSEL_SIZE,%d,%d,%d,%d,%d,%d,%d\n", modes[m], Arrays, ns[Arrays/2], ns[9*Arrays/10],
                   ns[99*Arrays/100], ns.back(), int(ns.end() - std::upper_bound(ns.begin(),ns.end(),256)));
        }
        if (failures) return 1;
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    for (int mode : modes) {
        if (profile) {
            CUDA_CHECK(cudaProfilerStart());
            run(mode, Cases);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaProfilerStop());
            continue;
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < Arrays; ++i) run(mode, Cases + i);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        std::vector<float> times;
        for (int rep = -3; rep < 31; ++rep) {
            CUDA_CHECK(cudaEventRecord(begin, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaEventRecord(end, stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
            if (rep >= 0) times.push_back(ms * 1000.f / Arrays);
        }
        std::sort(times.begin(), times.end());
        printf("HSEL,%d,%d,%.5f,%.5f,%.5f\n", mode, Arrays, times[3], times[15], times[27]);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaDeviceReset());
}
