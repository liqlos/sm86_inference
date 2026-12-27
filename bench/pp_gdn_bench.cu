#include "kernels/dn_chunk.cu"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

size_t qe_ws_alloc(void**, size_t, const char*) { std::abort(); }
void qe_ws_reserve(const char*, size_t) { std::abort(); }

namespace {
#include "../kernels/prefill/pp_gdn.cuh"

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

uint32_t rng = 123456789;
float sample(float scale) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (float(rng & 0xffffffu) * (1.f / 8388608.f) - 1.f) * scale;
}

float* floats(size_t n, float scale) {
    std::vector<float> h(n);
    for (float& v : h) v = sample(scale);
    float* p = alloc<float>(n);
    check(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}

struct Inputs {
    DeltaShape s{};
    DnConvIn ci{};
    int m, nch, ch = 8192;
    size_t count;
    __half* ref;
    __half* test;
    float* gr;
    float* gt;
    int* pn;

    explicit Inputs(int rows, int pending) : m(rows), nch((rows + C - 1) / C),
        count(size_t(32) * nch * kPer) {
        s.nk = 16; s.nv = 32; s.ab_pad = 32; s.ab_splits = 1; s.ab_rows = m; s.lazy_t = 1;
        for (int h = 0; h < 32; ++h) s.v2k[h] = h / 2;
        ci.ld = 12288;
        ci.proj = floats(size_t(m) * ci.ld, 0.5f);
        ci.ab = floats(size_t(m) * 64, 0.5f);
        ci.A = floats(32, 0.5f);
        ci.dt_bias = floats(32, 0.5f);
        ci.hist32 = floats(size_t(3) * ch, 0.5f);
        ci.pend = floats(size_t(3) * ch, 0.5f);
        pn = alloc<int>(1);
        check(cudaMemcpy(pn, &pending, sizeof(int), cudaMemcpyHostToDevice));
        ci.pn = pn;
        std::vector<bf16> w(size_t(ch) * 4);
        for (auto& v : w) v = __float2bfloat16(sample(0.5f));
        bf16* dw = alloc<bf16>(w.size());
        check(cudaMemcpy(dw, w.data(), w.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        ci.w = dw;
        ref = alloc<__half>(count);
        test = alloc<__half>(count);
        gr = alloc<float>(size_t(s.nv) * nch);
        gt = alloc<float>(size_t(s.nv) * nch);
    }

    void init_attributes() {
        check(cudaFuncSetAttribute(dn_prep_f2_kernel<0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kPrep2Smem)));
        check(cudaFuncSetAttribute(dn_prep_f2_kernel<0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        check(cudaFuncSetAttribute(sm86_pp_gdn_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kPrep2Smem)));
        check(cudaFuncSetAttribute(sm86_pp_gdn_prep, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }

    void launch(int arm, cudaStream_t st) {
        if (arm == 0)
            dn_prep_f2_kernel<0, true><<<dim3(s.nv, nch), kPrepThreads, kPrep2Smem, st>>>(ch, s, m, ref, gr, ci);
        else
            sm86_pp_gdn_prep<<<dim3(s.nv, nch), kPrepThreads, kPrep2Smem, st>>>(ch, s, m, test, gt, ci);
        check(cudaGetLastError());
    }

    void verify(cudaStream_t st) {
        check(cudaMemsetAsync(ref, 0xa5, count * sizeof(__half), st));
        check(cudaMemsetAsync(test, 0xa5, count * sizeof(__half), st));
        check(cudaMemsetAsync(gr, 0xa5, size_t(s.nv) * nch * sizeof(float), st));
        check(cudaMemsetAsync(gt, 0xa5, size_t(s.nv) * nch * sizeof(float), st));
        launch(0, st); launch(1, st);
        check(cudaStreamSynchronize(st));
        std::vector<unsigned char> a(1 << 20), b(1 << 20);
        auto compare = [&](const void* x, const void* y, size_t bytes, const char* name) {
            for (size_t off = 0; off < bytes; off += a.size()) {
                const size_t n = std::min(a.size(), bytes - off);
                check(cudaMemcpy(a.data(), static_cast<const char*>(x) + off, n, cudaMemcpyDeviceToHost));
                check(cudaMemcpy(b.data(), static_cast<const char*>(y) + off, n, cudaMemcpyDeviceToHost));
                if (std::memcmp(a.data(), b.data(), n)) {
                    size_t i = 0;
                    while (i < n && a[i] == b[i]) ++i;
                    std::fprintf(stderr, "%s mismatch at byte %zu: %02x != %02x\n", name, off + i, a[i], b[i]);
                    std::exit(2);
                }
            }
        };
        compare(ref, test, count * sizeof(__half), "scr");
        compare(gr, gt, size_t(s.nv) * nch * sizeof(float), "gcs");
        std::printf("CHECK m=%d nch=%d scr_bytes=%zu gcs_bytes=%zu equal\n", m, nch,
                    count * sizeof(__half), size_t(s.nv) * nch * sizeof(float));
    }

    ~Inputs() {
        cudaFree(const_cast<float*>(ci.proj)); cudaFree(const_cast<float*>(ci.ab));
        cudaFree(const_cast<float*>(ci.A)); cudaFree(const_cast<float*>(ci.dt_bias));
        cudaFree(const_cast<float*>(ci.hist32)); cudaFree(const_cast<float*>(ci.pend));
        cudaFree(const_cast<bf16*>(ci.w)); cudaFree(pn);
        cudaFree(ref); cudaFree(test); cudaFree(gr); cudaFree(gt);
    }
};

double quantile(std::vector<float> a, double p) {
    std::sort(a.begin(), a.end());
    double x = (a.size() - 1) * p;
    size_t i = size_t(x);
    return a[i] + (a[std::min(i + 1, a.size() - 1)] - a[i]) * (x - i);
}

void bench(Inputs& in, cudaStream_t st, int repeats) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) { in.launch(0, st); in.launch(1, st); }
    check(cudaStreamSynchronize(st));
    std::vector<float> times[2];
    for (int i = 0; i < repeats; ++i) {
        for (int j = 0; j < 2; ++j) {
            int arm = (i + j) & 1;
            check(cudaEventRecord(a, st));
            in.launch(arm, st);
            check(cudaEventRecord(b, st));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms, a, b));
            times[arm].push_back(ms * 1000.f);
        }
    }
    for (int arm = 0; arm < 2; ++arm)
        std::printf("BENCH arm=%d n=%d us_q1=%.3f us_median=%.3f us_q3=%.3f\n", arm, repeats,
                    quantile(times[arm], .25), quantile(times[arm], .5), quantile(times[arm], .75));
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
}
}

int main(int argc, char** argv) {
    int m = 2048, pending = 0, repeats = 40, profile = -1;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) return 2;
        const char* key = argv[i++];
        int v = std::atoi(argv[i]);
        if (!std::strcmp(key, "--m")) m = v;
        else if (!std::strcmp(key, "--pending")) pending = v;
        else if (!std::strcmp(key, "--repeats")) repeats = v;
        else if (!std::strcmp(key, "--profile")) profile = v;
        else return 2;
    }
    if (m < 1 || m > 8192 || pending < 0 || pending > 3 || repeats < 1 || profile > 1 || profile < -1) return 2;
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    {
        Inputs in(m, pending);
        in.init_attributes();
        if (profile >= 0) {
            in.launch(profile, st);
            check(cudaStreamSynchronize(st));
            check(cudaProfilerStart());
            in.launch(profile, st);
            check(cudaStreamSynchronize(st));
            check(cudaProfilerStop());
        } else {
            in.verify(st);
            bench(in, st, repeats);
        }
    }
    check(cudaStreamDestroy(st));
    return 0;
}
