#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "common/env.h"
#include "common/idle_probe.cuh"
#include "common/qe_log.h"
#define QE_FLASH_DEV_TU
#include "models/qfn/engine.h"
#include "models/qfn/kernels.cuh"

void qe_fatal_cuda(int code, const char* file, int line) {
    fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
void qe_wd_register(void (*)(const QeWdDev&)) {}

namespace flash {
#include "stock_rows.cuh"
#include "rec_rows.cuh"

constexpr int Ch = 8192, Ld = 12288, Vl = 32, Kl = 16, Slots = 8, Rows = 16;
constexpr size_t StateBytes = (size_t)Vl * 128 * 128 * 2, DelayWords = (size_t)2 * MAXP * Vl * DREC;

template<class T> T* device(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template<class T> void upload(T* dst, const std::vector<T>& src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

struct Side {
    char* state;
    float *hist, *pend, *delay, *cv, *out, *qk, *gb;
    float **ts, **th, **tp, **td;

    Side() {
        state = device<char>(Slots * StateBytes);
        hist = device<float>((size_t)Slots * 3 * Ch);
        pend = device<float>((size_t)Slots * MAXP * Ch);
        delay = device<float>(Slots * DelayWords);
        cv = device<float>((size_t)Rows * Ch);
        out = device<float>((size_t)Rows * Vl * 128);
        qk = device<float>((size_t)Rows * 2 * Kl * 128);
        gb = device<float>((size_t)Rows * 2 * Vl);
        std::vector<float*> s(Slots), h(Slots), p(Slots), d(Slots);
        for (int i = 0; i < Slots; ++i) {
            s[i] = reinterpret_cast<float*>(state + i * StateBytes);
            h[i] = hist + (size_t)i * 3 * Ch;
            p[i] = pend + (size_t)i * MAXP * Ch;
            d[i] = delay + i * DelayWords;
        }
        ts = device<float*>(Slots); th = device<float*>(Slots); tp = device<float*>(Slots); td = device<float*>(Slots);
        upload(ts, s); upload(th, h); upload(tp, p); upload(td, d);
    }

    void reset() {
        CUDA_CHECK(cudaMemset(state, 0, Slots * StateBytes));
        CUDA_CHECK(cudaMemset(hist, 0, (size_t)Slots * 3 * Ch * 4));
        CUDA_CHECK(cudaMemset(pend, 0, (size_t)Slots * MAXP * Ch * 4));
        CUDA_CHECK(cudaMemset(delay, 0, Slots * DelayWords * 4));
    }
};

static size_t differ(const void* a, const void* b, size_t bytes) {
    std::vector<unsigned> x(bytes / 4), y(bytes / 4);
    CUDA_CHECK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0;
    for (size_t i = 0; i < x.size(); ++i) n += x[i] != y[i];
    return n;
}

int run() {
    Side sides[3];
    auto* proj = device<float>((size_t)Rows * Ld);
    auto* ab = device<float>((size_t)Rows * dn_ab_ld(Vl));
    auto* cw = device<bf16>(Ch * 4);
    auto* A = device<float>(Vl);
    auto* dt = device<float>(Vl);
    auto* slot = device<int>(Rows);
    auto* old = device<int>(Rows);
    auto* srow = device<int>(Rows + 1);
    auto* parity = device<unsigned>(Slots);
    std::mt19937 gen(8619);
    std::normal_distribution<float> normal;
    std::vector<bf16> w(Ch * 4);
    for (auto& x : w) x = __float2bfloat16(normal(gen) * .5f);
    std::vector<float> decay(Vl), offset(Vl);
    for (auto& x : decay) x = -std::exp(normal(gen) - 1.f);
    for (auto& x : offset) x = normal(gen);
    CUDA_CHECK(cudaMemcpy(cw, w.data(), w.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    upload(A, decay);
    upload(dt, offset);
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    size_t failures = 0;
    const std::vector<std::vector<int>> shapes = {
        {2}, {3}, {1, 2}, {2, 2}, {2, 2, 2}, {3, 3}, {2, 2, 2, 2}, {1, 3, 1, 3}, {5, 3}, {2, 2, 2, 2, 2},
        {3, 3, 3, 3}, {1, 2, 1, 2, 1, 2, 1, 2}, {5, 1, 6, 4}, {2, 2, 2, 2, 2, 2, 2, 2}, {16}};
    for (const auto& shape : shapes) {
        const int ns = shape.size();
        std::vector<int> bounds(1), map, order(Slots), accepted(ns), commit(ns);
        for (int i = 0; i < Slots; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), gen);
        for (int s = 0; s < ns; ++s) {
            bounds.push_back(bounds.back() + shape[s]);
            map.insert(map.end(), shape[s], order[s]);
        }
        const int m = bounds.back();
        upload(srow, bounds);
        upload(slot, map);
        for (auto& s : sides) s.reset();
        size_t bad = 0;
        std::vector<float> times[3];
        for (int step = 0; step < 24; ++step) {
            std::vector<float> p((size_t)m * Ld), g((size_t)m * dn_ab_ld(Vl));
            for (auto& x : p) x = normal(gen);
            for (auto& x : g) x = normal(gen) * 2.f;
            upload(proj, p);
            upload(ab, g);
            for (int s = 0; s < ns; ++s) commit[s] = step ? 1 + int(gen() % shape[s]) : 0;
            upload(old, commit);
            upload(parity, std::vector<unsigned>(Slots, step));
            for (int k = 0; k < 3; ++k) {
                const int id = (k + step) % 3;
                Side& s = sides[id];
                CUDA_CHECK(cudaEventRecord(begin));
                if (id == 2) {
                    sm86_conv_rows<<<dim3(65, ns), 128>>>(proj, cw, s.th, s.tp, slot, old, srow, s.cv, ab, A, dt, s.qk, s.gb);
                    sm86_rec_rows<<<dim3(32, 16, ns), 128>>>(s.cv, s.qk, s.gb, s.ts, s.td, slot, old, parity, srow, s.out);
                } else {
                    k_dn_conv_b<<<dim3(32, ns), 256>>>(proj, Ld, Ch, cw, s.th, s.tp, slot, old, srow, s.cv);
                    if (id) {
                        k_dn_qk<<<dim3(m, Kl + 1), 128>>>(s.cv, Ch, Kl, Vl, 0, 0, ab, A, dt, s.qk, s.gb);
                        k_dn_rec_bq<1><<<dim3(Vl, 16, ns), 128>>>(s.cv, Ch, Kl, Vl, 0, 0, s.qk, s.gb, s.ts, s.td, slot, old,
                                                                  parity, s.out, srow);
                    } else
                        k_dn_rec_b<1><<<dim3(Vl, 16, ns), 128>>>(s.cv, Ch, Kl, Vl, 0, 0, ab, A, dt, s.ts, s.td, slot, old,
                                                                 parity, s.out, srow);
                }
                CUDA_CHECK(cudaEventRecord(end));
                CUDA_CHECK(cudaEventSynchronize(end));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                if (step >= 4) times[id].push_back(ms * 1000.f);
            }
            for (int id = 0; id < 2; ++id) {
                const Side &a = sides[id], &b = sides[2];
                bad += differ(a.cv, b.cv, (size_t)m * Ch * 4);
                bad += differ(a.out, b.out, (size_t)m * Vl * 128 * 4);
                bad += differ(a.state, b.state, Slots * StateBytes);
                bad += differ(a.hist, b.hist, (size_t)Slots * 3 * Ch * 4);
                bad += differ(a.pend, b.pend, (size_t)Slots * MAXP * Ch * 4);
                bad += differ(a.delay, b.delay, Slots * DelayWords * 4);
            }
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        printf("GDNROWS,m=%d,segments=%d,different_words=%zu,stock_us=%.2f,stock_qk_us=%.2f,fast_us=%.2f\n", m, ns, bad,
               times[0][times[0].size() / 2], times[1][times[1].size() / 2], times[2][times[2].size() / 2]);
        fflush(stdout);
        failures += bad;
    }
    return failures != 0;
}
}

int main() { return flash::run(); }
