#include "../kernels/moe/down.cu"
#include "../kernels/moe/gu.cu"
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace flash {

static constexpr int Layers = 12;
#include "../kernels/moe/moe_grid.cuh"
#include "../kernels/moe/gu_one.cuh"
#include "../kernels/moe/moe_overlap.cuh"

static __global__ void init_gate(MoeJob* jobs, uint4* gw, float* jw, __half* input) {
    const int j = blockIdx.x, t = threadIdx.x;
    auto* q = gw + j * ((GG_Q + GG_S) / 16);
    auto* s = reinterpret_cast<__half*>(q + GG_Q / 16);
    if (!t) {
        if (j % 36 < 32) jobs[j].gq = q;
        jw[j * MAXM] = (int(j * 5197 + 5) % 53 + 1) * .01f;
    }
    unsigned seed = (j * 15599u + t * 3781u + 9) * 2654435761u;
    for (int k = t; k < GG_Q / 16; k += blockDim.x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        q[k] = make_uint4(seed, ~seed, seed * 21379u, seed ^ (seed << 8));
    }
    for (int k = t; k < GG_S / 2; k += blockDim.x)
        s[k] = __float2half_rn(.00007f * (1 + (seed + k) % 71));
    if (!j) {
        for (int k = t; k < H; k += blockDim.x)
            input[k] = __float2half_rn((int((seed + k) % 1001) - 500) * .0003f);
        for (int k = t; k < 4 * GRP; k += blockDim.x)
            shared_gate[k] = (int((seed + k) % 1001) - 500) * .001f;
    }
}

static __global__ void pair_gate(const MoeJob* jobs, MoeJob* paired, uint4* buf) {
    const int j = blockIdx.x;
    auto* q = buf + j * ((GG_Q + GG_S) / 16);
    const auto* src = reinterpret_cast<const unsigned*>(jobs[j].gq);
    if (!threadIdx.x) {
        MoeJob a = jobs[j];
        if (j % 36 < 32) a.gq = q;
        paired[j] = a;
    }
    if (j % 36 >= 32) return;
    for (int i = threadIdx.x; i < (GG_Q + GG_S) / 4; i += blockDim.x) {
        const unsigned v = src[i];
        unsigned o = 0;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const unsigned sign = (v >> ((n % 4) * 8 + (n < 4 ? 4 : 0))) & 8;
            o |= (((v >> (n * 4)) & 7) | sign) << (4 * n);
        }
        reinterpret_cast<unsigned*>(q)[i] = i < GG_Q / 4 ? o : v;
    }
}

static __global__ void init_dn(MoeJob* jobs, __half* act, uint4* weights, int* counts,
                               int nj, int m) {
    const int job = blockIdx.x, t = threadIdx.x;
    const bool shared = job % nj >= nj - 4;
    uint4* p = weights + job * ((GD_Q + GD_S) / 16) + (job / nj * 4 + max(job % nj - (nj - 4), 0)) * (GD_Q / 16);
    __half* s = reinterpret_cast<__half*>(p + (shared ? SH8_DQ : GD_Q) / 16);
    if (t == 0) {
        MoeJob j{};
        j.gq = reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) + int(shared));
        j.dq = p;
        j.ds = s;
        jobs[job] = j;
        if (job < Layers) counts[job] = nj;
    }
    unsigned seed = (job * 109931u + t) * 2654435761u;
    for (int k = t; k < (shared ? SH8_DQ : GD_Q) / 16; k += blockDim.x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        p[k] = make_uint4(seed, ~seed, seed * 21379u, seed ^ (seed << 8));
    }
    for (int k = t; k < H; k += blockDim.x) {
        const float a = (1 + (seed + k) % 79) * 0.00001f;
        if (shared) reinterpret_cast<bf16*>(s)[k] = __float2bfloat16(a);
        else s[k] = __float2half_rn(a);
    }
    for (int k = t; k < m * GRP; k += blockDim.x) {
        int val = int((seed + k) % 1001) - 500;
        act[job * MAXM * GRP + k] = __float2half_rn(((seed >> (k % 16)) % 3 == 0) ? val * 1.e-4f : 0.f);
    }
}

static void bench_dn(int m, int nj, const std::vector<int>& variants) {
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const size_t jobs_count = nj * Layers, output = m * H * Layers;
    MoeJob* jobs;
    __half* act;
    uint4* weights;
    int* counts;
    float* out;
    CUDA_CHECK(cudaMalloc(&jobs, sizeof(MoeJob) * jobs_count));
    CUDA_CHECK(cudaMalloc(&act, jobs_count * MAXM * GRP * 2));
    CUDA_CHECK(cudaMalloc(&weights, (jobs_count + Layers * 4) * GD_Q + jobs_count * GD_S));
    CUDA_CHECK(cudaMalloc(&counts, Layers * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out, output * sizeof(float)));
    init_dn<<<jobs_count, 256, 0, st>>>(jobs, act, weights, counts, nj, m);
    uint4* gw;
    float* jw;
    __half* x;
    CUDA_CHECK(cudaMalloc(&gw, jobs_count * (GG_Q + GG_S)));
    CUDA_CHECK(cudaMalloc(&jw, jobs_count * MAXM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&x, H * sizeof(__half)));
    init_gate<<<jobs_count, 256, 0, st>>>(jobs, gw, jw, x);
    MoeJob* paired;
    uint4* buf;
    CUDA_CHECK(cudaMalloc(&paired, jobs_count * sizeof(MoeJob)));
    CUDA_CHECK(cudaMalloc(&buf, jobs_count * (GG_Q + GG_S)));
    pair_gate<<<jobs_count, 256, 0, st>>>(jobs, paired, buf);
    cudaStream_t side;
    cudaEvent_t start, done;
    float2* tmp;
    CUDA_CHECK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&start,cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    CUDA_CHECK(cudaMalloc(&tmp,128*64*sizeof(float2)));
    auto run = [&](int mode, int l) {
        auto* j = jobs + l * nj;
        auto* c = counts + l;
        auto* w = jw + l * nj * MAXM;
        auto* a = act + l * nj * MAXM * GRP;
        auto* o = out + l * H;
        if (mode == 0 || mode == 4) {
            sm86_gate_up(0, mode ? 20 : 16, nj, j, c, w, x, a, m, st);
            sm86_down(31, j, c, a, o, m, st);
        } else if (mode >= 32) {
            auto divide = [&]<int Cut>() {
                if (mode < 39) sm86_overlap<Cut,false,true>(j,w,x,a,o,tmp,st,side,start,done);
                else if (mode < 46) sm86_overlap<Cut,true,true>(j,w,x,a,o,tmp,st,side,start,done);
                else sm86_overlap<Cut,false,false>(j,w,x,a,o,tmp,st,side,start,done);
            };
            switch ((mode-32)%7) {
                case 0: divide.template operator()<1>(); break;
                case 1: divide.template operator()<2>(); break;
                case 2: divide.template operator()<3>(); break;
                case 3: divide.template operator()<4>(); break;
                case 4: divide.template operator()<5>(); break;
                case 5: divide.template operator()<6>(); break;
                case 6: divide.template operator()<7>(); break;
            }
        } else if (mode >= 16) {
            switch (mode) {
                case 16: sm86_gu_one<0,8,false><<<516,128,0,st>>>(j,w,x,a); break;
                case 17: sm86_gu_one<1,8,false><<<516,128,0,st>>>(j,w,x,a); break;
                case 18: sm86_gu_one<2,8,false><<<516,128,0,st>>>(j,w,x,a); break;
                case 19: sm86_gu_one<0,6,true><<<516,128,0,st>>>(j,w,x,a); break;
                case 20: sm86_gu_one<1,6,true><<<516,128,0,st>>>(j,w,x,a); break;
                case 21: sm86_gu_one<2,6,true><<<516,128,0,st>>>(j,w,x,a); break;
                case 22: sm86_gu_one<1,6,false><<<516,128,0,st>>>(j,w,x,a); break;
                case 23: sm86_gu_one<1,5,false><<<516,128,0,st>>>(j,w,x,a); break;
                case 24: sm86_gu_one<2,5,true><<<516,128,0,st>>>(j,w,x,a); break;
                case 25: sm86_gu_one<2,8,false,2><<<516,128,0,st>>>(j,w,x,a); break;
                case 26: sm86_gu_one<2,8,false,0><<<516,128,0,st>>>(j,w,x,a); break;
                case 27: sm86_gu_one<2,8,false,3,1><<<516,128,0,st>>>(j,w,x,a); break;
                case 28: sm86_gu_one<2,8,false,3,2><<<516,128,0,st>>>(j,w,x,a); break;
                case 29: sm86_gu_one<2,8,false,3,4><<<516,128,0,st>>>(j,w,x,a); break;
                case 30: sm86_gu_one<2,6,false,3,4><<<516,128,0,st>>>(j,w,x,a); break;
                case 31: sm86_gu_one<2,4,true,3,2><<<516,128,0,st>>>(j,w,x,a); break;
                default: std::abort();
            }
            sm86_down(31, j, c, a, o, m, st);
        } else if (mode >= 5) {
            auto lut = [&]<int Copies>() {
                sm86_gate_groups<true,3,6,true,true,Copies><<<516,128,0,st>>>(paired + l * nj, c, w, x, a, m);
            };
            auto linear = [&]<int Copies>() {
                sm86_gate_groups<true,3,8,false,false,Copies,true><<<516,128,0,st>>>(paired + l * nj, c, w, x, a, m);
            };
            switch (mode) {
                case 5: lut.template operator()<1>(); break;
                case 6: lut.template operator()<2>(); break;
                case 7: lut.template operator()<4>(); break;
                case 8: lut.template operator()<8>(); break;
                case 9: lut.template operator()<16>(); break;
                case 10: linear.template operator()<1>(); break;
                case 11: linear.template operator()<2>(); break;
                case 12: linear.template operator()<4>(); break;
                case 13: linear.template operator()<8>(); break;
                case 14: linear.template operator()<16>(); break;
                case 15: linear.template operator()<32>(); break;
                default: std::abort();
            }
            sm86_down(31, j, c, a, o, m, st);
        } else sm86_grid_launch(mode, j, w, x, a, o, st);
    };
    int n = variants.size();
    std::vector<cudaGraphExec_t> graphs(n);
    std::vector<int> order(n);
    std::vector<unsigned> gold(output), actual(output);
    std::vector<unsigned short> gold_gu(jobs_count * GRP), got_gu(gold_gu.size());
    std::vector<std::vector<float>> results(n);
    for (int j = 0; j < n; ++j) {
        order[j] = j;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < Layers; ++l)
            run(variants[j], l);
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&graphs[j], g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaMemsetAsync(out, 255, output * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(act, j ? 0x51 : 0x69, jobs_count * MAXM * GRP * 2, st));
        CUDA_CHECK(cudaGraphLaunch(graphs[j], st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(actual.data(), out, output * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy2D(got_gu.data(), GRP * 2, act, MAXM * GRP * 2, GRP * 2, jobs_count, cudaMemcpyDeviceToHost));
        if (j == 0) gold_gu = got_gu;
        CHECK(gold_gu == got_gu, "gate output mismatch at mode %d", variants[j]);
        if (j == 0) {
            gold = actual;
            CHECK(std::count(gold.begin(), gold.end(), 0u) < output / 8, "trivial down input");
        }
        for (size_t i = 0; i < output; ++i)
            CHECK(actual[i] == gold[i] && (actual[i] & 0x7fffffff) < 0x7f800000, "dn%d, word %zu: %08x vs %08x",
                  variants[j], i, actual[i], gold[i]);
    }
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::mt19937 gen(3090);
    if (getenv("DN_PROFILE")) {
        for (int j = 0; j < 32; ++j) CUDA_CHECK(cudaGraphLaunch(graphs[0], st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaProfilerStart());
        for (auto g : graphs) CUDA_CHECK(cudaGraphLaunch(g, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaProfilerStop());
    } else {
        constexpr int repeat = 18;
        for (int i = -3; i < 11; ++i) {
            std::shuffle(order.begin(), order.end(), gen);
            for (int j : order) {
                CUDA_CHECK(cudaEventRecord(a, st));
                for (int k = 0; k < repeat; ++k) CUDA_CHECK(cudaGraphLaunch(graphs[j], st));
                CUDA_CHECK(cudaEventRecord(b, st));
                CUDA_CHECK(cudaEventSynchronize(b));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
                if (i >= 0) results[j].push_back(ms * 1000.f / (repeat * Layers));
            }
        }
        for (int j = 0; j < n; ++j) {
            auto& v = results[j];
            std::sort(v.begin(), v.end());
            const int bytes = nj * (GD_Q + GD_S) + 4 * GD_Q + 32 * (GG_Q + GG_S);
            printf("MOE,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.2f\n", m, nj, variants[j], output,
                   v[2], v[5], v[8], bytes / v[5] * .001);
        }
    }
    for (auto g : graphs) CUDA_CHECK(cudaGraphExecDestroy(g));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaFree(jobs));
    CUDA_CHECK(cudaFree(act));
    CUDA_CHECK(cudaFree(weights));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(gw));
    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(paired));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(jw));
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaFree(tmp));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(done));
    CUDA_CHECK(cudaStreamDestroy(side));
    CUDA_CHECK(cudaStreamDestroy(st));
}

}

int main(int argc, char** argv) {
    std::vector<int> variants = {0};
    for (int i = 1; i < argc; ++i) variants.push_back(atoi(argv[i]));
    flash::bench_dn(1, 36, variants);
}
