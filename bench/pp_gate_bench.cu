#include "flash/flash_pfq.cuh"
#define SM86_GATE_PROBE
#include "../kernels/prefill/pp_gu.cuh"
#include "../kernels/prefill/pp_gate_next.cuh"
#include "../kernels/prefill/pp_gate_deep.cuh"
#include "../kernels/prefill/pp_kf_tile2.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <random>
#include <vector>

using namespace flash;

static constexpr int NW = (NE + 1) * NGRP;
static constexpr int Rec = GG_Q + GG_S;
static constexpr int Slack = SH8_GQ - GG_Q;

__global__ void init_gate(char* records, int8_t* data, int B) {
    const int idx = blockIdx.x, t = threadIdx.x;
    const bool s8 = idx >= NE * NGRP;
    const int nr = s8 ? SH8_GQ : GG_Q;
    char* base = records + idx * Rec + (s8 ? (idx - NE * NGRP) * Slack : 0);
    unsigned seed = (idx * 397 + t * 19 + 673u) * 19911991u;
    for (int i = t; i < nr / 16; i += 256) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        reinterpret_cast<uint4*>(base)[i] = make_uint4(seed, ~seed, seed ^ (seed << 17), seed * 135943u);
    }
    for (int i = t; i < GG_S / 2; i += 256) {
        float z = .0001f * (1 + (i + idx) % 23);
        if (s8) reinterpret_cast<bf16*>(base + nr)[i] = __float2bfloat16(z);
        else reinterpret_cast<__half*>(base + nr)[i] = __float2half(z);
    }
    for (int r = idx; r < B; r += NW) {
        int8_t* row = data + r * XQ_LD;
        for (int i = t; i < H / 4; i += 256) reinterpret_cast<unsigned*>(row)[i] = seed * (173 + i + 13 * r);
        if (t < H / 64) {
            float s = q_scale((t + r % 12 + 1) * .011f);
            reinterpret_cast<float2*>(row + H)[t] = make_float2(s, -s * kQMagic);
        }
    }
}

__global__ void shuffle_kf(char* records, bool inverse, int* bad) {
    const int idx = blockIdx.x, t = threadIdx.x;
    auto* p = reinterpret_cast<uint32_t*>(records + idx * Rec);
    for (int i = t; i < GG_Q / 4; i += blockDim.x) {
        const uint32_t w = p[i];
        uint32_t x = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) {
            const int b = (a & 3) * 2 + (a >> 2);
            const int src = inverse ? b : a, dst = inverse ? a : b;
            x |= ((w >> (src * 4)) & 7u) << (dst * 4);
            x |= ((w >> ((src & 3) * 8 + (src < 4 ? 7 : 3))) & 1u) << ((dst & 3) * 8 + (dst < 4 ? 7 : 3));
        }
        p[i] = x;
        const unsigned old = inverse ? x : w, next = inverse ? w : x;
        unsigned ref[6], v[6];
        xh_dequant_kf(old,ref);
        sm86_kf_direct_half(next,v);
        q_kf_word(old,ref[4],ref[5]);
        sm86_kf_reg<29>(next,v[4],v[5]);
#pragma unroll
        for (int j = 0; j < 6; ++j) if (ref[j] != v[j]) atomicExch(bad,1);
    }
}

__global__ void check_gate(const unsigned* ref, const unsigned* got, int* wrong, int NA) {
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < NA * 34; j += gridDim.x * blockDim.x) {
        int k = j / 34 * 64 + j % 34;
        if (ref[k] != got[k] && atomicAdd(wrong, 1) == 0)
            printf("word %d: %08x != %08x\n", k, ref[k], got[k]);
    }
}

template<typename T> T* allocate_gate(int count) {
    T* p; CUDA_CHECK(cudaMalloc(&p, (size_t)count * sizeof(T))); return p;
}

int main(int argc, char** argv) {
    int B = getenv("GATE_ROWS") ? atoi(getenv("GATE_ROWS")) : 4096;
    if (B < 1 || B > 4096) return 2;
    int NI = (TOPK + 1) * B, NA = NI * NGRP;
    char* weights = allocate_gate<char>(NW * Rec + NGRP * Slack);
    int8_t* xq = allocate_gate<int8_t>(B * XQ_LD);
    float2* xs = reinterpret_cast<float2*>(xq + H);
    init_gate<<<NW, 256>>>(weights, xq, B);
    int *tl = allocate_gate<int>(NI), *nj = allocate_gate<int>(1), *bad = allocate_gate<int>(1);
    float* wl = allocate_gate<float>(NI);
    __half *ref = allocate_gate<__half>(NA * GRP), *out = allocate_gate<__half>(NA * GRP);
    std::vector<int> tokens;
    std::vector<float> coeff;
    std::vector<PfJob> work;
    std::mt19937 g(3090);
    std::vector<std::vector<int>> rows(NE + 1);
    std::vector<double> pop;
    for (int i = 0; i < NE; ++i) pop.push_back(1.0 / (8 + i));
    std::discrete_distribution<int> dist(pop.begin(),pop.end());
    for (int r = 0; r < B; ++r) {
        for (int a = 0; a < TOPK;) {
            int e = dist(g);
            if (rows[e].empty() || rows[e].back() != r) {
                rows[e].push_back(r);
                ++a;
            }
        }
        rows[NE].push_back(r);
    }
    int aoff = 0;
    for (int e = 0; e <= NE; ++e) {
        std::shuffle(rows[e].begin(), rows[e].end(), g);
        int start = tokens.size();
        for (int t : rows[e]) {
            tokens.push_back(t);
            coeff.push_back((float)(g() % 256 + 1) / 273);
        }
        for (int j = 0; j < (int)rows[e].size(); j += 64) {
            const int count = std::min(64, int(rows[e].size()) - j);
            for (int q = 0; q < NGRP; ++q) {
                const char* base = weights + (e * NGRP + q) * Rec + (e == NE ? q * Slack : 0);
                PfJob job{};
                job.w.gq = reinterpret_cast<const uint4*>(base + int(e == NE));
                job.w.gs = reinterpret_cast<const __half*>(base + (e == NE ? SH8_GQ : GG_Q));
                job.n = count; job.off = start + j; job.aoff = aoff;
                work.push_back(job);
                aoff += count;
            }
        }
    }
    if (aoff != NA || tokens.size() != NI) return 2;
    int n = work.size(), blocks = (NA + 63) / 64 + NW;
    int hist[8] = {};
    for (const auto& j : work)
        if (!(reinterpret_cast<uintptr_t>(j.w.gq) & 1)) ++hist[(j.n-1)/8];
    printf("BINS,%d", B);
    for (int v : hist) printf(",%d", v);
    printf("\n");
    PfJob* jobs = allocate_gate<PfJob>(n);
    CUDA_CHECK(cudaMemcpy(tl,tokens.data(),NI * sizeof(int),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wl,coeff.data(),NI * sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nj,&n,sizeof(int),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(jobs,work.data(),n*sizeof(PfJob),cudaMemcpyHostToDevice));
    auto run = [&](int mode, __half* act) {
        if (!mode) {
            k_moe_gu_q<64,2,false,true,5><<<blocks,256>>>(jobs,nj,tl,wl,xq,xs,act);
            k_act_to_q<<<(NA*8+255)/256,256>>>(act,NA);
        } else if (mode == 10) sm86_prefill_gate_next(mode,blocks,jobs,nj,tl,wl,xq,xs,act,nullptr);
        else if (mode == 21 || mode == 22) sm86_prefill_gate_deep(mode-20,blocks,jobs,nj,tl,wl,xq,xs,act,nullptr);
        else if (mode >= 23 && mode <= 25) sm86_prefill_kft2(mode-22,blocks,jobs,nj,tl,wl,xq,xs,act,nullptr);
        else sm86_prefill_gate(mode,blocks,jobs,nj,tl,wl,xq,xs,act,nullptr);
    };
    run(0,ref);
    cudaEvent_t a,b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    int rc = 0;
    bool packed = false;
    for (int i = 1; i < argc; ++i) {
        int mode = atoi(argv[i]);
        if (packed != (mode >= 29 && mode <= 32)) {
            CUDA_CHECK(cudaMemset(bad,0,sizeof(int)));
            shuffle_kf<<<NE * NGRP,256>>>(weights, packed, bad);
            int errors;
            CUDA_CHECK(cudaMemcpy(&errors,bad,sizeof(int),cudaMemcpyDeviceToHost));
            if (errors) { fprintf(stderr, "KF4 bit layout mismatch\n"); return 2; }
            packed = !packed;
        }
        CUDA_CHECK(cudaMemset(out,0x55,NA*GRP*2));
        run(mode,out);
        CUDA_CHECK(cudaMemset(bad,0,sizeof(int)));
        check_gate<<<512,256>>>((unsigned*)ref,(unsigned*)out,bad,NA);
        int errors;
        CUDA_CHECK(cudaMemcpy(&errors,bad,sizeof(int),cudaMemcpyDeviceToHost));
        if (errors) rc = 1;
        if (getenv("GATE_PROFILE")) {
            CUDA_CHECK(cudaProfilerStart());
            run(mode,out);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaProfilerStop());
        }
        std::vector<float> samples;
        for (int j = 0; j < 28; ++j) {
            CUDA_CHECK(cudaEventRecord(a));
            run(mode,out);
            CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
            float t; CUDA_CHECK(cudaEventElapsedTime(&t,a,b));
            if (j >= 5) samples.push_back(t*1000);
        }
        std::sort(samples.begin(),samples.end());
        printf("GATE,%d,%d,%d,%d,%.2f,%.2f,%.2f\n",mode,n,NA,errors,samples[5],samples[11],samples[17]);
    }
    return rc;
}
