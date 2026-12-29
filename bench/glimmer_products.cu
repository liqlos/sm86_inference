// QEngine 2.7.1 Glimmer. Use -Isrc/models/glimmer, -O3 -std=c++20 -use_fast_math -arch=sm_86.
// Without arguments, screen tile shapes and locality. Pass "extra" for the second set of shapes.
// The first launch in each group follows the native dispatch. Compare full words before timing.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "config.h"
#include "kernels/prefill_chunk.cuh"
#include "kernels/prefill_products.cuh"
#include "kernels/step_products.cuh"
#define GL_ROUND_PRODUCTS_ONLY
#include "kernels/step_round.cuh"

using namespace gl;

static void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        exit(2);
    }
}
template<class T> T* alloc(size_t n) {
    T* p;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

__device__ unsigned mix(unsigned i) {
    i ^= i >> 16; i *= 0x7feb352d; i ^= i >> 15; i *= 0x846ca68b;
    return i ^ (i >> 16);
}
__global__ void init(unsigned* w, int len, uint2* sc, int8_t* x, int k, float* sums, float* scales, float* grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) w[i] = mix(i + 9);
    if (i < len / 64) sc[i] = make_uint2(0xc8003c00u | (mix(i) & 1023), 0xc8003c00u | (mix(i + 17) & 1023));
    if (i < 2048) scales[i] = 0.5f + (i & 7) * 0.125f;
    if (i < 2 * FFN) grid[i] = 1.f / 256;
    if (i < 2048 * (k / GRP)) {
        int sum = 0;
        for (int j = 0; j < GRP; ++j) {
            int q = int(mix(i * GRP + j) % 255) - 127;
            x[i * GRP + j] = q;
            sum += q;
        }
        sums[(i % (k / GRP)) * 2048 + i / (k / GRP)] = sum;
    }
}
__global__ void compare(const unsigned* a, const unsigned* b, int nw, unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nw && a[i] != b[i]) atomicAdd(errors, 1u);
}

static constexpr int maxW = FFN * HID / 4;
static constexpr int maxY = FFN * 2048 / 2;
static constexpr int nctr = 4096;
static int sms;
static unsigned *w, *y, *ref, *ctr, *bad;
static uint4* ws;
static uint2* sc;
static float *sums, *scales, *grid;
static int8_t* q;
static Mat m;
static Act x;
static int ld;

struct Trial {
    const char* name;
    std::function<void()> launch;
};
static std::vector<Trial> tests;
static float* amax() { return reinterpret_cast<float*>(y + maxY); }
template<int E, int R, int T, int RW, int TW>
static void pf(const char* name) {
    using P = PfShape<R,T,RW,TW>;
    auto* k = k_prefill<R,T,RW,TW,E>;
    ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    auto plan = pf_plan<R,T,RW,TW>(m.N, m.K, x.T, sms, std::max(1, (3 << 20) / (P::ROWS * m.K / 2)));
    tests.push_back({name, [=]{k<<<sms,P::TH,P::SMEM>>>(m,x,y,ld,plan,ctr,ws,amax());}});
}

template<int T, int E=E_BF> static void verify(const char* name, int warps) {
    tests.push_back({name, [=]{k_verify_t<T,E><<<m.N / 16, warps * 32>>>(m,x,y,ld,amax());}});
}

template<int T, int TW, bool HW = false, int E=E_BF, int MR=1, int CW=4> static void rd(const char* name, int depth=2) {
    using P = RdShape<MR,T,8,CW,8*TW>;
    auto* k = k_round<MR,T,8,CW,E,0,false,TW,true,HW>;
    ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    RoundP p;
    p.depth = depth;
    tests.push_back({name, [=]{k<<<sms,P::TH,P::SMEM>>>(m,x,y,ld,amax(),p);}});
}
template<int E,int K> static void chunk(const char* name, int stay) {
    using P = ChunkShape<4,4,4,2>;
    auto* k = k_chunk<4,4,4,2,E,K>;
    ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    auto p = chunk_plan<4,4,4,2>(m.N,K,x.T,sms);
    if (stay) p.stay = stay;
    tests.push_back({name, [=]{k<<<sms,P::TH,P::SMEM>>>(m,x,y,ld,p,ctr,ws,amax());}});
}
template<int E,int K> static void locality() {
    chunk<E,K>("stock",0);
    chunk<E,K>("stay2",2);
    chunk<E,K>("stay3",3);
    chunk<E,K>("stay5",5);
    chunk<E,K>("stay10",10);
    chunk<E,K>("stay16",16);
    chunk<E,K>("all",65536);
}

static void run() {
    const int nw = x.T * ld / 2;
    const int iters = x.T > 1024 ? 3 : x.T > 128 ? 6 : 32;
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start)); ck(cudaEventCreate(&end));
    ck(cudaMemset(bad, 0, 4));
    for (auto& t : tests) {
        ck(cudaMemset(y, &t == &tests.front() ? 0 : 0xcd, 4 * nw));
        ck(cudaMemset(amax(), 0, 2048 * 4));
        t.launch();
        ck(cudaGetLastError());
        if (&t == &tests.front()) {
            ck(cudaMemcpy(ref, y, 4 * nw, cudaMemcpyDeviceToDevice));
            ck(cudaMemcpy(ref + maxY, amax(), x.T * 4, cudaMemcpyDeviceToDevice));
        } else {
            compare<<<(nw+255)/256,256>>>(ref, y, nw, bad);
            compare<<<(x.T+255)/256,256>>>(ref+maxY, y+maxY, x.T, bad);
        }
        unsigned failures;
        ck(cudaMemcpy(&failures, bad, 4, cudaMemcpyDeviceToHost));
        if (failures) {
            fprintf(stderr, "mismatch: %s N=%d K=%d T=%d (%u words)\n", t.name, m.N, m.K, x.T, failures);
            exit(3);
        }
    }
    std::mt19937 rng(83);
    for (int r=0; r<8; ++r) {
        std::shuffle(tests.begin(), tests.end(), rng);
        for (auto& t : tests) {
            t.launch();
            ck(cudaEventRecord(start));
            for (int i=0; i<iters; ++i) t.launch();
            ck(cudaEventRecord(end));
            ck(cudaEventSynchronize(end));
            float ms;
            ck(cudaEventElapsedTime(&ms, start, end));
            if (r) printf("%d,%d,%d,%s,%d,%d,%.4f\n",m.N,m.K,x.T,t.name,r,iters,ms*1000/iters);
        }
    }
    ck(cudaEventDestroy(start)); ck(cudaEventDestroy(end));
    fflush(stdout);
    tests.clear();
}

template<int T> static void gate_trials() {
    if constexpr (T <= 4) {
        verify<T,E_GLU>("v1",1); verify<T,E_GLU>("v2",2); verify<T,E_GLU>("v4",4);
    }
    if constexpr (T < 8) {
        if constexpr (T >= 4) pf<E_GLU,2,T,8,1>("mr2");
        pf<E_GLU,1,T,10,1>("10w");
        pf<E_GLU,1,T,12,1>("12w");
    }
    rd<T,1,false,E_GLU,1,4>("round1");
    rd<T,2,false,E_GLU,1,4>("round2");
    rd<T,1,false,E_GLU,2,2>("round_m2",3);
    rd<T,2,false,E_GLU,2,2>("round_m2w",3);
}
static void explore(int n, int t) {
    if (n == 2*FFN) {
        if (t == 16) { pf<E_GLU,2,2,8,1>("stock"); gate_trials<2>(); }
        if (t == 24) { pf<E_GLU,2,3,8,1>("stock"); gate_trials<3>(); }
        if (t == 32) { pf<E_GLU,2,2,8,2>("stock"); gate_trials<4>(); }
        if (t == 48) { pf<E_GLU,2,3,8,2>("stock"); gate_trials<6>(); }
        if (t == 64) {
            pf<E_GLU,2,8,8,1>("stock");
            rd<8,2,false,E_GLU,1,2>("r8",4);
            chunk<E_GLU,HID>("chunk64",0);
        }
    } else if (t==16) {
        if (n == RAW) pf<E_BF,1,2,8,1>("stock");
        else verify<2>("stock",4);
        verify<2>("v1",1); verify<2>("v2",2); verify<2>("v3",3);
        verify<2>("v5",5); verify<2>("v6",6); verify<2>("v7",7);
        rd<2,2,true>("r2h");
    } else if (t==48) {
        if (n == HID) pf<E_BF,2,3,8,2>("stock");
        else if (n == RAW) pf<E_BF,1,6,8,1>("stock");
        else pf<E_BF,1,3,6,2>("stock");
        rd<6,1>("r1"); rd<6,2>("r2"); rd<6,2,true>("r2h");
        rd<6,2,true,E_BF,1,2>("r2h_c2",4);
    } else if (t==64) {
        if (n == HID) { pf<E_BF,2,8,8,1>("stock"); chunk<E_BF,FFN>("chunk64",0); }
        else if (n == RAW) { pf<E_BF,2,4,4,2>("stock"); chunk<E_BF,HID>("chunk64",0); }
        else { pf<E_BF,1,4,6,2>("stock"); chunk<E_BF,4096>("chunk64",0); }
        rd<8,1,false,E_BF,1,2>("r1",4);
        rd<8,2,false,E_BF,1,2>("r2",4);
        rd<8,2,true,E_BF,1,2>("r2h",4);
    }
}

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "extra"))) {
        fprintf(stderr, "usage: %s [extra]\n", argv[0]);
        return 1;
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0));
    sms = prop.multiProcessorCount;
    if (prop.major != 8 || prop.minor != 6 || sms != 82) return 4;
    w=alloc<unsigned>(maxW); sc=alloc<uint2>(maxW/64); grid=alloc<float>(2*FFN);
    q=alloc<int8_t>(2048*FFN); sums=alloc<float>(2048*(FFN/GRP)); scales=alloc<float>(2048);
    y=alloc<unsigned>(maxY+2048); ref=alloc<unsigned>(maxY+2048);
    ctr=alloc<unsigned>(nctr); bad=alloc<unsigned>(1); ws=alloc<uint4>(PF_WS/16);
    printf("N,K,T,variant,repeat,launches,us\n");
    // gate/up, down, QKV with gate, output projection. 4096 denotes the input width of o.
    for (int n : {2*FFN, HID, RAW, 4096}) {
        const int k = n == HID ? FFN : n == 4096 ? 4096 : HID;
        init<<<(maxW+255)/256,256>>>(w,maxW,sc,q,k,sums,scales,grid);
        m = {reinterpret_cast<uint4*>(w), sc, grid, n == 4096 ? HID : n, k};
        ld = n == 2*FFN ? FFN : m.N;
        for (int t : {16,24,32,48,64,512,2048}) {
            x = {q,sums,2048,nullptr,scales,t};
            if (argc > 1) {
                explore(n,t);
                if (!tests.empty()) run();
                continue;
            }
            if (t >= 512) {
                if (n == 2*FFN) locality<E_GLU,HID>();
                else if (n == HID) locality<E_BF,FFN>();
                else if (n == RAW) locality<E_BF,HID>();
                else locality<E_BF,4096>();
            } else if (n == 2*FFN) {
                if (t == 16) {
                    pf<E_GLU,2,2,8,1>("stock"); pf<E_GLU,1,2,16,1>("16w"); pf<E_GLU,1,2,8,1>("128r");
                } else if (t == 24) {
                    pf<E_GLU,2,3,8,1>("stock"); pf<E_GLU,1,3,16,1>("16w"); pf<E_GLU,1,3,8,1>("128r");
                } else if (t == 32) {
                    pf<E_GLU,2,2,8,2>("stock"); pf<E_GLU,2,4,8,1>("8w"); pf<E_GLU,1,4,16,1>("16w");
                } else if (t == 48) {
                    pf<E_GLU,2,3,8,2>("stock"); pf<E_GLU,2,6,8,1>("8w"); pf<E_GLU,1,6,16,1>("16w");
                } else {
                    pf<E_GLU,2,8,8,1>("stock"); pf<E_GLU,2,4,8,2>("16w"); pf<E_GLU,1,8,16,1>("16x1");
                }
            } else if (t == 16) {
                if (n == RAW) pf<E_BF,1,2,8,1>("stock");
                else verify<2>("stock",4);
                verify<2>("v2",2); verify<2>("v8",8);
                rd<2,1>("r1"); rd<2,2>("r2");
                pf<E_BF,1,2,16,1>("pf16");
            } else if (t <= 32) {
                if (t == 24) {
                    if (n == RAW) rd<3,1>("stock");
                    else rd<3,2>("stock");
                    pf<E_BF,1,3,8,1>("pf8"); pf<E_BF,1,3,16,1>("pf16");
                } else {
                    if (n == RAW) rd<4,1>("stock");
                    else rd<4,2,true>("stock");
                    pf<E_BF,1,4,8,1>("pf8"); pf<E_BF,1,4,16,1>("pf16");
                }
            } else if (t == 48) {
                if (n == HID) pf<E_BF,2,3,8,2>("stock");
                else if (n == RAW) pf<E_BF,1,6,8,1>("stock");
                else pf<E_BF,1,3,6,2>("stock");
                pf<E_BF,1,6,16,1>("16w"); pf<E_BF,2,6,8,1>("8w"); pf<E_BF,1,3,8,2>("8x2");
            } else {
                if (n == HID) pf<E_BF,2,8,8,1>("stock");
                else if (n == RAW) pf<E_BF,2,4,4,2>("stock");
                else pf<E_BF,1,4,6,2>("stock");
                pf<E_BF,1,8,16,1>("16w"); pf<E_BF,2,4,8,2>("8x2"); pf<E_BF,1,4,8,2>("128r");
            }
            run();
        }
    }
}
