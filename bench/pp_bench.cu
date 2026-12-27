#include "flash/flash_kernels.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <numeric>
#include <random>

namespace flash {
#ifndef SM86_PP_TIMING
#define SM86_PP_BENCH
#endif
#include "../kernels/prefill/pp_attn.cuh"
#ifndef SM86_PP_TIMING
#include "../kernels/prefill/pp_attn_tile.cuh"
#include "../kernels/prefill/pp_attn_retain.cuh"
#endif
}
using namespace flash;

#ifdef SM86_PP_TIMING
#include <cuda.h>
#include <fstream>
#include <string>
static void loaded(CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    const char* msg;
    cuGetErrorString(rc, &msg);
    fprintf(stderr, "SASS module error %s\n", msg);
    exit(3);
}
#ifdef SM86_PP_LONG
constexpr int Capacity = 524288;
#else
constexpr int Capacity = 262144;
#endif
#elif defined(SM86_PP_LONG)
constexpr int Capacity = 524288;
#else
constexpr int Capacity = 65536;
#endif
constexpr int Rows = 512, Width = Capacity / 4;
constexpr int Bytes = (Capacity + 1024) * NKV * HD;
constexpr int Cols = NQ * (HD + 2);

__global__ void pack_pp_k(const uint4* src, uint4* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 v = src[i];
    dst[i] = make_uint4(__byte_perm(v.x,v.z,0x5140), __byte_perm(v.x,v.z,0x7362),
                        __byte_perm(v.y,v.w,0x5140), __byte_perm(v.y,v.w,0x7362));
}

// Interleave two E4M3 bytes into each halfword, preserving all 16 bits.
// The even number is already in the FP16 bit locations for x / 256.
__global__ void pair_pp(const uint32_t* src, uint32_t* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t x = src[i];
    dst[i] = ((x & 0x007f007fu) << 7) | ((x & 0x00800080u) << 8)
           | ((x & 0x7f007f00u) >> 8) | ((x & 0x80008000u) >> 1);
}

__global__ void fill_pp(float* q, uint8_t* k, uint8_t* v, float* ks, float* vs) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned x = (i * 239881u + 337u) * 0x9e3779b9u;
    x = (x ^ (x >> 15)) * 0x85ebca6bu;
    x = (x ^ (x >> 16)) * 0x97829735u;
    if (i < Rows * (NQ + 4) * HD) q[i] = float(int(x & 16383u) - 8192) * .000244140625f;
    if (i < Bytes / HD) {
        ks[i] = float((x & 255u) + 1) * .000071f;
        vs[i] = float(((x >> 8) & 255u) + 1) * .000066f;
    }
    k[i] = (x & 128u) | ((x >> 8) % 127u);
    v[i] = ((x >> 16) & 128u) | ((x ^ (x >> 13)) % 127u);
}

template<class T> T* alloc_pp(int n) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, sizeof(T) * n));
    CUDA_CHECK(cudaMemset(p, 0, sizeof(T) * n));
    return p;
}

int main(int argc, char** argv) {
    float* q = alloc_pp<float>(Rows * (NQ + 4) * HD);
    auto* k = alloc_pp<uint8_t>(Bytes);
    auto* v = alloc_pp<uint8_t>(Bytes);
    float* ks = alloc_pp<float>(Bytes / HD);
    float* vs = alloc_pp<float>(Bytes / HD);
    int* pos = alloc_pp<int>(1);
    int* base = alloc_pp<int>(Rows);
    int* sel = alloc_pp<int>(Rows * Width);
    int* count = alloc_pp<int>(Rows);
    Xchg xq{};
    xq.done = alloc_pp<unsigned>(1);
    xq.seq = alloc_pp<unsigned>(1);
    Plan plan;
    plan.ngpu = 1;
    plan.q1 = NQ;
    plan.period = plan.own = 512;
    AttnDst d{};
    d.o[0] = alloc_pp<float>(Rows * Cols);
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributeMaxDynamicSharedMemorySize, int(QD_SMEM1)));
    fill_pp<<<Bytes / 256, 256>>>(q, k, v, ks, vs);
    auto* pk = alloc_pp<uint8_t>(Bytes);
    pack_pp_k<<<Bytes / 16 / 256,256>>>((uint4*)k,(uint4*)pk);
    std::mt19937 rng(3090);
    int failures = 0;
#ifdef SM86_PAIR_TEST
    auto* sk = alloc_pp<uint8_t>(Bytes);
    auto* sv = alloc_pp<uint8_t>(Bytes);
    pair_pp<<<Bytes / 4 / 256,256>>>((uint32_t*)pk,(uint32_t*)sk);
    pair_pp<<<Bytes / 4 / 256,256>>>((uint32_t*)v,(uint32_t*)sv);
#endif
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<int> modes{0};
#ifdef SM86_PP_TIMING
    std::vector<CUfunction> functions(argc);
    std::string name;
    const char* symbol = getenv("PP_SYMBOL");
    if (!(std::ifstream(symbol ? symbol : "build/row.symbol") >> name)) return 2;
    const bool retain = name.find("sm86_rowp_retain") != std::string::npos;
    for (int i = 1; i < argc; ++i) {
        CUmodule module;
        loaded(cuModuleLoad(&module, argv[i]));
        loaded(cuModuleGetFunction(&functions[i], module, name.c_str()));
        modes.push_back(i);
    }
#ifdef SM86_PP_LONG
    const std::vector<int> positions{262143,393215,413696,523776};
#else
    const std::vector<int> positions{4097,65024,132097,224512,261632};
#endif
#else
    CUDA_CHECK(cudaFuncSetAttribute(sm86_rowp_retain<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SM86_PP_RETAIN_SMEM<1>)));
    CUDA_CHECK(cudaFuncSetAttribute(sm86_rowp_retain<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SM86_PP_RETAIN_SMEM<2>)));
    CUDA_CHECK(cudaFuncSetAttribute(sm86_rowp_tile,cudaFuncAttributeMaxDynamicSharedMemorySize,int(SM86_PP_TILE_SMEM)));
    std::vector<int> positions{0,1517,2037,4097,8192,15360,32768,65024};
#ifdef SM86_PP_LONG
    positions.insert(positions.end(), {132097,224512,262143,393215,413696,523776});
#endif
    for (int i = 1; i < argc; ++i) modes.push_back(atoi(argv[i]));
    if (argc == 1) for (int i = 1; i <= 5; ++i) modes.push_back(i);
#endif
    const int common = getenv("PP_SHARED") ? atoi(getenv("PP_SHARED")) : 0;
    if (common < 0 || common > 512) return 2;
    int times = getenv("REPS") ? atoi(getenv("REPS")) : 9;
    const int profile_pos = getenv("PP_PROFILE_POS") ? atoi(getenv("PP_PROFILE_POS")) : 65024;
    const char* path = getenv("FLASH_SM86_INDEX_FILE");
    FILE* trace = path ? fopen(path, "rb") : nullptr;
    if (path && !trace) return 2;
    for (size_t it = 0; trace || it < positions.size(); ++it) {
        int s = trace ? 0 : positions[it];
        int m = (s == 4097 || s == 1517 || s == 132097) ? 511 : Rows;
        if (trace) {
            if (!fread(&s, sizeof(int), 1, trace)) {
                if (!it || !feof(trace)) return 2;
                break;
            }
            if (!fread(&m, sizeof(int), 1, trace) || m < 2 || m > Rows || s < 0 || s > Capacity - m) return 2;
        }
        std::vector<int> rb(m, 512), ids(Width * m), n(m), order;
        std::vector<unsigned> got(Cols * m), ref(Cols * m);
        int overlap = 0;
        std::vector<unsigned char> seen(Width);
        int unique = 0;
        for (int r = 0; r < m; ++r) {
            const int visible = (s + r + 1) / 4;
            if (trace) {
                int* row = ids.data() + r * Width;
                n[r] = IDX_TOPB;
                if (fread(row,sizeof(int),IDX_TOPB,trace) != IDX_TOPB) return 2;
                for (int i = 0; i < IDX_TOPB; ++i) {
                    if (row[i] < 0 || row[i] >= visible || (i && row[i] <= row[i-1])) return 2;
                    if (!seen[row[i]]) { ++unique; seen[row[i]] = 1; }
                    if ((r & 1) && std::binary_search(row-Width,row-Width+IDX_TOPB,row[i])) ++overlap;
                }
                continue;
            }
            n[r] = visible > 512 ? (s == 4097 ? 641 : 512 + (r % 19 == 0)) : -1;
            if (s == 393215) n[r] = 641;
            if (n[r] < 0) continue;
            if (!(r & 1) || order.empty()) {
                order.resize(visible);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin() + common, order.end(), rng);
            } else {
                const int identical = s == 15360 ? 510 : s == 32768 ? 0 : 300;
                std::shuffle(order.begin() + std::max(common, identical), order.end(), rng);
            }
            std::copy_n(order.begin(), n[r], ids.begin() + r * Width);
            std::sort(ids.begin() + r * Width, ids.begin() + r * Width + n[r]);
        }
        if (trace) printf("ACCESS,%zu,%d,%d,%d,%d\n",it,s,m,overlap,unique);
        if (getenv("PROFILE") && s != profile_pos) continue;
        CUDA_CHECK(cudaMemcpy(pos, &s, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(base, rb.data(), 4 * m, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sel, ids.data(), 4 * m * Width, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(count, n.data(), 4 * m, cudaMemcpyHostToDevice));
        for (int mode : modes) {
            auto launch = [&] {
#ifdef SM86_PP_TIMING
                if (mode) {
                    KvMap map{};
                    bool q16 = false;
                    int stride = Width;
                    void* args[] = {&q,&k,&v,&ks,&vs,&pos,&d,&plan,&xq,&sel,&count,&stride,&m,&base,&map,&q16};
                    constexpr int smem = 4 * QD_KEYS * 2 * (HD + 16) + 4 * 2 * QD_KEYS * 4;
                    const int stage_bytes = 8 * QD_KEYS * HD + 4 * (NQ / NKV) * HD;
                    loaded(cuLaunchKernel(functions[mode],(m+1)/2,NKV,1,128,1,1,retain ? stage_bytes : smem,0,args,nullptr));
                }
#else
#ifdef SM86_PAIR_TEST
                if (mode >= 24 && mode <= 27)
                    sm86_pp_attention(mode,q,mode == 25 ? k : sk,mode == 24 ? v : sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base,nullptr);
                else
#endif
                if (mode == 28) sm86_rowp_retain<1><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<1>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 29) sm86_rowp_retain<2><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 30) sm86_rowp_retain<1,1><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<1>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 31) sm86_rowp_retain<2,1><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 32) sm86_rowp_retain<1,2><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<1>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 33) sm86_rowp_retain<2,2><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 34) sm86_rowp_retain<1,3><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<1>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 35) sm86_rowp_retain<2,3><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 36) sm86_rowp_retain<1,7><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<1>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 37) sm86_rowp_retain<2,7><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 38) sm86_rowp_retain<2,11><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 39) sm86_rowp_retain<2,15><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 44) sm86_rowp_retain<2,143><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 45) sm86_rowp_retain<2,271><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 46) sm86_rowp_retain<2,399><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 47) sm86_rowp_retain<2,527><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 48) sm86_rowp_retain<2,655><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 49) sm86_rowp_retain<2,783><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 50) sm86_rowp_retain<2,1039><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 51) sm86_rowp_retain<2,1807><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 52) sm86_rowp_retain<2,3087><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 53) sm86_rowp_retain<2,3855><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 57) sm86_rowp_retain<2,12047><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 58) sm86_rowp_retain<2,20239><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 59) sm86_rowp_retain<2,28431><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 72) sm86_rowp_retain<2,93967><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 73) sm86_rowp_retain<2,159503><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 74) sm86_rowp_retain<2,225039><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 75) sm86_rowp_retain<2,290575><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 76) sm86_rowp_retain<2,552719><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 77) sm86_rowp_retain<2,85775><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 78) sm86_rowp_retain<2,151311><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 79) sm86_rowp_retain<2,216847><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 80) sm86_rowp_retain<2,282383><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 81) sm86_rowp_retain<2,544527><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 60) sm86_rowp_retain<2,36623><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 61) sm86_rowp_retain<2,44815><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 62) sm86_rowp_retain<2,53007><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 63) sm86_rowp_retain<2,61199><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 54) sm86_rowp_retain<2,5135><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 55) sm86_rowp_retain<2,5903><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 56) sm86_rowp_retain<2,2831><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 40) sm86_rowp_retain<2,31><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,pk,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 41) sm86_rowp_retain<2,95><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,pk,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
#ifdef SM86_PAIR_TEST
                else if (mode == 42) sm86_rowp_retain<2,63><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 43) sm86_rowp_retain<2,127><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 64) sm86_rowp_retain<2,3967><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 65) sm86_rowp_retain<2,12159><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 66) sm86_rowp_retain<2,20351><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 67) sm86_rowp_retain<2,28543><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 68) sm86_rowp_retain<2,3903><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 69) sm86_rowp_retain<2,12095><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 70) sm86_rowp_retain<2,20287><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
                else if (mode == 71) sm86_rowp_retain<2,28479><<<dim3((m+1)/2, NKV),128,int(SM86_PP_RETAIN_SMEM<2>)>>>(q,sk,sv,ks,vs,pos,d,plan,xq,sel,count,Width,m,base);
#endif
                else if (mode == 23) sm86_pp_attention_tile(q,k,v,ks,vs,pos,d,plan,xq,sel,count,Width,m,base,nullptr);
                else if (mode) sm86_pp_attention(mode, q, mode == 9 || mode == 10 || mode == 21 || mode == 22 ? pk : k, v, ks, vs, pos, d, plan, xq, sel, count, Width, m, base, nullptr);
#endif
                else k_qsa_rowp<<<dim3(NKV, (m + 1) / 2), 128, QD_SMEM1>>>(q, k, v, ks, vs, pos, d, plan, xq, sel, count, Width, m, base, KvMap{}, false);
            };
            CUDA_CHECK(cudaMemset(d.o[0], mode ? 0xdd : 0x77, 4 * m * Cols));
            launch();
            CUDA_CHECK(cudaMemcpy(mode ? got.data() : ref.data(), d.o[0], 4 * m * Cols, cudaMemcpyDeviceToHost));
            if (mode && got != ref) {
                const int i = std::mismatch(got.begin(), got.end(), ref.begin()).first - got.begin();
                printf("BAD mode=%d pos=%d row=%d head=%d col=%d actual=%08x ref=%08x\n",
                        mode, s, i / Cols, (i / (HD + 2)) % NQ, i % (HD + 2), got[i], ref[i]);
                failures++;
                continue;
            }
            if (getenv("PROFILE") && s == profile_pos) CUDA_CHECK(cudaProfilerStart());
            std::vector<float> us;
            for (int r = -2; r < times; ++r) {
                CUDA_CHECK(cudaEventRecord(a));
                launch();
                CUDA_CHECK(cudaEventRecord(b));
                CUDA_CHECK(cudaEventSynchronize(b));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
                if (r >= 0) us.push_back(ms * 1000.f);
            }
            if (getenv("PROFILE") && s == profile_pos) CUDA_CHECK(cudaProfilerStop());
            std::sort(us.begin(), us.end());
            printf("PAIR,%d,%d,%d,%d,%.3f\n", s, m, mode, Cols * m, us[times / 2]);
        }
    }
    if (trace) fclose(trace);
    CUDA_CHECK(cudaDeviceReset());
    return failures != 0;
}
