#include "flash/flash_kernels.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include <fstream>

namespace flash {
#include "../kernels/attention/qsa_pipe.cuh"
#include "../kernels/attention/qsa_cohort.cuh"
}

using namespace flash;
constexpr int splits = 8, capacity = 524288;
constexpr int words = NQ * (HD + 2), kv_words = capacity * NKV * HD;
constexpr int width = 1024;

__global__ void init_decode(float* q, uint8_t* k, uint8_t* v, float* ks, float* vs) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned a = (i * 239881u + 337u) * 0x9e3779b9u;
    a = (a ^ (a >> 15)) * 0x85ebca6bu;
    a = (a ^ (a >> 16)) * 0x97829735u;
    if (i < (NQ + 4) * HD) q[i] = float(int(a & 16383u) - 8192) * 0.000244140625f;
    if (i < capacity * NKV) {
        ks[i] = float((a & 255u) + 1) * 0.000071f;
        vs[i] = float(((a >> 8) & 255u) + 1) * 0.000066f;
    }
    k[i] = (a & 128u) | ((a >> 8) % 127u);
    v[i] = ((a >> 16) & 128u) | ((a ^ (a >> 13)) % 127u);
}

__global__ void qd_pair(const uint8_t* k, const uint8_t* v, uint8_t* pk, uint8_t* pv) {
    const unsigned base = blockIdx.x * HD;
    const unsigned d = threadIdx.x;
    sm86_write_pair(pk + base, d, k[base + d], true);
    sm86_write_pair(pv + base, d, v[base + d], false);
}

__global__ void qd_roundtrip(unsigned* errors) {
    __shared__ __align__(16) uint8_t row[2][HD];
    const unsigned d = threadIdx.x;
    for (int b = 0; b < 2; ++b) {
        const bool key = b == 0;
        const unsigned side = key ? (d >> 3) & 1 : d & 1;
        const unsigned i = blockIdx.x * (HD/2) + (key ? (d >> 4) * 8 + d % 8 : d >> 1);
        const unsigned byte = (i >> (8 * (side ^ blockIdx.y))) & 255;
        sm86_write_pair(row[b],d,byte,key);
        __syncthreads();
        const uint4 a = reinterpret_cast<const uint4*>(row[b])[d / 16];
        unsigned out[8];
        if (key) sm86_kv_half<true>(a,out);
        else sm86_kv_half<false>(a,out);
        const unsigned result = out[(d & 15)/2] >> (16*(d&1)) & 65535;
        const unsigned expected = ((byte & 127) << 7) | ((byte & 128) << 8);
        if (result != expected) atomicAdd(errors,1);
    }
}

template<class T> static T* alloc(size_t n, const T* data = nullptr) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    if (data) CUDA_CHECK(cudaMemcpy(p, data, n * sizeof(T), cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

int main(int argc, char** argv) {
    std::vector<int> modes{0};
    const bool patch = getenv("SM86_QD_SASS") != nullptr;
    for (int i = 1; i < argc; i++) modes.push_back(patch ? i : atoi(argv[i]));
    std::vector<int> ends, counts, indices;
    auto append = [&](int end, int n) {
        ends.push_back(end);
        counts.push_back(n);
        indices.resize(indices.size() + width, -1);
        return indices.data() + indices.size() - width;
    };
    for (int n : {1, 3, 15, 16, 17, 65, 127, 511, 512, 513, 1023, 2047, 2048, 2049, 2051, 4096})
        append(n - 1, -1);
    for (int n : {512, 513, 528, 561, 641, 945, 1024})
        for (int extra = 0; extra < 4; ++extra) {
            int* row = append(410476 - 1 + extra, n);
            for (int i = 0; i < n; ++i) row[i] = i * 99;
        }
    const int synthetic = ends.size();
    const char* path = getenv("FLASH_SM86_INDEX_FILE");
    if (path) {
        FILE* f = fopen(path, "rb");
        if (!f) return 2;
        int s, m;
        while (fread(&s, sizeof(int), 1, f)) {
            if (!fread(&m, sizeof(int), 1, f) || m < 2 || m > 4096 || s < 0 || s > capacity - m) return 2;
            const int pick = (int(ends.size()) * 127) % m;
            if (fseek(f, pick * IDX_TOPB * sizeof(int), SEEK_CUR)) return 2;
            int* row = append(s + pick, IDX_TOPB);
            if (fread(row, sizeof(int), IDX_TOPB, f) != IDX_TOPB) return 2;
            for (int i = 0; i < IDX_TOPB; ++i)
                if (row[i] < 0 || row[i] >= (s + pick + 1) / IDX_R || (i && row[i] <= row[i-1])) return 2;
            if (fseek(f, (m - 1 - pick) * IDX_TOPB * sizeof(int), SEEK_CUR)) return 2;
        }
        if (!feof(f) || ends.size() == synthetic) return 2;
        fclose(f);
    }
    const int size = ends.size();
    int* pos = alloc<int>(size, ends.data());
    int* nsel = alloc<int>(size, counts.data());
    int* sel = alloc<int>(indices.size(), indices.data());
    float* q = alloc<float>((NQ + 4) * HD);
    auto* k = alloc<uint8_t>(kv_words);
    auto* v = alloc<uint8_t>(kv_words);
    float* ks = alloc<float>(kv_words / HD);
    float* vs = alloc<float>(kv_words / HD);
    Xchg xq{};
    xq.done = alloc<unsigned>(1);
    xq.seq = alloc<unsigned>(1);
    Xchg xc{};
    xc.done = alloc<unsigned>(1);
    xc.seq = alloc<unsigned>(1);
    bf16* out = alloc<bf16>(NQ * HD);
    AttnDst stage{};
    for (auto& o : stage.o) o = alloc<float>(words*4);
    Plan plan{};
    plan.ngpu = 1;
    plan.q1 = NQ;
    plan.period = plan.own = 512;
    AttnDst d{};
    float* data = alloc<float>(words * splits);
    for (int i = 0; i < splits; ++i) d.o[i] = data + i * words;
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    init_decode<<<kv_words / 256, 256>>>(q, k, v, ks, vs);
    uint8_t *pk = nullptr, *pv = nullptr;
    if (!patch && *std::max_element(modes.begin(),modes.end()) >= 25) {
        unsigned* errors = alloc<unsigned>(1);
        qd_roundtrip<<<dim3(512,2),HD>>>(errors);
        unsigned n = 0;
        CUDA_CHECK(cudaMemcpy(&n,errors,sizeof(n),cudaMemcpyDeviceToHost));
        printf("PAIRS 65536 errors=%u\n",n);
        if (n) return 5;
        pk = alloc<uint8_t>(kv_words);
        pv = alloc<uint8_t>(kv_words);
        qd_pair<<<kv_words / HD, HD>>>(k,v,pk,pv);
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CUfunction> function(argc);
    if (patch) {
        std::string name;
        if (!(std::ifstream("build/qd.symbol") >> name)) return 3;
        for (int i = 1; i < argc; ++i) {
            CUmodule module;
            if (cuModuleLoad(&module, argv[i]) != CUDA_SUCCESS ||
                cuModuleGetFunction(&function[i], module, name.c_str()) != CUDA_SUCCESS) return 3;
        }
    }
    auto run = [&](int mode, int i, bool check = false) {
        const int* mask = sel + width * i;
        if (mode == 0) {
            k_qsa_dec<false><<<dim3(NKV, 1, splits), 128, QD_SMEM, stream>>>(q, k, v, ks, vs, pos + i, d, plan,
                            xq, mask, nsel + i, width);
        } else if (patch && mode) {
            int *here = pos + i, *count = nsel + i, *none = nullptr;
            const int* local = mask;
            void* args[] = {&q,&k,&v,&ks,&vs,&here,&stage,&xq,&local,&count,&none,&none};
            if (cuLaunchKernel(function[mode],NKV,4,8,160,1,1,0,stream,args,nullptr) != CUDA_SUCCESS) exit(4);
            if (check) sm86_qd_end<2,false><<<dim3(NQ,4),256,0,stream>>>(stage,d,nullptr,nullptr,xc);
            sm86_qd_end<2,true,true><<<dim3(NQ,4),256,0,stream>>>(stage,AttnDst{},q,out,xc);
            return;
        } else if (mode >= 9) {
            auto tile = mode == 17 ? sm86_qd_tiles<1,4> : mode == 18 ? sm86_qd_tiles<1,5> :
                        mode == 19 ? sm86_qd_tiles<3,4> : mode == 20 ? sm86_qd_tiles<3,5> :
                        mode == 21 ? sm86_qd_tiles<5,4> : mode == 22 ? sm86_qd_tiles<5,5> :
                        mode == 23 ? sm86_qd_tiles<7,4> : mode == 24 ? sm86_qd_tiles<7,5> :
                        mode == 25 ? sm86_qd_tiles<15,4> : mode == 26 ? sm86_qd_tiles<15,5> :
                        mode >= 13 ? sm86_qd_tiles<0,5> : sm86_qd_tiles<0>;
            const int nw = mode > 16 ? (mode % 2 ? 4 : 5) : (mode >= 13 ? 5 : 4);
            tile<<<dim3(NKV,4,8),nw*32,0,stream>>>(q,mode >= 25 ? pk : k,mode >= 25 ? pv : v,ks,vs,pos+i,stage,xq,mask,nsel+i,nullptr,nullptr);
            if (check) sm86_qd_end<2,false><<<dim3(NQ,4),256,0,stream>>>(stage,d,nullptr,nullptr,xc);
            if (mode > 16) {
                sm86_qd_end<2,true,true><<<dim3(NQ,4),256,0,stream>>>(stage,AttnDst{},q,out,xc);
                return;
            }
            if (mode >= 13) mode -= 4;
            auto end = mode == 9 ? sm86_qd_end<1,true> : mode == 10 ? sm86_qd_end<2,true> :
                       mode == 11 ? sm86_qd_end<4,true> : sm86_qd_end<8,true>;
            end<<<dim3(NQ,8>>(mode-9)),256,0,stream>>>(stage,AttnDst{},q,out,xc);
        } else {
            auto fn = mode == 4 ? sm86_k_qsa_pipe<0> :
                      mode == 5 ? sm86_k_qsa_pipe<1> :
                      mode == 6 ? sm86_k_qsa_pipe<3> :
                      mode == 7 ? sm86_k_qsa_pipe<5> :
                      mode == 8 ? sm86_k_qsa_pipe<7> : nullptr;
            if (!fn) exit(3);
            fn<<<dim3(NKV, 1, splits), 128, QD_PIPE_SMEM, stream>>>(q, k, v, ks, vs, pos + i, d, plan,
                      xq, mask, nsel + i, width, nullptr, nullptr, KvMap());
        }
        if (mode < 9) k_attn_mcomb1<<<dim3(NQ,1),HD,0,stream>>>(d,8,1,q,NQ*HD,out,NQ*HD,xc,plan,0,false);
    };
    std::vector<unsigned> gold(words * splits), got(words * splits);
    gold.resize(gold.size()+NQ*HD/2);
    got.resize(gold.size());
    int failures = 0;
    if (!getenv("PROFILE")) {
        for (int i = 0; i < size; ++i) {
            for (int mode : modes) {
                CUDA_CHECK(cudaMemsetAsync(data, mode ? 0xaa : 0xbb, 4 * words * splits, stream));
                run(mode, i, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(mode ? got.data() : gold.data(), data, 4 * words * splits, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy((mode ? got.data() : gold.data()) + words*splits, out, NQ*HD*2, cudaMemcpyDeviceToHost));
                if (!mode || gold == got) continue;
                int first = std::mismatch(gold.begin(), gold.end(), got.begin()).first - gold.begin();
                if (failures++ < 8) printf("DIFF size=%d n=%d mode=%d idx=%d ref=%08x got=%08x\n",
                                        ends[i]+1, counts[i], mode, first, gold[first], got[first]);
            }
        }
        unsigned seq, done;
        CUDA_CHECK(cudaMemcpy(&seq,xc.seq,sizeof(seq),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&done,xc.done,sizeof(done),cudaMemcpyDeviceToHost));
        if (seq != size*modes.size() || done) return 1;
        CUDA_CHECK(cudaMemcpy(&seq,xq.seq,sizeof(seq),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&done,xq.done,sizeof(done),cudaMemcpyDeviceToHost));
        printf("COMPARE %d %d failures=%d seq=%u done=%u\n", size, size*words*splits, failures, seq, done);
        if (failures || seq != size*modes.size() || done) return 1;
    }
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (int mode : modes) {
        if (getenv("PROFILE")) {
            CUDA_CHECK(cudaProfilerStart());
            run(mode, size-1);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaProfilerStop());
            continue;
        }
        const int first = size > synthetic ? synthetic : 0;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = first; i < size; ++i) run(mode, i);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        std::vector<float> times;
        for (int rep = -3; rep < 31; rep++) {
            CUDA_CHECK(cudaEventRecord(a, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaEventRecord(b, stream));
            CUDA_CHECK(cudaEventSynchronize(b));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
            if (rep >= 0) times.push_back(ms * 1000 / (size - first));
        }
        std::sort(times.begin(),times.end());
        printf("DECODE,%d,%d,%d,%.5f,%.5f,%.5f\n", mode, size-first, size*words*splits, times[3], times[15], times[27]);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaDeviceReset());
}
