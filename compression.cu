#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define OK(expr) do { cudaError_t rc = (expr); if (rc != cudaSuccess) { \
    fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(rc)); exit(2); } } while (0)
#define DR(expr) do { CUresult rc = (expr); if (rc != CUDA_SUCCESS) { \
    const char* what; cuGetErrorString(rc,&what); fprintf(stderr,"%d %s\n",__LINE__,what); exit(3); } } while (0)

constexpr size_t Bytes = 256ull << 20;
constexpr int N = Bytes / 4, CTA = 256, Blocks = 82 * 12, Unroll = 8;

static uint4* mapped(int compress) {
    CUmemAllocationProp cfg{};
    cfg.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    cfg.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    cfg.allocFlags.compressionType = compress ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
    size_t gran;
    DR(cuMemGetAllocationGranularity(&gran,&cfg,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (Bytes % gran) exit(4);
    CUmemGenericAllocationHandle h;
    DR(cuMemCreate(&h,Bytes,&cfg,0));
    CUmemAllocationProp actual{};
    DR(cuMemGetAllocationPropertiesFromHandle(&actual,h));
    printf("MAP,%d,%d,%zu,%zu\n",compress,int(actual.allocFlags.compressionType),gran,Bytes);
    if (cfg.allocFlags.compressionType != actual.allocFlags.compressionType) exit(5);
    CUdeviceptr p;
    DR(cuMemAddressReserve(&p,Bytes,gran,0,0));
    DR(cuMemMap(p,Bytes,0,h,0));
    DR(cuMemRelease(h));
    CUmemAccessDesc perm{};
    perm.location = cfg.location;
    perm.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DR(cuMemSetAccess(p,Bytes,&perm,1));
    return reinterpret_cast<uint4*>(p);
}

__device__ unsigned mix_word(unsigned i) {
    unsigned v = (i ^ 0xd82f19a7u) * 2654435761u;
    v ^= v >> 16;
    v *= 0xf70ad279u;
    v ^= v >> 13;
    return v;
}

__device__ unsigned pattern(unsigned i, int mode) {
    unsigned r = mix_word(i);
    switch (mode) {
        case 0: return r;
        case 1: return 0;
        case 2: return 0x418acb34;
        case 3: return i;
        case 4: return r & 0xffff;
        case 5: return r & 0xff;
        case 6: return r & 0xff80ff80u;
        case 7: return r & 0xff00ff00u;
        case 8: return r & 0x0f0f0f0fu;
        case 9: return (i & 1) ? r : 0;
        case 10: return (i & 4) ? r : 0;
        case 11: return (i & 8) ? r : 0;
        case 12: return (i & 16) ? r : 0;
        case 13: return (i & 32) ? r : 0;
        case 14: return (i & 64) ? r : 0;
        case 15: return (i & 7) ? 0 : r;
        case 16: return (i & 31) ? 0 : r;
        case 17: return mix_word(i >> 5);
        case 18: return (r & 0x807fffffu) | 0x3c000000u;
        case 19: return (r & 0x807f807fu) | 0x3c003c00u;
        case 20: return r & 0x7f7f7f7fu;
        case 21: return (r & 0x80808080u) | ((r >> 8) & 0x77777777u);
        case 22: return i & 15 ? mix_word(i >> 4) : r;
        default: return (r & 0x3f803f80u) | ((r >> 1) & 0x80008000u);
    }
}

template<bool Check>
__global__ void initialize_cdc(unsigned* p, int mode, unsigned* errors) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        unsigned x = pattern(i,mode);
        if constexpr (!Check) p[i] = x;
        else if (p[i] != x) atomicAdd(errors,1u);
    }
}

__global__ void write_vector(uint4* p,int mode,int store) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N / 4; i += gridDim.x * blockDim.x) {
        const uint4 v = make_uint4(pattern(4*i,mode),pattern(4*i+1,mode),pattern(4*i+2,mode),pattern(4*i+3,mode));
        if (store == 1) p[i] = v;
        else if (store == 2) asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p+i),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
        else if (store == 3) asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p+i),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
        else asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p+i),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
    }
}

__global__ void read_cdc(const uint4* __restrict__ p, unsigned* __restrict__ dst) {
    unsigned acc = 0;
    for (int i = blockIdx.x * (CTA * Unroll) + threadIdx.x; i < N / 4; i += gridDim.x * (CTA * Unroll)) {
        uint4 w[Unroll];
#pragma unroll
        for (int j=0;j<Unroll;++j)
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(w[j].x),"=r"(w[j].y),"=r"(w[j].z),"=r"(w[j].w) : "l"(p + i + j * CTA));
#pragma unroll
        for (int j=0;j<Unroll;++j) acc ^= w[j].x ^ w[j].y ^ w[j].z ^ w[j].w;
    }
    dst[blockIdx.x * CTA + threadIdx.x] = acc;
}

#ifdef CDC_MODEL
#include <dlfcn.h>
#include "kernels/gemv.cuh"
#include "kernels/gemv_h16.cuh"

__global__ void cdc_planes(const unsigned* src, unsigned* dst, int n, int width) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const unsigned x = src[t];
    for (int k = 0; k < 32; ++k) {
        const unsigned bits = __ballot_sync(0xffffffffu, (x >> k) & 1);
        const int j = (k % width) * (32 / width) + k / width;
        if (!(t & 31)) dst[j * (n / 32) + t / 32] = bits;
    }
}

static void source_data(uint4* p, int mode) {
    // Delay loading QEngine until after the NCU injection library has initialized CUDA.
    static void* lib = dlopen("libqflash_q35.so",RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); exit(10); }
    static auto quant = (decltype(&quantize_w8))dlsym(lib,"_Z11quantize_w8PK13__nv_bfloat16iiP5uint4PS_P11CUstream_st");
    static auto interleave = (decltype(&glu_interleave_rows))dlsym(lib,"_Z19glu_interleave_rowsPKiPK13__nv_bfloat16iiPiPS1_P11CUstream_sti");
    static auto repack = (decltype(&repack_w4))dlsym(lib,"_Z9repack_w4PKiPK13__nv_bfloat16iiP5uint4PS1_P11CUstream_st");
    if (!quant || !interleave || !repack) exit(11);
    constexpr int M = 1 << 20;
    const int bytes = mode == 100 ? 32*M : mode == 103 ? 8*M : 16*M;
    static char *raw = nullptr, *pack = nullptr, *scratch = nullptr;
    if (!raw) {
        std::vector<char> data(56*M);
        if (fread(data.data(),1,data.size(),stdin) != data.size()) exit(8);
        OK(cudaMalloc(&raw,data.size()));
        OK(cudaMalloc(&pack,16*M));
        OK(cudaMalloc(&scratch,2*M));
        OK(cudaMemcpy(raw,data.data(),data.size(),cudaMemcpyHostToDevice));
        OK(cudaMemset(scratch,0,2*M));
    }
    char *out = (char*)p;
    auto* scales = reinterpret_cast<bf16*>(scratch);
    if (mode == 100) OK(cudaMemcpy(out,raw,bytes,cudaMemcpyDeviceToDevice));
    else if (mode == 101 || mode == 104) {
        quant((const bf16*)raw,8192,2048,(uint4*)pack,scales,0);
        if (mode == 104) cdc_planes<<<bytes/1024,256>>>((unsigned*)pack,(unsigned*)out,bytes/4,8);
        else OK(cudaMemcpy(out,pack,bytes,cudaMemcpyDeviceToDevice));
    } else {
        const bool gu = mode != 103;
        const int n = gu ? 256 : 2048, k = gu ? 2048 : 128;
        for (int i=0;i<64;++i) {
            const int* src = (const int*)(raw + (gu ? 32 : 48)*M + i*n*k/2);
            if (gu) {
                interleave(src,scales,n,k,(int*)(scratch+M),scales+16384,0,4);
                src = (int*)(scratch+M);
            }
            repack(src,gu ? scales+16384 : scales,n,k,(uint4*)(pack + i*n*k/2),scales+32768,0);
        }
        k_kf_order<<<1024,256>>>((unsigned*)pack,bytes/4);
        if (mode == 105) cdc_planes<<<bytes/1024,256>>>((unsigned*)pack,(unsigned*)out,bytes/4,4);
        else OK(cudaMemcpy(out,pack,bytes,cudaMemcpyDeviceToDevice));
    }
    for (int off=bytes;off<Bytes;off*=2) OK(cudaMemcpy(out+off,out,off,cudaMemcpyDeviceToDevice));
}

static __global__ void cdc_equal(const uint4* a,const uint4* b,unsigned* errors) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<N/4;i+=blockDim.x*gridDim.x) {
        auto v=a[i],w=b[i];
        if ((v.x^w.x)|(v.y^w.y)|(v.z^w.z)|(v.w^w.w)) atomicAdd(errors,1u);
    }
}
#endif

int main(int argc, char** argv) {
    DR(cuInit(0));
    OK(cudaSetDevice(0));
    int generic = 0, persist = 0;
    DR(cuDeviceGetAttribute(&generic,CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,0));
    DR(cuDeviceGetAttribute(&persist,CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,0));
    size_t limit;
    OK(cudaDeviceGetLimit(&limit,cudaLimitPersistingL2CacheSize));
    printf("DEVICE,%d,%d,%zu\n",generic,persist,limit);
    if (!generic) return 6;
    static_assert((N / 4) % (CTA * Unroll) == 0);
    uint4* ptr[] = {mapped(0),mapped(1)};
    unsigned* dst;
    OK(cudaMalloc(&dst,Blocks * CTA * 4));
    cudaEvent_t start,end;
    OK(cudaEventCreate(&start));
    OK(cudaEventCreate(&end));
    std::mt19937 gen(3090);
    std::vector<int> patterns;
    if (argc>1) for (int i=1;i<argc;++i) patterns.push_back(atoi(argv[i]));
    else for (int i=0;i<24;++i) patterns.push_back(i);
    const int store = getenv("STORE") ? atoi(getenv("STORE")) : 0;
    const int nb = getenv("NB") ? atoi(getenv("NB")) : Blocks;
    printf("PARAM,%d,%d\n",store,nb);
    if (getenv("PROFILE")) OK(cudaProfilerStart());
    for (int mode:patterns) {
        for (auto p:ptr) {
            OK(cudaMemset(dst,0,4));
#ifdef CDC_MODEL
            if (mode >= 100 && p == ptr[0]) source_data(p,mode);
            else
#endif
            if ((store == 6 || store == 7) && p == ptr[1]) {
                if (store == 6) OK(cudaMemcpy(p,ptr[0],Bytes,cudaMemcpyDeviceToDevice));
                else DR(cuMemcpyDtoDAsync((CUdeviceptr)p,(CUdeviceptr)ptr[0],Bytes,0));
            } else if (store == 5 && mode == 1) OK(cudaMemset(p,0,Bytes));
            else if (store == 5 && mode == 2) DR(cuMemsetD32Async((CUdeviceptr)p,0x418acb34u,Bytes/4,0));
            else if (store) write_vector<<<nb,CTA>>>(p,mode,store);
            else initialize_cdc<false><<<nb,CTA>>>((unsigned*)p,mode,dst);
#ifdef CDC_MODEL
            if (mode >= 100) {
                if (p == ptr[1]) cdc_equal<<<Blocks,CTA>>>(p,ptr[0],dst);
            } else
#endif
            initialize_cdc<true><<<Blocks,CTA>>>((unsigned*)p,mode,dst);
            unsigned n;
            OK(cudaMemcpy(&n,dst,4,cudaMemcpyDeviceToHost));
            if (n) { fprintf(stderr,"mismatch %d %u\n",mode,n); return 7; }
        }
        std::vector<double> rate[2];
        if (getenv("PROFILE")) {
            for (auto p:ptr) read_cdc<<<Blocks,CTA>>>(p,dst);
            OK(cudaDeviceSynchronize());
            continue;
        }
        for (int r = -6; r < 15; ++r) {
            int first = gen() & 1;
            for (int i:{first,1-first}) {
                OK(cudaEventRecord(start));
                for (int j=0;j<4;++j) read_cdc<<<Blocks,CTA>>>(ptr[i],dst);
                OK(cudaEventRecord(end));
                OK(cudaEventSynchronize(end));
                float t;
                OK(cudaEventElapsedTime(&t,start,end));
                if (r >= 0) rate[i].push_back(4.0 * Bytes / (t * 1.e6));
            }
        }
        for (int i:{0,1}) {
            auto &v=rate[i];
            std::sort(v.begin(),v.end());
            printf("CDC,%d,%d,%.3f,%.3f,%.3f\n",mode,i,v[3],v[7],v[11]);
        }
    }
    if (getenv("PROFILE")) OK(cudaProfilerStop());
    for (auto p:ptr) {
        DR(cuMemUnmap((CUdeviceptr)p,Bytes));
        DR(cuMemAddressFree((CUdeviceptr)p,Bytes));
    }
    OK(cudaFree(dst));
    OK(cudaEventDestroy(start));
    OK(cudaEventDestroy(end));
}
