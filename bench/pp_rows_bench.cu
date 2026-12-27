#include "flash/flash_pfq.cuh"
#include <cuda_profiler_api.h>
#include <random>
#include <vector>
#include <algorithm>

namespace flash {
#include "../kernels/prefill/pp_rows.cuh"
#include "../kernels/prefill/pp_rows_mma.cuh"
#include "../kernels/prefill/pp_rows_v2.cuh"
#include "../kernels/prefill/pp_rows_exact.cuh"

__global__ void seed_rows(uint4* w, uint4* tile, bf16* s, int8_t* a, float2* b, int n, int k, int m) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = (i + 4423) * 2654435761u;
    x ^= x >> 17;
    unsigned y = (x + i) * 230971123u;
    if (i < n*k/16) {
        const uint4 v = make_uint4(x,y,x*191u,y*11399u);
        w[i] = v;
        tile[i] = make_uint4(__byte_perm(v.x,v.y,0x5410), __byte_perm(v.x,v.y,0x7632),
                             __byte_perm(v.z,v.w,0x5410), __byte_perm(v.z,v.w,0x7632));
    }
    if (i < n*k/128) s[i] = __float2bfloat16((1+x%543)*.00001f);
    if (i < m*k/4) reinterpret_cast<unsigned*>(a)[i] = x;
    if (i < m*k/128) {
        float f = (1+y%1223)/65536.f;
        b[i] = make_float2(f,-kQMagic*f);
    }
}

__global__ void test_result(const unsigned* a, const unsigned* b,int n,unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n && (a[i]!=b[i] || (a[i]&0x7fffffff) >=0x7f800000u)) atomicAdd(errors,1u);
}

template<typename T>
static T* alloc(size_t n) {
    T* p; CUDA_CHECK(cudaMalloc(&p,n*sizeof(T))); return p;
}

template<int K>
static void bench(int m,int n,const std::vector<int>& modes) {
    auto w=alloc<uint4>(n*K/16),tile=alloc<uint4>(n*K/16);
    auto s=alloc<bf16>(n*K/128);
    auto x=alloc<int8_t>(m*K);
    auto xs=alloc<float2>(m*K/128);
    auto out=alloc<float>(m*n),ref=alloc<float>(m*n);
    auto err=alloc<unsigned>(1);
    const dim3 grid((m+127)/128,n/128);
    seed_rows<<<(std::max(n*K/16,m*K/4)+255)/256,256>>>(w,tile,s,x,xs,n,K,m);
    auto func=[](int mode) {
        switch(mode) {
            case 0: return k_rows_qm<0,2>;
            case 1: return sm86_rows_qm<K>;
            case 2: return sm86_rows_qm<K,0,true>;
            case 3: return sm86_rows_qm<K,1>;
            case 4: return sm86_rows_qm<K,2>;
            case 5: return sm86_rows_qm<K,4>;
            case 6: return sm86_rows_qm<K,8>;
            case 7: return sm86_rows_qm<K,1,true>;
            case 8: return sm86_rows_qm<K,4,true>;
            case 9: return sm86_rows_qm<K,0,false,512>;
            case 10: return sm86_rows_qm<K,0,true,512>;
            case 11: return sm86_rows_qm<K,1,false,512>;
            case 12: return sm86_rows_qm<K,0,false,256,1>;
            case 13: return sm86_rows_qm<K,0,false,256,2>;
            case 14: return sm86_rows_qm<K,0,false,256,3>;
            case 15: return sm86_rows_qm<K,0,false,256,4>;
            case 16: return sm86_rows_qm<K,0,false,256,5>;
            case 17: return sm86_rows_qm<K,0,false,256,6>;
            case 18: return sm86_rows_qm<K,0,false,256,7>;
            case 19: return sm86_rows_qm<K,0,true,256,7>;
            case 20: return sm86_rows_tile<K,4>;
            case 21: return sm86_rows_tile<K,2>;
            case 22: return sm86_rows_v2<K,5,true>;
            case 23: return sm86_rows_v2<K,4,true>;
            case 24: return sm86_rows_v2<K,5,false>;
            case 25: return sm86_rows_tile<K,4,1>;
            case 26: return sm86_rows_tile<K,4,4>;
            case 27: return sm86_rows_tile<K,4,8>;
            case 28: return sm86_rows_tile<K,4,16>;
            case 29: return sm86_rows_tile<K,4,0,false,3>;
            case 30: return sm86_rows_tile<K,4,0,true>;
            case 31: return sm86_rows_tile<K,4,8,true>;
            case 32: return sm86_rows_tile<K,2,0,true>;
            case 33: return sm86_rows_tile<K,2,8,true>;
            case 34: return sm86_rows_tile<K,2,8>;
            case 35: return sm86_rows_exact<K>;
            case 36: return sm86_rows_tile<K,4,0,false,0,1>;
            case 37: return sm86_rows_tile<K,4,0,false,0,2>;
            case 38: return sm86_rows_tile<K,4,0,false,0,4>;
            case 39: return sm86_rows_tile<K,4,8,false,0,2>;
            case 40: return sm86_rows_tile<K,4,8,false,0,4>;
            case 41: return sm86_rows_tile<K,4,0,false,0,2,16>;
            case 42: return sm86_rows_tile<K,4,0,false,0,4,16>;
            case 43: return sm86_rows_tile<K,2,0,false,0,2>;
            case 44: return sm86_rows_tile<K,2,0,false,0,4>;
            case 45: return sm86_rows_tile<K,4,0,false,0,0,0,1>;
            case 46: return sm86_rows_tile<K,4,0,false,0,0,0,2>;
            case 47: return sm86_rows_tile<K,4,0,false,0,0,0,3>;
            case 48: return sm86_rows_tile<K,4,0,false,0,0,0,4>;
            case 49: return sm86_rows_tile<K,2,0,false,0,0,0,1>;
            case 50: return sm86_rows_tile<K,2,0,false,0,0,0,2>;
            case 51: return sm86_rows_tile<K,2,0,false,0,0,0,3>;
            case 52: return sm86_rows_tile<K,2,0,false,0,0,0,4>;
            case 53: return sm86_rows_tile<K,4,8,false,0,0,0,1>;
            case 54: return sm86_rows_tile<K,4,8,false,0,0,0,2>;
            case 55: return sm86_rows_tile<K,4,8,false,0,0,0,3>;
            case 56: return sm86_rows_tile<K,4,8,false,0,0,0,4>;
            case 57: return sm86_rows_tile<K,2,8,false,0,0,0,1>;
            case 58: return sm86_rows_tile<K,2,8,false,0,0,0,2>;
            case 59: return sm86_rows_tile<K,2,8,false,0,0,0,3>;
            case 60: return sm86_rows_tile<K,2,8,false,0,0,0,4>;
            case 61: return sm86_rows_tile<K,4,0,false,0,0,0,0,1>;
            case 62: return sm86_rows_tile<K,4,0,false,0,0,0,0,2>;
            case 63: return sm86_rows_tile<K,4,0,false,0,0,0,0,3>;
            case 64: return sm86_rows_tile<K,4,0,false,0,0,0,0,4>;
            case 65: return sm86_rows_tile<K,4,0,false,0,0,0,0,5>;
            case 66: return sm86_rows_tile<K,4,8,false,0,0,0,0,1>;
            case 67: return sm86_rows_tile<K,4,8,false,0,0,0,0,2>;
            case 68: return sm86_rows_tile<K,4,8,false,0,0,0,0,3>;
            case 69: return sm86_rows_tile<K,4,8,false,0,0,0,1,1>;
            case 70: return sm86_rows_tile<K,4,8,false,0,0,0,1,2>;
            case 71: return sm86_rows_tile<K,4,8,false,0,0,0,1,3>;
            case 72: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,1,0>;
            case 73: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,2,0>;
            case 74: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,3,0>;
            case 75: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,4,0>;
            case 76: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,1,0>;
            case 77: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,2,0>;
            case 78: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,3,0>;
            case 79: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,4,0>;
            case 80: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,1,1>;
            case 81: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,2,1>;
            case 82: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,3,1>;
            case 83: return sm86_rows_tile<K,4,0,false,0,0,0,0,5,4,1>;
            case 84: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,1,1>;
            case 85: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,2,1>;
            case 86: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,3,1>;
            case 87: return sm86_rows_tile<K,4,8,false,0,0,0,0,5,4,1>;
            default: std::abort();
        }
    };
    auto bytes=[](int mode) {
        if ((mode >= 45 && mode <= 60) || (mode >= 69 && mode < 72)) return size_t(2*(192*128 + (mode >= 69 || mode & 1 ? 512 : 640)));
        return mode==23 ? sm86_rows_v2_smem<4> :
            mode==22 || mode==24 ? sm86_rows_v2_smem<5> : RM_SMEM; };
    auto run=[&](int mode,float* y) {
        auto f=func(mode);
        const int loaders = mode < 36 || mode >= 45 ? 0 : mode == 36 ? 1 : mode % 2 ? 2 : 4;
        const dim3 tiles = mode < 45 || (mode >= 61 && mode < 69) || mode >= 72 ? grid : (mode >= 69 || mode & 1 ? dim3((m+63)/64,n/128) : dim3((m+127)/128,n/64));
        f<<<tiles,mode>=9 && mode<=11 ? 512 : 256 + loaders*32,bytes(mode)>>>((mode==2 || mode==7 || mode==8 || mode==10 || mode==19 || (mode>=30 && mode<=33)) ? tile:w,s,K,n,x,xs,y,n,m);
    };
    CUDA_CHECK(cudaFuncSetAttribute(func(0),cudaFuncAttributeMaxDynamicSharedMemorySize,RM_SMEM));
    run(0,ref);
    for (int mode:modes) {
        CUDA_CHECK(cudaFuncSetAttribute(func(mode),cudaFuncAttributeMaxDynamicSharedMemorySize,bytes(mode)));
        CUDA_CHECK(cudaMemset(out,0xff,m*n*4));
        run(mode,out);
        CUDA_CHECK(cudaMemset(err,0,sizeof(unsigned)));
        test_result<<<(m*n+255)/256,256>>>((unsigned*)out,(unsigned*)ref,m*n,err);
        unsigned e;
        CUDA_CHECK(cudaMemcpy(&e,err,4,cudaMemcpyDeviceToHost));
        if (e) { fprintf(stderr,"ROWS mode %d differs in %u words\n",mode,e); exit(1); }
    }
    cudaEvent_t a,b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::mt19937 gen(3090);
    auto order=modes;
    std::vector<float> times[88];
    if (getenv("PROFILE")) {
        CUDA_CHECK(cudaProfilerStart());
        for (int mode:modes) run(mode,out);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
    } else {
        for(int i=-3;i<19;++i){
            std::shuffle(order.begin(),order.end(),gen);
            for (int mode:order) {
                CUDA_CHECK(cudaEventRecord(a));
                for(int r=0;r<3;++r) run(mode,out);
                CUDA_CHECK(cudaEventRecord(b));
                CUDA_CHECK(cudaEventSynchronize(b));
                float t; CUDA_CHECK(cudaEventElapsedTime(&t,a,b));
                if(i>=0) times[mode].push_back(t*1000.f/3);
            }
        }
        for(int mode:modes) {
            auto& v=times[mode]; std::sort(v.begin(),v.end());
            printf("ROWS,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f\n",m,n,K,mode,m*n,v[4],v[9],v[14]);
        }
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    for(void* p:std::vector<void*>{w,tile,s,x,xs,out,ref,err}) CUDA_CHECK(cudaFree(p));
}
}

int main(int argc,char** argv) {
    std::vector<int> modes{0,1};
    for(int i=1;i<argc;++i)modes.push_back(atoi(argv[i]));
    int m=getenv("M")?atoi(getenv("M")):2048;
    if(m<1 || m>4096) return 2;
    for (int mode : modes) {
        const int group = mode == 6 ? 8 : mode == 5 || mode == 8 ? 4 : mode == 4 ? 2 : 1;
        if (((m+127)/128) % group) return 2;
    }
    flash::bench<2048>(m,12288,modes);
    flash::bench<2048>(m,9216,modes);
    flash::bench<4096>(m,2048,modes);
}
