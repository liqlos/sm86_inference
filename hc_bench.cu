#include "hc.cu"
#ifdef SM86_DN_CHAIN
#include "down.cu"
#endif
#include <cuda_profiler_api.h>
namespace flash {
#include "hc_split.cuh"
#include "hc_relay.cuh"
#include "hc_partition.cuh"
}
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#ifdef SM86_HC_STANDALONE
[[noreturn]] void qe_fatal_cuda(int error, const char* file, int line) {
    fprintf(stderr,"%s:%d CUDA %s\n",file,line,cudaGetErrorString(cudaError_t(error)));
    exit(1);
}
#endif

namespace flash {
#ifndef HC_M
#define HC_M 1
#endif
static constexpr int m = HC_M;
struct alignas(16) HcCapture {
    float dst[m*RW], y[m*H], inj[m*4], rinv[m*4], p[m*32*HCD_ROWS];
    __half hh[m*256];
    bf16 x[m*H];
    __half xh[m*H], packed[8*H];
};
static constexpr int nblocks = 24;
#ifdef SM86_DN_CHAIN
constexpr int Layers = nblocks;
#include "dn_fixture.cuh"
#endif

__global__ void init_hc(HcW w, int l, float* R, HcCapture* cap) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = (l * 123457u + 35u*t + 1u) * 0x9e3779b9u;
    v = (v ^ (v >> 15)) * 0x97829735u;
    uint4 b = make_uint4(v,v*37u,~v,v ^ (v<<8));
    if (t < HCD_ROWS * RW / 16) const_cast<uint4*>(w.fd.q)[t] = b;
    if (t < 8192 * 256 / 16) w.uq[t] = b;
    if (t < HCD_ROWS * RW / 128) const_cast<bf16*>(w.fd.s)[t] = __float2bfloat16(.000001f * (5 + v % 87));
    if (t < 8192 * 256 / 64) w.us[t] = __float2half_rn(.00002f * (8 + v % 19));
    if (t < RW) w.norm[t] = __float2bfloat16(.001f * (v % 19));
    if (l == 0 && t < m*RW) R[t] = (int(v % 65535) - 32767) * .00005f;
    if (l == 0 && t < m*H) cap->y[t] = (int(v % 65535) - 32767) * .00007f;
    if (l == 0 && t < m*4) cap->inj[t] = (1+t%4) * .17f;
}

__global__ void hc_relayout(unsigned *out, const unsigned* in, int size, bool swap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    unsigned w = in[i] ^ 0x80808080u;
    out[i] = swap ? __byte_perm(w,0,0x3120) : w;
}

template<int Width>
__global__ void hc_pack_scale(unsigned short* dst, const unsigned short* src) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[(i / Width) * Width + (i % Width) * 8 % Width + (i % Width) / (Width/8)];
}

template<class T> static T* hc_alloc(size_t n) {
    T* p = nullptr; CUDA_CHECK(cudaMalloc(&p,sizeof(T)*n)); return p;
}
int hc_experiment(int argc, char** argv) {
    std::vector<HcW> layers(nblocks);
#ifdef SM86_DN_CHAIN
    static_assert(m == 1);
    constexpr int nj = 36, count = nj * Layers;
    auto* jobs = hc_alloc<MoeJob>(count);
    auto* act = hc_alloc<__half>(count * MAXM * GRP);
    auto* dn = hc_alloc<uint4>(((count + Layers * 4) * GD_Q + count * GD_S) / 16);
    auto* counts = hc_alloc<int>(Layers);
    init_dn<<<count,256>>>(jobs,act,dn,counts,nj,m);
#endif
    float* R = hc_alloc<float>(m*RW);
    HcCapture* cap = hc_alloc<HcCapture>(1);
    HcCapture* init = hc_alloc<HcCapture>(1);
    CUDA_CHECK(cudaMemset(init,0,sizeof(*init)));
    for (int i = 0; i < nblocks; ++i) {
        auto& w = layers[i];
        w.fd.q = hc_alloc<uint4>(HCD_ROWS*RW/16);
        w.fd.s = hc_alloc<bf16>(HCD_ROWS*RW/128);
        w.uq = hc_alloc<uint4>(8192*256/16);
        w.us = hc_alloc<__half>(8192*256/64);
        w.norm = hc_alloc<bf16>(RW);
        init_hc<<<HCD_ROWS*RW/16/256,256>>>(w,i,R,init);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStream_t a,b;
    CUDA_CHECK(cudaStreamCreate(&a));
    CUDA_CHECK(cudaStreamCreate(&b));
    cudaEvent_t fire,done,x,y;
    CUDA_CHECK(cudaEventCreateWithFlags(&fire,cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&x));
    CUDA_CHECK(cudaEventCreate(&y));
    std::vector<int> modes{46};
    for (int i = 1; i < argc; ++i) modes.push_back(atoi(argv[i]));
    if (argc == 1) for (int i = m == 1 ? 47 : 55; i <= (m == 1 ? 54 : 70); ++i) modes.push_back(i);
    auto encoded = layers;
    auto swapped = layers;
    auto compact = layers;
    if (std::any_of(modes.begin(), modes.end(), [](int v) { return v >= 133; })) {
        for (auto& w : compact) {
            const int dn = HCD_ROWS*RW/128, up = 8192*256/64;
            auto* s = hc_alloc<unsigned short>(dn);
            auto* u = hc_alloc<unsigned short>(up);
            hc_pack_scale<32><<<dn / 256,256>>>(s,reinterpret_cast<const unsigned short*>(w.fd.s));
            hc_pack_scale<64><<<up / 256,256>>>(u,reinterpret_cast<const unsigned short*>(w.us));
            w.fd.s = reinterpret_cast<bf16*>(s);
            w.us = reinterpret_cast<__half*>(u);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (std::any_of(modes.begin(), modes.end(), [](int v) { return v >= 130 && v <= 132; })) {
        for (auto* v : {&encoded, &swapped}) {
            auto pack = [&](const uint4* p, int n) {
                auto* data = hc_alloc<uint4>(n / 16);
                hc_relayout<<<n / 1024, 256>>>((unsigned*)data,(const unsigned*)p,n/4,v == &swapped);
                return data;
            };
            for (auto& w : *v) {
                w.fd.q = pack(w.fd.q, HCD_ROWS * RW);
                w.uq = pack(w.uq, 8192 * 256);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<cudaGraphExec_t> graphs;
    std::vector<unsigned> gold(sizeof(*init)/4), got(gold.size());
    for (int mode : modes) {
#ifdef SM86_DN_CHAIN
        const int requested = mode;
#endif
        auto run = [&](int i, bool trace) {
            const auto& w = (mode < 130 || mode >= 133 ? layers : mode == 130 ? encoded : swapped)[i];
            float* pp = trace ? cap->p : nullptr;
            __half* hh = trace ? cap->hh : nullptr;
#ifdef SM86_DN_CHAIN
            auto down = [&]<int Hint>() {
                sm86_dn_single<2,1,false,3,Hint><<<128,256,0,a>>>(jobs+i*nj,act+i*nj*MAXM*GRP,cap->y,w.fd.q);
            };
            switch (mode) {
                case 46:
                case 212: down.template operator()<0>(); break;
                case 213: down.template operator()<1>(); break;
                case 214: down.template operator()<2>(); break;
                case 215: down.template operator()<3>(); break;
                case 217: down.template operator()<5>(); break;
                case 218: down.template operator()<6>(); break;
                case 219: down.template operator()<7>(); break;
                case 221: down.template operator()<9>(); break;
                case 222: down.template operator()<10>(); break;
                case 223: down.template operator()<11>(); break;
                case 225: down.template operator()<13>(); break;
                case 226: down.template operator()<14>(); break;
                case 227: down.template operator()<15>(); break;
                case 229: down.template operator()<17>(); break;
                case 230: down.template operator()<18>(); break;
                case 231: down.template operator()<19>(); break;
                case 233: down.template operator()<21>(); break;
                case 234: down.template operator()<22>(); break;
                case 235: down.template operator()<23>(); break;
                case 237: down.template operator()<25>(); break;
                case 238: down.template operator()<26>(); break;
                case 239: down.template operator()<27>(); break;
                case 241: down.template operator()<29>(); break;
                case 242: down.template operator()<30>(); break;
                case 243: down.template operator()<31>(); break;
                case 245: down.template operator()<33>(); break;
                case 246: down.template operator()<34>(); break;
                case 247: down.template operator()<35>(); break;
                case 249: down.template operator()<37>(); break;
                case 250: down.template operator()<38>(); break;
                case 251: down.template operator()<39>(); break;
                case 253: down.template operator()<41>(); break;
                case 254: down.template operator()<42>(); break;
                case 255: down.template operator()<43>(); break;
                case 257: down.template operator()<45>(); break;
                case 258: down.template operator()<46>(); break;
                case 259: down.template operator()<47>(); break;
                default: std::abort();
            }
            if (mode != 46) mode = 184;
#endif
            if ((mode >= 55 && mode <= 70) || (m > 1 && mode == 46)) {
                if (mode >= 65) {
                    sm86_norm<true,true><<<m*HC,512,0,a>>>(R,cap->inj,cap->y,cap->rinv,cap->dst);
                    sm86_multi_down(mode,w,R,pp,cap->y,cap->inj,m,a);
                } else {
                    CUDA_CHECK(cudaEventRecord(fire,a));
                    CUDA_CHECK(cudaStreamWaitEvent(b,fire,0));
                    sm86_shadow_norm(R,m,cap->y,cap->inj,cap->rinv,cap->dst,b);
                    CUDA_CHECK(cudaEventRecord(done,b));
                    if (mode == 46) sm86_hcd_stage_launch(46,w,R,cap->p,m,cap->y,cap->inj,a);
                    else sm86_multi_down(mode,w,R,pp,cap->y,cap->inj,m,a);
                    CUDA_CHECK(cudaStreamWaitEvent(a,done,0));
                }
                if (mode == 46) {
                    sm86_hc_end(mode,7,13,w.uq,cap->p,cap->rinv,cap->hh,cap->inj,m,a);
                    sm86_hcu_v2(7,w,cap->dst,cap->x,cap->xh,m,cap->y,cap->rinv,a,cap->packed,nullptr,0,cap->hh);
                } else
                    sm86_multi_up(mode,w,cap->dst,cap->x,cap->xh,cap->y,cap->rinv,a,cap->packed,nullptr,0,cap->inj,hh,m);
            } else if (mode >= 101 && mode <= 108) {
                sm86_hc_relay(mode,w,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,hh,cap->x,cap->xh,cap->packed,true,a);
            } else if (mode >= 180 && mode < 212) {
                sm86_lane_down(165,w,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,a);
                auto launch = [&]<int G,int N,int M>() {
                    sm86_hcu_warp<G,N,M><<<512/N, G*N*32, 0, a>>>(w.uq,w.us,w.norm,cap->dst,cap->x,cap->xh,
                                                                    cap->y,cap->rinv,cap->packed,cap->inj,hh);
                };
                switch (mode) {
                    case 180: launch.template operator()<4,1,0>(); break;
                    case 181: launch.template operator()<4,2,0>(); break;
                    case 182: launch.template operator()<4,4,0>(); break;
                    case 183: launch.template operator()<4,8,0>(); break;
                    case 184: launch.template operator()<4,1,1>(); break;
                    case 185: launch.template operator()<4,2,1>(); break;
                    case 186: launch.template operator()<4,4,1>(); break;
                    case 187: launch.template operator()<4,8,1>(); break;
                    case 188: launch.template operator()<2,2,0>(); break;
                    case 189: launch.template operator()<2,4,0>(); break;
                    case 190: launch.template operator()<2,8,0>(); break;
                    case 191: launch.template operator()<2,16,0>(); break;
                    case 192: launch.template operator()<2,2,1>(); break;
                    case 193: launch.template operator()<2,4,1>(); break;
                    case 194: launch.template operator()<2,8,1>(); break;
                    case 195: launch.template operator()<2,16,1>(); break;
                    case 196: launch.template operator()<4,1,1>(); break;
                    case 197: launch.template operator()<4,1,3>(); break;
                    case 198: launch.template operator()<4,1,5>(); break;
                    case 199: launch.template operator()<4,1,7>(); break;
                    case 200: launch.template operator()<4,1,9>(); break;
                    case 201: launch.template operator()<4,1,11>(); break;
                    case 202: launch.template operator()<4,1,13>(); break;
                    case 203: launch.template operator()<4,1,15>(); break;
                    case 204: launch.template operator()<4,1,17>(); break;
                    case 205: launch.template operator()<4,1,19>(); break;
                    case 206: launch.template operator()<4,1,21>(); break;
                    case 207: launch.template operator()<4,1,23>(); break;
                    case 208: launch.template operator()<4,1,25>(); break;
                    case 209: launch.template operator()<4,1,27>(); break;
                    case 210: launch.template operator()<4,1,29>(); break;
                    case 211: launch.template operator()<4,1,31>(); break;
                }
            } else if (mode >= 164 && mode < 180) {
                auto launch = [&]<int D>() {
                    sm86_hcd_groups<D><<<72,512,0,a>>>(w.fd.q,w.fd.s,R,cap->dst,cap->y,cap->inj,cap->rinv,pp);
                };
                switch (mode) {
                    case 164: launch.template operator()<0>(); break;
                    case 165: launch.template operator()<1>(); break;
                    case 166: launch.template operator()<2>(); break;
                    case 167: launch.template operator()<3>(); break;
                    case 168: launch.template operator()<4>(); break;
                    case 169: launch.template operator()<5>(); break;
                    case 170: launch.template operator()<6>(); break;
                    case 171: launch.template operator()<7>(); break;
                    case 172: launch.template operator()<8>(); break;
                    case 173: launch.template operator()<9>(); break;
                    case 174: launch.template operator()<10>(); break;
                    case 175: launch.template operator()<11>(); break;
                    case 176: launch.template operator()<12>(); break;
                    case 177: launch.template operator()<13>(); break;
                    case 178: launch.template operator()<14>(); break;
                    case 179: launch.template operator()<15>(); break;
                }
                sm86_lane_mix(119,w,cap->dst,cap->x,cap->xh,cap->y,cap->rinv,a,cap->packed,cap->inj,hh);
            } else if (mode >= 154) {
                hc_partition_run(mode,w,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,hh,cap->x,cap->xh,cap->packed,a);
            } else if (mode >= 133) {
                auto launch = [&]<int W,int D,int U>() {
                    const auto& hd = D & 512 ? compact[i] : w;
                    const auto& hu = U & 512 ? compact[i] : w;
                    sm86_joined_hcd<true,D><<<72,256,0,a>>>(hd.fd.q,hd.fd.s,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,w.uq);
                    sm86_lane_up<W,U><<<(512+W-1)/W,W*32,0,a>>>(hu.uq,hu.us,hu.norm,cap->dst,cap->x,cap->xh,
                                                               cap->y,cap->rinv,cap->packed,cap->inj,hh);
                };
                switch (mode) {
                    case 133: launch.template operator()<8,104,13>(); break;
                    case 134: launch.template operator()<8,616,13>(); break;
                    case 135: launch.template operator()<8,104,525>(); break;
                    case 136: launch.template operator()<8,616,525>(); break;
                    case 137: launch.template operator()<8,1128,13>(); break;
                    case 138: launch.template operator()<8,104,1037>(); break;
                    case 139: launch.template operator()<8,1128,1037>(); break;
                    case 140: launch.template operator()<7,104,13>(); break;
                    case 141: launch.template operator()<6,104,13>(); break;
                    case 142: launch.template operator()<5,104,13>(); break;
                    case 143: launch.template operator()<4,104,13>(); break;
                    case 144: launch.template operator()<7,616,525>(); break;
                    case 145: launch.template operator()<6,616,525>(); break;
                    case 146: launch.template operator()<5,616,525>(); break;
                    case 147: launch.template operator()<4,616,525>(); break;
                    case 148: launch.template operator()<8,616,517>(); break;
                    case 149: launch.template operator()<8,616,533>(); break;
                    case 150: launch.template operator()<8,616,541>(); break;
                    case 151: launch.template operator()<8,616,557>(); break;
                    case 152: launch.template operator()<8,616,589>(); break;
                    case 153: launch.template operator()<8,616,621>(); break;
                    default: return;
                }
            } else if (mode >= 130) {
                auto launch = [&]<int L>() {
                    sm86_joined_hcd<true,104+128*L><<<72,256,0,a>>>(w.fd.q,w.fd.s,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,w.uq);
                    sm86_lane_up<8,13+128*L><<<64,256,0,a>>>(w.uq,w.us,w.norm,cap->dst,cap->x,cap->xh,
                                                            cap->y,cap->rinv,cap->packed,cap->inj,hh);
                };
                if (mode == 130) launch.template operator()<1>();
                else if (mode == 131) launch.template operator()<2>();
                else launch.template operator()<3>();
            } else if (mode >= 81) {
                sm86_lane_down(mode,w,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,a);
                sm86_lane_mix(mode,w,cap->dst,cap->x,cap->xh,cap->y,cap->rinv,a,cap->packed,cap->inj,hh);
            } else if (mode >= 51 && mode <= 54)
                sm86_hc_joint(mode,w,R,cap->dst,cap->y,cap->inj,cap->rinv,pp,hh,cap->x,cap->xh,cap->packed,true,a);
            else {
                CUDA_CHECK(cudaEventRecord(fire,a));
                CUDA_CHECK(cudaStreamWaitEvent(b,fire,0));
                sm86_shadow_norm(R,1,cap->y,cap->inj,cap->rinv,cap->dst,b);
                CUDA_CHECK(cudaEventRecord(done,b));
                sm86_band_launch(mode >= 71 ? 46 : mode,w,R,pp,cap->y,cap->inj,a);
                CUDA_CHECK(cudaStreamWaitEvent(a,done,0));
                (mode >= 71 ? sm86_split_up : sm86_band_up)(mode,w,cap->dst,cap->x,cap->xh,cap->y,cap->rinv,a,cap->packed,nullptr,0,cap->inj,hh);
            }
#ifdef SM86_DN_CHAIN
            if (mode == 184) mode = requested;
#endif
        };
        for (int j = 0; j < nblocks; ++j) {
            CUDA_CHECK(cudaMemcpyAsync(cap,init,sizeof(*init),cudaMemcpyDeviceToDevice,a));
            run(j,true);
            CUDA_CHECK(cudaStreamSynchronize(a));
            CUDA_CHECK(cudaMemcpy(got.data(),cap,sizeof(*init),cudaMemcpyDeviceToHost));
            if (mode == 46) {
                gold = got;
                CUDA_CHECK(cudaMemcpyAsync(cap,init,sizeof(*init),cudaMemcpyDeviceToDevice,a));
                run(j,true);
                CUDA_CHECK(cudaStreamSynchronize(a));
                CUDA_CHECK(cudaMemcpy(got.data(),cap,sizeof(*init),cudaMemcpyDeviceToHost));
            } else {
                std::swap(got,gold);
                CUDA_CHECK(cudaMemcpyAsync(cap,init,sizeof(*init),cudaMemcpyDeviceToDevice,a));
                const int old = mode; mode = 46;
                run(j,true); mode = old;
                CUDA_CHECK(cudaStreamSynchronize(a));
                CUDA_CHECK(cudaMemcpy(got.data(),cap,sizeof(*init),cudaMemcpyDeviceToHost));
            }
            if (got != gold) {
                auto k = std::mismatch(got.begin(),got.end(),gold.begin()).first-got.begin();
                printf("BAD %d set %d word %zu ref %08x got %08x\n",mode,j,size_t(k),got[k],gold[k]);
                return 1;
            }
        }
        if (getenv("PROFILE")) {
            CUDA_CHECK(cudaProfilerStart());
            for (int i = 0; i < 3; ++i) run(i,false);
            CUDA_CHECK(cudaStreamSynchronize(a));
            CUDA_CHECK(cudaProfilerStop());
        }
        cudaGraph_t g;
        cudaGraphExec_t ex;
        CUDA_CHECK(cudaStreamBeginCapture(a,cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < nblocks; ++i) run(i,false);
        CUDA_CHECK(cudaStreamEndCapture(a,&g));
        CUDA_CHECK(cudaGraphInstantiate(&ex,g,nullptr,nullptr,0));
        CUDA_CHECK(cudaGraphDestroy(g));
        graphs.push_back(ex);
    }
    std::vector<int> ids(modes.size());
    std::iota(ids.begin(),ids.end(),0);
    std::mt19937 gen(86);
    std::vector<std::vector<float>> times(modes.size());
    for (int trial = -4; trial < 15; ++trial) {
        std::shuffle(ids.begin(),ids.end(),gen);
        for (int j : ids) {
            CUDA_CHECK(cudaEventRecord(x,a));
            for (int k = 0; k < 8; ++k) CUDA_CHECK(cudaGraphLaunch(graphs[j],a));
            CUDA_CHECK(cudaEventRecord(y,a));
            CUDA_CHECK(cudaEventSynchronize(y));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,x,y));
            if (trial >= 0) times[j].push_back(ms*1000.f/(8*nblocks));
        }
    }
    for (unsigned j = 0; j < modes.size(); ++j) {
        auto& t = times[j];
        std::sort(t.begin(),t.end());
        printf("HC,%d,%zu,%.4f,%.4f,%.4f\n",modes[j],gold.size()*nblocks,t[3],t[7],t[11]);
    }
    return 0;
}
}
int main(int argc, char** argv) { return flash::hc_experiment(argc,argv); }
