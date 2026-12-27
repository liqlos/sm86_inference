#define QE_FLASH_DEV_TU
#include "idle_probe.cuh"
#include "flash/flash.h"

namespace flash {

static __device__ float sm86_bf_parts[8 * 8 * (640 + 64)];

static __device__ float* bf_parts(int n) {
    return sm86_bf_parts + (n == 64 ? 0 : 8 * 8 * 64);
}

template<int D, bool Ca, bool Split=false>
static __global__ void __launch_bounds__(256) sm86_bf_project(const uint4* __restrict__ w, const bf16* __restrict__ x,
                                                       float* __restrict__ out, int n, int m) { QE_IDLE_PROBE_SITE;
    const int tile = blockIdx.x, warp = Split ? blockIdx.y : threadIdx.x / 32, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const uint4* p = w + (tile * 128 + warp * 16) * 32 + lane;
    const unsigned* b = reinterpret_cast<const unsigned*>(x + (g < m ? g : 0) * H + warp * 256 + 2 * t);
    float c[4] = {};
#pragma unroll 1
    for (int j=0;j<16;j+=D) {
        uint4 a[D];
        unsigned u[D], v[D];
#pragma unroll
        for (int i=0;i<D;++i) {
            if constexpr (Ca) a[i] = __ldg(p + (j+i)*32);
            else asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[i].x),"=r"(a[i].y),"=r"(a[i].z),"=r"(a[i].w) : "l"(p+(j+i)*32));
            u[i] = b[8*(j+i)];
            v[i] = b[8*(j+i)+4];
        }
#pragma unroll
        for (int i=0;i<D;++i)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                    : "r"(a[i].x),"r"(a[i].y),"r"(a[i].z),"r"(a[i].w),"r"(u[i]),"r"(v[i]));
    }
    if constexpr (Split) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 2*t + (i&1);
            if (r < m) bf_parts(n)[(warp*m+r)*n + tile*16 + g + i/2*8] = c[i];
        }
        return;
    }
    __shared__ float4 partial[8][32];
    partial[warp][lane] = make_float4(c[0],c[1],c[2],c[3]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int j=1;j<8;++j) {
        float4 p = partial[j][lane];
        c[0] += p.x; c[1] += p.y; c[2] += p.z; c[3] += p.w;
    }
#pragma unroll
    for (int i=0;i<4;++i) {
        int r = 2*t + (i&1);
        if (r < m) out[r*n + tile*16 + g + i/2*8] = c[i];
    }
}

static __global__ void sm86_bf_split_finish(float* __restrict__ out, int n, int m) {
    const float* tmp = bf_parts(n);
    const int tile = blockIdx.x;
    for (int i = threadIdx.x; i < m * 16; i += blockDim.x) {
        const int row = i / 16, col = tile * 16 + i % 16;
        float c = tmp[row * n + col];
#pragma unroll
        for (int part = 1; part < 8; ++part) c += tmp[(part * m + row) * n + col];
        out[row * n + col] = c;
    }
}

void sm86_bf(int mode,const W16& w,const bf16* x,float* y,int m,cudaStream_t st) {
    CHECK(w.k==H && (w.n==64 || w.n==640) && m<=8 && pick_warps(w.n/16,H/16)==8,"sm86 BF16 dimensions");
    if (mode >= 6) {
        auto split = mode == 6 ? sm86_bf_project<4,false,true> :
                     mode == 7 ? sm86_bf_project<8,false,true> : sm86_bf_project<16,false,true>;
        split<<<dim3(w.n / 16,8),32,0,st>>>(w.w,x,nullptr,w.n,m);
        sm86_bf_split_finish<<<w.n / 16,32,0,st>>>(y,w.n,m);
        return;
    }
    auto k = mode==1 ? sm86_bf_project<4,false> : mode==2 ? sm86_bf_project<8,false> :
             mode==3 ? sm86_bf_project<16,false> : mode==4 ? sm86_bf_project<8,true> : sm86_bf_project<16,true>;
    k<<<w.n/16,256,0,st>>>(w.w,x,y,w.n,m);
}

static __device__ __forceinline__ void sm86_radix(const unsigned* h, unsigned kth, uint2* result) {
    const int lane = threadIdx.x & 31;
    const uint4 p = reinterpret_cast<const uint4*>(h)[63 - 2 * lane];
    const uint4 q = reinterpret_cast<const uint4*>(h)[62 - 2 * lane];
    unsigned group = ((p.x + p.y) + (p.z + p.w)) + ((q.x + q.y) + (q.z + q.w));
    unsigned inc = group;
#pragma unroll
    for (int off = 1; off < 32; off *= 2) {
        const unsigned prev = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += prev;
    }
    if (inc - group < kth && inc >= kth) {
        unsigned rem = kth - (inc - group);
        const unsigned hi = p.x + p.y + p.z + p.w;
        int digit = 255 - lane * 8;
        const uint4 r = rem <= hi ? p : q;
        if (rem > hi) { rem -= hi; digit -= 4; }
        const unsigned pair = r.w + r.z;
        const unsigned first = rem <= pair ? r.w : r.y;
        if (rem > pair) { rem -= pair; digit -= 2; }
        if (rem > first) { rem -= first; --digit; }
        *result = make_uint2(digit, rem);
    }
}

template<int Threads, int Items, int Policy>
static __global__ void __launch_bounds__(Threads) sm86_cut(const float* __restrict__ scores, int stride,
        const int* __restrict__ pos, int* __restrict__ ids, int* __restrict__ counts, unsigned* seq) { QE_IDLE_PROBE_SITE;
    static_assert(IDX_R == 4 && IDX_TOPB == 512);
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (Policy >= 2 ? (*pos + row + 1) : (pos[row] + 1)) / IDX_R;
    if (!row && !tid) ++*seq;
    if (n <= IDX_TOPB) {
        if (!tid) counts[row] = -1;
        return;
    }
    const int begin = warp * Items * 32 + lane;
    unsigned key[Items];
    __shared__ __align__(16) unsigned hist[4][256];
    __shared__ uint2 part[4];
    __shared__ int sizes[32];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = begin + j * 32;
        const unsigned x = i < n ? __float_as_uint(scores[row * stride + i]) : 0;
        key[j] = i < n ? (x & 0x80000000u ? ~x : x | 0x80000000u) : 0;
    }
    if (tid < 256) reinterpret_cast<uint4*>(hist)[tid] = {};
    __syncthreads();
    unsigned prefix = 0, k = IDX_TOPB;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const unsigned mask = pass == 0 ? 0 : 0xffffffffu << (shift + 8);
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const unsigned x = key[j], v = (x >> shift) & 255;
            const bool hit = (x & mask) == prefix && (pass || begin + j * 32 < n);
            if ((Policy & 1) && pass == 0) {
                const unsigned set = __match_any_sync(0xffffffffu, v) & __ballot_sync(0xffffffffu, hit);
                if (hit && !(set & ((1u << lane) - 1))) atomicAdd(&hist[pass][v], __popc(set));
            } else if (hit) atomicAdd(&hist[pass][v], 1u);
        }
        __syncthreads();
        if (!warp) sm86_radix(hist[pass], k, part + pass);
        __syncthreads();
        const uint2 v = part[pass];
        prefix |= v.x << shift;
        k = v.y;
    }
    int offset[Items], sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const bool hit = key[j] >= prefix && begin + j * 32 < n;
        const unsigned hits = __ballot_sync(0xffffffffu, hit);
        offset[j] = hit ? sum + __popc(hits & ((1u << lane) - 1)) : -1;
        sum += __popc(hits);
    }
    if (!lane) sizes[warp] = sum;
    __syncthreads();
    const int base = __reduce_add_sync(0xffffffffu, lane < warp ? sizes[lane] : 0);
    if (tid == Threads - 32) counts[row] = base + sum;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (offset[j] >= 0) ids[row * stride + base + offset[j]] = begin + j * 32;
}

#include "idx_cut.cuh"
#include "idx_threshold.cuh"
#include "idx_long.cuh"

void sm86_choose(int mode, int m, const float* scores, int stride, const int* pos, int* sel,
                 int* nsel, unsigned* seq, cudaStream_t st) {
    if (mode >= 16) {
        const bool prefill = mode >= 32;
        if (stride > 32768) {
            CHECK(stride <= 131072, "sm86 long index width");
            sm86_long_select(mode - (prefill ? 31 : 15), prefill, m, scores, stride, pos, sel, nsel, seq, st);
            return;
        }
        mode = prefill ? 7 : 12;
    }
    if (mode >= 10) {
        auto run = [&]<bool Group, int Shift, bool Prefill = false>() {
            auto go = [&]<int Items>() {
                sm86_threshold<Items, Group, Shift, Prefill><<<m, 1024, 0, st>>>(scores, stride, pos, sel, nsel, seq);
            };
            if (stride <= 4096) go.template operator()<4>();
            else if (stride <= 8192) go.template operator()<8>();
            else if (stride <= 18432) go.template operator()<18>();
            else go.template operator()<32>();
        };
        if (mode == 10) run.template operator()<false, 0>();
        else if (mode == 11) run.template operator()<true, 0>();
        else if (mode == 12) run.template operator()<false, 16>();
        else if (mode == 13) run.template operator()<true, 16>();
        else if (mode == 14) run.template operator()<false, 17>();
        else if (mode == 15) run.template operator()<true, 17>();
        return;
    }
    if (mode == 9 && sm86_cut_parallel(m, scores, stride, pos, sel, nsel, seq, st)) return;
    if (mode == 9) mode = 4;
    auto launch = [&]<int Threads, int Policy>() {
        auto run = [&]<int I>() {
            sm86_cut<Threads, I, Policy><<<m, Threads, 0, st>>>(scores, stride, pos, sel, nsel, seq);
        };
        if (stride <= Threads * 4) run.template operator()<4>();
        else if (stride <= Threads * 8) run.template operator()<8>();
        else if (stride <= Threads * 12) run.template operator()<12>();
        else if (stride <= Threads * 18) run.template operator()<18>();
        else run.template operator()<32>();
    };
    if (mode == 6 && stride <= 16384) launch.template operator()<512, 3>();
    else if (mode == 8) launch.template operator()<1024, 2>();
    else if (mode >= 6) launch.template operator()<1024, 3>();
    else if (mode == 2 && stride <= 16384) launch.template operator()<512, 0>();
    else if (mode == 3 && stride <= 16384) launch.template operator()<512, 1>();
    else if (mode == 4) launch.template operator()<1024, 0>();
    else launch.template operator()<1024, 1>();
}

template<int N, int Mode>
static __global__ void __launch_bounds__(N) sm86_score(const bf16* __restrict__ keys, const float* __restrict__ q,
        const int* __restrict__ pos, const int* __restrict__ base, int cols, float* __restrict__ dst) { QE_IDLE_PROBE_SITE;
    static_assert(IDX_HD == 128 && IDX_NH == 4);
    const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int n = (pos[row] + 1) / 4, first = N * blockIdx.x;
    if (n <= IDX_TOPB || first >= n) return;
    const uint4* src = reinterpret_cast<const uint4*>(keys + (size_t(base[row] / 4) + first) * 128);
    const int i = first + tid;
    __shared__ float4 qs[128];
    __shared__ __align__(16) uint4 data[Mode ? N : 1][Mode ? 17 : 1];
    if constexpr (Mode) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int t = (tid + j * N) >> 4, k = lane & 15;
            if (first + t < n) {
                auto sh = static_cast<unsigned>(__cvta_generic_to_shared(&data[t][k]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sh), "l"(src + t * 16 + k) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (int j = tid; j < 128; j += N) qs[j] = reinterpret_cast<const float4*>(q)[row * 128 + j];
    if constexpr (Mode) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (i >= n) return;
    float acc[4] = {};
#pragma unroll 2
    for (int j = 0; j < 16; ++j) {
        const uint4 v = Mode ? data[tid][j] : __ldg(src + tid * 16 + j);
        const bf162* a = reinterpret_cast<const bf162*>(&v);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float2 p = __bfloat1622float2(a[b * 2]), r = __bfloat1622float2(a[b * 2 + 1]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 x = qs[h * 32 + j * 2 + b];
                acc[h] = __fmaf_rn(x.x, p.x, acc[h]);
                acc[h] = __fmaf_rn(x.y, p.y, acc[h]);
                acc[h] = __fmaf_rn(x.z, r.x, acc[h]);
                acc[h] = __fmaf_rn(x.w, r.y, acc[h]);
            }
        }
    }
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) sc += fmaxf(acc[h], 0.f);
    dst[row * cols + i] = sc * rsqrtf(128.f);
}

void sm86_score_launch(int mode, int m, const bf16* keys, const float* q, const int* pos, const int* base,
                       int stride, float* dst, cudaStream_t st) {
    auto launch = [&]<int N, int M>() {
        sm86_score<N, M><<<dim3((stride + N - 1) / N, m), N, 0, st>>>(keys, q, pos, base, stride, dst);
    };
    if (mode == 1) launch.template operator()<32, 0>();
    else if (mode == 2) launch.template operator()<64, 0>();
    else if (mode == 3) launch.template operator()<128, 0>();
    else if (mode == 4) launch.template operator()<32, 1>();
    else if (mode == 5) launch.template operator()<64, 1>();
    else launch.template operator()<128, 1>();
}

}
