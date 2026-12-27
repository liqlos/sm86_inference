template<int NT, int Order, int Groups, bool L1, bool Pack>
static __global__ void __launch_bounds__(NT) sm86_mix_stage(const float* __restrict__ p, const float* __restrict__ rinv,
        __half* __restrict__ hh, float* __restrict__ inj, const uint4* __restrict__ uq) { QE_IDLE_PROBE_SITE;
    constexpr int span = (LOWRANK + HC + NT - 1) / NT;
    const int i = blockIdx.x;
    const int workers = gridDim.x - Groups;
    const bool is_pf = Order ? i >= workers : i < Groups;
    if (is_pf) {
        const int b = Order ? i - workers : i;
        constexpr int lines = RW * LOWRANK / 128;
        const char* q = reinterpret_cast<const char*>(uq);
#pragma unroll
        for (int l = b * NT + threadIdx.x; l < lines; l += NT * Groups)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(q + l * 128));
    } else {
        const int b = Order ? i : i - Groups;
        blend<L1>(b / span, b % span * NT + threadIdx.x, p, rinv, hh, inj, Pack);
    }
}

template<int NT, int Groups, bool Block, bool Pack, bool L1>
static __global__ void __launch_bounds__(NT) sm86_mix_quad(const float* __restrict__ p, const float* __restrict__ rinv,
        __half* __restrict__ hh, float* __restrict__ inj, const uint4* __restrict__ uq) { QE_IDLE_PROBE_SITE;
    constexpr int Width = NT / 4;
    constexpr int span = (LOWRANK + HC + Width - 1) / Width;
    const int i = blockIdx.x;
    const int workers = gridDim.x - Groups;
    if (i >= workers) {
        const int b = i - workers;
        const char* q = reinterpret_cast<const char*>(uq);
        for (int l = b * NT + threadIdx.x; l < RW * LOWRANK / 128; l += NT * Groups)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(q + l * 128));
        return;
    }
    const int row = i / span;
    const int branch = Block ? threadIdx.x / Width : (threadIdx.x & 31) / 8;
    const int col = Block ? threadIdx.x % Width : 8 * (threadIdx.x / 32) + threadIdx.x % 8;
    const int d = i % span * Width + col;
    float v[NP];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        const float* src = p + ((row * HC + branch) * NP + j) * HCD_ROWS;
        v[j] = d < LOWRANK + HC ? (L1 ? __ldg(src + d) : __ldcg(src + d)) : 0.f;
    }
    float scale[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) scale[c] = rinv[row * HC + c];
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < NP; ++j) a += v[j];
    __shared__ float tmp[Block ? 4 : 1][Block ? Width : 1];
    if constexpr (Block) {
        tmp[branch][col] = a;
        __syncthreads();
        if (branch) return;
    }
    float z = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float t = Block ? tmp[c][col] : __shfl_sync(0xffffffffu, a, c * 8 + threadIdx.x % 8);
        z = __fmaf_rn(t, scale[c], z);
    }
    if (branch || d >= LOWRANK + HC) return;
    z *= .25f;
    const float den = 1.f + __expf(-z);
    if (d < LOWRANK) {
        const __half b = __float2half_rn(z / den);
        hh[row * LOWRANK + d] = b;
        if (Pack) {
            const int index = d / 32 * 256 + row * 32 + (d / 2 % 4) * 8 + (d / 8 % 4) * 2 + d % 2;
            reinterpret_cast<__half*>(hh_pack)[index] = b;
        }
    } else if (inj) inj[row * HC + d - LOWRANK] = 2.f * (1.f / den);
}

static void sm86_run_mix(int mode, bool pack, const uint4* uq, const float* p, const float* rinv, __half* hh,
                         float* inj, int m, cudaStream_t st) {
    auto go = [&]<bool Pack>() {
        auto run = [&]<int NT, int Order, int Groups, bool L1>() {
            constexpr int span = (LOWRANK + HC + NT - 1) / NT;
            sm86_mix_stage<NT, Order, Groups, L1, Pack><<<span * m + Groups, NT, 0, st>>>(p, rinv, hh, inj, uq);
        };
        auto q = [&]<int NT, int Groups, bool Block, bool L1>() {
            const int span = (LOWRANK + HC + NT / 4 - 1) / (NT / 4);
            sm86_mix_quad<NT, Groups, Block, Pack, L1><<<span * m + Groups, NT, 0, st>>>(p, rinv, hh, inj, uq);
        };
        if (mode == 9) q.template operator()<128, 32, true, true>();
        else if (mode == 10) q.template operator()<128, 64, true, false>();
        else if (mode == 11) q.template operator()<64, 64, false, true>();
        else if (mode == 12) q.template operator()<32, 256, false, false>();
        else if (mode == 13) q.template operator()<32, 128, false, true>();
        else if (mode == 14) q.template operator()<128, 64, false, true>();
        else if (mode == 3) run.template operator()<32, 1, 128, true>();
        else if (mode == 4) run.template operator()<32, 0, 128, true>();
        else if (mode == 5) run.template operator()<64, 1, 64, true>();
        else if (mode == 6) run.template operator()<128, 1, 32, true>();
        else if (mode == 7) run.template operator()<32, 1, 256, false>();
        else run.template operator()<64, 0, 128, false>();
    };
    if (pack) go.template operator()<true>();
    else go.template operator()<false>();
}
