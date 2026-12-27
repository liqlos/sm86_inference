template<int Stage>
static __global__ void __launch_bounds__(512, 2) sm86_grid_moe(const MoeJob* __restrict__ jobs,
        const float* __restrict__ jw, const __half* __restrict__ x, __half* __restrict__ act, float* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid / 32, g = lane / 4, idx = blockIdx.x;
    const int job = idx / 4, tile = (idx % 4) * 4 + w / 4;
    const uint4* q = jobs[job].gq;
    __shared__ float2 part[16][8];
    __shared__ uint4 pref[Stage ? 2560 : 1];
    auto prefetch = [&] {
#pragma unroll
        for (int j = w; j < 36; j += 16) {
            const int count = j >= 32 ? 4 : 2;
            const uint4* source = jobs[j].dq + idx * count * 32 + lane;
            auto* p = pref + (j >= 32 ? 2048 + (j - 32) * 128 : j * 64) + lane;
#pragma unroll
            for (int i = 0; i < count; ++i) {
                unsigned d = (unsigned)__cvta_generic_to_shared(p + i * 32);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(source + i * 32));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    if constexpr (Stage == 1) prefetch();
    float a[4] = {};
    gate_up<false, false>(a, q, reinterpret_cast<const __half*>(q + GG_Q / 16), x, tile, 1);
    if constexpr (Stage == 2) prefetch();
    if (!(lane & 3)) part[w][g] = make_float2(a[0], a[2]);
    __syncthreads();
    if (w < 4) {
        float2 v = part[w * 4][g];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            const auto r = part[w * 4 + i][g];
            v.x += r.x; v.y += r.y;
        }
        if (!(lane & 3)) {
            const float val = (v.x / (1.f + __expf(-v.x))) * v.y;
            store_xh(act + job * MAXM * GRP, ((idx % 4) * 4 + w) * 8 + g, val * jw[job * MAXM]);
        }
    }
    if (idx < 4 && tid < GRP)
        store_xh(act + (32 + idx) * MAXM * GRP, tid, shared_gate[idx * GRP + tid] * jw[(32 + idx) * MAXM]);
    if constexpr (Stage) asm volatile("cp.async.wait_group 0;" ::: "memory");
    cooperative_groups::this_grid().sync();
    if (w < 8) {
        float sum[4] = {};
        auto span = [&]<bool Sh>() {
            const int n = Sh ? 4 : w == 7 ? 1 : 4 + (w & 1);
            const int base = Sh ? 32 : w * 36 / 8;
#pragma unroll 1
            for (int i = 0; i < n; i++) {
                const int j = base + i;
                Fragment<Sh> f;
                const uint4* dq = jobs[j].dq;
                const auto* p = Stage ? pref + (Sh ? 2048 + (j - 32) * 128 : j * 64) :
                                        dq + idx * (Sh ? 128 : 64);
#pragma unroll
                for (int z = 0; z < (Sh ? 4 : 2); ++z) f.w[z] = p[lane + z * 32];
                if constexpr (Sh) {
                    const auto* s = reinterpret_cast<const bf16*>(dq + SH8_DQ / 16) + idx * 16 + g;
                    f.s0 = __bfloat162float(s[0]) * (16.f * kXhScale);
                    f.s8 = __bfloat162float(s[8]) * (16.f * kXhScale);
                } else {
                    const auto* s = reinterpret_cast<const __half*>(dq + GD_Q / 16) + idx * 16 + g;
                    f.s0 = __half2float(s[0]) * kXhScale;
                    f.s8 = __half2float(s[8]) * kXhScale;
                }
                const auto* b = reinterpret_cast<const uint4*>(act + j * MAXM * GRP + (lane & 3) * 16);
                f.x[0] = b[0]; f.x[1] = b[1]; f.x[2] = b[8]; f.x[3] = b[9];
                f.accumulate(sum);
            }
        };
        span.template operator()<false>();
        if (w == 7) span.template operator()<true>();
        if (!(lane & 3)) part[w][g] = make_float2(sum[0], sum[2]);
    }
    __syncthreads();
    if (tid < 8) {
        float2 v = part[0][tid];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            auto a = part[i][tid];
            v.x += a.x; v.y += a.y;
        }
        out[idx * 16 + tid] = v.x + 0.f;
        out[idx * 16 + tid + 8] = v.y + 0.f;
    }
}

static void sm86_grid_launch(int mode, const MoeJob* jobs, const float* jw, const __half* x,
                             __half* act, float* out, cudaStream_t st) {
    void* args[]{&jobs, &jw, &x, &act, &out};
    auto k = mode == 1 ? sm86_grid_moe<0> : mode == 2 ? sm86_grid_moe<1> : sm86_grid_moe<2>;
    CUDA_CHECK(cudaLaunchCooperativeKernel((const void*)k, 128, 512, args, 0, st));
}
