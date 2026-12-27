template<int Tail, bool Stream, bool Early, bool LoadScale, int Fuse = 0, int One = 0>
static __global__ void __launch_bounds__(320, 2) sm86_dense_tail(const uint4* __restrict__ q, const bf16* __restrict__ s,
        float* __restrict__ y, int m, Sm86Residual res = {}) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, id = warp % 5;
    const int lo = id * 32 / 5, hi = (id + 1) * 32 / 5;
    const bool second = warp >= 5;
    const int start = second ? hi - Tail : lo, end = second ? hi : hi - Tail;
    const uint4* qp = q + r * 4096 + lane;
    const bf16* sp = s + r * 512 + g;
    constexpr bool slim = One & 2;
    using Vec = std::conditional_t<slim, float2, float4>;
    constexpr int width = slim ? 8 : 32;
    const int off = slim ? g : lane;
    __shared__ Vec tail[5][Tail][width];
    __shared__ float2 scales[5][Tail][width];
    __shared__ Vec p[5][width];
    constexpr int Max = (7 - Tail) > Tail ? 7 - Tail : Tail;
    uint4 weights[Early ? Max : 1][4];
    auto load = [&](int i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4& w = weights[Early ? i : 0][k];
            const auto src = qp + ((start + i) * 4 + k) * 32;
            if constexpr (Stream) {
                asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(src));
            } else w = __ldg(src);
        }
    };
    float a[4] = {};
    if constexpr (Early) {
#pragma unroll
        for (int i = 0; i < Max; ++i) if (start + i < end) load(i);
    }
#pragma unroll
    for (int i = 0; i < Max; ++i) {
        if (start + i >= end) break;
        if constexpr (!Early) load(i);
        const int j = start + i;
        float c[4] = {};
        float s0 = __bfloat162float(sp[j * 16]), s8 = __bfloat162float(sp[j * 16 + 8]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 w = weights[Early ? i : 0][k];
            const uint4 b = __ldg(packed_x + (j * 4 + k) * 32 + ((One & 1) ? t : lane));
            multiply(c, w.x, w.y, b.x, b.y);
            multiply(c, w.z, w.w, b.z, b.w);
        }
        if (second && i < Tail) {
            if constexpr (slim) {
                if (!t) tail[id][i][off] = make_float2(c[0],c[2]);
            } else tail[id][i][off] = make_float4(c[0],c[1],c[2],c[3]);
            if (!LoadScale && (!slim || !t)) scales[id][i][off] = make_float2(s0,s8);
        } else {
#pragma unroll
            for (int d = 0; d < 4; d += slim ? 2 : 1) a[d] = __fmaf_rn(c[d], d < 2 ? s0 : s8, a[d]);
        }
    }
    __syncthreads();
    if (!second && (!slim || !t)) {
#pragma unroll
        for (int i = 0; i < Tail; ++i) {
            const Vec c = tail[id][i][off];
            const int j = hi - Tail + i;
            const float s0 = LoadScale ? __bfloat162float(sp[j * 16]) : scales[id][i][off].x;
            const float s8 = LoadScale ? __bfloat162float(sp[j * 16 + 8]) : scales[id][i][off].y;
            a[0] = __fmaf_rn(c.x, s0, a[0]);
            if constexpr (slim) a[2] = __fmaf_rn(c.y, s8, a[2]);
            else {
                a[1] = __fmaf_rn(c.y, s0, a[1]);
                a[2] = __fmaf_rn(c.z, s8, a[2]);
                a[3] = __fmaf_rn(c.w, s8, a[3]);
            }
        }
        if constexpr (slim) p[id][off] = make_float2(a[0],a[2]);
        else p[id][off] = make_float4(a[0],a[1],a[2],a[3]);
    }
    __syncthreads();
    if (warp >= (Fuse == 1 ? 4 : 1) || (slim && t)) return;
    if constexpr (Fuse == 1) {
        const float4 c = p[0][lane];
        a[0] = c.x; a[1] = c.y; a[2] = c.z; a[3] = c.w;
    }
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        const Vec c = p[i][off];
        a[0] += c.x;
        if constexpr (slim) a[2] += c.y;
        else { a[1] += c.y; a[2] += c.z; a[3] += c.w; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tok = t * 2 + i % 2;
        if (tok < m) {
            const int d = r * 16 + g + (i / 2) * 8;
            if (!warp) y[tok * 2048 + d] = a[i];
            if constexpr (Fuse == 1) res.write(warp, tok, d, a[i]);
            if constexpr (Fuse == 2) {
#pragma unroll
                for (int j = 0; j < HC; ++j) res.write(j, tok, d, a[i]);
            }
        }
    }
}

static void dense_tail(int mode, const W8& w, float* y, int m, cudaStream_t st) {
    auto run = [&]<int Tail, bool Stream, bool Early, bool LoadScale>() {
        sm86_dense_tail<Tail, Stream, Early, LoadScale><<<128, 320, 0, st>>>(w.q, w.s, y, m);
    };
    if (mode == 12) run.template operator()<3, true, true, false>();
    else if (mode == 13) run.template operator()<3, true, false, false>();
    else if (mode == 14) run.template operator()<3, false, true, false>();
    else if (mode == 15) run.template operator()<3, false, false, false>();
    else if (mode == 16) run.template operator()<4, true, true, false>();
    else if (mode == 17) run.template operator()<3, true, true, true>();
    else std::abort();
}


void sm86_dense_commit(int mode, const W8& w, float* y, int m, cudaStream_t st, Sm86Residual res) {
    auto run = [&]<int Fuse>() {
        sm86_dense_tail<3, true, false, false, Fuse><<<128, 320, 0, st>>>(w.q, w.s, y, m, res);
    };
    if (mode == 27) run.template operator()<1>();
    else run.template operator()<2>();
}
