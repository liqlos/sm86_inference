template<int K, int Threads, int Backoff>
static __device__ __forceinline__ void sm86_stage_row_bands(unsigned sm, const uint4* __restrict__ w,
        const bf16* __restrict__ s, int nb, const int8_t* __restrict__ x, const float2* __restrict__ sc,
        int offset, int rows) {
    constexpr int nks = K >> 7, vectors = 1024 / Threads;
    const int tid = threadIdx.x - 256;
    const unsigned bs = sm + RM_NST * RM_STAGE, bar = bs + RM_NST * RM_WSS;
    const uint4* q[vectors];
    const int8_t* a[vectors];
#pragma unroll
    for (int i = 0; i < vectors; ++i) {
        const int j = tid + i*Threads;
        q[i] = w + (nb + (j >> 7)) * K + (j & 127);
        a[i] = x + min(rows-1,offset+(j>>3)) * K + (j&7)*16;
    }
#pragma unroll 1
    for (int k = 0; k < nks; ++k) {
        const int slot = k % RM_NST;
        if (k >= RM_NST) rm_wait(bar + 8*(RM_NST + slot), ((k / RM_NST) & 1) ^ 1, Backoff);
        const unsigned base = sm + slot * RM_STAGE;
#pragma unroll
        for (int i = 0; i < vectors; ++i) {
            const int j = tid + i*Threads;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(base + j * 16), "l"(q[i] + k * 128) : "memory");
            const int col = j ^ ((j & 8) >> 1);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(base + 16384 + col*16), "l"(a[i] + k * 128) : "memory");
        }
#pragma unroll
        for (int i = tid; i < 128; i += Threads) {
            const float2* z = sc + min(rows-1,offset+i) * nks + k;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::
                         "r"(base + 32768 + i * 4), "l"(z) : "memory");
        }
        if (tid < 16) {
            const bf16* v = s + ((nb + (tid >> 1)) * nks + k) * 16 + 8 * (tid & 1);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                         "r"(unsigned(bs + slot * RM_WSS + tid * 16)), "l"(v) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar + 8 * slot) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}
