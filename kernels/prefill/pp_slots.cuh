template<int Cache>
__global__ void __launch_bounds__(H / 8) pp_moe_sum_update(SlotBuf slots, const int* __restrict__ inv,
        int shoff, float* __restrict__ R, const float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, col = threadIdx.x, lane = col & 31;
    const int x = lane < TOPK ? inv[t * TOPK + lane] : shoff + t;
    uint4 values[TOPK + 1];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int slot = __shfl_sync(0xffffffffu, x, k);
        values[k] = pp_slot_load<Cache>(slots, slot, col);
    }
    values[TOPK] = pp_slot_load<Cache>(slots, shoff + t, col);
    float a[8];
    pp_add_slot(a, values[TOPK], true);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) pp_add_slot(a, values[k], false);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __fmul_rn(a[i], kSlotScale);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float4* p = reinterpret_cast<float4*>(R + (size_t)t * RW + s * H) + 2 * col;
        const float w = inj[t * HC + s];
        const float4 r0 = p[0], r1 = p[1];
        p[0] = make_float4(__fmaf_rn(w, v[0], r0.x), __fmaf_rn(w, v[1], r0.y),
                           __fmaf_rn(w, v[2], r0.z), __fmaf_rn(w, v[3], r0.w));
        p[1] = make_float4(__fmaf_rn(w, v[4], r1.x), __fmaf_rn(w, v[5], r1.y),
                           __fmaf_rn(w, v[6], r1.z), __fmaf_rn(w, v[7], r1.w));
    }
}
