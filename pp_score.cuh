template <int Phases>
__global__ void __launch_bounds__(256) sm86_pp_score_mma(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                         const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                         float* __restrict__ scores, const int* __restrict__ kvb0) {
    static_assert(IDX_NH == 4 && IDX_HD == 128 && IT_BLK == 128 && IT_ROWS == 32);
    static_assert(Phases == 1 || Phases == 2);
    extern __shared__ __align__(16) unsigned char pp_score_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(pp_score_sm);
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    const int r0 = blockIdx.y * (64 * Phases), b0 = blockIdx.x * IT_BLK, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rl = min(m, r0 + 64 * Phases) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    for (int i = tid; i < IT_BLK * (IDX_HD / 8); i += 256) {
        const int b = i >> 4, c = i & 15;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(Ks + b * IT_SROW + c * 8);
        if (b0 + b < min(lbmax, nlbl))
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(ikb + (size_t)(b0 + b) * IDX_HD + c * 8));
        else
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;");
#pragma unroll 1
    for (int phase = 0; phase < Phases; ++phase) {
        uint32_t ah[2][IDX_HD / 16][4], al[2][IDX_HD / 16][4];
        int ra[2], rb[2], nlba[2], nlbb[2];
        const int h = g & 3;
#pragma unroll
        for (int z = 0; z < 2; z++) {
            const int rw0 = r0 + phase * 64 + 4 * warp + 32 * z;
            ra[z] = rw0 + (g >> 2);
            rb[z] = rw0 + 2 + (g >> 2);
            const float* qa_p = ra[z] < m ? iq + ((size_t)ra[z] * IDX_NH + h) * IDX_HD : nullptr;
            const float* qb_p = rb[z] < m ? iq + ((size_t)rb[z] * IDX_NH + h) * IDX_HD : nullptr;
#pragma unroll
            for (int kk = 0; kk < IDX_HD / 16; kk++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float* qp = (e & 1) ? qb_p : qa_p;
                    const int c = kk * 16 + 2 * t4 + ((e & 2) ? 8 : 0);
                    const float2 v = qp ? *reinterpret_cast<const float2*>(qp + c) : make_float2(0.f, 0.f);
                    const float hx = __bfloat162float(__float2bfloat16_rn(v.x)), hy = __bfloat162float(__float2bfloat16_rn(v.y));
                    ah[z][kk][e] = bf2_pack(hx, hy);
                    al[z][kk][e] = bf2_pack(v.x - hx, v.y - hy);
                }
            const int posa = *pos0 + ra[z], posb = *pos0 + rb[z];
            const int nbga = (posa + 1) / IDX_R, nbgb = (posb + 1) / IDX_R;
            nlba[z] = ra[z] < m && nbga > IDX_TOPB ? owned_upto(p, IDX_R * nbga - 1) / IDX_R : 0;
            nlbb[z] = rb[z] < m && nbgb > IDX_TOPB ? owned_upto(p, IDX_R * nbgb - 1) / IDX_R : 0;
        }
        if (phase == 0) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
        const float rs = rsqrtf((float)IDX_HD);
#pragma unroll 2
        for (int kg = 0; kg < IT_BLK / 16; kg++) {
            float c[2][2][4] = {};
#pragma unroll
            for (int kk = 0; kk < IDX_HD / 16; kk++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (kg * 16 + (lane & 7) + ((lane >> 4) << 3)) * IT_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int z = 0; z < 2; z++) {
                    mma_bf(c[z][0], ah[z][kk], b[0], b[1]);
                    mma_bf(c[z][1], ah[z][kk], b[2], b[3]);
                    mma_bf(c[z][0], al[z][kk], b[0], b[1]);
                    mma_bf(c[z][1], al[z][kk], b[2], b[3]);
                }
            }
#pragma unroll
            for (int z = 0; z < 2; z++) {
#pragma unroll
                for (int j = 0; j < 2; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        float v = fmaxf(c[z][j][e], 0.f);
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        c[z][j][e] = v;
                    }
                if (h == 0) {
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int lb = b0 + kg * 16 + 8 * j + 2 * t4;
                        if (lb < nlba[z]) scores[(size_t)ra[z] * lbmax + lb] = c[z][j][0] * rs;
                        if (lb + 1 < nlba[z]) scores[(size_t)ra[z] * lbmax + lb + 1] = c[z][j][1] * rs;
                        if (lb < nlbb[z]) scores[(size_t)rb[z] * lbmax + lb] = c[z][j][2] * rs;
                        if (lb + 1 < nlbb[z]) scores[(size_t)rb[z] * lbmax + lb + 1] = c[z][j][3] * rs;
                    }
                }
            }
        }
    }
}

static void sm86_pp_score(int mode, const bf16* ikb, const float* iq, const int* pos0, Plan p, int lbmax, int m,
                          float* scores, const int* kvb0, cudaStream_t st) {
    if (mode == 1)
        sm86_pp_score_mma<1><<<dim3((lbmax + IT_BLK - 1) / IT_BLK, (m + 63) / 64), 256, IT_SMEM, st>>>(ikb, iq, pos0, p, lbmax, m, scores, kvb0);
    else if (mode == 2)
        sm86_pp_score_mma<2><<<dim3((lbmax + IT_BLK - 1) / IT_BLK, (m + 127) / 128), 256, IT_SMEM, st>>>(ikb, iq, pos0, p, lbmax, m, scores, kvb0);
}
