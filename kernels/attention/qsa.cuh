inline void sm86_qtail(const AttnDst& dst, int splits, int m, const float* proj, int ld,
                       bf16* out, int ldo, const Xchg& xc, Plan p, int gate_off, bool rot, cudaStream_t st) {
    k_attn_mcomb1<<<dim3(NQ, m), HD, 0, st>>>(dst, splits, m, proj, ld, out, ldo, xc, p, gate_off, rot);
}
