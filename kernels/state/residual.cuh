struct Sm86Residual {
    const float *r, *inj;
    float* next;
    __half* packed;

    __device__ __forceinline__ void write(int branch, int row, int d, float y) const {
        const int stream = row * HC + branch, ix = stream * H + d;
        const int k = branch * H + d;
        const int off = k / 32 * 256 + row * 32 + (k / 2 % 4) * 8 + (k / 8 % 4) * 2 + k % 2;
        const float v = __fmaf_rn(inj[stream], y, r[ix]);
        next[ix] = v;
        packed[off] = __float2half_rn(v);
    }
};
