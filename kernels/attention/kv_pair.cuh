#pragma once

// K pairs columns eight apart within a fragment. V pairs neighbours.
static __device__ __forceinline__ void sm86_write_pair(uint8_t* row, unsigned d, unsigned x, bool key) {
    const unsigned mask = key ? 8 : 1;
    const unsigned y = __shfl_xor_sync(0xffffffffu, x, mask);
    const unsigned half = ((x & 127) << 7) | ((x & 128) << 8) | (y & 127) | ((y & 128) << 7);
    const unsigned at = key ? (d >> 4) * 8 + (d & 7) : d >> 1;
    if (!(d & mask)) reinterpret_cast<unsigned short*>(row)[at] = half;
}

static __device__ __forceinline__ void sm86_kv_bits(unsigned a, unsigned& first, unsigned& second) {
    first = a & 0xbf80bf80u;
    second = ((a & 0x007f007fu) << 7) | ((a & 0x40004000u) << 1);
}

template<bool Key>
static __device__ __forceinline__ void sm86_kv_half(uint4 v, unsigned* dst) {
    const unsigned words[4] = {v.x,v.y,v.z,v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned a,b;
        sm86_kv_bits(words[i],a,b);
        if constexpr (Key) {
            dst[i] = a; dst[i+4] = b;
        } else {
            dst[2*i] = __byte_perm(a,b,0x5410);
            dst[2*i+1] = __byte_perm(a,b,0x7632);
        }
    }
}
