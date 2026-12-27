#pragma once

// Four independent nonzero magnitudes per PRMT. A negative byte is 256-m,
// so neither the sign correction nor the final addition can carry to a neighbour.
template<int Method>
static __device__ __forceinline__ uint32_t sm86_kf_four(uint32_t idx, uint32_t signs) {
    const unsigned v = qe_prmt(kKfS0, kKfS1, idx);
    if constexpr (Method == 0) {
        const unsigned one = (signs >> 7) & 0x01010101u;
        return (v ^ (one * 255u)) + one;
    } else {
        const unsigned neg = qe_prmt(signs, 0, 0xba98);
        if constexpr (Method == 2) {
            const unsigned minus = qe_prmt(0xd5e2eefau, 0x81a0b5c6u, idx);
            return (neg & minus) | (~neg & v);
        }
        const unsigned one = Method == 1 ? (signs >> 7) & 0x01010101u : neg & 0x01010101u;
        return (v ^ neg) + one;
    }
}

template<int Mode>
static __device__ __forceinline__ void sm86_kf_reg(uint32_t w, uint32_t& rg, uint32_t& rg8) {
    constexpr bool direct = Mode >= 29;
    constexpr int method = Mode - (direct ? 29 : 25);
    const unsigned sel = w & 0x77777777u;
    const unsigned a = sm86_kf_four<method>(sel, w), b = sm86_kf_four<method>(sel >> 16, w << 4);
    if constexpr (direct) {
        rg = a;
        rg8 = b;
    } else {
        rg = qe_prmt(a,b,0x5140);
        rg8 = qe_prmt(a,b,0x7362);
    }
}

static __device__ __forceinline__ void sm86_kf_direct_half(uint32_t q, uint32_t a[4]) {
    const uint32_t i = q & 0x77777777u;
    const uint32_t l0 = qe_prmt(kKfLo0,kKfLo1,i), h0 = qe_prmt(kKfHi0,kKfHi1,i) | (q & 0x80808080u);
    const uint32_t l1 = qe_prmt(kKfLo0,kKfLo1,i >> 16), h1 = qe_prmt(kKfHi0,kKfHi1,i >> 16) | ((q << 4) & 0x80808080u);
    a[0] = qe_prmt(l0,h0,0x6240);
    a[1] = qe_prmt(l1,h1,0x6240);
    a[2] = qe_prmt(l0,h0,0x7351);
    a[3] = qe_prmt(l1,h1,0x7351);
}
