template<class T>
static T* sm86_buffer(size_t n, cudaStream_t st) {
    T* p = nullptr;
    CUDA_CHECK(cudaMallocAsync(&p, n * sizeof(T), st));
    return p;
}

static __global__ void sm86_equal_rows(const unsigned* a, const unsigned* b, int stride, int cols,
                                       int m, const PfJob* jobs, const int* njobs, int kind) { QE_IDLE_PROBE_SITE;
    int first = blockIdx.x, n = 1;
    if (jobs) {
        if (first >= *njobs) return;
        const PfJob pj = jobs[first];
        first = pj.aoff;
        n = pj.n;
    }
    if (!threadIdx.x) atomicAdd(pp_words + kind, (unsigned long long)cols * n);
    for (int j = threadIdx.x; j < cols * n; j += blockDim.x) {
        const int row = first + j / cols, col = j % cols, index = row * stride + col;
        if (row >= m || a[index] != b[index]) {
            if (!atomicCAS(pp_words + 8 + kind, 0ull, 1ull))
                printf("pp error kind %d row %d col %d actual %08x ref %08x\n",
                       kind, row, col, row < m ? a[index] : 0, row < m ? b[index] : 0);
        }
    }
}

template<typename T>
static void sm86_match(const T* actual, T* want, int stride, int cols, int m, cudaStream_t st, int kind,
                       const PfJob* jobs = nullptr, const int* njobs = nullptr) {
    sm86_equal_rows<<<m, 256, 0, st>>>(reinterpret_cast<const unsigned*>(actual), reinterpret_cast<const unsigned*>(want),
                                     stride, cols, m, jobs, njobs, kind);
    CUDA_CHECK(cudaFreeAsync(want, st));
}

static __global__ void sm86_equal_slots(SlotBuf sb, const __half* want) { QE_IDLE_PROBE_SITE;
    const int row = blockIdx.x;
    if (sb.cut) {
        sb.lo = sb.cut[sb.p];
        if (row < sb.lo || row >= sb.cut[sb.p + 1]) return;
    }
    const unsigned* x = reinterpret_cast<const unsigned*>(sb.row(row));
    const unsigned* y = reinterpret_cast<const unsigned*>(want + row * H);
    if (!threadIdx.x) atomicAdd(pp_words + 2, (unsigned long long)H / 2);
    for (int i = threadIdx.x; i < H / 2; i += 256)
        if (x[i] != y[i] && !atomicCAS(pp_words + 10, 0ull, 1ull))
            printf("pp error kind 2 row %d col %d actual %08x ref %08x\n", row, i, x[i], y[i]);
}
