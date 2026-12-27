#include "../kernels/attention/idx.cu"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

static unsigned order(unsigned x) { return x >> 31 ? ~x : x ^ 0x80000000u; }

int main() {
    constexpr int batch = 8, width = 32768;
    float* score;
    int *ids, *counts, *pos;
    unsigned* seq;
    CUDA_CHECK(cudaMalloc(&score, batch * width * 4));
    CUDA_CHECK(cudaMalloc(&ids, batch * width * 4));
    CUDA_CHECK(cudaMalloc(&counts, batch * 4));
    CUDA_CHECK(cudaMalloc(&pos, batch * 4));
    CUDA_CHECK(cudaMalloc(&seq, 4));
    std::mt19937 rng(86);
    std::vector<unsigned> data(batch * width);
    std::vector<int> got(data.size());
    unsigned trials = 0;
    for (int stride : {2048,4096,4097,8192,8193,16384,16512,18432,18433,32768}) {
        for (int kind = 0; kind < 9; ++kind) {
            int size[batch] = {1,512,513,stride-1,stride-63,stride/2+1,stride,stride};
            int ref[batch], length[batch], actual[batch];
            std::vector<int> expected(data.size(), -1);
            for (int b=0; b<batch; ++b) {
                std::vector<unsigned> keys;
                for (int i=0; i<size[b]; ++i) {
                    const unsigned u = rng();
                    const unsigned x = kind == 0 ? u : kind == 1 ? (u & 0x7fffff) | 0x3f800000 :
                        kind == 2 ? 0x41234567 : kind == 3 ? (u & 0x80000000) :
                        kind == 4 ? 0x42000000 + (u & 31) : kind == 5 ? 0xff700000 + (u & 8191) :
                        kind == 6 ? (i < 32 ? 0x41000000 : 0x67000000) + (u & 0xffff) :
                        kind == 7 ? (i < 32 ? 0x7f700000 : 0x00800000) + (u & 0xffff) : u % 513;
                    data[b * stride + i] = x;
                    keys.push_back(order(x));
                }
                length[b] = size[b] * 4 - 1;
                ref[b] = -1;
                if (size[b] > 512) {
                    std::nth_element(keys.begin(), keys.end()-512, keys.end());
                    const unsigned threshold = keys[size[b]-512];
                    ref[b] = 0;
                    for (int i=0; i<size[b]; ++i)
                        if (order(data[b*stride+i]) >= threshold) expected[b*stride+ref[b]++] = i;
                }
            }
            CUDA_CHECK(cudaMemcpy(score, data.data(), 4*data.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(pos,length,sizeof(length),cudaMemcpyHostToDevice));
            for (int mode : {4,9,10,11,12,13,14,15}) {
                CUDA_CHECK(cudaMemset(ids,0xff,got.size()*4));
                CUDA_CHECK(cudaMemset(seq,0,4));
                flash::sm86_choose(mode,batch,score,stride,pos,ids,counts,seq,nullptr);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(got.data(),ids,got.size()*4,cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(actual,counts,sizeof(actual),cudaMemcpyDeviceToHost));
                unsigned n;
                CUDA_CHECK(cudaMemcpy(&n,seq,4,cudaMemcpyDeviceToHost));
                if (got != expected || n != 1 || !std::equal(ref,ref+batch,actual)) {
                    size_t k = std::mismatch(got.begin(),got.end(),expected.begin()).first - got.begin();
                    printf("DIFF mode=%d kind=%d stride=%d offset=%zu seq=%u\n",mode,kind,stride,k,n);
                    return 1;
                }
                trials += batch;
            }
        }
        printf("INDEX,%d,%u\n",stride,trials);
    }
    return 0;
}
