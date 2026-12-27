#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -lineinfo \
     -DQE_Q35=1 -DQE_Q35_COMPACT_PENDING=1 -Xptxas=-v -Ibuild/engine/src -O3 bench/w8_bench.cu kernels/moe/w8.cu -Lbuild -lqflash_q35 -Xlinker -rpath \
     -Xlinker "$PWD/build" -o build/w8_bench
