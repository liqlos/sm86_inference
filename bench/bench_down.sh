#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -lineinfo \
     -Ibuild/engine/src -DQE_Q35=1 -DQE_Q35_COMPACT_PENDING=1 -O3 bench/down_bench.cu -Lbuild \
     -lqflash_q35 -Xlinker -rpath -Xlinker "$PWD/build" -Xptxas=-v -o build/down_bench
