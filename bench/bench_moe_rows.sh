#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
engine=build/mtp271/engine/src
out=build/moe_rows
mkdir -p "$out"
flags=(-std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"'
       -I"$engine" -Ibuild/mtp271/gen -Ikernels/moe)
nvcc -arch=sm_86 "${flags[@]}" -Xptxas=-v --keep --keep-dir "$out" bench/moe_rows_bench.cu -o "$out/moe_rows_bench" \
    "$@" 2>"$out/build.log"
