#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
engine=build/mtp271/engine/src
out=build/gdn_rows
mkdir -p "$out"
awk '/^\/\/ k_dn_conv_d per segment/ {copy=1} /^\/\/ k_idx_prep per segment/ {copy=0} copy' \
    "$engine/models/qfn/step_rows.cuh" >"$out/stock_rows.cuh"
grep -q 'k_dn_rec_bq' "$out/stock_rows.cuh"
flags=(-std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"'
       -I"$engine" -Ibuild/mtp271/gen -I"$out" -Ikernels/state)
nvcc -arch=sm_86 "${flags[@]}" -Xptxas=-v --keep --keep-dir "$out" bench/gdn_rows_bench.cu -o "$out/gdn_rows_bench" \
    "$@" 2>"$out/build.log"
