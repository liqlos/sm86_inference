#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
rev=6c62e6df7fdcff2eb86e2636c5f5825da7a6deab
repo=${QENGINE_ROOT:-../..}
build=build/fast271
label="${rev:0:12}-sm86"
[[ $# == 0 || ( $# == 1 && ( $1 == reference || $1 == mtp ) ) ]] || exit 2
if [[ ${1:-} == reference ]]; then
    build=build/native271
    label=$rev
elif [[ ${1:-} == mtp ]]; then
    build=build/mtp271
fi
mkdir -p "$build/engine"
git -C "$repo" archive "$rev" CMakeLists.txt cmake LICENSE VERSION src server | tar -x -C "$build/engine"
if [[ ${1:-} != reference ]]; then
    patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.7.1/qfn271.patch
    if [[ ${1:-} == mtp ]]; then
        patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.7.1/mtp271.patch
    fi
    cat >>"$build/engine/CMakeLists.txt" <<EOF

target_sources(qflash_q35 PRIVATE "$PWD/kernels/moe/down.cu" "$PWD/kernels/moe/w8.cu" "$PWD/kernels/moe/gu.cu" "$PWD/kernels/state/hc.cu" "$PWD/kernels/attention/idx.cu" "$PWD/kernels/state/gdn.cu")
target_include_directories(qflash_q35 PRIVATE "$PWD/kernels" "$PWD/kernels/attention" "$PWD/kernels/moe" "$PWD/kernels/prefill" "$PWD/kernels/projection" "$PWD/kernels/state" "$PWD/engine/compat271" "$PWD/$build/engine/src/common")
target_include_directories(qwen4_obj PRIVATE "$PWD/kernels" "$PWD/kernels/attention" "$PWD/kernels/moe" "$PWD/kernels/prefill" "$PWD/kernels/projection" "$PWD/kernels/state")
EOF
fi
cmake -G Ninja -S "$build/engine" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_Q35_COMPACT_PENDING=ON -DQE_GIT_HASH="$label"
cmake --build "$build" --target qflash_q35 -j "${JOBS:-6}"
