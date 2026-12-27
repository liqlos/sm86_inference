#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH
rev=97511fd0a0f538eab49bba056e26921c239b5458
repo=${QENGINE_ROOT:-../..}
build=build
flags=()
label="${rev:0:12}-sm86"
if [[ ${1:-} == idle ]]; then
    build=build/idle
    flags+=(-DCMAKE_CUDA_FLAGS=-DQE_IDLE_PROBE)
elif [[ ${1:-} == kf ]]; then
    build=build/kf
    flags+=(-DCMAKE_CUDA_FLAGS=-DSM86_KF_DIRECT)
elif [[ ${1:-} == paired ]]; then
    build=build/paired
elif [[ ${1:-} == reference ]]; then
    build=build/reference
    label=$rev
fi
mkdir -p "$build/engine"
git -C "$repo" archive "$rev" CMakeLists.txt LICENSE VERSION src server | tar -x -C "$build/engine"
if [[ ${1:-} != reference ]]; then
    patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/engine.patch
    if [[ ${ARCHIVE_CHUNKS:-0} == 1 ]]; then
        patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/archive_chunks.patch
    fi
    if [[ ${1:-} == kf ]]; then
        patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/kf_layout.patch
    elif [[ ${1:-} == paired ]]; then
        patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/paired_cache.patch
    fi
    cat >>"$build/engine/CMakeLists.txt" <<EOF

target_sources(qflash_q35 PRIVATE "$PWD/kernels/moe/down.cu" "$PWD/kernels/moe/w8.cu" "$PWD/kernels/moe/gu.cu" "$PWD/kernels/state/hc.cu" "$PWD/kernels/attention/idx.cu" "$PWD/kernels/state/gdn.cu")
target_include_directories(qflash_q35 PRIVATE "$PWD/kernels" "$PWD/kernels/attention" "$PWD/kernels/moe" "$PWD/kernels/prefill" "$PWD/kernels/projection" "$PWD/kernels/state")
EOF
fi
if [[ ${AUDIT_STAGES:-0} == 1 ]]; then
    patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/pf_stages.patch
    AUDIT_HEAD=1
fi
if [[ ${AUDIT_HEAD:-0} == 1 ]]; then
    patch -p0 -d "$build/engine" --batch --fuzz=0 < engine/patches/2.4.0/head_audit.patch
fi
cmake -G Ninja -S "$build/engine" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_Q35_COMPACT_PENDING=ON -DQE_GIT_HASH="$label" "${flags[@]}"
cmake --build "$build" --target qflash_q35 -j "${JOBS:-6}"
