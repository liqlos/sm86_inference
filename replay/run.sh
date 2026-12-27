#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
lab=$PWD
: "${CUDA_VISIBLE_DEVICES:?run through gpuq on one card}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || exit 2
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$lab/build/engine/server"
py=${PYTHON:-"$lab/../m5-asym/venv/bin/python"}
export MODEL=${MODEL:-"$(realpath ../../../models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207)"}
export FLASH_MTP_K=0 FLASH_DFLASH=0 FLASH_PAR=tp FLASH_KV_ARCHIVE_GB="${FLASH_KV_ARCHIVE_GB:-0}"
export FLASH_MOE_DN_1W=0 QE_GEMM_TUNE=0
work=$(mktemp -d /tmp/sm86.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work"
gpu() {
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,compute_cap,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,memory.free --format=csv,noheader
}
if [[ ${1:-} == replay || ${1:-} == baseline || ${1:-} == prompt || ${1:-} == demo ]]; then
    mode=$1
    shift
    export FLASH_MAX_SEQS=1
    if [[ $mode == baseline ]]; then
        export QE_LIB="${QE_LIB:-$lab/build/installed.so}"
        arm=native
    else
        export QE_LIB="${QE_LIB:-$lab/build/libqflash_q35.so}"
        export FLASH_SM86_PLAIN=2 FLASH_GRAPH_MB=96 FLASH_SM86_IDX_ROWS=256
        arm=inp8+hu7+rt15+dn31+side143+att4+rec8+hd90+gu20+out22+mid13+sh6+idx21+ix3+ab1+patt8+rows4+pgu8+pdn2+pjobs5+pidx10+phu5
    fi
    gpu >&2
    if [[ $mode == demo ]]; then
        "$py" -B -u "$lab/replay/demo.py" --arm "$arm" "$@"
    elif [[ $mode == prompt ]]; then
        "$py" -B -u "$lab/replay/prompt.py" --arm "$arm" "$@"
    else
        "$py" -B -u "$lab/replay/session_replay.py" --arm "$arm" "$@"
    fi
    exit
fi
export QE_LIB="${QE_LIB:-$lab/build/libqflash_q35.so}"
export FLASH_MAX_SEQS=8 FLASH_KV_POOL_TOKENS=32768
cd "$work"
gpu
if [[ ${1:-} == sweep ]]; then
    shift
    "$py" -B -u "$lab/replay/sweep.py" "$@"
    gpu
    exit
fi
[[ $# -gt 0 ]] || set -- -1
[[ $1 == 0 || $1 == -1 ]] || { echo 'Start with 0 (reference) or -1 (check)' >&2; exit 2; }
if [[ -n ${PROFILE:-} ]]; then
    [[ ${BATCHES:-6} != *,* && $1 == 0 ]] || { echo 'Profile one batch size starting with 0' >&2; exit 2; }
fi
for arm in "$@"; do
    [[ "$arm" =~ ^(-1|[0-4])$ ]] || exit 2
    export SM86_DOWN=$arm
    echo "SM86_DOWN=$arm"
    case ${PROFILE:-} in
    "") "$py" -B -u "$lab/replay/decode.py" ;;
    nsys)
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
            --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
            -o "$work/decode" --export=sqlite "$py" -B -u "$lab/replay/decode.py"
        "$py" "$lab/tools/profile/metrics.py" decode.sqlite ;;
    ncu)
        STEPS=1 ncu --replay-mode application --app-replay-mode strict --clock-control none --cache-control none \
            --profile-from-start off --graph-profiling node --kernel-name-base function \
            --kernel-name 'regex:(k_moe_dn|sm86_dn)' --launch-count 40 \
            --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__registers_per_thread,launch__waves_per_multiprocessor \
            --csv --page raw --print-units base --log-file "$work/metrics.csv" \
            "$py" -B -u "$lab/replay/decode.py" || { tail -c 1800 metrics.csv; exit 1; }
        "$py" "$lab/tools/profile/metrics.py" metrics.csv ;;
    *) exit 2 ;;
    esac
    gpu
done
