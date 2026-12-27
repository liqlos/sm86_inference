#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
lab=$PWD
: "${CUDA_VISIBLE_DEVICES:?run through gpuq on one card}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || exit 2
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$lab/build/native271/engine/server"
py=${PYTHON:-"$lab/../m5-asym/venv/bin/python"}
export MODEL=${MODEL:-"$(realpath ../../../models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207)"}
export FLASH_MTP_K=0 FLASH_DFLASH=0 FLASH_PAR=tp FLASH_KV_ARCHIVE_GB=6
export FLASH_MOE_DN_1W=0 QE_GEMM_TUNE=0
work=$(mktemp -d /tmp/sm86.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work"
export FLASH_GRAPH_MB=96 FLASH_MAX_SEQS=1
mode=$1
trace=$2
shift 2
prefix="$lab/build/${SERIES:-q271}-$trace"
gold="$prefix.gold"
case "$mode" in
    native) arm=native; action=--record; dir=native271 ;;
    fast|stock)
        arm=inp8+hu7+rt30+dn31+side143+att5+rec8+hd184+gu20+out22+mid13+sh6+idx29+ix3+ab1+patt59+rows6+pgu34+pdn2+pjobs6+pidx14+phu5+pf4096
        if [[ $mode == stock ]]; then arm=stock; fi
        action=--check
        dir=fast271
        export FLASH_SM86_PLAIN=2 FLASH_SM86_IDX_ROWS=320 FLASH_SM86_REUSE=7 FLASH_SM86_TOUCH=6 FLASH_SM86_WAVES=1 FLASH_SM86_W8=7 FLASH_PF_STAGE_MB=4
        ;;
    *) exit 2 ;;
esac
if [[ ${1:-} == audit ]]; then
    shift
    action=--check
    set -- --vocab-digest "$prefix" "$@"
fi
export QE_LIB="$lab/build/$dir/libqflash_q35.so"
cd "$work"
"$py" -B -u "$lab/replay/session_replay.py" "$lab/build/history-$trace.json" --arm "$arm" "$action" "$gold" "$@"
