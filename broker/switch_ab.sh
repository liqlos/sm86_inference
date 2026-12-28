#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $1 =~ ^(native|fast|batch)$ && $2 =~ ^(0|1|2)$ ]] || exit 2
slots=${3:-2}
[[ $slots =~ ^(2|8)$ ]] || exit 2
lookup=${4:-0}
[[ $lookup =~ ^(0|1)$ ]] || exit 2
name="Qwen4 3090 $1 K$2"
if [[ $lookup == 1 ]]; then name+=" lookup"; fi
profile=../../../broker-local/models/qwen4-35b-a3b-qengine.toml
model=/app/models/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207
lib=/lab/libqflash_q35.so
if [[ $1 == fast ]]; then lib=/lab/mtp271.so; fi
curl -fsS localhost:8096/v1/model/unload -H "Content-Type: application/json" -d '{"wait_seconds":15}' >/dev/null
cat >"$profile" <<END
backend = "qengine"
container_name = "gpu-broker-qengine"
host_port = 18090
extra_ports = [[18093, 9393]]
stats_url = "http://127.0.0.1:18093/api/stats"
gpu_indices = [1]
max_context_tokens = 229376
max_concurrency = $slots
idle_unload_seconds = -1
resident_only = false
kv_pool_reserve_fraction = 0.0
vram_claim_bytes = 23300000000
served_model_id = "qwen4-35b-a3b-qengine"
display_name = "$name"
min_available_ram_gb = 40
command = ["--model", "$model", "--served-name", "qwen4-35b-a3b-qengine", "--engine-lib", "$lib", "--max-ctx", "224K", "--mtp-k", "$2"]
image = "qengine:sm86-271-batch"

[[mounts]]
type = "bind"
source = "{models_root}"
target = "/app/models"
read_only = true

[environment]
FLASH_PAR = "tp"
FLASH_MAX_SEQS = "$slots"
FLASH_DFLASH = "0"
FLASH_MTP_K = "$2"
FLASH_LOOKUP = "$lookup"
FLASH_BATCH_LOOKUP = "$lookup"
FLASH_BLK_LMAX = "7"
FLASH_BLK_Q = "7"
FLASH_BATCH_K1_N = "0"
FLASH_KV_ARCHIVE_GB = "2"
FLASH_KV_POOL_TOKENS = "245760"
FLASH_GRAPH_MB = "96"
FLASH_MOE_DN_1W = "0"
QE_GEMM_TUNE = "0"
END
if [[ $1 == batch ]]; then
    echo 'AB_BATCH = "1"' >>"$profile"
fi
if [[ $1 == fast ]]; then
cat >>"$profile" <<END
AB_ARM = "inp8+hu7+rt30+dn31+side143+att5+rec8+hd184+gu20+out22+mid13+sh6+idx29+ix3+ab1+patt59+rows6+pgu34+pdn2+pjobs6+pidx14+phu5+pf4096"
FLASH_SM86_IDX_ROWS = "320"
FLASH_SM86_TOUCH = "6"
FLASH_SM86_WAVES = "1"
FLASH_SM86_W8 = "7"
FLASH_PF_STAGE_MB = "4"
END
fi
cat >>"$profile" <<END

[requires]
gpus = 1
min_vram_mb_per_gpu = 22000
min_ram_gb = 48
disk = "nvme"
END
sudo systemctl restart gpu-broker
curl -fsS --retry 12 --retry-connrefused --retry-delay 1 localhost:8096/v1/models >/dev/null
curl -fsS --max-time 200 localhost:8096/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"local","messages":[{"role":"user","content":"2+2"}],"max_tokens":8}' | head -c260
