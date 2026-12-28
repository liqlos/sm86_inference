# Independent Qwen4 patches for QEngine 2.7.1

Local review material for [QEngine 6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). [Contributing](https://github.com/bpx03/QEngine/blob/6c62e6df/CONTRIBUTING.md) asks for an issue first. Send gate/up first if the maintainer is interested, then offer down separately. Link the actual issue in each PR once it exists. No upstream issue or PR has been filed.

| Change | Apply with `git apply` to | Patch | Local build |
|---|---|---|---|
| PR 1 | Clean QEngine 2.7.1 | [gate.patch](gate.patch) | `c339bbe` |
| PR 2 without PR 1 | Clean QEngine 2.7.1 | [down.patch](down.patch) | `9d23502` |
| PR 2 after PR 1 | Exact PR 1 tree | [down-after-gate.patch](down-after-gate.patch) | `e3a4ad0` |

Choose one version of PR 2. The second version shares the device check and row eligibility with PR 1. If the maintainer ports the idea or changes the base, retest that revision before quoting numbers for it. Retain until accepted upstream, superseded or ruled out. Keep the measurements when retiring a candidate.

## Issue draft

### Qwen4: reduce grouped MoE decode work at 9–16 rows on SM86

Would you be open to two small, independent changes to grouped Qwen4 decode? Eight conversations with one MTP draft per session reach 16 rows in a full step. On one RTX 3090 I measured the following aggregate decode rates in tok/s, testing each change separately against QEngine 2.7.1.

| Conversations × drafts | Stock | Gate/up only | Down only |
|---|---:|---:|---:|
| 8 × 1 | 927.4 | 980.2 (+5.7%) | 947.3 (+2.1%) |
| 4 × 2 | 627.0 | 656.1 (+4.6%) | 638.0 (+1.8%) |
| 4 × 1 | 677.3 | 678.1 | 678.0 |

At four sessions the default cap limits K to one, so the full batch has eight rows. I set `FLASH_BATCH_K1_N=0` to test two drafts. These are medians of three alternating runs per build and flag setting, using the same coding prompts. Output IDs and draft counts matched stock.

* Each expert receives at most one entry per row. Using two gate/up tiles instead of four reduces register use from 157 to 111 per thread.
* The first down tile can reuse column zero for discarded columns. In a 16-row probe, global-load sectors at L1 fell from 9.02M to 3.39M per launch. The kernel was slower with routes concentrated on ten experts.

I would send gate/up first. Each change has its own flag, off by default. Both reuse the current kernels and job lists, preserve every selected expert and exclude PP and sharded TP. Would you also want the down change given that tradeoff?

QEngine `6c62e6df`, gate/up `c339bbe`, down `9d23502`. Model `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`, Linux driver 615.71.09, CUDA 13.3.73, Release SM86.

## PR 1 draft

### qfn: specialize Qwen4 grouped gate/up for 9–16 rows on SM86

Each expert receives at most one entry per row, so two eight-row tiles cover this batch. On an RTX 3090 this lowers register use from 157 to 111 per thread. The existing kernel keeps four tiles by default. Only its template argument changes for eligible steps. Jobs, strides, arithmetic, workspace and launch count stay the same.

**Scope and flag** — Qwen4 KF4 with INT8 shared experts on a single SM86 GPU. Set `FLASH_MOE_GU_16=1` to opt in (default 0). The worker checks its parallel plan and GPU before graph capture. Only the grouped trunk path in batched decode can select two tiles. Prefill, solo decode, the MTP layer, other row counts, PP and sharded TP retain their original kernels. The switch is documented in `docs/advanced.md`.

**Speed**

With one MTP draft in each of eight conversations, aggregate decode improved by 5.7%. The range across runs was 924.8–930.3 tok/s before and 975.0–980.7 with the flag enabled.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 276.2 | 278.9 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 674.8 | 678.1 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 925.9 | 980.2 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 626.4 | 656.1 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 920.1 | 923.1 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.016 | 1.015 | 3 each |

Medians from three alternating runs per arm. Decode is aggregate tok/s after the first token per session. Fresh process per run, fixed coding prompts, 512 tokens per short reply, direct QEngine calls without profiling, lookup or DFlash. `FLASH_BATCH_K1_N=0` allows two MTP drafts per session at 4×K2. By default four sessions get one each. All measured loads pinned the 20.8 GB n-gram table. I repeated a full rotation after two loads fell back to the page cache.

For 14,336 output tokens per load across nine cases, hashes of generated IDs, prefix lengths, draft counts and step sizes matched stock with the flag off and on. MTP logits were not compared.

**Why the kernel is faster**

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 24.3% → 32.4% achieved occupancy and 72.8% → 88.6% of peak DRAM throughput. DRAM reads stayed near 113 MB per launch. Mean kernel duration fell from 174.5 to 140.3 µs. Lower register pressure leaves room for more resident warps to cover load latency. Unprofiled CUDA events gave 171.52 → 140.45 µs.

<details>
<summary>Numerical checks, dispatch and builds</summary>


* All 22,118,400 active FP16 activations and 9,830,400 FP32 outputs matched bit for bit in 48 synthetic cases with 9–16 rows, three routing pools, two down-reduction modes and eight layers.
* The single-conversation CLI is an inactive-path check. At deterministic K=2, all 601 generated IDs matched stock with the flag off and on.
* In the tested SM86 library all 1,240 existing device code sections and 1,482 constant sections matched stock byte for byte. One specialization was added.
* Nsight Systems counted 640 specialized launches at 8×K1 and 520 at 4×K2 with `FLASH_BATCH_K1_N=0` for 32 output tokens per session. There were none at 4×K1. At 8×K2 only the shrinking tail qualified.
* On two RTX 3090s with `FLASH_PAR=pp FLASH_PPB_GROUPS=1` and the flag enabled, Nsight Systems recorded only the original kernels on both stages. All 384 generated IDs matched stock PP.
* All 78 CPU CTest cases and the 24 model-free Python scripts in the Dockerfile passed. Built both Qwen4 and Flash-Next CLIs and libraries on Linux. Flash-Next was compile-tested only.

</details>

**Setup** — QEngine `6c62e6df` → `c339bbe`, `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`. One RTX 3090, Linux driver 615.71.09, CUDA 13.3.73, Release SM86.

## PR 2 draft

### qfn: reuse the first activation for unused Qwen4 MoE down columns on SM86

When fewer than eight rows select an expert, the first tile still loads eight activation columns. This patch redirects unused columns to the first valid slot, as later tiles already do. The job builder emits only nonempty jobs. Valid columns keep their original inputs, output positions and reduction order.

**Scope and flag** — grouped Qwen4 KF4 with INT8 shared experts on a single SM86 GPU. Set `FLASH_MOE_DN_COMPACT=1` to opt in (default 0). Only batched trunk decode with 9–16 rows and multi-warp floating-point sums qualifies. One-warp and fixed-point reductions, prefill, the MTP layer, PP and sharded TP keep the original path. The switch is documented in `docs/advanced.md`.

**Tradeoff.** At 16 rows, unprofiled CUDA event times improved from 90.62 to 82.69 µs with routes drawn from 256 experts. Concentrating routes on ten experts left fewer unused columns and increased time from 20.22 to 21.89 µs. The switch does not predict routing concentration.

**Speed**

With one MTP draft in each of eight conversations, aggregate decode improved by 2.1%. The range across runs was 924.8–930.3 tok/s before and 944.9–948.0 with the flag enabled.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 279.5 | 279.3 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 675.4 | 678.0 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 927.0 | 947.3 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 624.6 | 638.0 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 921.4 | 922.6 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.013 | 1.016 | 3 each |

Medians from three alternating runs per arm. Decode is aggregate tok/s after the first token per session. Fresh process per run, fixed coding prompts, 512 tokens per short reply, direct QEngine calls without profiling, lookup or DFlash. `FLASH_BATCH_K1_N=0` allows two MTP drafts per session at 4×K2. By default four sessions get one each. All measured loads pinned the 20.8 GB n-gram table. I repeated a full rotation after two loads fell back to the page cache.

For 14,336 output tokens per load across nine cases, hashes of generated IDs, prefix lengths, draft counts and step sizes matched stock with the flag off and on. MTP logits were not compared.

**Why the kernel is faster on sparse jobs**

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 9.02M → 3.39M global-load sectors at L1, 4.05M → 2.24M read sectors at L2 and 57.15 → 56.44 MB read from DRAM. Fewer cache transactions help even though weight traffic changes little. Mean kernel duration fell from 90.1 to 82.2 µs.

<details>
<summary>Numerical checks, dispatch and builds</summary>


* All 4,915,200 active FP32 outputs matched bit for bit in 24 eight-warp synthetic cases with eight layers each. Another 24 cases forced the candidate with one warp and matched too. The engine leaves that mode unchanged.
* The single-conversation CLI is an inactive-path check. At deterministic K=2, all 601 generated IDs matched stock with the flag off and on.
* In the tested SM86 library all 1,240 existing device code sections and 1,482 constant sections matched stock byte for byte. One specialization was added.
* Nsight Systems counted 640 specialized launches at 8×K1 and 520 at 4×K2 with `FLASH_BATCH_K1_N=0` for 32 output tokens per session. There were none at 4×K1. At 8×K2 only the shrinking tail qualified.
* On two RTX 3090s with `FLASH_PAR=pp FLASH_PPB_GROUPS=1` and the flag enabled, Nsight Systems recorded only the original kernels on both stages. All 384 generated IDs matched stock PP.
* All 78 CPU CTest cases and the 24 model-free Python scripts in the Dockerfile passed. Built both Qwen4 and Flash-Next CLIs and libraries on Linux. Flash-Next was compile-tested only.

</details>

**Setup** — QEngine `6c62e6df` → `9d23502`, `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`. One RTX 3090, Linux driver 615.71.09, CUDA 13.3.73, Release SM86. Both builds use stock gate/up.

## How to reproduce the comparison

The [isolated results](../../../../results/workloads/qwen4/upstream-moe.csv) contain 15 model loads in two allocations on the same card. Stock was shared between the two independent comparisons. Each load ran nine cases and generated 14,336 tokens. Per patch, the three rotations were stock/off/on, on/stock/off and off/on/stock. The first nine rows are the reference. Blank logit checks mean MTP logit rows were unavailable or not requested. All 126 subsequent cases matched the reference for the other checks.

Use the same n-gram placement in every arm. The accepted rotations (`moe1`, `moe2`, `moe4`) all pinned the 20.8 GB INT8 table. The original third rotation switched to the page cache for gate/up on and stock, with 29.6 and 30.7 GB available at the pinning check. Gate/up then produced just 496.4 tok/s at 8×K1. We repeated **all five** loads in that rotation, in the same order. The runner records the native host-memory decision and rejects mixed comparisons. The engine's memory limits stayed unchanged.

Each sampled cold group was resident and decode misses were zero. The count classified as cold varied from 3,099 to 3,123 of 40,960 groups. Other CPU work ran on this host. Interpret small changes in inactive cases with the per-run spread in the CSV.

Use one GeForce RTX 3090, Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 from bpx03 and native QEngine. The measurements here use driver 615.71.09 and CUDA 13.3.73 on Linux. Build each revision with the same compiler and settings. Check `build/qe_build.txt` against the expected commit. For source archives set `QE_GIT_HASH` at configure time. The Qwen4 CLI does not print the Flash-Next `[box]` line.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target flash_run_q35 qflash_q35
```

For the [contributor check](https://github.com/bpx03/QEngine/blob/6c62e6df/CONTRIBUTING.md#3-same-output-before-and-after-engine-changes) generate the exact 766-token input once from the public fixture. Run these commands in **Bash** at the root of the replay files, with `MODEL` set to the checkpoint directory, `BASE` and `GATE` set to the respective `libqflash_q35.so` files, and `PYTHONPATH` pointing to the unmodified QEngine `server` directory. Use a clean environment, one visible device and an empty output directory.

```bash
set -euo pipefail
mkdir -p build
python3 replay/p0_fixture.py verify
PYTHONPATH=replay python3 -c 'from p0_fixture import load_fixture; print(*load_fixture()[1]["short"]["t0_replay"], sep=",")' > build/t0.ids
for arm in base off on; do
    lib=$GATE
    if [[ $arm == base ]]; then lib=$BASE; fi
    enabled=0
    if [[ $arm == on ]]; then enabled=1; fi
    FLASH_MOE_GU_16=$enabled FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 FLASH_DFLASH=0 \
        "$(dirname "$lib")"/flash_run_q35 --model "$MODEL" --dev 0 --ids @build/t0.ids \
        --gen 600 --k 2 --ctx 32768 > "build/$arm.log"
    grep '^generated' "build/$arm.log" > "build/$arm.ids"
    cmp build/base.ids "build/$arm.ids"
done
```

The complete generated line including final-step overshoot has 601 IDs. The native CLI is a negative control here. For grouped decode use a fresh process per load. This is the three-arm order for gate/up with the other patch's independent loads omitted. To test down alone replace `GATE` and `FLASH_MOE_GU_16` with `DOWN` and `FLASH_MOE_DN_COMPACT` and use fresh paths.

```bash
cases=(solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-4-2 batch-8-2 solo-1-0 long-1-0 batch-1-1)
files=()
for run in 1-base 1-off 1-on 2-on 2-base 2-off 3-off 3-on 3-base; do
    lib=$GATE
    if [[ $run == *-base ]]; then lib=$BASE; fi
    enabled=0
    if [[ $run == *-on ]]; then enabled=1; fi
    files+=("build/$run.jsonl")
    QE_LIB="$lib" FLASH_MOE_GU_16=$enabled python3 replay/upstream.py run "build/$run.jsonl" "${cases[@]}"
done
python3 replay/upstream.py report "${files[@]}"
```

[The runner](../../../../replay/upstream.py) reuses the fixed public coding fixture and native server calls. Each case names the API path, session count and requested MTP K. Solo and long use `step`. Batch uses `step_batch`, even for a single conversation. The 10,238-token input is `t2_idx`. Prefixes reset between cases. The 229,376-token pool, eight slots, 6 GB host archive, 96 MB graph allowance and sampling stay fixed. Lookup and DFlash are disabled. The batch K=1 cap is disabled so K=2 can be tested explicitly.

Prefill counts uncached input over the sum of serial admission times through first token. Direct TTFT is the median request latency from simultaneous arrival, including time behind other admissions. Decode counts output after the first token of each session over the shared generation interval. No broker queue or HTTP latency enters these rates. The comparison checks prompt identity, output ID hashes, prefix lengths, accepted and proposed drafts, and each step's active sessions and token count. Use `run --audit-logits` separately on solo K=0 cases. The debug API returns the last head row only.

## Device code check

Compare the SM86 cubins in the exact Qwen4 libraries used for speed testing. Both patches retained all 1,240 baseline code sections (36,366,720 bytes) and 1,482 constant sections (804,154 bytes). Each added one kernel and its constant section. The following command uses [compare_cubin.py](../../../../tools/hardware/compare_cubin.py) with CUDA's `cuobjdump` and GNU `readelf` on PATH. It normalizes only compiler-generated anonymous namespace tags and the two new default template arguments **in symbol names**. Section contents are compared without modification. This does not check host dispatch code.

```bash
export BASE GATE DOWN
PYTHONPATH=tools/hardware python3 - <<'PY'
from pathlib import Path
import os, re
from compare_cubin import sections

def read(path):
    out = {}
    for (unit, name), data in sections(Path(path)).items():
        name = re.sub(r'_GLOBAL__N__[0-9a-f]{8}_', '_GLOBAL__N__HASH_', name)
        name = re.sub(r'(k_moe_gu_gILi\d+E)Li4E', r'\1', name)
        name = re.sub(r'(k_moe_dn_gILb[01]ELi\d+E)Lb0E', r'\1', name)
        assert (unit, name) not in out
        out[unit, name] = data
    return out

base = read(os.environ["BASE"])
for key in ("GATE", "DOWN"):
    candidate = read(os.environ[key])
    assert all(candidate.get(k) == v for k, v in base.items())
    for prefix in (".text.", ".nv.constant"):
        names = [n for _, n in base if n.startswith(prefix)]
        added = [n for _, n in candidate.keys() - base.keys() if n.startswith(prefix)]
        assert len(added) == 1
        print(key, len(names), "matched", added[0])
PY
```

## Grouped MoE probes

[Gate/up](gate.patch) specializes the existing job loop to two eight-row tiles. [Down](down.patch) lets unused columns of the first tile read the first active column. Both preserve the job list, every routed expert, the output strides and the order of the contributing operations. They exclude PP, sharded TP and the MTP layer. The flags are off by default.

Compile [the existing MoE bench](../../../../bench/moe_rows_bench.cu) against each patched source and generated include directory. Define `TEST_Q35_GU16` for gate/up or `TEST_Q35_COMPACT` for down. For example, from the lab root with `QE` pointing to the gate worktree, run

```sh
nvcc -std=c++20 -arch=sm_86 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -DTEST_Q35_GU16 -I"$QE/src" -I"$QE/build/gen" \
  -Xptxas=-v bench/moe_rows_bench.cu -o build/bench-gate
build/bench-gate 25
```

The [gate/up](../../../../results/microbench/qwen4-gate.csv) and [down](../../../../results/microbench/qwen4-down.csv) probes compare entire buffers, including padding. Each active row contributes nine experts including the shared one, four groups of 128 FP16 activations per expert, and 2,048 FP32 output values. Only read the changed kernel's timing columns in each file. For each shape the bench takes medians from 25 stock/candidate/candidate/stock rounds, timing eight layers per sample. Below are median kernel throughput changes across row counts 9–16 with eight-warp down, computed as stock time divided by candidate time minus one.

| Routing pool | Gate/up | Down |
|---:|---:|---:|
| 10 | +10.6% | −6.9% |
| 48 | +19.2% | +9.6% |
| 256 | +22.0% | +10.9% |

For [Nsight Compute](../../../../results/ncu/qwen4-upstream-moe.csv), pass `1` instead of `25`. Use `--clock-control none --cache-control none --launch-skip 2208 --launch-count 16` with the kernel filter `regex:k_moe_gu_g` or `regex:k_moe_dn_g` and the metrics in the CSV header. The first 46 cases each launch 48 matching kernels. The next 16 alternate stock and candidate across eight synthetic layers with 16 rows, a pool of 256 experts and eight-warp down. CSV entries are launch means, duration in ns. Profiler timings are excluded from inference rates.

[Nsight Systems](../../../../results/nsys/qwen4-upstream.csv) counts CUDA graph nodes per NVTX range over 32-token requests. At 4×K1 both grouped changes stay inactive. At 4×K2 and 8×K1 the new specializations replace 520 and 640 trunk launches respectively. At 8×K2 the full batch has 24 rows. Of 560 grouped trunk launches, 480 stay native and 80 switch as sessions finish.

The [PP exclusion check](../../../../results/nsys/qwen4-upstream-pp.csv) used both 3090s, stages 0–20 and 21–39, `FLASH_PAR=pp FLASH_PPB_PERSIST=1 FLASH_PPB_GROUPS=1`. A single group keeps the full 8×K1 and 4×K2 row counts eligible by shape. With the flags enabled we saw 1,189 original launches each of grouped gate/up and down per build across both devices. No new specialization ran. The output count is per request group and repeated for each device. This only checks dispatch and output, since the PP control and the two candidates used different n-gram placement.
