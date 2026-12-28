# Qwen4 kernel proposals for QEngine 2.7.1

[Issue #226](https://github.com/bpx03/QEngine/issues/226) is open. These are local drafts for [6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). No pull request has been opened. The [contribution guide](https://github.com/bpx03/QEngine/blob/6c62e6df/CONTRIBUTING.md) asks for a discussion first and a small, opt-in change with stock, disabled and enabled results from the same session.

| Topic | Apply one patch to clean 2.7.1 | Local commit | Review scope |
|---|---|---|---|
| A · Single-row decode | [attention.patch](attention.patch) | `ce6c8db` | Parallel work on one attention row |
| B · Prompt processing | [prefill.patch](prefill.patch) | `4d589ca` | Delay FP8 expansion inside the existing two-row kernel |
| C · Grouped decode | [grouped.patch](grouped.patch) | `cefd11d` | One dispatch change with independent gate/up and down switches |

The letters identify topics. Submit only changes supported by the measured workload and the maintainer's response. The [96-turn comparison](../../../../docs/QENGINE-271.md#measurements-without-a-profiler) includes several other changes and different expert residency. Its 42% aggregate gain cannot be assigned to these patches. Keep the independent controls for reproduction until the corresponding change is superseded.

## A · Single-row decode

### qfn: parallelize single-row Qwen4 attention on SM86

Related to #226. A single decode row with two KV heads and eight splits launches only 16 thread blocks on a GPU with 82 SMs. The new kernel assigns the four original warp partitions of each split to separate blocks. Five warps per block work on key tiles. The merge follows the original accumulation order. The model reads the same keys and values.

Set `FLASH_QSA_SM86_COHORT=1` to opt in. The default is off. The worker requires one full SM86 rank, a trunk attention layer, one row, eight splits and resident FP8 KV. It keeps the regular path for PP, sharded TP, context parallelism, streamed or 4-bit KV, forced KV1, disabled merge-and-combine, prefill and the MTP layer.

[CUDA events](../../../../results/microbench/qwen4-qsa.csv) at position 410,479 with 512 selected blocks gave 31.49 → 10.85 µs for attention including the merge. [Nsight Compute](../../../../results/ncu/qwen4-upstream-single.csv) measured 255 → 160 registers per thread in the tile kernel. The median share of active warp cycles stalled on a long scoreboard fell from 42.6% to 20.0%. DRAM reads stayed near 2.2 MB. Splitting the work lets more SMs handle a single row.

**Model and hardware** · Speed change for `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207` on one RTX 3090 (PCIe 4.0 ×16), Linux driver 615.71.09, CUDA 13.3.73.

**Tests and output** · The deterministic K=2 CLI matched all 601 stock IDs with the flag off and on. The 63 native cases matched stock outputs and draft counts. Separate K=0 checks matched all 1,536 full FP32 logit rows per setting. MTP logits were unavailable. All 78 CPU tests and 24 model-free Python checks passed. Flash-Next was compile-tested only. Windows was untested. Updated `docs/advanced.md` and the QFN source map.

**Speed** on QEngine `6c62e6df` → `ce6c8db`. Medians of three alternating runs. Decode is total tok/s excluding the first token per conversation. Single-row attention improved decode by 4.1% on the 10K input without drafts. With one draft the worker verifies multiple rows and there was no measurable gain.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=0 | 1×3090 | 180.3 | 180.4 | 186.0 | 3 each |
| 1 conversation, K=0, 10K prompt | 1×3090 | 168.5 | 168.7 | 175.4 | 3 each |
| 1 conversation, K=1 | 1×3090 | 279.4 | 280.0 | 280.1 | 3 each |
| 4 conversations, K=1 | 1×3090 | 679.4 | 681.6 | 682.5 | 3 each |
| 8 conversations, K=1 | 1×3090 | 932.7 | 930.6 | 933.1 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.016 | 1.016 | 3 each |

## B · Prompt processing

### qfn: stage FP8 keys and values in Qwen4 prefill on SM86

Related to #226. The current two-row attention kernel expands K/V to FP16 before writing shared memory. This specialization stages the FP8 values directly and expands them while forming the MMA operands. It keeps the same scales, selected blocks and per-output reduction order. The launch still reserves the original amount of dynamic shared memory.

Set `FLASH_QSA_RAW_KV=1` to opt in, with the native `FLASH_QSA_ROWP` path enabled. The default is off. Only Qwen4 on a complete single SM86 rank with resident FP8 KV qualifies. PP, sharded TP and context-parallel workers use the original kernel.

[CUDA events](../../../../results/microbench/qwen4-rowp.csv) for 128 rows gave 386.68 → 369.15 µs. At 512 rows the difference shrank to 1,541.70 → 1,526.40 µs. Five rows regressed from 252.16 to 263.81 µs. At 512 rows [Nsight Compute](../../../../results/ncu/qwen4-upstream-single.csv) showed 36.78M → 19.04M shared store wavefronts, unchanged register use (255 per thread) and about 894 MB of DRAM reads in both cases. The reduction in shared memory traffic translates to little time saved at this size.

**Model and hardware** · Speed change for `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207` on one RTX 3090 (PCIe 3.0 ×4), Linux driver 615.71.09, CUDA 13.3.73.

**Tests and output** · The deterministic K=2 CLI matched all 601 stock IDs with the flag off and on. The 63 native cases matched stock outputs and draft counts. Separate K=0 checks matched all 1,536 full FP32 logit rows per setting. MTP logits were unavailable. All 78 CPU tests and 24 model-free Python checks passed. Flash-Next was compile-tested only. Windows was untested. Updated `docs/advanced.md`.

**Speed** on QEngine `6c62e6df` → `4d589ca`. Medians of three alternating runs. Decode is total tok/s excluding the first token per conversation. The 10K prompt took 1.3% less time than stock. Two disabled runs also took longer on short admissions. The gap to the disabled median overstates the change.

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=0 | 1×3090 | 179.5 | 179.7 | 179.7 | 3 each |
| 1 conversation, K=0, 10K prompt | 1×3090 | 167.8 | 168.0 | 167.9 | 3 each |
| 1 conversation, K=1 | 1×3090 | 278.6 | 278.9 | 278.5 | 3 each |
| 4 conversations, K=1 | 1×3090 | 667.9 | 668.9 | 669.5 | 3 each |
| 8 conversations, K=1 | 1×3090 | 914.7 | 912.7 | 914.9 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.131 | 1.192 | 1.117 | 3 each |

## C · Grouped decode

### qfn: reduce unused tile work in Qwen4 grouped MoE on SM86

Related to #226. Each expert receives at most one entry per row. The existing gate/up loop skips inactive MMA tiles but reserves accumulators for four. For 9–16 rows, two eight-row tiles suffice. A down job with fewer than eight entries can load the first valid activation again for unused columns, as later tiles already do. The native router, job list, active columns, strides, accumulation order, workspace and launch count stay the same.

* `FLASH_MOE_GU_16=1` specializes the existing gate/up kernel. Nsight Compute measured 157 → 111 registers per thread and 72.8% → 88.6% of peak DRAM throughput in a synthetic 16-row probe.
* `FLASH_MOE_DN_COMPACT=1` changes the first down tile in multi-warp floating-point mode. L1 global-load sectors fell from 9.02M to 3.39M per launch. The switch is independent because concentrating routes on ten experts made down slower, 20.22 → 21.89 µs.

Both default to off. Only grouped trunk decode on a single SM86 card with Qwen4 KF4 routed experts and INT8 shared-expert records at load time qualifies. PP, sharded TP, context parallelism, prefill and the MTP layer keep the original kernels. Four sessions with one MTP draft each have only eight rows, below the threshold.

## Public MTP controls

The [deterministic check](../../../../results/workloads/qwen4/upstream-cli.csv) includes the CLI binary hash and build ID for each candidate. Each 600-token request finished on a K=2 step with 601 IDs. The CLI control alone cannot establish that a batched kernel was reached.

For each table I ran three rotations of stock/off/on, on/stock/off and off/on/stock. Each result is the median of three fresh processes on the same GPU. Decode is aggregate tok/s after the first token of each session. Prefill time includes the first token. The [A](../../../../results/workloads/qwen4/upstream-qsa-mtp.csv) and [B](../../../../results/workloads/qwen4/upstream-prefill-mtp.csv) comparisons each cover 63 cases with 73,728 generated IDs including references. Each case matched stock on inputs, output IDs, prefix lengths, accepted and proposed drafts, and step sizes. These runs did not read logits.

Two independent Qwen4 workers shared the pinned INT8 n-gram table. They waited for each other after loading the model and before closing it. GPU 1 (A, PCIe 4.0 ×16) held 37,569 routed groups on the device. GPU 0 (B, PCIe 3.0 ×4) held 39,208. No decode misses were recorded. Compare within each card. The three B prefill times with the flag disabled were 1.136, 1.192 and 1.193 s. In the last two runs the 766-token solo K=0 input also took 126 and 132 ms instead of 103 ms. All runs are included.

Use the grouped reproduction loop below with the corresponding library and switch. The exact case order for both A and B was `solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-1-1 solo-1-0 long-1-0`. These comparisons use eight slots even in a single conversation. The one-slot replay uses a different memory budget.

## Attention probes

Build [qsa](../../../../bench/qwen4_qsa_bench.cu) with patch A and [rowp](../../../../bench/qwen4_rowp_bench.cu) with patch B in separate trees. Set `QE` to the source root with its CMake build under `build`. Run from the replay root. For B use `probe=rowp`, `arm=raw`, `point=7` and `check=5`.

```bash
probe=qsa arm=cohort point=4 check=4
mkdir -p build
nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -I"$QE/src" -I"$QE/build/gen" -lineinfo -Xptxas=-v \
  "bench/qwen4_${probe}_bench.cu" -o "build/$probe"
"build/$probe"
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 9 "build/$probe" --profile "$arm" "$check"
done
metrics=$(head -1 results/ncu/qwen4-upstream-single.csv | cut -d, -f5-)
for i in 1 2 3; do
    for mode in stock "$arm"; do
        ncu --profile-from-start off --kernel-name-base demangled --cache-control none --clock-control none \
            --metrics "$metrics" --page raw --csv --log-file "build/$probe-$mode-$i.csv" \
            "build/$probe" --profile "$mode" "$point"
    done
done
```

Both probes use six stock/candidate/candidate/stock rounds and report the upper median of 12 unprofiled samples per arm. A graph repeats 32 tile and merge pairs for A, or 16 paired-row launches for B. The NCU table keeps all three runs per arm and each kernel separately. Duration is in ns. Compute Sanitizer reported zero errors on the selected shapes.

* A matched BF16 outputs and split maxima for six positions. Four more graph replays varied the position and base offset and checked the native batched merge and combine path.
* B matched FP32 partials for eight shapes with 1–512 rows. Its BF16 check uses the same single-split test combine on both sides. Model replay checks the full prefill path, including the production combine.

## Reproduce the one-slot comparison

The first [A](../../../../results/workloads/qwen4/upstream-qsa.csv) and [B](../../../../results/workloads/qwen4/upstream-prefill.csv) rotations checked 27,648 generated IDs including references. Input identities, output IDs, step sizes and prefix lengths agreed in all 72 cases. Each comparison stayed on its own RTX 3090. GPU 1 held 39,195 expert groups on device for A and GPU 0 held 40,895 for B. Both workers used the same pinned INT8 n-gram table through QEngine's replica API. There were no decode misses. The `resident` field counts cached cold groups, not the full device budget.

These first timings include interference from model loading on the other GPU. For example, stock `long-1-0` for B returned 80.9, 165.6 and 160.1 tok/s. In the A batch-one runs the median step changed from 5.900 to 5.898 to 5.675 ms (stock, off, on). The throughput ratio between the slowest stock run and the fastest candidate would overstate the effect.

Separate [A](../../../../results/workloads/qwen4/upstream-qsa-logits.csv) and [B](../../../../results/workloads/qwen4/upstream-prefill-logits.csv) audits compared every FP32 vocabulary row returned by `qe_debug_logits`, including the first. All 1,536 row hashes per arm matched stock for both flag states on both branches. Ignore the timing columns of the audit files.

Use the build and environment below with `BASE` and `PATCHED` pointing to the stock and candidate Qwen4 libraries. Start with `FLAG=FLASH_QSA_SM86_COHORT` for A. For B set `FLAG=FLASH_QSA_RAW_KV` and use a fresh output directory. Both use the same 766- and 10,238-token public inputs. The first two cases use the 96-turn replay's `step_batch([slot])` call. The last two use `step`. The public inputs test a different history from the private replay. Use a fresh process per arm. Measure speed without the logit reader.

```bash
set -euo pipefail
mkdir -p build
cases=(batch-1-0 batchlong-1-0 solo-1-0 long-1-0)
for mode in timing audit; do
    opts=(--one-slot)
    if [[ $mode == audit ]]; then opts+=(--audit-logits); fi
    files=()
    for arm in base off on; do
        lib=$PATCHED
        if [[ $arm == base ]]; then lib=$BASE; fi
        enabled=0
        if [[ $arm == on ]]; then enabled=1; fi
        run="build/$FLAG-$mode-$arm"
        env QE_LIB="$lib" "$FLAG=$enabled" python3 replay/upstream.py run "${opts[@]}" \
            "$run.jsonl" "${cases[@]}" > "$run.log" 2>&1
        grep -Fq 'verify head: INT4 screen' "$run.log"
        grep -Fq 'n-gram table INT8 pinned' "$run.log"
        files+=("$run.jsonl")
    done
    python3 replay/upstream.py report "${files[@]}"
done
```

## Isolation evidence for C

[Three seven-arm rotations](../../../../results/workloads/qwen4/upstream-pair.csv) on one RTX 3090. Each column is the median of three fresh loads. Decode is aggregate tok/s after the first token per session. The last row is prefill time. The columns for the gate-only tree use `c339bbe`. Both switches in the joint tree use `e3a4ad0`. The later `cefd11d` revision also excludes CP workers linked after load and updates the settings table.

| Sessions × drafts | Stock | Gate tree off | Joint off | Down only | Gate tree on | Gate only | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × K1 | 279.5 | 279.0 | 280.2 | 280.1 | 280.1 | 279.4 | 279.7 |
| 4 × K1 | 674.6 | 679.6 | 677.6 | 677.1 | 673.3 | 676.7 | 675.9 |
| 8 × K1 | 930.1 | 934.5 | 930.4 | 946.9 | 979.8 | 981.0 | 997.5 |
| 4 × K2 | 627.6 | 629.7 | 629.4 | 637.8 | 655.5 | 655.6 | 665.9 |
| 8 × K2 | 922.5 | 923.5 | 924.3 | 923.9 | 924.1 | 920.5 | 923.2 |
| 10,238-token prefill (s) | 1.015 | 1.018 | 1.017 | 1.014 | 1.018 | 1.020 | 1.021 |

At 8×K1 the combined median improved 7.2% over stock. With gate/up already enabled, compact down moved the joint tree from 981.0 to 997.5 tok/s. The three combined runs were 997.5, 932.7 and 998.9 tok/s. In the slow middle run, median full-step time stayed near 14.9 ms. Other work ran on this host, including a separate model on the other GPU. No run has been dropped. All 189 cases matched the reference for inputs, output IDs, prefix lengths, draft counts and step sizes (301,056 output tokens). MTP logits were not compared. All 21 loads used the pinned INT8 n-gram table and the INT4 head with BF16 rescoring. All reported decode misses were zero.

The gate-only and down-only controls below were built independently. Apply [gate.patch](gate.patch) or [down.patch](down.patch) to the pristine release. To reproduce the joint control, apply gate.patch and then [down-after-gate.patch](down-after-gate.patch). Do not apply these on top of grouped.patch. Compare within each series. The upstream build can emit different device code between separate compilations of the same source.

### Gate/up in isolation

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 276.2 | 278.9 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 674.8 | 678.1 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 925.9 | 980.2 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 626.4 | 656.1 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 920.1 | 923.1 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.016 | 1.015 | 3 each |

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 24.3% → 32.4% achieved occupancy and 72.8% → 88.6% of peak DRAM throughput. DRAM reads stayed near 113 MB per launch. Mean kernel duration fell from 174.5 to 140.3 µs. Lower register pressure leaves room for more resident warps to cover load latency. Unprofiled CUDA events gave 171.52 → 140.45 µs.

### Down in isolation

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---:|
| 1 conversation, K=1 | 1×3090 | 279.2 | 279.5 | 279.3 | 3 each |
| 4 conversations, K=1 | 1×3090 | 677.3 | 675.4 | 678.0 | 3 each |
| 8 conversations, K=1 | 1×3090 | 927.4 | 927.0 | 947.3 | 3 each |
| 4 conversations, K=2 | 1×3090 | 627.0 | 624.6 | 638.0 | 3 each |
| 8 conversations, K=2 | 1×3090 | 922.0 | 921.4 | 922.6 | 3 each |
| 10,238-token prefill, K=1 (s) | 1×3090 | 1.017 | 1.013 | 1.016 | 3 each |

In a synthetic 16-row probe with a pool of 256 experts, eight Nsight Compute samples per build showed 9.02M → 3.39M global-load sectors at L1, 4.05M → 2.24M read sectors at L2 and 57.15 → 56.44 MB read from DRAM. Fewer cache transactions help even though weight traffic changes little. Mean kernel duration fell from 90.1 to 82.2 µs.

The original gate/up and down branches both passed 78 CPU tests and 24 model-free Python scripts. The Qwen4 and Flash-Next CLIs and libraries built. Flash-Next was compile-tested only. The deterministic K=2 CLI matched 601 stock IDs with the flags off and on. It exercises the inactive path. The active-path checks below use batched calls.

## Reproduce the grouped comparison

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
        --gen 600 --k 2 --ctx 32768 > "build/$arm.log" 2>&1
    grep -Fq 'verify head: INT4 screen' "build/$arm.log"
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
    QE_LIB="$lib" FLASH_MOE_GU_16=$enabled python3 replay/upstream.py run "build/$run.jsonl" "${cases[@]}" > "build/$run.log" 2>&1
    grep -Fq 'verify head: INT4 screen' "build/$run.log"
    grep -Fq 'n-gram table INT8 pinned' "build/$run.log"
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
