# Independent Qwen4 patches for QEngine 2.7.1

Local review material for [QEngine 6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). Each patch applies on its own to that revision with `git apply`. Start from a clean tree for each comparison. The patches do not depend on the lab build. Retain until accepted upstream, superseded or ruled out. Keep the measurements when retiring a candidate.

## How to reproduce the comparison

Use one GeForce RTX 3090, Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 from bpx03 and native QEngine. The measurements here use driver 615.71.09 and CUDA 13.3.73 on Linux. Build each revision with the same compiler and settings.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target flash_run_q35 qflash_q35
```

For the standalone runner, use the [contributor check](https://github.com/bpx03/QEngine/blob/6c62e6df/CONTRIBUTING.md#3-same-output-before-and-after-engine-changes) with `FLASH_DFLASH=0`, the 766-token `t0_replay` prompt, K=2 and context 32768. Compare the complete generated line, including any final-step overshoot.

For the direct replay, run from the lab root with `MODEL` set to the checkpoint directory and `PYTHONPATH` pointing to QEngine's unmodified `server` directory. Use a fresh process and a new output path per library and flag setting. For example, set `BASE` and `GATE` to the respective paths to `libqflash_q35.so`.

```sh
cases='solo-1-1 batch-4-1 batch-8-1 long-1-1 batch-4-2 batch-8-2 solo-1-0 long-1-0 batch-1-1'
QE_LIB="$BASE" python3 replay/upstream.py run build/base.jsonl $cases
QE_LIB="$GATE" FLASH_MOE_GU_16=0 python3 replay/upstream.py run build/off.jsonl $cases
QE_LIB="$GATE" FLASH_MOE_GU_16=1 python3 replay/upstream.py run build/on.jsonl $cases
python3 replay/upstream.py report build/{base,off,on}.jsonl
```

[The runner](../../../../replay/upstream.py) reuses the fixed public coding fixture and native server calls. Each case names the API path, session count and requested MTP K. Solo and long use `step`. Batch uses `step_batch`, even for a single conversation. The 10,238-token input is `t2_idx`. Prefixes reset between cases. The 229,376-token pool, eight slots, 6 GB host archive, 96 MB graph allowance and sampling stay fixed. Lookup and DFlash are disabled. The batch K=1 cap is disabled so K=2 can be tested explicitly.

Prefill counts uncached input over the sum of serial admission times through first token. Direct TTFT is the median request latency from simultaneous arrival, including time behind other admissions. Decode counts output after the first token of each session over the shared generation interval. No broker queue or HTTP latency enters these rates. The comparison checks prompt identity, output ID hashes, prefix lengths, accepted and proposed drafts, and each step's active sessions and token count. Use `run --audit-logits` separately on solo K=0 cases. The debug API returns the last head row only.

## Grouped MoE probes

[Gate/up](gate.patch) specializes the existing job loop to two eight-row tiles. [Down](down.patch) lets unused columns of the first tile read the first active column. Both preserve the job list, every routed expert, the output strides and the order of the contributing operations. They exclude PP, sharded TP and the MTP layer. The flags are off by default.

Compile [the existing MoE bench](../../../../bench/moe_rows_bench.cu) against each patched source and generated include directory. Define `TEST_Q35_GU16` for gate/up or `TEST_Q35_COMPACT` for down. For example, from the lab root with `QE` pointing to the gate worktree, run

```sh
nvcc -std=c++20 -arch=sm_86 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -DTEST_Q35_GU16 -I"$QE/src" -I"$QE/build/gen" \
  -Xptxas=-v bench/moe_rows_bench.cu -o build/bench-gate
build/bench-gate 25
```

For [Nsight Compute](../../../../results/ncu/qwen4-upstream-moe.csv), pass `1` instead of `25`. Use `--clock-control none --cache-control none --launch-skip 2208 --launch-count 16` with the kernel filter `regex:k_moe_gu_g` or `regex:k_moe_dn_g` and the metrics in the CSV header. The first 46 cases each launch 48 matching kernels. The next 16 alternate stock and candidate across eight synthetic layers with 16 rows, a pool of 256 experts and eight-warp down. CSV entries are launch means, duration in ns. Profiler timings are excluded from inference rates.

[Nsight Systems](../../../../results/nsys/qwen4-upstream.csv) counts CUDA graph nodes per NVTX range over 32-token requests. At 4×K1 both grouped changes stay inactive. At 4×K2 and 8×K1 the new specializations replace 520 and 640 trunk launches respectively. At 8×K2 the full batch has 24 rows. Of 560 grouped trunk launches, 480 stay native and 80 switch as sessions finish.
