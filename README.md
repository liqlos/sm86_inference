# Low-level GPU optimization for LLM inference

How much faster can an inference engine run on a given GPU **without changing the model’s computation**? This project traces real inference workloads down to CUDA kernels and machine instructions, tests changes against the original engine, and checks whether they save time across a full session.

The first target is NVIDIA Ampere **SM 8.6**. The reference experiments use a GeForce RTX 3090 (GA102), QEngine and Qwen4-35B-A3B with KF4 and DenseINT8 weights. The kernels and measured gains are specific to that combination. The profiling and validation workflow can be applied to other engines and GPUs.

**Supported fast profile:** [QEngine v2.7.1](https://github.com/bpx03/QEngine/releases/tag/v2.7.1), `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`, one RTX 3090. Use stock QEngine for pipeline parallelism, multi-GPU tensor parallelism and unverified quantizations. The [compatibility checks](docs/P1-DISPATCH.md#compatibility) reject incompatible fast selections. Matching tensor layouts alone do not establish a speedup on another checkpoint.

## Where speedups can come from

| Bottleneck | What we change | What could erase the gain |
|---|---|---|
| Reading weights for a few tokens | Change packed loads, register layout and how warps share inputs across rows. Keep the original weights and all routed experts. | Extra registers cause spills or leave too few active warps to hide latency. |
| Long-context attention and prompt processing | Tile the index search, overlap data transfers with computation and change how blocks divide the reductions. | A deeper pipeline can consume enough shared memory to halve the blocks resident on an SM. A different reduction order can change logits. |
| VRAM pressure | Reuse scratch buffers with disjoint lifetimes so more expert weights stay on the GPU. | Extra residency matters only when it avoids transfers on the critical path. |
| Changing batch shapes | Measure the cost of prefill, decode and draft verification separately. Specialize kernels for the number of rows the GPU actually processes. | A fast single-row kernel may lose its advantage when multiple sessions verify several tokens at once. |

The current patches select some paths by shape. **Automatic tuning and switching among measured winners are planned work.** See the [roadmap](ROADMAP.md).

## How we test a change

1. **Locate the cost.** Replay a fixed request history. Use Nsight Systems to separate kernel execution, host stalls and PCIe transfers. Use Nsight Compute to check memory traffic, warp stalls and occupancy.
2. **Inspect the instructions.** Examine SASS with cuobjdump and nvdisasm. Use small CUDA programs with hardware timers to test instruction dependencies, register access and warp scheduling on the target GPU.
3. **Check the output.** Compare token IDs, cache boundaries and, where available, hashes of every FP32 output logit row. A matching answer alone can hide numerical differences.
4. **Measure again without the profiler.** Compare whole sessions against the same engine revision. Where possible, repeat at equal weight residency to separate kernel gains from memory placement.

[Methods and tools](docs/METHOD.md) · [Experiments that failed](docs/archive/FINDINGS.md#failed-experiments) · [Detailed lab notebook](docs/archive/RESULTS.md)

## Qwen4 on one RTX 3090

For local chats, see the [deployed GPU 0 profile and broker measurements](docs/OPENCODE-MTP.md#local-chat-profile-on-gpu-0). They compare the new K=1 kernels with the previous local image and stock QEngine.

The table below covers the full lab build. [QEngine issue #226](https://github.com/bpx03/QEngine/issues/226) discusses the earlier K=0 build on the same 96 turns. See the [isolated measurements](engine/patches/2.7.1/upstream/README.md) for [single-row decode](https://github.com/bpx03/QEngine/pull/229), [prefill and block selection](https://github.com/bpx03/QEngine/pull/230) and [grouped MoE](https://github.com/bpx03/QEngine/pull/231). Only the grouped path uses the 9–16 row specialization.

Stock QEngine 2.7.1 → guarded SM86 build, tokens/s. Prefill counts uncached input through the first token. Decode excludes the first token per session. Multi-session rates are aggregate, with synchronized decode and no broker queue.

| Workload | Prefill | Decode |
|---|---:|---:|
| [One session, 96 turns, K=0](docs/QENGINE-271.md#single-session-regression-check-after-the-mtp-changes) | 6,560 → 9,089 | 137 → 198 |
| [One short request, K=1](docs/P1-DISPATCH.md#direct-replay-2026-12-28) | 6,216 → 8,031 | 264 → 314 |
| Four short requests, K=1 | 7,744 → 8,661 | 667 → 798 |
| Eight short requests, K=1 | 7,903 → 9,230 | 914 → 1,067 |
| [Eight long histories, K=1](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) | 8,397 → 9,926 | 812 → 974 |
| Same histories, two cached follow-ups | 148 → 275 | 825 → 988 |

Single-request K=1 prefill uses the [median of 30 uncached repeats per build](docs/P1-DISPATCH.md#short-prefill-recheck). The other short numbers compare [native](results/workloads/qwen4/mtp-rows.csv) and [guarded](results/workloads/qwen4/mtp-guard.csv) single trials including first-use costs. With cached histories just 29 new tokens per request pay the cost of restoring state. The long single-session result includes weight placement. See the [equal-residency control](docs/QENGINE-271.md#controlling-for-weight-placement), [dynamic HTTP measurements](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) and [two-stage PP experiment](docs/P1-DISPATCH.md#two-stage-pp-input-experiment) for different timing boundaries.

### Comparable hardware

On a single 3090, [QEngine](https://github.com/bpx03/QEngine#readme) reports 298 tok/s on prose and 487 on code. [qwengine](https://github.com/satellitedown/qwengine#readme) reports 313–330 with MTP on two coding tasks using NVFP4. [A dual-3090 vLLM setup](https://github.com/lulakien/qwen4-35b-a3b-2x3090#readme) reports 1,026 aggregate on four coding streams using TP2 and DFlash2. Differences in prompts, quantization, speculation and concurrency preclude ranking these runs against the KF4 replay.

## NemoChonk Nano 95B on two RTX 3090s

[Initial native measurements](results/workloads/nemochonk-271.csv) for OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored, MXFP4, stock QEngine 2.7.1 Mistral 5 engine built with `NG=2 ARCHS=86`. The engine uses [tensor parallelism](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/mistral5/AGENTS.md) within layers and splits KV positions across GPUs. The Qwen4 pipeline and fast profile do not apply. Two unprofiled starts after warm-up, in forward and reverse order. The first stopped during the eight-session case when the host went offline. The second ran after reboot, up to four sessions. Ranges show the two observations, with one measurement for the long input.

| Sessions × input | Prefill tok/s | Decode tok/s | Decode tok/s divided by sessions |
|---|---:|---:|---:|
| 1 × 2,048 | 769–773 | 142–167 | 142–167 |
| 2 × 2,048 | 770–777 | 174–191 | 87–96 |
| 4 × 2,048 | 794–800 | 214–218 | 53–55 |
| 1 × 16,384 | 1,827 | 126 | 126 |

Greedy code review, 256 generated tokens including the first, ignore EOS, K up to 5 and lookup enabled. After resetting prefixes, admit requests serially and call step_batch for all active slots. Divide total input tokens by admission time and the remaining 255 tokens per session by the time until the last slot finishes. The last column is a group average. No HTTP or broker queue is included. All 1,792 output IDs matched between the two short-input runs. Slot draft counters varied and can include earlier requests. No logit comparison.

With `M5_KV=split M5_ROWS=16 M5_SLOTS=16 M5_GDP=int8 M5_COLD_KEEP_GB=2.5 QE_KV_ARCHIVE_GB=2` and a configured limit of 524,288 tokens, the shared pool held 653,312 then 669,696 tokens across slots. The longest measured prompt was 16,384 tokens. In nemohostbase the engine occupied 22.48 and 21.28 GiB on the GPUs plus 6.71 and 7.97 GiB of pinned RAM for cold expert partitions. GPU 0 had 154 of 512 partitions per layer in RAM and GPU 1 had 183 then 177.

The same startup probe reported PCIe 3.0 ×4 and 4.0 ×16, with host-to-device copies at 2.8 and 26.2 GB/s respectively. Simultaneous pulls measured 2.7 GB/s into a card with P2P versus 2.2 via host memory. The engine chose copy-engine P2P for prompts and pinned memory for decode collectives because P2P stores severely slowed concurrent computation. These are transport probes, not decode timings.

[Nsight Systems](results/nsys/nemochonk-271.csv), separate run with 96 output tokens. All 576 prefix IDs matched the unprofiled outputs. At 2,048 tokens, GPU 0 spent 2.26 s in k_pf_exp1 and k_pf_exp2 compared with 0.46 s on GPU 1. With four admissions GPU 0 had kernels or copies for 97% of admission, GPU 1 for 35%. During the four-session decode both cards had activity for 98% of the time. The fused k_stageb and k_stage kernels include communication and waiting. Use the engine’s M5_PROF stage timestamps before attributing their cost to arithmetic.

On the ×4 link, [ahead_count](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/mistral5/moe_cold.h#L25-L28) rounds the prefetch count to zero at 2,048 tokens. The trace records only 26 kB of host-to-device copies on GPU 0 versus 1.87 GB on GPU 1. Kernels can also read mapped host memory directly. Forcing 40 experts ahead on both GPUs (`M5_PF_X=2637815`, stock two-card flags plus 40 in bits 16–23) gave 18.30 → 18.01 s and 18.16 → 18.04 s summed admission across 1/2/4 sessions. All 3,584 output IDs matched. Different process histories and placement, plus a slower 512-token warm-up, preclude recommending this override. Keep automatic selection.

In the CSV, nemohostbase and nemoreverse are unprofiled native measurements, nemoboundedtrace is the separate Nsight run and nemoahead40 is the override. matched_outputs counts matching sequences up to the output cap against the first native run of each size and concurrency. Reference rows are blank.

### NemoChonk placement and arithmetic controls

The [asymmetric control](engine/patches/2.7.1/m5-asym.patch) ports the earlier Mistral 5 split to 2.7.1. Apply to QEngine `6c62e6df`, build with `NG=2 ARCHS=86 M5_TP0_ROWS=2432 bash src/models/mistral5/build.sh`, and order the ×16 card first. This changes both routed and shared projections from 2048 + 2048 rows to 2432 + 1664. It changes the grouping of floating-point sums. Keep it out of serving profiles.

[Mixed CLI results](results/workloads/nemochonk-split-271.csv) with the ×16 card first, one process per arm, after warm-up. Both used 524,288 context, split KV, 8,192-token chunks, INT8 GDP, MTP 5, lookup and sampling at temperature 0.6, top-p 0.95, top-k 20, min-p 0, seed 42. `M5_COLD_KEEP_GB=2.5 QE_RESERVE_GB=1.25,0.75 M5_COLD_FOLLOW=1 QE_P2P=1 QE_DECODE_COMM=auto`. The measured mix was three rounds of narrative, code and Russian prompts at 512 output tokens each, then an 11,646-token review with 384 generated tokens. Count all generated IDs over the sum of engine decode times. Exclude warm-up and arithmetic from the rate but include both in the output check.

The split moved the slow card from 152 to 61 host partitions per layer. Decode rose from **131.46 to 228.86 tok/s (+74.1%)**, but zero of the 12 sampled replies matched in full. Generated histories can diverge even within stock runs. Different histories change routing and draft acceptance. This comparison establishes the speed of the historical workload only.

Use [the CLI-only replay patch](engine/patches/2.7.1/m5-tf-rows.patch) on both builds to test verification widths. Stock `--tf` decodes one row at a time. Adding `--rows 2,3,4,5,6,7,8` cycles those widths, commits the same forced tokens and saves each row's logits. The [comparison script](replay/nemochonk_report.py) checks all 262,144 scaled FP32 logits for each of 128 positions on four fixed histories, plus the sampled IDs for all 12 jobs. Give it a reference and one or more candidates as `sample-tag:tf-tag` in the private run directory.

The [host-slice experiment](engine/patches/2.7.1/m5-host-relay.patch) starts independently from `6c62e6df` with the original 2048 + 2048 split. The ×16 GPU reads whole ×4 slices mapped in host memory. During multi-row verification it sends the 768 FP32 partials of each selected slot back before the ×4 rank adds its ten contributions. During INT8 prefill it reuses its scratch after forming its own sum. The ×4 GPU pulls the BF16 results by token and slot via each card's inverse map. This keeps both rank reductions separate.

Lab prototype, GPU validation pending. For two GPUs ordered ×16 then ×4, `M5_COLD_RELAY=512` requests all eligible host slices on the multi-row path up to eight rows. `M5_PF_RELAY=512` requests them in INT8 prefill with P2P. Both default to zero. Check the ranges reported on startup. The CPU event model passes 279 checks including two missing-wait controls. It cannot verify device arithmetic, forward progress or speed.

## Muse Glimmer 1.5 30B on one RTX 3090

QEngine 2.7.1 (`6c62e6df`), [Meta INT4 and assistant checkpoints](https://github.com/bpx03/QEngine/blob/6c62e6df/docs/models/muse-glimmer-1.5.md#model-files) at `a40eef96` and `1966a87a`. Both fit on one 24 GB card. The engine reports 13.68 GB for weights, 1.46 GB for the assistant and 8.32 GB for K/V. This dense model uses QEngine's own Glimmer engine. No Qwen4 kernels were ported.

[Assistant off → on](results/workloads/glimmer-draft-ab.csv), aggregate tokens/s, median of three repeats per condition. Each conversation generates 128 tokens. Prefill includes serial admissions through the first token. Decode counts the remaining 127 tokens per conversation until **all** finish. End to end includes both phases. The [native runner](results/workloads/glimmer-native.csv) reports a different rate, measured only until the first conversation finishes.

| Input per conversation | Sessions | Prefill | Decode | End to end |
|---|---:|---:|---:|---:|
| Code, 512 | 1 | 2,837 → 2,763 | 57 → 186 | 53 → 147 |
| Code, 512 | 4 | 2,908 → 2,725 | 218 → 588 | 168 → 317 |
| Code, 512 | 8 | 2,801 → 2,668 | 428 → 898 | 268 → 384 |
| Code, 10,240 | 1 | 3,628 → 3,641 | 55 → 227 | 25 → 38 |
| Code, 10,240 | 4 | 3,622 → 3,321 | 206 → 737 | 37 → 39 |
| Code, 10,240 | 8 | 3,320 → 3,517 | 392 → 1,029 | 38 → 42 |
| Text, 512 | 1 | 2,866 → 2,797 | 57 → 390 | 53 → 251 |
| Text, 512 | 4 | 2,906 → 2,839 | 218 → 796 | 169 → 376 |
| Text, 512 | 8 | 2,937 → 2,870 | 430 → 1,350 | 272 → 470 |
| Text, 10,240 | 1 | 3,682 → 3,632 | 56 → 328 | 25 → 40 |
| Text, 10,240 | 4 | 3,645 → 3,487 | 210 → 488 | 37 → 40 |
| Text, 10,240 | 8 | 3,649 → 3,326 | 396 → 805 | 41 → 39 |

These gains come from native speculative decoding on [synthetic prompts](replay/glimmer_fixtures.py) made from repeated QEngine source and documentation. Repetition can favor drafting. Slow admission dominates long inputs with short replies. At eight long text prompts, doubling decode throughput did not improve total time. The runs share a host with other CPU work and some measurements on the other card. Small differences need an isolated retest. All 72 instrumented groups matched the corresponding native 24-bit output hashes. These checks do not establish logit equality.

[Nsight Systems](results/nsys/glimmer-271.csv) on 512-token code prompts with the assistant enabled attributes 87.6–87.7% of summed admission kernel time to `k_chunk`. Despite its name, `k_prefill` accounts for 53.7–65.7% of summed **decode** kernel time. [Nsight Compute](results/ncu/glimmer-271.csv) measured 89–91% of peak DRAM throughput on three sampled decode shapes (24 calls each). The first target for long prompts is `k_chunk`. For decode, check bytes read per accepted token before adding more arithmetic optimizations.

To reproduce, generate IDs with `python3 replay/glimmer_fixtures.py --source "$QE" --model "$MODEL" --output build/glimmer`. Build with `bash src/models/glimmer/build.sh` in QEngine. Run `glimmer_run --model "$MODEL" --devices 0 --ids "$IDS" --many "$N" --gen 128` with the matching assistant beside the model. Use 1, 4 and 8 conversations and three fresh processes per point. For full timings, apply [the CLI-only patch](engine/patches/2.7.1/glimmer-bench.patch) with `git apply -p0`, rebuild and use `--many 8`. It sweeps all three counts three times per load. Run once with `--drafter off` and once with the assistant. [The parser](replay/glimmer_report.py) reads `kind-length-N-repeat.log` for native runs and `kind-length-off.log` or `kind-length-on.log` with `--ab`.

### Glimmer on coding histories

[One clean run per cell](results/workloads/glimmer-history.csv) on GPU 0. The prompts contain re-tokenized excerpts of a private OpenCode history with the Muse chat template. The eight sessions use distinct excerpts. Each generated 256 tokens with the assistant. A cold group starts with an empty `Sessions` cache. The eight-session group reused 945 template tokens between prompts. The prefix run admits all but the last 128 tokens of each prompt beforehand, releases the slots, then measures the same requests again. All 2,560 output IDs matched across cold, prefix and profiled prefix runs. The host was busy. Use these figures for scale and workload selection.

| Input × sessions | Cold fresh input tok/s | Group admission ms, cold → prefix | Aggregate decode tok/s, cold → prefix |
|---|---:|---:|---:|
| 32,768 × 1 | 3,494 | 9,378 → 415 | 168 → 161 |
| 98,304 × 1 | 3,077 | 31,953 → 156 | 131 → 119 |
| 8,192 × 8 | 3,635 | 17,769 → 650 | 833 → 805 |

[Per-shape traces](results/nsys/glimmer-history.csv) use NVTX ranges. The `short` rows cover the earlier 512-token source-code prompts. The `cold` rows cover admission only. The `cached` rows use `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` so the individual decode kernels are visible. At 98,304 tokens, `k_chunk` takes 70.1% of summed cold admission kernel time and global attention takes 20.8%. At eight sessions, the 33–48 row gate/up projection alone takes 13.7% of prefix decode kernel time.

[Nsight Compute on GPU 1](results/ncu/glimmer-attention.csv) sampled the 13 global layers of the final 2,048-token chunk at 32,768 tokens. Medians were 54.6% tensor activity and 29.5% DRAM throughput, at 128 registers per thread. [Short decode on GPU 0](results/ncu/glimmer-decode.csv) sampled another 24 launches each of `k_verify_t`, `k_round` and `k_prefill` for 1, 4 and 8 sessions respectively. One kernel name can cover several projections. For instance, the six `k_verify_t` samples reading over 50 MB reached 89.9% median DRAM throughput.

[Gaps in these traces](results/nsys/glimmer-gaps.csv) include CPU work, descheduling and profiler overhead. The table merges overlapping CUDA kernels, graph intervals, copies and memsets within each NVTX range. In the eight-session prefix decode trace (`cache`, node tracing), gaps of at least 1 ms account for 742 ms of 3,202 ms. Copies occupy 1.8 ms. The `marks` runs use whole-graph tracing and cold prompts. Use unprofiled pairs to judge throughput.

To replay comparable inputs, run [glimmer_history.py](replay/glimmer_history.py) with `--history` pointing to a replay JSON with an `initial` ID list, `--source-model` to its tokenizer directory, `--model` to the Muse checkpoint and `--output` to a private build directory. Use [the cached CLI patch](engine/patches/2.7.1/glimmer-cached.patch) alone on the pinned revision. Include the CUDA headers in `CPLUS_INCLUDE_PATH` for NVTX. Use `--many N --gen 256`, set `GM_SUFFIX=128` for prefix runs only and compare `GM_OUT` files locally. Keep both prompts and completions private.

### Glimmer kernel experiments

**Reject the [L2 eviction hint](engine/patches/2.7.1/glimmer-l2.patch).** The change marks only the asynchronous INT4 weight copies in `k_chunk` as `evict_first`, hoping to retain activations. On a 2,048-token input, the same 24 calls read 9.65 → 11.58 GB on [GPU 0](results/ncu/glimmer-l2-gpu0.csv) and 9.67 → 10.90 GB on [GPU 1](results/ncu/glimmer-l2.csv). Their total duration rose by about 0.4% on each card. At 512 tokens the [median tensor-pipe utilization](results/ncu/glimmer-issue.csv) was 85.0% → 84.8% with 255 registers per thread. Nsight Compute used application replay with clock and cache control disabled.

The [unprofiled trials](results/workloads/glimmer-l2.csv) include the initial pair on GPU 0 and three pairs per length on GPU 1, ordered AB, BA, AB. Each process runs three repetitions at 1, 4 and 8 sessions. At 512 tokens with one session, ratios of within-process median prefill rates varied from −44% to +30% across pairs. Decode varied too, even though the patch never runs in the measured small steps. Short output hashes and lengths matched. Separately, the 512-token `--bits` check against stock passed all 28 arms including 75,363,904 logit comparisons and the overflow case.

**Product shapes.** The [standalone screen](bench/glimmer_products.cu) uses deterministic packed inputs, one block layout at a time and the same weight buffers throughout. Each group compares the complete output and maximum words to the native shape before timing. [Seven shuffled repetitions](results/microbench/glimmer-products.csv) report mean µs per launch within each timed interval. The speedup column compares medians within one screen. These measurements locate candidates. They exclude the model's other operations and do not establish a gain in tokens/s.

At 48 rows, `k_round` cut the output projection from 35.8 to 30.3 µs, but that projection took just 2.9% of decode kernel time for eight 8K prompts. At 64 rows, `k_chunk` gave about 6.5% more throughput on gate/up and down. Its stock loader subtracts 64 when padding a partial tile. Calling it unchanged below 64 rows can read before the row buffer. A separate two-tile `k_round` experiment at 64 rows failed the output comparison and was discarded.

Build with `nvcc -O3 -std=c++20 -use_fast_math -arch=sm_86 -I"$QE/src/models/glimmer" bench/glimmer_products.cu -o build/glimmer-products`. Run once without arguments and once with `extra`. The probe checks for SM86 and 82 SMs. Peak sampled memory for the second run was 616 MiB per `nvidia-smi` on GPU 0. Reserve 680 MiB or more for this standalone binary on the Home Lab.

**Small verification steps.** In [110 configurations on GPU 0](results/microbench/glimmer-verify.csv), `WxB` fixes K and uses W warps per 16-output tile with B adjacent tiles per block in `k_verify_t`. The optional `u` suffix sets the loop unroll factor. Stock follows the engine dispatch. `v1` and `v2` use the native verifier with one or two warps. At 9 and 16 rows, the best fixed shapes gained at most 0.51% on gate/up and down. The six large down samples in Nsight Compute read a median 68.56 MB. The packed matrix and scales alone occupy 68.53 MB. The smaller QKV projection gained up to 8.7% in isolation.

**Global attention.** [Four variants on GPU 1](results/nsys/glimmer-attention.csv) rotated with stock across global layers in the same 98,304-token forward pass. Two loader warps (`two`), two score groups (`pair`), next-tile L2 prefetch (`lead`) and sharing the running maximum across four lanes (`quad`) all took longer on average. The mixed build passed 28 logit and overflow cases and matched all 256 output IDs.

Compare mean duration per call within each of the 48 prompt chunks and 80 decode steps. Global layer index 12 only writes K/V for unwanted rows during admission. It averaged 22 µs where full layers averaged about 11.8 ms. Including it would turn a 4.7% slowdown into an apparent 30% time saving for `pair`. The table excludes it from admission and keeps all 13 layers for decode. The adjusted column divides each time ratio by the same layer positions' ratio in the all-stock trace.

**Instruction order in `k_chunk`.** [Eleven schedules](results/microbench/glimmer-instructions.csv) use the same arithmetic at 512 and 2,048 rows. Each passed four host cases, including two delayed-copy cases, and the device output and maximum comparisons. Disassembling the stock loop gave 128 IMMA instructions per group, with median distances of 49.5 instruction slots for gate/up and 54 for down between an accumulator write and its next IMMA use. These are static distances in the disassembly.

The first down screen at 2,048 rows suggested +16.7% and +9.4% for `copy6` on GPUs 0 and 1. The timings varied widely even for stock. On GPU 1, [contiguous launches](results/microbench/glimmer-down.csv) alternated ABBA and BAAB with A as stock. Each alternative lost all 24 comparisons. [Nsight Compute](results/ncu/glimmer-down.csv) measured a median 3.61 million cycles per SM for stock and 3.67–3.72 million for the alternatives, four samples each with clock and cache control disabled. Keep the upstream schedule.

### Glimmer batch dispatch on SM86

Keep the [33–64 row patch](engine/patches/2.7.1/glimmer-batch.patch) experimental. On one RTX 3090 with the assistant, eight concurrent coding histories of 8,192 tokens each gained **0.86% in decode** and **0.79% end to end** in the median paired comparison. This falls below the 1% threshold for deployment. The code checks one active card, compute capability 8.6 and 82 physical and active SMs. It does not identify a board by name. Only RTX 3090s were tested. Rows count the tokens in a step, including speculative verification. A single session can reach these shapes.

| Product | Rows | Stock → candidate | Median µs | Median DRAM throughput, % of peak |
|---|---:|---|---:|---:|
| QKV and gate | 33–48 | `k_prefill` → `k_round` | 55.15 → 48.42 | 65.5 → 74.6 |
| Output | 33–48 | `k_prefill` → `k_round` | 35.79 → 29.98 | 51.3 → 61.0 |
| Gate/up | 49–64 | `k_prefill` → `k_chunk` | 187.74 → 182.48 | 83.1 → 85.7 |
| Down | 49–64 | `k_prefill` → `k_chunk` | 117.71 → 109.92 | 70.3 → 75.9 |

[Nsight Compute on GPU 1](results/ncu/glimmer-batch.csv) sampled 12 launches per product and arm on eight 512-token code prompts. Application replay used native clocks and caches. DRAM reads changed by less than 0.3% per product. The round kernel assigns whole tiles to blocks, avoiding global partial sums. The chunk kernel fits a single 64-row tile and redirects unused loads back 32 rows to stay within the input. Both read similar amounts of data in less time. The four shapes accounted for only 18.7% of stock kernel time in [two Nsight Systems pairs](results/nsys/glimmer-batch.csv) on the eight longer histories. That trace used the broader candidate (15) and matches kernel launches to their CPU ranges by correlation ID. Only changed shapes are listed. Total times include every decode kernel.

[Unprofiled results](results/workloads/glimmer-batch.csv) cover three experiments. Each compares stock (0) against a candidate in the same process with separate CUDA graphs for changed shapes, `--pool-gb 2.6` on both sides, one discarded warm-up pair and six alternating AB/BA pairs. Each session reused all but one request token and generated 256 identical tokens. Rates include every session until the last finishes. The medians for candidate 12 on GPU 1 were **836.76 → 844.75 tok/s** for decode and **779.75 → 786.08 tok/s** including admission. Median paired percentages use the six individual ratios.

Candidate 3 changed the 9–16 row QKV and 33–48 row gate/up projections. Its 32K solo decode was 172.06 → 171.81 tok/s. Candidate 15 combined 3 and 12. Its GPU 0 batch ratios varied from −36.6% to +38.4% during host contention. Neither control establishes a throughput gain. Only **12** is in the patch. Its four compiled kernels matched the measured binary instruction for instruction. Eight existing chunk and round kernels also matched the stock binary.

[Final patch checks on GPU 0](results/workloads/glimmer-checks.csv) passed 35 cases on a 512-token code input, with no differences in 97,993,280 FP32 logit comparisons and the 16-row overflow check. The lab CLI raised the `--bits` tail limit from 48 to 64 and added steps of 33, 41, 48, 49, 55, 63 and 64 rows. A separate run with 8,064 cached tokens and 128 new tokens per conversation reproduced all 2,048 generated IDs from clean QEngine. These checks cover the selected rows and inputs.

To compare separate builds, apply the [cached CLI patch](engine/patches/2.7.1/glimmer-cached.patch) to both at `6c62e6df`, and the batch patch to the candidate only. Use `git apply` from the QEngine root, then build as above. Use `GM_SUFFIX=1` with `--many 8 --gen 256` for the one-token suffix, or `GM_SUFFIX=128` for the earlier prefix workload. Compare the `GM_OUT` files privately. The single-process arm selector was confined to the measurement build.

## Inspect the evidence

Run this from the repository root with Python 3.11+ and Bash or Zsh. It reconstructs 18 comparisons from recorded client and engine logs without a GPU, model weights or a running server.

```bash
python3 opencode/parallel_report.py results/opencode/parallel-{native,fast}{0,1,2}.jsonl
```

Fresh runs require separate QEngine sources and model weights. Exact replay of the original private sessions also requires inputs excluded from Git. See the [build and replay notes](docs/QENGINE-271.md), [concurrency protocol](docs/OPENCODE-MTP.md) and [QEngine license](QEngine-LICENSE).

## Repository map

| Directory | Contents |
|---|---|
| [engine](engine) | Version-specific QEngine patches, compatibility headers and build scripts |
| [kernels](kernels) | CUDA implementations grouped by attention, prefill, projections, recurrent state and mixture of experts |
| [bench](bench) | Isolated kernel benchmarks |
| [tools/profile](tools/profile) and [tools/hardware](tools/hardware) | Trace analysis, performance counters, SASS inspection and hardware probes |
| [replay](replay) | Workload preparation, direct engine execution and output comparison |
| [broker](broker) and [opencode](opencode) | Server integration and concurrent client workloads |
| [results](results) | Recorded measurements grouped by workload and subsystem |
| [docs](docs) and [archive](docs/archive) | Methods, case studies and earlier experiments including [QEngine 2.4.0](docs/archive/QENGINE-240.md) |

**Continuing work?** Read [AGENTS.md](AGENTS.md) and the latest [work log](WORKLOG.md#resume-here) first. Local builds and private fixtures belong in the ignored `build/` directory.
