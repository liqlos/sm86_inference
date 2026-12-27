# QEngine 2.4.0 archive · change rankings on RTX 3090

The comparisons below use the old baseline. [Port to 2.7.1](../QENGINE-271.md) · [Further work](../../ROADMAP.md).

**Across 96 turns, QEngine time fell from 347.685 to 248.429 s.** The best measured build, v58, saved 99.256 s or 28.55% of the time. Speed increased by 39.954%. It missed the 1.4× target by 82 ms. This gap is smaller than the observed variation. The evidence does not support a consistent +40% on arbitrary conversations.

For the most thoroughly checked accuracy result, use **v59, +38.58%**. It achieved **+31.98%** on three other conversations. These estimates cover one GPU and one active request. The [archived demo](QENGINE-240.md) uses v40. The main branch also contains later experimental modes. The v58 and v59 measurements refer to the saved libraries for those versions. The v58 results were recorded in b0b5f22 and v59 in ef15610 and c2a68f4. These commits identify experiment data. To identify the builds themselves, use the SHA-256 in the log and the library and arm fields in the JSONL files.

## Baseline and conditions

* **Native baseline** — installed libqflash_q35.so from qengine:w64-240-p17, SHA-256 `f0cb7eecafceb40cd68db2360aabbcc6e57a4a7aebff89e6d9028613cf91e0ad`. QEngine 2.4.0, revision `97511fd0a0f538eab49bba056e26921c239b5458`. Candidates were built from this revision with the [patch](../../engine/patches/2.4.0/engine.patch) and specialized kernels in [Release, CUDA 13.3, sm_86](../../engine/build.sh). All runs used the same Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 weights. Routing, experts and the standard BF16 recomputation of 16 head candidates were preserved. Greedy, K=0, without MTP, DFlash or continuation search.
* **Hardware** — Home Lab GPU 1, GeForce RTX 3090 24 GiB, GA102, 82 SMs, 300 W, PCIe 4.0 ×16, driver 615.71.09. Each pair used the same pool, with 6 GB archive KV and 96 MiB graphs. GPU 0 on PCIe 3.0 ×4 was used for separate experiments. Its seconds are excluded from the total.
* **Workload** — [OpenCode windows](../../results/workloads/window-sources.jsonl), [preparation](../../replay/session_traces.py), [replay](../../replay/session_replay.py). Before each turn, the recorded conversation was restored, including actual responses and tool results. The model generated until EOS or the specified limit. Tools were not rerun. This allows the same input to be replayed even when a generated response differs from the historical one. The three main segments come from one long conversation, #17. Raw texts and reference tokens remained private.
* **Timing** — sum of total_ms from request start to slot release, including engine input parsing, generation and cache work. Model loading, tokenization, queueing, network, user time and external tools are excluded. Speed gain is 100 × (sum of baseline times / sum of candidate times − 1). Time saved is 100 × (1 − sum of candidate times / sum of baseline times). Averaging percentages across windows would give a different answer.

| Initial context | Turns | Baseline, s | v58, s | v59, s | v59 speed gain |
|---|---:|---:|---:|---:|---:|
| 144,999 | 32 | [92.976](../../results/history/history-145k-native.jsonl) | [69.383](../../results/history/history-145k-v58.jsonl) | [70.137](../../results/history/history-145k-v59.jsonl) | +32.56% |
| 259,021 | 32 | [103.685](../../results/history/history-259k-native.jsonl) | [75.655](../../results/history/history-259k-v58.jsonl) | [76.177](../../results/history/history-259k-v59.jsonl) | +36.11% |
| 410,477 | 32 | [151.024](../../results/history/history-410k-native.jsonl) | [103.391](../../results/history/history-410k-v58.jsonl) | [104.579](../../results/history/history-410k-v59.jsonl) | +44.41% |
| Main series | 96 | 347.685 | 248.429 | 250.893 | +38.58% |
| [426,049](../../results/history/history-validation-426k-v59.jsonl), another segment of #17 | 16 | [132.957](../../results/history/history-validation-426k-native.jsonl) | — | 92.479 | +43.77% |
| [270,162](../../results/history/history-validation-270k-v59.jsonl), #24 | 16 | [58.542](../../results/history/history-validation-270k-native.jsonl) | — | 43.701 | +33.96% |
| [139,059](../../results/history/history-validation-139k-v59.jsonl), #4 | 16 | [39.799](../../results/history/history-validation-139k-native.jsonl) | — | 30.660 | +29.81% |
| [80,754](../../results/history/history-validation-81k-v59.jsonl), #8 | 16 | [47.456](../../results/history/history-validation-81k-native.jsonl) | — | 36.104 | +31.44% |
| All additional windows | 64 | 278.753 | — | 202.945 | +37.35% |
| Three other conversations only | 48 | 145.796 | — | 110.466 | +31.98% |

### Where the time went

For v58, total time to first token across 96 requests fell from 137.393 to 100.776 s. Generation after the first tokens took 147.653 s instead of 210.292 s. It accounted for **62.64 of the 99.26 s saved**. Time to first token includes history restoration and startup. Across the four additional v59 windows, excluding the first turn of each window raises the gain to +43.74%. This measures a different scenario where the large initial input has already been processed.

The [v46 recheck](../../results/microbench/recheck46.csv) at 410,477 tokens gives the clearest separation of causes. The two run orders, baseline → patch and patch → baseline, yielded +40.25% and +40.15%. The second pair also includes a stock control in the same v46 file.

| Transition on this window | Time, s | Gain | What it separates |
|---|---:|---:|---|
| [stock](../../results/history/history-410k-stock46.jsonl) → [v46](../../results/history/history-410k-v46n320C.jsonl) | 140.308 → 106.863 | 33.445 s, +31.30% | Compute path change, with 35,216 groups in VRAM for both |
| [native](../../results/history/history-410k-installedC.jsonl) → stock | 149.763 → 140.308 | 9.455 s, +6.74% | Combined effect of rebuilding, buffers and placement, 30,085 → 35,216 groups |

The first row has similar misses per step, 6.58 and 6.60. Native had 44.81. Less temporary memory leaves more room for weights and reduces PCIe paging. Miss cost depends on the slot and competition for RAM. The two speed ratios multiply. This explains why the result is plausible on this window. The ratio cannot be extrapolated to v58 or to a short request.

## Changes ranked by time saved

Adjacent saved versions are compared over the same 96 turns, sorted by the difference in total_ms sums. The [log](RESULTS.md) lists job IDs. The history-{145,259,410}k-*.jsonl files contain the arm field and placement parameters. When several parameters changed, the measurement covers the whole set. The early kernels were not individually disabled on these 96 turns. Small differences in a single pass may be noise.

| Comparison | Changes between measurements | Time saved, s | Speed gain over previous |
|---|---|---:|---:|
| native → v40 | Initial joint optimizations. INT8 and KF4 projections, MoE, GDN, HC, attention, index, chunked long-input processing and smaller TP1 buffers | 79.337 | +29.57% |
| v40 → v44 | Routing in registers, retaining attention data, gate/up, buffer reuse, archive page preparation | 6.248 | +2.38% |
| v49 → v50 | Index tiles and block selection, attention, gate/up pipeline | 3.260 | +1.28% |
| v46n320 → v49 | W8 and HC read order, rt30 router | 2.915 | +1.13% |
| v56 → v57 | Attention splitting during generation, 4 MiB transfer buffer, disabled archive splitting | 2.390 | +0.96% |
| v50 → v51 | Index threshold adjustment, pidx13 | 1.545 | +0.61% |
| v44 → v46n320 | 320 index rows, byte permutation and attention reduction | 1.513 | +0.58% |
| v52 → v53 | V reads and MoE job order | 1.275 | +0.51% |
| v51 → v52 | INT8 tiles and input attention | 1.259 | +0.50% |
| v57 → v58 | Five attention warps, disabled LEND=2 | 0.435 | +0.18% |
| v53 → v54 | idx29 and pidx14 | −0.046 | −0.02% |
| v54 → v55 | LEND=2 temporary memory borrowing | −0.062 | −0.02% |
| v55 → v56 | Archive transfer splitting | −0.813 | −0.32% |
| v58 → v59 | First H4 candidate selection variant, pf4096 | −2.464 | −0.98% |

### Individual techniques

These local measurements use different workloads and units. The ranking is by reduction in the time of each operation. The percentages do not add up and are not separate entries in the session ranking.

| Operation | Time, µs | Reduction | Scope |
|---|---:|---:|---|
| [Select 16 head candidates](../../results/head/h4-actual.csv), standard → v63 | 30.546 → 8.662 | 71.6% | 870 real rows, excluding transfer and BF16. On two turns, [92 full repeats out of 944 disappeared](../../results/head/screen-410k-x63.jsonl) |
| [Single-request attention](../../results/hardware/decode-tiles.csv), standard → att5, four warps | 34.27 → 12.80 | 62.6% | 64 merge blocks, BF16 output, v57 |
| [Eight-request attention](../../results/attention/qsa-counters.csv), standard → att3 | 74.240 → 36.224 | 51.2% | 255 → 168 registers, local memory traffic disappeared, measured under NCU |
| [Input attention](../../results/prefill/pp-pair-unit.csv), K/V storage and conversion in registers | 1167.360 → 898.048 | 23.1% | Isolated test, [counters](../../results/prefill/pp-pair-counters.csv) |
| [HC down and up](../../results/hc/hc-halves2.csv), hd119 → hd165 | 9.456 → 9.339 | 1.2% | Twice as many warps per HCD block, repeated with 24 sets of weights |
| [SASS control bits](../../results/attention/qsa-sass59.csv) | 316.1 → 312.5 | 1.1% | Six changes in a specific cubin, 42 samples. The field's meaning is tentative |

## Accuracy checks and tools

For v58, 28,868 output IDs and cache hit lengths matched. Separate checks covered [944 rows](../../results/head/head-410k-x58.jsonl) and [300,394,234,909 intermediate 32-bit words](../../results/prefill/pp-171k-v58.jsonl). Across the full main series, **v59** matched the SHA-256 of every output row after standard head recomputation via qe_debug_logits. The checks covered [9,912](../../results/validation/vocab-145k-v59.jsonl) + [8,919](../../results/validation/vocab-259k-v59.jsonl) + [10,037](../../results/validation/vocab-410k-v59.jsonl) rows of 248,320 FP32 values, totaling 7,168,501,760 values. Checks ran separately from speed measurements. The additional 64 turns confirmed 18,777 IDs and cache parameters. These are the limits of the actual checks, with no mathematical guarantee for arbitrary inputs.

| Tool | Question answered |
|---|---|
| Nsight Systems 2026.1.3, [timeline analysis](../../tools/profile/trace_cost.py) | Which kernels overlap, how much time the GPU actually takes, when CPU and copies are waiting |
| Nsight Compute 2026.2.1, [counters](../../tools/profile/counters.py) | DRAM and L2, conflicts, active warps, dependency stalls, registers, local memory accesses |
| ptxas, cuobjdump, nvdisasm, [cubin comparison](../../tools/hardware/compare_cubin.py) | How loads, FFMA, MMA and barriers changed after compilation, whether diagnostic and normal builds have identical code and constants |
| [SASS editor](../../tools/hardware/sass_control.py), [warp timings](../../tools/hardware/warp_timing.cu), [register timings](../../tools/hardware/bank_timing.cu) and [instruction chains](../../tools/hardware/silicon.cu) | Control bits, warp contention, latency via clock64, globaltimer and SM ID. Testing GA102 hypotheses outside the profiler |
| NVML, nvidia-smi, [bus telemetry](../../results/memory/pcie1-410k-pair.csv) | Clock, power, free memory, PCIe traffic. Physical cards compared separately |
| Compute Sanitizer memcheck, racecheck, synccheck | Selective address, race and synchronization checks on individual kernels |
| [History](../../replay/compare_replay.py), [head](../../engine/patches/2.4.0/head_audit.patch) and [KV](../../replay/kv_probe.py) checks | IDs, cache state, full-output checksums, reversibility of permutations |

## Failed experiments

| Experiment | Observation and decision |
|---|---|
| H4 selection at the first boundary, v59…62 | On [real logits](../../results/head/h4-actual.csv), 122.54 µs versus 30.55 for standard selection. Random data hid frequent fallback to a full pass. Only the corrected v63 and difficult ties warrant further attention |
| [Three K/V buffers](../../results/attention/qsa-3-stage.csv) | 66,560 bytes of shared memory allow one block per SM, 1112 versus 989 µs. Greater depth is inefficient at this size |
| [Cooperative HC grid](../../results/hc/hc-coop.csv), [HC splitting](../../results/hc/hc-split.csv), [extra BF16 CTAs](../../results/head/bf-cta-rate.jsonl) | Gain below 1% or within variation. More blocks alone help little |
| [Hierarchical index](../../results/attention/idx-parallel64.jsonl) | After fixing the tail write, 5.107 versus 4.925 ms. Check unused words too |
| [Bulk SASS hint changes](../../results/attention/qsa-sass59.csv) | Removing and adding YIELD increased 316.1 to 317.6 and 322.6 µs. A local effect on individual instructions does not justify broad replacement |
| [LEND=2](../../results/memory/cache5155.csv), [archive splitting](../../results/history/history-410k-v56.jsonl) | Fewer generation misses came with more input misses. Both versions lost on the 96-turn total |
| [Graph reuse across variants](../../results/prefill/pp-screen20.jsonl) | Early prefill v20 comparisons are invalid because the old graph could run. Repeat in a fresh process or with verified recapture |
| FP32 changes under instrumentation | Diagnostic idle43 changed square rounding in FFMA. All 248,320 values in the first row differed. The order is recorded in 3b1509d. Also compare against the binary from the image |
| [Input boundary changes](../../results/prefill/arch-compare.csv) | Even the standard library could produce the same 870 IDs with different logits under a different split. Fix the archive, [boundaries](../../results/memory/archive-boundaries.csv) and exact outputs on both sides |

The [detailed log](RESULTS.md) contains the other modes, errors, fixes, sources and job IDs. The plans recorded there reflect the course of the work. New searches have stopped.

## Transfer limits

The patch is not tied to a card serial number. The closest target is another RTX 3090 24 GiB with the same QEngine, model and TP1 mode. Even with GA102, free VRAM, PCIe width, RAM pinning, power limit and history length matter. Another sm_86 card may have a different SM count and cache size. Matrix shapes, KF4 format, routing scheme, KV and head are model-specific. New engine revisions, other models, concurrent users, MTP and multiple GPUs require their own comparison.
