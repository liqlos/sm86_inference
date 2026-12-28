# P1 runtime kernel selection

See the [current MTP coverage](#dependent-rows-and-916-rows) and [direct replay](#direct-replay-2026-12-28). The offline Python dispatch table is a proposal and does not control QEngine.

## Compatibility

The tested checkpoint is `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207` on one RTX 3090 with QEngine [6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). The Q35 build fixes width 2048, 40 trunk layers, 256 experts and top-8 routing. The [expert kernels](../kernels/moe/moe_rows.cuh) expect four 128-channel groups per expert. KF4 unpacking, scales and shared INT8 records depend on the exact format. GDN and attention depend on different constraints, including projection layout, state precision, split order and KV format.

The [2.7.1 patch](../engine/patches/2.7.1/qfn271.patch) checks the finalized plan and every loaded trunk layer in `Worker::set_serving`. A [nonzero selector](../kernels/lab.cuh) returns an error before activation for a split model, non-S16 state, missing KF4 or shared weights, or missing INT8 router, GDN or attention projections. Selection uses the in-memory layout, including weights converted at load. The guard does not identify a particular checkpoint by name. Other checkpoints with the same layout still require independent validation. Existing operation-specific checks still apply.

In [QEngine's PP driver](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/exchange_pp.cpp#L917), each stage calls `batch_launch`. Its [Plan](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/engine.h#L373-L382) can have `ngpu == 1` even when the model spans multiple cards. The single-card path requires one stage owning the complete layer range. Its process-wide arm and scratch buffers are unsuitable for simultaneous stages. Use the native library for PP. An explicit incompatible fast request fails instead of silently recording stock throughput as fast. The [PP roadmap](../ROADMAP.md#p2-pipeline-parallelism-and-memory-placement) covers the stage-local port.

Runtime checks on build `ee3a87898cc3`:

- [One GPU](../results/workloads/qwen4/mtp-guard.csv), d173dea521e4. All 26 requests across K=1/2 and 1/4/8 sessions matched native token IDs, draft counters and cache lengths. K=1 at eight sessions reached 1066.52 tok/s in this single check.
- Two RTX 3090s with `FLASH_PAR=pp` (190c4127cf37) and one GPU with the INT8 router disabled (58332b4b659b). Each rejected the nonzero profile with −1. Explicit stock selection and a subsequent `step_batch` succeeded in the same process. These checks cover rejection and recovery only. The router test used the same checkpoint. No other quantization was benchmarked.

## Previous fast build on QEngine 2.7.1

From `build/271/src/models/qfn/step_rows.cuh`, [qfn271.patch](../engine/patches/2.7.1/qfn271.patch), and [mtp271.patch](../engine/patches/2.7.1/mtp271.patch):

| Operation / check | Constraint in 2.7.1 | Source location |
|---|---|---|
| `trunk_b` fast branch | `m <= 8`, `ngpu == 1`, `first() && last()`, `state16_mode() == 1` | `mtp271.patch`, `trunk_b` |
| `gdn_conv` / `gdn_rec` | `m == nseg` (independent rows only), `state16_mode() == 1`, `abn == 1` | `mtp271.patch`, `gdn_b` |
| `qsa_attn` (`cohort`) | `m == 1`, `dec_split_ == 8` | `qfn271.patch:1024` |
| `moe_router` (`v5`) | `m <= 8` | `qfn271.patch:682` |
| `moe_down` (`sm86_down`) | `L.shr && m <= 8` | `qfn271.patch:751` |
| `hc_rw` (`l2u`) / `next_hc_` | `m <= 8` threshold | `qfn271.patch:382,1119` |
| Batch CUDA Graph key | `(arm.id << 45) \| (lpb_ << 43) \| (bmask_ << 42) \| (con_ << 40) \| ((ragged ? m : 0) << 24) \| (nseg << 16) \| (k << 1) \| bsamp_` | `step_rows.cuh:1173` |

Raising `m <= 8` in `trunk_b` alone is unsafe: `moe_router`, `moe_down`, `hc_rw`, and `qsa_attn` each carry independent row bounds and memory/layout assumptions.

## Graph-key safety rule

The current `step_rows.cuh:1173` key encodes `arm.id` in the upper bits of a 64-bit integer. If a single `arm.id` ever selects different kernels dynamically at runtime (based on `m`, `nseg`, `dependent_rows`, or `free_vram_mb`), that choice **must** be part of the graph cache key. Otherwise CUDA Graph replays a stale kernel captured for the previous shape (the same failure class as `pp-screen20` in [FINDINGS.md](archive/FINDINGS.md#failed-experiments)).

[replay/p1_dispatch.py](../replay/p1_dispatch.py) models a collision-free `BatchGraphKey` containing both QEngine's existing flags and the full `selected_ops` tuple, plus hard eligibility guards and strict `"stock"` fallback for unknown or unmeasured shapes.

## Offline verification

```bash
python3 replay/p1_dispatch.py table
python3 replay/p1_dispatch.py simulate --k 1
python3 -m unittest discover -s tests -v
```

## Dependent rows and 9–16 rows

[mtp271.patch](../engine/patches/2.7.1/mtp271.patch) now keeps specialized kernels active for draft rows.

| Shape | Specialized | Stock |
|---|---|---|
| `m <= 8`, `m == nseg` | full profile, unchanged | — |
| `m <= 8`, `m > nseg` | full profile, GDN through [`sm86_conv_rows` and `sm86_rec_rows`](../kernels/state/rec_rows.cuh) | — |
| `9 <= m <= 16` | GDN, attention, index selection, index preparation by head, attention merge, experts through [`moe_rows.cuh`](../kernels/moe/moe_rows.cuh) | dense projections, router, HC, index scores |
| `m > 16` | — | everything |

Each new GDN block owns one segment and walks its rows in order, as the stock segmented kernels do. History, delayed rows and state are read once, then carried in registers. Prefix commits of zero, one or several accepted rows follow the stock order.

From 11 rows the engine limits key splits by list length (`qd_mint`, at least 16 tiles per split). `sm86_k_qsa_pipe<0, 16>` repeats that rule, so partial sums stay in the same groups. A non-default `FLASH_ATTN_DMIN` or `FLASH_ATTN_CHUNK=1` fails the existing check instead of changing arithmetic.

Above 8 rows the engine builds one job per selected expert group, with the list of rows that picked it. `sm86_gate_rows` and `sm86_down_rows` read the same lists and write the same buffers. They replace stock only for KF4 experts with all four INT8 shared groups on one GPU and floating-point sums. Every other case, and the MTP layer, keeps stock.

| Kernel | Stock registers | New registers | Change |
|---|---:|---:|---|
| gate/up | 157 | 80 | two row tiles instead of four, so the register file fits six blocks per SM instead of three |
| shared gate/up | inside gate/up | 55 | separate kernel, runs beside the router |
| down | 99 | 125 | two jobs loaded ahead instead of one, routed and shared experts in separate loops, still two blocks per SM |

The register counts from ptxas are compared with [hardware counters and timings](#what-explains-the-speedup).

The packed-input dense, router and HC kernels hold eight rows and stay stock. Above 16 rows the router and GDN gate projections change their summation order, so 16 is the upper bound. The existing graph key covers the selection: the profile is a function of `arm.id` and `m`, and `m` follows from `nseg` and `k` or is stored for ragged shapes.

### GPU checks

On the RTX 3090 (GPU 0), [GDN](../results/microbench/gdn-rows-gpu0.txt) matched both reference paths across 15 shapes and 24 steps per shape, including state, history and partial acceptance. [MoE](../results/microbench/moe-rows-gpu0.csv) matched activations and outputs in 48 nonzero cases. The gate alone slowed down with a pool of 10 experts. Both suites use synthetic inputs.

The optional [telemetry patch](../engine/patches/2.7.1/telemetry271.patch) reports shape eligibility only. Code 3 denotes 9–16 rows. Check the actual kernel names in Nsight Systems to verify dispatch.

### Direct replay, 2026-12-28

[Measurements](../results/workloads/qwen4/mtp-rows.csv) on Home Lab GPU 1 (RTX 3090, PCIe ×16), QEngine 2.7.1, Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207. Use [p0_direct.run_trial](../replay/p0_direct.py), short decode_sync, greedy, EOS or 512 output tokens, one process per library and K. In each process run 1, 4 and 8 requests in order, resetting prefixes between trials. Use the fixture pool of 229,376 tokens (448 periods), 8 slots, 6 GB archive, 96 MB graphs, no lookup, DFlash or one-warp summation. Use the fast arm from [switch_ab.sh](../broker/switch_ab.sh) without changing the broker. The first trial includes first-use costs. Direct prefill is serial, and generation starts once all requests have their first token. There is no client or broker queue in this measurement.

The native reference (f1f1aded) and candidate (bfc69727, source c0f342b) matched all 26 requests at K=1 and K=2. Checks covered hashes of 13,312 output IDs, draft counters, cache lengths (all zero), and step-by-step batch sizes and token counts. This does not check full MTP logits or prefix reuse. At K=2 with eight sessions the full batch has 24 rows and still uses stock kernels. Its median step was 19.43 ms vs native 19.38 ms.

At K=1, ABBA used the previous fast library (A, 66fb84cb) and candidate (B), two fresh processes each. Each run also passed the reference checks. Both builds kept all required expert groups available during decode. The engine resets expert counters on every successful start. For these grouped trials the CSV sums consecutive decode-miss deltas within a process to recover each trial's count. No start occurred during generation.

| Sessions | A → B decode tok/s | Change | A → B full batch step, ms | A → B total, s | A → B last first token, ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 309.1 → 313.3 | +1.37% | 5.93 → 5.85 | 1.747 → 1.738 | 94 → 107 |
| 4 | 787.3 → 797.9 | +1.35% | 9.42 → 9.30 | 3.029 → 3.005 | 433 → 443 |
| 8 | 918.0 → 1049.7 | +14.34% | 16.18 → 14.08 | 5.471 → 4.917 | 1018 → 1023 |

Means of two trials. Decode throughput excludes the first token of each request. Full batch step is the mean of per-trial medians before any request leaves. The CSV p95 gap is between successive step returns for a request, excluding the first gap that can contain other prefills. A step may emit multiple tokens.

### Short prefill recheck

The first native and guarded K=1 trials measured 95.41 and 99.41 ms (8,029 → 7,705 tok/s). [Repeat fc950b2e38e1](../results/workloads/qwen4/mtp-first.csv) used the same GPU 1 fixture and four fresh processes in native, guarded, guarded, native order. Run only the 766-token prompt 16 times per process, resetting the prefix each time. First admissions took 130.95, 103.80, 100.34 and 135.99 ms. Medians of the remaining 15 per process were 122.34, 96.11, 95.06 and 123.34 ms. The pooled repeat medians are 123.23 → 95.38 ms. All 64 matched the reference output hash, length, draft counts and zero reuse.

The original 4 ms loss did not reproduce. Native moved by more than the original gap across runs. Its original 95 ms remains unexplained. This compares whole builds (974 vs 706 host-backed experts on replay), with a background CPU compilation during part of the series. Neither the size of the new gain nor a cause for the old outlier is established across hosts or power states.

### Nsight Systems

Separate runs with the optional telemetry patch, K=1, eight sessions. Both matched the same reference. Of 281 steps, 259 had 16 rows, 13 had 10–14 and nine had ≤8. [Decode](../results/nsys/mtp-rows-decode.csv) captured steps 64–83 via FLASH_PROF_STEPS, CUDA Graph node tracing. In 309.92 ms there were 800 calls each to sm86_gate_rows and sm86_down_rows. Their exclusive shares were 23.6% and 15.1%, followed by gemv_w8p_kernel at 14.9%. [Prefill](../results/nsys/mtp-rows-prefill.csv) captured all eight admissions before step zero. Largest contributors were sm86_prefill_gu (15.4%), sm86_rows_tile (13.6%), k_hcd_pf1 (9.8%) and pp_moe_dn_q2 (9.7%). Percentages exclude overlap with other kernels and use first kernel start to last kernel end as denominator. Profiling overhead prevents treating these durations as uninstrumented times.

### Isolated follow-ups on GPU 0

- [Wide dense](../results/microbench/w16-lookahead.csv), b747c6e01d8e. One group of weight lookahead in gemv_w8p_kernel<2> with the same warp ranges. All nine cases matched. The upper median of 14 samples (index 7, eight layers repeated eight times) rose from 35.50 to 41.52 µs for 12,288 × 2048 at 16 rows. The 9216 × 2048 projection also lost time and 2048 × 4096 was essentially flat. Reject.
- [MoE down](../results/microbench/moe-rows-memory.csv), c85d7bf8e76f. Compare the current two-job pipeline, shared pitch 24 instead of 16, and inactive lanes reusing activation row zero. Run these in forward and reverse order on the same routing data. Padding was neutral. Reuse took 72.58 vs 81.79–81.92 µs for 16 rows and a 256-expert pool. In [all 48 cases](../results/microbench/moe-rows-active.csv), ad01ab2f7412, outputs and activations matched stock. Compared with the [original benchmark](../results/microbench/moe-rows-gpu0.csv), eight-warp down gained about 11% in duration for pools of 48 and 256 experts, but took about 3% longer for 10. The internal debug mode FLASH_MOE_DN_1W=1 took 21–30% longer by pool median.
- [Nsight Compute](../results/ncu/mtp-down-reads.csv), 6f03fa0e0508. GPU 0, eight matching down launches, 16 rows, pool of 256 experts, normal eight-warp mode, clock and cache control off. Mean global-load sectors at L1 fell from 8.87M to 3.27M, L2 read sectors from 4.14M to 2.26M, but DRAM reads only from 56.52 to 55.74 MB. Kernel duration fell from 82.62 to 73.97 µs. Inactive columns do not participate in any stored accumulator. The change lets them share the first valid column's memory transactions.

### What explains the speedup

[Nsight Compute](../results/ncu/mtp-wide.csv), GPU 0, job 85ac2b64a2ac. Compare the same eight layers in the 16-row, 256-expert case. Use the nine-case subset of [moe_rows_bench.cu](../bench/moe_rows_bench.cu) with 9, 12 and 16 rows, one_warp=0 and one timing repeat. Filter the five kernel names in the CSV, skip 960 matching calls, collect 40 with clock and cache control disabled. Times in the raw counters are ns. The first eight cases each issue 8 correctness and 16 timing calls per kernel.

Stock grouped gate/up allocates four row tiles. Limiting the wide path to two tiles cuts registers from 157 to 80. Measured active warps rose from 24.33% to 47.34% and DRAM throughput from 72.73% to 92.57% of peak. Mean stock gate/up was 173.56 µs, versus 130.20 µs routed plus 10.48 µs shared. The latter can overlap the router. Stock down took 89.42 µs vs 81.93 µs with two-job lookahead. These are component measurements. The first ABBA also enabled dependent GDN and wide attention, so the 14.34% cannot be attributed entirely to MoE.

[Second ABBA](../results/workloads/qwen4/mtp-active.csv), GPU 1, 864de8f5fa34. The only changed device code between bfc69727 (old1/old2) and bf4be1d8 (c1/c2) was sm86_down_rows, verified with [compare_cubin.py](../tools/hardware/compare_cubin.py) across 1,809 text and 2,090 constant sections. Reusing activation row zero for inactive columns improved eight-session K=1 decode from 1048.90 to 1068.26 tok/s (+1.85%), and total time fell from 4.929 to 4.859 s. One and four sessions changed by +0.19% and +0.10%, within variation. The wide kernel is inactive for those full batches. Both K=1 repeats and the K=2 check (c3) matched native outputs, draft counters and cache lengths.

[Warm control](../results/workloads/qwen4/mtp-warm.csv), 4cffaeed43a8. Repeat K=1 without reloading B (bw), then A (aw), resetting prefixes each trial. After excluding the first trial, the median first-token time at one session was 93.66 vs 94.75 ms. The initial cold difference did not persist. This does not rule out a cold-start regression.

### Gate/up and INT8 follow-up on SM86

[Isolated timings and bit checks](../results/microbench/mtp-projections.csv) and [Nsight Compute means](../results/ncu/mtp-projections.csv) on GPU 0, separate jobs, clocks and cache control off. NCU time is ns, eight launches per variant unless indicated. The W8 control uses QEngine 2.7.1's exact K split (3/4/5 warps respectively at 12288×2048, 9216×2048 and 2048×4096), eight matrices, 14 samples of eight passes after warming, upper median. MoE uses the routing generator from [moe_rows_bench.cu](../bench/moe_rows_bench.cu). All 106 synthetic result rows had zero differing words. Private harnesses are in Home Lab `mtp-rows/build/deep*`.

- **Wide gate** (26cefe9d0578, a0c91b1713b9, aa9ba271ffe9). At 16 rows with 256 experts, p1moe-active reached 90.1% of peak DRAM throughput. Branching once per job into fixed one- and two-tile bodies (deeptile) changed gate time from 140.48 to 139.39 µs including shared work. Keep the simpler loop.
- **W8** (a0c91b1713b9, aa9ba271ffe9). Apply the sign-bit XOR to the original packed word and inject 0x64 during byte permutation before the same half2 subtraction (perm). At 16 rows this saved 1.73 µs on 2048×4096 but only 0.32 µs on 12288×2048. Hard-coding K and warp count (fixed) did not help the latter. At eight rows perm regressed on the large input.
- **PP shapes** (f69b79c2031a, 7ad3c35cd84f). Scheduling shared jobs first (ppgate) increased gate time from 79.87 to 83.20 µs at eight rows and 256 experts. Hoisting W8 input loads raised register use from 116 to 138. Using the long loop everywhere (slim) cut it to 72 but more than doubled long scoreboard stalls per issue on 12288×2048. Both slowed that shape.
- **Pack once** (258841734f93). Use QEngine's xpack_kernel followed by gemv_w8p_kernel<1> for 4–8 rows. The 12288×2048 GEMV at eight rows used 40 instead of 116 registers, 1.60M instead of 2.38M L1 global-load sectors and 83.8% instead of 71.0% peak DRAM throughput. Including packing, 39.97 → 36.56 µs and 34.88 → 28.72 µs on the two inputs. Exclude the output (13.87 → 16.91 µs). NCU counters cover GEMV alone.

[Marlin](https://github.com/IST-DASLab/marlin) reuses activations across weight loads. Its FP16 reduction would change our arithmetic. The [dual-3090 vLLM experiments](https://github.com/lulakien/qwen4-35b-a3b-2x3090/blob/main/notes/moefast.md) also select by row count, but QEngine already fuses routing at up to eight rows. [qwengine](https://github.com/satellitedown/qwengine/blob/HEAD/src/kernels/moe/moe_decode.cu) is a useful reference for overlapping down-projection loads with gate/up. Its NVFP4 layout differs from KF4.

[TP1 replay](../results/workloads/qwen4/mtp-projections.csv), f3d7c9fe5c2f. Apply perm only at 2048×4096, 9–16 rows and five warps. Repeat the [long fixed-order protocol](OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) in ABBA order (ee3a87898cc3 / c45485b3b2cc). All four runs matched native on 12288 IDs each, draft counters, cache lengths and step sizes. Mean summed decode changed from 12.451 to 12.389 s (+0.49%). Keep experimental given the small effect and only two repeats.

### Two-stage PP input experiment

Apply [pp-w8.patch](../engine/patches/2.7.1/pp-w8.patch) alone with `patch -p0` at the native v2.7.1 source root and rebuild qflash_q35. The [TP1 selector](#compatibility) stays disabled. The experiment requires explicit `FLASH_PAR=pp QE_Q35_PP_PACK=1`. The environment selects an experiment, not a checkpoint check. Use only the tested Qwen4 KF4 DenseINT8 layout with one stage per RTX 3090. Each uses QEngine's existing per-device packing buffer on the projection stream. Do not assume independent scratch for simultaneous streams on one device.

[Nsight Systems](../results/nsys/mtp-projections.csv), d914f5e88aed vs a6d1449ed1c2, same cached 20-call range. On GPU 0 the 9216×2048 projection fell from 32.65 to 25.02 µs plus 1.63 µs for packing. On GPU 1 it fell from 32.59 to 25.13 + 1.64 µs. The 12288×2048 projection including packing fell from 37.85 to 34.37 µs and from 40.04 to 37.14 µs respectively. Counts can differ at capture boundaries.

[HTTP](../results/workloads/qwen4/mtp-long.csv), d914f5e88aed, same 21/19 split and 6 GB archive. In one pair the two cached waves took 9.164 s total on stock (ppbigdeepstock1) and 9.202 s packed (ppbigdeeppack1). Per-session mean server decode time fell from 3.498 to 3.448 s. No demonstrated client gain. Leave disabled by default.

[Direct controls](../results/workloads/qwen4/mtp-projections.csv), d914f5e88aed then 1fd17664735b. The first PP pair matched all 12288 output IDs but differed on one draft counter. With the default persistent scheduler even same-build repeats changed full replies (10/24 native, 2/24 packed), despite constant admission order and prefixes. The second native run was also slower. No causal attribution from those times. In f86b652c9fe9 both builds used FLASH_PPB_PERSIST=0 to run bounded rounds. All 12288 IDs, draft counters, prefix lengths and per-step return sizes matched. Summed decode took 16.350 s stock and 16.514 s packed. This does not establish equivalence with persistence enabled. CSV comparisons use the first native PP run for persistent rows and the native round control for round rows.

### Both pipeline stages in one trace

[Full process, job 76406b2db03c](../results/nsys/qwen4-pp-full.csv). Native QEngine 2.7.1, forced PP mode B, layers 0–20 and 21–39, 6 GB archive, K=1, [eight HTTP histories](OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse), 512 generated tokens each. Nsight Systems 2026.1.3 ran from process launch through shutdown with `--trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite`. Mark Engine construction, start_begin, prefill_more, prefill_multi, start_finish, step_batch and release with NVTX ranges named after each method. Enclose each client wave in `wave-0`, `wave-1` or `wave-2`. Run `python3 tools/profile/stages.py --clip-tail build/long-ppbigpipetrace.sqlite` on the export.

Admission extends through the last start_finish, including concurrent generation. Drain runs from there to the final HTTP response where trace coverage permits. The final 334.51 ms of wave 2 contain NVTX step_batch calls but no CUDA runtime, kernel or copy records. Exclude this tail at the last GPU activity. Counting it as idle inflated the last drain gap to 20%. GPU columns count the union of recorded CUDA kernels and copies per device. Both and neither refer to simultaneous activity. Copy only means at least one transfer and no recorded kernel on either device. It is included in GPU coverage. Gaps may include CPU work, waits and instrumentation. The CSV reports summed durations per operation, retaining all copies and kernel totals ≥0.1% of the phase per device. Coverage uses every kernel and copy. These times describe the trace and cannot substitute for unprofiled throughput.

| Range | Wall, ms | GPU 0 | GPU 1 | Both | Neither | Copy only, ms |
|---|---:|---:|---:|---:|---:|---:|
| Engine construction | 43,679 | 9% | 2% | 1% | 89% | 4,035 |
| Cold admission | 21,245 | 69% | 65% | 44% | 10% | 1,448 |
| Cold drain | 2,859 | 62% | 70% | 49% | 17% | 12 |
| Cached admission 1 | 1,194 | 63% | 46% | 32% | 23% | 792 |
| Cached drain 1 | 4,120 | 77% | 82% | 72% | 13% | 29 |
| Cached admission 2 | 1,092 | 65% | 44% | 33% | 25% | 638 |
| Cached drain 2, observed | 3,871 | 77% | 82% | 72% | 13% | 23 |

[Gap attribution](../results/nsys/qwen4-pp-gaps.csv) uses the same command with `--gaps`. Across the two cached drains, 536 and 511 ms had no recorded kernel or copy on either device. Of these gaps 356 and 358 ms fell inside step_batch. Independently, 438 and 431 ms intersected a CPU cudaGraphLaunch call on at least one thread. These categories overlap. Node tracing adds overhead and a runtime call can also wait for earlier work. The 13% gap is an upper bound on time potentially recoverable in this capture.

[Graph-level control, job 7079c606cd22](../results/nsys/qwen4-pp-graph-gaps.csv). Repeat with `--cuda-graph-trace=graph --cuda-flush-interval=2000` and analyze with `--gaps --clip-tail`. Count entire graph executions as occupied. In the first complete cached drain, gaps outside graphs, kernels and copies totaled 82.6 of 3,699.6 ms (2.23%). Only 6.6 ms coincided with host graph launches. The second drain is partial even with periodic flushing. Stop at the earlier of the two devices' last graph completions, 74.780 s into the trace, leaving 19.3 ms of gaps in 1,269.3 ms observed. This coarser mode hides gaps inside graphs and changes profiling overhead. Neither trace measures free SM capacity. Do not project a 13% speedup from scheduling alone.

QEngine already allows [four steps ahead](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/capi_step.inc#L427-L451) by default in persistent PP without pending prefill. [SGLang](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) prepares next-batch metadata concurrently with GPU work. That approach targets scheduling latency. A longer lookahead cannot remove a synchronous graph submission or the cost of preserving a fork. [PagedAttention](https://arxiv.org/abs/2309.06180) shares KV blocks across requests. QEngine already shares archived prefix segments in kv_evict.h, while resident sibling branches occupy separate regions.

* **Admission.** Cold P2P copies moved 4.79 GB in 1.46 s of summed activity. Each follow-up reused 142,919 tokens, yet device-to-host copies totaled 2.47 and 1.83 GB across both devices. The server logged seven releases to the archive in each follow-up and two then three restores. The fixed assistant reply branches from a prefix. In [capi_prefill.inc](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/capi_prefill.inc#L333-L402), a live end continues in place, whereas forking a resident checkpoint can evict a slot or sync its old contents before restoring state. [Background pre-archiving during decode](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/capi_kv_preempt.inc#L247-L254) excludes mode B. The [cache experiment](#preserving-forks-in-two-stage-pp) separates these paths using native admission counters.
* **Decode.** During the cached drains P2P copies totaled only 44 and 42 ms. The two stages often overlap, so adding their kernel savings overstates end-to-end impact. On GPU 0, gate/up and down summed to 1,160 and 1,090 ms per drain, versus 1,106 and 1,051 on GPU 1. Test the small-row expert path first.
* **Shape.** In both cached waves combined, group `CUPTI_ACTIVITY_KIND_KERNEL` for `k_moe_gu` by gridY. Counts at 68, 132, 196, 260 were 164, 533, 902, 43,224. With four groups and top-8, the stock launch bound is 4 × (8 × rows + 1). Thus 96.4% had eight rows. No `k_moe_gu_g` appeared. The 9–16-row TP1 path never applies here. PP already holds all experts in VRAM, eliminating the TP1 placement advantage. The earlier negative W8 control only tested one projection change.

### Preserving forks in two-stage PP

[Direct replay](../results/workloads/qwen4/mtp-pp-cache.csv), Qwen4 KF4 DenseINT8 MTP, both 3090s, K=1, 21/19 layers, 6 GB archive, 229,376 KV tokens. Run [pp_cache.py](../replay/pp_cache.py) with the eight private histories above, `FLASH_PAR=pp FLASH_PPB_PERSIST=0 FLASH_START_SLOW_MS=0.001` and eight slots. For each case reset prefixes, admit shortest first, then generate 512 tokens each. Admission ends at the last first token. Decode is 4,088 tokens after admission. Group rate is 4,096 divided by admission plus decode seconds. CSV times are seconds unless marked ms. Pool, restore and live-save columns sum rounded server timings and include more than DMA. The earlier profiled HTTP wave overlaps admission and generation and has different timings.

* **Live versus fork** (6067a63e23fd, `CASES=fork,live,idlefork,idlelive`). Appending all generated IDs and the next 29 fixture tokens kept eight live ends. Mean admission took 315 ms over two turns, including 121 ms saving checkpoints. Replacing replies with the fixed follow-ups left 142,919 cached tokens but evicted eight slots per wave. Five requests copied from a resident slot, three restored from RAM. Admission took 726 ms. These cases have different histories.
* **Prepayment**. Calling archive_more in 64 MiB chunks until done between waves took 244–247 ms on average, separately from admission. Live and fork admissions fell to 187 and 398 ms. [The server already does this when idle](https://github.com/bpx03/QEngine/blob/v2.7.1/server/core/generator.py#L1680-L1692). With immediate follow-ups this work still costs time.
* **Capacity** (96768fe97a3a, 16 slots, `CASES=fork,live,fork`). The fixed KV pool still required five then eight evictions. Mean fork admission was 665 ms. Exclude 64a8fd2335f6 with a 524,288 pool. PP capped 24 slots at 16 and crossing the RoPE precision threshold changed all eight cold outputs.

[Opt-in experiment](../engine/patches/2.7.1/pp-fork.patch), c46796a1beda. Apply with `patch -p0` to native v2.7.1 before building Q35. Run `CASES=return,fork,idlefork,fork` in fresh processes with the same library (c57a8eae), first `QE_Q35_PP_FORK=0`, then 1. When every slot is occupied, a fork can evict the next request's parent. Instead, preserve the inactive source completely in RAM and take QEngine's same-slot path if the guards pass. This avoids a prefix copy or reload while retaining the old branch. The new path is off by default and separate from the single-GPU build.

| Four immediate fork waves | Native policy | Same slot |
|---|---:|---:|
| Mean admission, ms | 718 | 531 |
| Pool / restore per wave, ms | 320 / 169 | 243 / 63 |
| Other slot / archive / same slot per wave | 5 / 3 / 0 | 0 / 0 / 8 |
| Decode tok/s | 864 | 868 |
| Group tok/s | 751 | 781 |

Across all twelve matched waves all 49,152 output IDs, reused lengths, per-request draft counter deltas and per-step lengths agreed. In the return case the final turn resumes the original 512-token answer after a fork. Both policies restored all eight parents. Against an uninterrupted continuation with the same input, only the same three replies matched in either policy. First differences on the others were at zero-based indices 31, 133, 99, 141 and 134. The CSV reference column distinguishes that control from the matched test. No logit comparison or claim of history-independent output.

[Persistent PP over HTTP](../results/workloads/qwen4/mtp-pp-http.csv), e2d93f9e04c1. Same library, eight concurrent long-history requests through the [broker-style loopback server](OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse), no external queue, fresh process per run in a0, a1, b1, b0 order. The last digit is the flag. Keep native persistent scheduling and slow-start logging in both arms. Wave 0 is cold. Waves 1 and 2 have fixed follow-ups, 142,919 reused tokens, 240 then 472 new tokens and 4,096 output tokens per wave. TTFT is the mean of four wave medians. Group rate includes admission through last client response. Session rates come from engine generation timings.

| Four fixed HTTP fork waves per arm | Native policy | Same slot |
|---|---:|---:|
| Mean wall time, s | 4.147 | 3.957 |
| Group tok/s | 987.6 | 1,035.0 |
| Mean session decode tok/s | 150.8 | 151.8 |
| TTFT, ms | 630 | 440 |
| Mean pool / restore per wave, ms | 274 / 223 | 243 / 60 |
| Other slot / archive / same slot across 32 requests | 14 / 16 / 2 | 0 / 0 / 32 |

The 4.8% rate gain (+3.9% and +5.7% in the two pairs) came mainly from the second fork. The first wave of forks still paid to save the parent and one pair slowed slightly (4.094 → 4.104 s). Cold waves took 22.44 → 22.56 s. Even the two native-policy processes matched 0/24 complete messages at fixed inputs with dynamic admission. Use these runs for timing and the fixed-order runs for token checks.

Waves 3 and 4 echo the actual assistant messages instead of a fixed reply. Many answers hit the 512-token cap during reasoning. The [server omits reasoning-only turns](https://github.com/bpx03/QEngine/blob/v2.7.1/server/core/generator.py#L1012-L1037) with its default settings. Only 6/32 and 8/32 requests continued a live end. Histories now differ between arms, so exclude these waves from the speedup.

**Visible answers** (a1c2fc3f2ea2, v0 and v1). Ask for `chat_template_kwargs.enable_thinking=false` from wave 0, allow normal EOS and append each complete returned message before asking the next question. All 48 responses contained text. All 32 follow-ups used native live ends, bypassing the patch. Saving eight live checkpoints took 114–120 ms per wave with no restores. Mean TTFT was 227 → 221 ms. Group throughput fell from 970 to 885 tok/s in this single pair despite similar mean session rates (150 → 149). Session 0 finished last in both v1 follow-ups, taking 3.96 and 3.72 s to decode versus 3.48 and 3.45 s for v0's last sessions. Output lengths varied. The timing difference cannot be attributed to the unused branch. Leave the experiment off for general use.

### Stage-local MoE probe

[Job 2cd97c1a9f59](../results/workloads/qwen4/mtp-pp-moe.csv), same 21/19 split and fixed-round protocol as the W8 control. In a separate native 2.7.1 build (1c5309dd), start with `QE_Q35_PP_MOE=0`, then restart with 1. This private experiment retains k_route_f and uses [sh6 and gu20](../kernels/moe/gu.cu), [down 17](../kernels/moe/down_shuffle.cuh) for multiple rows and [down 31](../kernels/moe/down_one.cuh) for one. It passes the shared activation through unused space in each worker’s acth_ allocation, beyond the maximum 260 jobs at eight rows. Stream events order shared and routed work. This requires a single device per PP stage, KF4 with INT8 shared groups, fused routing and ordinary down. It excludes prefill and the MTP layer.

All 12,288 output IDs, prefix lengths, draft counters and step sizes matched native bounded rounds in each run. Decode took 14.301 → 14.078 s (858 → 871 aggregate tok/s, +1.6%). The two cached waves took 11.800 → 10.788 s total, but 0.865 s of that 1.013 s difference was admission, outside the targeted batch decode. Each wave logged eight releases and three restores in either run. Do not attribute the entire change to the expert kernels. Earlier stock decode took 16.350 s before a host restart. This one pair cannot establish a durable gain. No residual or logit audit, persistent-scheduler equivalence or broker deployment.

[Activation check 2006382e328b](../results/nsys/mtp-pp-moe.csv). Nsight Systems traced graph nodes during calls 17–36 of the first cached wave. There were 5,040 launches each of sm86_sh8, sm86_gate_groups and sm86_dn_shuffle on GPU 0, and 4,560 each on GPU 1. That is 240 passes × 21 and 19 layers. GPU 1 retained 240 native gate/down pairs for MTP. All replay checks passed again. Exclude this run from timing comparisons.
