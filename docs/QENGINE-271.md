# QEngine 2.7.1 · one slot on an RTX 3090 without MTP

This report compares engine time on fixed histories. Changes in weight placement contribute to the overall gain. [The control with identical placement](#controlling-for-weight-placement) covers one window. For parallel requests, see the [separate OpenCode report](OPENCODE-MTP.md).

[Release v2.7.1](https://github.com/bpx03/QEngine/releases/tag/v2.7.1) is dated December 26, 2026, Git 6c62e6df7fdcff2eb86e2636c5f5825da7a6deab. The experiment updated the engine for Qwen4. At the time, the broker still used the w64-240-p17 image. The subsequent transition is described in the [OpenCode measurements](OPENCODE-MTP.md). The source copy for the experiment was extracted with git archive without switching the Home Lab working tree.

## Reproduction

For a local build, point `QENGINE_ROOT` at a Git checkout of QEngine and run [build271.sh](../engine/build271.sh) from the experiment directory with the reference argument for a clean build and without arguments for the accelerated build. The v2.7.1 tag is required in the QEngine repository. The setup used a Release build for sm_86, CUDA 13.3, one RTX 3090 with 24 GiB on PCIe 4.0 ×16, and a 300 W power limit. [qfn271.patch](../engine/patches/2.7.1/qfn271.patch) carries changes to 12 files in the qfn family. A diff after reapplying the patch to the clean tag verified that it matched the accelerated build's sources. See the [archived instructions](archive/QENGINE-240.md) for the older 2.4.0 experiments.

[replay271.sh](../replay/replay271.sh) uses the v2.7.1 server module for both variants. The example runs from the QEngine directory after both builds, with the private history files present in build. Each run uses one card through gpuq. To measure the full set, repeat with 251567 and 406122. When recording again, choose a new common SERIES for all runs to avoid mixing references. Wait for each stage to finish before starting the next.

```bash
for args in 'native 146633' 'fast 146633' 'native 146633 audit' 'fast 146633 audit'; do
    job=$(~/.local/bin/gpuq submit --class normal --cards 1 --project sm86_low_level --name replay271 --max 7m --hold 0 -- \
        "cd state/sm86_low_level && SERIES=repeat271 ./replay/replay271.sh $args" | awk 'NR==1 {print $1}')
    ~/.local/bin/gpuq wait "$job" --quiet || break
done
```

## Comparison conditions

The same Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 model, TP1, one slot, greedy, K=0, MTP and DFlash disabled, all experts retained. The archive is 6 GB and graphs are 96 MiB. [Three windows](../results/workloads/window-sources.jsonl) contain 32 turns each from one OpenCode history. Engine time runs from the start of a request until the slot is released. Loading, tokenization and tools are excluded. The series speed ratio is calculated from the sums of elapsed times. Each window was run once, without an estimate of variance. CPU compilation of the second library was finishing during the first baseline window.

The accelerated configuration corresponds to v65 from the earlier series. It includes v58 modes, split HC projections hd184, corrected H4 selection pf4096, index buffer reuse REUSE=7, processing in groups of 320 rows, 4 MiB transfers and archive page preparation. Parameters are preserved in the script and in the arm field of each measurement. Losing variants, manual cubin changes, the experimental paired KV format and unfinished MoE → HC prefetch are excluded. The percentages include the effect of VRAM placement.

SHA-256 of the measured libqflash_q35.so files

* native — f1f1aded7b1f02c59d99cb6e08ae472590e03abb8dd1574dee9ed45f4d910da4
* fast — 692f8b39f5540965cd16d5664022287ad20346132e122d06133c6d88284b36a2

The first port (befdc289b873) stopped at the first generation step with cudaErrorInvalidValue. The batched path lacked activation of the optimized step, part of attention and the Rsave_ check when MTP was disabled. Fix d7ddf80. The interrupted run was excluded.

## Difference from the previous baseline

Clean 2.4.0 and 2.7.1 matched on hashes of all 96 inputs and on 95 cache hit lengths. Only 38 of 96 responses matched in full. By window, the counts were 20, 12 and 6. The reason for differences between releases remains unknown. Version 2.4.0 produced 28,868 output tokens and 2.7.1 produced 30,885. Times of 347.685 and 363.986 s respectively therefore describe different amounts of work. The old references cannot be used to verify the new patch.

## Measurements without a profiler

| Input | Response tokens over 32 turns | native, s | fast, s | Speed increase | Groups in VRAM out of 40,960, native → fast |
|---:|---:|---:|---:|---:|---:|
| 144,999 | 9,353 | [89.703](../results/qengine271/271-native-145k.jsonl) | [65.959](../results/qengine271/271-fast-145k.jsonl) | +36.00% | 38,919 → 40,960 |
| 259,021 | 11,885 | [125.253](../results/qengine271/271-native-259k.jsonl) | [89.590](../results/qengine271/271-fast-259k.jsonl) | +39.81% | 35,117 → 40,041 |
| 410,477 | 9,647 | [149.030](../results/qengine271/271-native-410k.jsonl) | [100.648](../results/qengine271/271-fast-410k.jsonl) | +48.07% | 30,079 → 35,538 |
| 96 turns | 30,885 | 363.986 | 256.197 | +42.07% | |

The native jobs in window order were aa9eba4ab4f3, 68dd48943e09, 4a5d5e5d7d59. The fast jobs were 38d10daec580, 50cde5206b51, 3c360af796cf. Placement comes from the expert budget line of each job. On all turns, fast matched the v2.7.1 reference for input hashes, cache hit lengths and all output tokens. Total time to first token fell from 139.553 to 100.779 s. Generation of the remaining 30,789 tokens fell from 224.433 to 155.418 s, or 137.19 to 198.10 tokens/s. Total time saved was 107.788 s, −29.61%.

## Single-session regression check after the MTP changes

Build with `engine/build271.sh mtp`, then point the fast library directory in the replay script at `mtp271`. Keep K=0 and the original private native references. Each column below is one run per window, in seconds.

| Window | [Wide rows](../results/qengine271/mtp-rows-solo.csv) | [Same-day previous fast](../results/qengine271/mtp-control-259k.csv) | [Final guarded build](../results/qengine271/mtp-final-solo.csv) |
|---|---:|---:|---:|
| 145k | 66.771 | — | 66.748 |
| 259k | 91.061 | 90.670 | 89.789 |
| 410k | 101.309 | — | 99.997 |
| All | 259.141 | — | 256.534 |

Jobs in column order were 575001633430, e7a42ef455bc and 067d63f45e8e. The final library (`ee3a87898cc3`) matched all 30,885 output IDs and prompt and cache lengths over 96 turns. Elapsed time was 0.13% above the original fast result. Relative to the historical native run this is 29.52% less time or 41.89% higher throughput, including placement. Only the middle window had a same-day control. These checks do not resolve sub-percent differences. The full logit audit below covers the original fast library only.

## Full logit row verification

The comparison uses qe_debug_logits in a separate run after the standard recomputation of head candidates. At each step, native records a SHA-256 hash of a sequence of 248,320 FP32 values and fast checks it. Both builds also checked IDs against the same reference. All 30,885 rows matched, totaling 7,669,363,200 values. This verifies output on the selected inputs. The internal buffers of 2.7.1 were not all checked separately.

| Input | Reference | Check | Rows |
|---:|---|---|---:|
| 144,999 | [f21fbea35938](../results/qengine271/271-native-145kaudit.jsonl) | [4c8b789e5f41](../results/qengine271/271-fast-145kaudit.jsonl) | 9,353 |
| 259,021 | [0646e8ea7730](../results/qengine271/271-native-259kaudit.jsonl) | [141d5e3305cc](../results/qengine271/271-fast-259kaudit.jsonl) | 11,885 |
| 410,477 | [985309795499](../results/qengine271/271-native-410kaudit.jsonl) | [63706abf1e37](../results/qengine271/271-fast-410kaudit.jsonl) | 9,647 |

## Controlling for weight placement

At 410,477 input tokens, [d1d790ceea8d](../results/qengine271/271-stock-410k.jsonl) runs stock through the same accelerated library with the same memory configuration. All 9,647 IDs and cache hit lengths matched. With 35,538 groups in VRAM for both variants, switching stock → fast reduced time from 137.392 to 100.648 s, about +36.5% in speed. Switching native → stock reduced time from 149.030 to 137.392 s, about +8.5%. It includes rebuilding and placement. Native served 5,459 more groups from RAM. This breakdown covers one window. The percentages cannot be added or transferred to other windows.

## Separating the kernel changes

The [fixed-placement replay](../results/workloads/qwen4/upstream-fixed.csv) starts at 144,999 tokens. Each pass covers the first six recorded turns, 148,438 uncached input tokens and 1,572 generated tokens. A process on each RTX 3090 loaded the same lab library once and kept all 40,960 expert groups on the card. Both processes used the native shared INT8 n-gram table. For each GPU, [session_replay.py](../replay/session_replay.py) ran eight profiles in sequence, in reverse, then in a different order. Each profile used its own graph key. All 288 turns matched the original reference on input hashes, cache lengths and all 75,456 generated IDs, counted with repetitions. Logits were not read in these runs.

| GPU · link | Prefill tok/s | Decode tok/s | Six turns (s) |
|---|---:|---:|---:|
| 1 · PCIe 4.0 ×16 | 8,779 → 10,473 (+19.3%) | 153.3 → 208.3 (+35.9%) | 27.33 → 21.69 (−20.6%) |
| 0 · PCIe 3.0 ×4 | 8,317 → 9,865 (+18.6%) | 153.3 → 205.4 (+34.0%) | 28.07 → 22.73 (−19.0%) |

These are medians of three passes per profile, ordinary path → full lab profile in the **same library**. The two GPUs ran independent sessions. Prefill counts uncached input through first token. Decode counts the other 1,566 tokens. This short window spends more of its time in the initial prompt than the full 96-turn run. Compare within a GPU. The two cards and their PCIe links were not swapped.

| GPU 1 · decode experiment | Median tok/s | Min–max |
|---|---:|---:|
| Stock paths | 153.3 | 150.3–154.3 |
| Attention only, including split merge | 161.6 | 159.4–161.7 |
| HC down, normalization, warp up and packed input | 164.6 | 164.5–164.9 |
| Previous row plus split projections, stream overlap and fused attention merge | 176.1 | 175.7–176.3 |
| Plus attention tiles, GDN recurrence, index and A/B projection changes | 187.8 | 187.5–188.0 |
| Plus index selection, packed GDN output and H4 candidate screening | 199.2 | 197.5–199.2 |
| Plus router and expert projections (full decode set) | 208.5 | 208.4–209.0 |
| Full decode and prefill | 208.3 | 206.7–208.4 |

The attention-only row is an independent comparison. The cumulative sequence starts again from stock with HC. Differences between adjacent rows depend on what was already running. A small standalone kernel change cannot claim the full gain. On GPU 0, paired-row attention with asynchronous FP8 staging (`patt59`) alone reached 9,036 prefill tok/s (+8.6%). The complete prefill set reached 9,833 (+18.2%). The smaller [raw staging proposal](../engine/patches/2.7.1/upstream/prefill.patch) changes only part of that kernel.

To repeat the profile sweep with access to the private history, use the environment of [replay271.sh](../replay/replay271.sh) in fast mode, the same 2.7.1 gold file, and `--turns 6 --check "$gold" --arms` followed by the ordered `arm` column for one GPU in the CSV. Job `7e59b332b6f0` used the rebuilt lab library with SHA-256 prefix `66fb84cb`. The 96-turn result above comes from a different build. The public fixture below can be used without access to this session.

### Initial screening

The [first screen](../results/workloads/qwen4/upstream-attribution.csv) used the first four recorded turns at 145k. Each arm checked the prompt, prefix length and all 853 generated IDs against the original 2.7.1 reference. All 40,960 expert groups fit in VRAM on GPU 1. The rebuilt lab library (`66fb84cb`, SHA-256 prefix) ran each group of profiles in one process with separate graph keys. Here `stock` selects the ordinary path inside this library. The historical release comparison above uses a separate, pristine engine.

The first group ran stock, the decode changes, the prefill changes, both groups, then stock again. Decode reached 208.5 tok/s with the decode changes and 208.9 with both. Stock varied from 140.9 to 154.1 tok/s. Concurrent model loads on GPU 0 disturbed the measurements. All 31 observations are retained, including slow controls. Use this screen to identify combinations worth repeating.

GPU 0 ran [unmodified 2.7.1 and isolated builds](../results/workloads/qwen4/upstream-screen.csv) on the public 766- and 10,238-token inputs. Each build ran both `step_batch([slot])` and `step` at K=0. The n-gram table was shared using QEngine's replica API. All 68 cases across 17 loads matched the stock output IDs, cache lengths and step sizes. These are single-pass checks. See the [upstream comparisons](../engine/patches/2.7.1/upstream/README.md) for repeated trials of selected changes.

The [one-row MoE probe](../bench/qwen4_narrow_bench.cu) checked activations and outputs across four synthetic layers. Apply [narrow](../engine/patches/2.7.1/narrow.patch) and [smallgu](../engine/patches/2.7.1/smallgu.patch) to separate copies of 2.7.1 called `narrow` and `smallgu`. Compile with the same flags as the [attention probes](../engine/patches/2.7.1/upstream/README.md#attention-probes) against stock, adding the parent of both trees to the include path. All bytes matched. CUDA event times per gate/up and down pair were 28.160 µs for stock, 26.904 µs for narrow down and 32.256 µs for split gate/up. [Nsight Compute](../results/ncu/qwen4-narrow.csv) showed why the gate/up split lost time on one stream. The routed launch took 15.33 µs and the separate shared launch added 6.11 µs, against 18.85 µs together in stock. Keep that split out of the serial path.

### Upstream port controls

For the public fixture, run `replay/upstream.py run --one-slot --audit-logits` with a new output path and the four cases `batch-1-0 batchlong-1-0 solo-1-0 long-1-0`. Each process checks 1,536 complete FP32 vocabulary rows. [Cumulative](../results/workloads/qwen4/upstream-long-logits.csv) and [isolated](../results/workloads/qwen4/upstream-small-logits.csv) switches matched independent stock references on all 24,576 rows across 64 repeated cases. The cumulative order in `df5f3d2` was joined HC, packed projections and QSA together, followed by GDN recurrence, output packing, index selection, router, down, then retained prefill attention. The isolated series includes the smaller `3045b0d` combination. These audits copy logits back to the host, so exclude their times from the speed tables.

[Nsight Systems](../results/nsys/qwen4-upstream-solo.csv) counted graph nodes inside 32-token requests. The attention-only candidate replaced 930 launches plus their merges. The raw FP8 prefill candidate replaced 160 launches on the long prompt. The grouped candidate replaced 1,240 gate/up and 1,240 down launches. In [separate probes](../results/nsys/qwen4-upstream-alternatives.csv), the batch API at K=0 issued 2,418 joined HC and 2,666 packed projection launches over 31 decode steps. The ordinary single-slot API did not issue either. The retained attention probe issued 160 launches. All compared outputs matched. These counts describe which paths ran, independently of the timings.

With access to the original history, append `--verify-vocab --vocab-digest "$prefix"` to a native `session_replay.py --check "$gold"` run to verify existing per-turn digests without recording new ones. Keep both the token files and digests private.

### What the early ports missed

Two intermediate builds ran the first 32 turns with three rotations of stock, disabled and enabled. The [small controls](../results/workloads/qwen4/upstream-small-145k.csv) on GPU 0 kept all expert groups on device. Median decode moved from 150.7 to 160.1 tok/s. The [broader decoder and paired attention](../results/workloads/qwen4/upstream-long-145k.csv) on GPU 1 kept 39,452 groups on device. Median decode moved from 151.0 to 180.3 tok/s. Each set verified 84,177 IDs including repeats. Both GPUs slowed during the last rotation while CPU builds were active. These are screening measurements. Compare within a device only.

[Single-row arithmetic](../results/workloads/qwen4/upstream-decode-logits.csv) at `211458c` and [prefill with reduced scratch](../results/workloads/qwen4/upstream-prompt-logits.csv) at `f1ae6b1` each matched 1,536 public vocabulary rows per flag setting. The [decoder](../results/workloads/qwen4/upstream-pilot-bits-l.csv) and [prompt path](../results/workloads/qwen4/upstream-pilot-bits-r.csv) also matched the first 1,572 reference rows of the 145k window. The CPU hashes one complete FP32 vocabulary per token during these audits. Ignore their timing fields.

[Nsight Systems](../results/nsys/qwen4-upstream-port.csv) traced the initial 144,999-token request and 112 decode steps on GPU 1 using CUDA Graph node tracing. The comparison uses the clean release, the first integration `519dcaf` and the lab library with SHA-256 prefix `66fb84cb`. [trace_cost.py](../tools/profile/trace_cost.py) assigns overlapping kernel time in start order for coverage and excludes it for exclusive time. The port spent 542 µs per step in its single-block selector. Native segmented selection covered 396 µs and the lab admission grid plus selection covered 123 µs. During prefill the port launched 5,590 selectors for 807 ms of coverage. The lab profile launched 4,890 for 351 ms. This difference includes the chunk sizes. The router was also exposed for 469 µs per step in the early port and only 46 µs in the lab profile. These observations motivated restoring selection across a grid, crossing 512-row chunk boundaries and overlapping shared expert work with routing.

The candidate H4 shortcut differed from native selection on positive NaN inputs in cases 11 and 13 of a 49-case probe, repeated three times. A separate vectorized HC candidate changed vocabulary row 1 on an uncached 144,999-token request. Neither is used for the proposed changes.

The first integration ran six turns on [GPU 0](../results/workloads/qwen4/upstream-pilot-time-l.csv) and [GPU 1](../results/workloads/qwen4/upstream-pilot-time-r.csv) with stock loads at both ends. The compute-only control allowed MTP weights but requested no drafts. Under CPU load, GPU 1 decode fell from 147 to 136 tok/s with the early prefill patch despite all expert groups fitting. The first integration reached 166 tok/s. These one-pass measurements prompted a closer look at selection.

The [selector probe](../bench/qwen4_index_bench.cu) checks 230 cases against native counts and ordered IDs. Inputs include overflow, ties, signed zero, NaNs, reused counters, two-row native dispatch and in-place output. The five-case subset passed Compute Sanitizer memcheck, synccheck and racecheck. At position 410,000, [CUDA events](../results/microbench/qwen4-index.csv) measured 104.46 → 22.90 µs for one row (segmented → grid) and 1,263.62 → 372.22 µs for 320 rows (stock → sample). [Nsight Compute](../results/ncu/qwen4-upstream-index.csv) measured 656.3 → 133.5 MB of DRAM reads per 320-row launch across three captures (median). Sampling proposes a cutoff. The kernel counts all eligible entries, refines the exact threshold and rescans the full row if the candidate count falls outside 512–3,584.

The [router probe](../bench/qwen4_route_bench.cu) compared native splits, a per-tile merge and the merge with packed HC input. All seven cases matched on logits, expert order and weights, shared weights, job records, counters and statistics. The cases include ties, zero inputs and sparse group maps. Memcheck, synccheck and racecheck passed. [Nsight Compute](../results/ncu/qwen4-upstream-router.csv) measured 20 → 17 blocks and 9.06 → 8.48 µs for the native and packed variants (three captures, median). The [warm-cache event times](../results/microbench/qwen4-router.csv) cover 500 launches each. End-to-end gains can also include the overlap with the shared expert.

The [410k stage comparison](../results/workloads/qwen4/upstream-stage-410k-gpu1.csv) ran the first three turns on GPU 1. The early prompt build kept 35,507 groups in VRAM, up from 30,564. Changing `FLASH_PF_STAGE_MB` from 512 to 4 changed neither budget. All 7,744 output IDs including repeats matched. Each arm ran once under CPU load, so these timings do not establish a preferred transfer size. The proposals retain the native setting.

### Routing and shared expert overlap

The second integration `f6a80f7` passed the [K=2 CLI check](../results/workloads/qwen4/upstream-routing-cli.csv) across nine loads and the [scalar K=0 check](../results/workloads/qwen4/upstream-scalar-cli.csv) across seven. The 766-token input emitted 601 IDs for a request of 600, ending on a multi-token step. The 10,238-token input emitted 128 IDs. Within each comparison every generated line matched the clean build.

The [64-turn pilot](../results/workloads/qwen4/upstream-64-pilot.csv) compares that integration with the lab rebuild, stock and all switches off. GPU 1 decode at 145k and 259k reached 185 and 182 tok/s against 207 and 201 in the lab rebuild. Both cards passed all token and prefix checks for those windows. On the separate 410k attempt the two replicas competed for host memory. GPU 0 evicted an archived conversation at 7.7 GB available, below QEngine's 8 GB margin, and the cached length diverged on the third request. That pair is excluded.

In the [112-step trace](../results/nsys/qwen4-upstream-port.csv), `f6a80f7` spent 520 µs per decode step in the router without another kernel running, and 141 µs in the shared expert projection without overlap. For the lab build these figures were 46 µs and 1 µs. Both builds put the projection on a second stream with a common input event. The port submitted the projection before the router. The lab submitted it second.

Changing only that submission order in `8eb5913` brought the two exclusive times to 147.4 and 0.2 µs. Their combined contribution to covered GPU time per step fell from 724.9 to 381.9 µs. A [two-stream CUDA Graph](../results/microbench/qwen4-route-graph.csv) isolates the change with the same kernels and warm inputs. Starting the shared projection first took 10.33 µs per pair. Submitting the router first took 7.33 µs. Each sample averaged 80 replays of 40 pairs and the order reversed for the second round. The graph checks both outputs against a serial launch. The trace and microbenchmark are separate from the replay speed measurements.

For a single row, an election that removes equal maxima together can verify uniqueness with one count after its last round. If any of the eight winning values tied, more than eight original values reach the last distinct threshold. That case and a zero threshold take the native index-ordered path. Using one acquire-release counter operation per tile, specializing the row count and moving this check to the end took the packed router from 8.45 to 7.33 µs in [Nsight Compute](../results/ncu/qwen4-upstream-overlap.csv). These are three-capture medians. A separate one-warp job builder reached 6.40 µs in the same probe.

The expanded [router probe](../bench/qwen4_route_bench.cu) checks 11 inputs with resident, mixed and fully indirect group tables. It includes non-finite scales, ties, missing groups and tagged pointers. The two new variants matched the original split router in all 33 cases, including the cold counters and touched entries. These tests use device pointers in the lookup table. The model tests include host-backed groups. Compute Sanitizer memcheck, racecheck and synccheck reported no errors.

Two early DeltaNet layers have no pending HC output. [Checking both states](../results/microbench/qwen4-hc-packed.csv) across 48 synthetic layers found no differing output bytes. In the full model, `a418003` increased packed projection launches from 9,632 to 10,080 over 112 steps and reduced W8 launches from 1,568 to 1,344. The dynamic null check also increased HC down coverage from 380 to 520 µs per step. Both candidates matched the [first six turns](../results/workloads/qwen4/upstream-route-logits.csv) on all 1,572 output IDs and complete FP32 vocabulary rows.

Selecting the injection variant at launch in `c36d663` left the 7,936-byte device code for the common pending case identical to the order-only build. The new variant reads the residual directly. HC down coverage fell to 392 µs per step, retaining the 10,080 packed projection launches. The two variants both use [64 registers per thread](../results/ncu/qwen4-upstream-hc-static.csv). In the 48-layer probe both passed the byte check, memcheck, synccheck and racecheck. We kept the existing job builder. Its one-warp alternative saved less than a microsecond per layer in isolation and added another path for missing groups.

In [three six-turn rotations](../results/workloads/qwen4/upstream-order.csv) with all 40,960 expert groups resident, changing submission order alone (`abc` → `ord` in order6) lifted median decode from 187.00 to 200.12 tok/s on GPU 1 and 186.14 to 198.85 on GPU 0. Adding the revised router and the dynamic injection check (`xt`) reached 197.97 and 196.97. The next paired trial (sp6, GPU 1) compared order alone with the router and compile-time injection variants (`st`). Decode moved from 200.62 to 203.71 tok/s. These controls cover six requests at 145k. They do not establish full-session gains.

### Archive page faults

In the [lab control](../results/workloads/qwen4/upstream-archive.csv) the only change was `FLASH_SM86_TOUCH=0` → `6`. The first follow-up had 279 new tokens after a 144,999-token hit. On GPU 1 its median time to first token was 933 → 357 ms in three rotations. Six requests together took 21.86 → 21.28 s. Decode stayed within 0.1%.

The last B commit reuses the n-gram pool to touch large writable destinations on Linux before a full copy into pageable RAM. Pinned buffers and reads are unchanged. With `FLASH_ARCHIVE_CHECK=1 FLASH_ARCHIVE_PINNED=0`, four loads checked 6,288 complete logit rows in total without an archive diagnostic or prefix mismatch. These are correctness runs. The [ordinary B comparison](../results/workloads/qwen4/upstream-order.csv) (sp6, GPU 0, `basep` → `bp`) reduced median first archive sync from 919 to 681 ms and the second request's time to first token from 1,036 to 799 ms. Six-turn engine time moved from 26.02 to 25.47 s. This path uses the C API and its cost depends on available host memory and CPU load.

The [410k trial](../results/workloads/qwen4/upstream-archive410.csv) ran three rotations on each GPU with one process per card, a shared INT8 n-gram table and a 6 GB archive per process. Setting `FLASH_PREFIX_GB=0` disabled the separate system-prefix reserve, preserving ordinary conversation reuse without the memory pressure that broke the pilot. Each of the twelve loads matched its 2,428 output IDs and six cache-hit lengths. The second request had 866 new tokens. Values are medians before and after the Linux change alone.

| RTX 3090 | First archive sync (ms) | Second TTFT (ms) | Six-turn prefill (tok/s) | Decode (tok/s) | Engine time (s) |
|---|---:|---:|---:|---:|---:|
| GPU 0 · PCIe 3.0 ×4 | 2,270 → 1,858 | 2,706 → 2,305 | 8,562 → 8,637 | 140.68 → 140.78 | 65.54 → 65.13 |
| GPU 1 · PCIe 4.0 ×16 | 2,195 → 732 | 2,379 → 914 | 9,251 → 9,564 | 148.78 → 148.77 | 61.05 → 59.55 |

Faster first admission after reuse matters most on GPU 1. Group placement and the state of the background pinning pool also varied between cards, so the difference cannot be assigned to PCIe alone.

### Hardware coverage

All three [opt-in proposals](../engine/patches/2.7.1/upstream/README.md) check the device's CUDA compute capability at load. [SM86](https://developer.nvidia.com/cuda-gpus) includes several Ampere GPUs. We measured output and throughput only on two GeForce RTX 3090 cards, each with 24 GiB. A different SM count, cache size, memory bandwidth or expert residency can change the result. Check stock, flag off and flag on using the same checkpoint and request shapes before drawing conclusions on another model of GPU.

The unmodified engine already reads the [GPU name and SM count](https://github.com/bpx03/QEngine/blob/6c62e6df/src/models/qfn/load_probe.cu#L63-L77) and [compares the cards](https://github.com/bpx03/QEngine/blob/6c62e6df/src/models/qfn/exchange_pp.cpp#L1511-L1527) during calibration for parallel execution. The three proposals use compute capability plus model and runtime checks. Enabling one does not auto-tune it for every SM86 card.
