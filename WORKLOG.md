# Work log

## Resume here

- **Phase** — NemoChonk Nano 95B MXFP4, QEngine 2.7.1 on two RTX 3090s, main. Seek faster inference with identical results.
- **Current action** — GPU jobs forced 7f7360552f18. CPU none.
- **Next action** — Recheck connectivity and 7f7360552f18. Inspect power and previous boot first. After recovery build m5-host-relay.patch and the --tf/trace drivers CPU-only. No GPU allocation until safe.
- **Local evidence** — 6428fd8 contains verified sampled rates. Local event model 279/279 including both negative controls. Server offline during 7f7360552f18. Retrieve runs/forced.power.csv and check the previous boot before any further GPU work.
- **Recovery** — Home Lab /home/aleksei/Projects/homelab/ai/qengine/state/sm86_low_level. Check gpuq and build/ before any retry. Keep the 2.7.0 reference in ../m5-asym intact. No broker change.

## Workstreams

**One upstream discussion, three proposed changes.** A and B target the main 96-turn speedup. Smaller isolates are controls. Sol 6.2 and Terra 6.1 each approved the final code, titles, descriptions and evidence before submission. Target [QEngine 6c62e6df](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab). The [96-turn result](docs/QENGINE-271.md#single-session-regression-check-after-the-mtp-changes) belongs to the lab build. It includes more resident experts. Do not attribute it to any one row.

| Deliverable | Code | Evidence |
|---|---|---|
| [Issue #226](https://github.com/bpx03/QEngine/issues/226) | Published after title, content, rules and duplicate review | Title covers prefill and decode. RTX 3090-only testing disclosed. All three reviewed heads pushed to [liqlos/QEngine](https://github.com/liqlos/QEngine/branches). [Public measurements and reproduction kit](https://github.com/liqlos/QEngine/tree/bench/qwen4-sm86-271). |
| [#229 · Single-row decode](https://github.com/bpx03/QEngine/pull/229) | `perf/qwen4-sm86-step` f789713 + a9cbf3c. One guarded switch for HC, INT8 projections, GDN, QSA and experts | Single-slot decode +24.1% at 766 tokens. All 96 FP32 turns, CPU, CLI and dispatch passed. [First 32 turns by commit](results/workloads/qwen4/upstream-145k-gpu0.csv) included. |
| [#230 · Context and prefill](https://github.com/bpx03/QEngine/pull/230) | `perf/qwen4-sm86-context` 99a9598 + 162a535 + 4979e81. Last commit covers Linux archive page faults | Single-slot prefill +13.4% at 10,238 tokens. CPU, CLI, 96 turns of FP32 rows, archive and selector passed. [First 32 turns by commit](results/workloads/qwen4/upstream-145k-gpu0.csv) included. |
| [#231 · Grouped MoE at 9–16 rows](https://github.com/bpx03/QEngine/pull/231) | `perf/qwen4-sm86-grouped` 2e59141. Same code as cefd11d with the hardware note | 8×K1 decode +6.9%, long and cached +6.2%. CPU, CLI, PP/TP guards, NCU and sanitizer checks passed. |

### Isolation inventory

Each name is a local QEngine branch under `perf/q35-` in `build/upstream/`. Tests on the clean 2.7.1 base precede any grouping. A CLI match can cover an inactive path. A positive result needs stock/off/on on the **same** GPU, stable head, placement and accepted outputs. Keep timings separate from NCU and Nsight Systems. Measure single-session and aggregate rates in tok/s. Use the current upstream CPU lane and PP exclusions. A has two commits, B three and C one.

| Topic | Branch and commit | Purpose | Last verified step |
|---|---|---|---|
| A | narrow c71fb84 | 1–8 row KF down | Public K=0 IDs match. 28.16 → 26.90 µs synthetic pair only |
| A | smallgu 0108680 | 1–8 row KF gate/up | Reject on serial path. Separate shared-expert launch loses time |
| A | router c76bfeb | Merge narrow router splits | Four public cases matched. Router probe passed, including ties |
| A | solo-gdn 66cfc6f | Fused convolution and recurrence for independent rows | Built. Six replay turns passed |
| A | w8 6344dcc | GDN input W8 projection | K=0 public IDs matched. Confirm active path before inferring speed |
| A | hc-joined 32e8b29 | Joined down, norm and warp up | CP guard rebuilt. Check launch counts, exact logits and speed |
| A | hc-proj 969c310 | Feed packed HC outputs directly into split projections | Built. Hold joined control fixed and preserve QSA and GDN ordering |
| A | hc-solo 2c245fa | Single-row grouped HC down | Public smoke match on all four cases |
| A | out daf116d | GDN output pack and projection | Public smoke match on all four cases |
| A | head 3d41aa5 | H4 screening before BF16 rescore | Reject. Selector disagreed with stock for NaNs in cases 11 and 13. Disabled in portable tests |
| A | attention a06dcb4 | Single-row QSA work sharing | Built, CLI and K=0 logit checks |
| A | projection 119bb64 | Pack QKV input once | Built, CLI and K=0 logit checks |
| A | hc aca696a | Overlap HC and norm | Built, CLI and K=0 logit checks |
| A | index 67a1fd7 | Long-context exact index selection | Build and CLI match. Check active long rows |
| A control | gdn d40a7e1 | Dependent row recurrence | Built, CLI match. Different path from solo |
| A control | pipe ab6a3ac | Multiline QSA staging | Built. Requires 2–16 rows |
| A control | side 0acede4 | Batched QSA projection overlap | Built |
| B | retain 2bccb89 | Exact historical two-stage attention variant | Retained K/V NCU and CUDA events verified |
| B | prefill 778eda6 | FP8 K/V in shared memory | Fixed ordering. Build alias raw passed short and long K=0 logits |
| B | rows 61f3206 | W8 prefill tiles | Built and CLI match |
| B | hcu 9021a82 | HC up split | Built |
| B | pdn 62db776 | KF prefill down layout | Built |
| B | pgu a4f790f | KF gate/up with activation quantization | Built |
| B | scatter 82b6958 | Split job construction and scatter | Built |
| B | sum cdb8585 | Slot sum in routing order | Built independently from scatter |
| B | pidx e655b74 | Stream prefill query fragments | Built |
| Control | placement 32a1bce | Index workspace and expert residency | Built. Report separately from compute gains |
| C | gate c339bbe | Two gate/up tiles | Reviewed. 8×K1 +5.7% aggregate decode |
| C | down 9d23502 | Compact unused down columns | Reviewed. 8×K1 +2.1% alone. Concentrated routes can lose |
| C combined | down-after-gate e3a4ad0 | Both changes, shared device check | CLI, CPU and builds passed. Seven-arm series passed. Final CP guard validated in #231 |

### Separate research

[NemoChonk](README.md#nemochonk-placement-and-arithmetic-controls) on QEngine 2.7.1. Isolate the old 2432/1664 arithmetic control from the exact 2048/2048 paths. Require matching forced logits on active widths, sampled IDs and repeated unprofiled rates.

Only chip-specific CUDA and SASS on GA102. Check [reference code and probes](docs/METHOD.md#inference-references-for-qengine-271) against actual compiler output. Glimmer INT4 evaluated as independent single-card runs on both RTX 3090s. The L2 hint was rejected. [Native history traces](README.md#glimmer-on-coding-histories) now separate cold admission and resident prefixes. Rejected alternative global attention loaders and instruction schedules. Preserve the measured 33–64 row dispatch as a lab experiment. No new profile for the broker.

## Journal

### 2026-12-29 04:07 UTC — Candidate checkpoint before waiting for the host

Two source reviews covered the routed union, per-CTA writes, VMM peer visibility, rank ordering and arena dependencies. Corrected the placement of a kernel comment. engine/patches/2.7.1/m5-host-relay.patch applies independently to 6c62e6d with m5-tf-rows.patch. No experimental device run yet. Broker timed out, Tailscale peer offline since about 04:01 UTC.

### 2026-12-29 04:06 UTC — Speed controls archived

Recomputed 131.457 and 228.855 tok/s from the 37,974.40 and 21,812.96 ms totals. Added results/workloads/nemochonk-split-271.csv from the report captured before the outage. Recheck against raw runs after recovery. Upstream released [2.7.2](https://github.com/bpx03/QEngine/releases/tag/v2.7.2) while testing. Its two-card policies move KV to RAM and promote experts ([#216](https://github.com/bpx03/QEngine/pull/216)). Keep the requested 2.7.1 base and split KV for this experiment.

### 2026-12-29 04:04 UTC — Event model and timing checkpoint

Independent rerun in build/upstream/m5-dual-events.log passed 279/279, including 266 ordered calls in 40 functions and the 0/124/84 dependency controls. Exact candidate diff prepared in build/upstream/m5-exact.patch. SSH is still unreachable. Keep the power policy intact.

### 2026-12-29 04:03 UTC — Isolated patch composed

Verified the exact candidate and TF harness apply together against the clean 2.7.1 tree with whitespace checks. Rechecking the complete two-rank event model locally, session listed in Resume here. The Home Lab peer is still offline.

### 2026-12-29 04:02 UTC — Second connection loss during forced replay

The reference forced-c produced four 128 MiB files. The first NARR of forced-asym completed by 04:01:13 UTC, then the broker and SSH timed out and Tailscale marked the peer offline again. No concurrent compilation this time. Within stock-c, repeats of NARR and CODE can diverge (zero-based indices 30 and 41). Confirm stock repeatability on fixed histories; do not infer bit equality from sampled speed.

### 2026-12-29 03:59 UTC — asym-c fc76b46f0066 succeeded

Ported control: 228.855 vs 131.457 tok/s (+74.09%) for the same 4992-token mix. ×16/×4 RAM split 233/61 instead of 174/152 per layer. Zero of twelve full replies matched (737/5151 IDs including warm-up and arithmetic, first divergences at offsets 11–137). The unequal generated workload is diagnostic only. The forced arm is running; compare stock self-repeatability too.

### 2026-12-29 03:59 UTC — forced submitted as 7f7360552f18

Read back the four forced cases on stock and the arithmetic control, then the exact same histories on the stock CUDA object through verification widths 2–8. No simultaneous builds. Power log in runs/forced.power.csv. Exclusive broker allocation with no profile change.

### 2026-12-29 03:58 UTC — isolated-stock ee78c639d90a succeeded

All 12 jobs and 5149 generated IDs saved. Historical subset 4992 tokens / 37.9744 s = 131.457 tok/s, ×16/×4 cold counts 174/152. Sampled power at 200 ms peaked at 354 W combined, 49/55 °C, 1590 MHz. This does not exclude millisecond spikes or establish the previous crash cause. See runs/stock-c.*.

### 2026-12-29 03:58 UTC — asym-c submitted as fc76b46f0066

Measure 2432/1664 in isolation after a successful stock-c run. Keep historical sampling and the same x16,x4 order. Compare all 12 answers. Power log in runs/asym-c.power.csv. Exclusive broker allocation with no profile change.

### 2026-12-29 03:56 UTC — Stock-only retry ee78c639d90a

Home Lab runs/stock-c.{power.csv,log,out,stats}. No change to the cards or broker. Both previous shell jobs lost their remote processes at reboot.

### 2026-12-29 03:56 UTC — Host reboot verified, prior executions terminated

Previous boot ended at 03:53:42 UTC. No contemporaneous kernel OOM, Xid, thermal fault or orderly shutdown recorded. Cause unknown. Broker classified stock 918b854a2d2c failed, split a7346de3344b cancelled by dependency. Zero-length results for stock-a excluded. Home Lab CPU shells 74062 and 81839 interrupted, neither binary exists. Stock and old split intact, gpu-power check passes at broker defaults with clock cap intact. Run a single fresh stock job with per-card power sampling and no concurrent builds, keep the interrupted tags untouched.

### 2026-12-29 03:55 UTC — Two-GPU event replay repaired

The dual worktree's tests/mistral5_events_test.py now models both relay dependencies. 279/279 passed locally. The new 8192/604/604 control reports no conflicts. Removing the producer and consumer waits exposes 124 and 84 unordered pairs respectively. The test models a shared arena, not arithmetic. Both public diagnostic patches apply cleanly and the shell and report syntax checks passed. Tailscale last marked the peer offline.

### 2026-12-29 03:55 UTC — Control host connectivity lost

The last confirmed stock sample was running serial decode at 03:53 UTC on both 300 W cards. Startup reported 176/153 cold partitions and 26.2/2.9 GB/s. At 03:54 UTC both MCP and SSH timed out and the Tailscale peer did not reply. No experimental kernels had run. Check sessions, jobs and build/m5-271/runs for partial outputs after reconnect. No reboot or power changes requested.

### 2026-12-29 03:53 UTC — Prefill event replay identified a new transition

Home Lab dual-events.log passed 275/276 checks. The source-order check first differs at s2 call 16, the added wait before importing rank 0 outputs. Account for both producer and consumer dependencies in the hand-maintained replay before accepting the prefill path. Stock startup confirms x16,x4, host decode exchanges and P2P prompt copies.

### 2026-12-29 03:52 UTC — Two-card allocation started

Stock 918b854a2d2c began at 03:52:25 UTC with physical 04:00 x4 and 07:00 x16 at 300 W each. CLI orders x16 first. The independent High Steel job finished. No broker profile was changed.

### 2026-12-29 03:52 UTC — Arithmetic and width controls queued as a7346de3344b

After stock, run the old 2432 split on the mixed CLI plus forced-asym. Run rows-stock --tf --rows 2,3,4,5,6,7,8 against stock device code. Raw results stay in build/m5-271/runs. This control is not suitable for deployment.

### 2026-12-29 03:52 UTC — Arithmetic control compiled

Two GPU builds queued for CPU-only compilation (relay.log and dual.log, dual includes PROF=1). Stock and 2432 binaries and libraries verified. The asym shell exited 1 after finishing the build and tests because its final multi-file tail -3 is unsupported here. Rechecked artifacts and both logs with tail -n. Stock-tf linked. Test the prefill event schedule on the new source as well (dual-events.log).

### 2026-12-29 03:51 UTC — Stock ready and prefill treatment isolated

Stock m5_run, library and profiler are built, and the extra --tf driver links against the stock CUDA object. The separate M5_PF_RELAY treatment runs the unchanged two INT8 products on rank 0 for whole rank-1 cold slices after rank 0 has summed its own outputs. A rank-1 pull matches the two atomic plans by token and original expert slot. Synchronize before either rank reuses scratch. Compare independently against 6c62e6d.

### 2026-12-29 03:46 UTC — Multi-row correctness path

m5-tf-rows.patch reuses the CLI --rows list in teacher forcing. One real token followed by provisional rows, commit the given history, inspect logits of every row. Same histories and scaling as the reference. Validate the updated host driver against the stock single-row result. The offline report was checked on historical outputs and detects 497/512 matching top-1 positions for 2432.

### 2026-12-29 03:45 UTC — Relay compilation running

Fixed a shell template interpolation before starting Home Lab build/m5-271/relay-src and relay.log on 6c62e6d. Check the existing shell and log before relaunching. CPU sessions in Resume here.

### 2026-12-29 03:45 UTC — First relay source ready

The private 2.7.1 prototype in build/upstream/m5-relay leaves 2048 + 2048 unchanged, handles the host tail of rank 1 in ExS and ColL on rank 0, and sends full-precision per-slot partials before LatAr. Gated by M5_COLD_RELAY and both peer access and the active rows path, excluding drafter passes. Stock --tf uses only one row, so it cannot validate this change alone. Build independently, no deployments.

### 2026-12-29 03:42 UTC — Exact decode design

The four- and eight-wide Col reductions differ at a 384-row boundary. Instead, map the slow rank's whole host-resident slices read-only in the fast rank's workload, using the existing VMM peer permission, run them with the same ExS and ColL math, and return 768 FP32 values before the ten-way ordered sum. Keep the original rank and slot. Limit first prototype to the multi-row verification path. Separate report and coverage audits in progress. Queue still waiting on both cards.

### 2026-12-29 03:39 UTC — Stock job 918b854a2d2c submitted

Both cards requested with exclusive allocation. Unprofiled stock-a, forced-a, forced-b and stock-b in build/m5-271/runs. Check the queue and binary before retry. No conclusion drawn until the results have been compared.

### 2026-12-29 03:38 UTC — Host tests and harness

Asymmetric cold unit 19/19 passed, two-card prefill event checks reported no unordered pairs. Checked hardware link widths and the native checkpoint (params.json). Both cards have other active allocations. Do not modify other jobs. Hard stop and recovery through gpuq, keep raw data under runs/.

### 2026-12-29 03:37 UTC — Arithmetic control port

The 844c070..b0a1038 CUDA and host-test diff applies cleanly to 6c62e6d. Kept the control separate in engine/patches/2.7.1/m5-asym.patch. Do not use as an exact optimization. Use the same 2432 compile definition on host and device.

### 2026-12-29 03:36 UTC — CPU build launched

Home Lab stock.log and stock/ in build/m5-271. The shell session is listed above. Prior fixtures are linked read-only by convention, with new outputs per tag.

### 2026-12-29 03:36 UTC — Reference and device checks

Verified 2.7.1 at 6c62e6d on both hosts, the previous fixtures and 2.7.0 source in ../m5-asym. One GPU busy with High Steel. Build stock and PROF=1 under Home Lab build/m5-271, see stock.log and stock/. Recheck binaries and log before retry. Use the original CLI mix with x16 first. Preserve both rank reductions and top-10 order on the exact path.

### 2026-12-29 03:32 UTC — Owner switched to the two-GPU NemoChonk experiment. Start with 2.7.1 source, its model instructions, the 2.7.0 m5-asym branch and existing Nsight traces. Compare reconstructed stock and asymmetric cases, then keep the original per-expert sums, routing and accepted tokens for any eligible solution. Use GPU queue only. No change to the active broker.

### 2026-12-29 03:23 UTC — 5af466df621b finished on GPU 0 in 66 s, exit 0. build/gm-guard-bits-0.log and build/gm-guard-replay-0.log confirm 34 logit cases (97,993,280 FP32 comparisons), the 16-row overflow check and exact 2,048 output IDs at 8×8192, with 64,512 positions reused. See results/workloads/glimmer-checks.csv. No pending jobs for this study, no GPU holds, no service changes. Keep the +0.86% candidate as a lab reference.

### 2026-12-29 03:13 UTC — Independent source review found no concrete defect in the guarded dispatch, short tile addressing, padding, alignment or round dimensions. The extended --bits list covers both ends of the new ranges, including 33, 48, 49, 63 and 64. The check samples row counts and the warm replay compares token IDs. It is not exhaustive per-layer verification. No additional sweep.

### 2026-12-29 03:12 UTC — Pushed fa46e5d and verified remote HEAD. The guarded patch and measurement tables are available. Waiting only for the separate guard binary checks and independent code review. No new timing runs requested.

### 2026-12-29 03:12 UTC — The cached and guarded patches apply together to 6c62e6df with strict whitespace checks. Verified all 31 local Glimmer links and the sanitized workload, profile and counter tables. GPU 0 and 1 remain allocated to High Steel. Neither allocation has room to share a full-model check at the measured peak of 18,590–18,694 MiB plus the Home Lab margin. No change to either allocation. Independent review of the 33–64 row guard pending.

### 2026-12-29 03:10 UTC — cuobjdump shell 27558 verified all 12 SM86 k_chunk and k_round instruction streams against the measured build. All eight original instances also match clean QEngine. New instances have 3,272 and 3,352 instructions for short chunk and 1,960 and 2,008 for round. This check covers compiled device instructions, not the host chooser or execution. GPU output validation remains queued.

### 2026-12-29 03:10 UTC — Running the offline SM86 instruction comparison in shell 27558.

### 2026-12-29 03:10 UTC — 5af466df621b queued behind two High Steel jobs. The physical guard and disabled switches were checked at source dispatch. Compare the actual sm_86 instructions of the six k_chunk and six k_round instantiations to ensure the minimal lab patch represents the measured kernels. Inspect build/gm-guard-{step_round,engine}.log for names if needed.

### 2026-12-29 03:09 UTC — Check 35 reference arms and a warm-prefix generation at 8,192 tokens per session on the final guarded patch. Compare all 2,048 output IDs against clean 2.7.1. Use build/gm-guard-{bits,replay}-<gpu>.log for recovery. First available individual 3090 via gpuq, job 5af466df621b.

### 2026-12-29 03:09 UTC — Shell 8985 built the exact guarded engine and linked the native 35-case comparison and cached CLI in the ignored Home Lab build tree. The pinned checkout is unchanged. GPU 0 and 1 currently serve High Steel. Submit only the final one-card check through gpuq.

### 2026-12-29 03:09 UTC — The staged source matches the CPU-checked k_chunk token for token apart from comments and whitespace. Local C++ stand-ins executed the original and patched dispatchers for 6,426 combinations, including multi-card, other architectures and SM counts, disabled chunk and round controls, split shapes and boundaries. Only 36 intended routes changed. No GPU claims from the stand-ins. Sanitized 96 NCU launches, 20 changed-shape trace summaries and 60 unprofiled trial rows. Both NCU sides emitted 1,024 matching tokens.

### 2026-12-29 03:06 UTC — Home Lab build started in shell 8985 for build/gm_guard_{bits,run}.

### 2026-12-29 03:06 UTC — Checkpoint d5824d5 pushed to the private lab. engine/patches/2.7.1/glimmer-batch.patch passes git apply --check against 6c62e6df. Restrict automatic dispatch to one physical SM86 with 82 actual and active SMs. No benchmark switches or graph key changes in this patch. Build from the six changed files under Home Lab build/ with the pinned sources for the rest. Preserve existing checkout and service.

### 2026-12-29 03:05 UTC — 71060b112c3d ended successfully. Nsight Compute sampled both paths with matching generated IDs. Verified all 339 sanitized records in the new instruction, fixed-width, attention and gap tables, including medians, interval totals and no private prompts. Checkpoint these results separately from dispatch.

### 2026-12-29 03:04 UTC — 43b19af7a205 passed 14 exact generations on GPU 1 for arm 12. Eight 8192-token histories, 65,528 positions reused. Decode 836.76 → 844.75 tok/s across the six measured pairs, median ratio +0.86%, all positive. End to end +0.79%. Below the user's threshold. 5d99b72d8534 passed a separate contiguous run of 384 launches. Each of the four schedule alternatives lost 24/24 blocks to stock. NCU confirmed more cycles in each case. Store public counters and timings, no token logs.

### 2026-12-29 03:01 UTC — Profile matched old and new shapes on the real model, NCU application replay in build/gm-focus{0,12}-<gpu>.csv. Compare all generated IDs in the same allocation. First available individual 3090 via gpuq, job 71060b112c3d.

### 2026-12-29 03:01 UTC — f4a1a9500734 passed all 12 exact generations on GPU 1. The 32K fully repeated history reaches 33–48 rows twice, unlike the earlier 128-token suffix case. All four changes together cut total kernel time there by just 0.22–0.26%. Do not equate rows to session count. Use the same compiled engine, model and 512×8 fixture for NCU with and without arm 12, both in one GPU allocation.

### 2026-12-29 03:00 UTC — Run build/gm-down, 24 symmetric four-launch blocks per variant, then separate NCU kernel replay for per-SM cycles at 2048 rows. Outputs build/gm-down-<gpu>.csv and .ncu.csv. First available individual 3090 via gpuq, job 5d99b72d8534.

### 2026-12-29 03:00 UTC — Measure the two winning projections plus short chunks without touching 1–32 rows. Six within-process cached AB/BA pairs on GPU 1 in build/gm-batch12-1-8192-8.log. GPU 1, job 43b19af7a205.

### 2026-12-29 03:00 UTC — On GPU 1, parsing by the CUDA launch API's correlationId fixes a boundary mismatch from asynchronous admission. Both 8×8K ABBA pairs have 43,539 decode calls per run. In build/upstream/gm-profile8.csv, changing the gate at 33–48 loses 0.5–0.9% on that kernel; the QKV and output round choices win 10–21% there. Short chunks at 49–64 win 4–8%. Combined kernel duration fell by about 1.4% in both pairs. Cancelled only unstarted arm 13 (6590083423cd), which includes the slower gate. Down-only probe shell 72868 completed.

### 2026-12-29 02:59 UTC — 25818 missed the kernels include path for format.cuh. Added the same include directory as the earlier standalone build and restarted in shell 72868. Restored mode 0600 on the raw Nsight exports.

### 2026-12-29 02:59 UTC — Compiling the existing four down orders plus native in build/gm-down.cu in shell 25818.

### 2026-12-29 02:58 UTC — 9124abf5ae39 ended with 28 exact runs on GPU 1, eight-session decode 797.1 → 810.1 median tok/s, but a few extreme outliers in the pairs. c38f60ffabb5 completed 308 timings, 614 MiB peak on GPU 1. Stock wins both 512-row cases and 2048-row gate on this card. At 2048 rows the down copy shift apparently wins on both cards, +16.7% and +9.4%. Stock alternates between 2.27 and 2.61 ms on GPU 1. Resolve it with contiguous interleaved launch timings plus SM cycles in Nsight Compute. Use the same validated orders, no new arithmetic.

### 2026-12-29 02:57 UTC — Test only 33–64 rows on GPU 1 under lower CPU pressure in build/gm-batch13-1-8192-8.log. Keep the references and --pool-gb identical to the first trials. GPU 1, job 6590083423cd.

### 2026-12-29 02:57 UTC — 9124abf5ae39 completed 1×32768 with 14 exact generations on GPU 1. Six paired trials gave 172.06 → 171.81 tok/s, median paired −0.15%. Drop the 9–16 QKV reroute, which did not buy a model gain. The cached native 32K trace contains no k_rope with gridX over 32. Exclude this reroute from the batch candidate and preserve short steps exactly. Evidence build/upstream/gm-joint-solo.csv.

### 2026-12-29 02:56 UTC — 71ba497f158e passed all 28 arms and matched 256/256 IDs at 98,304 tokens. build/gm-mixed-1-98304.sqlite has 48 chunks and 80 decode steps. Admission layer 12 averages just 22 µs versus 11.8 ms for full queries in stock. Excluding that special layer turns an apparent −30.1% into +4.7% for A_JG=2. Other changes cost +1.1% to +8.5% on admission. None improves decode. Keep all 13 layers for decode and archive only aggregates. 9124abf5ae39 runs on GPU 1.

### 2026-12-29 02:56 UTC — 71ba497f158e passed the 28-arm mixed attention check on GPU 1 and entered build/gm-mixed-1-98304.log. High Steel took the lower card for another job. Restore the original 7-minute control timeout as the short scheduling window no longer applies. The prior single-session k_prefill<2,2,8,1,1> profile reaches 91.1% DRAM. Down reads 68.56 MB versus approximately 68.53 MB of packed weights and scales per launch. No new standalone weight tiling justified by this evidence.

### 2026-12-29 02:54 UTC — 80f6d6c770c1 completed in 216 s, 28/28 runs matched baseline output IDs across 8×8192 and 1×32768. Measured cache hits 65,528 and 32,767. See private build/gm-wide-fit-0-*.log and sanitized build/upstream/gm-wide-initial.csv. Solo paired changes −13.0% to +11.6%, no stable result. Reduce only the control wall limit to fit the next >4 minute window on GPU 0 as CPU pressure falls.

### 2026-12-29 02:53 UTC — CLI shell 39239 linked. Run the identical arms, one warm pair and two measured pairs, with Nsight Systems per-node capture. Check IDs then summarize only timings in build/gm-abba-*.sqlite. First available individual 3090 via gpuq, job f4a1a9500734.

### 2026-12-29 02:53 UTC — Home Lab shortened CLI compile in shell 39239.

### 2026-12-29 02:53 UTC — First 8×8192 result for 80f6d6c770c1 passed 14/14 IDs with 65,528 positions reused in the measured passes. Paired decode changes −36.6% to +38.4% under host contention. build/gm-gaps.csv confirms more than 740 ms of ≥1 ms CUDA gaps for the older 8× prefix node trace, with <2 ms memcpy time in decode. Reject a wall-time claim from noisy trials. The lab-only profile run uses the same GPU code and a shorter ABBA loop. Keep all raw captures on Home Lab.

### 2026-12-29 02:51 UTC — Home Lab 80f6d6c770c1 started on GPU 0. The 2.6 GB limit gives 115,712 positions after 16 rings, enough for all private histories in the comparison. Use existing build/gm-{cache,marks}-1-*.sqlite to classify CUDA idle time. Read-only reviews check the long attention loop and short-row weight reads.

### 2026-12-29 02:50 UTC — Set a 7-minute limit on each fit job so the broker can place a single-card trial in the current gap. At 45 s per load and 14 decodes per input the pair of workloads normally takes under four minutes. No change to job priorities, reservations or the original samples.

### 2026-12-29 02:50 UTC — Corrected an invalid submit argument (no job created). Isolate the suspicious 2048-row down result from GPU 0. Use build/gm-orders-1.csv and compare 512 and 2048 via shuffled positions. GPU 1, job c38f60ffabb5.

### 2026-12-29 02:50 UTC — fc90721fe677 passed 308 timings and full words on GPU 0, peak sampled allocation 614 MiB. build/gm-orders-0.csv shows down at T=2048 fluctuating from 2.48 to 3.12 ms in stock, with ten dissimilar schedules apparently much faster. Check in isolation on GPU 1 before treating this as an improvement. At 512 both stock schedules won. No stock local load or store opcode in the IMMA span in build/gm-sass.csv.

### 2026-12-29 02:49 UTC — Measure only gate and QKV rerouting against stock in the same wide binary in build/gm-pair-fit-*.log, same 2.6 GB pool. First available individual 3090 via gpuq, job 9124abf5ae39.

### 2026-12-29 02:49 UTC — Short timing of 11 k_chunk instruction schedules after official delayed-copy and race checks. First available individual 3090 via gpuq, job fc90721fe677.

### 2026-12-29 02:49 UTC — Time all four dispatch changes with 2.6 GB --pool-gb in build/gm-wide-fit-*.log; check exact IDs in every run. First available individual 3090 via gpuq, job 80f6d6c770c1.

### 2026-12-29 02:49 UTC — Cancelled only unstarted 48e0c46c2344 with oversized pool. CPU 16534 passed 22/22 two-case checks (44 zero-race and zero-error comparisons) for 11 instruction schedules in build/gm-check-*.log. Use build/gm_order on Home Lab, compare build/gm-orders-<gpu>.csv and build/gm-order.sass; rerun only if the output is incomplete.

### 2026-12-29 02:49 UTC — Glimmer shape trial 07b6cae89f80 on GPU 0 passed all 35 --bits arms including 49–64 rows, then failed before timing in graph warmup (build/gm-wide-0-8192-8.log). The process saw only a 3.96 GB pool after driver clipping. Unity holds 4.4 GiB. Replace our queued 5.5 GB comparison with 2.6 GB for each side, enough for 16 window rings and 65,536 inputs. Leave the original references and service configuration alone.

### 2026-12-29 02:45 UTC — 3977d773f467 passed 110 settings × 7 timings on GPU 0, sampled at 614 MiB. At 9 / 16 rows, specializing K and the CTA split for the two largest products gained at most 0.5%; stop that direction. QKV gained up to 8.7% in isolation but occupies 6.7–7.6% of the single-session kernel duration. See build/gm-fixed-0.csv and build/gmverify.py. Commit reproducible baseline and extended sweep of existing kernels separately.

### 2026-12-29 02:44 UTC — Compare exact and timed fixed K at 9 and 16 rows. First available individual 3090 via gpuq, job 3977d773f467.

### 2026-12-29 02:44 UTC — Shell 45904 compiled bench/glimmer_products.cu. Shell 64847 compiled the fixed-width screen. The prior expanded probe used 616 MiB. Request 680M shareable for the same allocations and smaller binary. Output build/gm-fixed-<gpu>.*. Keep hardware screening separate from the unprofiled engine run.

### 2026-12-29 02:43 UTC — Home Lab compiling fixed-width products in shell 64847.

### 2026-12-29 02:43 UTC — The 98K prefix decode trace puts 34.5% in 9–16-row gate/up and 21.7% in verify_t<2,2>. Try fixed K and warp splits with 1–8 independent adjacent tiles per CTA. The stock runtime block uses eight partial buffers even for one warp; the experiment specializes them and uses the same arithmetic per tile. Compare exact words at 9 and 16 rows. Home Lab build/gm-verify.cu, gm_verify.cuh and gm-verify.log. Stop on any different value.

### 2026-12-29 02:41 UTC — Standalone bench rebuild on Home Lab shell 45904.

### 2026-12-29 02:41 UTC — The standalone source uses the same stock and expanded sets as 213f44f2f1f0 and b4e94f0d55b9. The checked-in version documents the inputs and rejects unknown CLI arguments. Recompile in Home Lab build/glimmer-products, capture build/glimmer-products.log. The 227 combinations each have seven timed samples. Retain the rejected r8m only as a log entry.

### 2026-12-29 02:41 UTC — Extended native check on all four changes first, then paired 8×8K and 1×32K cached sessions. First available individual 3090 via gpuq, job 07b6cae89f80.

### 2026-12-29 02:41 UTC — Shell 11656 completed. Use GPU 0 or GPU 1 as selected by the broker for the next assignment because GPU 0 is reserved. The same physical GPU and the same 5.5 GB CLI pool cap are used across each A/B pair. Write build/gm-ext-bits.log and build/gm-wide-<gpu>-*. Do not proceed on a failed logit or token comparison.

### 2026-12-29 02:41 UTC — Home Lab compiling build/gm_ext_main.cpp and linking to the new engine in shell 11656.

### 2026-12-29 02:41 UTC — Shell 4971 completed the wider build. Native --bits clamps the final step to 48 and omits several boundaries. Extend the existing cases only in the lab executable to 33, 41, 48, 49, 55, 63 and 64 against the stock reference. Use build/gm_ext_bits and build/gm-ext.log.

### 2026-12-29 02:39 UTC — Pushed the lab history checkpoint 6ca40c6. Shell 72459 passed all five host tests, including 49 rows at K=6656 and 63 at K=19968, and three delayed-copy cases at 49, 63 and 64 rows. No out-of-bounds access, value, max or counter mismatch or race (build/gm-wide-check.log). Broker reports a separate reservation on GPU 0 and another project on GPU 1. Respect both.

### 2026-12-29 02:38 UTC — Verified compiled fixtures and the cached CLI patch against 6c62e6df. Results contain 6 unprofiled rows, 72 native decode counter samples, 13 attention samples and 421 grouped trace rows. The eight history inputs are distinct. Keep prompt text, all token IDs and raw profiler databases on Home Lab. No output mismatch on the 2,560-token history comparison.

### 2026-12-29 02:38 UTC — Expanded dispatcher compiling on Home Lab, shell 4971. If it fails, read build/gm_wide_{engine,round}.ptxlog before resuming.

### 2026-12-29 02:37 UTC — Started short-chunk host tests on the Home Lab in shell 72459.

### 2026-12-29 02:37 UTC — Next isolated version covers E_BF QKV and o at 33–48 using the exact T=48 round choices, and 49–64 gate/up and down using a 64-row tile. The original kernel subtracts 64 for padding, invalid below 64. A separate short specialization subtracts 32 for tail loads, keeping every source in range and discarding the same output lanes. Run the upstream host harness with guarded arrays and delayed copies in Home Lab build/gm-wide-check.log. Compile build/gm_wide_* objects separately. Do not run before host checks pass.

### 2026-12-29 02:36 UTC — Use same physical GPU for both concurrency levels, build/gm-pair-0-* with the two previously validated shapes. Verify all generated IDs. GPU 0, job 48e0c46c2344.

### 2026-12-29 02:35 UTC — 762ce3ecbb4c passed 28 bits arms then ran out of memory during double graph warm-up after auto-sizing K/V to 8.32 GB. Cancelled f3fe8b7c24e0 while queued. Stock --pool-gb 5.5 leaves room for two graph sets in this lab process only. b4e94f0d55b9 passed all remaining comparisons and 672 timings. At T=64 k_chunk improves gate and down by ~6.5%, at T=48 k_round improves QKV and o by 8% and 18% in isolation. Inspect actual shape frequency and handle padding before trying them on the model.

### 2026-12-29 02:34 UTC — Run remaining shapes after removing the unsafe standalone exploration. Preserve all timings and the word comparison. GPU 0, job b4e94f0d55b9.

### 2026-12-29 02:34 UTC — 0a1f04399bd6 succeeded. All 2,560 completion IDs match across the separate cold, unprofiled prefix and traced prefix runs. Sanitize timings only to results/workloads/glimmer-history.csv. Rebuilt the standalone screen in shell 58892 without the failing r8m candidate. Output build/gm-retest-0.*. Do not combine previous partial figures with full trials.

### 2026-12-29 02:33 UTC — The rejected form is independent of the changes in gm_trial. Preserve build/gm-extra-0.err and the four completed groups separately.

### 2026-12-29 02:33 UTC — Compiling the standalone screen on the Home Lab in shell 58892. See build/gm-tiles-build.log.

### 2026-12-29 02:33 UTC — cf0061329a1d failed the standalone word comparison (700 differing words, N=39936 K=6656 T=64, experimental r8m). Reject this shape outright, no exposure in the engine. Cancelled our queued duplicate c6c43993b054. Leave raw failing outputs in build/gm-extra-0.*. Recompile only the standalone probe without that arm and two duplicate controls. Schedule binary is built, shell 29833 complete. Host check 16534 still active. Its first two CLI cases use the public dispatcher's default K=6656/19968.

### 2026-12-29 02:31 UTC — Compiling only the two dominant shapes (gate/up and down) for each schedule. Shell 29833 and build/gm_order.log. The CPU check uses the same order table.

### 2026-12-29 02:31 UTC — Home Lab CPU checks are active in shell 16534.

### 2026-12-29 02:31 UTC — Source prefill_chunk.cuh:151–164 points to sensitive ptxas scheduling. With cards allocated to other projects, compile 10 fixed variants plus stock in build/gm_order.cu. Keep products and rounding unchanged. Run tests/glimmer_chunk_host.cpp with the actual header, watcher and delayed copies for each, build/gm-check-*.log. Use low CPU priority. No candidate may run on the GPU before its order passes.

### 2026-12-29 02:28 UTC — Six AB/BA pairs with separate graph captures and a shared loaded model for 8192-8, build/gm-ab-1-*. GPU 1, job f3fe8b7c24e0.

### 2026-12-29 02:28 UTC — Six AB/BA pairs with separate graph captures and a shared loaded model for 32768-1, build/gm-ab-0-*. GPU 0, job 762ce3ecbb4c.

### 2026-12-29 02:28 UTC — CPU shells 41458 and 53620 succeeded, linked Home Lab build/gm_shape_bits and gm_trial. Queue 32K single on GPU 0, 8×8K on GPU 1. Six within-process pairs per workload after a warm-up pair. Gate each benchmark on the native --bits reference and exact text comparisons. Keep build/gm-ab-{0,1}-* raw outputs on host only. Cached CLI patch applies cleanly and re-tokenization script compiles. 421 shape summaries in 12 validated NVTX ranges.

### 2026-12-29 02:26 UTC — Compile Home Lab build/gm_trial.cpp against stock headers to build/gm_trial.o. Shell 53620, see build/gm_trial.log. Each case compares exact output IDs, excludes one warm-up pair and rotates AB / BA on one model.

### 2026-12-29 02:25 UTC — Home Lab engine build active in shell 41458.

### 2026-12-29 02:25 UTC — Because cold processes drifted, pre-record separate graph keys for the two arms on a single model load. Compile Home Lab build/gm_engine.cu and gm_step.cuh to build/gm_engine.o and gm_shape_{bits,run}. See build/gm_engine.ptxlog. Test gate/up only for T=33–48, QKV only at 9–16, both only on the actual 82-SM single-card host. Keep the experiment out of broker builds.

### 2026-12-29 02:24 UTC — Mixed-layer native attention A/B/C/D/E trace after --bits, no inference defaults changed. GPU 1, job 71ba497f158e.

### 2026-12-29 02:24 UTC — Pushed lab checkpoint 0f714b9. Home Lab shell 97613 compiled all four variants. Two loader warps still use 128 registers. Test all four plus stock by assigning successive global layers in a cycle in one process. Compare --bits to existing l2probe.ref, then 98,304 input / 256 output exact private IDs and a node trace in build/gm-mixed-1-98304. Stop before Nsys if bits differ.

### 2026-12-29 02:23 UTC — fe32a9385aa0 completed all 5 points. Raw cold rates in build/gm-base-0-*.log. Recomputed 75,363,904 comparisons from build/l2probe-hint.log; all 28 arms pass against the same --ref. git apply --check succeeded for both the L2 and cached replay patches at 6c62e6df. Record the rejected hint and its evidence in this private lab.

### 2026-12-29 02:22 UTC — Home Lab build/gm-att.py generated the four header changes. Compiling the attention probes in shell 97613.

### 2026-12-29 02:22 UTC — Compile four local variants on Home Lab into build/gm_att_*.o (see corresponding .ptxlog) and link gm_att_{run,bits}. Test 2 loader warps, two score groups, guarded next-tile prefetch and quad-broadcast maxima. The bench-only dispatch varies by global layer for same-process profile attribution. Verify bits before timing, preserve the stock objects. No release build changes.

### 2026-12-29 02:21 UTC — Stock cold versus resident, same physical GPU with no instrumentation, recorded input count and exact completions. GPU 0, job 0a1f04399bd6.

### 2026-12-29 02:21 UTC — Check enhanced screen on the same GPU as the original, build/gm-extra-0.csv, without waiting for the other card. GPU 0, job cf0061329a1d.

### 2026-12-29 02:21 UTC — All 2,560 long-prompt completion IDs match between unprofiled cold GPU 0 and the separately profiled warm GPU 1 runs (cmp). Native admission for eight prompts shares 945 template tokens even in a new Sessions instance. Measure warm rates without a profiler with GM_SUFFIX=128 on GPU 0, build/gm-warm-0-* and compare complete private outputs. Nsight Compute shows 128 registers, 54.57% tensor activity and 29.48% DRAM. Stock SM86 SASS build/gm-att-core.sass contains stack loads and stores in the main loop 0x6680–0x9730. Test register pressure and loader distribution.

### 2026-12-29 02:19 UTC — Use 676M allocation for extended shape comparisons, build/gm-extra-1.csv. GPU 1, job c6c43993b054.

### 2026-12-29 02:19 UTC — 642c0d7993e5 succeeded, 13 final chunk launches. Shell 3120 compiled the extended screen, reuse the measured 614 MiB peak and run build/gm-tiles extra on GPU 1 as a shared 676M job. Keep matching output requirement.

### 2026-12-29 02:18 UTC — Compiling the standalone screen on the Home Lab in shell 3120. See build/gm-tiles-build.log.

### 2026-12-29 02:18 UTC — da757393cb4a succeeded. The actual reused counts are 64,512 / 65,536, 98,176 / 98,304, 32,640 / 32,768. Roll up node traces on the Home Lab. Extend build/gm-tiles.cu with additional warp splits at T=16 and wider k_round/k_chunk forms. Recompile only this standalone executable; use build/gm-tiles-build.log to diagnose failures.

### 2026-12-29 02:17 UTC — Profile all 13 global layers at 30–32K in native cold admission with Nsight Compute. GPU 1, job 642c0d7993e5.

### 2026-12-29 02:17 UTC — For 98,304 input tokens global attention costs 20.8% of cold admission and 11.5% of cached decode. At 8 × 8,192 the 33–48 row gate/up path accounts for 13.7% of cached decode kernels. Sample 13 global attention launches in the final full 32K chunk on GPU 1, build/gm-att-ncu-1.{csv,log}. Check 13 rows and nonempty metrics. Nsys node traces include decoded graphs, initial aggregate graph traces are used only for cold admission.

### 2026-12-29 02:14 UTC — Unprofiled stock from cold prompts with assistant and fixed 256 output cap, build/gm-base-0-*. GPU 0, job fe32a9385aa0.

### 2026-12-29 02:14 UTC — Per-node Nsight Systems on resident prefixes with 128-token follow-ups, build/gm-cache-1-*. GPU 1, job da757393cb4a.

### 2026-12-29 02:14 UTC — 90b35ec6b604 returned all three reports (24 samples each), 10e4519174bd exported three .sqlite files. Stock cache harness compiled (shell 82013). It records actual Sessions reuse, can prime all slots in parallel logical sessions, and writes private completions only on the host. Next build/gm-cache-1-* and build/gm-base-0-* use the same engine and warmup, independent runs via gpuq. Retain distinct paths on error.

### 2026-12-29 02:14 UTC — Home Lab build/gm_cached.cpp compilation in shell 82013.

### 2026-12-29 02:14 UTC — 41295b415647 completed all 12 processes and 108 runs. Hashes, counts and active steps match per workload. Reject the L2 hint. 512 / one session paired prefill −44%, +30%, +2%; on both GPUs the sampled kernels read more DRAM, no gain. Older and new runs combined in results/workloads/glimmer-l2.csv. Nsight Systems defaults to graph aggregates on this host. Retain initial long admission traces. Use --cuda-graph-trace=node for cache follow-ups and full decode. Build build/gm_cached from stock CLI and original objects on Home Lab, log build/gm-cached-build.log. No service change.

### 2026-12-29 02:11 UTC — Native Nsight Systems for 1×32768, 8×8192, 1×98304 private history slices, gen 256. No profiled rates as benchmark numbers. GPU 1, job 10e4519174bd.

### 2026-12-29 02:11 UTC — All three local-only prompts built with verified token counts, 0600. Queue Home Lab Nsight Systems into build/gm-marks-1-{32768,8192,98304}.{log,nsys-rep,sqlite}. Inspect NVTX ranges before any retry. Focus on the two measured shapes and global attention at length. Skip the drafter head fusion because k_pick_max is under 1% of short decode.

### 2026-12-29 02:11 UTC — Read ../build/history-146000.json only on the Home Lab. Use original tokenizer to decode its initial text and Muse tokenizer + template for the new prompt. Private files stay under ignored build/gm-history-*.ids with mode 0600. Use these to localize time only, not as claims for full conversations.

### 2026-12-29 02:11 UTC — 213f44f2f1f0 succeeded. build/gm-tiles-0.csv contains 917 trials (131 shape/variant combinations × 7), all 28 sets matched BF16 and maximum words. Peak sampled 614 MiB (build/gm-tiles-0.vram), request 676M shared on repeats. Gate/up 48 rows +8.0% and QKV 16 rows +8.6% micro only. No other winner above 1%. Leave k_chunk stay unchanged. Independent static checks of the attention and output paths in progress.

### 2026-12-29 02:10 UTC — Use actual demangled symbols and the decode NVTX range for the stock, assistant-on model. Inspect build/gm-dec-raw-0-{1,4,8}.{csv,log} before retrying. GPU 0, job 90b35ec6b604.

### 2026-12-29 02:10 UTC — Standalone screen for 28 native shapes and exact output/amax words. Sample VRAM for future shared runs. GPU 0, job 213f44f2f1f0.

### 2026-12-29 02:10 UTC — Home Lab build/gm-tiles compiled. 2b9f7fe51b4a returned no samples because the filter omitted (int) casts. build/gm-dec-ncu-0-1.csv lists the actual symbols. Keep the failed report separate. Next single-run screen uses build/gm-tiles-0.csv, .err and .vram. On a mismatch stop and inspect the exact shape.

### 2026-12-29 02:08 UTC — Compiling the standalone screen on the Home Lab in shell 27761. See build/gm-tiles-build.log.

### 2026-12-29 02:08 UTC — Prepare Home Lab build/gm-tiles.cu and build/gm-tiles-build.log. Compare stock shapes with alternative warp and locality settings on the same deterministic data. Stop at any different output or maximum. Recompile this isolated binary on failure.

### 2026-12-29 02:02 UTC — Measure only native Glimmer decode on the three missing shapes using application replay. Keep profiled rates separate. GPU 0, job 2b9f7fe51b4a.

### 2026-12-29 02:02 UTC — Nsys glimmer-marks{1,4,8}.sqlite attributes 128 ms to k_verify_t<2,2> in solo decode and 265 ms to k_round at four sessions. Existing NCU only sampled three k_prefill shapes. Collect 24 launches each of verify, round and the eight-wide prefill specialization via application replay. Outputs build/gm-dec-ncu-0-{1,4,8}.{csv,log}. Recovery via gpuq. No change to the running owner of GPU 0.

### 2026-12-29 02:01 UTC — Source map for this phase. Start from QEngine 6c62e6df Glimmer AGENTS, step, product and chunk code, the stock tools and per-range Nsys results. Use existing SASS and Home Lab ncu with application replay. Test whether memory traffic, register limits or idle launch tails dominate INT4 at decode and admission. Prefer kernel-only changes with a clean --bits match and repeated, same-card end-to-end gains. No new scheduling, cache or drafting policy. Investigate independent kernel paths in parallel.

### 2026-12-29 02:01 UTC — Repeat the L2 hint screen on 512 and 2,048 code tokens, three alternating process pairs, 1/4/8 sessions. Results in build/gm-l2-1-*.log. Keep this separate from GPU 0. GPU 1, job 41295b415647.

### 2026-12-29 02:00 UTC — The owner moved to Muse Glimmer 1.5 and authorized both RTX 3090s. GPU 0 reserved for another project. GPU 1 free. Reuse staging and evidence from 4966db77804b, da564f2a0ffd, 267ebc75d81c and 753a7884e693. Prior 3cce587ac14b was cancelled before starting. Restart only its as-yet-unmeasured comparison, using separate build/gm-l2-* logs on GPU 1.

### 2026-12-29 01:44 UTC — Opened [#229](https://github.com/bpx03/QEngine/pull/229), [#230](https://github.com/bpx03/QEngine/pull/230) and [#231](https://github.com/bpx03/QEngine/pull/231). GitHub reported all open, ready for review and clean against 6c62e6df. Titles, descriptions and head SHAs exactly match approved submissions. No GitHub check runs were reported. No reviewer requests, following the maintainer’s documented process. Account has no triage permission. Each PR links #226, public measurements and the download. Local profile changes remain local to Home Lab commits 79f9bf4 and 8b61ec6.

### 2026-12-29 01:43 UTC — Fork evidence commit f36f30ba46c5 on bench/qwen4-sm86-271 has only 76 public files. Verified the GitHub ZIP against every file in the local kit and confirmed the README is public. Links point at the fork. Only the three code branches will target upstream.

### 2026-12-29 01:42 UTC — After the cold smoke returned OK, Home Lab build/upstream/local-k1-ready.json passed with 229,376 tokens and eight open seats. A later skyline-frames reservation unloaded the engine normally. Reusing the checked 145k window only, we added 11 timings, verified all 183 public table values and compiled the sanitized kit c54844f01fdd. Sol 6.2 and Terra 6.1 approved each final title, body and attachment. 74 PRs had no outstanding reviewer assignments. Maintainer applies labels. No personal review requests. Only the 76 review-kit files, not lab history, go to the public evidence branch.

### 2026-12-29 01:39 UTC — Started the real local request with broker-local/bin/diagnose.py --inference-smoke --require-accept. Output in Home Lab build/upstream/local-k1-final.json. Shell 5243.

### 2026-12-29 01:39 UTC — All eleven optional timing jobs are confirmed cancelled, ten before starting and g259a during its third load. Retained finished results. No further GPU trials. Owner authorized three upstream PRs and requested a review of publication norms.

### 2026-12-29 01:39 UTC — Owner requested closeout without further testing. Existing three-run public comparisons, all 96-turn logit checks, HTTP replay and live broker verification cover the changes. Stop this session’s optional timing loads on GPU 0 only, keeping all completed results under build/upstream. Warm local with a single inference smoke saved as build/upstream/local-k1-final.json on Home Lab. Check gpuq and /v1/status before retry.

### 2026-12-29 01:34 UTC — ghttp 04bbd6c3c329 passed. All 21 responses matched stock, all seven server loads synced twice, then restored 23,035 tokens out of 23,036 with no archive check or pressure errors. Added upstream-http.csv and the exact public prompt to the release checks. g259a is running.

### 2026-12-29 01:28 UTC — The broker released GPU 0 after the idle interval. ghttp is running. Unmodified QEngine synced and restored a 23,036-token request with 23,035 cache hits over its public HTTP API. Initial log and counts in Home Lab build/upstream/ghttp-stock.{log,json}. The broker remains configured for local and can preempt background jobs.

### 2026-12-29 01:22 UTC — Run the original 410k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g410cl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job c218749fed62.

### 2026-12-29 01:22 UTC — Run the original 259k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g259cl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job fa3418dbd5ce.

### 2026-12-29 01:22 UTC — Run the original 145k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g145cl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job 541f57f8e1c6.

### 2026-12-29 01:22 UTC — Run the original 410k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g410bl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job 0f948feb4fc1.

### 2026-12-29 01:22 UTC — Run the original 259k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g259bl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job 6c18e0767eb3.

### 2026-12-29 01:22 UTC — Run the original 145k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g145bl-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Background only, GPU 0. Job f64d69fbc025.

### 2026-12-29 01:22 UTC — Owner requested closeout. No new optimizations, models or GPU 1 work. Finish the two remaining repetitions of the existing 96-turn sequence in rotated order per QEngine's three-run rule. No matching logs or active duplicate jobs. On Home Lab check build/upstream/g{145,259,410}{b,c}l-*.log and gpuq before any retry.

### 2026-12-29 01:20 UTC — Verified all three packaged patches against the published fork trees and all six apply orders against integrated tree 84ed28a98588. The first 11 GPU 0 timing loads had no pressure warnings. Broker idle timer started at 01:17 after live checks. Await GPU 0 background jobs. Inspect each job in gpuq and its build/upstream logs on Home Lab before retrying.

### 2026-12-29 01:17 UTC — Shell 54090 passed after host memory pressure cleared. Saw 8 simultaneous broker requests, 0 queued, then 8 free slots. Each follow-up reused the prior input and had 232 fresh tokens across all sessions. Across three series, 81 requests completed with 512 tokens each. Added results/workloads/qwen4/local-broker.csv. The pressure series is retained because 6 GB of archive plus the separate 8 GB system prefix budget can pin up to 14 GB. No change to host protections.

### 2026-12-29 01:16 UTC — Started Home Lab HTTP validation in shell 54090 after pressure returned to zero at 12.32 GB available. Results go to build/upstream/local-ready-*.json.

### 2026-12-29 01:11 UTC — HTTP recheck 27207 finished, all 27 requests returned 512 tokens. Eight-client follow-ups reused no archive while the host was under pressure, taking 25.32 and 25.21 s. Keep the limit and protective policy. Next series will use a fresh prefix and save build/upstream/local-ready-*.json on Home Lab. Recover by inspecting files, /v1/status and /api/stats before repeating.

### 2026-12-29 01:07 UTC — Requeued gcap as background on GPU 0 with checkpoints. Supersedes unstarted ace1847b0dfa. Logs under build/upstream. Job 692db006bba1.

### 2026-12-29 01:07 UTC — Requeued gpublic as background on GPU 0 with checkpoints. Supersedes unstarted 96ab7f5677ea. Logs under build/upstream. Job df29307a4329.

### 2026-12-29 01:07 UTC — Requeued g8 as background on GPU 0 with checkpoints. Supersedes unstarted 7d57f3847178. Logs under build/upstream. Job df8ad6d1755a.

### 2026-12-29 01:07 UTC — Requeued g410a as background on GPU 0 with checkpoints. Supersedes unstarted 4d1d9ec052ef. Logs under build/upstream. Job 730f4627a562.

### 2026-12-29 01:07 UTC — Requeued g259a as background on GPU 0 with checkpoints. Supersedes unstarted ea66a78a5da8. Logs under build/upstream. Job 19dc3dd24ee2.

### 2026-12-29 01:07 UTC — Requeued ghttp as background on GPU 0 with checkpoints. Supersedes unstarted 003ab9ce3cd2. Logs under build/upstream. Job 04bbd6c3c329.

### 2026-12-29 01:07 UTC — Home Lab shell 27207 started the final local requests on port 8096. No shell settings or jobs on the upper card were changed.

### 2026-12-29 01:07 UTC — Exact pool enabled in the paired Home Lab config files, commit 8b61ec6. gpu config check, verify.py, hot reload, diagnose.py --inference-smoke --require-accept all passed. Live model still pinned to GPU 0. The 8 and 1-session HTTP validations now repeat on the final profile with a changed first word to avoid matching the earlier prompts.

### 2026-12-29 01:06 UTC — Live 8/1 client shell 52958 finished. Cache hits were 142,927 and 143,159 on eight histories. The earlier profile omitted exact_context_pool. Explicit false reproduced missing additional_agent_slots and agent_min_context_tokens. Broker docs/CONFIG.md and app.py:2344 prescribe true with the measured pool when part of the expert set resides in RAM. Verify the correction on the running instance before recording final HTTP rates.

### 2026-12-29 01:04 UTC — The client is sending the 8- and 1-session requests to /v1/chat/completions through local. Home Lab shell 52958.

### 2026-12-29 01:04 UTC — After render release, smoke 50476 returned OK as the model finished loading. Docker confirmed only GPU 0, the correct library and sm86 arm enabled. The next request also succeeded. Warm diagnose.py found missing context-grant fields. Verify the live API and pool policy before claiming readiness. Live measurements on Home Lab use build/upstream/live-local.py, results in local-broker-*.json, 8 histories and a separate 18k slice for one session.

### 2026-12-29 01:04 UTC — Started the real local request with broker-local/bin/diagnose.py --inference-smoke --require-accept. Output in Home Lab build/upstream/local-k1-smoke2.json. Shell 50476.

### 2026-12-29 01:00 UTC — Committed the matching model and verification fields to the local Home Lab main branch (79f9bf42fc5e546a3434e892e36e679f9c3c85d1). Other Home Lab changes and unpushed work were left intact. Lab comparison pushed at 3e52327. Keep six unstarted GPU 0 jobs staged in build/upstream/local-queue.json until the real broker smoke test clears.

### 2026-12-29 00:59 UTC — ce05214781be completed all six K1 loads. Previous to deployed decode rose 15.9% on eight short requests and 18.5% on cached long requests. Recomputed and verified the table from results/workloads/qwen4/local-k1.csv. Shell 40063 timed out on its first HTTP request, with separate skyline-frames GPU 0 reservations shown in admission. No broker model loaded during that wait. Keep the reservation intact and retry through local, never force the GPU.

### 2026-12-29 00:57 UTC — Started the real local request with broker-local/bin/diagnose.py --inference-smoke --require-accept. Output in Home Lab build/upstream/local-k1-diag.json. Shell 40063.

### 2026-12-29 00:53 UTC — The three-branch integration matched all 18,944 IDs in the K1 deployment test. The first guard ran faster than the integrated tree on short and long workloads. Retain guard with native H4 and a larger resident expert set. The pinned alias is active in the config. The first real request is still pending.

### 2026-12-29 00:52 UTC — The live broker accepted container_runtime via gpu config reload with no restart. MCP returned the pinned digest. Cold diagnostics passed. Direct timing controls keep GPU 0 busy for this check. The real-request probe will write local-k1-diag.json and local-broker-*.json under Home Lab build/upstream. Keep other GPU work intact and resubmit the six review jobs in the background after validation.

### 2026-12-29 00:51 UTC — Home Lab staging session 28640 passed gpu config check and broker-local/bin/verify.py. The first old/guard pair matched all 18,944 IDs per arm, step lengths, cache hits and MTP counts after the tuple/list correction. Installed only the two Qwen4 profile files. The service is idle and the active comparison owns GPU 0, so no service restart is required.

### 2026-12-29 00:51 UTC — Prepared config activation on Home Lab in ai/broker-local/models/qwen4-35b-a3b-qengine.toml and ai/broker-local/expected.json. Both target GPU 0, eight sessions and 229376 shared tokens with a 6 GB archive. Validate against the installed digest, then hot-reload without restarting other jobs. On failure restore the two 412a711d files with the old library on GPU 0 and reload. Diagnostics and request outputs stay under build/upstream/local-* on the host.

### 2026-12-29 00:48 UTC — 53f3bb45716e reproduced the list/tuple failure on a fresh engine after all first-wave IDs matched. No timing from either failed job will be used. The corrected comparison ce05214781be runs on GPU 0. Keep unrelated activity on GPU 1 untouched.

### 2026-12-29 00:48 UTC — Correction to the earlier diagnosis. QEngine capi_control.inc:607 resets slots. The replay reader returned a tuple, while JSON loaded a list. Even identical numbers compared unequal. Normalized readback in verify-k1.py and reallong-g0.py. All 48 reference arrays round-trip, an incremented counter fails the test. GPU 0, same six loads, long first and all original assertions. Evidence under build/upstream/verifyk1-*. Job ce05214781be.

### 2026-12-29 00:47 UTC — Previous job 4fd0e796a28c ended on mismatched before/after counters, with matching token IDs, cache and steps. Suspected counters left by the preceding short workloads. This hypothesis was rejected on source inspection. Run build/upstream/fresh-k1.py on GPU 0, long reference first, identical assertions, then the short controlled replays. Save freshk1-* separately. Job 53f3bb45716e.

### 2026-12-29 00:46 UTC — g145a 53935c600fc4 matched all 102,883 output IDs, one 32-turn window, no pressure warnings. Stock 6,701 prefill and 152.94 decode tok/s, integration 7,941 and 200.26. No draft in this workload. Updated the index to link actual remote branches and rechecked the public tables (183 values) plus reproduction kit. Local chat comparison now running on GPU 0.

### 2026-12-29 00:42 UTC — Only the six not-yet-started normal jobs were cancelled for checkpointed re-submission (jobs recorded in local-queue.json). No live job interrupted. Staged model TOML and matching single-card expectations in Home Lab build/upstream. Kept all other profiles identical. A partial g145a read saw 29 turns for bmem, then verified 32/32 after it finished.

### 2026-12-29 00:41 UTC — Six unstarted jobs were prepared for background resubmission with one checkpoint per model load. This prevents the long timing series from blocking interactive chats after activation. Kept original IDs and updated commands in ignored build/upstream/local-queue.json. The active jobs are unchanged. Home Lab broker-local/bin/verify.py currently reports 15 settings still based on the earlier 2.4.0 PP profile.

### 2026-12-29 00:39 UTC — Image build session 25595 passed. Home Lab build/upstream/local-k1.py compares reference tokens, draft counts, reuse and step sizes on GPU 0 in the two real images, combined and clean controls. Run old, guard without pf4096, ABC, native, guard, old. Three short shapes plus three long 8-way waves in each load. Outputs in build/upstream/localk1-*. GPU 1 excluded. Job 4fd0e796a28c.

### 2026-12-29 00:38 UTC — Verified private lab main 77a6f10 after push. The existing alias still uses the December 27 K1 library, so it lacks the dependent GDN and grouped MoE work. Matched source tree, both patch digests and library to the December 28 guard. Keep existing profile except GPU index, image and removal of the unsafe experimental pf4096. No broker changes yet. Image build log in build/upstream/local-k1-build.log. Keep previous tag for recovery.

### 2026-12-29 00:36 UTC — Published perf/qwen4-sm86-{step,context,grouped} to the owner's fork after two reviews each. The default CLI lacked workflow scope for the upstream base. Retried with the project's GitHub credential. All three verified against the exact reviewed commits. No upstream PR opened. The owner requested immediate local use on the existing broker.

### 2026-12-29 00:32 UTC — User authorized review and push and asked for the local inference improvements. Reviewed releases and working tree. Upstream main remains 6c62e6df. Verified every individual patch by the resulting git tree (context blank lines differ only by the diff prefix). Verified the three fork refs do not already exist and scanned outgoing objects. No untracked files or local prompts included.

### 2026-12-29 00:24 UTC — NVIDIA 0 live preflight and local HTTP control

The first stock load of g145a pinned the 20.8 GB n-gram table and kept all 40,960 routed groups on GPU 0 with a 6 GB archive. NVIDIA 1 had only desktop processes. Staged the unmodified QEngine app via a temporary Unix socket and public requests in build/upstream/http-archive-g0.py (ce63442b09a5). It is queued as 003ab9ce3cd2 and has not run. The release lane includes the C API archive check requested in src/models/qfn/AGENTS.md.

### 2026-12-29 00:23 UTC — Run all six orders of the stock and joint builds with the native draft cap on the same card. Check the variation in time to first token for a cached prefix. GPU 0 only. Home Lab build/upstream/gcapl*. Job ace1847b0dfa.

### 2026-12-29 00:23 UTC — Run the public 410,477-token prompt, 512 outputs at K=0. Three rotations of stock and A/B/combined, off and on, unshared table, FLASH_PREFIX_GB=0. GPU 0 only. Home Lab build/upstream/gpublicl*. Job 96ab7f5677ea.

### 2026-12-29 00:23 UTC — Single-slot K=0 HTTP server checks including an archived prefix with FLASH_ARCHIVE_PINNED=0 and FLASH_ARCHIVE_CHECK=1 on NVIDIA 0. Record logs ghttp-*.log and public reply digests ghttp-*.json in Home Lab build/upstream only. Job 003ab9ce3cd2.

### 2026-12-29 00:23 UTC — Confirmed gpuq:g145a holds only card 0. Card 1 free. The QFN instructions call for exercising the C API through the HTTP server. Add a public prompt → unrelated prompt → original prompt sequence with a pageable archive and checksums. Use the unmodified server and the final A, B and combined libraries, enabled and disabled, against the release.

### 2026-12-29 00:23 UTC — Run 3 rotations of clean release, C and the integration off/on, each serving the same eight real histories and two cached follow-ups. Check 3 × 4,096 IDs per load vs golden and matching counters. GPU 0 only. Home Lab build/upstream/g8l*. Job 7d57f3847178.

### 2026-12-29 00:23 UTC — Run the original 410k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g410al-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job 4d1d9ec052ef.

### 2026-12-29 00:23 UTC — Run the original 259k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g259al-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job ea66a78a5da8.

### 2026-12-29 00:23 UTC — Run the original 145k single-slot workload on GPU 0, PCIe 3.0 ×4, unshared table and default system prefix budget, fresh processes. Logs g145al-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job 53935c600fc4.

### 2026-12-29 00:23 UTC — The owner reiterated working on one GPU now. The broker reports compute, no game reservation. Submit through gpuq exclusively on GPU 0, checking PCI 04:00.0 inside jobs. Keep the upper MSI out of every allocation. The system power controller remains authoritative.

### 2026-12-29 00:21 UTC — A and B public review

Sol 6.2 and Terra 6.1 independently rechecked the code and public numbers. No code blockers. Added the original QSA and FP8 probe CSVs to the reproduction archive, explained why the 10k prompt can exercise a selector sized for 57,344 blocks, and marked the independent Linux archive commit. The actual one-slot fsingler1-pr-context1.log confirms 229,376 context and in-place selection. Reverified all 183 values. GPU profile still idle, no game started at this check.

### 2026-12-29 00:19 UTC — Dispatched both A and B public tables, code and supporting files to Sol 6.2 and Terra 6.1 while both GPUs stay free for the owner. Current previews available under build/upstream/pr-{a,b,c}.md. Rebuild after any change from engine/patches/2.7.1/upstream/README.md.

### 2026-12-29 00:13 UTC — C sign-off and lower-card preflight

Both independent reviewers confirmed the final C copy, +5.7% at forced K=2, all six raw C sanitizer summaries, and the accompanying evidence. Recomputed 183 displayed measurements from individual public runs, all equal. Verified matching SHA-256 for upstream-g0.py, history-solo96.py and both p0 helpers on Home Lab. The private eight-slot runner removes only synchronization with the other GPU. Prepared command checks for NVIDIA GPU 0 and PCI 04:00.0. No tasks started during game launch. At 00:13 UTC the broker was idle, without a game reservation.

### 2026-12-29 00:12 UTC — Both final PR C reviews approved

Sol 6.2 and Terra 6.1 independently checked 2e59141, the actual title and text, release rules, CSVs and reproduction materials. No blockers. Terra noted that the batch can shrink. Sol suggested adding the forced 12-row gain. Clarified the upper bounds and added +5.7%. Both noted missing sanitizer evidence in the ZIP. Pulled the six C logs, checked all 18 sanitizer summaries, and added results/microbench/qwen4-sanitizer.csv. Attach the offline ZIP when submitting. No publication.

### 2026-12-29 00:09 UTC — Salvaged both complete rotations of flongpub

Extracted only 12 complete samples from c4dcd3970dd8 and verified 6,144 IDs and launch settings, with no host pressure warning. GPU 1 integration at 410k 131.6 → 186.9 tok/s decode and 7,446 → 9,706 tok/s prefill, averaged over two runs per setting. On GPU 0 B decreased prefill from 106.6 to 44.9 s, increasing resident budget by 4,927 expert groups. Paired figures stay separate from later single-card trials. Kept the three original native-cap rotations and disclosed the bimodal TTFT in the upstream README. Rechecked main 6c62e6df, #226 open without comment and no public PRs. Queue remains clear for the owner.

### 2026-12-29 00:06 UTC — GPU 1 released for the owner

Cancelled flongpub c4dcd3970dd8 after two complete three-load blocks per GPU and cancelled all eight queued jobs before launch (realq35, xcap, u145a–u410a, r145a–r410a). gpuq confirmed both cards free, no holds, no compute worker. HDMI-A-4 and Sunshine belong to the upper MSI at 07:00.0. Local gpu-power configuration targets 07:00.0 for game but reserves both cards and sets the other to NVML_COMPUTEMODE_PROHIBITED during boost. Active compute would block launch. Leave both free for startup and leave game reservations intact. Future tests may address only NVIDIA 0, 04:00.0, PCIe 3.0 ×4. No power changes.

### 2026-12-29 00:05 UTC — User is starting a game. Live DRM HDMI-A-4 is connected and enabled at 07:00.0, MSI, NVIDIA GPU 1. The Gigabyte at 04:00.0 is NVIDIA GPU 0. Stop our two-GPU and GPU 1 jobs now. No restarts on GPU 1 until the owner explicitly frees it.

### 2026-12-28 23:53 UTC — Checked all three draft previews and the accompanying local reproduction ZIP. Extraction verified the stand-alone coding fixture and long input digest, Bash examples, links and patch application. Use qengine-sm86-repro.zip for attachment only if approved later. Drafts in build/upstream derive from the tracked README.

### 2026-12-28 23:52 UTC — Run the original 410k single GPU 1 workload, unshared table and default system prefix budget, fresh processes. Logs u410ar-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job 148bbc46d40e.

### 2026-12-28 23:52 UTC — Run the original 259k single GPU 1 workload, unshared table and default system prefix budget, fresh processes. Logs u259ar-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job 2cc356f0dd42.

### 2026-12-28 23:52 UTC — Run the original 145k single GPU 1 workload, unshared table and default system prefix budget, fresh processes. Logs u145ar-*.log in build/upstream. Record resident groups, prefixes, IDs and times for each arm. Job 67abb9d9be00.

### 2026-12-28 23:52 UTC — Dedicated run preflight

Checked the three independent branches and the integration, the unshared HISTORY runner and the original replay271.sh environment. Original 6 GB archive, Qwen4 checkpoint, 96 MiB graph budget, no draft or DFlash. The stock/off/on order rotates independently for A, B and combined. This gives a direct PR comparison on the same PCIe 4.0 ×16 GPU as #226 without concurrent model activity. The paired version still provides the commit-by-commit comparison.

### 2026-12-28 23:51 UTC — A/B public multi-session checks

b50d0384eb40 completed 90 cases per GPU. Paired A and B each verified 131,328 IDs including the controls and matched input, cache, step and MTP counters. At K=1 the decode difference remained under 0.2% for both at four and eight sessions. B sped up prefill by 4.84% and 4.48%. Used medians for the three candidate tables in the existing upstream README. Generated disposable draft previews in build/upstream. No PR publication.

### 2026-12-28 23:44 UTC — Match the original single-GPU measurement separately

In the dedicated GPU 1 replay include both A and B independently, off and on, alongside stock, the integration off and on and the lab rebuild. The parallel tests change the system-prefix reserve and share a pinned table on a 64 GB host. Each of A, B and the integration will see the same three orderings against stock in this control. Use a fresh process per load and the default system-prefix budget. Reuse the separate output audit. No extra switches or code changes.

### 2026-12-28 23:42 UTC — Tightened the reproduction archive to include only the cited bench programs and evidence, the public fixture and the patch set. Verified extracted code imports, input digest, patch application and Bash syntax. Added a direct entry point to the existing upstream README. The first private eight-slot pair puts C on PCIe 4.0 ×16 and the integration on PCIe 3.0 ×4. Reversing them will give each a clean comparison on the same card as the historical result. Preserve per-wave median time to first token and session rate range from those logs.

### 2026-12-28 23:40 UTC — Checked the one-slot table against the public run CSVs. Each reference used the same card as the corresponding branch. Keep paired trials distinct from the planned single-process GPU 1 check in #226 conditions.

### 2026-12-28 23:39 UTC — First release timing for A and B

338e3bf4b683, 13,824 IDs on each GPU including controls. A alone on GPU 0 with 766 tokens at K=0 reached 170.06 → 169.98 → 211.08 tok/s using step_batch, +24.1%, or +3.8% using step. B alone on GPU 1 prefilled 10,238 tokens in 986.46 → 985.20 → 869.87 ms, +13.4% input throughput. C and joint explicit timing matched all ten cases. Updated the three draft descriptions with the output audit boundaries and tests. Native-cap data remain provisional until fa85b91a9db4 completes.

### 2026-12-28 23:36 UTC — Queued the reverse native-K rotations on both 3090s. Outputs in Home Lab build/upstream/xcap{l,r}*. Recompute across all 18 loads per GPU. Job fa85b91a9db4.

### 2026-12-28 23:36 UTC — Native K limits on grouped and joint builds

6a21dee01f4b passed 283,392 generated IDs per card across nine loads, same prefixes, draft totals and step shapes. Grouped alone on GPU 1 gained 6.17% total decode with eight 11–12k prompts and 6.22% after cache hits. On GPU 0 the joint eight-slot warm admission splits into two clusters around 710 and 750 ms in every configuration, including stock. Run all six load orders before reporting a TTFT difference. Evidence in results/workloads/qwen4/upstream-{grouped,joint}-native.csv.

### 2026-12-28 23:19 UTC — fcmpc f2b3422fdf75 ran all 180 cases across the two 3090s. Each worker checked 131,328 output IDs including the references. No expert misses. At 766 tokens joint K=0 step_batch on GPU 0 went 170.15 → 170.36 → 211.69 tok/s. Prefill 7,434 → 7,439 → 7,724. Scalar K=1 decode only moved 0.3%. GPU 1 at 8×K1 on C went 937.30 → 936.59 → 1002.20 tok/s. Updated C's draft table and the integrated public table using the paired medians.

### 2026-12-28 23:07 UTC — zsfull 1c9cdca3d7e4 passed. The off build matched stock in all 182,475 grid and block launches. Nsight Systems recorded 930 new attention launches in A, 160 paired attention launches in B and 1,240 each for the two grouped kernels. None of C ran at 4×K1. All eight cases returned stock hashes. Public unprofiled timing started after CPU builds and sanitizer jobs finished. All 18 local tests and the 97-file replay archive passed.

### 2026-12-28 23:04 UTC — Final integrated CPU session 3200 passed all 78 CTests, 24 script exits and Flash-Next targets unchanged. The scalar CLI matched all 128 outputs on seven settings and all binary identities match. Combined C passed six filtered Compute Sanitizer runs with no errors or race warnings. Added the CPU prompt, optional skips and repeat caveat to the upstream README. Verified 12 shell excerpts and extracted the 96-file reproduction ZIP.

### 2026-12-28 23:02 UTC — All 12 final logit loads used the pinned INT8 n-gram table, the stock INT4 screen and exact BF16 rescore. A and B initialization messages matched requested flags. The archive warnings from pairing two 410k runs have not recurred under the new window schedule. The first speed rotation maps each of the 11 arms to a verified library ID.

### 2026-12-28 23:01 UTC — Full interleaved rotation 1 of stock, off, A and B commit levels, ABC and lab. Both GPUs run standalone C API workers sharing the n-gram table. Preserve a 6 GB archive and no system prefix reservation. Confirm cache hits, IDs and group residency before computing speed. 32 turns per process. GPU 0 145k paired with GPU 1 410k, r410a{l,r}-*.log. Job 565793ade651.

### 2026-12-28 23:01 UTC — Full interleaved rotation 1 of stock, off, A and B commit levels, ABC and lab. Both GPUs run standalone C API workers sharing the n-gram table. Preserve a 6 GB archive and no system prefix reservation. Confirm cache hits, IDs and group residency before computing speed. 32 turns per process. GPU 0 259k paired with GPU 1 259k, r259a{l,r}-*.log. Job df6318221c77.

### 2026-12-28 23:01 UTC — Full interleaved rotation 1 of stock, off, A and B commit levels, ABC and lab. Both GPUs run standalone C API workers sharing the n-gram table. Preserve a 6 GB archive and no system prefix reservation. Confirm cache hits, IDs and group residency before computing speed. 32 turns per process. GPU 0 410k paired with GPU 1 145k, r145a{l,r}-*.log. Job a79414f56314.

### 2026-12-28 23:01 UTC — zck c8497305b5ff matched all 601 generated IDs at K=2 with 600 requested across nine build/flag settings. Verified every CLI SHA against the files, including the clean stock binary. Joint C probe b8be49cd0445 on GPU 0 matched 824,180,736 words. Three Nsight Compute runs each confirmed 157 to 111 gate/up registers and 9,024,576 to 3,388,480 down load sectors. Synthetic 16-row down timings at 10 and 256 experts gave opposite signs. Evidence in results/microbench/qwen4-grouped.csv and results/ncu/qwen4-upstream-review-grouped.csv.

### 2026-12-28 22:59 UTC — Run memory, synchronization and race checks on both new C kernels from the final build. GPU 0 only. Filter the first 16 candidate launches at 9 rows and 10 routed experts, then 16 rows and 256 experts in build/upstream/pr-test-moe-<tool>-<skip>.log. Job 04fd508515f4.

### 2026-12-28 22:59 UTC — GPU 0 is free during GPU 1 CLI checks. Compare C joint output buffers in all 48 synthetic cases, then take three 16-launch Nsight Compute captures per kernel. Home Lab build/upstream/pr-test-moe* on 2e59141. Job b8be49cd0445.

### 2026-12-28 22:58 UTC — Compiling pr-test-moe on the exact 2e59141 headers, session 55582. Staged source d84e56f21fe2 matches the repository.

### 2026-12-28 22:58 UTC — D3 c96a8897afbb passed nine assertions on each of the five builds. With 9,016 long text tokens the other worker made four steps and matched 5/5 synthetic image-chat tokens. Both previously failing unmodified Mistral archive checks passed on repeat, with the rest of the suite in progress. The older bench/moe_rows_bench.cu on the host has a different SHA. Stage the tracked source under a new name to avoid overwriting it.

### 2026-12-28 22:52 UTC — Nsight profiles zppfull 69a071e24406 and ztpfull 03ed5fa23299 verified eight fixed shapes, 896 output IDs per mode and identical grid/block histograms for the two builds. No single-GPU specialization was observed. PP covered layers 0–20 and 21–39, 181,600 launches per build. TP had 453,728. The Nsight summary tables include both the candidate counts and all launches per device. Stock passed D3 with long text and image workers. Inspect per-head results before recording the suite.

### 2026-12-28 22:49 UTC — CPU session 3200 for pr-combined started. The running broker profile stays unchanged.

### 2026-12-28 22:49 UTC — Starting Home Lab build/upstream/cpu.sh for pr-combined. Per-target .cpu.log, .python.log and .flash.log files record the official CTest exclusions, model-free Python suite and non-Qwen build.

### 2026-12-28 22:49 UTC — zv410 aeefcf6a04b4 passed and the three final checks in results/workloads/qwen4/upstream-96-logits.csv cover 123,540 output IDs and complete FP32 rows. All 12 loads were free of archive pressure warnings. CPU session 55698 passed. Session 66279 failed only on integration Mistral5 layout tests 52 and 53, which kept just two entries under a simulated 128 GiB archive. Both test executables are byte-identical across all four builds and passed on every individual PR. At this point only the integration needs a repeat without a large archive workload.

### 2026-12-28 22:41 UTC — zv259 5126e2a389d7 matched 11,885 output IDs, logit rows and all cache offsets per arm with no pressure warnings. All three final PR heads passed the 78 CTests and 24 Python script exits and built both Flash-Next targets. The warning audit found no diagnostics on A's modified lines in either model build. The separate test integration is still running its CPU tests.

### 2026-12-28 22:36 UTC — zv145 (5f976f32c678) verified 38,000 IDs plus logit rows across four loads. The 410k/145k pairing avoided all below-margin warnings. GPU 0 ran A and B, GPU 1 stock and integration. Confirmed B and C each completed all 78 CPU tests and all 24 model-free script exits with 12 optional skip messages. No compiler warnings on modified lines in either branch.

### 2026-12-28 22:33 UTC — Sol and Terra separately found no objection to the new title. PATCH of the title field only on [QEngine #226](https://github.com/bpx03/QEngine/issues/226) succeeded at 22:33:21 UTC. A fresh GitHub read confirms “Qwen4 on one RTX 3090: opt-in SM86 kernels for faster prefill and decode”, byte-identical body, still open and zero comments. No PR or branch published.

### 2026-12-28 22:33 UTC — The owner clarified that the scope of #226 extends beyond long sessions. The old title conflated the realistic workload requested in #142 with the activation conditions of the kernels. Keep the recorded 96-turn experiment and GPU disclaimer in the body. Field check before editing confirms the expected liqlos issue, original title and last verified body.

### 2026-12-28 22:31 UTC — Rechecked the live #226 title and the maintainer's rationale in [#142](https://github.com/bpx03/QEngine/pull/142#issuecomment-8092508102). Long coding sessions describes the measured workload. Explain prefill and decode separately in all forthcoming evidence. The issue is still open with no comments. No public edit for a clarification question.

### 2026-12-28 22:28 UTC — Checkpoint e582754 includes the cleaned CUDA source and output evidence. In C's draft, quantified the synthetic down-kernel trade-off for the same 16-row shape with routing pools of 256 vs 10 experts. Both values come from results/microbench/qwen4-down.csv, separate from serving rates.

### 2026-12-28 22:27 UTC — Fresh fallback job e4b4478bfe42 matched 6,400 IDs, including 2,304 FP32 rows and the 8×K1 fixed-point down run. Confirmed both activation logs and all 14 library hashes. Final single-slot public output CSVs, updated fallback table, cubin checks and cleaned A patch form a checkpoint. Extracted and validated the replay ZIP. Both GPU and CPU work continues.

### 2026-12-28 22:25 UTC — Staged and shell-checked all 90 public load definitions for the timing jobs. Both workers in each group use the intended release IDs with the same case order. The eight-session replay also uses the final C and joint build. Only correctness jobs are running. Profiling and CLI checks precede all timed jobs in gpuq.

### 2026-12-28 22:25 UTC — Home Lab build/upstream/realq35* runs stock/off/on for the integration on GPU 0 and C on GPU 1. Nine loads per card, eight real K1 contexts in three 512-token waves, 6 GB archive. Verify 29 new tokens per cached follower, original IDs, lengths, draft counts and step shapes. Job 61377f536a29.

### 2026-12-28 22:25 UTC — Compare B on GPU 0 and integrated on GPU 1 on the shareable 410,477-token prompt. Use 512 fixed greedy tokens and the same n-gram placement per arm. Home Lab build/upstream/flongpub*. Job c4dcd3970dd8.

### 2026-12-28 22:25 UTC — Time A and B under the same ten public K0, K1 and forced K2 cases. Three rotations of before, off and on. Home Lab build/upstream/fmtpr*. Job b50d0384eb40.

### 2026-12-28 22:25 UTC — Time the single-slot K=0 path for A and B, both scalar and step_batch, 766 and 10,238 tokens. Three rotations per build state. Home Lab build/upstream/fsingle*. Job 338e3bf4b683.

### 2026-12-28 22:25 UTC — Compare C and the integration with default Qwen4 K cap, including public 4/8-session long and reused prefixes. Nine synchronized loads per GPU. Home Lab build/upstream/fstdcap*. Job 6a21dee01f4b.

### 2026-12-28 22:25 UTC — Alternate stock, disabled and enabled for C on GPU 1, full integration on GPU 0. Ten public cases, three rotations, forced explicit draft counts. Home Lab build/upstream/fcmpc*. Job f2b3422fdf75.

### 2026-12-28 22:25 UTC — Release public check 1f5127f91fe4 passed all 40 cases. Each public digest matched before and after the warning cleanup. A core f789713 also linked and matched 1,252 SM86 code and 1,496 constant sections against 909f6e2. Its warning audit needed the commit in the base repository, since this intermediate revision has no separate worktree. Zero diagnostics on new lines. Rebuilt the 87-file public ZIP and verified extraction.

### 2026-12-28 22:20 UTC — Combined the three previous output checks in ignored build/upstream/prev-96-logits.csv. Each of four arms covers exactly 915,401 uncached inputs, 30,885 ID/digest pairs and 96 turns. No timings from the logit checks enter the PR speed tables. Python script coverage and shared library digest verification passed for C. The D3 interpreter has torch, tokenizers, safetensors and numpy.

### 2026-12-28 22:19 UTC — CPU session 66279 for pr-step pr-combined started. The running broker profile stays unchanged.

### 2026-12-28 22:19 UTC — Starting Home Lab build/upstream/cpu.sh for pr-step pr-combined. Per-target .cpu.log, .python.log and .flash.log files record the official CTest exclusions, model-free Python suite and non-Qwen build.

### 2026-12-28 22:19 UTC — Started pr-core at f789713b3c in build/upstream, session 71491. Source manifest matches the local git archive. SSH build files use the existing <name>.build.log convention.

### 2026-12-28 22:19 UTC — vfinal410 7bd75f912075 passed 9,647 IDs, FP32 digests and prefix lengths per load despite trims of old snapshots in the first pair. All three older windows matched the frozen 30,885 rows per arm. Use the fresh cross-window runs for final evidence. C non-Qwen linkage passed. CPU logs show 12 optional SKIP lines per 24 successful scripts, including model assets and missing private tools.

### 2026-12-28 22:17 UTC — Verified the new CLI, D3, PP, TP and single-card wrappers with bash -n and checked the exact worker/arm map for all three new paired FP32 replays. Both new A and integrated heads link with no warnings on changed lines. The full CPU lane includes optional asset and private-oracle skips. C passed 78 CTests and its 24 Python script exits, shared engine linkage still in progress.

### 2026-12-28 22:16 UTC — Use Nsight Systems to check the individual, flag-off and combined dispatch on eight single-card workloads. Home Lab build/upstream/zsfull*. Job 1c9cdca3d7e4.

### 2026-12-28 22:16 UTC — Run the scalar K=0 CLI control with 10,238 public input tokens and 128 output IDs on GPU 1. Home Lab build/upstream/zcxcheck*. Job 08c443f861ba.

### 2026-12-28 22:16 UTC — Compare all generated IDs on the contributor K=2 deterministic runner. Request 600 tokens on GPU 1, five builds and nine switch states. Home Lab build/upstream/zck*. Job c8497305b5ff.

### 2026-12-28 22:16 UTC — Run the upstream d3 multi-worker check against stock and the three independent branches plus the integration. Home Lab build/upstream/zqwd3*. Job c96a8897afbb.

### 2026-12-28 22:16 UTC — Trace the final integration and stock in two-way sharded tensor parallel mode. Inspect both devices and compare eight requests. Home Lab build/upstream/ztpfull*. Job 03ed5fa23299.

### 2026-12-28 22:16 UTC — Trace the final integration and stock in two-stage pipeline parallel mode. Confirm all eight outputs, both stages and kernel counts. Home Lab build/upstream/zppfull*. Job 69a071e24406.

### 2026-12-28 22:16 UTC — Check the complete FP32 rows and exact IDs against the private stock digests for the updated one-line-cleanup builds. Independent processes on both cards, unchanged six GB archive and no system-prefix budget. 32 turns per process. GPU 0 145k paired with GPU 1 410k, zv410{l,r}-*.log. Job aeefcf6a04b4.

### 2026-12-28 22:16 UTC — Check the complete FP32 rows and exact IDs against the private stock digests for the updated one-line-cleanup builds. Independent processes on both cards, unchanged six GB archive and no system-prefix budget. 32 turns per process. GPU 0 259k paired with GPU 1 259k, zv259{l,r}-*.log. Job 5126e2a389d7.

### 2026-12-28 22:16 UTC — Check the complete FP32 rows and exact IDs against the private stock digests for the updated one-line-cleanup builds. Independent processes on both cards, unchanged six GB archive and no system-prefix budget. 32 turns per process. GPU 0 410k paired with GPU 1 145k, zv145{l,r}-*.log. Job 5f976f32c678.

### 2026-12-28 22:16 UTC — Check alternate state, KV, four splits and fixed down on the final pair of releases. Home Lab build/upstream/zguard*. Job e4b4478bfe42.

### 2026-12-28 22:16 UTC — Recheck four public FP32 shapes and release identities for the clean warning-free A and integration alongside B and stock. Home Lab build/upstream/zpublicbits*. Job 1f5127f91fe4.

### 2026-12-28 22:16 UTC — Integrated 8661d61 compiled. The warning cleanup preserved all 1,273 SM86 code and 1,519 constant sections vs 9a8c192. Stored the identical stock comparisons under the new build IDs in results/microbench/qwen4-sm86-sections.csv. The upstream CPU parser now verifies script names against Dockerfile (glimmer_close_unit has no test_ prefix). Record optional internal skips separately from successful script exits.

### 2026-12-28 22:14 UTC — Sol and Terra separately reviewed A a9cbf3c, B 4979e81, C 2e59141 and integration 8661d61. Neither found a source blocker. Clarified the one-row K=0 HC condition, segmented selector, Linux page-size threshold and multi-warp floating down path in the draft descriptions. Final text and timings still need both reviews.

### 2026-12-28 22:14 UTC — Terra reviewed each final branch and their integration at 8661d61. No new blocker and the SM86 caveat matches the code. In the 410k+410k correctness run archive pressure retrimmed inactive snapshots near the 8 GB margin even with FLASH_PREFIX_GB=0. Pairing two stock 410k workers would require an additional ~2 GB for offloaded weights. Change the paired schedule to preserve the full cache budget without changing pressure settings or token checks. Timing stays separate from this readback run.

### 2026-12-28 22:13 UTC — Final A at a9cbf3c linked successfully. Warning audit found zero diagnostics on modified lines. Compared all 1,258 SM86 text and 1,502 constant sections to de316cc with no differences. Sent Sol and Terra the exact final three heads and integration for separate updated code verdicts. Title and benchmark review follows the measurements.

### 2026-12-28 22:11 UTC — Started pr-combined at 8661d6171e in build/upstream, session 17786. Source manifest matches the local git archive. SSH build files use the existing <name>.build.log convention.

### 2026-12-28 22:11 UTC — vfinal259 e87ed6e62277 completed all 32 turns per load. Stock, A, B and integrated matched 11,885 output IDs, cached lengths and full FP32 rows per load. See build/upstream/vfinal259{l,r}.csv. These are correctness checks on the previous warning-producing builds.

### 2026-12-28 22:10 UTC — The three updated patch files applied in all six orders and produced the same 84ed28a98588 tree. Rebuilt and verified qengine-sm86-qwen4.bundle (438e4afb9b06) on a repository containing only the pristine 6c62e6df base. Found a GPU-index mismatch in the cancelled scalar launch script. The replacement checks GPU 1 to match its reservation.

### 2026-12-28 22:08 UTC — Home Lab pr-combined and pr-core sources verified against their git archives, configured for SM86. Cancelled only our six queued, unstarted probes using the superseded A or integrated library (fppfull, ftpfull, fqwd3, fck, fcxcheck and fsfull). All six confirmed cancelled while queued. No running checks were interrupted.

### 2026-12-28 22:07 UTC — Started pr-step at a9cbf3c14a in build/upstream, session 67823. Source manifest matches the local git archive. SSH build files use the existing <name>.build.log convention.

### 2026-12-28 22:07 UTC — The pr-step source manifest (1,143 files) passed. The post-configure check looked for qe_build.txt too early. CMakeLists.txt generates it at build time. Configure succeeded and CMakeCache.txt has the right QE_GIT_HASH. Check both after linking.

### 2026-12-28 22:07 UTC — A now has two commits f789713 and a9cbf3c on perf/qwen4-sm86-step. Integration 8661d61 on test/qwen4-sm86-combined includes unchanged B and C. Each differs from the previous build at the same level by one deleted line. The previous branches are intact. No Git history rewritten.

### 2026-12-28 22:06 UTC — vfinal145 (9cdddc123443) passed 9,353 output IDs and full vocabulary rows in each of four loads. The 145k placement differed by card. The first warning audit assumed all four Flash-Next logs already existed. Scanning only completed targets located one new CUDA warning, #177-D for unsigned packed[4] in attention_qsa_cohort.cuh:74. No other changed line triggered a warning. Keep these raw validation logs in build/upstream, verify the clean builds on the same inputs.

### 2026-12-28 22:02 UTC — A passed all 78 CPU tests and all 24 Python scripts from the upstream Dockerfile. Both Flash-Next targets linked. Added exact public case order, native K cap and output controls in the upstream README. All 11 shell excerpts passed bash -n. At 145k both workers reached turn 29 of the first pair.

### 2026-12-28 22:00 UTC — Public b29487e3d743 passed on both cards. All four public cases in each stock, branch off/on and integrated off/on load matched by digest, prefix, step shape and release library. Each tested load covered 1,536 rows. Two cards checked 12,288 candidate rows plus 3,072 originals. Evidence in results/workloads/qwen4/upstream-{decode,context}-logits-final.csv. Exclude readback from speed tests.

### 2026-12-28 22:00 UTC — Home Lab build/upstream/history-solo96.py matches replay/session_replay.py (ad9a3810d4a2). The standalone wrapper passed bash -n. It uses the original greedy settings and a fresh temporary HOME and asserts an unshared table and the default prefix reserve. GPU trials have not started on this wrapper yet.

### 2026-12-28 21:59 UTC — Comparing wrappers found an older replay/session_replay.py in the Home Lab working directory. It lacks the new sweep and digest options. The existing paired history-96.py differs from the tracked runner only by two rendezvous, and decode.py and sweep.py match byte for byte. Use a new standalone copy under the existing build directory to keep both trials on the same source.

### 2026-12-28 21:58 UTC — Verified the 85-file reproduction ZIP from a fresh extraction. Public fixture and 410,477-token digest, imports, internal links and patch application passed. Saved NCU profiles, SM86 binary comparisons, 410k archive timings and runtime controls together. No change to the public issue or QEngine branches.

### 2026-12-28 21:57 UTC — Guard control 5ddbd42aa370 finished on both Home Lab GPUs. The release integration avoided A and B under KV4, A under FP32 state or four decode splits. All 6,400 output IDs, examined FP32 rows, cache prefixes, draft counts and step shapes matched stock including the C fixed-down run. See results/workloads/qwen4/upstream-fallback.csv. The other GPU checks are still pending.

### 2026-12-28 21:54 UTC — Trace all three candidates separately and jointly on GPU 1 with stock and disabled controls. Check kernel counts in 8 request shapes. Home Lab build/upstream/fsfull*. Job cb9f8dd4bad7.

### 2026-12-28 21:54 UTC — Negative control K=0 runner with a 10,238-token prompt. Seven builds or switch states on GPU 1. Home Lab build/upstream/fcxcheck*. Job b3c9d160c346.

### 2026-12-28 21:54 UTC — Contributing guide K=2 runner comparison with deterministic decoding, 600 requested output tokens and 766 input IDs. Nine builds or switch states. Home Lab build/upstream/fck*. Job 6b7213ac809b.

### 2026-12-28 21:54 UTC — Run upstream tests/test_mm_tables.py d3 on stock and all four candidate builds, including both TP rank and CP worker per card. Home Lab build/upstream/fqwd3*. Job 4eed8e101f37.

### 2026-12-28 21:53 UTC — Probes b2f34eb87162 and c08b94c4a833 on the final A/B sources passed 33 router, 230 selector and both 48-layer HC checks. All twelve sanitizer logs clean. Three captures per case in results/ncu/qwen4-upstream-review-{decode,context}.csv. Median router 9.024 to 7.328 us, 320-row selector read 656.9 vs 133.7 MB. The final router changed the warm input ordering delta to 6.35 vs 6.16 us per pair.

### 2026-12-28 21:52 UTC — bp410 df2a587aa458 passed all 29,136 output IDs and cached lengths. On GPU 1 page preparation cut the first archive sync 2195 to 732 ms, first follow-up TTFT 2379 to 914 ms, six-turn prefill 9251 to 9564 tok/s. On GPU 0 overall prefill rose 0.87%. No detectable decode improvement. See results/workloads/qwen4/upstream-archive410.csv.

### 2026-12-28 21:51 UTC — Ten of twelve 410k loads reached all six turns without a cache-length failure. The last pair is in progress. The reproducibility archive and draft text have uncommitted measurement updates. Preserve the unrelated Glimmer files.

### 2026-12-28 21:50 UTC — Compiled and source-checked de316cc, 4979e81, 2e59141 and 9a8c192. The exact ELF comparison is in results/microbench/qwen4-sm86-sections.csv. A and the integration restored the native index preparation and router code. One or two untouched DeltaNet sections still differ. Added reproduction commands to the existing patch README. All 11 shell snippets parse. Local test suite 18/18 and mock 410,477-token input passed.

### 2026-12-28 21:49 UTC — Check all 410k FP32 rows. Pair stock on GPU 1 with B on GPU 0, then integrated with A, to avoid simultaneous large expert spill. 6 GB archive, separate system-prefix budget zero as in both shorter windows. 32 turns per load at 410k, vfinal410{l,r}-*.log. Job 7bd75f912075.

### 2026-12-28 21:48 UTC — Full FP32 logit verification on named clean tips against private stock hashes. GPU 0 A and B, GPU 1 stock and combined, separate from timings. 32 turns per load at 259k, vfinal259{l,r}-*.log. Job e87ed6e62277.

### 2026-12-28 21:48 UTC — Full FP32 logit verification on named clean tips against private stock hashes. GPU 0 A and B, GPU 1 stock and combined, separate from timings. 32 turns per load at 145k, vfinal145{l,r}-*.log. Job 9cdddc123443.

### 2026-12-28 21:48 UTC — FP32 and ID comparison across four public cases on GPU 0 for A, GPU 1 for B, with both integrated controls on both. Match all logits and prefill prefixes. Home Lab build/upstream/fpublicbits*. Job b29487e3d743.

### 2026-12-28 21:48 UTC — Profile sharded TP on both 3090s against stock. Match eight request shapes and check both ranks for inactive SM86 specializations. Home Lab build/upstream/ftpfull*. Job 175000e47ac6.

### 2026-12-28 21:48 UTC — Profile forced two-stage PP on both 3090s in Nsight Systems. Compare clean to all flags on. Count actual kernels and compare deterministic outputs for eight batch shapes. Home Lab build/upstream/fppfull*. Job 4e27c8834803.

### 2026-12-28 21:47 UTC — CPU session 55698 for pr-decode pr-grouped pr-context pr-integrated started. The running broker profile stays unchanged.

### 2026-12-28 21:47 UTC — Starting Home Lab build/upstream/cpu.sh for pr-decode pr-grouped pr-context pr-integrated. Per-target .cpu.log, .python.log and .flash.log files record the official CTest exclusions, model-free Python suite and non-Qwen build.

### 2026-12-28 21:46 UTC — Test unsupported settings against stock on the same hardware and weights. K0 FP32 logits at KV4, FP32 state or four splits, plus 8-session K1 fixed-point MoE down ID checks in build/upstream/guardbits*. Job 5ddbd42aa370.

### 2026-12-28 21:46 UTC — Recheck the submitted B selector source against 230 cases and three sanitizers. Capture segmented, grid, stock and sample three times each under build/upstream/{pr-test-index*,prncub-*}. Job c08b94c4a833.

### 2026-12-28 21:46 UTC — Recheck HC and router from the exact A branch, both injection states and two launch orders. Compute Sanitizer and three Nsight Compute captures per probe under build/upstream/{pr-test-*,prncua-*}. Job b2f34eb87162.

### 2026-12-28 21:45 UTC — Launched clean-source probe compilation in session 88536. The final candidate files are under Home Lab build/upstream/pr-test-*. No GPU commands outside gpuq.

### 2026-12-28 21:45 UTC — pr-grouped at 2e59141 and both new binaries verified. Two earlier probe source names existed on Home Lab so the transfer used separate pr-test-*.cu names. All three input hashes match the local bench files. The old builds are controls only.

### 2026-12-28 21:43 UTC — Started pr-context at 4979e81d3e on Home Lab, session 98232. No changes to the active libraries.

### 2026-12-28 21:43 UTC — The first 410k pair completed six turns on each card without eviction from memory pressure. Both used a 6 GB archive plus zero system-prefix reserve. The pr-decode binaries match de316cc and the library SHA-256 starts 9d96c2f687c1.

### 2026-12-28 21:43 UTC — Generated the local reproduction ZIP from an allowlist. Verified its public prompt fixture, standalone imports, links and application of all candidate and control patches after extraction. The user-approved scope clarification is present in #226, the three proposed descriptions and every setting row. Git bundle verification passed in a repository containing only the release.

### 2026-12-28 21:42 UTC — sp6 d5290fc544e5 passed all prefix and token checks. On GPU 1 static HC with the revised router moved median decode 200.62 to 203.71 tok/s over order alone. On GPU 0 isolated B moved first sync 919.0 to 680.7 ms and second TTFT 1,036 to 799 ms. Six-turn prefill rose 4.2%, total time fell 2.1%. Both comparisons used three rotations. See results/workloads/qwen4/upstream-order.csv. First A commit 909f6e2 source and binaries verified.

### 2026-12-28 21:41 UTC — Started pr-integrated at 9a8c192714 on Home Lab, session 24377. No changes to the active libraries.

### 2026-12-28 21:41 UTC — Coverage labels and code are now frozen in the four local branches pending the 410k check and final reviews. The isolated first-commit comparison builds from 909f6e2 and 99a9598 independently of the new docs.

### 2026-12-28 21:41 UTC — Cancelled only the pending cmpc 7ff08dee7c5c and stdcap e419061d66c7 controls before launch. They used cefd11d and f6a80f7. Use the same input scripts and order on exact hardware-labelled builds to avoid duplicate runs. Compiles remain in build/upstream with dedicated output names.

### 2026-12-28 21:40 UTC — Started pr-grouped at 2e59141bbd on Home Lab, session 63320. No changes to the active libraries.

### 2026-12-28 21:40 UTC — The exported A, B and C patches apply in every order and match 9a8c192 tree fec38018d2ed. Verified the local bundle from a bare repository containing only the base with fsck, ref IDs and patch trees. The three draft bodies now explicitly describe CC 8.6 eligibility and testing only on RTX 3090. Previous A 8c01abb also built the shared Flash-Next targets.

### 2026-12-28 21:39 UTC — Started pr-decode at de316cc0bb on Home Lab, session 31282. No changes to the active libraries.

### 2026-12-28 21:39 UTC — Added the CC 8.6 activation and tested-only-on-RTX-3090 note in all four setting rows. A, B and C have the same non-document sources as f18e412, ffe6226 and cefd11d. Integration 9a8c1927 matches 834f9eb outside docs/advanced.md. Previous A candidate passed 78 CPU and 24 Python tests, shared Flash-Next build still pending.

### 2026-12-28 21:38 UTC — Confirmed edit of bpx03/QEngine#226 at 21:38:06 UTC. Removing only the added GPU coverage paragraph reproduces the previous body byte for byte. Title, state and comment count are unchanged. No PR or branch published.

### 2026-12-28 21:38 UTC — The owner requested explicit SM86 vs RTX 3090 coverage. Re-read the original public issue owned by liqlos, still open with zero comments. QEngine uses cudaGetDeviceProperties in all three proposals. NVIDIA lists other CC 8.6 GPUs at https://developer.nvidia.com/cuda-gpus. The intended issue change concerns only validation scope.

### 2026-12-28 21:37 UTC — Started split-core at 909f6e2e38 on Home Lab, session 22666. No changes to the active libraries.

### 2026-12-28 21:37 UTC — SM86 comparison on f18e412 verified native k_idx_prep_b .text restored, leaving 1,239/1,240 stock code sections identical after symbol normalization. The one different section is the untouched dn_core2_seg_kernel<8>. Home Lab nvidia-smi confirms both cards RTX 3090 24 GiB, PCI device 0x220410DE, CC 8.6. QEngine reads product names in load_probe.cu and compares model/SM count/VRAM during PP calibration. A, B and C opt in by architecture, model layout and workload. State hardware limits in each draft.

### 2026-12-28 21:35 UTC — order6 d06b0ef649d8 completed. The 18 loads matched 28,296 IDs and prefix lengths. Submission order alone moved median six-turn GPU 1 decode from 187.00 to 200.12 tok/s and GPU 0 from 186.14 to 198.85. The dynamic pending branch lost 1% against order alone. See build/upstream/order6{l,r}.csv. sp6 started.

### 2026-12-28 21:34 UTC — Started model-split at 834f9eb84d on Home Lab, session 21363. No changes to the active libraries.

### 2026-12-28 21:34 UTC — Both Sol 6.2 and Terra 6.1 reviewed the compile-time split and preserved stream/event order. The current local A experiment is 909f6e2 then f18e412. Model-split has only the split delta against the verified e80f140. Build to build/upstream/model-split on Home Lab, inspect model-split.build.log before retrying.

### 2026-12-28 21:32 UTC — Started decode-split at f18e4126ac on Home Lab, session 96191. No changes to the active libraries.

### 2026-12-28 21:32 UTC — The ELF comparison found the native router instructions intact, while k_idx_prep_b grew from 10,752 to 14,080 bytes even with the flag off. Its block-count branch also compiled into Flash-Next. Test a compile-time split so other modes keep the release loop. Two untouched DeltaNet kernels can vary with the build, so no blanket binary identity claim.

### 2026-12-28 21:29 UTC — Started model-final at e80f14070f on Home Lab, session 2535. No changes to the active libraries.

### 2026-12-28 21:29 UTC — Home Lab context-final at ffe6226 compiled successfully. Verified the changed source bytes, build identifier and SHA-256 of the shared library plus CLI. The last B commit remains conditional on timings.

### 2026-12-28 21:26 UTC — Started context-final at ffe6226afd on Home Lab, session 17134. No changes to the active libraries.

### 2026-12-28 21:26 UTC — The clean B tip differs from 68ab242 only by its advanced.md explanation. The three changes applied onto A in model-final e80f140 without conflicts. Against c36d663 the only changes are the optional archive commit. Keep ffe6226 out of the patch export until sp6 and bp410 confirm it.

### 2026-12-28 21:26 UTC — vpages 102b62ed08ef verified 6,288 full FP32 rows on 4 loads, all output IDs and prefixes. Archive checks enabled with pageable destinations, no checksum or non-finite diagnostics. See results/workloads/qwen4/upstream-archive.csv. Stock and each flag still require final-head comparisons.

### 2026-12-28 21:24 UTC — Launched the stock QEngine CPU protocol for A. Results go to build/upstream/decode-final.{cpu,python,flash}.log, session 25780.

### 2026-12-28 21:24 UTC — A qflash_q35 and flash_run_q35 completed from 8c01abb. Verified build IDs and changed source bytes against the local tree. Start the upstream CPU suite with three low-priority workers.

### 2026-12-28 21:23 UTC — Verified 6/6 patch orders with A 8c01abb against c36d663 tree 1c1366ea121a. Recorded static HC probes, Nsight traces and the two-window pilot in docs/QENGINE-271.md. touch6 passed 18,864 IDs. On GPU 1 the lab-only page-preparation toggle changed second-request TTFT from a median of 933 to 357 ms. Check the portable B path separately.

### 2026-12-28 21:21 UTC — Measure 410k admission and restore cost, 6 GB archive with separate system prefix budget disabled for simultaneous replicas, same B with and without first-touch. Check cached lengths against every golden turn. 6 turns per load at 410k, bp410{l,r}-*.log. Job df2a587aa458.

### 2026-12-28 21:21 UTC — Started decode-final at 8c01abbb98 on Home Lab, session 15584. No changes to the active libraries.

### 2026-12-28 21:21 UTC — Nsight Systems trs shows 392 us/step for static HC, 98 us of router and no exposed shared projection. Both HC states passed memcheck, racecheck and synccheck. Created A 8c01abb from fb6ab3a. Cancelled only unstarted runs tied to the superseded builds. Retain cmpc and stdcap for C. w410x hit host memory pressure at 7.7 GB available vs an 8 GB margin and evicted the live prefix. Keep the full 6 GB archive, disable unused system prefix reservation in concurrent history trials and run reference single-card controls with the original settings.

### 2026-12-28 21:19 UTC — Compare c36d663 against pure launch order and Linux host paging against unchanged B in separate jobs. 6 turns per load at 145k, sp6{l,r}-*.log. Job d5290fc544e5.

### 2026-12-28 21:19 UTC — Verify 6 turns of all FP32 rows with FLASH_ARCHIVE_PINNED=0, FLASH_SLOT_LOG=1, FLASH_ARCHIVE_CHECK=1, including pageable save/restore. Home Lab build/upstream/vpages{l,r}-*.log. 6 turns per load at 145k, vpages{l,r}-*.log. Job 102b62ed08ef.

### 2026-12-28 21:19 UTC — The w410x pilot stopped in the integrated arm on GPU 0 at turn 2 with a different cache hit. Do not accept this pair. HC static validation and its trace exited successfully. Verified both binaries of 68ab242 against the expected sources and build ID.

### 2026-12-28 21:15 UTC — GPU 1 static-abc.sqlite will show whether c36d663 restores the HC down critical path. Compile 62699 succeeded, SHA-256 1a23b2256773. GPU 0 runs the matching Nsight Compute controls. Job 120401642380.

### 2026-12-28 21:13 UTC — Check compile-time HC down, kernel counters and two 48-layer cases on Home Lab GPU 0 at build/upstream/hcstatic-*.log and rev5-*.csv. Probe compile session 66061 passed. Job 1b51f467a3d5.

### 2026-12-28 21:13 UTC — Started context-pages at 68ab2429d4 on Home Lab, session 33492. No changes to the active libraries.

### 2026-12-28 21:13 UTC — Prepared a 13-line hypothesis for B. Before a complete D2H transfer, prepare only large unpinned destinations on Linux, with an eligible SM86 one-slot no-draft worker. Pinned buffers, restores, PP, TP shards and other checkpoints keep their original route. The isolated lab experiment is queued.

### 2026-12-28 21:12 UTC — Extended the existing QEngine report with the scheduling, election and early-layer HC measurements. Compiling a static candidate (c36d663) + probe 66061 in build/upstream. Only this version and the ordering control should be compared if its common cubin is preserved.

### 2026-12-28 21:11 UTC — Started route-static at c36d663906 on Home Lab, session 62699. No changes to the active libraries.

### 2026-12-28 21:11 UTC — db91e6f43c68 measured 9.024 / 8.448 / 7.328 / 6.400 µs NCU router times (native, previous, threshold, warp jobs). Corrected the parser for NCU's numeric Device and CC columns. 4cc6f3c921b9 restored 10,080 packed projections and 1,344 W8, with the shared expert fully overlapped. A runtime null test in a418003 raised HC-down coverage from 380 to 520 µs per step. Test compile-time specialization, preserving the common kernel.

### 2026-12-28 21:10 UTC — 69e1b140515c checked all 1,572 FP32 vocabulary row digests and greedy output IDs per arm for 8eb5913 and a418003, with stock prompt and cache lengths. See results/workloads/qwen4/upstream-route-logits.csv. The timing run can proceed.

### 2026-12-28 21:10 UTC — Capture 145k/112 decode steps for a418003 in Home Lab build/upstream/fastord-abc.sqlite. Verify the GDN and W8 counts and exposed routing time. Job 4cc6f3c921b9.

### 2026-12-28 21:09 UTC — Nsight Compute 3 repetitions each of 5 router and 3 HC variants. Save raw reports in Home Lab build/upstream/rev4-* and extract the selected SM86 counters on success. Job db91e6f43c68.

### 2026-12-28 21:09 UTC — Converted g2 and g4 synthetic logs to results/microbench/qwen4-route-graph.csv. Both pending and initial HC inputs passed 48-layer checks with identical output bytes and projection fragments. See results/microbench/qwen4-hc-packed.csv.

### 2026-12-28 21:08 UTC — Nsight Systems 30868bf46141 traced the identical model with launch order alone reversed. Per-step exposed time fell 520.1 to 147.4 µs for the router and 140.7 to 0.2 µs for shared work. Counter data in results/nsys/qwen4-upstream-port.csv. GPU 0 85c8373d39fc repeated successfully with 33 cases per variant, both stream orders, no sanitizer issues.

### 2026-12-28 21:08 UTC — Home Lab 11371b0d2089 passed. f24354c694a7 returned 1 even with 66 PASS per arm and complete graph rows, rerun without the shell exit wrapper plus sanitizer on GPU 0. be7aa42ae171 matched pending and fresh residuals, packed fragments and all three sanitizers at build/upstream/hcx1-*.log. Job 85c8373d39fc.

### 2026-12-28 21:07 UTC — Home Lab ebf41bae42b4 passed all 95,080 ID checks with identical cache lengths at 259k. GPU 1 stock/off/on/lab decoded 144.48/142.21/181.65/200.86 tok/s, prefill 7,265/7,102/9,092/9,441. Residency was 35,658/35,653/39,986/40,583. GPU 0 decoded 140.30/138.35/180.61/200.95. 85c9303 committed CLI and trace controls.

### 2026-12-28 21:07 UTC — Time the order-only and extended variants of A using the same integrated source and native path. Run all nine fresh processes with matched barriers after the FP32 audit. 6 turns per load at 145k, order6{l,r}-*.log. Job d06b0ef649d8.

### 2026-12-28 21:07 UTC — Recorded the K=2 and scalar K=0 CLI controls and f6a80f7 Nsight Systems trace in docs/QENGINE-271.md. The early K=2 control is named upstream-routing-cli.csv to keep it apart from the eventual submission heads.

### 2026-12-28 21:06 UTC — Dry-run package build/upstream/qengine-sm86-repro.zip contains 72 public files. Verified the frozen public prompt, standalone imports, local README links, all seven standalone diffs and the two-stage grouped control after extraction. Rebuild from the allowlist when the PR evidence changes.

### 2026-12-28 21:05 UTC — Validate newly enabled W8 packing and the route-first builds on fresh engines against full output IDs and FP32 hashes. 6 turns per load at 145k, vord{l,r}-*.log. Job 69e1b140515c.

### 2026-12-28 21:05 UTC — Build session 16524 verified fast-ordered a418003 and abf817baa23a. Isolate the ordering by itself at 8eb5913. Per-token reference covers 248,320 FP32 values per generated token. Continue both GPU pilots.

### 2026-12-28 21:03 UTC — Built hcx1 from a418003. Check both joined-HC entry states, packed projection layout and sanitizer probes at build/upstream/hcx1-{pending,fresh}*.log on GPU 0 while GPU 1 traces. Job be7aa42ae171.

### 2026-12-28 21:03 UTC — Edited bench/qwen4_joined_bench.cu to check the packed fragment order and non-pending case. Compiling on Home Lab under build/upstream/hcx1. The 259k on/stock pilots completed their second load. Continue through both controls.

### 2026-12-28 21:02 UTC — All three probe binaries compiled (65797). Check 33 cases per variant plus 40-pair replay on GPU 0 while GPU 1 traces. Home Lab build/upstream/g3-*.log. Job f24354c694a7.

### 2026-12-28 21:01 UTC — Started fast-ordered at a418003113 on Home Lab, session 16524. No changes to the active libraries.

### 2026-12-28 21:01 UTC — Identified two GDN inputs per token for which the port uses the native W8 projection. They have no pending output. Candidate badb8f9 lets HC copy the original residual and still produce the packed input. Keep it out of the review branch until it passes.

### 2026-12-28 21:01 UTC — Expanded router probe compile 87233 needed math_constants.h for CUDA infinity and NaN. Included it explicitly. Compile and run all three maps per case, including missing shared experts, mixed index residency, tagged cold pointers and counters.

### 2026-12-28 21:00 UTC — Check the 145k router-first CUDA graph in isolation with unchanged kernels. Home Lab GPU 1 build/upstream/ordered-abc.log and .sqlite. Job 30868bf46141.

### 2026-12-28 21:00 UTC — Home Lab 66918 built order-combined at 8eb5913, .so SHA-256 7cfd4625a647, source hashes matched. Both 259k controls remain active. Expanded the synthetic router suite to include cold map touch counts, sparse shared groups and nonfinite scales.

### 2026-12-28 20:59 UTC — Test whether native page preparation accounts for the unprofiled lab control gap, switching only FLASH_SM86_TOUCH between 0 and 6. 6 turns per load at 145k, touch6{l,r}-*.log. Job 954ca30a6805.

### 2026-12-28 20:59 UTC — GPU 1 turn 2 came to 1,318 ms in the port vs 459 ms in the lab on 279 new tokens. The archive allocation changes in the lab are absent from B. The host work includes first-write faults. Isolate it before considering any port.

### 2026-12-28 20:58 UTC — Compare order, counter, threshold and job construction on the same GPU. Verify against split routing on all seven inputs. Record build/upstream/g2-*.log on Home Lab GPU 0. No new model load. Job 11371b0d2089.

### 2026-12-28 20:57 UTC — Home Lab 195271f4f448 passed 9×601 CLI IDs at K=2 across stock, A, B, C and all. c4c550ebed4c passed 7×128 at K=0, 10,238 input tokens. Results in results/workloads/qwen4/upstream-{final,scalar}-cli.csv. B Flash-Next also built. The temporary threshold variant tests one tie count after election on the active path.

### 2026-12-28 20:56 UTC — Started order-combined at 8eb5913dc5 on Home Lab, session 66918. No changes to the active libraries.

### 2026-12-28 20:56 UTC — Home Lab d8f1a7897295 confirmed the launch-order effect in a pair of native captured streams: 10.33 to 7.32 µs with identical kernels, two passes per order on GPU 0. One acq_rel per block reduced the router-first pair to 7.04 µs. Test the ordering alone first on the full integration.

### 2026-12-28 20:55 UTC — Check paired router/shared launch order with native and device-scoped publication. Home Lab GPU 0 build/upstream/g1-*.log. K0 scalar CLI c4c550ebed4c matched 7 × 128 output IDs. Job d8f1a7897295.

### 2026-12-28 20:55 UTC — A shared Flash-Next targets also passed. 72811 complete. Added a paired version of bench/qwen4_route_bench.cu for twin-stream graph timing. Temporary route-fence substitutes one device acquire-release counter for the redundant device fences after each tile.

### 2026-12-28 20:54 UTC — First prompt 144,999 tokens took 13.168 vs 13.041 s for integration/lab on GPU 1. Most of the prompt time difference was on subsequent turns. B passed all 24 Python tests. Both CLI jobs run concurrently.

### 2026-12-28 20:52 UTC — Home Lab 78991ce5e591 traced the final integration (latest-abc.sqlite). Shared precompute was exposed for 141 µs/step and routing 520 µs vs 1 and 46 in haul-lab. Confirmed a reversal in CUDA graph order. Test a route-first launch. A passed 78 CPU units and 24 Python scripts, B passed 78 CPU units.

### 2026-12-28 20:51 UTC — Home Lab 93be9bcd6209 passed all 74,824 ID comparisons across two 32-turn pilots per setting. GPU 1 stock/off/on/lab decoded 149.62/153.04/185.36/206.83 tok/s. GPU 0 149.37/152.8/184.39/205.55. A 10% gap remains at full residency. Inspect final graph nodes and correlate with costs before committing to the timing matrix.

### 2026-12-28 20:49 UTC — Capture 145k first-turn NVTX and CUDA graph nodes for the final 3865d526e9e2 tree. Store latest-abc.sqlite and .log on Home Lab. Compare existing haul-stock and haul-lab captures. Job 78991ce5e591.

### 2026-12-28 20:49 UTC — SM86 .text sections match the isolated builds byte for byte for single-row QSA tiles and merge, both joined HC kernels, and retained KV staging. Compared native .so files with tools/hardware/compare_cubin.py on Home Lab.

### 2026-12-28 20:49 UTC — The first 32-turn stock, disabled and enabled replays finished both paired loads. Waiting for the lab control. CPU 21217 finished. First-pass Sol and Terra findings are in the review queue for final texts and speed tables.

### 2026-12-28 20:45 UTC — Public410 smoke matched 410,477 prompt and 512 generated positions, the chat control tokens and input digest. All eight local replay tests passed. Cross-mode logits and outputs matched for each edge case in addition to within-mode comparisons. CPU checks 72811 and 94847 continue. No PRs published.

### 2026-12-28 20:43 UTC — Single-row CLI with 10,238 public IDs in a 150,528-token context at K=0. Test the actual compact split-buffer layout and the non-batched selector. Check cxcheck-*.log. Job c4c550ebed4c.

### 2026-12-28 20:43 UTC — Canonical Qwen4 CLI comparison of 766 public input IDs and 600 requested tokens at K=2. Check ck-*.log and generated lines against current stock. Job 195271f4f448.

### 2026-12-28 20:42 UTC — Both first commits fb6ab3a and 99a9598 built with matching source hashes. 29 prompt cuts × 3 builds × graph/eager passed ffe873deffca, 1,392 generated positions including controls. New public410 reproduces the longest input length with public fixture bodies. Mock outputs and special-token order checked. Frozen input SHA-256 6babcf1918d620a8792074a0f2927b713ef2c48c6de790089ad4838df7a29732.

### 2026-12-28 20:42 UTC — Reproducible synthetic 410,477-token prefill plus 512 fixed output tokens from eight public source excerpts. No private inputs. Fresh rotations of B vs its own baseline and integration vs its own baseline at published{l,r}*.jsonl. Job f020d7be32e8.

### 2026-12-28 20:39 UTC — Full FP32 target-row hashes against the private native reference. A/B on GPU0, clean/integration on GPU1. 32 turns per load at 410k, v410{l,r}-*.log. Job c522509fcbb4.

### 2026-12-28 20:39 UTC — Full FP32 target-row hashes against the private native reference. A/B on GPU0, clean/integration on GPU1. 32 turns per load at 259k, v259{l,r}-*.log. Job 28b076c19514.

### 2026-12-28 20:39 UTC — Full FP32 target-row hashes against the private native reference. A/B on GPU0, clean/integration on GPU1. 32 turns per load at 145k, v145{l,r}-*.log. Job 48d708524a0a.

### 2026-12-28 20:39 UTC — First joint comparison against laboratory and clean at the longest context. 32 turns per load at 410k, w410x{l,r}-*.log. Job df0deab4b17e.

### 2026-12-28 20:39 UTC — First joint comparison against clean, disabled and lab. 32 turns per load at 259k, w259x{l,r}-*.log. Job ebf41bae42b4.

### 2026-12-28 20:39 UTC — 0eba10c2da8b compared 6,288 output IDs and full rows of 248,320 FP32 logits over the first six turns on A, B and integration (both GPUs) against the immutable reference. All matched, including prompt and cache lengths. Upstream-review-logits-{l,r}.csv holds audit counts. Ignore throughput with vocabulary readback.

### 2026-12-28 20:37 UTC — 9daa59b contains the combined patches and draft text. 78363c1a7529 verified 129,024 C-series IDs, drafts, prefixes, shapes and 13,824 isolate IDs. C 8×K1 median full-step latency 15.96 → 15.03 ms but total 923.8 → 904.7 tok/s under CPU contention, including a 12.4% loss on inactive K=0. Recheck matched workloads and keep both series. CUBIN compare on Home Lab found changed upstream DeltaNet codegen in independent builds. A also changes k_idx_prep_b and templates the native router. Check flag-off performance directly.

### 2026-12-28 20:37 UTC — Repeat the full C rotation with an equal workload on the other device, after CPU builds. Earlier gc rotations are retained as a noisy screen. Record cmpcl/r*.jsonl including all ten cases, no timing filter. Job 7ff08dee7c5c.

### 2026-12-28 20:36 UTC — Capture graph dispatch for stock and all opt-in combinations on one card at sfull-*.sqlite. Verify output hashes and graph nodes. Job c7542420ebc1.

### 2026-12-28 20:36 UTC — Run QEngine tests/test_mm_tables.py d3 on both cards with stock, A, B, C and the integration. Check qwd3-*.log. Job ce80b5ca4578.

### 2026-12-28 20:36 UTC — Nsight Systems capture on both 3090s, sharded TP, stock and all flags. Check tpfull-{stock,abc}.{log,sqlite} for IDs and both device streams. Job fa46e102f222.

### 2026-12-28 20:36 UTC — Nsight Systems capture on both 3090s, PP, stock and all flags, eight shapes. Inspect ppfull-{stock,abc}.{log,sqlite} and both device streams. Job 83a24bc09d8c.

### 2026-12-28 20:35 UTC — Separate one-slot K=0 timings on public 766/10238-token prompts with direct and batched paths. Check singlel/r*.jsonl against the public reference. Job 010b8d06ea10.

### 2026-12-28 20:35 UTC — Individual final A and B against stock on 1/4/8 sessions with explicit K and long single-context controls. Compare mtprl/mtprr logs within each card only. Job e7fbbd1f69d1.

### 2026-12-28 20:35 UTC — Public 1,536-row reference per load via stock, A or B off/on and integration off/on on both cards. Keep qb/qa logs and timing comparisons separate. QA via qabits-*.jsonl and qbbits-*.jsonl. Job a434b79c029c.

### 2026-12-28 20:34 UTC — First 32-turn 145k window on both cards. Rotate stock, integration disabled/enabled and prior laboratory arm. All three sets of private reference digest lengths verified. Check w145x{l,r}-*.log for 32 turns, fixed input and cache hits. Job 93be9bcd6209.

### 2026-12-28 20:33 UTC — Native default draft cap on GPU1 C and GPU0 integration, 9 fresh loads × 8 cases per card. Check stdcapl and stdcapr outputs. Job e419061d66c7.

### 2026-12-28 20:32 UTC — B and combined CPU, Python and shared Flash-Next lane 94847.

### 2026-12-28 20:32 UTC — B 162a535 and combined f6a80f7 source hashes and release IDs confirmed. C cefd11d reverified. Cancelled queued 382adbe59209 to use the same GPU time on full integration and C at native cap. Bundle restored into a fresh Git repository seeded only with 6c62e6df and passed git fsck. Three raw patches apply in every order.

### 2026-12-28 20:32 UTC — CUDA Graph and eager runs of 29 public prompt cuts, stock, B and combined at eager2/graph2-*.jsonl. Compare every returned logit row. Job ffe873deffca.

### 2026-12-28 20:32 UTC — Final A, B and integration source hashes and build IDs verified. Check the first 1,572 FP32 rows against the private 145k reference at exact2{l,r}-*.log. Job 0eba10c2da8b.

### 2026-12-28 20:29 UTC — Started first-commit checks 59554 and 70412. A CTest, model-free Python and shared Flash-Next compilation 72811.

### 2026-12-28 20:29 UTC — A 12fbdd7 verified from the clean series. Test the intermediate tips to isolate routing and memory. CPU work runs with low priority during the C GPU rotation.

### 2026-12-28 20:28 UTC — Release builds B 63395, combined 36765, A 77949. Verify patch before retry if a build fails.

### 2026-12-28 20:28 UTC — Clean A fb6ab3a + 12fbdd7, B 99a9598 + 162a535, C cefd11d. Integration f6a80f7. All six patch orders match tree 3865d526e9e2. Only the B flag description differs from the reviewed 40845c6 source.

### 2026-12-28 20:27 UTC — Initial Sol 6.2 and Terra 6.1 reviews of all three diffs found no outstanding confirmed code defect. Terra flagged B scope and both noted draft/no-draft and index edge evidence. Separate arithmetic from memory in B and single-row routing from projections in A, without extra PRs. Follow up with both on actual submission trees and descriptions.

### 2026-12-28 20:24 UTC — Home Lab a0b7fad254a4 matched all 7,744 IDs. 410k B1 moved 30,564 to 35,507 groups into VRAM with either transfer stage. Keep native stage. GPU0 f284ad174272 matched seven router cases, separate memcheck, synccheck, racecheck and NCU. A e86de6c rebuilt and source verified.

### 2026-12-28 20:23 UTC — Run split, merged and packed on GPU0 with seven routing cases and Nsight Compute. Job f284ad174272.

### 2026-12-28 20:23 UTC — Router probe CPU build 75104 started.

### 2026-12-28 20:23 UTC — d3c19f8 captures selector evidence. Corrected the synthetic router control to use the actual native split path, exact input pointer type and null shared table.

### 2026-12-28 20:22 UTC — User requested two different non-Astra reviewers per PR. Sol 6.2 and Terra 6.1 have each started all three. Follow up for final title, text and measured results once ready.

### 2026-12-28 20:21 UTC — Public state rechecked via gh. 6c62e6df is current. Only issue #226 open, no replies, no user PRs pending. Superseded queued earlier controls (3278f6c5baf0, b73df00e0537, b22e58b99b94) cancelled before start to test final sources. Keep C rotation 78363c1a7529 and default cap 382adbe59209.

### 2026-12-28 20:20 UTC — A e86de6c rebuild session 38849 on Home Lab.

### 2026-12-28 20:20 UTC — Review found a second pitch calculation in the scalar cohort merge. A e86de6c reuses the tile destinations directly. All orders match 40845c6 (00721bab4661). Never use 73782e9 or 886e396 for combined checks. Selector metrics in results/ncu/qwen4-upstream-index.csv and results/microbench/qwen4-index.csv.

### 2026-12-28 20:19 UTC — A 367f3f8 sources and driver verified. B 52f4950 samples inline dispatch with its allocation, avoiding restricted pointer alias if SEL1 changes on a later load. Combined 886e396, all six patch orders match. GPU0 fe2d21cbec1e passed memcheck, synccheck and racecheck. 96-register gate bound saved 2.36% median gate latency in isolation only. Keep measured C until a larger real gain is established.

### 2026-12-28 20:18 UTC — Worker-local selector lifetime review identified a possible SEL1 setting change across loads. Cancelled obsolete queued 6d9dac1f5def, gu-reg 960b6ceda05d completed 48 cases per variant. GPU0 sanitizer and NCU on selector harness. Job fe2d21cbec1e.

### 2026-12-28 20:17 UTC — Submitted the profile harness build on Home Lab as 4871.

### 2026-12-28 20:17 UTC — Added reproducible Nsight and sanitizer entry points to the exact selector probe. Two reviewers checking the current A and B raw diffs.

### 2026-12-28 20:17 UTC — Grid bbdb19d7b006 passed 230 selector comparisons. GPU0 long single-row 104.46 to 22.90 us versus native segmented at 410k. Pilot 2728dc7de620 passed both cards under CPU contention, screen only. Comparisons under results/workloads/qwen4/upstream-pilot-time-*.csv. Use the free GPU for 96-register gate variants at build/upstream/gu-reg, read CSV before retry. Job 960b6ceda05d.

### 2026-12-28 20:13 UTC — Started compiler comparison of KF4 gate load ordering vs launch bounds only. Keep original cefd11d unless measurements justify replacing it.

### 2026-12-28 20:13 UTC — Checkpoint c86c46e. CPU checks of f1ae6b1 completed 78 CTest and all 24 Python scripts. Later portability builds still running. Bound the optional C trial to register count, spills, unchanged stock behavior and a real gain over the existing grouped version.

### 2026-12-28 20:13 UTC — Home Lab wave 256f4f0 and handoff 3a03c0b builds linked, source hashes and embedded revisions matched. Wrote early screening results and the single-row timing attribution in docs/QENGINE-271.md. Kept rejected H4 probe in ignored build/upstream. 18 local tests passed.

### 2026-12-28 20:11 UTC — Started low-priority single-thread clean context and combined-model release builds. Both carry the candidate selector and stay out of timing until the synthetic probe passes.

### 2026-12-28 20:11 UTC — B 45d84d1 and clean combined 73782e9 use native scoring, one exact selector, per-worker counters and the FLASH_Q35_SM86_CONTEXT switch. Removed edits to k_idx_sel1s. Source map conflict resolved in B. All six orders of one-line-context patches give Git tree 049a589b53d6, identical to merging the branches. Default raw patches have overlapping context in step_layer and step_rows.

### 2026-12-28 20:09 UTC — GPU1 three-turn 410k residence pilot. Compare default staging and existing FLASH_PF_STAGE_MB=4 in stock and B under identical arguments. GPU0 scheduled for the selector probe. Job a0b7fad254a4.

### 2026-12-28 20:09 UTC — Started 367f3f8 SM86 build in its own directory. Existing profile files remain intact. No service changes.

### 2026-12-28 20:09 UTC — Execute native, one CTA and grid variants for ordered indices with persistent counters and native multi-row segments. Job bbdb19d7b006.

### 2026-12-28 20:08 UTC — Decoder 367f3f8 drops the vector variant, experimental score and slow selector. Includes packed route and shared finish a9f158a. Original B passed 78/78 CPU tests. Selector probe built, ELF SHA-256 prefix 5b1983869d46.

### 2026-12-28 20:07 UTC — Started combined selector probe compile. This job uses independently restored sources in the existing selector test tree.

### 2026-12-28 20:07 UTC — Settled on A for one-row arithmetic and overlap, B for context work including one shared long-context selector, C for grouped decode. No extra PR or duplicated selector patch. Added per-worker admission trial using existing buffers. Probe alternates native and new paths without clearing arrival counters.

### 2026-12-28 20:06 UTC — Home Lab 8b022b582f50 passed 140 selector cases in both layouts, including ties, NaN keys, short rows and 3584-entry overflow. For 320 rows, stock 306→93 us at 145k and 1262→369 us at 410k. 2b8ac00346cf failed only after scalar r and combined both completed six exact turns. The optional vector HC v diverged on row 1 after the uncached 144999-token input. Exclude it from A.

### 2026-12-28 20:05 UTC — Home Lab NSYS 0e51f6f1614a verified three NSYS profiles, all 112 steps, private SQLite under build/upstream/haul-*. 145k early port sampled selection 542 us coverage/step vs lab 97+26 us, and prefill index selection 807 vs 351 ms. Routed and shared expert work also overlaps less. Measuring a dedicated overlap candidate. The exact retry of 0d0474c under lower pressure matched 1,572 FP32 logit rows including 147,801 cached tokens on turn 6. The early assembled build also matched. Initial mismatch cause unproven. Local unit suite 18/18.

### 2026-12-28 20:02 UTC — Built synthetic selector test. Compare against the actual 1024-thread stock CTA for candidate-only tests including ordered ties and counters. Job 8b022b582f50.

### 2026-12-28 20:01 UTC — Isolated 8b59f73 header selector compiles outside the engine release path. Test includes both output buffer layouts and 33/320 rows.

### 2026-12-28 20:01 UTC — First NSYS stock and early 519dcaf profiles each cover 112 single-row steps. Nsight Systems sees prefill paired QSA 3174→1894 ms of kernel coverage and prefill selection 773→807 ms in the same 145k prompt. Trace results support evaluating a separate long-context selector. Do not use traced times as throughput.

### 2026-12-28 19:59 UTC — GPU0 retain-ab 2919c793947b and joined-ab f3c18d5a13de passed. Zero FP32/BF16 differences in ten attention shapes, zero unequal bytes in 48 HC reads, memcheck and synccheck clean on subsets. CUDA events HC 14.400→9.365 us, 512-row attention 1540→1046 us. Results in results/{microbench/qwen4-{retain,joined},ncu/qwen4-upstream-core}.csv. NCU measured reduced shared store wavefronts and lower DRAM traffic.

### 2026-12-28 19:58 UTC — Replace the interrupted pair in a fresh output namespace. Only unprofiled pilots, after vocabulary checks. Job 2728dc7de620.

### 2026-12-28 19:58 UTC — Recheck the enhanced index variant 0d0474c with cache logging on GPU0. Verify integrated 519dcaf on GPU1 and compare native references. Job 2b8ac00346cf.

### 2026-12-28 19:58 UTC — 23cc428c8bf5 cancelled during model load with 22 GB of swap in use. No OOM kill. RAM recovered to 54 GB available. Staggered jobs to protect independent work. Retained attention and NSYS profiles now active. Six-turn validation of A/B vs stock sanitized in upstream-pilot-bits-{l,r}.csv. Independent isolated index B 8b59f73 and zero-fill B 28309f4 await compilation.

### 2026-12-28 19:57 UTC — Six-turn audit 6e49fcb97403 passed stock on both cards and standalone A/B. Additional optional index variant 0d0474c mismatched the first logit row of turn 6. The host limited its archive pinning to 0.8 GB. Need isolate cache length and score kernel before using. Paired off matched six turns then lost the peer. Host memory fell below 4 GB with >20 GB swap while an unrelated workload grew. No changes to that workload.

### 2026-12-28 19:53 UTC — Built source trees 3a03c0b / 256f4f0 and started release compiles at nice 19, one thread per build. One BF16 projection shared by DeltaNet and the index, packed-only wait at the consumer. New 320-row wave variant keeps the <=32 final dispatch. GPU validation pending.

### 2026-12-28 19:53 UTC — Independent stream review found that the packed QKV stream is independent of scoring until attention. Combine identical BF16 projection code. Test consecutive 320-row waves preserving the stock 1–32 row final dispatch. Exhaustive chunk counts passed before GPU tests. No new broker changes.

### 2026-12-28 19:51 UTC — A/B exact b5367f8e539e succeeded. Each one-slot candidate and flag-off control matched all 1,536 stock FP32 logit rows, token IDs, prefix lengths and step shapes. Activation logs confirmed Qwen4 guards and 320-row scratch on B. See results/workloads/qwen4/upstream-{decode,prompt}-logits.csv. Treat these as correctness runs only.

### 2026-12-28 19:50 UTC — Launch graph/eager edge audits of B and combined at public prompt cuts, including 320 and 512 boundaries. Job 3278f6c5baf0.

### 2026-12-28 19:50 UTC — Sanitized both nine-load 32-turn controls in results/workloads/qwen4/upstream-{small,long}-145k.csv. 84,177 output IDs per GPU matched. Partial long-stack 150.96 to 180.34 decode and 7677 to 8335 prefill on GPU1. Both final rotations slowed with concurrent compiles. Not final perf evidence. Local mock passed all requested prompt lengths.

### 2026-12-28 19:50 UTC — Trace stock, merged port and historical fast profile on GPU1 via Nsight Systems. Use timings only for bottleneck diagnosis. Job 0e51f6f1614a.

### 2026-12-28 19:49 UTC — Rotate early A, B, B without residency, combined and clean controls for six turns on both GPUs. Job 23cc428c8bf5.

### 2026-12-28 19:49 UTC — Home Lab native full-logit audits on the 145K six-turn fixture. Check logs and queue before retry. Job 6e49fcb97403.

### 2026-12-28 19:49 UTC — Full history 58f566dccd0a succeeded, pending sanitization. Full and refine libraries linked. Matched changed source hashes and embedded commits 519dcaf and 0d0474c. Initial exact audits are still running.

### 2026-12-28 19:40 UTC — Started CPU session 21217 on Home Lab for prompt-stack decode-stack.

### 2026-12-28 19:40 UTC — Requested the upstream CTest selection, full model-free Python list and Flash-Next compilation for prompt-stack decode-stack.

### 2026-12-28 19:39 UTC — Started refine-stack build. Compare the extra projection and HC paths separately before including them. No change to existing benchmarks.

### 2026-12-28 19:39 UTC — Checkpoint 15373da saved the public logit and dispatch controls. Integrated the alternative exact index projection f2176af and vector HC d58f23e over 211458c for an independent comparison. The extra HC switch is test-only.

### 2026-12-28 19:38 UTC — Verified the 44-ref local control bundle against 6c62e6df. Added the immutable reference option for native vocabulary audits. All 18 local tests and the mock clock check passed. The Mac default Python lacks NumPy, so checked the replay CLI in the Home Lab venv. Preserved sanitized launch counts and control audits.

### 2026-12-28 19:37 UTC — A 211458c and B f1ae6b1 built. On-host files matched local sources. Two independent workers will exercise each patch against stock with its switch disabled and enabled. Outputs are build/upstream/adec-*.jsonl and bprm-*.jsonl. Inspect gpuq and logs before retry. Job b5367f8e539e.

### 2026-12-28 19:35 UTC — Started the 519dcaf three-way build. Removed the unstarted old-control PP, D3, partial history, one-slot and alternative timing jobs superseded by the large branches. Kept focused attribution, profiler and C jobs.

### 2026-12-28 19:34 UTC — Both reviewed versions are building. A+B+C combined into 519dcaf without a conflict. The earlier A and B branches were compile-only.

### 2026-12-28 19:34 UTC — Review found the batched Rsave_ copy requires the same null check as ordinary step after removing MTP weights. A now handles coalesced job counts and groups DeltaNet kernels together. First 32-turn early control (GPU1) held 39,452 groups and measured 151 to 180 decode, 7,677 to 8,335 prefill. Repeats still live.

### 2026-12-28 19:32 UTC — Incremental B build submitted. The early 648b584 prefill build was compile-only. No speeds attributed to it.

### 2026-12-28 19:32 UTC — The retained-only candidate completed 78 CTests, 24 Python scripts and Flash-Next compilation. B now checks deferred formats at trunk load, skips draft-only weights only at immutable K=0 and reuses scratch. All pairs of A, B and C merge cleanly. First stock 145K control has 39,452 resident routed groups.

### 2026-12-28 19:29 UTC — Decoder d4bc255 build started on Home Lab. Two workers continue the 32-turn control.

### 2026-12-28 19:29 UTC — Collected upstream-long-logits.csv and upstream-small-logits.csv. All 64 repeats matched 24,576 output IDs and FP32 vocabulary rows. Counts include neither stock reference set. The stock expert budget defers loading so both new switches now check deferred tags. The decoder incorporates four-load A/B and shared expert work. Kept H4 native due to unordered NaN behavior.

### 2026-12-28 19:26 UTC — Owner deferred Muse Glimmer. Cancelled our queued repeat 3cce587ac14b before it took a card. Kept the existing measurements. All 18 cumulative loads now report matching outputs, shapes and FP32 logits across four cases each. Independent review of B, storage and additional A kernels in progress.

### 2026-12-28 19:25 UTC — Started the clean SM86 Q35 prompt build on Home Lab. Uncommitted work is in build/upstream/decode-stack, bench, replay, results and this log.

### 2026-12-28 19:25 UTC — Received independent candidate diffs for prompt compute (648b584), budget (5b6b18b), dense AB (e3b3789) and shared overlap (18de291). Decode worktree has eight isolates staged without H4. The first seven loads of both cumulative audits passed.

### 2026-12-28 19:21 UTC — User explicitly confirmed the historical 96-turn gain, rather than the original three isolated probes, is the target. Issue #226 already discusses the entire result. No additional issue required for this scope. Work in build/upstream/decode-stack from 6c62e6df, with a single opt-in and a shared scratch buffer. Ensure the larger prefill and grouped changes remain separately applicable.

### 2026-12-28 19:19 UTC — Raised the order of the two long-session jobs in the private queue. 8fbab94f2dc0 is running, 58f566dccd0a next. Both app replays da564f2a0ffd and 267ebc75d81c succeeded. Grouped PR remains separate. Local bounded work in build/upstream/{prompt-stack,budget-stack,dense-stack,overlap-stack} tracks prefill, placement, missing projections and shared expert overlap. No further Glimmer research scheduled. Upstream 6c62e6df, issue #226 open without replies.

### 2026-12-28 19:18 UTC — The user clarified the 30–40% one-session result is the submission goal. Single-QSA and raw-only drafts are controls, not complete PRs. Keep three topics. PP guard remains necessary. Glimmer 4966db77804b stopped during its optional profiler-only step after saving timed and bitwise results. Replacements 267ebc75d81c and 753a7884e693 succeeded. GPU0 application replay da564f2a0ffd checking the same counters. No more Glimmer exploration ahead of Qwen4.

### 2026-12-28 19:16 UTC — Queued equivalent GPU0 application replay of the Glimmer 512 and 2,048 inputs. No change to the source or counters. Job da564f2a0ffd.

### 2026-12-28 19:16 UTC — GPU1 app replay collected the full same 24 launches in 109s across four builds/sizes. The 24-kernel profiler phase of 4966db77804b still has no CSV rows after nine minutes and would hold the two-GPU queue. Its unprofiled timings and bit checks are complete and already imported. End only this job's redundant profiling step and rerun with application replay in ../glimmer/build/l2zero*. Keep the first two time series separate.

### 2026-12-28 19:15 UTC — Queued 32 turns for both integration trees, three rotations per card. H4 experiments stay disabled. Compare within each GPU only. Each new process must match the 145k original native reference. Job 58f566dccd0a.

### 2026-12-28 19:15 UTC — Queued 9 public loads per GPU at fixed K=0 and K=1 including the single-row call. The two control flags are joined and packed HC together on one card and retained prefill on the other. Job 5125e63ea43d.

### 2026-12-28 19:15 UTC — Home Lab altmeasure-* uses mc* and mr* for an independent joined/projection candidate on GPU1 and retained prefill on GPU0. fullhistory-* uses hj* and hl* with stock, flags off and on for the 145k full 32 turns on GPU0 review-stack and GPU1 long-stack. All logs under build/upstream. Check gpuq and traces before retry.

### 2026-12-28 19:15 UTC — Queued separate Application Replay for both SASS variants at 512 tokens. Single GPU1, 24 launches per arm. Job 753a7884e693.

### 2026-12-28 19:15 UTC — 267ebc75d81c finished. All 96 launches from app replay had the same output hashes per input. At 2,048 tokens, the 19,968 dimension read 527 to 631 MB, L2 hit rate 84.0% to 80.7%. Profiled duration nearly unchanged. Keep the hint off pending fresh loads. Record independent SM and Tensor Core counters in ../glimmer/build/chunkinstr-512-*.csv.

### 2026-12-28 19:14 UTC — Queued mixed K=0 exact comparisons on both 3090s. No timing claims from logits runs. Job 8fbab94f2dc0.

### 2026-12-28 19:14 UTC — Prepared Home Lab audmix-0.sh and audmix-1.sh under build/upstream. GPU1 laud stock/off then cumulative HC, projection, attention, recurrence, output, index, router, narrow and retained steps. GPU0 raud stock, current review-stack and the individual later controls. The rejected H4 flag stays off. Check *.jsonl on failure.

### 2026-12-28 19:13 UTC — Queued matched application replays on GPU1 with clocks and cache controls off to capture admission counters at two sizes. Job 267ebc75d81c.

### 2026-12-28 19:13 UTC — Long-stack df5f3d2 linked as d00edc8a9577 (74136). Racecheck 15d7ea0fdcce found zero reported hazards in joined, retained and raw tests. H4 5bb53fcdf0e8 failed the differential in NaN cases. Default head stays native. GPU0 kernel replay on a full 3090 uses substantial host memory. Use ncu --replay-mode application for the 512 and 2,048 crossover on GPU1. Write ../glimmer/build/l2app-*.csv. Check both jobs for overlap and completion independently.

### 2026-12-28 19:12 UTC — Home Lab 91038 started native CPU tests and Flash-Next compile for the retained path.

### 2026-12-28 19:12 UTC — Both paired-row benchmark modes compiled. Retained 640-entry test passed racecheck without reported hazards. Candidate B's larger optimization warrants the same upstream checks. Run JOBS=1 nice -n 19 bash build/upstream/cpu.sh retain on Home Lab, inspect retain.{cpu,python,flash}.log before retry.

### 2026-12-28 19:12 UTC — Queued H4 differential against the existing selector on GPU1. Always check the case numbers. Job 5bb53fcdf0e8.

### 2026-12-28 19:12 UTC — 59110 built head-probe. Run three iterations, writing build/upstream/head-edge-*.log. The two public prefill probes matched all 8 raw and 10 retained shapes including 640 and 641, zero HC race reports. Initial 512-row result 1556.4 to 1054.5 microseconds for the retained kernel. Verify NCU, exact outputs and inference separately.

### 2026-12-28 19:11 UTC — Started H4 synthetic comparison build 59110. This uses the actual native and sampled selectors on finite ties, infinities, overflow and NaNs.

### 2026-12-28 19:11 UTC — Backfill dc76409c1ef3 failed the pinning check as expected after stock only. Exclude cp1-stock.jsonl from timing. Replacement 382adbe59209 already queued. Compile qwen4_head_bench.cu into build/upstream/head-probe, keep separate head-probe.build.log. The isolated experimental H4 variant must pass boundary checks before any use.

### 2026-12-28 19:11 UTC — Queued three rotations on both GPUs for default-capped K=2. Use n-gram memfd and load barriers for all 18 model loads. Job 382adbe59209.

### 2026-12-28 19:11 UTC — 52080 completed grouped CTests, Python suite and Flash-Next compile. Static review found possible conflicting writes in the experimental H4 rank kernel for NaN. Keep this switch disabled for integration timing. The three PR candidates use the stock head. Local isolated selector probe in progress. Prepared Home Lab defcaps-{0,1}.sh and cap-sync.py for two independent pinned sessions, cg* C on GPU1 and cj* review-stack on GPU0.

### 2026-12-28 19:10 UTC — Registered GPU1 racecheck and both paired-row shape sweeps during the profiler allocation. Job 15d7ea0fdcce.

### 2026-12-28 19:10 UTC — The independent GPU1 backfill saw 25.8 GB at pinning time. QEngine used page cache. The first cp1-stock run cannot serve as a pinned reference. Keep the raw log and use synchronized replicas for a fresh series. Plan rowp-{common,boundary}.log and *.race.log in build/upstream. No model load for the race checks.

### 2026-12-28 19:09 UTC — The broker could fit an additional task before PP. Changed dc76409c1ef3 queued limit from 45 to 28 minutes for nine loads. It began on GPU1 at 19:09 UTC while GPU0 was profiling Glimmer. Keep all rotations and check the n-gram placement.

### 2026-12-28 19:09 UTC — 71ba31b99511 completed. results/nsys/qwen4-upstream-alternatives.csv shows 2,418 joined launches (78/step), 2,666 packed launches (86/step from 38 projections), 160 retained launches on the long prompt. All output hashes matched. Grouped 24/24 Python scripts completed with optional private-tool subchecks skipped. Glimmer is still in the NCU stage.

### 2026-12-28 19:08 UTC — Queued independent C with default K=1 cap for four or more active sessions, three stock/off/on rotations on GPU1. Job dc76409c1ef3.

### 2026-12-28 19:08 UTC — Prepared diagnostics-cap.py on Home Lab. The new --native-cap clears the override of FLASH_BATCH_K1_N. Results must identify the requested K and the cap from four active sessions. Fixture, 8 P0 tests and simulated long and warm cases passed. Inspect build/upstream/cp*.log and gpuq before retry.

### 2026-12-28 19:07 UTC — Queued fresh Glimmer L2 512 and 2,048-token controls on GPU0, twelve loads with assistant and 108 unprofiled measurements. Job 3cce587ac14b.

### 2026-12-28 19:07 UTC — Glimmer L2 initial results/workloads/glimmer-l2.csv. All 36 measurements and 19,968 generated tokens had the same group hashes and step count by size and concurrency. The bit check matched all 75,363,904 logits and overflow flags. Aggregate 512-token input rate improved by 5.7–12.2%, 10K within 0.5%. Only one load per cell. Repeat AB/BA/AB as ../glimmer/build/l2more-*.log. Inspect before relaunch.

### 2026-12-28 19:06 UTC — Started native long-stack compilation 74136 with two low-priority jobs. No plan to publish the combined branch.

### 2026-12-28 19:06 UTC — Grouped CPU CTest passed 78/78, Python checks running. Integrated GDN 66cfc6f and output daf116d, attention ce6c8db, index 67a1fd7, H4 3d41aa5, router c76bfeb, narrow c71fb84 and retained prefill 2bccb89 on hc-proj 969c310. Resolved step_rows dependencies and adjacent load checks. Keep this in build/upstream/long-stack, distinct from review-stack. Build log on Home Lab build/upstream/long-stack.log. Check before retry.

### 2026-12-28 19:05 UTC — 38b6e49601bb succeeded. All 32 ranges matched stock outputs. Single GPU graph nodes in results/nsys/qwen4-upstream-solo.csv show 930 A tile and merge pairs, 160 raw B launches only on the 10K prompt, 1,240 gate and 1,240 down replacements on C. No altered unrelated down symbol appeared in those ranges. GPU1 began ctl traces while GPU0 continued Glimmer. Private long-stack bf4e72f adds GDN and packed output on top of 969c310, pending build and full logit checks.

### 2026-12-28 19:04 UTC — The three independent diffs are small and cannot account for the complete lab profile. A private long-stack test on the pristine release will compare the HC feeds with the GDN recurrence and output, then the isolated QSA, exact index and MoE kernels if compatible. No additional PRs planned. Only build/upstream/long-stack is in use for the GDN port.

### 2026-12-28 19:03 UTC — Verified all 36 public medians for A and B against the two MTP series. Three independent patch diffs, links, command syntax and 78 earlier grouped medians also passed. The CLI summary is results/workloads/qwen4/upstream-cli.csv. Separate replay and microbench changes are in progress.

### 2026-12-28 19:02 UTC — QEngine CLI control d4492581703f succeeded. All seven fresh deterministic runs on GPU1 used the INT4 screen, exact 766-token input, K=2, 600 requested and 601 generated. Each generated line matched stock (SHA-256 prefix 89bf286331ea). Checked NCU-independent cases in build/upstream/exact-eval-*.log. Nsight Systems running on GPU1.

### 2026-12-28 19:02 UTC — Queued joined microbench, sanitizers and three NCU runs per arm on GPU0. Job f3c18d5a13de.

### 2026-12-28 19:02 UTC — 19628 compiled joined-probe on Home Lab. Plan 48 layers, 30 alternating runs, memcheck and synccheck, three Nsight Compute launches per arm in build/upstream/joined-ab*. Inspect logs and job state before retry. Inserted stock/off/on tables for A and B. Script syntax, three worktree diffs and earlier 78 medians passed.

### 2026-12-28 19:01 UTC — Home Lab build 19628 compiling the joined microbench. The test compares R, y, injection, inverse norm, BF16 and FP16 outputs before timing the captured kernels. It excludes the optional L2 weight prefetch.

### 2026-12-28 19:01 UTC — 78951 linked both paired-row binaries. rowp-boundary 1665a4cfc6ea now supplies probe-retain. The original executable is retained as probe-retain-eight. Glimmer stock and hint both report zero failures in all 28 comparisons. Compile bench/qwen4_joined_bench.cu against hc-proj into build/upstream/joined-probe. Inspect *.build.log before retry.

### 2026-12-28 18:59 UTC — Started 78951 on Home Lab. On successful retained build, preserve original probe-retain as probe-retain-eight and use rowp-boundary for the pending probe. Check both *.build.log files. No change in the upstream library.

### 2026-12-28 18:59 UTC — The first probe-retain.cu actually declared eight cases despite accepting a list limit. Added explicit 640 and 641 cases with nonzero base at the 524,288 capacity boundary. Compile macro and default modes under build/upstream/rowp-*. Keep the old eight-case bench under its own name. Queue 2919c793947b still pending.

### 2026-12-28 18:58 UTC — Home Lab 8bc583e9f462 succeeded. Both cards passed 63 cases, 73,728 IDs including references apiece, pinned n-gram and zero decode misses (results/workloads/qwen4/upstream-{qsa,prefill}-mtp.csv). A long K=0 168.5 to 175.4 tok/s, K=1 neutral. B long K=1 prefill 1131/1192/1117 ms, two disabled runs also slow on unrelated short admissions. Keep all rows and check a separate series before attributing prefill. clieval and gltest active.

### 2026-12-28 18:57 UTC — Queued conditional alternatives with separate switches for joined and projected HC. Recheck actual launch counts and outputs before considering any upstream change. Job 6d9dac1f5def.

### 2026-12-28 18:57 UTC — Prepared histhc-0.sh (raw, retain) and histhc-1.sh (joined and joined+projections) in Home Lab build/upstream. Compare 12 fresh loads per card with the same private six turns. Check hp-* and hr-* and queue before relaunch. Separate work on joined and retained microbench reproductions in bench/ is local only.

### 2026-12-28 18:56 UTC — Queued ctl-stock, ctl-hc, ctl-proj, ctl-ret graph-node traces on GPU1 to check the paths exercised in one-row comparisons. Job 71ba31b99511.

### 2026-12-28 18:56 UTC — Queued 10 exact-logit controls on both cards (hain-* on GPU1, hbin-* on GPU0). Job b73df00e0537.

### 2026-12-28 18:56 UTC — Prepared build/upstream/audactive-{0,1}.sh. Hold FLASH_HC_JOINED_SM86 enabled for both projection arms. Compare retain, raw staging, stock. Profile ctl-* via final-solo.sh on GPU1. Keep private raw files on Home Lab. Check gpuq and logs before relaunching.

### 2026-12-28 18:55 UTC — Queued stock/off/on on six turns of the 145k recording, three rotations per device. Source history-sync.py adds two process barriers outside measured intervals. Home Lab build/upstream/ha and hb logs. Job 3994edc5ac62.

### 2026-12-28 18:55 UTC — QSA native CPU suite passed 78 CTests, 24 Python checks and Flash-Next link. The joined projection and retained prefill libraries both linked (4ef5d645d29c and 3d290aa1c1a8). Grouped CTests are running. Plan ha/hb under build/upstream, inspect queue and logs before retrying.

### 2026-12-28 18:51 UTC — Queued joint run b22e58b99b94 on both GPUs. This is a local comparison of three opt-ins enabled together. The candidate is distinct from the lab library and the recorded 96 turns.

### 2026-12-28 18:51 UTC — Home Lab 98253 linked 3045b0d, library SHA-256 prefix 84838d40c3ae. Schedule joint-0.sh for grouped-only cx* and joint-1.sh for the current three-patch stack jx*. Each has stock/off/on in three orders, 4×K2 and 8×K1 long and prefix controls. Use diagnostics-parallel.py with per-session completion times. Verify log files and paired exit status before retrying. Independent review found no static blocker in hc-proj or retain. Check actual launch signatures.

### 2026-12-28 18:50 UTC — Verified the eight medians, minima, maxima and 75,456-ID total in docs/QENGINE-271.md against results/workloads/qwen4/upstream-fixed.csv. The pf4096 selector changes H4 candidate screening. Both synchronized MTP workers completed seven stock cases with zero decode misses.

### 2026-12-28 18:50 UTC — 7e59b332b6f0 completed with 288 verified turns and 75,456 generated IDs. All 48 profiles used 40,960 groups. Median full vs stock decode +35.89% GPU1, +34.03% GPU0, prefill +19.29% and +18.62%. Only +5.43% from single-row attention in isolation. See results/workloads/qwen4/upstream-fixed.csv. 8bc583e9f462 running. Python 24/24 and both Flash-Next artifacts passed for prefill-pr in 44386. qsa-pr 24/24 Python passed, Flash-Next link pending.

### 2026-12-28 18:48 UTC — Queued 2919c793947b for retained attention and c45787f9ab3e for stock and each opt-in branch through the upstream two-device image-position test. Prepared joint-{0,1}.sh for C and the three-change integration on long and shared-prefix prompts after the joint library links.

### 2026-12-28 18:48 UTC — hc-joined CP guard built (70313). Retain probe 8376 compiled at 255 registers for both kernels, no spills. prefill-pr completed 24 Python scripts. qsa-pr passed 78 CTest cases. The upstream replay now accepts parallel long and shared-prefix cases and records each session until completion. Fixture and eight harness tests passed. A mock check initially assumed a 10 ms step, corrected to the existing mock's 10 ms plus active session count. Verified all four cases. Last upstream check shows 6c62e6df and issue #226 open with no replies. Next Home Lab GPU runs write build/upstream/retain-{ab,memcheck,synccheck}* and d3-*.log. Inspect logs before retrying.

### 2026-12-28 18:44 UTC — Home Lab 8376 compiling probe-retain.cu. Confirmed CPU venv contains PyTorch, Transformers and tokenizers. The QEngine QFN contributor checks also include tests/test_mm_tables.py on two Qwen4 cards. The native D3 case needs context-parallel workers and image positions, not an image encoder.

### 2026-12-28 18:44 UTC — Retain microbench input generated from the verified paired-row probe under build/upstream/probe-retain.cu on both hosts. Use a 131,072-block stride matching the largest tested history and add 640/641-entry cases at the list boundary, nonzero KV base. Compile into build/upstream/probe-retain, inspect probe-retain.build.log on failure. No changes to the published comparison.

### 2026-12-28 18:43 UTC — Queued 78363c1a7529 for C and eight additional isolated controls. First synchronized trial uses the stock library on both GPUs. No experimental branch is enabled by default.

### 2026-12-28 18:43 UTC — CPU session 6596 completed qfn binaries, including head, hc-solo and out. All binaries for pair4 exist. GPU1 gc* is the final C comparison. GPU0 mini2-* includes eight isolation branches plus stock. Use build/upstream/pair4-{0,1}.sh with one shared INT8 table and the model readiness barrier. Inspect logs and queue status before retrying.

### 2026-12-28 18:43 UTC — hc-joined rebuild 70313, hc-proj build 10672 and retain build 84494 started on Home Lab. The selection bitmap needs a stride covering every possible block ID. Use the actual context capacity, not a compact array containing only 512 IDs per row, in this new probe.

### 2026-12-28 18:42 UTC — First six-turn path through 7e59b332b6f0 showed 153.3 → 208.3 tok/s with all groups resident. Await all orders. f90b7b9 linked. Launch Home Lab native hc-joined-fix.log with a CP dispatch guard, hc-proj.log (969c310), retain.log (2bccb89). The source's q16 flag affects only peer rows in rp_qfrag. Checking rank ownership instead keeps the local FP32 path eligible. Review smoke checks before any promotion. Keep all three experimental. Inspect logs before a retry.

### 2026-12-28 18:41 UTC — Integration branch test/q35-sm86-series contains 621d1bd, 99b756e and 3045b0d. Its tree matches the six independent permutations. Native build started as Home Lab session 98253. No experimental HC or extra prefill variant enters this comparison.

### 2026-12-28 18:40 UTC — All six orders of the three independent patches applied with git apply --cached --whitespace=error on 6c62e6df. Each produced tree 851aa45b9b45. Preserve the isolated measurement commits. Prepare an integration worktree build/upstream/review-stack with per-change contributor commit messages, then a native Home Lab build in review-stack-build. Inspect review-stack.log for errors and verify the tree before benchmarking. Glimmer static SASS shows interleaving of independent IMMA accumulations already present, ruling out a simple serial-chain assumption.

### 2026-12-28 18:39 UTC — Queued 38b6e49601bb (single), 61907fa2a79d (both GPUs, PP), 452ba668fb20 (paired repeated A/B measurements). One-card and PP measurements are launch and output checks only. Public draft remains in the existing upstream README. CLI, profiling and repeat rotations stay in separate runs.

### 2026-12-28 18:39 UTC — Home Lab 7e59b332b6f0 started both models with 40,960 groups resident. prefill-pr passed 78/78 CPU tests. Nsight Systems commands use final-solo.sh / final-pp.sh, 32-token requests and NVTX, writing build/upstream/{solo,pp}-pr-*.{log,sqlite}. Follow with cleanab-{0,1}.sh, sa*/sb* for isolated K=0 speed. Keep diagnostics and synchronization outside engine timing, retain all first rotations. Check gpuq and logs before retrying.

### 2026-12-28 18:38 UTC — cb66f36c7cae completed all 24 loads. Four cases per load matched tokens, cache lengths and steps. Untimed qa/pb audits verified 1,536 full logit row hashes per variant against stock, including the first row. See results/workloads/qwen4/upstream-{qsa,prefill}{,-logits}.csv. 7e59b332b6f0 started on both GPUs. Prepare hc-proj on 32e8b29 separately from the baseline, no new submission.

### 2026-12-28 18:36 UTC — 17-isolate CPU sequence 24601 exited successfully, last seven library hashes recorded in the build logs. qa* and pb* timed arms matched on 27,648 generated IDs including references. GPU1 held 39,195 groups and GPU0 40,895 per load. Outlier on the first GPU0 stock long step. Keep these checks in the report, repeat with the load barrier. B changes KV staging only, whereas historical patt59 also pipelines the copies and query work. Prepare the exact production-shaped control under build/upstream/retain. No new PR topic.

### 2026-12-28 18:33 UTC — Queued Qwen4 exact CLI d4492581703f and Glimmer L2 4966db77804b on separate cards. Each receives a separate broker reservation. No change to model settings or production binaries.

### 2026-12-28 18:33 UTC — Confirmed the three exact source hashes in the generated build records against 6c62e6df. Prepared Home Lab CLI exact-eval-*.log comparison for all six option states plus stock in build/upstream. On GPU0 run the matched Glimmer pair with --bits then short/long code and NCU in ../glimmer/build/l2{probe,code,ncu}*. Keep reference outputs private. Both commands passed bash -n. Inspect the queue and logs before retry.

### 2026-12-28 18:33 UTC — Queued 8bc583e9f462, nine migrations through stock, flag off and flag on per device. Earlier uncontrolled runs remain visible. Two independent code reviews identified missed HC down/norm and projection scheduling in isolated branches. hc-joined follow-up 32e8b29 adds !cp_on() during dispatch.

### 2026-12-28 18:32 UTC — CPU 85430 confirmed 1,240 stock code sections with one changed dn_core2_seg_kernel for A and two changed dn_core2 kernels for C after symbol normalization. B also templates rowp. Changes to untouched DeltaNet code preclude claiming identical binaries. Glimmer session 10693 confirmed 80 of 120 LDGSTS now use descriptors. All 512 IMMA sites remain. Home Lab build/upstream/dualsync.py and diagnostics-sync.py wait after both loads and before teardown. Six CPU barrier checks passed. Schedule pair3-{0,1}.sh (mb* GPU0, ma* GPU1) with fresh library loads after abl2. Recheck failures before any retry.

### 2026-12-28 18:31 UTC — Home Lab jobs started. hc-joined f90b7b9 builds in session 39584, device comparison 85430 and Glimmer build/l2-{stock,hint}.sass dump 10693. Joined variant restores an ordinary output buffer and uses no router changes.

### 2026-12-28 18:30 UTC — First qa/pb rotation showed a host outlier on GPU0. Retain it. For subsequent speed trials place a barrier after load and before closing either library. Start Home Lab hc-joined-build from the clean archived source. Inspect build/upstream/hc-joined.log before retry. Inspect Glimmer LDGSTS and compare candidate SM86 ELF sections using compare_cubin.py, no GPU or broker changes.

### 2026-12-28 18:29 UTC — Router c76bfeb rebuild 70175 passed. Verified exact candidate diffs, clean application of the two negative-control patches, links, shell syntax and 78 prior medians. Added timing scope and profiler findings to the existing comparison pages. QSA used 64 vs 16 blocks, 160 vs 255 registers and 10.85 vs 31.49 µs including merge at 410k. Raw prefill saved only 1% in the 512-row probe. Keep isolated timing separate from inference.

### 2026-12-28 18:28 UTC — GPU0 d159cd9be817 complete. All 17 one-slot loads matched across 68 cases, 26,112 generated IDs including references. GPU1 214b791dc011 passed six QSA and eight prefill probes, four nonzero-offset graph replays and all 18 NCU launches. GPU0 d438246c504d found no memcheck or synccheck errors on one shape per kernel. Timed rotations cb66f36c7cae running. Long paired profiles 7e59b332b6f0 queued. Static review of all three diffs found no blocking issues. Saved isolated narrow controls for bench reproduction.

### 2026-12-28 18:25 UTC — Home Lab d159cd9be817 GPU1 complete. Checked 31 profiles, 26,443 exact outputs and identical cache lengths with 40,960 groups on device. See results/workloads/qwen4/upstream-attribution.csv. Stock drift and concurrent loads preclude isolated effect estimates. Queue abl2-{prmp,gen}.log on both cards with one model load per worker, 8 profiles × 3 directions × 6 turns each. Independent source review of the active hd184 path found that hc-solo misses joined RMS and warp up, so test this one combination under build/upstream/hc-joined. No new PR topic.

### 2026-12-28 18:23 UTC — QSA build 71607 linked, grouped-pr linked while 6596 continues with isolates. Home Lab native checks 52080 started (qsa-pr and grouped-pr, .cpu/.python/.flash logs). Router rebuild 70175. Queued cb66f36c7cae with private per-GPU output labels qa*, pb*, 9 fresh unprofiled loads and 3 audited loads each. Use gpuq status and output logs before retrying any leg.

### 2026-12-28 18:23 UTC — Glimmer CPU build 5015 finished both binaries under ../glimmer/build/l2_{stock,hint}_main. Plan three rotated stock/off/on one-slot loads and a separate logit audit per GPU using the shared table in build/upstream/dual.py. Rebuild router c76bfeb from 23927d5 under build/upstream/router-build, check router-fix.log before retrying. Run native CPU checks there once QSA and grouped builds finish.

### 2026-12-28 18:19 UTC — Queued 214b791dc011 Nsight Compute plus unprofiled probes and d438246c504d Compute Sanitizer checks on separate cards. Check specific counters and CUDA errors before accepting timings.

### 2026-12-28 18:19 UTC — Final probes compiled and accepted source review. NCU and CUDA event timings remain separate. Selected GPU0 sanitizer points cover sparse QSA at 410k and an odd 129-row prefill. CPU lane on prefill-pr running.

### 2026-12-28 18:18 UTC — Glimmer matched build session 5015 started under glimmer/build. It uses a fresh archive and unchanged CLI objects, so the broker and baseline binary remain unchanged.

### 2026-12-28 18:18 UTC — Proposed low-level Glimmer L2 hint is limited to 16-byte weight copies. CUDA 13.3 QSA and row-p probes compiled in 86598. Corrections for the review text include the common test combine for prefill and original inactive MMA skipping in gate/up.

### 2026-12-28 18:17 UTC — Native CPU lane 44386 started for prefill-pr, one low-priority build worker. Prepared [three review topics](engine/patches/2.7.1/upstream/README.md) and [one public issue](https://github.com/bpx03/QEngine/issues/226). Distinct from the full lab benchmark.

### 2026-12-28 18:17 UTC — All three clean patches match their local branches and apply independently. Parsed the reproducer blocks and recalculated all 78 gate/down and paired table medians. The public runner passed 18 model-free tests with one-slot mode added.

### 2026-12-28 18:15 UTC — Started low-priority compiler job 86598 for lab probes including region replays and odd-row checks. Reviewed CPU and monitoring state. Sourced all three local patches from their clean PR worktrees.

### 2026-12-28 18:15 UTC — First 145k four-turn split on GPU1 showed 154.1 tok/s in the closing stock path versus 208.9 with all kernels. It is an attribution screen inside the same library, not a stock-to-PR result. All three single-topic patches apply independently to 6c62e6df.

### 2026-12-28 18:12 UTC — Single-worker build 71607 started on Home Lab qsa-pr (ce6c8db). Normal upstream CUDA launcher. Paired table and private reference verification passed on the initial groups.

### 2026-12-28 18:11 UTC — CPU session 6596 started for prefill-pr, grouped-pr, head, hc-solo and out, two jobs at priority 18. QSA ce6c8db now respects CP links, KV1 forcing, disabled MCOMB and the MTP layer. No full-engine timing claimed for this revision yet.

### 2026-12-28 18:11 UTC — 21 timed starts completed (07f84dc601a9). All 301,056 output IDs, cache lengths and step checks matched. Median 8×K1 930.1 → 997.5 tok/s, one slower combined run. CUDA probes f1c4d7e58794 passed on GPU1. 35eb7046aa73 passed all 7×6 private turns. Final grouped cefd11d and prefill 4d589ca exclude context parallelism linked after load, so remeasure the revised host dispatch. No publication beyond issue 226.

### 2026-12-28 18:08 UTC — Submitted d159cd9be817 for two native one-GPU processes using core.replica and one memfd. Raw output in build/upstream/mini1-*.jsonl and abl1-*.log. Check GPU job state and prefix files before resubmitting.

### 2026-12-28 18:08 UTC — First two paired rotations passed all 200,704 IDs and input, archive, shape and draft checks. Native replica shared memory is available and 31 lab configurations passed argument checks. Using independent GPU processes prevents PP from changing the computation.

### 2026-12-28 18:05 UTC — Queued f1c4d7e58794 on GPU1, after the matched model time series. Independent stock and candidate warm probes and Nsight counters.

### 2026-12-28 18:04 UTC — W8 build succeeded. Both kernel probes compiled against original source, zero spills reported for the two inspected functions. The public replay now supports one-slot K=0 and long batched cases. Ruff and 18 tests passed.

### 2026-12-28 18:03 UTC — Started CUDA probe build 16691 with source from exact QEngine clean and isolated trees. No profiler attached to the model timing jobs.

### 2026-12-28 18:03 UTC — Qwen4's core.replica.ngram_memfd and fill_memfd are available on Home Lab. Use native replica sharing to avoid a second 20.8 GB host table in the next parallel run. Prepared real QEngine kernel probes and narrowed research to GA102 instructions and occupancy.

### 2026-12-28 18:02 UTC — GPU0 rerun 35eb7046aa73 submitted with fixed n-gram setting. No cross-GPU timing comparisons. Separate warm-up, generation and actual loss of a cached history.

### 2026-12-28 18:01 UTC — Unlike the native CLI, the server still pinned 20.8 GB at K=0. Two loaded engines brought MemAvailable below the 8 GB reserve and the archive lost conversation 1, causing turn 2 to differ on stock. Stop was correct. No host limits or broker settings changed.

### 2026-12-28 18:01 UTC — Submitted GPU0 c888a68b52e1 with hist-k0.sh and confirmed INT4 + BF16 on stock. 145k history, one slot, six turns, greedy, no MTP. Compare the same GPU before selecting a winner.

### 2026-12-28 18:00 UTC — One issue only, checked author, state and exact content. Original 96 turns use step_batch([slot]) at K=0. The 13 GPU0 CLI controls matched all 512 IDs per load. Inactive changes varied 5.5–7.6 ms, so concurrent CLI rates are not evidence of speedups. Single GDN 66cfc6f build succeeded.

### 2026-12-28 17:54 UTC — CPU build session 24601 started with two workers, priority 18. Existing branches and logs preserved.

### 2026-12-28 17:54 UTC — Extracted solo GDN 66cfc6f, W8 GDN input 6344dcc. Fixed an extra trailing blank line in scatter identified by git diff --check. Both GPU jobs operating in parallel.

### 2026-12-28 17:53 UTC — Submitted GPU0 c0d5f8cadce5, K=0 on a single RTX 3090 without the MTP n-gram table. Keep stock on the same card at both ends. No timing comparison with GPU1.

### 2026-12-28 17:53 UTC — Found two missing solo paths, rec8 and GDN input W8. Separate worktrees in progress. Use one proposal and three coherent topics, not one PR per isolated toggle. GPU0 GDN microprobe completed, 15 cases and 48 NCU launches.

### 2026-12-28 17:50 UTC — Submitted GPU0 GDN kernel capture f9aa72941238. Keep these synthetic results separate from Qwen timing. Existing CPU targets passed. No publication.

### 2026-12-28 17:50 UTC — User wants simultaneous GPU work and prioritizes the sources of the full-build speedup. Reserve concurrent full-model runs for verified equivalent host modes. Keep GPU0 occupied with low-memory verification and profiling otherwise.

### 2026-12-28 17:49 UTC — Research scope now excludes service cache and speculative decoding. Three focused agent checks target GA102 scheduling tools, Glimmer INT4×INT8 instructions and grouped Qwen4 gate register use. Use the existing Home Lab glimmer/build directory for isolated kernels. No PR publication.

### 2026-12-28 17:47 UTC — Submitted 07f84dc601a9 for 21 loads. Outputs in build/upstream/pair{1,2,3}-*.jsonl. Do not pool with standalone PR measurements.

### 2026-12-28 17:47 UTC — All seven CLI captures matched 601 reference IDs at INT4 screen with BF16 rescore. The stock-only mismatch disappeared with isolated model loading. Start three rotations of seven fresh loads.

### 2026-12-28 17:45 UTC — Glimmer 16be752d2cc6 matched the 24-bit reference hash. [Eight launches](results/ncu/glimmer-chunk.csv) showed at most 0.00174% load and 5.11% store bank conflicts per wavefront. The numbers do not warrant padding. Verified the local non-shallow handbook clone, all 80 tracked files, and checked the inference links against primary sources.

### 2026-12-28 17:44 UTC — Seven deterministic checks submitted as 8681815acc08. Require the original head mode before comparing outputs.

### 2026-12-28 17:44 UTC — 16be752d2cc6 completed in 25 s. GPU0 released. Reuse the earlier deterministic stock reference for the new seven-arm test.

### 2026-12-28 17:43 UTC — Submitted 16be752d2cc6 for the bank-conflict hypothesis, up to eight minutes. Recheck the queue before any restart.

### 2026-12-28 17:43 UTC — Glimmer replay exceeded 600 s after 12 of 88 launches, so no final hash. Retain the partial raw output separately. Limit the next probe to counters relevant to the shared-memory question.

### 2026-12-28 17:40 UTC — a8c2fa756959 detected different stock output at index 166 and stopped before any patch. exact-chain-stock.log reports insufficient pinned RAM and switch to INT8 head in load_weights.cuh:475. The earlier 15 timed boots, both independent CLI controls and three PP boots all used INT4 screen and BF16 rescore. Added a mode check to local test wrappers and will run serially. Search verification confirmed QEngine's grouped PP pre-archive exclusion, vLLM's confirmed-length bound, SGLang's completion events, MARLIN weight-only cache hints and the exact ZE vs relaxed MZE distinction.

### 2026-12-28 17:38 UTC — Scheduled seven 601-ID CLI runs in a8c2fa756959. Separate code predecessors for the PP hypothesis are vLLM simple KV offload (a330e213) and SGLang HiCache (dcc4eff4). Do not treat them as measured gains on PCIe ×4.

### 2026-12-28 17:37 UTC — Verified references/llm-inference-engineering at 1d53f19e with git fsck --full. Full non-shallow history equals origin main, 80 files, one upstream commit and no submodules. Native incremental chain (93443) preserves all 1,240 code and 1,482 constant sections. The joint build includes all original gate sections unchanged and exactly two new kernels relative to stock.

### 2026-12-28 17:35 UTC — Research map — use Home Lab search in English and Chinese for inference optimization collections and primary arXiv, MLSys, ASPLOS, OSDI, SOSP and GPU architecture publications. Use gh to check linked code, commits, data type support and development state. Split curated resources, Ampere INT4 kernels, small MoE GEMM, KV overlap and exact speculative verification. Verify proposed changes against QEngine 6c62e6df, our counters and known failures. Watch for Hopper/Blackwell-specific features, altered arithmetic, synthetic-only gains and fast-interconnect assumptions. Rank by active bottleneck, unchanged output and cost of a discriminating test. No third-party code execution.

### 2026-12-28 17:33 UTC — [Issue and both PR drafts](engine/patches/2.7.1/upstream/README.md) reviewed against CONTRIBUTING and maintainer discussions. Verified all 36 speed cells against [135 direct cases](results/workloads/qwen4/upstream-moe.csv), 18 tests, Ruff, shell examples, local links, rejected mixed-mode report, accepted homogeneous control, and all 18 files in the local reproduction ZIP. The first 10 boots use the native log entry for placement. The last 5 also expose the native JSON flag directly. [PP exclusion](results/nsys/qwen4-upstream-pp.csv) is an output and launch control only.

### 2026-12-28 17:31 UTC — Running CPU checks under 18662. The first two local PR descriptions now include the exact three-arm tables and 384-ID PP checks per patch. The issue presents active and default-capped cases separately. Keep the standalone down table until the tested rebase has its own comparisons.

### 2026-12-28 17:31 UTC — Job 17735b334ff5 uses native Glimmer, 512-token code input and 88 k_chunk launches during admission. The two agents found no drop-in SM86 kernel. Verify the proposed diagnostic against actual counters before considering any shared-memory change.

### 2026-12-28 17:30 UTC — All five replacement runs pinned 20.8 GB. 135 comparable cases, 215,040 output IDs across builds including controls. Gate at 8×K1 927.4 → 980.2 (+5.7%), down 927.4 → 947.3 (+2.1%). Gaps seen in mapped mode are outside the matched comparison. RitOnchain §4.1 motivates measuring bank conflicts. §5.3 suggests a different transfer-overlap idea, unproven on local PP.

### 2026-12-28 17:29 UTC — User supplied [RitOnchain/llm-inference-engineering](https://github.com/RitOnchain/llm-inference-engineering/tree/1d53f19e1a6700920f2059179ac47144231d4347). Split review between rit_sm86 for code/kernel/quantization and pp_archive for PP/overlap/verification. Use gh for sources and original papers or documentation for mechanisms, require a specific measured bottleneck and a discriminating counter. Watch for SM90-only features, lossy operations, old negative results and untested extrapolation.

### 2026-12-28 17:27 UTC — Started 93443, normal CMake/Ninja build with upstream's default CUDA launcher in a single clean incremental tree. Gate and down-after-gate diffs verified byte for byte before applying in sequence. Archive each Qwen4 binary with its original revision. If interrupted resume at the logged target and avoid reapplying an applied diff.

### 2026-12-28 17:26 UTC — All 384 PP output IDs matched per enabled patch with 1,189 regular launches of each grouped kernel across both GPUs, zero new launches. PP is an exclusion check only. The separately configured e3a4ad0 library differs in two shared ops.cu sections at byte level. Their sources and flags match the original. None appear in either trace. All builds selected ccache, overriding the upstream reproducible launcher. CMakeLists.txt:40–44 describes variation in dn_core2. Explicitly isolate that compiler variable.

### 2026-12-28 17:24 UTC — Queued replacement job 3b393a6ad107, same order down off, gate off, down on, gate on, stock. The runner stops on a page-cache boot. It leaves QEngine's native host-RAM check intact.

### 2026-12-28 17:23 UTC — 518a1231e97c produced 135 cases and 215,040 IDs matching across every measurement. Gate-on dropped to 496.4 tok/s on the last 8×K1 trial. Home Lab moe3-gate1.log and moe3-stock.log show page-cache n-grams at 29.6 and 30.7 GB available versus pinned in all preceding 13 loads. capi_load.inc:653–669 confirms the fallback. Reject that whole rotation, not just the slow result. replay/upstream.py now records host_mem().ngram_pinned and rejects mixed comparisons.

### 2026-12-28 17:20 UTC — Down passed 78 CTest cases and 24 Python scripts. Astra found no blocking issues in e3a4ad0 and recommended explicit fixed-gate controls for the second PR. [Down after gate](engine/patches/2.7.1/upstream/down-after-gate.patch) applied over gate from a pristine archive and reproduced the exact sources. The local attachment and table must distinguish this diff from standalone down.

### 2026-12-28 17:18 UTC — Started Home Lab stack build 57965, nice 18, two compiler jobs. Build directory is build/upstream/stack-build. lab main, both standalone sources and the broker are unchanged.

### 2026-12-28 17:17 UTC — Prepared perf/q35-down-after-gate as a child of c339bbe. Only dispatch and load-time guards are shared. Its down kernel source is identical to 9d23502. One issue and at most two PRs remain in scope for this pair. Saved both independent controls for reviewers.

### 2026-12-28 17:17 UTC — All ten completed loads match on input, output, prefixes, draft counts and step sizes. Two rounds of 8×K1 give 924.8–927.4 stock, 975.0–980.7 gate, 944.9–948.0 down. Each standalone patch merits finishing. A shared eligibility check can avoid duplicating CUDA device queries when stacking.

### 2026-12-28 17:15 UTC — Adopted the independent editorial review of titles and scope. Confirmed [#154](https://github.com/bpx03/QEngine/issues/154) trace and [#111](https://github.com/bpx03/QEngine/issues/111) narrow-scope precedent. No exact matches for either kernel or switch in upstream issue search. Example commands pass Bash syntax and relative-link checks, generate the actual t0 input, and reproduce the binary section counts. Tested the local ZIP in a temporary directory. Both patches applied, fixture verified, no absolute host paths. First seven loads matched on 100,352 output IDs including reference, with zero decode misses. The runner correctly rejected a partial eighth-case file on an earlier read.

### 2026-12-28 17:09 UTC — Glimmer single-card baseline complete. [Setup and numbers](README.md#muse-glimmer-15-30b-on-one-rtx-3090) checked against all 12 CSV medians and native 36-run file. The CLI-only diff applies to stock. Qwen4 cuobjdump 59889 completed. Matched unmodified tool compare_cubin.sections() by cubin and symbol, normalizing anonymous namespace tags and default template arguments only. Both candidates preserve all 1,240 code and 1,482 constant sections byte for byte. Asked for an independent editorial review.

### 2026-12-28 17:06 UTC — Maintainer reviewed binary identity in [#194](https://github.com/bpx03/QEngine/pull/194), requested small in-engine contributions in [#202](https://github.com/bpx03/QEngine/pull/202), and verified fallback in [#199](https://github.com/bpx03/QEngine/pull/199). Confirmed Glimmer b1cb9f02b239 captured 24 dominant solo decode kernels averaging 91.1% of peak DRAM throughput with matching short output hashes.

### 2026-12-28 17:05 UTC — GitHub main is still 6c62e6df, exactly the measured source. No separate .github issue or PR templates in this revision. Submitted PP control 8bb74dd29c8c to verify original dispatch and generated IDs across both stages using forced single-group 8×K1 and 4×K2.

### 2026-12-28 17:05 UTC — Glimmer 473563ac5663 finished. All 72 grouped tests reached 128 tokens each, matching 24-bit hashes of the native runs. [Draft controls](results/workloads/glimmer-draft-ab.csv) now include long cases. 18 lab tests, Ruff, patch identity and apply checks passed. Study CONTRIBUTING, templates and relevant accepted/rejected examples before final draft review.

### 2026-12-28 17:03 UTC — Jobs cc929d565e1e and 6b4479480eb0 passed. All 23 CLI lines identical, 601 IDs each. Final 48-case [gate](results/microbench/qwen4-gate.csv) and [down](results/microbench/qwen4-down.csv) buffers match. Eight-warp down loses a median 6.9% throughput on deliberately concentrated 10-expert routing, gains 10.9% with 256. Do not generalize a kernel gain. CPU pipe 52303 linked. PP probe uses one persistent group to exercise a qualifying row count, no timing claims.

### 2026-12-28 17:00 UTC — Queued 6b4479480eb0 to repeat the 48-case probes against each final kernel, 25 timing rounds. Check exit and row count before copying sanitized results.

### 2026-12-28 17:00 UTC — Applied Astra's comments to the issue and both descriptions, confirmed three qe_build.txt identities and shared-library hashes. Gate linked both Flash-Next targets. Router 96843 failed, isolated from this work.

### 2026-12-28 16:59 UTC — Astra verified both independent diffs, dispatch guards, graph eligibility and 32 original NCU samples. The 4×K2 example requires the K1 cap disabled. Count active output elements separately from padding. Confirmed generated qe_build_id.h at stock 6c62e6df, gate c339bbe and down 9d23502. Gate passed 78 CTest and 24 model-free Python scripts. Placement built (71280). Router build fails at router.cuh:274 and stays outside the pair.

### 2026-12-28 16:55 UTC — Job 518a1231e97c rotates stock → off → on, on → stock → off, off → on → stock per patch. Fifteen model loads in one allocation, nine cases each, three clean shared controls. Inspect build/upstream/moe*-*.jsonl to resume after interruption.

### 2026-12-28 16:55 UTC — User asked whether PRs were actually prepared. Confirmed the two existing branches, Astra code review and outstanding speed/CPU/draft work. Gate CTest 78/78 passed. No publication.

### 2026-12-28 16:54 UTC — Pgu compiler 20747 now passed (fd98c382). Independent runs will use the revised binaries, with old hashes kept only for controls.

### 2026-12-28 16:53 UTC — Corrected demangled template includes every typed integer. The NVTX-tagged profile remains separate from direct speed.

### 2026-12-28 16:53 UTC — Profile d62fc09f3cf6 passed. NCU 4dd5ccc5277c matched no kernels because full demangled names have (int) prefixes. Adjust the filter to the actual profiler listing. Smallgu 59734 linked. Added expert placement data and incomplete-report rejection.

### 2026-12-28 16:50 UTC — PDN 67350 linked, SHA dcb5ada6. First pgu compiler process exited with the known arity mismatch. GPU0 jobs pending the broker reservation estimate for GPU1, no duplicate runs.

### 2026-12-28 16:50 UTC — Long-input Glimmer uses the same runner and 128-token cap at 1/4/8 sessions, on then off for each kind. Reverse the short order to avoid always running DFlash second.

### 2026-12-28 16:49 UTC — The native --many benchmark stops timing at first completion and omits initial admissions. Use the same main-only measurement build for full-group times on long input. Other host CPU workloads observed, so these are descriptive baselines.

### 2026-12-28 16:49 UTC — Targeted graph-node profiling uses a 24-call sample after eight qualifying calls, uncontrolled application clocks and cache.

### 2026-12-28 16:49 UTC — 065e12ca8660 succeeded. NCU saw 89% peak DRAM throughput on two decode product shapes, but solo sampled <2,3,8,1,1> instead of the 1,242-call specialization. Request the latter by template name.

### 2026-12-28 16:48 UTC — Queued 14 fresh CLI processes on GPU1 with 45-minute budget. They compare generated IDs only. Stop and diagnose on the first mismatch.

### 2026-12-28 16:48 UTC — Long trace contains 160 k_qsa_rowp<true> launches with RawKV, zero for the short inputs. First pgu build failed because its job calls passed a removed argument. Corrected in a4f790f.

### 2026-12-28 16:47 UTC — PDN 83127 terminated before linking, expected diagnostics from the unclosed else. Reapplying only the changed scale loop to 1628fe1.

### 2026-12-28 16:47 UTC — Queued Glimmer hardware counters for four and one sessions, with NVTX decode filter. Completed initial output cross-checks on instrumented and pristine runners.

### 2026-12-28 16:46 UTC — 57893ff3ccdc passed, hashes match for all three traces. k_chunk accounts for 87.6–87.7% of summed admission kernels, k_prefill for 53.7–65.7% in decode. Select 24 decode launches for a hardware-counter check.

### 2026-12-28 16:46 UTC — Glimmer 57893ff3ccdc produced three NVTX-tagged traces. The kernel called k_prefill also runs in decode, which the unmarked whole-process profile hid.

### 2026-12-28 16:46 UTC — Rows 76743 linked (caae18fd). RawKV 778eda6 off/on passed both 512 and 256 K=0 logit and ID hashes in 7413208ee870. PDN 1628fe1 had an unclosed scale branch, fixed by 62db776. Glimmer profiles available at 1/4/8.

### 2026-12-28 16:44 UTC — Queued separate CUDA graph node traces for raw, attention, projection, HC and index. Public prompts cover K=0, K=1, batch paths and 10K selection.

### 2026-12-28 16:44 UTC — Adapt the short Nsight Systems probe to include the 10,238-token case. A branch flag alone does not show an optimization executed.

### 2026-12-28 16:44 UTC — Glimmer fixtures reproduced byte for byte (58622) and index compiled (67445). Standalone index runner uses set_serving only through C API, so verify dispatch via direct traces.

### 2026-12-28 16:43 UTC — 112b4c5d2b33 matched 768 logit rows for narrow, QKV and HC individually. Compiled Glimmer main with two NVTX ranges, keeping the native engine object files.

### 2026-12-28 16:43 UTC — Glimmer QEngine root verified at 6c62e6df. No numerical code changes for tracing.

### 2026-12-28 16:43 UTC — The first Glimmer trace includes cold start and graph launches, which hide the kernels in actual decode. Verified primary source and native checkpoint storage. Projection passed 768 logit rows.

### 2026-12-28 16:42 UTC — Rebuilding only changed rows target using the verified 680099a worktree and 61f3206 delta. GPU0 free.

### 2026-12-28 16:42 UTC — SSH 71119 stopped with eight unresolved identifiers, all provided by the native flash namespace. 61f3206 includes the W8 tile from inside flash and adds the probe site.

### 2026-12-28 16:42 UTC — Scoped auxiliary work to the measured decode and prefill operations. Keep edits, patches and unpublished drafts local.

### 2026-12-28 16:42 UTC — Glimmer GPU0 3ee6b9532fc0 completed 36 A/B cases, GPU released. Narrow matched all 768 stock logit rows. Rows 680099a compiler could not resolve native helpers outside namespace flash. Fixed in 61f3206.

### 2026-12-28 16:40 UTC — Corrected 778eda6 built as raw (3acd0d2a), separate from historical prefill (6dec22e3). HCU and QSA stream-scheduling subcases are now isolated.

### 2026-12-28 16:40 UTC — Recovered by keeping the complete reference and scheduling already-linked candidates. The failed attempt left no partial candidate files.

### 2026-12-28 16:40 UTC — 7af615c5899b passed all nine 601-ID lines. 6b213ec5565a verified a second pristine run against stock on 768 rows, then stopped at a missing raw library before it linked. No candidate audit output was written. Keep the valid reference.

### 2026-12-28 16:38 UTC — Both independent patches apply cleanly to 6c62e6df. Lab tests 18/18 and Ruff passed. [MoE counters](results/ncu/qwen4-upstream-moe.csv) and [graph counts](results/nsys/qwen4-upstream.csv) checked. New [patch collection](engine/patches/2.7.1/upstream/) includes reproduction instructions.

### 2026-12-28 16:38 UTC — Queued second clean lib and independent revisions. The direct report separates token hashes, prefix lengths, draft counts, logit hashes (K=0 only) and step occupancy. Local-only first evidence checkpoint.

### 2026-12-28 16:38 UTC — Inventory identified distinct 2–16 row attention, narrow router/overlap and prefill HCU as remaining independent operations. Keep tiny or coupled pieces out of PRs without standalone evidence.

### 2026-12-28 16:38 UTC — Narrow 82883 succeeded, SHA ea8a1a9a. First seven CLI variants match all 601 IDs. Glimmer pilot 3747773aecee stopped in favor of repeated trials per load. Collected trace counts and exported clean gate/down patches with apply checks.

### 2026-12-28 16:36 UTC — Started CTest list of 78 without GPU-only vmm_range_unit and d8_unit. The Python test list is taken directly from the QEngine Dockerfile.

### 2026-12-28 16:35 UTC — Python 3.12 environment installed with CPU-only torch and upstream development requirements. Compare exact raw output for all 601 generated tokens rather than silently trimming overshoot.

### 2026-12-28 16:35 UTC — Correction to RawKV maps even/odd paired channels back to their native indices at output. Old binary kept only for negative evidence.

### 2026-12-28 16:35 UTC — The installed qengine:sm86-271-batch runtime has no transformers or PyTorch. CPU tests need these modules. The first reference runner line contains 601 generated IDs for --gen 600, which includes its final step.

### 2026-12-28 16:35 UTC — Projection and HC built. K=0 audit 0aa243b3ae03 attention matched 768 logit rows. Original 89975b6 changed both logits and IDs on the 10,238-token prompt. Found and fixed the raw FP8 V-channel permutation in 778eda6. No speed credit for that version.

### 2026-12-28 16:32 UTC — CLI reads public 766-token t0_replay through @t0.ids. Compare the entire generated line to native at K=2, context 32768. No private material outside ignored build.

### 2026-12-28 16:32 UTC — Glimmer 42f08495d2fc completed all 36 DFlash cases and matched first 128 IDs with drafts off/on. GPU0 profiling c87a9d7520ab and assistant controls follow. Microbench rebuild 8719 succeeded.

### 2026-12-28 16:31 UTC — Read-only review found competing stock TC2 and PFSEL paths for the RawKV candidate. Verify actual usage before interpreting speed.

### 2026-12-28 16:30 UTC — GPU1 stock logged 512 + 256 tokens with full logit hashes. Two new clean worktrees 680099a and 1628fe1 cover INT8 and down prefill.

### 2026-12-28 16:30 UTC — Stock runner exports qe_debug_logits. Attention SHA f0437322 and prefill 6dec22e3. The rows6 port 680099a uses native W8, so it needs independent validation.

### 2026-12-28 16:30 UTC — Nsys a02f43e7594a exported narrow and GDN traces. Compiled attention and prefill. NCU 3d986d2ec08b: gate occupancy 24.33 to 32.42%, down global-load sectors 9.02M to 3.39M. Narrow c71fb84 adds idle probe hook.

### 2026-12-28 16:29 UTC — Synchronized replay/upstream.py with actual expert counters, separate summed admission time and median direct TTFT. SHA verification is opt-in and untimed.

### 2026-12-28 16:29 UTC — Astra identified bypass of batch QKV and an HC null-injection contract. Projection 119bb64 now covers batch trunk only plus solo trunk. Additional isolated worktrees cover prefill W8, gate/up, down, small gate and placement.

### 2026-12-28 16:27 UTC — Queued GDN and KF down traces on eight shapes. Separate read-only review requested from Astra and another reviewer.

### 2026-12-28 16:27 UTC — Nsys shows exactly 520 fast calls at 4×K2, 640 at 8×K1, 0 at 4×K1 for each grouped variant. At 8×K2, 480 stock calls plus 80 fast in the shrinking tail. Reuse these negative controls.

### 2026-12-28 16:26 UTC — Started independent 6c62e6df builds a06dcb4 and 89975b6. No modifications to the broker.

### 2026-12-28 16:26 UTC — GDN 54557 and narrow 85606 compiled. Nsys and NCU jobs succeeded. Astra confirmed the native grouped MoE bounds, conflicts when stacked, and a cache-counter reset in the direct harness. Use per-trial counts and label direct TTFT separately.

### 2026-12-28 16:23 UTC — Queued 16 NCU launches per change after 46 × 48 launches on the 9–16 row sweep. Both final cases use 16 rows, 256 experts, multiwarp down. Review graph and PCIe eligibility before PR selection.

### 2026-12-28 16:23 UTC — dc76c20fbccd passed. Per candidate 48 cases × 8 layers, 824,180,736 32-bit words, zero mismatches. Ptxas gate 157 → 111 registers, 8 → 4 KiB shared. Down 99 → 98. These differ from the full prototype.

### 2026-12-28 16:22 UTC — Queued both independent probes from the rebuilt headers. Probe-only timings excluded.

### 2026-12-28 16:22 UTC — Both native-header MoE probes compiled in SSH 99737. Reuse existing synthetic sparse and dense routing tests at 9–16 rows. Nsys runs use 32 output tokens per session.

### 2026-12-28 16:21 UTC — All seven native scenarios completed. Stock/off/on use the same server module and public prompts. No timing from periods of shared load in final table.

### 2026-12-28 16:20 UTC — Stock engine loads without broker wrappers, native solo step and batch working. Gate library SHA 64a5980e. Glimmer GPU0 native code baseline started successfully.

### 2026-12-28 16:19 UTC — Qwen smoke selects automatic one-card TP. Reported overlap to Glimmer worker. In-flight candidates use individual worktrees and binaries.

### 2026-12-28 16:19 UTC — Fixed Glimmer --many separator. First successful code samples on 1 session. Reused P0 fixture and stock server paths in replay/upstream.py with no broker wrapper.

### 2026-12-28 16:18 UTC — 749f72f446a6 failed from shell quoting before inference. New runner starts. Native fixture and measurement sources agree by SHA256 on both hosts. Read 10K fixture t2_idx = 10,238 tokens.

### 2026-12-28 16:17 UTC — Glimmer native compilation succeeded. Queued 36 text/code tests plus draft controls. Candidate branches narrow 2410065, GDN a4264ff, prefill a6fa914. No published work.

### 2026-12-28 16:16 UTC — Astra recommends grouping only tightly coupled changes. Defer placement, avoid forced solo batching and process-wide mutable selection. Use immutable Worker flags and the existing graph key. Glimmer weights verified all 17+8 files and native build 32098 compiling.

### 2026-12-28 16:16 UTC — Native build 85541 succeeded (39a04c47). Astra recommends keeping native k_jobs, templating two tiles and testing compact down independently. Added default-off per-worker TP1 SM86 flags on pristine branches. Four workers isolating narrow MoE, GDN, QSA and prefill.

### 2026-12-28 16:12 UTC — Initial git archive from the lab subdirectory returned a subtree. Corrected to host QEngine root and started pristine Q35 runner and library. No change to broker.

### 2026-12-28 16:12 UTC — Astra confirms the grouped MoE template can reduce tile bound within existing dispatch and keep the graph topology. Need matched 4×K2 and 8×K1 active, 8×K2 fallback.

### 2026-12-28 16:10 UTC — Both upstream main and the lab host have 6c62e6df. Use isolated local branches and stock native code in each, no global arm. Download of both pinned Glimmer checkpoints started. Astra reviewing split.

### 2026-12-28 16:09 UTC — User requested Astra review of integration and split, isolated clean baselines and local drafts. GPU status idle. Delegate Glimmer with assistant on GPU 0, Qwen experiments use GPU 1. Do not overlap final timings.

### 2026-12-28 16:05 UTC — Checked Home Lab qengine/state/m5-asym with summary.py on upstream-2048.log and sample-2432a.log. QEngine 2.7.0 experiment b0a1038, 131.4 → 225.9 weighted decode tok/s but kl.txt reports only 497/512 top-1 matches. Keep separate from equivalent-output work. No Glimmer INT4 weights in the broker model store. [Native setup](https://github.com/bpx03/QEngine/blob/v2.7.1/docs/models/muse-glimmer-1.5.md) supports a 24 GB card with assistant.

### 2026-12-28 16:05 UTC — Recomputed [PP](docs/P1-DISPATCH.md#preserving-forks-in-two-stage-pp) from e2d93f9e04c1 and c46796a1beda. Fixed forks only, group +4.8%, direct decode +0.46%. Across 32 HTTP requests per arm, mean TTFT 634 → 444 ms consists of approximately 197 → 131 ms server queue plus 437 → 313 ms prompt time (server/core/stats.py). No combined PP build measurement. Verified upstream main = v2.7.1 at 6c62e6df. [Contribution rules](https://github.com/bpx03/QEngine/blob/v2.7.1/CONTRIBUTING.md) request an issue first, default off and at least three alternating runs per variant. Use the existing server pick_par decision, then select per worker, weight format and graph shape.

### 2026-12-28 16:03 UTC — Bound the next decision using replay CSVs and primary QEngine sources. Separate pure decode, HTTP group time and TTFT. Verify the release, model support, link detection and local weights before recommending a PR scope.

### 2026-12-28 15:57 UTC — a1c2fc3f2ea2 succeeded. Visible v0 and v1, 32/32 continuations live, 114–120 ms checkpoint writes per wave. Group 970 → 885 tok/s in one pair due to slower last session, patch path never taken. Verified all 26 sanitized waves, 18 tests, Ruff and patch application. Both GPUs idle, service available.

### 2026-12-28 15:55 UTC — With thinking disabled and normal EOS, v0 echoed 16/16 visible follow-ups through live ends. No archive read. Native checkpoint saves took 120 ms per wave. This distinguishes true continuations from edited histories.

### 2026-12-28 15:54 UTC — HTTP ABBA eight requests, four cached fixed waves per arm. Group rate 987.6 → 1035.0 tok/s, mean of per-wave median TTFT 630 → 440 ms. 16 archive restores → zero. No message equivalence claim under dynamic scheduling.

### 2026-12-28 15:52 UTC — All 32 fixed fork admissions with the flag used same slot in the two HTTP processes. Echo prompts differ after reasoning-only answers are dropped. Local Nsight graph archive SHA256 f654c307 matches Home Lab.

### 2026-12-28 15:51 UTC — Checked Mistral 5 v2.7.1 AGENTS and build/nemohostbase.log. Native TP with split KV and host cold experts. Added PCIe and simultaneous transfer probes to README. No new M5 jobs.

### 2026-12-28 15:50 UTC — Queued visible reply control a1c2fc3f2ea2, native and candidate, 512 cap with EOS. No retry unless job output inspected.

### 2026-12-28 15:50 UTC — a0 dropped reasoning-only turns as documented in server/core/generator.py. Different subsequent prompts invalidate echo as a matched output comparison. Separate API-level test requests visible text from the first wave.

### 2026-12-28 15:49 UTC — The tested ppguard.inc SHA256 starts 4086dbd5 and matches the patch applied to build/base271 with -p0. Default git apply stripped the required src component. replay/pp_cache.py matches live 0f687246. Direct controls and caveats in docs/P1-DISPATCH.md.

### 2026-12-28 15:48 UTC — All 49,152 IDs, cache lengths, step shapes and draft deltas agreed across twelve matched waves. Four immediate fork admissions averaged 718 → 531 ms, 751 → 781 group tok/s. The fixed control forces bounded PP rounds.

### 2026-12-28 15:47 UTC — The existing HTTP fixture intentionally replaces assistant replies. Include actual prior messages after the fixed-input measurements to see which path a real continuation hits. Do not compare divergent inputs as equivalent.

### 2026-12-28 15:47 UTC — Queued e2d93f9e04c1, no live profile changes. Keep raw responses private.

### 2026-12-28 15:46 UTC — Matched native and guard return on all eight outputs and draft deltas. Both independently matched the identical three unbranched answers. Run ABBA with persistent scheduling and a fresh process per arm, no broker changes.

### 2026-12-28 15:46 UTC — Preserved graph control under results/nsys and build/long-ppbiggraphtrace.nsys-rep. Unlike node mode, graph envelopes hide internal gaps. Ruff and 18 tests passed.

### 2026-12-28 15:45 UTC — Native 2.7.1 also changes responses after restoring a branch. Graph trace build/long-ppbiggraphtrace.sqlite ends at 74.78 s on GPU 1 vs 77.18 s NVTX. Require conservative clipping.

### 2026-12-28 15:42 UTC — 6adc15ef35c5 finished. Raw node-trace stage and gap unions reconcile on all six intervals. Corrected results and local chart to exclude unobserved tail. Replay checks and offline units pass.

### 2026-12-28 15:41 UTC — Guard c57a8eae compiled (65345). Built and ran the 2.7.1 kv_evict, kv_place and qfn_pp_plan units. All binaries passed. The last skipped a source-relative release list check outside the full source tree.

### 2026-12-28 15:40 UTC — Initial source1 probe returned to every original parent with a full prefix, but only 3/8 replies matched an unbranched live continuation. Need matched native return control. No deployment.

### 2026-12-28 15:40 UTC — 96768fe97a3a completed. Optional PP branch worked in initial probe. Compare per-request qe_draft_stats deltas as the server does. Reusing a slot retains cumulative counters. Keep the native request write cap and pressure policy on optional sync.

### 2026-12-28 15:38 UTC — Queued stock PP graph trace. No power or production settings changed.

### 2026-12-28 15:38 UTC — Native QEngine capi_step.inc already allows four steps ahead. Check graph launch CPU overhead before assuming gaps can be reclaimed. Source method comparison: SGLang v0.4 scheduler and PagedAttention.

### 2026-12-28 15:37 UTC — Queued optional same-slot cache probe with two immediate fork series plus a return to original outputs, idle archiving and a live-end control.

### 2026-12-28 15:37 UTC — 84738 succeeded. Roomier stock 16-slot control at 229376 still evicts five parents on the first follow-up. No runtime defaults changed.

### 2026-12-28 15:37 UTC — 64a8fd2335f6 completed with 16 effective slots and 524288 pool. The changed precision makes its timing ineligible. Confirmed native source SHA unchanged by out-of-tree patch.

### 2026-12-28 15:37 UTC — 524288 switches RoPE precision and changed all initial replies, exclude that run from matched claims. Source slot can be kept when an idle parent fits an exact full archive copy without evictions. Reuse native same-slot branch and require a complete parent.

### 2026-12-28 15:35 UTC — Native pipeline clamps 24 requested slots to 16. Use actual counts in evidence and compare a matched 16-slot, 229376-token control.

### 2026-12-28 15:35 UTC — 83479 produced trace with 334.51 ms unobserved tail excluded. Observed drains have 13.0 and 13.2% gap. Cached step gaps overlap host graph launches heavily. Eight-slot idle archive shifts work out of admission. All control replay checks passed.

### 2026-12-28 15:33 UTC — Both use the same fixed-round PP engine and workloads. Extra slots and pool are experimental only. Repeated fork cases isolate run-to-run fluctuation.

### 2026-12-28 15:33 UTC — Native first wave complete, stock archive restores confirmed. Source uses both stages in parallel, with synchronous waits before admission. Try capacity before changing CUDA.

### 2026-12-28 15:32 UTC — Resubmitted corrected runner after offline fixture check. Search primary sources on async scheduling and shared KV pages, test against the observed idle windows.

### 2026-12-28 15:32 UTC — 5f1e4586f0bd failed sorting the affinity after slicing the row. Corrected sort by token vector and verified all sixteen extensions are exactly 29 tokens.

### 2026-12-28 15:31 UTC — Submitted native fixed-round control on 8 slots, 229376 pool, K1, 6 GB, direct with or without idle saves. Compare forks separately from continuations using actual generated IDs plus the same 29-token suffix.

### 2026-12-28 15:31 UTC — Worker analysis found last 334.5 ms of wave 2 unobserved despite NVTX calls. FLASH_START_SLOW_MS breaks out pool, restore, live-end saves. Built-in archive_more can prepay work in idle chunks.

### 2026-12-28 15:29 UTC — Source map: native qfn cache and server code, stock Nsight SQLite and matched IDs for PP, recorded TP1 arms, M5 split code and traffic. Search primary scheduling papers for overlap techniques only after localizing gaps. Require wall time and output evidence.

### 2026-12-28 15:20 UTC — 2006382e328b succeeded. Nsight Systems confirms 5040 and 4560 custom gate and down calls and 240 native MTP pairs. All checks passed. Keep the unpromoted generator and runners under ignored build/ppmoe on both hosts for replication. No experimental PP or M5 settings deployed. 18 tests and Ruff passed.

### 2026-12-28 15:18 UTC — Submitted worker-local expert profile for calls 17–36 of the first cached wave using Nsight Systems and graph node tracing.

### 2026-12-28 15:18 UTC — Small-row candidate summed decode 14.301 → 14.078 s. Most of the cached timing delta was outside decode. Confirm actual PP kernel selection before drawing conclusions.

### 2026-12-28 15:17 UTC — Control matched all 12288 IDs, prefix, draft and step checks vs stock. Total decode was 14.301 s vs 16.350 s before reboot. Compare only within the new pair. Full HTTP trace reports five explicit archive restores.

### 2026-12-28 15:15 UTC — f7dd0beb7b24 passed. Forcing 40 ahead gained only 1.58% then 0.67% on summed 2k prefill. All 3584 IDs matched. Retain auto. Original .nsys-rep files downloaded and SHA verified (5862). M5 CSVs and measurement limits in README.

### 2026-12-28 15:14 UTC — All 1792 IDs matched on the unprofiled M5 repeats and all 576 profiled prefix IDs matched. Draft counters are raw per-slot snapshots, not isolated per request. Pool size changed at restart.

### 2026-12-28 15:13 UTC — Queued PP runs with the same library, transition via process restart and QE_Q35_PP_MOE=0 then 1. Bounded rounds and 6 GB archive.

### 2026-12-28 15:13 UTC — CPU build 97226 succeeded (1c5309dd), verified both gate and down symbols and opt-in flag. PP uses worker activation scratch and untouched k_route_f. M5 16k solo passed.

### 2026-12-28 15:12 UTC — Queued two 2048 passes with stock 40-expert prefetch override for both cards. PFX_DEF on two cards is 16375. Keep token outputs private.

### 2026-12-28 15:12 UTC — results/nsys/nemochonk-271.csv shows 2260 vs 461 ms of k_pf_exp1+2 for one 2048 admission. GPU 0 copied only 25.6 kB H2D vs 1.87 GB on GPU 1. moe_cold.h rounds calculated ahead count below eight down to zero on the slow link. Test explicit prefetch in stock QEngine.

### 2026-12-28 15:11 UTC — Queued unprofiled reverse 16k solo and n=4/2/1 x 2048, 256 output cap. Native library unchanged.

### 2026-12-28 15:11 UTC — Trace start placed 155/177 expert partitions per layer on host vs initial 154/183. Different placement and instrumentation preclude attributing a throughput change to one cause.

### 2026-12-28 15:10 UTC — 87919 failed because the isolated down kernel requires span. Extended generator segment through span. Verified local stock step_layer.cuh has exact remote SHA.

### 2026-12-28 15:10 UTC — Launched low-priority single translation-unit PP build, worker-local scratch bound from load_alloc.cuh and engine.h. Output under build/ppmoe.

### 2026-12-28 15:10 UTC — Native step_layer.cuh and gu.cu/down.cu SHA match between local and host. PP experiment is opt-in, default off. GPU power profile reports 300 W limit and 1590 MHz cores on both cards.

### 2026-12-28 15:09 UTC — Use existing broker power policy. Keep n≤4 following unexpected reboot. No power or scheduling changes.

### 2026-12-28 15:09 UTC — Home Lab back up. Prior boot ended at 15:04:27 UTC with no contemporaneous kernel OOM or Xid in the journal. Cause unknown. M5 library SHA unchanged. Local PP generator passed dry run on build/base271, uncompiled.

### 2026-12-28 15:08 UTC — The fixed follow-ups can fork the resident checkpoint in capi_prefill.inc. Mode B skips pre_archive during decode. Split causal tests by live end vs fork and retain original cache semantics.

### 2026-12-28 15:07 UTC — Exported results/nsys/qwen4-pp-full.csv and verified interval arithmetic on all seven phases. Full trace and report retained on Home Lab under build/long-ppbigpipetrace.*. Local chart in build/qwen4-pp.png. All 18 tests, Ruff and local links passed.

### 2026-12-28 15:05 UTC — M5 warm-up and 1/2/4 sessions completed at 142/174/218 decode tok/s aggregate on first pass. Connection timed out before the next check. PP copy-only time is 792 and 638 ms inside two cached admissions.

### 2026-12-28 15:03 UTC — Cached PP waves had 43224/44823 k_moe_gu launches at gridY=260, consistent with eight rows, no grouped kernel. Prioritize stage-local gate/up and down over the small HC prefill cap. No selector changes.

### 2026-12-28 15:02 UTC — CPU-only tokenization and host input check both passed, native nsys 2026.1.3 available.

### 2026-12-28 15:02 UTC — e7180270c524 failed before model loading. Container libm lacks GLIBC_2.43 required by the host compiler. Host ctypes loaded both libraries. Qwen result saved in results/nsys/qwen4-pp-full.csv.

### 2026-12-28 15:01 UTC — Submitted native 2.7.1 with K up to 5, split KV, 16 rows and slots, 2 GB archive. Raw inputs and outputs stay in build/.

### 2026-12-28 15:01 UTC — 76406b2db03c succeeded. NVTX shows 24 admissions, 2.90M kernels. HC up accounts for 465/457 ms per GPU over 3 waves. Clean M5 built successfully (74ed98f6), pinned identical replay files for code prompts.

### 2026-12-28 15:00 UTC — Saved results/workloads/qwen4/mtp-first.csv and prior-art links. Repeat medians were 6216 → 8031 tok/s. First 95 ms stock result remains unexplained. Prepared cold 8×64 fixed-round HC probe in build/hcprobe.sh.

### 2026-12-28 14:59 UTC — fc950b2e38e1 succeeded, all 64 short K1 checks passed. First-use native 131/136 ms vs guarded 104/100 ms, previous slowdown did not repeat. PP test library built in build/pphu5.

### 2026-12-28 14:56 UTC — Q35 prefill invokes k_hcu_pf3 twice per layer. Try isolated grid cap with PP and TP width guard. No changes to operation order.

### 2026-12-28 14:54 UTC — PP runner wraps Engine methods and HTTP waves with NVTX, captures CUDA graph nodes for the entire process. Use NG=2 ARCHS=86 with native build.sh, clean 2.7.1 sources.

### 2026-12-28 14:54 UTC — Verified all 208 common and Mistral files in ../build/ref271 against tag v2.7.1. Existing broker Nemo image is 2.7.0. Use the release sources.

### 2026-12-28 14:53 UTC — Separated Qwen4 workload measurements from mixed workloads before adding Mistral. Replaced incremental README comparisons with native vs guarded, removed stale duplicated experiment queue. Existing measurements preserved.

### 2026-12-28 14:52 UTC — Compare original engine and accepted builds on matched inputs. Search official code and benchmark logs for SM86 Qwen4, record quant and timing differences. Trace prefill, decode and inter-stage work with Nsight Systems, compare unprofiled runs.

### 2026-12-28 14:46 UTC — f86b652c9fe9 finished. [PP replay](docs/P1-DISPATCH.md#two-stage-pp-input-experiment) matched 12288 IDs, draft counts, prefixes and steps with persistent scheduling off, no decode gain. Broker config check passed again. No jobs outstanding.

### 2026-12-28 14:43 UTC — Stock PP repeat changed 10/24 messages, pack repeat 2/24. Both kept identical prefix lengths. Stock repeat ran slower despite unchanged 21/19 placement, no aggregate PP speed claim.

### 2026-12-28 14:42 UTC — Queued ppbigfixeddeepstockround and ppbigfixeddeeppackround under the same K1 and 6 GB archive.

### 2026-12-28 14:42 UTC — Pack repeat 2 differed from pack 1 at output indices 511 and 501 on last wave. Both had identical prefixes. Test FLASH_PPB_PERSIST=0 to isolate asynchronous lookahead.

### 2026-12-28 14:40 UTC — Unprofiled PP HTTP pair took 9.164 s stock vs 9.202 s packed over two warm waves. Isolated GEMV gain survived in stage traces, not client wall time. Leave opt-in.

### 2026-12-28 14:38 UTC — Trace confirmed 840 and 780 input packs on separate stages. Patch applied cleanly on v2.7.1. Raw cubin comparison keys differed by filenames, then all 83 text and 104 constants matched after stripping filename and anonymous namespace IDs. 18 tests passed.

### 2026-12-28 14:36 UTC — Compare stock and opt-in PP separately from the TP1 profile. Test all active calls through the same QEngine release.

### 2026-12-28 14:35 UTC — PP pair returned identical IDs and prefix lengths for 24 requests. Wave 1 session 6 accepted 222 vs 223 drafts. Returned step counts diverged at index 268. Repeat both variants.

### 2026-12-28 14:33 UTC — [TP1 ABBA](results/workloads/qwen4/mtp-projections.csv) matched all four native references at +0.49% decode. [Kernel evidence](docs/P1-DISPATCH.md#gateup-and-int8-follow-up-on-sm86) includes negative results and prior art.

### 2026-12-28 14:30 UTC — PP f01048b82d38 enables packed input only in the two-card experiment. Compare stock f1f1aded7b1f. First wide pair showed a sub-percent change.

### 2026-12-28 14:30 UTC — Direct xpack plus gemv_w8p<1> matched all 15 narrow shapes. At m8 it improved both input projections but regressed on output. Test only m4–8 K2048 N12288/9216 using native per-device scratch in stock QEngine PP.

### 2026-12-28 14:29 UTC — Slim W8 long loop cut registers to 72 but increased stalls and lost 8% on 12288 rows. First packing bench compile lacked the NT template, reusing the engine definition.

### 2026-12-28 14:27 UTC — Candidate c45485b3b2cc for isolated wide output. For narrow PP test removal of the preload-all branch to cut registers without changing K grouping.

### 2026-12-28 14:27 UTC — QEngine narrow W8 hoisting increased registers 116 to 138 and hurt 12288x2048. Shared-first MoE was slower than default. Relinked only gemv.cu for 2048x4096 wide candidate.

### 2026-12-28 14:26 UTC — NCU: alternate byte conversion raised W8 registers 52 to 57. 128-block output took 20.47 to 19.26 us, large input almost unchanged. Narrow input regressed, keep separate. Gate fixed branches 90 to 91% DRAM, insufficient for adoption.

### 2026-12-28 14:25 UTC — Build/deep*-perm.txt showed 19.936 to 18.208 us on 2048x4096 m16 but 40.032 to 40.672 on narrow 12288x2048 m8. Tile branch saved under 1% for 256 experts.

### 2026-12-28 14:24 UTC — Live local response and QEngine logs report 6.0 GB, eight slots and 229376 tokens. Gate NCU on 8 matched layers shows 90% peak DRAM, 80 registers and 9.60 long scoreboard stalls per issue. Test fixed tile count and W8 dequantization or shape constants.

### 2026-12-28 14:23 UTC — Only Qwen4 host archive changed. gpu config reload returned no restart required. Profile 16-row 256-expert case with clock and cache control off.

### 2026-12-28 14:22 UTC — Source plan: inspect broker configuration and live model logs, QEngine source and Nsight counters. Search English SM80 W8A16, low-batch MoE and PP sources via Home Lab and gh. Require compatible layout, exact results and unprofiled gains. Watch cache state and stage ownership.

### 2026-12-28 14:19 UTC — a6d1449ed1c2 exited 0. [HTTP and PP results](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) checked 192 records, all 512 tokens. PP 855 vs guarded TP1 819 cached tok/s, overlapping wave times and higher median TTFT. No PP equivalence claim.

### 2026-12-28 14:18 UTC — PP mode B split 21/19. k_route_f in step_layer.cuh implies m <= 8 on both stages. No 9–16 row port for this workload. Peer copies 10 MiB in 3.197 ms over 280.979 ms.

### 2026-12-28 14:15 UTC — [Fixed-order control](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) matched all 12288 IDs, cache lengths, draft counts and step sizes. HTTP aggregate 657 to 819 tok/s with unequal replies. Both PP cards loaded all local experts.

### 2026-12-28 14:12 UTC — Submitted PP pair with separate Nsight run between repeats. Native library, FLASH_PAR=pp, no fast arm.

### 2026-12-28 14:12 UTC — Guarded reverse HTTP 23.769 / 5.055 / 4.884 s, native 27.623 / 6.551 / 6.352 s. These are throughput observations only.

### 2026-12-28 14:10 UTC — Native refbig2 also differed from native refbig1 on all 24 complete HTTP messages, despite 16/16 hits. Schedule varied. Use start_begin, set_sampling, 2048-row prefill calls, start_finish and step_batch.

### 2026-12-28 14:09 UTC — 16/16 hits at 6 GB for both builds. 20 cached steps, 310.919 ms span. Exclusive gate 66.382 ms, W8 45.306, down 37.777, H2D 3.416. Capture inputs have eight distinct lengths per wave.

### 2026-12-28 14:06 UTC — Queued reverse HTTP and direct control. Keep token traces under ignored build/.

### 2026-12-28 14:06 UTC — Guarded 6 GB hit all 16 continuations, 286086 cached and 464 fresh tokens over two waves. Check repeatability in reverse order.

### 2026-12-28 14:04 UTC — 2 GB HTTP comparison had different admission order and cache coverage, 5/3 vs 6/4 hits. No equivalence claim. Compare native repeats and fixed-order engine calls.

### 2026-12-28 14:03 UTC — Queued 6 GB fast/native control and cached fast Nsight capture after 2 GB pair.

### 2026-12-28 14:02 UTC — Native 2 GB archive overflowed (build/long-ref1.log). Only 5/8 then 3/8 requests reused history. Test capacity before interpreting kernel effects.

### 2026-12-28 14:00 UTC — Launched native then guarded with identical HTTP settings, forced step_batch and K1.

### 2026-12-28 14:00 UTC — Use eight 18k slices from parallel_ab.py histories over loopback without touching broker settings. Inspect HTTP timing and output digests.

### 2026-12-28 13:59 UTC — Use local history traces, QEngine server API and Nsight traces to verify cache hits, output equality and bottlenecks before measuring two-card PP.

### 2026-12-28 13:57 UTC — Home Lab 067d63f45e8e exited 0. [Final K0 replay](docs/QENGINE-271.md#single-session-regression-check-after-the-mtp-changes) matched 30,885 output IDs and all cache and prompt lengths, +41.89% throughput vs historical native. No new full-logit audit. No service changes.

### 2026-12-28 13:54 UTC — Final K0 job 067d63f45e8e checked 32 turns each in build/p1final-{146633,251567}.log, 66.748 and 89.789 s. Await 410k before computing totals.

### 2026-12-28 13:52 UTC — Router job 58332b4b659b rejected the fast profile with INT8 routing disabled and completed stock step_batch. [Compatibility](docs/P1-DISPATCH.md#compatibility) records the two runtime negatives and the positive replay. Keep other checkpoints and PP separate.

### 2026-12-28 13:50 UTC — Two GPUs, FLASH_PAR=pp, one shared 229376 context. Nonzero arm returned −1 with topology message, stock then completed a batched step. [Guarded single-GPU K1/K2](results/workloads/qwen4/mtp-guard.csv) matched all native references. 18 tests passed after updating offline evidence labels.

### 2026-12-28 13:48 UTC — A clean build changed one stock CUDA section, so repeat K0 on the exact guarded binary rather than extrapolating the earlier 96 turns. Existing private reference files are read only.

### 2026-12-28 13:47 UTC — Same-day fast e7a42ef455bc 90.670 vs 91.061 s at 259k. Host check build/p1hostcheck.log passed for actual Plan/Layer types with synthetic layouts (TP1, PP, TP2, alternate formats and missing weights). Comparing clean guard build vs bf4be1d8 after normalizing anonymous-namespace IDs found only dn_core2_seg_kernel<8> changed, in unchanged stock ops.cu.

### 2026-12-28 13:46 UTC — 18 tests passed. Added model-specific PP and transfer roadmap based on pinned QEngine 2.7.1 sources. Glimmer 1.5 30B INT4 has its own dense engine; installed NemoChonk MXFP4 routes 10 of 512 experts.

### 2026-12-28 13:45 UTC — Job 864de8f5fa34 succeeded, [second ABBA](results/workloads/qwen4/mtp-active.csv) confirms +1.85% K1 N8, no measurable change at N1/N4. [Warm control](results/workloads/qwen4/mtp-warm.csv) did not reproduce cold TTFT difference. Adopt inactive-column reuse.

### 2026-12-28 13:43 UTC — Put support checks at the serial Worker::set_serving lifecycle transition before sm86_arm selects kernels. Preserve 2.4.0 API. First two active N8 rates 1067.36 and 1069.15, vs 1047.98 for first baseline.

### 2026-12-28 13:42 UTC — GitHub latest release v2.7.1 and HEAD both 6c62e6df. NCU 85ac2b64a2ac measured stock gate 157 registers, 24.33% active warps vs 80 and 47.34%. PP stage ngpu can be 1, so explicitly exclude p.pp(). Warm 4cffaeed43a8 completed, results to analyze.

### 2026-12-28 13:38 UTC — Owner asks for mechanism and profiler data in commits, supported formats and PP applicability. PP stages call trunk_b and violate its first && last CHECK with a nonzero arm. Skip invalid PP launch. K0 259.141 s, all 30,885 IDs and cache lengths match.

### 2026-12-28 13:36 UTC — First two windows 66.77 / 91.06 s, +34.3 / +37.6% throughput against historical native. Repeat previous fast for 259k (larger relative drift, +1.64% time).

### 2026-12-28 13:34 UTC — 6f03fa0e0508 succeeded. [NCU](results/ncu/mtp-down-reads.csv) confirms L1 load sectors −63%, L2 reads −45%, DRAM bytes −1.4%. [Report](docs/P1-DISPATCH.md) covers initial ABBA, both Nsight traces and microbenchmarks.

### 2026-12-28 13:33 UTC — Use Nsight Compute to distinguish fewer activation reads from a change in bandwidth. Capture 8 launches following 8 cases × 24 matching launches. Disable clock and cache control.

### 2026-12-28 13:33 UTC — Candidate bf4be1d8 compiled. compare_cubin.py shows only sm86_down_rows changed among 1809 text and 2090 constant sections. K0 145k matched in 66.77 s. No changes to the live service.

### 2026-12-28 13:31 UTC — be2c12f43ad7 prefill matched, largest exclusive costs gate 15.35%, dense 13.59%, HC down 9.8%. ad01ab2f7412 passed all 48 bitwise cases. Normal down gained 11% at 48/256 experts, lost 3% at 10. Debug 1-warp path slower by 21–30%. Dense b747c6e01d8e passed 9/9 but large layers 17–20% slower.

### 2026-12-28 13:30 UTC — 775cb69bda61 trace confirms 259 steps of 16 rows, gate 23.6%, down 15.1%, W8 14.9% exclusive. c85d7bf8e76f active-row reuse 81.9 → 72.6 µs for 16/256, pitch neutral. 550dcb4eea17 invalid benchmark warp cap, rerun corrected.

### 2026-12-28 13:29 UTC — Dense 10b0062b8041 had a macro compile failure, fixed in build/p1w16* for 550dcb4eea17. Add reversed BA K1 runs with repeated N1/N4 to test whether first-token effect persists.

### 2026-12-28 13:29 UTC — ABBA K1 N8 +14.34% decode, −10.12% total duration. N1 and N4 +1.37% and +1.35% decode. N1 first-token time +12.7 ms across two cold starts, needs more checks. All 24 records validated against stock.

### 2026-12-28 13:27 UTC — B1/B2 at 8 sessions: 1050.73 and 1048.58 tok/s, A1 917.58. Check possible cold start cost separately. Test wide INT8 weight lookahead with unchanged warp ranges alongside MoE experiments.

### 2026-12-28 13:27 UTC — A1 and B1 both match. Test 24-float shared pitch (reduce row bank aliasing) and duplicate row zero for inactive activation lanes (reduce unnecessary reads). No production kernel edits.

### 2026-12-28 13:26 UTC — Owner prioritizes multi-session improvements while preserving single-session throughput. Verified original fast library equals 66fb84cb, gold files present and replay script source matches.

### 2026-12-28 13:24 UTC — Checkpoint 8a581cc. Use the same short prompts and isolated telemetry library for both traces. No broker or live image changes.

### 2026-12-28 13:24 UTC — Both draft depths matched 13,312 generated tokens by request hash, cache lengths (all zero), draft counters and step aggregates. At K2 N8 full batches took 19.38 vs 19.43 ms; 24 rows stay stock. K1 N8 throughput +14.7% vs native, single check.

### 2026-12-28 13:22 UTC — Corrected context confirmed (448 periods). K1 test rates 313/793/1047 decode tok/s. Expert stats reset at each start, sum successive deltas within each process to recover decode misses. Compiled isolated telemetry via a copy after patch -o failed across filesystems. Export verified.

### 2026-12-28 13:20 UTC — Corrected wide shape flag (3 for 9–16, shape only). 18/18 tests passed. Keep timing binaries unchanged.

### 2026-12-28 13:20 UTC — Job 9bd9aae4a131 cancelled and container stopped. Matched 275 steps at K1 N1 but context 1536 and all experts resident. Exclude this smoke run. Pass fixture pool through max_t (FLASH_KV_POOL_TOKENS unused in 2.7.1).

### 2026-12-28 13:17 UTC — Preparing real-model replay. Native f1f1aded and previous fast 66fb84cb match broker image. Use its Python environment because host lacks tokenizers.

### 2026-12-28 12:46 UTC — GPU 0 isolated checks passed (411e15a5ae5d)

Home Lab RTX 3090, c0f342b sources matched, candidate library bfc6972730e1… identified but not exercised. [GDN](results/microbench/gdn-rows-gpu0.txt) matched both references across 24 steps per shape. [MoE](results/microbench/moe-rows-gpu0.csv) had nonzero outputs and no mismatches. At one_warp=0 median reductions in summed gate and down durations across 9–16 rows were 4.7%, 11.4%, 14.5% for 10/48/256 experts. Gate alone regressed at 10. No end-to-end inference claims. The optional telemetry271.patch reports zero eligibility above 8 even where mtp271 selects wide kernels. No service changes.

### 2026-12-28 12:45 UTC — Verified remote sources and idle cards. Queue GDN and MoE checks with separate logs.

### 2026-12-28 03:20 UTC — Expert kernels for 9–16 rows, compiled only

Added [moe_rows.cuh](kernels/moe/moe_rows.cuh): `sm86_shared_gate_rows`, `sm86_gate_rows` and `sm86_down_rows`. They read the engine's own grouped job lists and write the same buffers. [mtp271.patch](engine/patches/2.7.1/mtp271.patch) selects them at 9–16 rows for KF4 experts with INT8 shared groups on one GPU. Conditions and register counts are in [P1-DISPATCH](docs/P1-DISPATCH.md#dependent-rows-and-916-rows).

Finding: stock `k_moe_gu_g` always holds four row tiles and takes 157 registers, so three blocks fit per SM. Two tiles are enough for 16 rows, and the new kernel takes 80, or six blocks. Stock down already has a one-job lookahead, so a gain there is less certain.

CPU checks:
- Library SHA-256 `bfc6972730e1…`. No stack or spills in the three kernels.
- PTX activation arithmetic follows the stock order: SiLU × up × routing weight, clamp, scale. The shared kernel stores the product before the routing weight as fp32.
- A brute-force check of 9–16 rows and every group count covers each (job, tile) once and keeps the stock split of jobs between down warps.
- Against the previous `mtp271` library, three kernels were added and none removed. In the engine module, the 491 existing kernels have the same instructions. Only label numbers and address-table offsets moved, because the module has one more global buffer.

Added [moe_rows_bench.cu](bench/moe_rows_bench.cu) with [bench_moe_rows.sh](bench/bench_moe_rows.sh). It builds and has not been run. No GPU job was submitted.

### 2026-12-28 02:52 UTC — Review of the MTP rows and search of saved traces

Re-read the new kernels and patch against `k_dn_conv_b`, `k_dn_qk`, `k_dn_rec_bq` and `trunk_b`. No defect found. The GPU check is still required.

Main finding: history lookup is off in the test and live profiles, although the engine enables it by default. Offline replay of recorded assistant text estimates 1.16–1.53× on visible text and 1.08–1.22× including reasoning, for one session with seven drafts. The first version of this estimate gave about 2× because recorded turns also contain tool output. The script now strips it and fails if a turn does not start with its input. Evidence and limits are in [OPENCODE-MTP](docs/OPENCODE-MTP.md#history-lookup-is-disabled). `switch_ab.sh` takes a fourth argument to enable lookup.

Rejected from traces and source, without a GPU run:
- Two fast 8-row passes for 16 rows: the stock dense kernels already read weights once for 9–16 rows.
- Deduplicating experts between rows: the job list already holds each selected group once.
- Gaps between steps: [54r](results/memory/host54r.csv) shows 0.072 ms of waiting per step without a profiler. The larger gaps are profiler overhead.

Smaller leads: the MTP layer always runs stock kernels, and its draft head computes every verification row although one per session is used. At six rows the [stock counters](results/ncu/ncu-reference-b6.csv) give 4.95 GB read per step, or 5.3 ms at the nominal 936 GB/s, against 8.1 ms measured on fast.

### 2026-12-28 02:30 UTC — Dependent-row GDN and 9–16-row profile, compiled only

Added [rec_rows.cuh](kernels/state/rec_rows.cuh) (`sm86_conv_rows`, `sm86_rec_rows`): one block per segment walks draft rows in order. [mtp271.patch](engine/patches/2.7.1/mtp271.patch) uses them whenever `m != nseg` with rec8, and at 9–16 rows switches to a reduced profile (GDN, attention, index selection and preparation, merge). Dense, router, expert and HC kernels stay stock there: they hold eight packed rows, and the engine uses grouped experts from nine. [qsa_pipe.cuh](kernels/attention/qsa_pipe.cuh) gained the engine's minimum of 16 tiles per split, which applies from 11 rows. A brute-force check of 1–39,999 tiles found no split mismatch.

CPU build on Home Lab: 34/34 targets, library SHA-256 `88ba226425dc…`. Against the previous `mtp271` library, 1,798 of 1,800 kernels are byte-identical. The attention pipe was only renamed (same bytes). `dn_core2_seg_kernel<8>` in the shared `ops.cu` differs in register numbering with identical source, so ptxas is not fully deterministic. PTX floating-point sequences of the new kernels follow `k_dn_conv_b`, `k_dn_qk` and `k_dn_rec_bq<1>`. This supports but does not prove bit-exactness. `sm86_rec_rows` uses 48 registers against 56.

Recorded evidence for the size of the prize: at six rows stock GDN takes about 825 µs per step ([NCU](results/ncu/ncu-reference-b6.csv)), and attention at eight rows was 74 → 36 µs per layer under the profiler. At 16 rows most of the step remains in stock dense, expert and HC kernels, so the full K=0 gain should not be expected from this change alone.

Added [gdn_rows_bench.cu](bench/gdn_rows_bench.cu) with [bench_gdn_rows.sh](bench/bench_gdn_rows.sh) (builds, not run). Fixed [p0_report.py](replay/p0_report.py): one repeat now gives `needs_repeats`, different outputs give `outputs_differ`, and worst TTFT and p95 ITL are compared.

### 2026-12-28 02:18 UTC — Where decode headroom remains

Read saved traces and patches only, no GPU run. Correction to the 02:12 estimate: the engine reads an INT4 head ([RESULTS](docs/archive/RESULTS.md), “two-stage INT4 head read”), not the 8 bits assumed there. The model now gives 2.98 GB per step at 430k, consistent with the measured 3.06 GB, and a memory limit of 3.43 ms. Fast 2.7.1 is at about 65% of it on the 410k window and 67% on 145k. Compute limits remain uncalibrated.

Share of the memory limit by group in [sys635](results/nsys/sys635.csv) (v63, GPU 0, profiled): head 97%, INT8 projections with router 76%, experts 65%, HC 51%. The profiled gaps between kernels (about 19% of the span) mostly disappear against unprofiled step time, so launch overhead is not yet a proven target. Expert kernels take about 354 µs per step longer in the 410k trace than in the 145k one ([sys447](results/nsys/sys447.csv), [sys445](results/nsys/sys445.csv)), possibly from groups outside VRAM.

[mtp271.patch](engine/patches/2.7.1/mtp271.patch) disables the recurrent GDN specializations whenever drafts add rows (`m != nsg`) and all specialized decode paths above 8 rows. K=1 with more than four full sessions therefore runs stock decode kernels. Proposed order: (1) extend fast paths to dependent rows and 9–16 rows, (2) measure `experiment/dn-hc-prefetch`, then HC and experts, (3) expert misses at long context, (4) long-prompt attention. Start with a short K=1 baseline and traces at 1, 4 and 8 sessions instead of the full P0 matrix. Awaiting the owner's decision.

### 2026-12-28 02:12 UTC — Project review and memory floor from `gpu-lab`

Read-only review, no code changed and no GPU job run. Recomputed the 2.7.1 totals from raw JSONL (363.986 → 256.197 s confirmed) and passed 15/15 offline tests. `gpu_lab.sol` already parses Qwen4-35B-A3B. With our 868 GB/s read rate and assumed average bits (experts 4.25, dense/KV 8, router/state 16, compute limit disabled) it gives 3.24 GB and 3.73 ms per single-row step near 440k context. NCU measured 3.06 GB on v40 (2.4.0), or 3.53 ms at the same rate, so the assumed widths are slightly high and 3.73 ms is an estimate rather than a true bound. The 410k window decodes at 5.30 ms per token on fast and 8.21 ms on native, about 65–70% and 43–45% of the memory limit. Six synchronized rows at K=0 (10.4 ms against 6.78) and one session at K=2 (7.27 ms against 4.63, MTP head excluded) are both near 65%. Remaining single-session decode headroom is at most about 1.4–1.5×. Larger visible losses are first-turn prefill and staggered admission, which P0 should confirm.

Found a defect in [p0_report.py](replay/p0_report.py): with one repeat the spread is 0, so `exceeds_variation` is true for any gain, even when outputs differ (reproduced with synthetic +0.5%). It also does not compare TTFT or inter-token latency between arms. The planner defaults to two repeats, so this needs `--repeats 1` or a missing run. Fix before the P0 runs. `trace_cost.py` already reports exclusive time, so idea (2) in the 02:09 entry is unnecessary. The default plan is 270 direct and 270 broker runs, so choose a smaller first matrix. At 02:11 UTC both cards held NemoChonk with no active requests and an empty queue.

### 2026-12-28 02:09 UTC — Reviewed local clone of `Dyluhn/gpu-lab`

Read `/Users/aleksei/Projects/gpu-lab` (`fdca710`, Apache-2.0): `README.md`, `docs/PERFORMANCE.md`, `docs/RADIANCE_RESULTS.md`, `gpu_lab/feedback/{judge,rank}.py`, `gpu_lab/perf/Performance.lean`, and `gpu_lab/hardware/nvrtc.py`. It is a solid, disciplined harness/gating toolkit (mainly tested on AMD R9700/ROCm + Radiance; NVIDIA CUDA backend is experimental, `nvrtc.py` is a 65-line single-file wrapper). Notably, `Performance.lean` formally checks **rational arithmetic of performance verdicts, drift, monotonicity, and roofline lower bounds** — not CUDA/HIP kernel math. Ideas worth adapting later (no migration): (1) strict ABBA `judge.py` verdict taxonomy (`failed`/`incomplete`/`regressed`/`inconclusive`/`within_margin`/`improved`) and envelope checks in `replay/p0_report.py`; (2) `rank.py` sweep-line `exclusive_ms` vs `mixed_ms` overlap accounting for trace ranking; (3) protected interactive-latency guards, `max_drift_pct`, and `Marks{origin,best,absolute}` monotonicity for P1/P4; (4) compact `--brief` JSON feedback loop at our SM 8.6 / QEngine level (with `qe_debug_logits` as the real numerical anchor, and Lean claim-checking as an optional P4 idea only).

### 2026-12-28 02:03 UTC — P1 dispatch contract and graph-key isolation tests

Inspected QEngine 2.7.1 batch CUDA Graph key (`step_rows.cuh:1173`) and per-op shape/layout guards in `qfn271.patch` and `mtp271.patch`. Implemented offline [replay/p1_dispatch.py](replay/p1_dispatch.py) with collision-free `BatchGraphKey` (including exact `selected_ops` tuple), strict stock fallback for unknown/unmeasured shapes (`m > 8`), and hard safety guards (dependent rows, single GPU, `S16=1`, `dec_split=8`, `has_shared_expert`, scratch bytes). Documented in [docs/P1-DISPATCH.md](docs/P1-DISPATCH.md) and added 7 unit tests in [tests/test_p1_dispatch.py](tests/test_p1_dispatch.py). All 15/15 unit tests pass offline. No CUDA kernels changed. Next: review `Dyluhn/gpu-lab` per user request.

### 2026-12-28 01:59 UTC — Optional P0.3 telemetry patch and stock counter wiring

Inspected `capi_step.inc` and `tier_cache.cuh` (`Worker::ec_stats()` calls `ec_collect()` and scans all `ec_slots_`, so it stays per-trial rather than per-step). Discovered stock QEngine 2.7.1 already exports `qe_draft_stats` and `qe_expert_cache_stats`. Added optional host-only [telemetry271.patch](engine/patches/2.7.1/telemetry271.patch) touching only untouched `src/models/qfn/capi_step.inc` to export `qe_debug_last_batch` (`{active_segments, total_rows, kb, launch_groups, fast_eligible, launch_seq}`), verified dry-run clean on both `build/271` and `build/base271`. Wired all three counters into [replay/p0_direct.py](replay/p0_direct.py) with clean fallback when absent, extended [tests/test_p0_harness.py](tests/test_p0_harness.py), and updated [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md). All 8 unit tests pass offline. Note: `telemetry271.patch` is not yet compiled on Linux/CUDA.

### 2026-12-28 01:55 UTC — P0 runners, planner, report, QEngine review, and offline tests

Implemented [replay/p0_direct.py](replay/p0_direct.py), [opencode/p0_broker.py](opencode/p0_broker.py), [replay/p0_report.py](replay/p0_report.py), [replay/p0_plan.py](replay/p0_plan.py), `reconstruct_messages()` in [replay/p0_fixture.py](replay/p0_fixture.py), and [tests/test_p0_harness.py](tests/test_p0_harness.py). Reviewed against QEngine 2.7.1 sources in `build/271/src/models/qfn/` and fixed real edge cases before GPU runs: guarded `qe_debug_logits` to `n=1, k=0`, flagged that `qe_set_ignore_eos` is a no-op in `qfn` (recording `effective_stop_policy` from `engine.fns`), labeled `proposed_drafts_basis="upper_bound_k"`, added explicit `prefill` event logging and `non_step_pct` separation, anchored broker `t0` at barrier release, separated `logits_verified` from token `equivalent`, recorded `env` snapshot metadata, and added `--native-lib` / `--fast-lib` / `--with-fast-defaults` to `p0_plan.py`. Confirmed `reconstruct_messages()` produces 24/24 exact token ID matches across `short`, `long`, and `prefix` tiers. All 8 unit tests pass offline. Next: wait for GPUs to clear (or prepare further offline analysis/review) before running the P0 matrix.

### 2026-12-28 01:48 UTC — P0 fixture and baseline audit

Audited `opencode/parallel_ab.py` and `opencode/parallel_report.py` (private history inputs, moving source slices, `n`-dependent slicing, live CLI metadata, admission races, buffered SSE timing, ambiguous `(prompt - cached, tokens)` matching, and `prompt > 1000` filtering). Built the deterministic, shareable [p0-coding-v1 fixture](replay/fixtures/p0-coding-v1.json) and [generator/validator](replay/p0_fixture.py) from committed public sources at `f7c85f0`, covering `short` (9,587 total prompt tokens), disjoint `long` (94,126), and zero-BPE-merge `prefix` (12,282 shared tokens) tiers across `decode_sync`, `simultaneous`, `staggered`, and `prefix_reuse` schedules for `n ∈ {1,2,4,8}`. Documented the audit and comparison matrix in [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md). Verified stdlib integrity, tokenizer round-trip, byte-exact rebuild (`ba0b5a05ee7274ca` / `c1c55bffa30e8b3a`), and 18 unchanged rows from `parallel_report.py`. Next: build the P0 direct-engine and broker runners with `request_id`-keyed telemetry and repeat-aware reporting.

### 2026-12-27 14:39 UTC — Project handoff

Added the resume protocol and moved live status out of the roadmap. The [recorded client and server data](results/opencode) still reproduce 18 report rows. No hardware experiment or service change was needed. Start P0 with the fixture described above.
