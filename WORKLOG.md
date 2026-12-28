# Work log

## Resume here

- **Phase** — P0 tooling + optional P0.3 telemetry patch ready on `main`. All offline work completed locally while GPUs are busy.
- **Goal** — [P0 workload and correctness baseline](ROADMAP.md#p0-reproducible-workload-and-correctness-baseline). Keep P1 kernel changes out of this phase.
- **Last verified** — `engine/patches/2.7.1/telemetry271.patch` dry-run clean on both `build/271` and `build/base271`. `replay/p0_direct.py` binds stock `qe_draft_stats` / `qe_expert_cache_stats` and optional `qe_debug_last_batch` with clean fallbacks. `unittest` 8/8 passing.
- **Current action** — committing [engine/patches/2.7.1/telemetry271.patch](engine/patches/2.7.1/telemetry271.patch), updated [replay/p0_direct.py](replay/p0_direct.py), [tests/test_p0_harness.py](tests/test_p0_harness.py), [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md), and this log.
- **Next action** — while GPUs remain busy, next offline option is drafting the P1 shape-dispatch specification and host-side unit tests (without changing CUDA kernels). When GPUs are free, verify host layout, reservations, `CUDA_VISIBLE_DEVICES`, and active broker profile, then run the `n=1, k=0` logit audit and ABBA timing sweeps via `replay/p0_plan.py`.
- **Recovery** — no project job left running by this session. Blocker for live runs: GPUs currently busy (user reported). Local work requires no GPU or SSH.

## Journal

### 2026-12-28 01:59 UTC — Optional P0.3 telemetry patch and stock counter wiring

Inspected `capi_step.inc` and `tier_cache.cuh` (`Worker::ec_stats()` calls `ec_collect()` and scans all `ec_slots_`, so it stays per-trial rather than per-step). Discovered stock QEngine 2.7.1 already exports `qe_draft_stats` and `qe_expert_cache_stats`. Added optional host-only [telemetry271.patch](engine/patches/2.7.1/telemetry271.patch) touching only untouched `src/models/qfn/capi_step.inc` to export `qe_debug_last_batch` (`{active_segments, total_rows, kb, launch_groups, fast_eligible, launch_seq}`), verified dry-run clean on both `build/271` and `build/base271`. Wired all three counters into [replay/p0_direct.py](replay/p0_direct.py) with clean fallback when absent, extended [tests/test_p0_harness.py](tests/test_p0_harness.py), and updated [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md). All 8 unit tests pass offline. Note: `telemetry271.patch` is not yet compiled on Linux/CUDA.

### 2026-12-28 01:55 UTC — P0 runners, planner, report, QEngine review, and offline tests

Implemented [replay/p0_direct.py](replay/p0_direct.py), [opencode/p0_broker.py](opencode/p0_broker.py), [replay/p0_report.py](replay/p0_report.py), [replay/p0_plan.py](replay/p0_plan.py), `reconstruct_messages()` in [replay/p0_fixture.py](replay/p0_fixture.py), and [tests/test_p0_harness.py](tests/test_p0_harness.py). Reviewed against QEngine 2.7.1 sources in `build/271/src/models/qfn/` and fixed real edge cases before GPU runs: guarded `qe_debug_logits` to `n=1, k=0`, flagged that `qe_set_ignore_eos` is a no-op in `qfn` (recording `effective_stop_policy` from `engine.fns`), labeled `proposed_drafts_basis="upper_bound_k"`, added explicit `prefill` event logging and `non_step_pct` separation, anchored broker `t0` at barrier release, separated `logits_verified` from token `equivalent`, recorded `env` snapshot metadata, and added `--native-lib` / `--fast-lib` / `--with-fast-defaults` to `p0_plan.py`. Confirmed `reconstruct_messages()` produces 24/24 exact token ID matches across `short`, `long`, and `prefix` tiers. All 8 unit tests pass offline. Next: wait for GPUs to clear (or prepare further offline analysis/review) before running the P0 matrix.

### 2026-12-28 01:48 UTC — P0 fixture and baseline audit

Audited `opencode/parallel_ab.py` and `opencode/parallel_report.py` (private history inputs, moving source slices, `n`-dependent slicing, live CLI metadata, admission races, buffered SSE timing, ambiguous `(prompt - cached, tokens)` matching, and `prompt > 1000` filtering). Built the deterministic, shareable [p0-coding-v1 fixture](replay/fixtures/p0-coding-v1.json) and [generator/validator](replay/p0_fixture.py) from committed public sources at `f7c85f0`, covering `short` (9,587 total prompt tokens), disjoint `long` (94,126), and zero-BPE-merge `prefix` (12,282 shared tokens) tiers across `decode_sync`, `simultaneous`, `staggered`, and `prefix_reuse` schedules for `n ∈ {1,2,4,8}`. Documented the audit and comparison matrix in [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md). Verified stdlib integrity, tokenizer round-trip, byte-exact rebuild (`ba0b5a05ee7274ca` / `c1c55bffa30e8b3a`), and 18 unchanged rows from `parallel_report.py`. Next: build the P0 direct-engine and broker runners with `request_id`-keyed telemetry and repeat-aware reporting.

### 2026-12-27 14:39 UTC — Project handoff

Added the resume protocol and moved live status out of the roadmap. The [recorded client and server data](results/opencode) still reproduce 18 report rows. No hardware experiment or service change was needed. Start P0 with the fixture described above.
