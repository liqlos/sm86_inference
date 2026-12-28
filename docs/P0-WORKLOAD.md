# P0 workload specification and baseline audit

This document implements the first step of [P0](ROADMAP.md#p0-reproducible-workload-and-correctness-baseline): auditing the existing concurrent OpenCode harness, freezing a shareable deterministic coding fixture (`p0-coding-v1`), and defining the comparison matrix before running new GPU experiments.

## Audit of `opencode/parallel_ab.py` and `opencode/parallel_report.py`

| Location | Issue | Impact on fair A/B |
|---|---|---|
| `opencode/parallel_ab.py` (`windows`, `build/history-*.json`) | Reads private local OpenCode history exports | Cannot be shared, reproduced on another machine, or committed to Git |
| `opencode/parallel_ab.py` (`sources`) | Reads live repository files with `[:14000]` character truncation | File paths moved after `d66ea6d`; edits shift prompt text and tokens |
| `opencode/parallel_ab.py` (`end = len(history) - n * 500 - i * 300`) | History slice shifts with `n` | `n=2`, `n=4` and `n=8` do not reuse the same underlying tasks |
| `opencode/parallel_ab.py` (`opencode run`) | Invokes live OpenCode 2.6.7 CLI | Adds variable system prompts, metadata, and service fields per run |
| `opencode/parallel_ab.py` (`threading.Barrier(n)`) | Releases all requests simultaneously into the broker | Admission order races; only simultaneous arrival is covered |
| `opencode/parallel_ab.py` (`first`/`last`, `samples`) | Uses buffered SSE chunk timing and 0.5 s `/status` polling | Cannot measure true TTFT, ITL, prefill waits, or per-step batch shapes |
| `opencode/parallel_ab.py` (output JSONL) | Omits engine revision, library hash, KV pool, K, path, and repeat index | Saved trials cannot reconstruct exact run configuration or variance |
| `opencode/parallel_report.py` (`choices` match) | Joins client JSONL to `.times` by `(prompt - cached, tokens)` | Ambiguous if identical prompts produce equal output lengths |
| `opencode/parallel_report.py` (`if prompt > 1000`) | Drops short requests from server log parsing | Breaks short-input correctness and latency fixtures |
| `opencode/parallel_report.py` (`start`/`end`) | Estimates generation start from Docker end timestamp minus eval time | Cannot separate queueing, prefill stalls, active segments, or draft vs verify cost |

Both scripts remain unchanged so `python3 opencode/parallel_report.py results/opencode/parallel-{native,fast}{0,1,2}.jsonl` continues to reproduce the 18 recorded rows. Reserve private OpenCode CLI sessions for a separate realism check.

## Trial limitations shaping P0 comparisons

From [OPENCODE-MTP.md](OPENCODE-MTP.md) and [QENGINE-271.md](QENGINE-271.md):

1. **Server path changes output without any CUDA patch.** On the fixed single-request check at `K=2`, stock QEngine 2.7.1 gave different hashes under `step` vs forced `step_batch` (`0e740eaad695` vs `2ba3e0fd4f58`), while `native` and `fast` matched under `step_batch`. Every comparison must isolate `native_step`, `native_step_batch`, and `fast_step_batch`.
2. **One run per cell has no variance bound.** Repeat final untimed measurements and reverse build order (`forward`, `reversed`, e.g. `A, B, B, A`).
3. **Full logit equivalence does not cover MTP.** The 30,885-row logit hash check applies only to single-slot `K=0` replay. P0 must check token IDs, accepted drafts, cache boundaries, and logit rows on the MTP paths separately.
4. **Batch-shape thresholds confound kernel vs scheduling costs.** In [mtp271.patch](../engine/patches/2.7.1/mtp271.patch), `trunk_b` enables the fast branch only for `m <= 8`. Four full `K=1` segments fit (`m=8`), while `K=2` exceeds it (`m=12`), and eight full segments hit `m=8/16/24`. P0 must record actual `nsg` and `m` per step alongside queueing and prefill waits.
5. **Memory placement changes with KV settings and active slots.** Freeze KV pool size, `max_seqs`, archive size, graph budget, and record host-backed expert counts per run.

## Frozen fixture: `p0-coding-v1`

- Generator / validator: [replay/p0_fixture.py](../replay/p0_fixture.py)
- Manifest: [replay/fixtures/p0-coding-v1.json](../replay/fixtures/p0-coding-v1.json)
- Compressed token IDs: [replay/fixtures/p0-coding-v1.tokens.json.gz](../replay/fixtures/p0-coding-v1.tokens.json.gz) (103 KiB, deterministic gzip)
- Source commit: `f7c85f0a50f68ea2da63ae4a3e7264d61708f303` (public repository files only; no private history exports)
- Engine target: QEngine `2.7.1` (`6c62e6df7fdcff2eb86e2636c5f5825da7a6deab`)
- Tokenizer / template hashes recorded in manifest; special control sequences (`<|`, `<think>`, `</think>`) in excerpts are escaped and verified absent from user payloads
- Task IDs and token IDs are invariant across `n ∈ {1, 2, 4, 8}` (`n` selects `tasks[:n]`)

| Tier | Tasks | Prompt tokens | Total prompt | `max_tokens` | Max `n=8` KV reserved | Purpose |
|---|---:|---|---:|---:|---:|---|
| `short` | 8 | 766–1,661 | 9,587 | 512 | 15,872 / 229,376 | Fast correctness, full logit audit, CI checks |
| `long` | 8 | 8,189–15,351 | 94,126 | 1,536 | 106,496 / 229,376 | Realistic cold coding concurrency (disjoint files) |
| `prefix` | 8 | 12,316–12,322 (`shared_prefix=12,282`) | — | 512 | 106,496 / 229,376 | Long-prefix cache reuse (zero BPE merges across split) |

### Separated scenarios

| Scenario | Tiers | `decode_start` | Arrival schedule (`n=8`) | `max_tokens` (`n=8`) |
|---|---|---|---|---|
| `decode_sync` | `short`, `long` | `after_all_prefill` | `[0, 0, 0, 0, 0, 0, 0, 0]` ms | uniform (`512` / `1536`) |
| `simultaneous` | `short`, `long` | `immediate` | `[0, 0, 0, 0, 0, 0, 0, 0]` ms | uniform (`512` / `1536`) |
| `staggered` | `short`, `long` | `immediate` | short: `0..2450` ms step `350`; long: `0..8400` ms step `1200` | short: `[512,256,384,192,512,256,320,160]`; long: `[1536,768,1152,512,1536,640,1024,384]` |
| `prefix_reuse` | `prefix` | `after_prefix_warmup` | `[0, 0, 0, 0, 0, 0, 0, 0]` ms | uniform (`512`) |

For `prefix_reuse`, warm `shared_prefix_ids` once before admitting the measured batch so every `n ∈ {1, 2, 4, 8}` (including `n=1`) verifies `cached_tokens == 12282`.

### Comparison matrix

- Arms: `native_step`, `native_step_batch`, `fast_step_batch`
- Session counts: `1, 2, 4, 8`
- Draft depths: `K = 0, 1, 2`
- Stop policies: `ignore_eos_to_max_tokens` for fixed-step kernel/control runs; `eos_or_max_tokens` for broker realism checks
- Repeat order: `forward` and `reversed`
- Required per-request / per-step telemetry fields are frozen in `manifest["telemetry_fields"]` (covers `active_segments`, `verify_rows`, `selected_path`, `draft_ms`, `verify_ms`, `expert_misses`, `pcie_h2d_bytes`, `queue_wait_ms`, `prefill_wait_ms`, `ttft_ms`, `itl_ms`, `e2e_ms`, `accepted_drafts`, `proposed_drafts`, `output_sha256`, `logit_row_sha256`).

## Runners, planner and reporting

- Direct engine runner: [replay/p0_direct.py](../replay/p0_direct.py) (`decode_sync`, `staggered`, `prefix_reuse`). Feeds frozen integer `token_ids` directly to `Engine.start`, records per-step `(active_segments, verify_rows, step_ms, tokens_out)` and per-prefill `interrupted_slots` events, and attributes neighboring prefill durations to `prefill_wait_ms`.
- HTTP/broker runner: [opencode/p0_broker.py](../opencode/p0_broker.py) (`simultaneous`, `staggered`, `prefix_reuse`). Reconstructs exact chat messages via `reconstruct_messages()` (verified 24/24 exact token ID matches across `short`, `long`, and `prefix`), sends `X-Request-Id` without OpenCode CLI metadata, and records SSE chunk ITL (`itl_basis="sse_chunk"`).
- Report and comparator: [replay/p0_report.py](../replay/p0_report.py) (stdlib only). Validates required `telemetry_fields`, joins strictly by `request_id`, separates `decode_only_tps` from `agg_gen_tps` (same `step_tok_sum` numerator) and `prefill_wait_ms`, ranks `(nsg, m)` shapes by total step time, computes ABBA repeat spread, requires two repeats before calling a difference real, compares worst TTFT and p95 ITL between arms, and reports `equivalent` and `logits_verified` separately.
- Sweep planner: [replay/p0_plan.py](../replay/p0_plan.py) (dry-run by default). Emits balanced `forward`/`reversed` (ABBA) command sequences and keeps `--audit-logits` restricted to `n=1, k=0` separate from timing runs. Supports `--native-lib`, `--fast-lib`, and `--with-fast-defaults`.
- Offline tests: [tests/test_p0_harness.py](../tests/test_p0_harness.py) (mock `Engine`, local mock SSE server, schema/repeat/comparison/planner checks).

### QEngine 2.7.1 `qfn` findings from source review

1. **`qe_set_ignore_eos` is not implemented in `src/models/qfn/`.** Calling it is a no-op on Qwen4 2.7.1; `max_tokens` acts as a cap via `qe_set_limit(slot, max_tokens - 1)`, and EOS may terminate early. `p0_direct.py` checks `engine.fns` at runtime and records `effective_stop_policy` honestly.
2. **`qe_debug_logits` returns only the last head row (`capi_control.inc:532`).** `p0_direct.py` enforces `n=1` and `k=0` when `--audit-logits` is enabled.
3. **`qe_draft_stats` and `qe_expert_cache_stats` already exist in stock QEngine 2.7.1.** `p0_direct.py` binds both automatically when exported: `qe_draft_stats` gives exact per-request `proposed_drafts`/`accepted_drafts` deltas (`proposed_drafts_basis="qe_draft_stats"`), and `qe_expert_cache_stats` gives trial-level `expert_cache_delta` (cold reads, misses, copies, resident/cold groups, p90 misses/step) with zero per-step `ec_collect()` overhead. Without `qe_draft_stats`, `p0_direct.py` falls back to `proposed_drafts_basis="upper_bound_k"`.
4. **Optional zero-overhead P0.3 launch telemetry patch: [telemetry271.patch](../engine/patches/2.7.1/telemetry271.patch).** Touches only `src/models/qfn/capi_step.inc` (untouched by `qfn271.patch` and `mtp271.patch`; dry-run clean on both `build/271` and `build/base271`). Exports `qe_debug_last_batch` (`{active_segments, total_rows, kb, launch_groups, fast_eligible, launch_seq}`) as 6 host integer stores with zero CUDA event, stream, or graph impact. `p0_direct.py` detects it automatically (`verify_rows_exact_source="qe_debug_last_batch"`).
5. **`FLASH_PROF_STEPS=a,b` is built into `capi_step.inc:612`** for Nsight Systems capture of batched decode steps when profiling begins.

## Verify without a GPU

```bash
python3 replay/p0_fixture.py verify
python3 replay/p0_fixture.py summary
python3 -m unittest discover -s tests -v
python3 replay/p0_plan.py --mode direct --tiers short long prefix --repeats 2 --with-fast-defaults | head -n 20
```

With the repository's tokenizer files in `build/tokenizer` and `build/replay-env`:

```bash
build/replay-env/bin/python replay/p0_fixture.py verify --check-tokenizer
```

## Next P0 step (when GPUs are free)

On the GPU host, verify checkout layout, reservations, `CUDA_VISIBLE_DEVICES` (single card), `PYTHONPATH` (`build/native271/engine/server`), and active broker profile. Run the separate `n=1, k=0` `--audit-logits` correctness pass first, then run untimed ABBA sweeps via `p0_plan.py` (direct first, broker separately) and summarize with `p0_report.py --compare native_step_batch fast_step_batch`.
