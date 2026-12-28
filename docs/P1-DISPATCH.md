# P1 runtime shape-dispatch specification (draft, no kernel changes)

This note prepares the software contract for [P1](ROADMAP.md#p1-runtime-kernel-selection) while GPUs are busy. The table below lists verified paths only. [Pending paths](#dependent-rows-and-916-rows-pending-gpu-checks) are compiled into the MTP build but not verified.

## Existing QEngine 2.7.1 constraints verified in source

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

## Candidate experiment queue (after P0 histograms)

1. Interactive 1–2 sessions: benchmark current paths vs specializations for `m = 4, 6` with MTP (`dependent_rows=True`).
2. Concurrent 4–8 sessions: rank `m = 12, 16, 24` and partial batches by total time spent at each `(nseg, m)` shape in P0.
3. Promote a shape entry from `verified=False` to `verified=True` only with ABBA timing gain exceeding repeat variation and full equivalence checks under the matching server path.

## Dependent rows and 9–16 rows (pending GPU checks)

[mtp271.patch](../engine/patches/2.7.1/mtp271.patch) now keeps specialized kernels active for draft rows. Nothing in this section has run on a GPU.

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

Register counts are from ptxas. They are not a speed measurement. The down change is the less certain of the two.

The packed-input dense, router and HC kernels hold eight rows and stay stock. Above 16 rows the router and GDN gate projections change their summation order, so 16 is the upper bound. The existing graph key covers the selection: the profile is a function of `arm.id` and `m`, and `m` follows from `nseg` and `k` or is stored for ragged shapes.

### Checks to run when a card is free

1. `./bench/bench_gdn_rows.sh`, then queue `build/gdn_rows/gdn_rows_bench`. It compares every output, state and history word with both stock recurrence paths for 15 shapes over 24 steps, including partial acceptance. Pass means `different_words=0` on each line.
2. `./bench/bench_moe_rows.sh`, then queue `build/moe_rows/moe_rows_bench`. It compares every activation and output word with `k_moe_gu_g` and `k_moe_dn_g` for 9–16 rows, three routing densities and both summation modes, then times both sides. Pass means `different_words=0` and nonzero outputs on each line.
3. Replay K=1 and K=2 with 1, 4 and 8 sessions against the stock library through the same `step_batch` path. Token IDs, accepted drafts and cache boundaries must match.
4. Only then compare speed: K=1 at 1, 4 and 8 sessions, two repeats.
