# P1 runtime shape-dispatch specification (draft, no kernel changes)

This note prepares the software contract for [P1](ROADMAP.md#p1-runtime-kernel-selection) while GPUs are busy. **No CUDA kernel is modified here**, and no unmeasured shape (`m > 8`) is promoted.

## Existing QEngine 2.7.1 constraints verified in source

From `build/271/src/models/qfn/step_rows.cuh`, [qfn271.patch](../engine/patches/2.7.1/qfn271.patch), and [mtp271.patch](../engine/patches/2.7.1/mtp271.patch):

| Operation / check | Constraint in 2.7.1 | Source location |
|---|---|---|
| `trunk_b` fast branch | `m <= 8`, `ngpu == 1`, `first() && last()`, `state16_mode() == 1` | `mtp271.patch:27` |
| `gdn_conv` / `gdn_rec` | `m == nseg` (independent rows only), `state16_mode() == 1`, `abn == 1` | `mtp271.patch:8,17` |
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
