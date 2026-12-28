# Work log

## Resume here

- **Phase** — P0 in progress on `main`. First P0 deliverable (fixture & harness audit) completed locally; no GPU runs started.
- **Goal** — [P0 workload and correctness baseline](ROADMAP.md#p0-reproducible-workload-and-correctness-baseline). Keep P1 kernel changes out of this phase.
- **Last verified** — `p0-coding-v1` built deterministically from commit `f7c85f0a50f68ea2da63ae4a3e7264d61708f303` (103 KiB compressed token IDs). Stdlib `verify`, `--check-tokenizer` round-trip, and byte-exact rebuild all passed. `opencode/parallel_report.py` still outputs 18 rows.
- **Current action** — committing [replay/p0_fixture.py](replay/p0_fixture.py), [replay/fixtures/](replay/fixtures/), [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md) and this log update as a focused checkpoint.
- **Next action** — implement the P0 direct-engine harness (`decode_sync`, `staggered`, `prefix_reuse`) and HTTP/broker harness (`simultaneous`, `staggered`, `prefix_reuse`) consuming `p0-coding-v1` with explicit `request_id` telemetry and report script computing TTFT, ITL, prefill-wait separation, and cross-repeat spread. Run on the GPU host only after verifying checkout layout, reservations, and active broker profile.
- **Recovery** — no project job left running by this session. No known blocker. Local work requires no GPU or SSH; remote deployment remains unmigrated.

## Journal

### 2026-12-28 01:48 UTC — P0 fixture and baseline audit

Audited `opencode/parallel_ab.py` and `opencode/parallel_report.py` (private history inputs, moving source slices, `n`-dependent slicing, live CLI metadata, admission races, buffered SSE timing, ambiguous `(prompt - cached, tokens)` matching, and `prompt > 1000` filtering). Built the deterministic, shareable [p0-coding-v1 fixture](replay/fixtures/p0-coding-v1.json) and [generator/validator](replay/p0_fixture.py) from committed public sources at `f7c85f0`, covering `short` (9,587 total prompt tokens), disjoint `long` (94,126), and zero-BPE-merge `prefix` (12,282 shared tokens) tiers across `decode_sync`, `simultaneous`, `staggered`, and `prefix_reuse` schedules for `n ∈ {1,2,4,8}`. Documented the audit and comparison matrix in [docs/P0-WORKLOAD.md](docs/P0-WORKLOAD.md). Verified stdlib integrity, tokenizer round-trip, byte-exact rebuild (`ba0b5a05ee7274ca` / `c1c55bffa30e8b3a`), and 18 unchanged rows from `parallel_report.py`. Next: build the P0 direct-engine and broker runners with `request_id`-keyed telemetry and repeat-aware reporting.

### 2026-12-27 14:39 UTC — Project handoff

Added the resume protocol and moved live status out of the roadmap. The [recorded client and server data](results/opencode) still reproduce 18 report rows. No hardware experiment or service change was needed. Start P0 with the fixture described above.
