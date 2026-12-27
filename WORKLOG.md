# Work log

## Resume here

- **Phase** — P0 ready to start on `main`. No new inference runs started during the documentation and layout work.
- **Goal** — [P0 workload and correctness baseline](ROADMAP.md#p0-reproducible-workload-and-correctness-baseline). Keep P1 kernel changes out of this phase.
- **Last verified** — `0a1f872` contains the reorganized project and English reports. Both engine versions compiled in a temporary build tree. The live deployment was not migrated.
- **Next action** — inspect `opencode/parallel_ab.py` and `opencode/parallel_report.py`. Identify private inputs and variable request fields, then implement the first deterministic, shareable coding fixture with fixed token IDs and output limits. Check the [existing trial limitations](docs/OPENCODE-MTP.md) before choosing comparisons.
- **Recovery** — no project job left running by this session. No known blocker. Before remote work, verify the checkout layout, reservations and active broker profile. Do not assume the published paths exist on the test host.

## Journal

### 2026-12-27 14:39 UTC — Project handoff

Added the resume protocol and moved live status out of the roadmap. The [recorded client and server data](results/opencode) still reproduce 18 report rows. No hardware experiment or service change was needed. Start P0 with the fixture described above.
