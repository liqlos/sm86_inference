# Working in this repository

Start with the [project map](README.md#repository-map) and the relevant [roadmap](ROADMAP.md) section. Run commands from the repository root unless specified otherwise.

- For P0, read the [concurrency protocol](docs/OPENCODE-MTP.md) and [failed experiments](docs/archive/FINDINGS.md#failed-experiments). Consult the [single-session replay](docs/QENGINE-271.md) for output checks. Its logit evidence does not cover MTP.
- Look up [methods](docs/METHOD.md) as needed. Search the notebook by kernel, flag or symptom before repeating an experiment, e.g. `rg -n -i 'LEND=2|recapture' docs/archive/RESULTS.md`. Read the matching section. Avoid loading the entire notebook, results or build tree. Revisit a negative result only with a new testable hypothesis.
- Preserve weights, routing, every selected expert and numerical results. Compare the same engine version, inputs and verification path. Report the scope of correctness checks. Distinguish engine time, queuing and client latency.
- Check the source revision and layout on the target host. Respect GPU reservations. [switch_ab.sh](broker/switch_ab.sh) replaces the configured profile and restarts the broker on the original test rig.
- Keep private inputs, token traces and reference outputs in ignored `build/`. Commit sanitized evidence under the relevant `results/` subdirectory. Write documentation and lab notes in English. Update the existing report for a topic. Git retains previous revisions.
