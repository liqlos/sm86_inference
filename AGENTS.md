# Working in this repository

## Resume and record work

1. Read the latest user request and the **Resume here** section of [WORKLOG.md](WORKLOG.md) first. “Continue the project” means resume the recorded next action within the current scope. Reconcile it with `git status -sb`, staged and unstaged changes, recent commits and any recorded live jobs. Preserve unrelated edits. Verify a job before relaunching it.
2. Before starting work, update **Resume here** on disk with the goal, phase, branch, current action and next concrete step. Keep it short enough to read in one screen. Record blockers, uncommitted paths and the last verified result. The latest explicit user instruction takes precedence.
3. Keep the log current throughout the session. Before a long command or service change, record the intended action, host, output path and recovery procedure. Add the job ID as soon as it exists. After each meaningful change, decision, check or failure, refresh the snapshot and append a dated UTC entry under **Journal** with the outcome, evidence path and next step. Save partial progress before switching tasks or waiting. Never mark a submitted job as completed without checking it.
4. At each coherent checkpoint, include the log with the relevant code or docs in a focused commit. Push completed checkpoints to the working branch when authorized. Before stopping, record outstanding jobs, restored service state or what remains unverified. A local handoff must work even before commit. A different clone sees only pushed work.
5. Write entries in English. Link to evidence instead of copying logs, prompts or secrets. Keep one current snapshot, newest journal entries first. Use Git history for older detail. Keep the roadmap for scope and acceptance criteria.

## Task-specific reading

Use the [project map](README.md#repository-map) and the relevant [roadmap](ROADMAP.md) section. Run commands from the repository root unless specified otherwise.

- For P0, read the [concurrency protocol](docs/OPENCODE-MTP.md) and [failed experiments](docs/archive/FINDINGS.md#failed-experiments). Consult the [single-session replay](docs/QENGINE-271.md) for output checks. Its logit evidence does not cover MTP.
- Look up [methods](docs/METHOD.md) as needed. Search the notebook by kernel, flag or symptom before repeating an experiment, e.g. `rg -n -i 'LEND=2|recapture' docs/archive/RESULTS.md`. Read the matching section. Avoid loading the entire notebook, results or build tree. Revisit a negative result only with a new testable hypothesis.
- Preserve weights, routing, every selected expert and numerical results. Compare the same engine version, inputs and verification path. Report the scope of correctness checks. Distinguish engine time, queuing and client latency.
- Check the source revision and layout on the target host. Respect GPU reservations. [switch_ab.sh](broker/switch_ab.sh) replaces the configured profile and restarts the broker on the original test rig.
- Keep private inputs, token traces and reference outputs in ignored `build/`. Commit sanitized evidence under the relevant `results/` subdirectory. Write documentation and lab notes in English. Update the existing report for a topic. Git retains previous revisions.
