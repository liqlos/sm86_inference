# Low-level GPU optimization for LLM inference

How much faster can an inference engine run on a given GPU **without changing the model’s computation**? This project traces real inference workloads down to CUDA kernels and machine instructions, tests changes against the original engine, and checks whether they save time across a full session.

The first target is NVIDIA Ampere **SM 8.6**. The reference experiments use a GeForce RTX 3090 (GA102), QEngine and Qwen4-35B-A3B with KF4 and DenseINT8 weights. The kernels and measured gains are specific to that combination. The profiling and validation workflow can be applied to other engines and GPUs.

**Supported fast profile:** [QEngine v2.7.1](https://github.com/bpx03/QEngine/releases/tag/v2.7.1), `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207`, one RTX 3090. Use stock QEngine for pipeline parallelism, multi-GPU tensor parallelism and unverified quantizations. The [compatibility checks](docs/P1-DISPATCH.md#compatibility) reject incompatible fast selections. Matching tensor layouts alone do not establish a speedup on another checkpoint.

## Where speedups can come from

| Bottleneck | What we change | What could erase the gain |
|---|---|---|
| Reading weights for a few tokens | Change packed loads, register layout and how warps share inputs across rows. Keep the original weights and all routed experts. | Extra registers cause spills or leave too few active warps to hide latency. |
| Long-context attention and prompt processing | Tile the index search, overlap data transfers with computation and change how blocks divide the reductions. | A deeper pipeline can consume enough shared memory to halve the blocks resident on an SM. A different reduction order can change logits. |
| VRAM pressure | Reuse scratch buffers with disjoint lifetimes so more expert weights stay on the GPU. | Extra residency matters only when it avoids transfers on the critical path. |
| Changing batch shapes | Measure the cost of prefill, decode and draft verification separately. Specialize kernels for the number of rows the GPU actually processes. | A fast single-row kernel may lose its advantage when multiple sessions verify several tokens at once. |

The current patches select some paths by shape. **Automatic tuning and switching among measured winners are planned work.** See the [roadmap](ROADMAP.md).

## How we test a change

1. **Locate the cost.** Replay a fixed request history. Use Nsight Systems to separate kernel execution, host stalls and PCIe transfers. Use Nsight Compute to check memory traffic, warp stalls and occupancy.
2. **Inspect the instructions.** Examine SASS with cuobjdump and nvdisasm. Use small CUDA programs with hardware timers to test instruction dependencies, register access and warp scheduling on the target GPU.
3. **Check the output.** Compare token IDs, cache boundaries and, where available, hashes of every FP32 output logit row. A matching answer alone can hide numerical differences.
4. **Measure again without the profiler.** Compare whole sessions against the same engine revision. Where possible, repeat at equal weight residency to separate kernel gains from memory placement.

[Methods and tools](docs/METHOD.md) · [Experiments that failed](docs/archive/FINDINGS.md#failed-experiments) · [Detailed lab notebook](docs/archive/RESULTS.md)

## Qwen4 on one RTX 3090

Stock QEngine 2.7.1 → guarded SM86 build, tokens/s. Prefill counts uncached input through the first token. Decode excludes the first token per session. Multi-session rates are aggregate, with synchronized decode and no broker queue.

| Workload | Prefill | Decode |
|---|---:|---:|
| [One session, 96 turns, K=0](docs/QENGINE-271.md#single-session-regression-check-after-the-mtp-changes) | 6,560 → 9,089 | 137 → 198 |
| [One short request, K=1](docs/P1-DISPATCH.md#direct-replay-2026-12-28) | 6,216 → 8,031 | 264 → 314 |
| Four short requests, K=1 | 7,744 → 8,661 | 667 → 798 |
| Eight short requests, K=1 | 7,903 → 9,230 | 914 → 1,067 |
| [Eight long histories, K=1](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) | 8,397 → 9,926 | 812 → 974 |
| Same histories, two cached follow-ups | 148 → 275 | 825 → 988 |

Single-request K=1 prefill uses the [median of 30 uncached repeats per build](docs/P1-DISPATCH.md#short-prefill-recheck). The other short numbers compare [native](results/workloads/qwen4/mtp-rows.csv) and [guarded](results/workloads/qwen4/mtp-guard.csv) single trials including first-use costs. With cached histories just 29 new tokens per request pay the cost of restoring state. The long single-session result includes weight placement. See the [equal-residency control](docs/QENGINE-271.md#controlling-for-weight-placement), [dynamic HTTP measurements](docs/OPENCODE-MTP.md#eight-long-histories-with-prefix-reuse) and [two-stage PP experiment](docs/P1-DISPATCH.md#two-stage-pp-input-experiment) for different timing boundaries.

### Comparable hardware

On a single 3090, [QEngine](https://github.com/bpx03/QEngine#readme) reports 298 tok/s on prose and 487 on code. [qwengine](https://github.com/satellitedown/qwengine#readme) reports 313–330 with MTP on two coding tasks using NVFP4. [A dual-3090 vLLM setup](https://github.com/lulakien/qwen4-35b-a3b-2x3090#readme) reports 1,026 aggregate on four coding streams using TP2 and DFlash2. Differences in prompts, quantization, speculation and concurrency preclude ranking these runs against the KF4 replay.

## Inspect the evidence

Run this from the repository root with Python 3.11+ and Bash or Zsh. It reconstructs 18 comparisons from recorded client and engine logs without a GPU, model weights or a running server.

```bash
python3 opencode/parallel_report.py results/opencode/parallel-{native,fast}{0,1,2}.jsonl
```

Fresh runs require separate QEngine sources and model weights. Exact replay of the original private sessions also requires inputs excluded from Git. See the [build and replay notes](docs/QENGINE-271.md), [concurrency protocol](docs/OPENCODE-MTP.md) and [QEngine license](QEngine-LICENSE).

## Repository map

| Directory | Contents |
|---|---|
| [engine](engine) | Version-specific QEngine patches, compatibility headers and build scripts |
| [kernels](kernels) | CUDA implementations grouped by attention, prefill, projections, recurrent state and mixture of experts |
| [bench](bench) | Isolated kernel benchmarks |
| [tools/profile](tools/profile) and [tools/hardware](tools/hardware) | Trace analysis, performance counters, SASS inspection and hardware probes |
| [replay](replay) | Workload preparation, direct engine execution and output comparison |
| [broker](broker) and [opencode](opencode) | Server integration and concurrent client workloads |
| [results](results) | Recorded measurements grouped by workload and subsystem |
| [docs](docs) and [archive](docs/archive) | Methods, case studies and earlier experiments including [QEngine 2.4.0](docs/archive/QENGINE-240.md) |

**Continuing work?** Read [AGENTS.md](AGENTS.md) and the latest [work log](WORKLOG.md#resume-here) first. Local builds and private fixtures belong in the ignored `build/` directory.
