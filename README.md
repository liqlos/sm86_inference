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

## What the first case study showed

| Test on one RTX 3090 | Observed result | Scope |
|---|---|---|
| [96 turns, one session, no drafting](docs/QENGINE-271.md) | 363.986 → 256.197 seconds, **42.07% higher throughput** | Includes weight placement. All 30,885 full output row hashes matched the QEngine 2.7.1 reference. |
| [Equal weight residency](docs/QENGINE-271.md#controlling-for-weight-placement) | 137.392 → 100.648 seconds, **36.5% higher throughput** | One 410,477-token window using the same library. This is a separate comparison. |
| [Concurrent requests with one draft token per step](docs/OPENCODE-MTP.md) | At 2, 4 and 8 sessions, aggregate generation rose from 322, 334 and 404 to **369, 419 and 441 tokens/s**, respectively. | One trial per configuration. Requests overlapped for only part of each run. Full logit equivalence remains unverified for this workload. |
| [Eight synchronized sessions, K=1](docs/P1-DISPATCH.md#what-explains-the-speedup) | **918 → 1050 tok/s** for the wider decode path. A separate comparison measured **1049 → 1068 tok/s** after reducing activation reads. | Two ABBA series against the preceding fast build. Direct decode after short prompts, excluding prefill and broker queues. |

The concurrent workloads have different timing boundaries. Prompt processing can interrupt generation, the active batch shrinks as requests finish, and verification may exceed a specialized kernel’s row limit. The [roadmap](ROADMAP.md) tracks these costs separately.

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
