# Research roadmap

See [WORKLOG.md](WORKLOG.md) for current progress and the next action. This document defines priorities and acceptance criteria. [The project overview](README.md) summarizes completed measurements. The first test case is Qwen4-35B-A3B on QEngine 2.7.1.

| Priority | Decision | Prerequisite |
|---|---|---|
| P0 | Where does time go under changing load, and how can we verify identical computation? | [Existing concurrency measurements](docs/OPENCODE-MTP.md) |
| P1 | Which kernel should run for each observed shape? | Reproducible P0 baseline |
| P2 | When should we use one GPU, two independent replicas, pipeline parallelism or tensor parallelism? | P0 and a validated single-GPU profile |
| P3 | Which methods transfer to Muse Glimmer and NemoChonk Nano? | Validated workflow on Qwen4, plus P2 for dual-GPU tests |
| P4 | Which parts of profile selection are worth automating? | Successful transfer to another model |

## P0. Reproducible workload and correctness baseline

1. Prepare shareable coding tasks with short and long inputs. Freeze token IDs, output limits, arrival schedules, KV settings and engine revision. Reserve private OpenCode sessions for a separate realism check.
2. Separate three scenarios. Start decode after all prompts have been processed, submit requests simultaneously through the broker, then test staggered arrivals and departures during generation. Cover 1, 2, 4 and 8 sessions with K=0, 1 and 2. Test long-prefix reuse separately.
3. Record active segments, actual verification rows, selected path, draft and verification time, expert misses and PCIe transfers per step. Correlate these with queueing and prefill. Repeat final timings without profiling, reversing the order of the builds.
4. Compare native and fast using the same server path, including a forced `step_batch` control. Test the default client path separately. For fixed inputs and step order, compare token IDs, accepted drafts, cache boundaries and complete logit rows. If the unmodified server changes its output between paths, isolate that difference before attributing it to a patch.

**Done when** saved data can reconstruct time to first token, inter-token latency, throughput per session and per group, end-to-end duration and variation across repeats. Distinguish time waiting for another session’s prefill from kernel execution. A mismatch rules out a claim of equivalence. If the observed gain falls within run-to-run variation, retain the baseline.

## P1. Runtime kernel selection

Start with one and two interactive sessions. Compare current implementations against specializations for four and six verification rows with multi-token prediction (MTP). For four and eight sessions, rank 12, 16 and 24 rows by total time spent at each shape in P0. Include partial batches. Prioritize prefill scheduling if the main loss occurs before generation starts.

- Select implementations per operation using actual row counts, segment boundaries, state layout and available memory. Matrices with the same dimensions may represent independent rows or dependent state updates.
- Build a small dispatch table from measurements. Use the original implementation for unknown shapes. Check buffer bounds, rounding order and CUDA Graph reuse. If a shape can select different kernels, distinguish them in graph keys or recapture the graph.
- Hold K constant initially. Treat adaptive draft depth as a separate hypothesis and compare it with the best fixed K on task duration and per-session latency.

**Done when** the engine selects verified paths across 1 → 2 → 4 → 8 → 1 sessions without reloading the model. Gains over the existing fast build must survive switching overhead, with matching results and no repeatable regression in interactive latency. Raising the row limit in [the patch](engine/patches/2.7.1/mtp271.patch) alone is insufficient.

## P2. Pipeline parallelism and memory placement

The [current Qwen4 profile](docs/P1-DISPATCH.md#compatibility) excludes PP. A PP stage can report `ngpu == 1` while owning only a subset of layers. A two-card run of that profile tests rejection only.

The [two-device trace](docs/P1-DISPATCH.md#both-pipeline-stages-in-one-trace) points to cache transfers during admission and eight-row MoE jobs during decode. Separate archive saves from restores and test stage-local expert jobs, keeping the original group lists and summation order. Validate the residual at each stage boundary, state commits, final-stage MTP and CUDA Graph reuse before comparing against stock PP and the single-card winner. Keep the global selector and device scratch out of concurrent stages until ownership is explicit.

| Configuration | Question |
|---|---|
| Single GPU | At what total KV size do expert misses and transfers limit latency? Can the other card remain available? |
| Independent replicas | How much work can two queues finish? How do long sessions affect load balance? |
| Pipeline parallelism (PP) | How long does each stage sit idle with one request or several? Does an uneven layer split help? |
| Tensor parallelism (TP) | How much of a step goes to communication and synchronization? |

The original two RTX 3090s use PCIe 3.0 ×4 and 4.0 ×16. Measure the actual transfer route, peak VRAM and headroom for new slots. Compare the same workload within the capacity of every configuration, then measure maximum capacity separately. Independent replicas cannot pool memory for one request.

**Done when** we can choose a configuration separately for single-request latency, concurrent throughput and maximum useful context. Prefer the simpler configuration if PP offers no benefit for the target metric.

## P3. Transfer to other models

Confirm the exact weight identifiers, revisions, formats and support in existing engines first. Establish each model’s own baseline and verify numerical equivalence under its native execution path.

1. **[NemoChonk Nano 95B / Mistral 5 Nano](https://github.com/bpx03/QEngine/blob/v2.7.1/docs/models/mistral-5-nano.md)**. Start with the installed OpenUncensored QEngine checkpoint on two 3090s. Its MXFP4 routed experts, width 3072 and top-10 routing need the Mistral engine. Measure single-stream MTP first, then 2/4/8 sessions, expert traffic from RAM and inter-card transfers. Keep the Strata IQ3_XXS build as a separate experiment. A change in quantization cannot establish an equivalent-output speedup.
2. **[Muse Glimmer 1.5 30B](https://github.com/bpx03/QEngine/blob/v2.7.1/docs/models/muse-glimmer-1.5.md)**. The [single-card baseline](README.md#muse-glimmer-15-30b-on-one-rtx-3090) covers the matching INT4 and assistant revisions, 1/4/8 sessions and separate prompt and decode profiles. This dense 52-layer model has no routed experts. Check `k_chunk` on long prompts and distinguish projection bandwidth, local/global attention and DFlash-2 proposal/verification on natural conversations with prefix reuse. Keep a two-card comparison separate.

For each model or new quant, freeze the checkpoint and engine revision. Use Nsight Systems to rank operations, then Nsight Compute to test a specific bottleneck. Require matching outputs and repeated unprofiled gains against that same format, including a single-session regression check. Keep experimental changes isolated from the broker defaults.

**Done when** each combination has baseline measurements, output checks and a list of applicable optimizations. Profile the new model again if its bottleneck differs.

## P4. Profile selection tool

Start with validated profiles for specific GPU, engine and weight combinations. After confirming transfer, automate repeated steps such as hardware detection, a public benchmark, compatible kernel selection, output verification and reporting. Validate on an independent machine. Keep the original profile if performance gains cannot be reproduced or correctness is unverified.

## Recording results

Use a short commit subject for one change. In the body, state the hypothesis, baseline, configuration, result, variation and scope of validation. Separate harness changes from optimizations so they can be checked independently. For negative results, record what evidence would justify revisiting them. Keep [earlier experiments](docs/archive/FINDINGS.md) available for comparison.
