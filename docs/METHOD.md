# How QEngine was studied on GA102

The objective was elapsed time on the real workload. Instruction changes, active warp counts and individual matrix speeds served as intermediate checks. The [journal](archive/RESULTS.md) records the chronology and links to primary sources. The [findings ranking](archive/FINDINGS.md) collects the winning and rejected variants.

## Sources of hypotheses

1. We fixed the QEngine revision, weights, GPU, PCIe width, power limit, and KV, archive and graph settings. In the source, we traced a step from the server to CUDA functions. We checked matrix shapes, summation order, alignment, buffer lifetimes and the point where execution switches to another algorithm.
2. We searched for English-language publications on GA102, skinny GEMV, SASS control codes, register banks, exact top-k and GPU memory latency. We checked code and revisions with gh and compared findings with the PTX ISA and NVIDIA guides. An observation on another chip supplied a hypothesis to test on the 3090.
3. On a reproducible input, we separated prompt processing from generation, copies, CPU pauses and history restoration. We first estimated the fraction of time spent in a section. Eliminating a section that takes 10% of the time, for example, gives a speedup ceiling of 1/0.9 ≈ 1.11× if all other costs remain unchanged.
4. We changed one factor in a microbenchmark, checked outputs and inspected what the compiler actually generated. For the final evaluation, we returned to the full workload without a profiler. When a version contains several changes, its ranking reflects their combined effect.

## From the server to the hardware

| Level | Tools and checks | Example |
|---|---|---|
| Request | [session_traces.py](../replay/session_traces.py) and [session_replay.py](../replay/session_replay.py) restore recorded turns. [workload.py](../replay/workload.py) loads all inputs before starting the decode timer. [parallel_ab.py](../opencode/parallel_ab.py) releases OpenCode requests through a barrier. | [Timer differences](OPENCODE-MTP.md) |
| Timeline | Nsight Systems, SQLite export and [trace_cost.py](../tools/profile/trace_cost.py). We checked overlap between kernels and copies and distinguished costs within a step from gaps between launches. | [Kernels](../results/nsys/sys535.csv), [transfers](../results/nsys/sys535-xfer.csv) |
| Block and warp | Nsight Compute, [counters.py](../tools/profile/counters.py), [pc_sample.py](../tools/profile/pc_sample.py). We compared DRAM/L2 load, data waits, SM occupancy, register pressure and local memory accesses. | [HC](../results/ncu/ncu-hc-address.csv), [gate](../results/ncu/ncu-gate-pad.csv) |
| Machine code | ptxas, cuobjdump, nvdisasm, readelf, CuAssembler. We matched LDG, MMA, FFMA, barriers and control fields to the source. [compare_cubin.py](../tools/hardware/compare_cubin.py) checks sections of two builds. | [Instruction markers](../results/hardware/decode-marks.jsonl), [time](../results/hardware/decode-marks.csv) |
| Independent measurements | [silicon.cu](../tools/hardware/silicon.cu), [bank_timing.cu](../tools/hardware/bank_timing.cu), [warp_timing.cu](../tools/hardware/warp_timing.cu). Dependent chains, physical registers, clock64, globaltimer and SM number. [sass_control.py](../tools/hardware/sass_control.py) makes local changes to instruction issue control. | [YIELD check](../results/attention/qsa-sass59.csv). Manual cubin edits were excluded from the final 2.7.1. |
| Memory | NVML, nvidia-smi, [pcie.py](../tools/profile/pcie.py), [cache_stats.py](../tools/profile/cache_stats.py), engine messages and the container's memory.swap.current. We compared startup placement with misses during execution. | [PCIe](../results/memory/pcie1-410k-pair.csv), [experts](../results/opencode/parallel-memory.txt) |
| Correctness | Compute Sanitizer memcheck, racecheck and synccheck on individual kernels. [compare_replay.py](../replay/compare_replay.py), [head_audit.patch](../engine/patches/2.4.0/head_audit.patch), [kv_probe.py](../replay/kv_probe.py) for checking IDs, cache boundaries, logits and data conversions. | [Scope of 2.7.1 verification](QENGINE-271.md) |

One decision based on counters illustrates the tradeoff. Three K/V buffers allowed deeper overlap of loading and computation, but used 66,560 bytes of shared memory. Only one block remained on each SM. [Time rose from 989 to 1112 µs](../results/attention/qsa-3-stage.csv). This tested whether a gain in one place paid for the change in resource allocation across the SM.

## Parts of the implementation that changed

* **Projections and MoE.** KF4 and W8 permutations, read order, INT8 tiles, joint gate/up execution, splitting down and reducing partial sums. We checked that the router retained the same set of experts. See [down_one.cuh](../kernels/moe/down_one.cuh), [pp_gate_stream.cuh](../kernels/prefill/pp_gate_stream.cuh).
* **HC and GDN.** We divided work among warps and blocks, changed the number of groups processed at once and the way intermediate data was passed. Dependent rows in one segment require state updates in order. See [hc_groups.cuh](../kernels/state/hc_groups.cuh) and [mtp271.patch](../engine/patches/2.7.1/mtp271.patch).
* **Attention and head.** We checked QSA partitioning, K/V loading, exact index selection, ties at the selection boundary and BF16 candidate recomputation. Checks on real logits exposed expensive full passes that rarely occurred on random data. See [qsa_pipe.cuh](../kernels/attention/qsa_pipe.cuh), [idx_sample.cuh](../kernels/attention/idx_sample.cuh), [head_select.cuh](../kernels/projection/head_select.cuh).
* **Placement.** We reused temporary buffers with nonoverlapping lifetimes, changed index and transfer chunk sizes and prepared archive pages. We compared native with fast, then stock with fast in one library at identical placement. The second comparison isolates the contribution of the compute path. These percentages cannot be added.

## Sessions, MTP and context

N is the number of active sessions. K is the upper bound on draft tokens proposed ahead per session per MTP step. The main model verifies the proposals. At K=2, zero, one or two drafts may be accepted. The acceptance rate alone does not determine speed. Verifying rejected proposals also takes time.

A full batch can contain up to N × (1 + K) rows for verification. One slot can produce several dependent rows. Two sessions at K=2 give up to six rows, within the limit of eight for some of our kernels. Four sessions at K=2 give up to twelve. The limit applies to the specific trunk_b branch. Other changes, such as input preparation and weight placement, act separately. The slot limit sets server capacity, and the number of occupied slots changes at each step.

The card has a shared budget for weights, KV, slot state, working buffers and graphs. As the pool grows, some experts may be served through RAM. The cost depends on miss frequency, PCIe transfers and the ability to overlap them. Zero OS swapping does not mean zero CPU → GPU traffic. The [control for two pool sizes](../results/opencode/parallel-mix.txt) covers six requests without MTP. [The 410,477 window](QENGINE-271.md) confirms that a long context is possible on one card in single-slot mode. It does not test that limit on an eight-slot server with MTP.

## How the implementation is selected

The [server](../broker/serve_ab.py) sets the AB_ARM optimization set at initialization. The [MTP patch](../engine/patches/2.7.1/mtp271.patch) checks the step shape. The specialized trunk_b branch is limited to eight rows and one card. Accelerated recurrent updates require one row per segment. Automatic selection of the fastest variant from measurements has yet to be implemented.

Changing selection conditions requires checking CUDA Graphs. In the [2.4.0 series](archive/FINDINGS.md), graph reuse invalidated the prefill comparison. In the [2.7.1 patch](../engine/patches/2.7.1/qfn271.patch), some prefill keys already include arm.id. Switching decode requires a separate check that the graph corresponds to the selected implementation.

The [plan and verification criteria](../ROADMAP.md) cover dynamic switching, two cards and other models.

* The `experiment/dn-hc-prefetch` branch contains an unmeasured MoE → HC prefetch variant. It is excluded from the final results.
