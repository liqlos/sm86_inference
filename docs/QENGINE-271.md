# QEngine 2.7.1 · one slot on an RTX 3090 without MTP

This report compares engine time on fixed histories. Changes in weight placement contribute to the overall gain. [The control with identical placement](#controlling-for-weight-placement) covers one window. For parallel requests, see the [separate OpenCode report](OPENCODE-MTP.md).

[Release v2.7.1](https://github.com/bpx03/QEngine/releases/tag/v2.7.1) is dated December 26, 2026, Git 6c62e6df7fdcff2eb86e2636c5f5825da7a6deab. The experiment updated the engine for Qwen4. At the time, the broker still used the w64-240-p17 image. The subsequent transition is described in the [OpenCode measurements](OPENCODE-MTP.md). The source copy for the experiment was extracted with git archive without switching the Home Lab working tree.

## Reproduction

For a local build, point `QENGINE_ROOT` at a Git checkout of QEngine and run [build271.sh](../engine/build271.sh) from the experiment directory with the reference argument for a clean build and without arguments for the accelerated build. The v2.7.1 tag is required in the QEngine repository. The setup used a Release build for sm_86, CUDA 13.3, one RTX 3090 with 24 GiB on PCIe 4.0 ×16, and a 300 W power limit. [qfn271.patch](../engine/patches/2.7.1/qfn271.patch) carries changes to 12 files in the qfn family. A diff after reapplying the patch to the clean tag verified that it matched the accelerated build's sources. See the [archived instructions](archive/QENGINE-240.md) for the older 2.4.0 experiments.

[replay271.sh](../replay/replay271.sh) uses the v2.7.1 server module for both variants. The example runs from the QEngine directory after both builds, with the private history files present in build. Each run uses one card through gpuq. To measure the full set, repeat with 251567 and 406122. When recording again, choose a new common SERIES for all runs to avoid mixing references. Wait for each stage to finish before starting the next.

```bash
for args in 'native 146633' 'fast 146633' 'native 146633 audit' 'fast 146633 audit'; do
    job=$(~/.local/bin/gpuq submit --class normal --cards 1 --project sm86_low_level --name replay271 --max 7m --hold 0 -- \
        "cd state/sm86_low_level && SERIES=repeat271 ./replay/replay271.sh $args" | awk 'NR==1 {print $1}')
    ~/.local/bin/gpuq wait "$job" --quiet || break
done
```

## Comparison conditions

The same Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207 model, TP1, one slot, greedy, K=0, MTP and DFlash disabled, all experts retained. The archive is 6 GB and graphs are 96 MiB. [Three windows](../results/workloads/window-sources.jsonl) contain 32 turns each from one OpenCode history. Engine time runs from the start of a request until the slot is released. Loading, tokenization and tools are excluded. The series speed ratio is calculated from the sums of elapsed times. Each window was run once, without an estimate of variance. CPU compilation of the second library was finishing during the first baseline window.

The accelerated configuration corresponds to v65 from the earlier series. It includes v58 modes, split HC projections hd184, corrected H4 selection pf4096, index buffer reuse REUSE=7, processing in groups of 320 rows, 4 MiB transfers and archive page preparation. Parameters are preserved in the script and in the arm field of each measurement. Losing variants, manual cubin changes, the experimental paired KV format and unfinished MoE → HC prefetch are excluded. The percentages include the effect of VRAM placement.

SHA-256 of the measured libqflash_q35.so files

* native — f1f1aded7b1f02c59d99cb6e08ae472590e03abb8dd1574dee9ed45f4d910da4
* fast — 692f8b39f5540965cd16d5664022287ad20346132e122d06133c6d88284b36a2

The first port (befdc289b873) stopped at the first generation step with cudaErrorInvalidValue. The batched path lacked activation of the optimized step, part of attention and the Rsave_ check when MTP was disabled. Fix d7ddf80. The interrupted run was excluded.

## Difference from the previous baseline

Clean 2.4.0 and 2.7.1 matched on hashes of all 96 inputs and on 95 cache hit lengths. Only 38 of 96 responses matched in full. By window, the counts were 20, 12 and 6. The reason for differences between releases remains unknown. Version 2.4.0 produced 28,868 output tokens and 2.7.1 produced 30,885. Times of 347.685 and 363.986 s respectively therefore describe different amounts of work. The old references cannot be used to verify the new patch.

## Measurements without a profiler

| Input | Response tokens over 32 turns | native, s | fast, s | Speed increase | Groups in VRAM out of 40,960, native → fast |
|---:|---:|---:|---:|---:|---:|
| 144,999 | 9,353 | [89.703](../results/qengine271/271-native-145k.jsonl) | [65.959](../results/qengine271/271-fast-145k.jsonl) | +36.00% | 38,919 → 40,960 |
| 259,021 | 11,885 | [125.253](../results/qengine271/271-native-259k.jsonl) | [89.590](../results/qengine271/271-fast-259k.jsonl) | +39.81% | 35,117 → 40,041 |
| 410,477 | 9,647 | [149.030](../results/qengine271/271-native-410k.jsonl) | [100.648](../results/qengine271/271-fast-410k.jsonl) | +48.07% | 30,079 → 35,538 |
| 96 turns | 30,885 | 363.986 | 256.197 | +42.07% | |

The native jobs in window order were aa9eba4ab4f3, 68dd48943e09, 4a5d5e5d7d59. The fast jobs were 38d10daec580, 50cde5206b51, 3c360af796cf. Placement comes from the expert budget line of each job. On all turns, fast matched the v2.7.1 reference for input hashes, cache hit lengths and all output tokens. Total time to first token fell from 139.553 to 100.779 s. Generation of the remaining 30,789 tokens fell from 224.433 to 155.418 s, or 137.19 to 198.10 tokens/s. Total time saved was 107.788 s, −29.61%.

## Single-session regression check after the MTP changes

Build with `engine/build271.sh mtp`, then point the fast library directory in the replay script at `mtp271`. Keep K=0 and the original private native references. Each column below is one run per window, in seconds.

| Window | [Wide rows](../results/qengine271/mtp-rows-solo.csv) | [Same-day previous fast](../results/qengine271/mtp-control-259k.csv) | [Final guarded build](../results/qengine271/mtp-final-solo.csv) |
|---|---:|---:|---:|
| 145k | 66.771 | — | 66.748 |
| 259k | 91.061 | 90.670 | 89.789 |
| 410k | 101.309 | — | 99.997 |
| All | 259.141 | — | 256.534 |

Jobs in column order were 575001633430, e7a42ef455bc and 067d63f45e8e. The final library (`ee3a87898cc3`) matched all 30,885 output IDs and prompt and cache lengths over 96 turns. Elapsed time was 0.13% above the original fast result. Relative to the historical native run this is 29.52% less time or 41.89% higher throughput, including placement. Only the middle window had a same-day control. These checks do not resolve sub-percent differences. The full logit audit below covers the original fast library only.

## Full logit row verification

The comparison uses qe_debug_logits in a separate run after the standard recomputation of head candidates. At each step, native records a SHA-256 hash of a sequence of 248,320 FP32 values and fast checks it. Both builds also checked IDs against the same reference. All 30,885 rows matched, totaling 7,669,363,200 values. This verifies output on the selected inputs. The internal buffers of 2.7.1 were not all checked separately.

| Input | Reference | Check | Rows |
|---:|---|---|---:|
| 144,999 | [f21fbea35938](../results/qengine271/271-native-145kaudit.jsonl) | [4c8b789e5f41](../results/qengine271/271-fast-145kaudit.jsonl) | 9,353 |
| 259,021 | [0646e8ea7730](../results/qengine271/271-native-259kaudit.jsonl) | [141d5e3305cc](../results/qengine271/271-fast-259kaudit.jsonl) | 11,885 |
| 410,477 | [985309795499](../results/qengine271/271-native-410kaudit.jsonl) | [63706abf1e37](../results/qengine271/271-fast-410kaudit.jsonl) | 9,647 |

## Controlling for weight placement

At 410,477 input tokens, [d1d790ceea8d](../results/qengine271/271-stock-410k.jsonl) runs stock through the same accelerated library with the same memory configuration. All 9,647 IDs and cache hit lengths matched. With 35,538 groups in VRAM for both variants, switching stock → fast reduced time from 137.392 to 100.648 s, about +36.5% in speed. Switching native → stock reduced time from 149.030 to 137.392 s, about +8.5%. It includes rebuilding and placement. Native served 5,459 more groups from RAM. This breakdown covers one window. The percentages cannot be added or transferred to other windows.

## Separating the kernel changes

The [first screen](../results/workloads/qwen4/upstream-attribution.csv) used the first four recorded turns at 145k. Each arm checked the prompt, prefix length and all 853 generated IDs against the original 2.7.1 reference. All 40,960 expert groups fit in VRAM on GPU 1. The rebuilt lab library (`66fb84cb`, SHA-256 prefix) ran each group of profiles in one process with separate graph keys. Here `stock` selects the ordinary path inside this library. The historical release comparison above uses a separate, pristine engine.

The first group ran stock, the decode changes, the prefill changes, both groups, then stock again. Decode reached 208.5 tok/s with the decode changes and 208.9 with both. Stock varied from 140.9 to 154.1 tok/s. Concurrent model loads on GPU 0 disturbed the measurements. All 31 observations are retained, including slow controls. Use this screen to identify combinations worth repeating.

GPU 0 ran [unmodified 2.7.1 and isolated builds](../results/workloads/qwen4/upstream-screen.csv) on the public 766- and 10,238-token inputs. Each build ran both `step_batch([slot])` and `step` at K=0. The n-gram table was shared using QEngine's replica API. All 68 cases across 17 loads matched the stock output IDs, cache lengths and step sizes. These are single-pass checks. See the [upstream comparisons](../engine/patches/2.7.1/upstream/README.md) for repeated trials of selected changes.

The [one-row MoE probe](../bench/qwen4_narrow_bench.cu) checked activations and outputs across four synthetic layers. Apply [narrow](../engine/patches/2.7.1/narrow.patch) and [smallgu](../engine/patches/2.7.1/smallgu.patch) to separate copies of 2.7.1 called `narrow` and `smallgu`. Compile with the same flags as the [attention probes](../engine/patches/2.7.1/upstream/README.md#attention-probes) against stock, adding the parent of both trees to the include path. All bytes matched. CUDA event times per gate/up and down pair were 28.160 µs for stock, 26.904 µs for narrow down and 32.256 µs for split gate/up. [Nsight Compute](../results/ncu/qwen4-narrow.csv) showed why the gate/up split lost time on one stream. The routed launch took 15.33 µs and the separate shared launch added 6.11 µs, against 18.85 µs together in stock. Keep that split out of the serial path.
