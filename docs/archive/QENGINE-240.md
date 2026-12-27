# Archived QEngine 2.4.0 demo and build

[Main version 2.7.1](../../README.md) · [Results for this series](FINDINGS.md)

## Demo on Mac

The following commands describe the historical single-request setup with K=0.

From the repository root on Mac, run `./replay/try.sh`, wait for the ready message, and open the [chat](http://127.0.0.1:18386/). SSH access to homelab and a prepared directory on Home Lab are required. The script reserves GPU 1 through gpuq and connects two local ports over SSH. The job has a three-hour limit and releases the card after an hour without a new request. The script prints the stop command. After a tunnel disconnect, use `./replay/try.sh JOB_ID`. Select a text file to send a long example. History is available in the tab, and prompt text is not written to the chat log.

In Compare kernels mode, both variants run on the same loaded weights after warmup. The conversation cache is cleared for each attempt, and IDs are checked before percentages are printed. Time includes prefill, generation, and slot release. External wait time also includes request parsing, tokenization, and network time. Launch overhead matters for short responses. Stock kernels use the same optimized memory layout. A separate baseline run compares against the original library.

The [measurement log](RESULTS.md) separates kernel effects from placement of weights between RAM and VRAM. Under heavy load, results depend substantially on PCIe width and the number of groups in RAM. The best percentage does not apply to every session. Speed gains are calculated as baseline time divided by candidate time, minus one. Files in results contain anonymized timings and counters for rechecking.

## Build and run on Home Lab

The historical working directory was `~/Projects/homelab/ai/qengine/state/sm86_low_level`. The build uses CMake/Ninja, CUDA 13.3, C++20, and QEngine sources from local Git at the hash in [build.sh](../../engine/build.sh). `./engine/build.sh` builds the patch in build, `./engine/build.sh reference` builds the original engine in build/reference, and `./engine/build.sh kf` builds the experimental KF4 load rearrangement in build/kf. To check the full row, add `AUDIT_HEAD=1` to both builds. See [head_audit.patch](../../engine/patches/2.4.0/head_audit.patch) for verification details. Libraries for comparison and the demo are stored under separate names in build, including v40.so for chat and installed.so from the qengine:w64-240-p17 image. Python and the weight path can be overridden with PYTHON and MODEL.

All GPU runs go through the queue. This historical example runs from `~/Projects/homelab/ai/qengine` with public text for a trial request. The queue command is stored on the machine. Pass private data through a file with restricted permissions.

```bash
~/.local/bin/gpuq submit --class normal --cards 1 --max 5m --hold 0 --project sm86_low_level --name sm86-prompt -- \
    'cd state/sm86_low_level && echo "Explain how the L2 cache works" | QE_LIB=build/v40.so ./replay/run.sh prompt --max-tokens 256'
```

After work is complete and the required results have been transferred to Mac, the working copy on Home Lab can be archived. The build directory contains reproducible builds and private verification data. Do not delete the demo library or reference responses in use during experiments.

Peak memory for the separate down microbenchmark, sampled by nvidia-smi every 35 ms, was 622 MiB at f78c2b638b40 and 606 MiB under Nsight Compute at 55d509c27465. For such runs, use `--shareable --vram 685M` in the queue. A model run occupies the entire card.

## Private sessions

`build/` on Mac and Home Lab also contains private example tokens and reference responses for replay. The text can be recovered from the tokens. Do not add them to Git or attachments. Remove them with the other temporary data after comparisons are complete. The [log](RESULTS.md) retains aggregates, selection rules, run IDs, and anonymized timings. This sample uses two local source trees. For another sample, specify the required roots and time cutoff.

```bash
python replay/session_traces.py --source "$PROJECT_ONE" --source "$PROJECT_TWO" --cutoff 1797980395128 --output build
```

Preparing windows requires Python 3.12 with tokenizers 0.22.2, jinja2, and local tokenizer.json and chat_template.jinja in build/tokenizer. Files are created with restricted permissions and are never overwritten. For a fixed 32-turn history, use `--turns 32 --history --target 406122 475136` and input build/history-406122.json. Set the same FLASH_KV_ARCHIVE_GB=6 budget on both sides in this mode. Qwen responses are generated, and the previously recorded history is inserted before the next turn. Ordinary replay appends the generated response. Both modes use recorded tool results.

This historical example runs inside one gpuq job from the laboratory directory. The processes run sequentially on one physical card. Use a new name for the private reference when repeating the run.

```bash
export FLASH_GRAPH_MB=96
./replay/run.sh baseline build/session-245760.json --record build/reference-245760.gold
QE_LIB=build/v40.so ./replay/run.sh replay build/session-245760.json --check build/reference-245760.gold
QE_LIB=build/v40.so ./replay/run.sh replay build/session-245760.json --check build/reference-245760.gold --pair
```

For bus profiling, use `python3 tools/profile/pcie.py record build/samples.csv ./replay/run.sh replay ...` with `SM86_SAMPLE=1` exported. Save only the SESSION JSON lines without the prefix from the log, then run `python3 tools/profile/pcie.py report build/samples.csv build/times.jsonl`. In ABBA, blocks 0 and 3 denote stock kernels, and 1 and 2 denote the selected variant.

```bash
python3 replay/compare_replay.py results/memory/pcie0-413k-pair.jsonl results/memory/pcie0-413k-pair.jsonl --base-block 0 --block 1
python3 replay/compare_replay.py results/history/history-410k-native.jsonl results/history/history-410k-v40.jsonl
```

## Investigating sm_86 control fields

For the [priority measurement](RESULTS.md), build from the laboratory root with CUDA 13.3. First verify with the disassembler that the addresses still correspond to the intended instructions, then create variants with pyelftools. Run the last command in gpuq.

```bash
nvcc -arch=sm_86 -std=c++17 --cubin -DPROBE_KERNEL -O3 tools/hardware/warp_timing.cu -o build/warp.cubin
nvcc -arch=sm_86 -std=c++17 -O3 tools/hardware/warp_timing.cu -lcuda -o build/warp_timing
cuobjdump -sass build/warp.cubin
python tools/hardware/warp_variants.py
build/warp_timing 31 build/warp-?.cubin
```

The second test uses pp_bench.cu with -DSM86_PP_TIMING and -lcuda. For pp_sass, extract with cuobjdump -xelf all, copy the cubin containing sm86_rowp to build/row.cubin, check the addresses, and run python tools/hardware/row_variants.py. On the GPU, run REPS=31 build/pp_sass build/row-??.cubin. For the range up to 524,288 tokens, also build with -DSM86_PP_LONG. PC positions for labels depend on the compiler and the specific build.

| Test | Peak MiB | gpuq request MiB | Source |
|---|---:|---:|---|
| warp_timing, 7 cubin | 266 | 293 | aa7afbf6b6ea |
| pp_sass, 1 cubin | 852 | 938 | a71e7f2fdee0 |
| pp_sass, 11 cubin | 876 | 964 | 8efc7c8b2f89 |
| pp_long, 1 cubin | 1368 | 1505 | b390dc335b8a |
| idx_long_bench | 678 | 746 | 891d8388145e |
| pp_score_bench | 850 | 935 | d7fd52a79213 |
| pp_score_bench, NCU | 876 | 964 | a5a4dd11ef1c |
| pp_bench, -DSM86_PP_LONG, 3 stages | 1366 | 1503 | d6edfbb16e09 |
| pp_hcd_bench | 760 | 836 | 9bcca4395be7 |
| pp_bench, E4M3 pairs | 1884 | 2073 | bb4b9d67cef1 |
| pp_bench, E4M3 pairs with NCU | 1910 | 2101 | 262599e87727 |
| pp_rows_bench, CTA traversal | 746 | 821 | ced20805688a |
| pp_rows_bench, CTA traversal with NCU | 772 | 850 | 04d159a317a1 |
| moe_bench, KF4 LUT | 556 | 612 | 70db6f4ecd3f |
| moe_bench, KF4 LUT with NCU | 624 | 687 | dde192c3d925 |
| archive_bench, 1 GiB in RAM | 320 | 352 | ecfae9755399 |
| w8_bench, three sizes × 16 matrices, -DSM86_ONE_W8 | 730 | 803 | 614b5db8a25f |
| w8_bench, with NCU, 192 launches, --cudart shared | 1984 | 2183 | 7346a3feb3e5 |
| hc_bench, 24 layers | 410 | 451 | 40c6fe9f9f87 |
| hc_bench with NCU, -DSM86_HC_STANDALONE --cudart shared | 598 | 658 | 7a062f003345 |
| bank_timing, 20 cubin | 262 | 289 | 436afa5f2947 |
| bank_timing, one cubin with NCU | 352 | 388 | 3cea372043a6 |
| hc_bench, three INT8 formats across 24 layers | 694 | 764 | b6e9fa48f6bf |
| hc_bench, three INT8 formats with NCU | 1084 | 1193 | 5832f5d27843 |
| pp_gate_bench, small groups | 658 | 724 | 4eb7c40f155d |
| pp_gate_bench, small groups with NCU | 1062 | 1169 | 36903b4f5da6 |
| pp_bench, long rows and L2 policies with NCU | 2464 | 2711 | adc4facb5723 |
| idx_long_bench, four-word reads | 676 | 744 | 079d51cd4d70 |
| idx_long_bench, four words with NCU | 1182 | 1301 | e1b033440b77 |
| pp_gdn_bench, DeltaNet preparation | 768 | 845 | da0203e9c253 |
| pp_gdn_bench with NCU | 1308 | 1439 | d71c512d272f |
| moe_bench, overlap of two parts | 562 | 619 | 9456a698fce3 |
| pp_bench, full window and E4M3 pairs with NCU | 3494 | 3844 | 3399a67b9a3d |
| qsa_bench, 8 rows, memcheck | 372 | 410 | 764fe36a36d2 |
| qsa_decode_bench, 524,288 positions with NCU | 1390 | 1529 | e2fd820a51e3 |
| qsa_decode_bench, 17 SASS variants | 822 | 905 | 9e24bc8d9c1a |
| qsa_decode_bench, E4M3 pairs | 1334 | 1468 | 2fcea44bfbb1 |
| qsa_decode_bench, E4M3 pairs with NCU | 2414 | 2656 | 15fd96197122 |
| head_bench, 870 actual rows | 1168 | 1285 | 9e4234f19c6d |
| head_bench with NCU | 430 | 473 | 8e65f3b086cb |
| pp_driver, 16 cubin sm86_rowp_retain | 1366 | 1503 | d118e0f44221 |
| pp_driver, sm86_rowp_retain with NCU | 2470 | 2717 | 3922f05f68a6 |

To check register ports, build tools/hardware/bank_timing.cu using the same two nvcc commands as for tools/hardware/warp_timing.cu, replacing warp with bank in the names. Check the 0x2a0…0x490 interval in build/bank.cubin, run python tools/hardware/bank_variants.py with pyelftools, and run `build/bank_timing 21 build/bank-*-*.cubin` on the card. To analyze the model, save `cuobjdump -arch sm_86 -sass build/v49.so` to build/v49.sass and run `python3 tools/hardware/ffma_spans.py build/v49.sass` with cu++filt in PATH.
