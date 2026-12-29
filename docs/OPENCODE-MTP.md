# OpenCode with MTP on RTX 3090

[Parallel measurements and per-session rates](#parallel-sessions-through-the-main-broker) · [Method](METHOD.md)

The original test environment (Home Lab) used QEngine 2.7.1, fast K=1 on one RTX 3090 (GPU 1), up to eight dynamic sessions and a shared 229,376-token KV pool. On that installation, OpenCode selects **`local`** through the main GPU Broker. K=1 proposes one draft token per session per MTP step. Slots fill as requests arrive. Normal use requires no scripts.

The first stage compared generation paths for one request with two slots available. The second submitted 2, 4 and 8 requests with eight slots available. The full logit comparison from the [separate replay without MTP](QENGINE-271.md) does not apply to these runs.

## Local chat profile on GPU 0

On December 29 the main broker switched `local` to the lower RTX 3090 (GPU 0, PCIe 3.0 ×4). It retains QEngine 2.7.1, Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207, K=1, eight dynamic slots, a shared 229,376-token KV pool and a 6 GB host archive. A single active chat still uses the batch path. The other card is outside this model's device list.

The deployed library `ee3a87898cc3` uses the [guarded MTP kernels](P1-DISPATCH.md#dependent-rows-and-916-rows). In addition to the grouped expert changes, it accelerates GDN on dependent rows and attention for wider batches. Keep the native H4 selector. The corresponding experimental shortcut [failed a NaN boundary check](QENGINE-271.md#what-the-early-ports-missed).

For this deployment, use the MTP build and Docker recipe below with the tag `qengine:sm86-271-k1-ee3a8789`. The broker pins the resulting image by digest. Use the existing fast arm through `phu5`, omitting `+pf4096`. The historical [A/B script](../broker/switch_ab.sh) replaces the model file with the earlier GPU 1 experiment and a 2 GB archive. Do not use it to activate the GPU 0 profile.

[Direct comparison on GPU 0](../results/workloads/qwen4/local-k1.csv), job `ce05214781be`. Load order was previous profile, guarded, [A+B+C](../engine/patches/2.7.1/upstream/README.md), stock, guarded, previous profile. One new process per load. Each ran the [fixed-order long replay](#eight-long-histories-with-prefix-reuse), then the short `decode_sync` fixture at 1, 4 and 8 requests, resetting prefixes before each short trial. All paths used `step_batch` with K=1. The 20.8 GB n-gram table was pinned on every load. Initial expert residency varied between builds. Other jobs used the host and GPU 1.

Decode below excludes the first token and uses total decoded tokens divided by total decode time across repetitions. Stock and A+B+C each have one load. Only the two local profiles have repeats. The cached row pools both follow-ups. Each load matched all 18,944 output IDs, draft counts, prefix lengths and step sizes against native references. MTP logits were not compared.

| Workload · aggregate decode tok/s | Stock | A+B+C | Previous local | Deployed | Change vs previous |
|---|---:|---:|---:|---:|---:|
| Short, 1 session | 251 | 251 | 308 | 314 | +2.0% |
| Short, 4 sessions | 669 | 670 | 782 | 794 | +1.6% |
| Short, 8 sessions | 911 | 976 | 919 | 1,065 | +15.9% |
| Long, 8 sessions | 763 | 815 | 808 | 954 | +18.1% |
| Cached follow-ups, 8 sessions | 825 | 869 | 827 | 980 | +18.5% |

Cold prefill across eight long histories was 9,510 → 9,519 tok/s against the previous local profile. The main additional gain is in batched decode. With admission included, the mean cached wave fell from 6.77 to 5.95 s. At one session the difference is small. The earlier 44% decode result used a different baseline and K=0.

[Live broker samples](../results/workloads/qwen4/local-broker.csv) use `/v1/chat/completions` on `local`. Each series sends eight concurrent requests with roughly 18k tokens of history each, then two follow-ups with 29 new tokens each. One client then repeats the sequence using a separate slice ending 51k tokens before the end of the 81k history. Each reply is 512 tokens. The first label in the prompt changes between series to start cold. The engine reports per-request decode and time to first token. Group time starts before creating the client threads and ends after their responses arrive, including admission, queueing and transport. These are service checks with varying prompts and host load. Output identity was checked in the fixed-order replay above.

The initial series (`broker`) preceded the broker's exact shared-pool setting. The final profile uses the engine's measured pool to advertise context grants. This does not require all expert groups to be resident. During `exact`, QEngine reduced the archive under host RAM pressure and neither eight-client follow-up reused any prefix. QEngine can release archive space below its 6 GB limit. Including a separate 8 GB budget for system prefixes, the pool pinned 14 GB on this host. In `ready`, the pressure stage was back at zero, the table remained pinned and all eight requests were observed in flight together.

| Series · group wall time | Cold (s) | First follow-up (s) | Second follow-up (s) | Cached input tokens across clients, first / second |
|---|---:|---:|---:|---:|
| broker · 8 clients | 24.26 | 8.57 | 7.39 | 142,927 / 143,159 |
| exact · 8 clients under pressure | 76.70 | 25.32 | 25.21 | 0 / 0 |
| ready · 8 clients | 23.81 | 6.39 | 5.75 | 142,927 / 143,159 |
| ready · 1 client | 3.56 | 2.01 | 1.94 | 17,998 / 18,027 |

Across the eight clients in `ready`, mean engine decode was 118.7 and 119.0 tok/s per session on the two follow-ups. Total output divided by group wall time was 641 and 713 tok/s. For one client, the same two measures were 298.6 and 296.9 tok/s in the engine and 254 and 264 tok/s end to end.

## First stage · one active request

Home Lab, December 27, 2026. The main GPU Broker ran on port 8096 with the regular alias local, GPU 1, QEngine 2.7.1 and Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207. Two scheduler slots were available, with one active OpenCode task. Context was up to 224 Ki tokens, without vision, DFlash, lookup or the corpus. K=2 loaded the MTP head. K=0 generated without drafts. Both variants reserved space for the head and did not reuse single-slot buffers. About 39.5k of 40,960 groups fit on the card. Some weights could reside in RAM, so the profile disabled resident_only.

The [client](../opencode/opencode_ab.py) ran the actual OpenCode CLI on a Mac with separate settings through an SSH tunnel from 18472 to 8096. Tools were disabled for repeatability. Each run used the same code review and context-usage analysis task, with the last 30,000 tokens of initial input from the history-81200 window and project sources. The conversation excerpt came from a previously cleaned local export. Neither the conversation nor the response is in Git. CLI service messages differ by a few tokens. Generation included reasoning, an automatic OpenCode task and continuations. The table rate covers the first large 3072-token response. Total CLI time also depends on subsequent response lengths. first_event_s measures an OpenCode event and cannot measure time to first token. broker_tps polls display.generation_tps once per second, as used by TokGauge, including pauses and repeated samples.

## Why another generation path was needed

In the first experiments, [K=0](../results/opencode/opencode-single0.txt) and [K=2](../results/opencode/opencode-single2.txt), accelerated prefill worked, but the server used step for one active request. The rates were 161.05 and 274.16 tokens/s. In the [container](../broker/Dockerfile.ab), a single session uses step_batch for AB_ARM. In the [patch](../engine/patches/2.7.1/mtp271.patch), multiple dependent rows during draft verification use the original convolution and recurrent GDN update. Matrices and attention retain variants appropriate to their size. Groups over eight rows bypass the specialized trunk_b path. The previous comparison of 30,885 rows covered the non-MTP mode on another setup. It does not cover the MTP server.

## Reproducing the runs

On Home Lab, run `./engine/build271.sh reference` and `./engine/build271.sh mtp` from the project directory. Pass only the required files to Docker for the image build. The 2.7.0 base image supplies system dependencies, while the server code and both libraries come from 2.7.1.

```bash
tar cf - broker/Dockerfile.ab build/native271/engine/{server,VERSION} build/mtp271/libqflash_q35.so build/native271/libqflash_q35.so broker/serve_ab.py replay/sweep.py replay/decode.py | docker build -f broker/Dockerfile.ab -t qengine:sm86-271-batch -
```

The [switch script](../broker/switch_ab.sh) overwrites the Qwen4 QEngine profile in broker-local and restarts the main broker. The previous two-card profile is saved in Home Lab Git at f9e7747. The first argument is native, batch (stock library through step_batch) or fast. The second is K (0, 1 or 2), and the third is the slot count (2 by default or 8). The first stage used K=0 and K=2. Wait for the test response, then run `build/replay-env/bin/python opencode/opencode_ab.py` on the Mac through the tunnel. For an additional control using the same file, run `python3 opencode/fixed_ab.py`. The private task text remains in build/opencode-ab and can be removed after verification.

## Results through the main broker

| Build | MTP | Input tokens | Input, s | 3072 tokens, s | Generation, tokens/s | Entire CLI, s |
|---|---:|---:|---:|---:|---:|---:|
| [Stock](../results/opencode/opencode-native0.txt) | 0 | 63 758 | 6.63 | 19.14 | 160.47 | 43.46 |
| [Fast](../results/opencode/opencode-fast0.txt) | 0 | 63 757 | 5.59 | 14.97 | 205.16 | 32.65 |
| [Stock](../results/opencode/opencode-native2.txt) | 2 | 63 759 | 6.73 | 11.36 | 270.44 | 35.74 |
| [Fast](../results/opencode/opencode-fast2.txt) | 2 | 63 761 | 5.80 | 10.53 | 291.87 | 29.27 |

Our changes increased generation speed by 27.85% without MTP and 7.92% with MTP. MTP itself gave 42.26% on fast. For the main response, stock accepted 1704 of 2729 proposed tokens and fast accepted 1627 of 2881. Lookup was 0/0 in both cases. Verification of multiple rows replaces some single-decode kernels with multi-row implementations. These measurements cannot isolate the MTP head cost or attribute the difference in acceptance rate to it. Each cell has one main response. Generation and continuations vary, so total CLI time comparisons are approximate.

## Repeat with a fixed request

One request body without CLI system messages was also sent through /v1/chat/completions on the main broker. SHA-256 c2f439e2bba07c26cd805cf3448ebc415517d2bb4396b5a856743609748aeaa3, seed 13, temperature 0, no cached prefix. All runs produced 60,816 input tokens and 1536 output tokens, including 602 reasoning tokens. The last column is the SHA-256 prefix of the JSON pair of reasoning_content and content fields.

| Library and path | K | Input, s | Generation, s | tokens/s | Response hash |
|---|---:|---:|---:|---:|---|
| native, step | 0 | 6.339 | 9.516 | 161.41 | d2e6a798e081 |
| fast, step_batch | 0 | 5.447 | 7.497 | 204.87 | dcc527ee1a04 |
| native, step | 2 | 6.407 | 5.966 | 257.47 | 0e740eaad695 |
| fast, step_batch | 2 | 5.417 | 5.269 | 291.49 | 2ba3e0fd4f58 |
| fast, step_batch after restart | 2 | 5.351 | 5.269 | 291.49 | 2ba3e0fd4f58 |
| native, step_batch | 2 | 6.329 | 6.236 | 246.30 | 2ba3e0fd4f58 |

The control using the same draft verification path gives 246.30 → 291.49 tokens/s, +18.35%. Native and fast at K=2 with step_batch matched in total step count (725), accepted tokens (810 of 1443 proposed), and full response SHA-256 2ba3e0fd4f58f06422fcf0238a0238c769701492c69fbe6114041a9663d14d6c. The standard single step path in the same library produced a different response. Changing the server path can therefore affect the result even without the CUDA patch. K=0 with native step_batch was not separately tested here. These checks compare text on one task and do not establish identical logits. During testing, native with forced step_batch ran from a separate image layer. AB_BATCH selects it in the reproduction recipe.

## Parallel sessions through the main broker

December 27, 2026. The same GPU 1, image, weights and library versions were used, with eight slots in all experiments. The actual shared KV pool was 229,376 tokens. Each CLI had a 24,576-token window. On Home Lab, run `./broker/switch_ab.sh fast 1 8` or native with the selected K. K=0 disables drafts. Automatic K reduction was disabled. After an eight-token warmup, run on the Mac with the same tunnel `python3 opencode/parallel_ab.py fast1 2 4 8 >build/fast1.jsonl`. A local tokenizer and private history exports in build are required. Before unloading the container, save on Home Lab `docker logs --timestamps gpu-broker-qengine 2>&1 | grep -E '\[stats\]|routed groups on|arm enabled' >build/fast1.times`. Copy it alongside the JSONL on the Mac. Source paths in task text changed after files moved. For a comparable A/B, prepare inputs from one revision and check their hashes. See d66ea6d for the original structure before the move. To recalculate saved results from the project root, run

```bash
python3 opencode/parallel_report.py results/opencode/parallel-{native,fast}{0,1,2}.jsonl
```

The [client](../opencode/parallel_ab.py) launches 2, 4 or 8 OpenCode 2.6.7 processes. A local proxy releases their requests to local simultaneously. Each runs one turn with tools and background title generation disabled, temperature 0, seed 13, and up to 1536 tokens including reasoning. Tasks in order review session replay, HC, attention index, MoE down, streaming measurements, INT8 gate, verifier and QSA. Each has its own sources and 8500 tokens from cleaned history. These tasks were reconstructed with real data. Dialogue continuations and long-prefix cache hits were not measured. There was one run per combination. CLI service fields, admission order, responses and sometimes length to EOS vary. Matching outputs across builds has not been established.

The [calculation](../opencode/parallel_report.py) matches usage to the server log by input and output lengths. Aggregate generation is all output tokens over the interval from the first generation start to the last end. Start time is estimated from the Docker end timestamp and eval time. The interval includes waits for neighboring prefill and tails with smaller batches. Per-session rates divide each session's tokens by its own eval time and cannot be added. Wall also includes broker waiting and initial prefill, from request release to the last fragment in the proxy. The decode and tps fields in raw JSONL use buffered SSE and are excluded from conclusions. The widget reads display.generation_tps every half second and can lag.

| Build | K | Requests | Generation, tokens/s | Wall, tokens/s | All generating, s | MTP accepted | Per session, tokens/s |
|---|---:|---:|---:|---:|---:|---:|---|
| native | 0 | 2 | 212.1 | 115.1 | 10.1 | — | 135.2, 116.3 |
| native | 0 | 4 | 279.2 | 180.7 | 9.7 | — | 83.9, 114.3, 91.7, 90.5 |
| native | 0 | 8 | 346.0 | 331.7 | 13.3 | — | 62.7, 54.8, 58.2, 50.2, 75.3, 84.0, 52.4, 68.7 |
| fast | 0 | 2 | 248.6 | 219.7 | 6.7 | — | 158.2, 147.4 |
| fast | 0 | 4 | 341.3 | 140.5 | 9.1 | — | 134.3, 105.7, 117.0, 98.2 |
| fast | 0 | 8 | 412.2 | 391.8 | 10.9 | — | 60.9, 70.5, 79.4, 63.9, 75.0, 81.2, 67.1, 104.7 |
| native | 1 | 2 | 321.5 | 271.1 | 6.4 | 82.6% | 176.3, 213.4 |
| native | 1 | 4 | 333.5 | 303.7 | 3.3 | 82.8% | 181.5, 107.8, 102.1, 142.0 |
| native | 1 | 8 | 403.6 | 381.4 | 8.0 | 81.5% | 100.1, 62.5, 58.6, 71.7, 65.8, 87.1, 76.6, 125.9 |
| fast | 1 | 2 | 369.0 | 306.1 | 5.4 | 81.8% | 204.2, 248.5 |
| fast | 1 | 4 | 418.9 | 382.9 | 4.8 | 82.3% | 207.0, 140.6, 162.6, 127.1 |
| fast | 1 | 8 | 440.5 | 418.1 | 6.8 | 81.6% | 72.4, 66.3, 133.0, 84.2, 68.1, 110.4, 76.4, 95.6 |
| native | 2 | 2 | 309.9 | 262.8 | 5.9 | 61.9% | 222.8, 172.0 |
| native | 2 | 4 | 346.2 | 313.0 | 6.6 | 59.8% | 163.5, 109.8, 125.5, 102.6 |
| native | 2 | 8 | 391.5 | 372.3 | 6.9 | 59.5% | 86.6, 58.2, 100.8, 73.3, 64.6, 75.7, 62.3, 128.9 |
| fast | 2 | 2 | 368.7 | 299.1 | 5.2 | 59.0% | 209.6, 246.2 |
| fast | 2 | 4 | 373.6 | 341.1 | 6.3 | 60.8% | 166.5, 116.6, 134.8, 113.6 |
| fast | 2 | 8 | 432.1 | 408.2 | 6.9 | 60.5% | 93.5, 70.7, 83.2, 69.9, 105.9, 66.0, 75.4, 117.6 |

All 84 requests completed, each with 12,685–16,799 input tokens and cached=0. Wall is unstable. For example, native0 with two requests and fast0 with four took about 12 s to the first substantive SSE fragment, so comparing acceleration using those two Wall values is unreliable. In fast1 with eight requests, of 27.9 s of generation, 16.3 s elapsed between the first and last generation starts, followed by 6.8 s of common overlap and a 4.7 s tail. With eight active requests, widget maxima for native/fast were 669/722 without MTP, 826/822 with K=1 and 828/834 with K=2. These counter samples overstate sustained aggregate speed.

On fast, K=1 gave the best aggregate results tested. With two requests, the difference from K=2 is below 0.1%, and with eight it is about 2%. Without repeats the ordering is uncertain. With four, K=1 gained 12.1% over K=2. At fixed K=1, fast gained 14.8%, 25.6% and 9.1% over native. Comparing the best K for each build with four requests uses native K=2 as the baseline and gives 21.0%. With eight requests the largest relative gain from the build itself was at K=0 (+19.1%). Fast K=1 gained only 5.2% from four to eight requests.

### Batching and memory limits

**Confirmed in code**

In QEngine 2.7.1 src/models/qfn/step_rows.cuh, segment rows are summed before batch_body and trunk_b. In the measured build, [our patch](../engine/patches/2.7.1/mtp271.patch) enabled the specialized trunk_b branch only for m ≤ 8. A later revision [extends it](P1-DISPATCH.md#dependent-rows-and-916-rows) with separate direct-engine measurements. Four full K=1 segments give 8 rows, while K=2 gives 12. Eight full segments give 8/16/24 rows for K=0/1/2. At 24 rows the attention path also changes (>16). Multiple rows per segment disable the recurrent block optimization.

**Measured**

On fast with eight sessions, moving from K=1 to K=2 reduces draft acceptance from 81.6% to 60.5%, while rejected drafts also require verification. Fast1 proposed 6759 and accepted 5512.

**Hypothesis**

Switching kernels may reduce gains as batches grow. Measurements do not separate that effect from prefill and cache misses. This run has no per-branch timing counters. Actual m changes during generation. A useful check would measure an m histogram with step durations and separately verify accuracy for 12/16/24 rows before extending the branch.

The [memory log](../results/opencode/parallel-memory.txt) contains fast2 loading excerpts and cache statistics for K=1/2. Of 40,960 groups, native placed 3876–3877 in RAM (1.57 GB) and fast placed 2803–2804 (1.14 GB). This is the initial budget. Free slots temporarily lend memory to the cache. In native1 and native2 with eight requests, the engine marked intervals as miss-bound, with readings up to 9.9% and 10.8% respectively during mode changes. No such messages were recorded in fast1/fast2, though misses occurred. Fast2 also shows 20.8 GB of n-gram and 1.02 GB of BF16 for top-16 recalculation pinned in RAM. The archive of inactive contexts also uses RAM. Container memory.swap.current snapshots during K=1/2 tests were 0, although the host used about 12 GiB of swap and vmstat recorded reads. This does not rule out effects from competing processes.

### What the saved runs say about step time

[step_fit.py](../opencode/step_fit.py) uses the step counts in the server logs to separate decode steps from time shared with another request's prefill. It fits one linear step time per build and one progress share during prefill. This is a model of single runs with 2–5% error, not a per-step measurement.

| Build | K | Step, 1 session | 4 sessions | 8 sessions |
|---|---:|---:|---:|---:|
| native | 0 | 6.5 ms | 9.3 ms | 13.1 ms |
| fast | 0 | 5.5 ms | 7.8 ms | 10.8 ms |
| native | 1 | 7.1 ms | 11.7 ms | 17.9 ms |
| fast | 1 | 5.6 ms | 10.4 ms | 16.8 ms |

With eight cold requests on fast K=1, 16.3 of 27.9 s of generation overlapped a prefill. Decode advanced at about 30% of its normal rate during that time. This applies to simultaneous cold prompts, not to continued dialogues with a cached prefix.

### History lookup is disabled

The engine can copy drafts from earlier text in the same conversation. Both this test profile and the live one set `FLASH_LOOKUP=0` and `FLASH_BATCH_LOOKUP=0`, while the engine enables both by default. The engine source (`kv_seq.cu`) reports 507.8 → 660.6 tokens/s for four edit-shaped 64K dialogues, 563.7 → 606.7 for agent work and 480.0 → 472.6 for explanations.

[lookup_potential.py](../replay/lookup_potential.py) replays the assistant text of four recorded coding dialogues for one session. [Estimates](../results/workloads/lookup-potential.csv) against K=1 at 82% acceptance:

| Drafts per match | Rows | Visible text | With hidden reasoning |
|---:|---:|---:|---:|
| 8 (engine default) | 9 | 1.11–1.31× | 1.05–1.14× |
| 7 | 8 | 1.16–1.53× | 1.08–1.22× |

Nine rows leave the specialized path, so seven drafts are better here. The recorded text came from other models, with private strings filtered. Hidden reasoning was not recorded and is assumed to gain nothing. Step costs come from earlier runs. Nothing was measured on a GPU. `switch_ab.sh fast 1 8 1` enables lookup with seven drafts for an A/B run.

### Where did 500–600 tokens/s go?

[Early 558](../results/workloads/workload-mix18.jsonl) and [later 586–589](../results/workloads/workload-mix32.jsonl) measured direct step_batch without MTP after all prefill, with six requests. The [9d87a9eab5db control](../results/opencode/parallel-mix.txt) on GPU 1 repeats the mix through workload.py on 2.7.1, mtp271.so, the same AB_ARM set, eight available slots and K=0. Two separate runs set FLASH_KV_POOL_TOKENS and the Engine max_t argument to the specified pool instead of max(rows). Lengths were almost the same, 81,926 instead of 81,925, with 4224 output tokens. Old and new token equality was not checked.

| Conditions | Expert groups in RAM at start | Generation | With prefill |
|---|---:|---:|---:|
| Earlier v32, best of two | — | 588.78 | 295.18 |
| 2.7.1, 229,376 KV | 2804 | 576.24 | 291.81 |
| 2.7.1, 98,304 KV | 0 | 576.34 | 290.60 |

The difference from the best v32 run is −2.1% in generation and about 1% in total time. Eliminating cold experts made almost no difference in this experiment. This does not exclude delays during simultaneous admission of eight requests when the cache shares VRAM with active slots. Eight inputs total 111,496–111,501 tokens before responses, so reducing the working pool to 98,304 would lose concurrency. To check causes with eight requests, use identical inputs with a common decode start and account for copies per step. The configured profile above retains the large pool.

## Eight long histories with prefix reuse

QEngine 2.7.1, Qwen4 KF4 DenseINT8, K=1, eight dynamic slots, 229376 shared KV tokens, 96 MB graphs. [Per-request results](../results/workloads/qwen4/mtp-long.csv) measure the server in the existing broker image over loopback, without broker queues or CLI calls. Each wave starts eight simultaneous chat requests, temperature 0, seed 1234, 512 output tokens each, including reasoning. Both builds force step_batch. Follow-ups use fixed assistant and user messages so different generations cannot change subsequent inputs.

Use the [parallel client's](../opencode/parallel_ab.py) eight windows, ending 4000 + 300 × session tokens before the end (another 24000 for session 7). Decode the preceding 18000 tokens into each review prompt. The three waves contain 142927, 143159 and 143391 prompt tokens after templating. The private fixture and runner are under Home Lab `mtp-rows/build/long*`.

At the default 2 GB host archive, logs reported archive eviction. Native reused 5 then 3 prefixes, guarded 6 then 4 (bf21fdafdf8c). Their times include unequal work. At 6 GB both reused all 16 prefixes, leaving 29 new tokens per request. Jobs 542459dc8075 and 21bd7862c67d reversed order between repeats, with a fresh server per build. No broker settings changed.

| Build, 6 GB archive | Cold wave, s | Cached wave, s | Cached group tok/s | Mean session decode tok/s | Median cached TTFT, s |
|---|---:|---:|---:|---:|---:|
| Native TP1 | 27.945 | 6.232 | 657 | 100.8 | 0.969 |
| Guarded TP1 | 23.711 | 5.002 | 819 | 122.0 | 0.635 |
| Native PP, two GPUs | 22.763 | 4.789 | 855 | 142.4 | 1.014 |

Group rate divides 4096 by mean client wall time including admission and prefill. Session rate and TTFT come from QEngine timings. CSV wave 0 is cold, 1–2 cached. “big” denotes 6 GB. Equality columns compare the complete returned message and draft counts to ref1 or refbig1 at the same budget. Even native against itself matched 0/24 complete messages under dynamic scheduling. Admission order varied. HTTP timings describe fixed output lengths only.

**Fixed-order check** (21bd7862c67d). Replay the exact refbig1 prompt IDs shortest first per wave, start_begin → greedy sampling → prefill_more in 2048-token budgets → start_finish. Admit all eight before step_batch. Native and guarded matched 12288/12288 output IDs, all cache lengths, draft counters and per-step output lengths. Cached generation alone took 4.950 + 4.962 vs 4.131 + 4.144 seconds (+19.8% throughput). One pair, without a full logit audit.

**[Nsight Systems](../results/nsys/mtp-long.csv)** (542459dc8075). Profile calls 16–35 with eight active slots in wave 1 separately from timing runs. On GPU 1 the guarded path spent 66.38 of 310.92 ms exclusively in sm86_gate_rows, 45.31 in gemv_w8p_kernel and 37.78 in sm86_down_rows. Host-to-device copies occupied only 3.42 ms without overlap. The largest W8 shape was 768 blocks × 96 threads (21.35 ms summed). [Prior counters and rejected lookahead](P1-DISPATCH.md#isolated-follow-ups-on-gpu-0) favor testing gate/up weight traffic first.

**Two-card PP** (a6d1449ed1c2). Stock mode B placed layers 0–20 on GPU 0 and 21–39 on GPU 1 with all experts resident. Both repeats hit all 16 prefixes but processed 240 and 472 fresh tokens per wave versus 232 each on TP1. Across four cached waves the PP range (4.54–5.10 s) overlaps guarded TP1 (4.88–5.15 s). The observed 4.4% group advantage costs an extra card and a higher median TTFT. Keep TP1 for this workload. PP output equivalence was not established.

In the same 20-call capture window, kernels and copies occupied 222.70 and 232.56 ms of 280.98 ms on the respective GPUs. Peer copies took 3.20 ms for 10 MiB. Both stages used k_route_f, which [requires at most eight rows](https://github.com/bpx03/QEngine/blob/v2.7.1/src/models/qfn/step_layer.cuh#L1676-L1681). The 9–16 row path would miss this workload even with stage-local scratch. Prioritize narrow k_moe_gu on GPU 0 (49.20 ms exclusive) and gemv_w8_kernel on GPU 1 (47.51 ms) before changing layer balance.
