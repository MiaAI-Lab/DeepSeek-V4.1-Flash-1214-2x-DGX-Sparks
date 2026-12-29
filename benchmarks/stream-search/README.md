# Verified long-prompt search and weight prefetch on two DGX Sparks

Across eight six-slot launches on December 27, 2026 UTC, CUDA search increased median cold input throughput by **7.88%**. Expert weight prefetch added **2.68%** with that search enabled. Using both reduced median client time to first output from **32.87 to 29.67 seconds**. Every one of the eight matched prompt pairs was faster. The faster kernels come from #318 and #324. This follow-up changes installation safety and documents the interaction.

**Keep both features opt-in.** A repeated control changed some concurrent replies. Plain and speculative decoding also differ on sequential prompts in both settings. The first timed pair has incomplete worker counter coverage. The reverse-order pair confirmed the effect with both active network interfaces monitored on each rank.

## Installation and rollback tests

The original helper could report success after replacing only a subset of the requested files. Preparation also continued after a failed installer. The revised helper requires a nonempty, complete, successful comparison before changing the live cubins. It checks the backups and publishes a recovery manifest first. A failed write can leave a partial install. Preparation stops and the operator can restore the original kernels with `STREAM_SEARCH=0`. The manifest also covers entries that have since disappeared from the AOT index. Newly recompiled Triton files with different digests are left alone.

I tested the helper at `a181c51` in the separate `84df67098562` image on private asset copies on both GPUs. Installation matched all 20,516 single-split and 90,516 multi-split lists on each GPU. Rank 0 measured 77.1 → 23.3 ms and 589.6 → 169.1 ms for the two comparison sets. Rank 1 measured 77.2 → 23.4 ms and 591.2 → 169.5 ms. A second enable left the files unchanged. The six installed cubins and backup digests agreed with the serving experiment. Disabling restored all six files and the original asset checksums on both ranks. The timed integration used an earlier revision of the installer with the same CUDA source. These timing results measure inference with the verified files already installed.

## Cold reads

The primary comparison was A/B/B/A within the eight starts. The measured gain of 10.765% exceeded the 0.516% spread and the interval excluded zero. The independent baseline restarts were within 0.005% of one another. For the fully monitored reverse-order pair, rates were 2,915.77 for A2 and 3,222.65 for B2, a 10.52% gain. The earlier four-start weekly control moved +0.397% in cold input throughput. Its first one-writer pair showed a 0.89% round-time difference and the repeat showed 0.22%. The weekly series uses another image and is excluded here.

| Setting | Start 1, tok/s | Start 2, tok/s | Pooled tok/s | Median TTFT, s |
| --- | ---: | ---: | ---: | ---: |
| A · Triton control | 2,915.63 | 2,915.77 | 2,915.71 | 32.868 |
| S · CUDA search | 3,144.55 | 3,145.44 | 3,145.44 | 30.468 |
| H · Weight prefetch | 2,988.06 | 2,983.71 | 2,985.63 | 32.097 |
| B · Both | 3,239.38 | 3,222.65 | 3,229.59 | 29.673 |

| Cold comparison | Change | 95% interval | Max restart spread |
| --- | ---: | ---: | ---: |
| Both vs control | +10.765% | +10.405% to +11.213% | 0.516% |
| Search vs control | +7.879% | +7.674% to +8.087% | 0.028% |
| Prefetch vs control | +2.398% | +2.237% to +2.612% | 0.146% |
| Add prefetch to search | +2.675% | +2.352% to +3.085% | 0.516% |
| Add search to prefetch | +8.171% | +7.780% to +8.590% | 0.516% |

The exploratory interaction B × A / (S × H) − 1 was +0.271% (95% interval -0.122% to +0.722%).

| Pair | Input tokens | A, s | B, s | Saved, s | Rate change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 95851 | 32.925 | 29.645 | 3.280 | +11.07% |
| 1 | 95909 | 32.843 | 29.573 | 3.270 | +11.06% |
| 1 | 95811 | 32.847 | 29.574 | 3.273 | +11.07% |
| 1 | 95807 | 32.874 | 29.579 | 3.295 | +11.14% |
| 2 | 95851 | 32.977 | 29.788 | 3.189 | +10.71% |
| 2 | 95909 | 32.863 | 29.741 | 3.122 | +10.50% |
| 2 | 95811 | 32.845 | 29.701 | 3.144 | +10.59% |
| 2 | 95807 | 32.873 | 29.749 | 3.124 | +10.50% |

## Cached writers

No clear improvement in sustained decode or accepted yield was established. Median first output for a single writer after a cached prefix was 28.7 ms earlier. The four cold response hashes and all three one-writer hashes were stable across all eight starts. Every one-writer group took 254 rounds and accepted 319 of 495 draft tokens. For sampled concurrent writers, 3/6 two-writer and 0/12 four-writer hashes stayed identical across all starts. Arrival order, output differences and shared scheduler state complicate these comparisons. The last column resamples whole batches within each selected restart. It is a sensitivity check.

| Writers · metric | A | B | Change | 95% interval | 95% by batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · total tok/s | 63.153 | 63.093 | -0.09% | -8.62% to +10.05% | -8.62% to +10.05% |
| 1 · ms/round | 35.325 | 35.195 | -0.37% | -4.84% to +5.03% | -4.84% to +5.03% |
| 1 · tok/round | 2.301 | 2.301 | +0.00% | -12.01% to +13.65% | -12.01% to +13.65% |
| 1 · ms TTFT | 339.740 | 311.068 | -8.44% | -9.74% to -6.80% | -9.74% to -6.80% |
| 2 · total tok/s | 95.456 | 97.489 | +2.13% | -6.06% to +10.28% | -6.06% to +10.28% |
| 2 · ms/round | 45.557 | 45.403 | -0.34% | -4.11% to +3.17% | -2.40% to +1.67% |
| 2 · tok/round | 2.183 | 2.183 | +0.00% | -7.92% to +12.19% | -2.11% to +6.06% |
| 2 · ms TTFT | 441.765 | 405.369 | -8.24% | -58.72% to +142.82% | -13.06% to -0.96% |
| 4 · total tok/s | 130.298 | 132.007 | +1.31% | -0.19% to +2.81% | -0.19% to +2.81% |
| 4 · ms/round | 62.125 | 61.799 | -0.52% | -5.25% to +5.25% | -1.88% to +2.32% |
| 4 · tok/round | 1.969 | 2.011 | +2.12% | -3.06% to +7.11% | -0.50% to +5.85% |
| 4 · ms TTFT | 887.628 | 764.821 | -13.84% | -47.91% to +63.11% | -14.54% to -6.83% |

## Correctness and hardware

All 200 W1 requests completed. No foreign requests were logged. Tool calling, the 194,871-token needle and the seven individual validation checks for text, thinking, tools, media and a long prompt passed on all four validation starts. Each validation then failed the concurrent versus solo comparison (4, 4, 5 and 4 matches of 8 for A0, B0, A1 and B1). Both drafted starts also differed from saved plain replies.

The table counts cases with matching prompt digest and length, output text and server token digests, completion length and finish reason. It includes sequential responses, eight concurrent requests and their solo replays. Within-start checks are separate. Both plain starts failed some internal concurrent checks, passing 7/12 and 8/12. All six drafted exact suites passed all 12 internal checks. The 39/39 match in the first drafted pair fell to 31/39 in the second. Repeating the identical control also produced differences. Across plain and drafted runs, 13 of 22 sequential cases with the same prompt differed in output. A changed response also changed the next prompt. This blocks an end-to-end bit-exactness claim.

| Pair | Sequential | Including bursts and replays | Saved replies |
| --- | ---: | ---: | ---: |
| A0-B0 | 23/23 | 28/39 | 8/8 |
| A1-B1 | 23/23 | 39/39 | 8/8 |
| A1-S1 | 23/23 | 39/39 | — |
| A1-H1 | 23/23 | 39/39 | — |
| A2-B2 | 23/23 | 31/39 | — |
| A1-A2 | 23/23 | 29/39 | — |
| B1-B2 | 23/23 | 29/39 | — |
| A0-A1 | 9/23 | 14/39 | 5/8 |
| B0-B1 | 9/23 | 11/39 | 5/8 |

The lowest sampled memory available on head / worker was 6.50 / 7.10 GiB during timing and 6.66 / 7.33 GiB immediately afterward. Post-needle availability was 7.03 / 5.99 GiB for A1 and 6.17 / 6.28 GiB for B1. During the longer correctness workloads the worker briefly reached 4.64 GiB in A1 and 5.03 GiB in B1. This campaign used six slots. The installer changes neither the serving kernel source nor its device allocation sizes relative to #318. There was no new four-slot serving run for this follow-up.

Both GPUs had zero non-idle clock flags in the timing windows. There were no outstanding NVMe requests at timing start, new kernel refusals, failed launches, dropped graphs or mismatches among 128 reported draft graph checks summed across ranks. The same seven oversized, unused expert kernels were refused throughout. Shutdown counters cover all workloads on a start. They included 1,624 evictions summed across both ranks. The two time-only starts had no evictions.

**Counter coverage.** Before S1 timing the collector switched from fixed connector numbers to active port discovery. The initial list selected the correct interfaces on the head and inactive ones on the worker. A0, B0, A1 and B1 therefore have missing active worker measurements, flagged in the data. The first corrected snapshot found zero cumulative worker errors and retries. Both active interfaces had received three pause frames matching the head's pre-existing transmit totals. That cannot recover earlier worker deltas. Neither monitored side showed an increase on the six later timed starts. All head timing samples covered the active interfaces.

[Requests](requests.csv) · [Overlapping writer batches](batches.csv) · [Exact cases](greedy.csv) · [Concurrent replays](burst.csv) · [Gate outcomes](gates.csv) · [Hardware](hardware.csv) · [Shutdown counters](graphs.csv) · [Offline reproducer](reproduce.py)

## Which code ran

* [Streamed search, #318](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/318) by hackenschere is at `9bdc31c`. The timed `stream_search.cu` and that PR have the same Git blob `948a887d70d958ff2e912f1d225d3838a7abb7ab`. The installation and restore checks in this follow-up run outside the inference loop. They receive no credit for faster inference.
* [Weight prefetch, #324](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/324) by ProprietaryLegal is at `49bc944`. The measured `x3gm3.cu` has Git blob `0d7f2a9d5a27b6abf08022844924c584f8501eec`. Its kernel changes match #324, adapted in the integration build from [PLI Labs' 0217](https://github.com/ProprietaryLegal/MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2/blob/e11724004f26c1e15cebb565368796c858b4a8b3/patches/engine/0217-dsv41-0217-expert-weights-ahead.patch). The weight-prefetch switch is an independent experiment and requires a build with that feature.
* The serving comparison used the same ARM64 integration image for every start, `tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a`, ID `sha256:efd73fd4cc6d67f74a04fb4d82dcf4fa03f3697dad06c337644c4a1d56efaafd`. TensorFold was `83b5b7f186570f74066f31454b43f499d54a8628`, patched tree `8fe87c159d9356ebe0e545c538cc83f1c9b56be5`. The recipe combined v1.6.1 with #316, #331, #334, #338, #339, #341, #342, #343, #344 and the test kernels. Exact rates are specific to this stack. This follow-up can be applied over #318 without weight prefetch.

## Repeat the experiment

Use two GB10s, TP2, SM121 and dual 200 Gb/s RoCE. The test pair used HCA firmware 28.45.4028, NVIDIA driver 580.159.03, Ubuntu 24.04.4 and kernel 6.17.0-1018-nvidia. Both ranks ran DERISKED 1214 EXL3 v3 2.9 bpw mul1 at `CONTEXT=1048576`, `POOL_TOKENS=1572864` shared, `PARALLEL=6`, vision on the worker, `SESSION_REWIND=0`, `EXPERT_TOPP=0.85`, `MHC_PROJ_DEFER=14`, `PREFILL_DECODE_ROWS=512`, `PF_DENSE_FP8=1`, `PF_MOE_FP8=0`, `PF_OVERLAP=0`, `ENGRAM_X8=0`, `PREFETCH_LATE=0` and `STREAM_RB=2`.

Use the same prepared weights read-only, clean test session directories per restart and two separate asset directories on each GPU. Start both from identical Triton assets. Verify the requested search mode by hashing the live files on both ranks before each launch. The manifest and six pairs of [cubin hashes](cubins.csv) identify what actually ran. An environment flag alone is insufficient. For rollback, set `STREAM_SEARCH=0`, run preparation again, verify the restored hashes and restart both ranks.

| Arm | Search | GM_AHEAD |
|---|---|---:|
| A | Triton | 0 |
| S | CUDA | 0 |
| H | Triton | 1 |
| B | CUDA | 1 |

First start A0 and B0 with `DRAFTS=0` for correctness checks. For the timed runs use `DRAFTS=1`, `CALIB=zig` and the same [fixed six-slot table](fixed-p6.json) mounted at `TF_DSV41_CALIB_FILE=/cache/fixed-p6.json` in both rank environments. This feature requires calibration file support in the engine and launcher. The control generated the table separately, `calib-zig-af16c865cd0c2fcf`, SHA-256 `b1c7dfca2e65be131bb4d3ae61063785c7f8493c66bfe9c9c5d4279a01c8bcc0`. It is specific to this setup.

Run **A1 B1 S1 H1 H2 S2 B2 A2**, with a fresh service on both GPUs every time. Wait for warmup and vision health, ensure no other clients, then run W1 before other requests. Keep the salt `factor27-cold4` across all eight starts. The earlier screen uses another salt and contributes no observations here.

1. For widths 1, 2 and 4, introduce only the new prefixes, in increasing index order starting from 0. Use `prose(int(100000 / 0.82), f"factor27-cold4/base100000/{i}")` from `tools/bench.py`, followed by two newlines and “Reply with OK.” Use the system message “You are a careful assistant.” Enable thinking and stream with usage throughout. Send each new prefix alone at temperature zero with four output tokens. Require zero cached tokens and measure the time from submission to the first nonempty delta other than role.
2. Keep the same conversation for each prefix with a fixed assistant turn “OK”. For repetitions 0, 1 and 2 append “Question {rep}: pick three words from the text above and explain at length how they could be connected in a story.” as a user turn. Send one request per active prefix simultaneously at temperature 1, top_k 20, seed equal to the repetition, and up to 192 tokens. Each repetition branches off the same assistant turn. This gives four cold reads and 21 writer requests per start.
3. Measure each writer's decode milliseconds per round and (output tokens − 1) per round. For aggregate streaming rate count deltas during the common interval from the latest first output to the earliest last output across the writers. Store the interval and count. Compare request hashes by writer count, repetition and actual prompt length, independent of completion order.
4. Run `tools/exact.py record` with `--like benchmarks/stream-search/like.json --streams 8`, the matching `--drafts off` or `--drafts on`, a label, URL and output file. Check all timed starts except S2 and H2. Use `tools/exact.py compare` both within each mode and across modes. Run `tools/validate.py`, `tools/toolcheck.py` and `tools/needle.py` on A0, B0, A1 and B1. Compare validation against saved A0 replies for B0 and A1, and B0 for B1.

Run `python3 -IB reproduce.py` in this directory to recompute rates and intervals without GPUs. The primary comparison is B versus A, using median uncached prompt tokens per second of client time to first output. Each bootstrap draw samples two starts per setting with replacement, then resamples within each selected start. Use 4,000 draws, seed 1, and the 2.5th and 97.5th percentiles. The reporting threshold requires the gain to exceed the larger absolute within-setting difference in restart medians, with the interval excluding zero. The script also resamples whole concurrent batches as a sensitivity check. There are only two restarts per cell. Secondary comparisons and interaction estimates are exploratory.
