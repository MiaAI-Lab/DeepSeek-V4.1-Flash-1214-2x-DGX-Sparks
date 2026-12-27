# Cached selection and direct split merge on two DGX Sparks

On December 27, 2026 UTC, median cold input throughput in a four-start comparison rose from **2,855.66 to 2,865.74 tokens/s**. Each start served four distinct cold prompts. The estimated gain is small, **+0.353%** with a 95% bootstrap interval of **+0.021% to +0.629%**. All eight matched prompt pairs took less time to reach the first output, saving 79–182 ms each. The four-writer test also delivered fewer tokens per round. Both options remain off by default pending independent replication and correctness review.

## What changes

The selector preserves the integer key ordering, resolves the cutoff including duplicate keys and emits ascending positions with −1 padding. Patch 0165 adapts [the ArcFlash cache and early-out](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/931f99a61364b697de1ab35459512032e0240027/zig/patches-upstream/0116-dsv41-cache-n-4096-keys-in-SMEM-and-skip-early-exit-.patch) and [its launch contract](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/931f99a61364b697de1ab35459512032e0240027/zig/patches-upstream/0121-contract-dsv41-refresh-top_positions_kernel-sm_121-u.patch). Credit to Jay Leaton and Robert Wojciechowski. See the patch headers and the notices in `licenses/`.

* `TOP_CACHE=1` selects the new entry. Rows with at most 4,096 keys fit in shared memory. Larger rows use global key reads. Once the radix passes identify the winners the selector can stop early. Patch 0172 keeps the same bitonic compare/exchanges for 512 positions and uses shuffles within complete warps. This cuts block-wide barriers in the sort from 45 to 15. Other lengths retain the shared-memory sort.
* `STREAM_DIRECT=1` requires `TOP_CACHE=1`. It reads each list of 512 winners at a stride of 1,024 keys, avoiding the intermediate gather. Patch 0173 raises the upper bound from eight splits to 32. The single-list case and layouts above 32 retain their normal addressing. The existing scratch allocation remains available. There is no new persistent device buffer.
* Patch 0160 adds the four missing launch records for the narrow routers and logits selector. It is common to both arms.

## Reproduce the comparison

Run `python3 -IB reproduce.py` from this directory to recompute the estimates. Each arm pools two fresh restarts. Compare medians, divide by the control median and express the difference as a percentage. Sample two restarts per arm with replacement and resample observations with replacement inside each selected restart. Use 4,000 draws, seed 1 and the 2.5th and 97.5th percentiles. The primary gain must exceed the larger difference between the two restart medians of each arm and the 95% interval must exclude zero. The four cold reads on each restart share process state. Two restarts per arm give limited precision. Reusing the same prompts tests a fixed workload.

* Hardware was two GB10s, SM121, TP2, dual-port 200 Gb/s RoCE, HCA firmware 28.45.4028, NVIDIA driver 580.159.03, Ubuntu 24.04.4 and kernel 6.17.0-1018-nvidia.
* The recipe was v1.6.1 (`1035d44`) with [#316](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/316) at `11ddcd8` and this series through `011f3bd`. TensorFold was `83b5b7f186570f74066f31454b43f499d54a8628`. Both ranks used `tensorfold-dsv41:dsv41-mul1-tp2-6b33b4d6df06`, ID `sha256:2c605c7fa3bee9cb456cb45cbd1920e3a9a83ad37cc0715025e6ac6fe8867c46`. The search assets were the regular Triton assets. There was no #318 swap.
* Use DeepSeek-V4.1-Flash-1214-DERISKED EXL3 v3 2.9 bpw, mul1, `CONTEXT=1048576`, shared `POOL_TOKENS=1572864`, `PARALLEL=4`, `VISION=1` on the worker, `SESSION_REWIND=0`, `EXPERT_TOPP=0.85`, `MHC_PROJ_DEFER=14`, `PF_DENSE_FP8=1`, `PF_MOE_FP8=0`, `PREFILL_DECODE_ROWS=512` and `STREAM_RB=2`. There were no engine environment overrides for `SESSION_ASYNC`, `DSPARK_INT4_HEAD` or `L2PF_EXPERTS`. Timed starts used `DRAFTS=1`.
* Use fresh session stores, matching assets and identical prepared weights. The test harness mounted prepared weights read-only, used private paths and listened on loopback. It passed `TF_DSV41_CALIB_FILE=/cache/fixed-p4.json` in both Docker environments with `CALIB=zig`. Mount the supplied file there for comparable pricing. A separate four-slot control launch measured it once (`calib-zig-b3e947cba495fb97`, SHA-256 `a33c23bda2d2ef876022beef94f6a91fb7b548752dc23df88d0cce8696c8443f`). This table is specific to this setup.
* Change only `TOP_CACHE` and `STREAM_DIRECT` together from 0 (A) to 1 (B). Run A1/B1/B2/A2, restarting both ranks every time. Test the timing workload first on each fresh start. For rollback, set both to 0 and restart.

## Cold prefill and concurrent writing, series 233

The W1 workload used `--context 100000 --w1-streams 1,2,4 --reps 3 --decode-tokens 192 --salt wpdec26-cold4`. The four restarts served 100 requests with zero failures and no foreign clients. Median cold input rates were 2,855.66 / 2,863.35 / 2,868.44 / 2,856.43 tokens/s. The larger within-arm difference was 0.178%.

To construct the workload, use `prose(int(100000 / 0.82), f"wpdec26-cold4/base100000/{i}")` from the recipe's `tools/bench.py`. Use thinking on and streaming with usage. For one, then two, then four active streams, warm just the new prefixes in index order, starting at 0. Use the system message “You are a careful assistant.” Append two newlines and “Reply with OK.” to each prose prompt, with temperature 0 and a four-token maximum. Measure cold input tokens/s as prompt tokens divided by client seconds to first content or reasoning token. The cold lengths were 95,817 / 95,855 / 95,839 / 95,805 tokens. Each had zero cached tokens.

Add the assistant message “OK” to each prefix. For each repetition 0 through 2, append “Question {rep}: pick three words from the text above and explain at length how they could be connected in a story.” Start the active prompts together, use temperature 1.0, top_k 20 and seed equal to the repetition number. Compute milliseconds per round from server decode time and round count. Use completion tokens minus one for tokens per round. The aggregate two-writer rate uses the shared decoding interval.

| Metric | A | B | Change | 95% interval | Observations per arm |
|---|---:|---:|---:|---:|---:|
| Cold input tokens/s | 2855.66 | 2865.74 | +0.353% | +0.021 to +0.629% | 8 |
| One writer, first token ms | 485.20 | 483.79 | −0.29% | −4.62 to +7.49% | 6 |
| One writer, ms/round | 38.956 | 38.926 | −0.08% | −2.63 to +2.95% | 6 |
| Two writers, ms/round | 49.293 | 49.421 | +0.26% | −4.22 to +5.79% | 12 |
| Two writers, aggregate tokens/s | 85.45 | 82.95 | −2.93% | −5.48 to +3.61% | 6 |
| Four writers, ms/round | 64.589 | 65.098 | +0.79% | −4.61 to +3.23% | 24 |
| Four writers, tokens/round | 1.969 | 1.901 | −3.48% | −6.40 to −0.49% | 24 |

**Collateral results matter.** Matching prompts by stream count, repetition and distinct prompt length, all four cold and all three one-writer hashes agreed across the four starts. Only 3/6 two-writer and 0/12 four-writer sampled hashes agreed across all starts. Outputs varied even within one arm. With one writer both arms accepted 622/1,072 proposals and delivered a median 2.170 tokens per round. With four writers they accepted 2,219/3,033 vs 2,170/2,964 and delivered median per-writer rates of 30.05 vs 29.22 tokens/s. The four-writer p99 gap median went from 96.13 to 101.88 ms. As a sensitivity check, resampling whole groups of four simultaneous writers within each restart gave an interval of −6.64% to −0.04% for tokens per round. Secondary intervals are exploratory and do not isolate the cause of the lower yield. Repeat with fixed replay batches and independently restarted services before changing any defaults.

**Drift and prior result.** A separate six-slot control on image `44f5e7f96d3a` ran W1/W2/W3/W6/W8 four times, 832 successful requests. The first pair varied 0.89% in W1/1 round time. A repeat pair varied 0.22%. Comparing the first pair to the second gave −0.024% for W1/1 and +0.397% for cold input rate. The latter is larger than the measured four-slot gain. The configurations differ and are kept separate. A previous four-slot A/B/B/A test of the cache and direct path through eight splits, before 0172 and 0173, gave 2,855.71 vs 2,864.00 (+0.291%, interval −0.067 to +0.644%, four observations per arm). That version did not clear the timing threshold. The comparison here measures the whole revised path. It cannot isolate the incremental contribution of the last two patches.

## Device verification and profile

With `TF` pointing to the fully patched TensorFold source, compile `tools/cuda_tests/merge.cu` using the command in its header, then run the binary on each idle SM121. CUDA 13.3 with `-O3 --fmad=false` produced 50 registers, 42,016 B static shared memory and zero spills for the new kernel at 1,024 threads per block. Both devices passed 66 cases apiece against a CPU selection and position sort and the stock GPU implementation. Coverage includes 22 unsplit lists, 33 split counts through the gather fallback and 11 timed shapes with 512 rows. Cases include all-empty inputs, duplicate keys, ties, cutoff values, poisoned unused keys and padding.

`device.csv` reports median CUDA event times in microseconds for ten alternating-order pairs of 12 warmed launches. At eight splits on rank 0 the stock and cached selectors took 511.59 and 349.54 µs including gather. A second comparison with the selector fixed measured 347.69 vs 230.15 µs for gather vs direct. At 32 splits the direct comparison took 1,024.04 vs 441.09 µs. The two comparisons have separate controls.

`profile.csv` covers only the **earlier** revision through eight splits. In a 191,894-row diagnostic on rank 0, 282 stream merges took 362.07 vs 164.25 ms, and 134 top-k calls took 72.18 vs 39.31 ms, in about 68.8 seconds of total measured intervals. The small fraction explains how a much faster kernel can deliver a small service gain.

## Greedy and memory checks, series 234

Record cases with `python3 -IB tools/exact.py record --url "$API" --like benchmarks/warp-merge/like.json --streams 8 --label "$LEG" --drafts "$MODE" --out "$LEG.json"` from the recipe root. Use off or on for the drafts label and set the actual engine setting on restart. Compare the records with `tools/exact.py compare`. On each start follow the exact cases with `tools/validate.py` saving the replies, `tools/toolcheck.py` and `tools/needle.py`. The video client used PyAV.

| Leg | Drafts | Both switches | Intra-run checks passed | Concurrent matches from validate.py | Needle prefill s | Head / worker available GiB after needle |
|---|---:|---:|---:|---:|---:|---:|
| 234a | 0 | 0 | 8/12 | 4/8 | 74.83 | 10.74 / 9.80 |
| 234b | 0 | 1 | 9/12 | 4/8 | 74.39 | 10.53 / 9.73 |
| 234c | 1 | 0 | 12/12 | 6/8 | 74.94 | 6.31 / 6.19 |
| 234d | 1 | 1 | 11/12 | 4/8 | 74.72 | 6.92 / 6.29 |

**Same drafting mode.** Both off/on comparisons matched all 23 sequential exact cases and all eight saved solo replies. With bursts and cached solo replays included, the totals were 27/39 plain and 34/39 drafted. The exact command returned failure for both plain starts and the drafted candidate on burst versus solo consistency. All four validate commands passed text, thinking, tool call and result, image, video and long prompt, then failed concurrent equality. Toolcheck and the 194,871-token needle passed on every start.

**Drafted versus plain.** For both selector settings 9/23 sequential cases matched completely. Among 22 cases with identical prompts, 13 differed in the output. The remaining case was a follow-up whose prompt included a previously different reply. All cases including concurrent responses gave 10/39 with both switches off and 13/39 with both on. Both saved-reply comparisons matched 6/8 and failed equality. These results do not establish equivalence across drafting modes.

**Replay to investigate.** In 234d, the 3,586-token sixth request spent 4.206 s queued, ran uncached in the eight-request burst and took 20 rounds. The solo replay hit 3,584 cached tokens, ran 18 rounds and returned a different 40-token response. Its digest matched both instances on the drafted control. This prompt is shorter than the 4,096-visible-key streaming threshold. The materialized selector can still be active. Neither the exact synthetic positions nor the timing evidence proves that concurrent model replies stay identical.

Memory exceeded the 5.5 GiB post-run threshold on both machines after each timing run and each needle. The drafted validation workloads temporarily left only 4.82 GiB available on the worker with both switches off and 5.03 GiB with both on. The peak ten-second full-memory pressure average was 1.08% and decayed. Both settings evicted 122 graph keys per rank during the combined drafted checks. The W1 timing series had zero graph evictions, zero eager runs and 64 successful draft graph checks. The same seven oversized GM kernels were refused at startup. Neither GPU showed new refusals or throttle flags.

**Network counter coverage correction.** The head and worker used opposite active connector numbers. The original collector sampled the first connector on both machines. It recorded both active 200 Gb/s interfaces on the head and inactive interfaces on the worker. In `hardware.csv`, `active_ports_sampled=0` means the worker's recorded zero increases apply only to the inactive interfaces. The active head counters did not increase. On December 27 at 15:34 UTC a separate read of both active worker interfaces found zero error and retry counts and three received pause frames on each interface, matching the head's unchanged transmit totals. That later snapshot cannot establish a worker delta for each earlier run. Repeat with active interfaces on both ranks before relying on small effects.

## Reverse-order check, series 254

To investigate the single drafted replay failure, we restarted both ranks with drafting enabled in the reverse order, candidate first (254e), control second (254f). The same fixed price table, flags, prompts and initially empty session stores were used. These additional starts ran only the exact suite. They did not enter the timing comparison. Both passed 11/12 intra-run checks.

* All 23 sequential cases remained identical across the four drafted starts. The repeat pair matched 29/39 overall. The second candidate missed burst versus replay on request seven. The second control missed request six.
* The first candidate (234d) and second control (254f) matched **all 39 records**, including the same pair of differing outputs on request six. The first and second control matched 34/39. The two candidate starts matched 29/39. These are record counts. The comparator also checks within-start consistency and returned failure.
* A replay failure therefore occurs with both switches disabled. The tests cannot exclude an interaction with the candidate. Reproduce with fixed slot assignments and identical per-round inputs on both ranks before considering a default change.

## Files

`samples.csv` contains observations for the offline bootstrap. `requests.csv` gives per-request measurements and token hashes for series 233. `greedy.csv` holds short server token digests from the initial and repeat suites. The comparisons also checked prompt and text digests, lengths and finish reasons. The six runs are 234a, 234b, 234c, 234d, 254e and 254f in that order. `burst.csv` adds cached lengths, server timings and draft counts for the eight simultaneous requests and their solo replays on all six validation starts. `hardware.csv` gives per-rank memory in KiB, pressure in percent, fabric counter deltas and NVMe sectors. `graphs.csv` records counters at shutdown. No request text, host addresses, environment dumps or service credentials are included.
