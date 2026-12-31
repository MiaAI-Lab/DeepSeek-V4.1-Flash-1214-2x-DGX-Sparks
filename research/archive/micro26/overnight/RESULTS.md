> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Two-Spark performance results, December 26–27, 2026

**For single-writer decode, prioritize Engram X8. For cold prompts, validate streamed search together with expert weight prefetch. For short additions to long chats, investigate the 16-token cache boundary first.** Keep the serving defaults while investigating the existing greedy mismatch between drafted and plain decoding.

[Timing and reporting plan](PLAN.md) · [Review of historical traces and kernel fusion](FUSION_REVIEW.md) · [54-repository survey](GITHUB_RECIPES.md) · [Follow-up experiments](NEW_EXPERIMENTS.md) · [Previous benchmark review](../../2026-12-26_performance_headroom_review.md) · Test kit

## Service restoration

The Sparks were reserved after two idle checks at 03:56 UTC on December 27. The last benchmark finished at 14:26:58 UTC. Both original model containers and the vision worker were back on the original `26b09c92165e` image by **14:33:16 UTC (06:33 Pacific)**. The service and vision health checks returned `ok`, warmup was complete and six slots were available. Image and memory checks · Health · Timeline · Registry. Test sessions and asset swaps were isolated. No experimental configuration was deployed to the restored service.

## Timing decisions

A change qualified for a performance report if its primary metric improved by more than the larger within-setting restart difference and the 95% hierarchical bootstrap interval excluded zero. We used two fresh starts of each setting in A/B/B/A order, a common image within each experiment and the same calibration file, prompts and workload order. The primary throughput measure for cold input divides uncached prompt tokens by client time to first output. For decode it is milliseconds per round at the specified writer count. Each calibration is specific to the slot count. The intervals reflect a limited number of restarts. They do not resolve baseline correctness issues.

| Test | Control → candidate | Change and 95% interval | Decision |
|---|---:|---:|---|
| Engram X8, four slots, one writer | 38.184 → 37.336 ms/round | −2.22% [−2.76, −1.17] | [Draft #349](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/349) verifies [#325](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/325) and fixes the launch catalog. |
| Engram X8, six slots, one writer | 34.46 → 33.59 ms/round | −2.5% [−3.9, −0.5] | Separate confirmation in the integration build. |
| Cached top keys, warp sort, direct split reads, four slots | 2,855.66 → 2,865.74 cold input tokens/s | +0.353% [+0.021, +0.629] | [Draft #351](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/351). Revised merge data. Repeat with another salt and check four writers. |
| Earlier cached merge through eight splits | 2,855.71 → 2,864.00 cold input tokens/s | +0.291% [−0.067, +0.644] | Inconclusive. Retained to show the earlier result. |

**Engram.** The speedup belongs to the X8 projection in #325. Our added launch records and script tests are identical in both arms. One-writer decode rose from 55.51 to 56.67 tokens/s at four slots and from 57.87 to 59.39 at six. Each comparison had identical one-writer hashes and draft counts. There was no clear gain for two writers or cold input. X8 costs 150 MiB per rank. Four-slot drafted memory after the 194,871-token needle was 6.14 / 6.42 GiB on the candidate. Available worker memory briefly reached 5.05 GiB during validation. The median longest writer pause during a mixed read rose 323.6 → 341.2 ms, with a wide interval spanning zero. Data and reproducer · Mixed traffic.

**Split merge.** Adapting [ArcFlash's key caching](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/931f99a61364b697de1ab35459512032e0240027/zig/patches-upstream/0116-dsv41-cache-n-4096-keys-in-SMEM-and-skip-early-exit-.patch), using warp shuffles to cut 512-way sort barriers from 45 to 15 and reading the strided winners for 2–32 splits saved 79–182 ms in all eight matched cold pairs. Both ranks passed 66 exact device cases each. Per-kernel times explain the opportunity. The earlier diagnostic attributed only 434 ms of 68.8 s to the two affected sites. The new end-to-end effect exceeded the within-arm spread of 0.178%, but the six-slot weekly control shifted +0.397% between pairs. Those two configurations are independent. The lower confidence limit is close to zero.

Four writers delivered **3.48% fewer tokens per round**. Resampling each simultaneous batch together gives an interval of −6.64 to −0.04%. None of the 12 sampled four-writer outputs was identical across all four starts, even though prompt lengths and seeds matched. Check a deterministic fixed-work replay of four writers with recorded verification depths and schedule before promoting this result. One-writer time was essentially unchanged. Both options remain off. Offline reproducer · Per-request data.

**Replay follow-up.** In the first drafted candidate, the sixth burst request returned a different 40-token response from its cached solo replay. Two more restarts in reverse order gave 23/23 sequential matches. The second control reproduced both hashes of the sixth-request failure and matched all 39 records from the first candidate. The second candidate missed the seventh replay. Both settings can fail. The 3,586-token sixth request fits below the 4,096-visible-key threshold in the engine. The materialized selector may still run. Burst queue times, lengths and accepted counts. The four-slot drafted candidate retained 6.92 / 6.29 GiB after the needle. The worker reached 5.03 GiB mid-validation versus 4.82 GiB on the control.

## Highest potential screen

The six-slot integrated image used unchanged dense FP8, FP32 routed output, MoE FP8 off, fixed pricing and the same prompt salt. Every screen warmed two nominal 100K contexts after the same exactness workload. Each configuration below ran **once**. A new service start and independent controls are necessary before making a performance claim.

| Series | Change | Cold input tokens/s |
|---|---|---:|
| 150 / 180 / 184 | Same-image control | 2,901 / 2,900 / 2,903 |
| 160 / 170 | First direct merge / shared key cache alone | 2,917 / 2,909 |
| 181 | Vector rotation | 2,905 |
| 182 | `GM_AHEAD` | 2,979 |
| 183 | Rotation, cache, direct reads and `GM_AHEAD` | 2,987 |
| 200 | `STREAM_SEARCH` | 3,155 |
| 215 | `STREAM_SEARCH` and `GM_AHEAD` | **3,237** |
| 230 | Control after restoring the original kernels | 2,923 |

The combination was **10.75–11.50%** above the bracketing controls. Both switches already have upstream work [#318](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/318) and [#324](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/324). We did not submit a duplicate. Both ranks matched 20,516 one-split and 90,516 multi-split lists apiece with 3.29–3.49× kernel speedups. The serving test replaced six cubins in isolated test assets only and verified the original hashes on return. Comparing against control 184, the search run matched 39/39 greedy cases and the combination matched 31/39, including all 23 sequential cases. Concurrent results also varied on repeated controls. Service data · Rank 0 · Rank 1.

**Next test.** On a common build compare both switches off, each switch alone and both together in repeated balanced orders. After validating that stack, test the revised merge on top of the faster search. Include 24K, 100K and longer prompts crossing 8, 9, 32 and 33 split dispatch boundaries, FP32 routed outputs, fixed prices, both drafting modes and concurrent verification. Measure the interaction directly. The merge comparison above used regular search assets.

## Small decode changes and negative results

Six slots, nominal 24K, four single-writer repetitions of 224 tokens following the same 39-case exact suite. These are screens. Differences of a few tenths of a millisecond can come from restart variation. The table gives one-writer median ms/round. All measured metrics · Arm definitions · Independent patches.

| Series | Setting | ms/round |
|---|---|---|
| 100 / 108 / 140 | Controls | 34.61 / 34.57 / 34.65 |
| 070 / 080 / 090 | X8 and index / X8 / index | 33.87 / 33.82 / 34.52 |
| 101 / 102 / 103 / 104 | Grid cap / wide / two reads / wide and two reads | 34.59 / 34.51 / 34.71 / 34.66 |
| 105 / 106 / 107 | Wide and two reads, fill 1 / 2 / 4 | 34.47 / 34.43 / 34.37 |
| 110 / 120 / 121 / 122 | Bounded waiters / warp matches / search first / index and search first | 34.65 / 34.83 / 34.69 / 34.52 |
| 130 / 131 / 132 / 133 | Attention few / Markov / draft split 2 / split 4 | 34.60 / 34.61 / 34.58 / 34.56 |
| 135 | X8, index, bounded waiters, grid and warp matches | 33.70 |

The bundle includes X8. There is no isolated evidence of another large saving. The first synthetic expert test compared discarded scratch space. Its result was invalid. The corrected fixture passed 1,053 cases per device. Expert timings show a 0.49% BF16 fill-four gain at 1–4 rows and a 1.47% slowdown at 17–64 rows. Consider a row-limited trial only. A separate PenK1nG-inspired streaming-store test produced the intended SM121 stores and matched the reference, with no consistent improvement on both GPUs.

## Four and six concurrent writers

The router and attention switches were tested separately between two control starts. All four used six slots and the same sequence of sampled prose, greedy prose and code copy with four and then six active writers. Each cell shows **median ms/round per request / aggregate tokens/s** over the shared decoding interval. Throughput has only two repetitions per cell. The 280 requests include warmups. No requests failed. Metrics, yield, rounds and acceptance · Checks.

| Writers and workload | Control 1 | Router | Attention | Control 2 |
|---|---:|---:|---:|---:|
| C4/sampled | 66.72 / 126.66 | 65.94 / 126.97 | 64.12 / 123.96 | 66.18 / 126.07 |
| C4/greedy | 75.20 / 133.92 | 73.89 / 137.70 | 75.37 / 145.75 | 75.87 / 134.51 |
| C4/copy | 159.55 / 363.80 | 159.41 / 365.28 | 161.35 / 363.63 | 167.38 / 345.58 |
| C6/sampled | 89.53 / 144.39 | 90.98 / 149.69 | 90.55 / 145.15 | 88.19 / 146.72 |
| C6/greedy | 98.43 / 153.60 | 100.76 / 149.68 | 99.47 / 148.32 | 97.33 / 146.17 |
| C6/copy | 252.30 / 309.56 | 252.61 / 321.98 | 266.75 / 310.21 | 263.24 / 313.30 |

Four-writer sampled attention cut round time to 64.12 ms but delivered less throughput than either control. The router gave a small four-writer improvement on greedy prose, while six-writer greedy round time rose versus both controls. Copy time moved by 4–5% even between controls. Comparing response hashes grouped by repetition and input length, even the two controls shared none of the greedy prose hashes at four or six writers. This is high variability for a kernel comparison. There is no qualifying PR result here.

**Workload order matters.** The router and final control ran the 39-case greedy suite immediately after the multiwriter workload and matched 39/39. Both returned a different 41-token answer to the same uncached 4,079-token prompt compared with the earlier fresh control. The attention arm matched the fresh control on that prompt, but matched the final control on only 22/23 sequential and 34/39 total cases. This calls for a fixed request sequence and verification-depth trace. Neither direction is enough to assign causality to a kernel.

## Reliability and reproducibility

* 98 queue jobs completed. A zero job exit means the harness finished. Individual validation statuses are recorded separately. 69 workload runs yielded 2,156 benchmark request records including warmups and 76 intentional stops. No recorded request errors or foreign traffic. These totals exclude the separate greedy suites and the other validation commands.
* 60 greedy suites covered 2,340 cases across five image IDs. All 23 sequential cases were stable across the 10 plain starts. Across the 50 drafted starts, 22 were stable and the remaining case varied after the multiwriter workload. Within-start replay checks passed on 47/50 drafted and 0/10 plain starts. By case · Burst counters.
* For both standalone PRs all 23 sequential cases matched **within** each mode. Across modes only nine matched completely. Of 22 identical prompts, 13 produced a different reply. The remaining follow-up included a changed prior reply. A cold 2,051-token prompt and its cached retry both diverged. Reproduce it with fixed prefixes, batching and verifier rows, capture the first differing target logit and compare the drafted and plain paths before tuning acceptance.
* All 20 tool checks and 20 long needles passed. All 20 validation commands failed concurrent-versus-solo equality. Eight also failed equality with saved replies. The [controls](controls.md) and the reverse-order retest show that disabling the candidate does not eliminate these failures. Both PRs are drafts.
* Hardware telemetry covers both ranks of the 69 workloads. Both ranks had zero non-idle clock flags, unexpected kernel refusals and NVMe requests in flight at timing start. Active head fabric counters did not increase. The worker collector monitored inactive interfaces. See the [correction and coverage limits](../followup/PORTS.md). The lowest post-workload available memory was 5.76 / 6.37 GiB. The separate validation workloads experienced lower transient memory as documented above. Graph shutdown counts include 1,264 draft checks with no mismatches and 14,992 evictions summed across the two ranks, concentrated in validation and mixed traffic. Neither primary four-slot timing series evicted graph keys.
* The first weekly pair showed a 0.89% one-writer drift warning. The repeat showed 0.22%. Pooled earlier and later pairs moved −0.024% in round time and +0.397% in cold throughput. No persistent hardware change was identified. Keep the warning in view when evaluating small effects. All four control starts.

**Reproduction.** Verify the 337 MiB tested kit against its checksum and follow START.md. The included Docker delta is the integrated image `ecd828a6cd0a` and needs the matching NVIDIA PyTorch 26.07 base layers. The Git bundle includes 18 branches. Rebuild the separate four-slot images from `night26/engram` and `night26/warp`. No model weights are bundled. The corrected expert fixture replaces the original runner in this archive. Both timing analyses were reproduced from an extracted clone. Private raw logs and host data stay out of the PRs and the kit.

To regenerate local summaries from the private receipts, run `python3 -IB campaign_audit.py`, `python3 -IB burst.py` and `python3 -IB copy_review.py` from this directory. To reproduce each public comparison offline, run `python3 -IB public/engram-x8/reproduce.py` and `python3 -IB public/warp-merge/reproduce.py`.

**Deferred within the overnight window.** Late Engram prefetch under mixed traffic, combining streamed search with the revised merge, and combining the attention writer with few-row attention, router tiling or expert fill were deferred. The two additional exactness starts and final matched-order control took priority. No result is implied for those combinations.

## Remaining work and performance budget

1. **Coalesce work at the cache boundary.** At a 38,336-token cached prefix, +400 → +401 saved 52.3 ms of median paired server prefill. +416 → +417 and +496 → +497 saved 53.85 and 53.6 ms. Each of the 18 paired differences had the same sign across 54 measured requests. Instrument encoder pieces, snapshot capture, 127-row replay and final verification separately. Test a combined encoder pass that preserves the exact snapshot and resume state. Changing user prompts to force alignment changes semantics.
2. **Target short routed-expert tiles.** Small encoder and replay pieces spent 44% and 55% of event time in gate/up and down projections in the 24K diagnostic. A 10% reduction at those sites would save about 3.2 ms per small encoder piece and 6.4 ms per replay piece. Count actual group membership, then compare a 32-member tile and long-tile-first scheduling against the existing fused path.
3. **Fuse shared W2 output with ordered combination.** Retain the FP32 weighted FMA chain in slot order, add the shared value last and round once. The trace shows 36.91 GB per rank of logical round trips across 22 full segments. That is an upper bound on traffic removed. A 20% reduction in the 3.79% combine site would yield about 0.76% faster prefill in this trace. Test coalesced mHC stores separately. A 5% reduction at those sites is worth roughly 0.34%. Measure spills, L2 misses and live consumer reads. Gains may overlap.
4. **Increase useful speculative yield.** At 1.995 delivered tokens per 33.59 ms, reaching 65 tokens/s needs 30.69 ms per round at unchanged yield, or 2.183 tokens per round at unchanged time. An extra 0.05 delivered tokens can cost only 0.84 ms at break-even. Measure first-rejection depth and filtered proposal probabilities on matching prefixes. Test up to 15 candidates on strong first copy hits with edits at token nine as a negative control. Keep pricing fixed. Capture actual expert reuse and the 2–4 row decode cases before changing verifier scheduling.
5. **Measure shared-prefix and mixed scheduling.** Repeat W4 with one leader and delayed followers against simultaneous starts. A historical burst computed 177,068 rows. Complete prefix reuse would reduce that to 36,411, a theoretical 79.4% reduction in rows. Test 127–181 uncached tokens behind four or five live writers on six slots. Report reader first response alongside writer p95/p99/max gaps, cancellation and resumed hashes.

For any kernel taking fraction `f` of observed time, removing fraction `r` of its cost gives a throughput factor of `1 / (1 - f*r)` if everything else stays fixed. These estimates are conditional. The 24K profile contains no eager decode windows. It cannot establish a 100K or 1M ceiling. The [GitHub survey](GITHUB_RECIPES.md) separates native weights, different precision, synthetic inputs, greedy decoding and aggregate concurrency. Higher external numbers identify experiments to run on the same weights and workload.
