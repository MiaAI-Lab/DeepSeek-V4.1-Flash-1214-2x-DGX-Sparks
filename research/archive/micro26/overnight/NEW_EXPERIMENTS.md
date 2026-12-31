> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Tests prompted by the second review

These are follow-up measurements on both GB10s on December 27 UTC. The [fusion review](FUSION_REVIEW.md) and [GitHub survey](GITHUB_RECIPES.md) were written before these tests finished. The tests below supersede their estimates where data exist. PR decisions use independent, full-service comparisons.

## Cache boundaries change latency by about 50 ms

The six-slot release candidate `44f5e7f96d3a` used the fixed six-slot calibration, one warmed prefix with exactly 38,336 cached tokens and no competing clients. The benchmark checked each suffix's tokens, varied the first token to avoid reusing the previous branch, primed each length and ran six paired permutations in alternating order. Every measured request had its intended number of uncached tokens. All 54 completed with zero reported queue time at the median. The smallest sampled memory availability during the trial was 7.23 / 7.79 GiB.

| Uncached tokens | Median server prefill, ms | Median first token, ms |
|---:|---:|---:|
| 400 | 403.30 | 406.04 |
| 401 | 351.00 | 353.65 |
| 402 | 383.70 | 386.87 |
| 409 | 400.80 | 404.18 |
| 416 | 409.80 | 412.73 |
| 417 | 356.40 | 359.33 |
| 496 | 432.70 | 436.01 |
| 497 | 378.85 | 381.87 |
| 498 | 412.05 | 415.09 |

The paired improvement at +401 versus +400 was 52.3 ms (range 50.4–55.6). At +417 versus +416 it was 53.85 ms (49.4–58.4) and at +497 versus +496 it was 53.6 ms (51.9–57.5). Every pair improved. This reproduces the earlier observational pattern under controlled lengths. Raw measurements. The request's final token is handled separately. The remaining encoder length lands on a 16-token boundary at each trough. The experiment changed prompt length. It establishes a cost associated with the boundary but cannot separate extra kernel dispatch, snapshot capture and replay. Instrument the scheduler and preserve exact resume state before changing the cut. Padding production prompts would change their semantics.

## Warp sort and larger split counts

The baseline for this probe is the opt-in cached merge. Each input includes a CPU reference. The suite checks short lists, cutoffs, duplicates, tied scores, empty keys, unused-key poisoning, padding and 512- or 2,048-position outputs. Both ranks passed all 47 fixtures. Median CUDA event times use ten alternating pairs of 12 warmed launches on 512 rows. Measurements by split and rank.

* For 512 valid positions, the bitonic network retains all compare/exchange stages. It groups within-warp exchanges, reducing CTA barriers in the sort from 45 to 15. The one-split case fell from 79.65 to 28.62 µs on rank 0. Between two and eight splits the measured reduction was 18–23% on both ranks. At 32 splits the reduction was 8.6–9.8%. The compiled kernel still uses 50 registers, 42,016 B static shared memory, 1,024 threads and no spills.
* Separately, reading valid strided winners directly instead of gathering the lists saved 32% at 9 splits and 54–55% at 32 on both GPUs. These comparisons hold the sort fixed. The percentages cannot be added.
* Local branch `night26/warp` at `011f3bd` contains the follow-up mail patch against `night26/merge` at `79f3ee8`. Patch 0172 changes the sort and 0173 expands the optional 512-key direct path through 32 splits. All affected switches still default off. Beyond 32 splits the gather remains. The separate combined differential CUDA probe tests the old and new sort in one process.

## Streaming stores in routed MoE prefill

PenK1nG's [streaming-store experiment](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark/blob/c6d27d0d1aa1d2de4bea8292efb2645acb95c74e/patches/v070_upstream/grouped_fc2_grid376.py#L385-L430) suggested changing the cache policy of the existing V3 FP32 vector stores. The local experiment changed the store only. The normal and experimental SM121 cubins respectively contained 42 `STG.E.128` and 42 `STG.E.EF.128` stores. The two serving variants retained 128 registers, 544 B static shared memory and zero spills.

Each GPU ran A/B/B/A with 17 repetitions per measurement, 512 and 2,048 rows, uniform and Zipf routing. All V3 outputs matched the unchanged V2 reference for every run. The serving variants were 9 (default) and 12 (prefetch ahead). Of the 16 rank, routing, size and variant combinations, only one favorable result exceeded the within-arm difference. No configuration beat the spread on both GPUs. Per-start data and comparison. The probe times the down projection alone. A real combine consumes its output immediately, so a different eviction policy could also increase read traffic. No serving or PR claim for this change.

## Stability

The weekly-control harness ran W1/W2/W3/W6/W8 twice and then repeated the same two starts to investigate a 0.89% first-pair difference for one-writer decode. The second pair differed by 0.22%. Pooled pair medians changed from 34.746 to 34.737 ms per round (−0.024%, interval −1.45% to +1.41%) and from 2,907.7 to 2,919.2 cold input tokens/s (+0.40%, −0.20% to +1.00%). The four 1,260-round one-writer groups matched in output hashes, draft counts and round counts. The hardware profile, clocks and counters showed no persistent change. No earlier same-salt weekly pair was available. All four controls are retained, including the first warning. Comparisons, hardware, shutdown, individual requests.
