> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Cold prompts, cached turns and GPU kernel tests

**December 27, 2026 · Two DGX Sparks, GB10 SM121, TP2.** Streamed search and expert weight prefetch together improved median cold input throughput **10.77%**. They saved 3.12–3.30 seconds on each matched pair of roughly 96,000-token prompts. The cached-turn trace identifies a separate opportunity worth about 50 ms. W2 fusion is the strongest new CUDA candidate. **Keep the serving defaults.** Drafted and plain greedy output still diverge on the control, and concurrent replays remain unstable.

The pair was idle when reserved at 14:51:04 UTC. The last job ended at 16:19:57. At **16:26:20 UTC (08:26:20 Pacific)** both model containers and the vision worker were running on the original image `26b09c92165e`. The endpoint reported six slots, warmup complete and both health checks OK. Total exclusive time was 95 minutes 16 seconds. We rechecked container identity and health separately. The experiment used isolated assets and sessions. No experimental setting was deployed.

Run and recovery checks · Cold-read evidence and reproduction · [Counter correction](PORTS.md) · [GPU experiments](PROBES.md) · Independent branches · Test kit · W2 image · mHC comparison

## Cold prompt results

The controls and trials all used the six-slot integration image `ecd828a6cd0a`, DERISKED mul1, FP8 dense prefill, FP32 routed outputs, fixed six-slot calibration and drafts enabled. The launch order was A B S H H S B A. Each launch read four fresh prompts of 95,807–95,909 real tokens and ran three repetitions with one, two and four writers. All 200 requests completed without foreign traffic. The 32 cold requests reported zero cached input. The earlier overnight screen was excluded.

| Setting | Median uncached tokens/s | Change vs A | Median time to first output |
|---|---:|---:|---:|
| A · Triton control | 2,915.71 | — | 32.868 s |
| S · CUDA search only | 3,145.44 | +7.88% | 30.468 s |
| H · Expert weight prefetch only | 2,985.63 | +2.40% | 32.097 s |
| B · Both | 3,229.59 | +10.77% | 29.673 s |

The primary B/A comparison passed the reporting rule. The gain exceeded the largest within-setting restart difference of 0.516% and the 95% bootstrap interval was +10.405% to +11.213%. Only two launches per setting limit what the interval can establish. Prefetch added 2.675% to search, with a 95% interval of +2.352% to +3.085%. The measured interaction of +0.271% had an interval spanning zero. The one-writer cached median time to first output fell from 339.7 to 311.1 ms. One-writer sustained decode was essentially flat at 63.15 and 63.09 tokens/s. Neither the two- nor four-writer result establishes a sustained decode gain.

[Draft #355](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/355) credits [#318](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/318) for CUDA search and [#324](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/324) for weight prefetch. Our change to #318 verifies the entire replacement set and makes interrupted installation recoverable. On the separate `84df67098562` build the installer compared 111,032 lists on **each** GPU. Re-enabling, checking the six cubins against the timed run and restoring the original asset digests all passed. Inference timings come from the integration build. The installer runs outside the inference loop.

## Release blockers and measurement limits

[Separating repeat and restart effects](PARITY.md) shows 11 different outputs among 20 distinct matched sequential inputs when switching draft mode. The shortest reproducer has 2,051 tokens. In the drafted exact suite, 48/48 burst responses matched their cached solo replays within the same start. Repeating either setting changed five burst responses plus their five corresponding replays. The separate short-prompt validation reversed the order and used different prompts. It failed on all four validation starts.

* Every within-mode comparison matched 23/23 sequential cases. Including bursts and solo replays, A1/B1 matched 39/39 and A2/B2 matched 31/39. Repeating the control itself matched 29/39. Plain versus drafted output matched only 9/23 sequential cases in each setting. All four validation starts failed concurrent versus solo parity. Tool calling and the 194,871-token needle passed on all four. See gate results and case data.
* The lowest sampled available memory while timing was 6.50/7.10 GiB on head/worker. Longer correctness tests briefly left 4.64 GiB on the worker for A1 and 5.03 GiB for B1. No failed launches, graph drops, draft graph mismatches or additional kernel refusals were recorded. The seven existing unused expert kernel refusals were unchanged. See hardware and graph counters.
* The early collector read inactive worker ports. Active worker deltas are unavailable for the previous campaign and A0, B0, A1 and B1. The [correction](PORTS.md) is in [#349](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/349) and [#351](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/351). The later six timed launches sampled active ports on both ranks, without increases. The fully monitored B2/A2 comparison alone gained **10.52%**.

## Why some cached turns cost an extra 50 ms

The boundary test used the six-slot control with 95,776 cached tokens, 18 priming requests and 36 measurements. It tested every suffix length from 400 through 417 in randomized then reversed order. The maximum queue delay was 2 ms. The two adjacent transitions were repeatable.

| Uncached suffix | Median server prefill | Median change to next length |
|---|---:|---:|
| 400 → 401 | 447.90 → 392.55 ms | −55.35 ms |
| 416 → 417 | 456.25 → 397.50 ms | −58.75 ms |

The median excess across the 16 nonzero residual lengths was 54.825 ms. The residual is `(prompt_tokens - cached_tokens - 1) % 16`. Counting the warm prefix, calibration, primes and measurements predicted 51 short encoder segments totaling 417 rows. The profile recorded exactly 51 and 417. Each short segment averaged 52.87 ms of GPU time, including 20.55 ms for routed gate/up and down and 19.19 ms for dense projections. The 57 common 127-token replay passes averaged 99.44 ms. They do not explain why only some lengths pay the extra cost. The apparent 155.89 ms FP32 index projection was in the initial 17-row startup segment and averaged only 0.205 ms per warmed short tail.

The tested prompts had different lengths. This comparison diagnoses overhead. A correct scheduler change must preserve tokens, eligibility for the next cache hit, the aligned saved snapshot, CED replay, rewind and per-layer outputs. The next experiment should process the residual with the preceding encoder piece while retaining the same checkpoint. Test all residues plus resumed and interrupted sessions. Do not pad user prompts. Lengths · Paired results · Predicted pieces

## Remaining headroom

The profile's 46 full 2,048-row encoder pieces totaled 31.854 s of GPU intervals on one rank. Routed projections accounted for 28.05%, dense projections 13.83%, search 10.42%, mHC plus its finish kernel 10.26%, and the separate combine 4.13%. Search time per full piece rose from 25.54 to 75.72 to 121.47 ms across successive 32K bands. This helps explain the value of CUDA search on long inputs. Intervals include the profiled control, with instrumentation and a different prompt. These fractions cannot be added to the measured 10.77% improvement.

The table below uses generated inputs, the real CUDA arithmetic and alternating timing pairs on each device. All 234 routed, 216 W2 and 136 mHC comparisons passed **per GPU**. No serving gain has yet been established for these three candidates.

| Candidate | Isolated result | Next action |
|---|---|---|
| Shared W2 plus routed sum | 23.82–25.36% less time for the kernel pair at 2,048 rows and 28.75–29.94% at 512. Faster in 120/120 alternating pairs across 12 shape/device cells. | First candidate for a full serving run. Preserve six FP32 FMAs in slot order, add shared W2 last and round once. Verify per-rank dispatch, scratch lifetimes and graph fallback. |
| mHC aligned stores | At 512 rows with the actual finish kernel, the four-mode median fell 2.98–3.40%. The common post boundary alone saved 2.38–2.80%. | Test aligned stores independently. The transpose variant only saved 0.69–0.73% across the same four modes. |
| Expert pass cap 64 → 32 | Mixed small fixtures saved 1.53–2.25% with ordinary routing and 2.25–2.34% with prefetch. For 127/128 rows the reduction was 0.47–0.50% and 1.08–1.20% respectively. | Collect a real routing histogram before specializing. Dropping 80–88 bytes of local storage and 12 KiB of dynamic shared memory still left two resident blocks. |
| Separate six-slot combine | Consecutive row tiles saved 2.15–2.57% of the 2,048-row pair. Unrolling alone was slightly slower. | Retain as a smaller fallback experiment if fusion loses too many eligible sites. |

At 2,048 rows W2 fusion saved 0.413–0.445 ms per pair. The profile counted 920 separate combines. At 100% coverage with all savings exposed, that corresponds to 380–409 ms, or **+1.21–1.30%** encoder throughput. At 50% coverage the estimate is +0.60–0.65%. Using the six-slot plan to weight the four K2 10 and sixteen K2 12 calls gives **390.15 ms on rank 0 and 388.21 ms on rank 1**, or about **+1.24%** on the profiled encoder intervals. TP2 runs both ranks together, so use one estimate at a time. The actual model has yet to demonstrate dispatch coverage, bitwise equality or end-to-end speed for this patch.

The W2 image includes the same four measured instruction streams in both serving executables. Across two fixtures and 96 host comparisons, enabling W2 preserved the 127-row plan and removed 20 combines at every tested size from 128 through 2,048. A mock driver also confirmed 40 launch and fallback histories. Both four-slot and six-slot profiles found all 134 required Triton variants on the builder inventory for each rank. The five existing host fixture failures are unchanged. For mHC, the shipping candidate adds an alignment check to the timed prototype. Host tests matched the original memory writes at all four float offsets. Its GPU cost is still unknown.

With uniform and inverse-rank fixtures at the baseline prefetch setting, the 32-member cap projects to only 0.31–0.46 ms per short encoder pass and 0.18–0.20 ms per replay. Avoiding the extra pass is a larger opportunity. These calculations assume comparable timings and zero overlap with other work. Recompute the estimates.

## What the next targets require

I applied uniform hypothetical time or yield changes to each of the two combined launches and recomputed the original median. These estimates use eight cold requests and six one-writer cached requests. The time per round and output per round alternatives each hold the other fixed. The calculation preserves each request's measured round count and streaming interval.

| Target on the measured workload | Required improvement |
|---|---|
| 3,300 cold input tokens/s | 633 ms less per approximately 96K request |
| 3,500 cold input tokens/s | 2.293 s less per request |
| 65 generated tokens/s, one writer | 1.070 ms less per round or 0.070 more streamed tokens per round |
| 70 generated tokens/s, one writer | 3.599 ms less per round or 0.252 more streamed tokens per round |

The conditional W2 saving alone is smaller than the 633 ms needed for 3,300. Its projection comes from a different control trace. For a next model comparison, measure W2 on its own parent first. Re-evaluate it together with streamed search and prefetch only after the separate test passes. Cached-turn tail reduction serves a different workload.

For decode, the earlier X8 result remains the strongest repeated single-writer improvement. Before bundling it with any prefill change, isolate the first divergent greedy token with fixed request order, trace proposal acceptance and verification, then repeat validation with drafts off and on. Repeat any winning kernel in a separate same-image A/B/B/A comparison with the original timing, exact-output, memory and active-port checks. Keep sampled concurrency and cache-join latency separate from the primary cold measure.
