> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Where performance remains on two DGX Sparks

**[Follow-up on four community builds](2026-12-26_community_performance_followup.md)** revises the cold-prefill targets, adds a test for the output differences and compares the patch sets against this candidate. The local measurements below are unchanged.

**DeepSeek-V4.1-Flash-1214 · TP2 · 26 December 2026 Pacific time.** Includes the 27 December UTC runs through the eight-PR candidate and disk-floor test. This is a read-only analysis of existing measurements. No new inference runs, settings changes or deployments.

## Decision

For ordinary sampled writing with one active stream, **65 tokens/s is a useful next target** from about 60. It takes 2.59 ms less per round, 0.169 more emitted tokens per round, or a combination. **70 tokens/s is a stretch** requiring 4.86 ms or 0.340 tokens. No remaining tested switch demonstrates either gain with unchanged output. The largest avoidable work I found occurs when several requests arrive with the same uncached prefix. The best broadly applicable bets are speeding up short additions to long chats, improving the first draft prediction and reducing the time writers lose to prompt processing.

| Where to spend effort | Size of the opportunity | Evidence and next decision |
|---|---|---|
| Shared system or tool prefix at burst arrival | 177K → 36K computed rows in an eight-request example. About 24–25 s to the last first token vs 58 s if followers behave like the two existing hits | 46 historical bursts. Count similar arrivals in real traffic and test one shared checkpoint |
| Small additions to cached long chats | A 50 ms cut saves 15% on the candidate's short question and 7–10% on historical 500-token additions | Time the encoder, last 127 rows, session work and final token separately. Test batching of simultaneous final passes |
| One or two writers | 1–3 ms saved per round buys about 3–10% for one writer. Five percentage points more draft acceptance buys 4.3% at fixed cost | Measure actual expert reuse at 2–4 verification rows and first-draft misses. These gains can overlap |
| Simultaneous prompt and output work | Historical 32/16 SM split gives a contention-free estimate of 1.42× joint work. A 1.15–1.42× improvement on a hypothetical 22% of elapsed time gives 3–7% overall | Run the staged memory contention test before building a concurrent engine |
| Long edits, restore stalls | A few seconds on outliers. Tens of seconds if a real long-prefix miss can be recovered | Establish how often either happens on the candidate. The partial restore experiment never established a disk hit |
| Cold prefill | 3,000 / 3,100 / 3,200 tokens/s require 3.0 / 6.2 / 9.1% less time from 2,909 | A new exact 2–3% would be meaningful. All the faster precision modes tested so far changed replies |

These are separate workload scenarios. Adding their percentages would count some improvements twice. I used the unchanged-output preference recorded in `621906f:decisions.md`, including for mixed precision. The Dec 16–20 production sample in the repo review, section 3.4 has 9,117 requests excluding the incident day. **72% of decode time was at one or two streams, 62% at 128K+ context, and about 79% of prefill time went to additions under 16K on cached prompts.** These are separate distributions. About 95% of requests used thinking. Cold prompts were about 7% of prefill time. Refresh those weights before budgeting a large implementation.

## Which benchmark is the baseline?

| Comparison | Cold read, nominal 100K | 1 / 2 streams, ms per round | What it establishes |
|---|---:|---:|---|
| Dec 24 A, `.int0154`, image tag ending `26b09c92165e` | 3,234 | 33.34 / 43.43 | Historical service configuration, six slots, mixed precision |
| Dec 24 B, full local integration `9c2abfd6b6f2` | 3,196 | 34.26 / 44.96 | [Four-start A/B/B/A](ab-perf-v1.6.1/compare.json). B was 1.2% slower cold and 2.8 / 3.5% slower per round |
| Dec 24 B soak, 23 clean cycles | 3,206 | 34.16 / 44.27 | One writer 61.05 tokens/s, two combined 90.79. Useful for variability and repeated burst patterns |
| Dec 25–26 #316 `937dbe8`, `30d4ab4b63af`, `p1-base` | 2,859 | 37.31 / 47.46 | Four-slot upstream reference with drafts, FP8 MoE off |
| Dec 26 local time, eight PRs `6f4230c`, `44f5e7f96d3a` | **2,909** | **34.43 / 44.80** | One integrated six-slot run, vision on, drafts on. **60.12 tokens/s** one writer, **89.00** two combined |

The Dec 24 pair had FP8 MoE and tensor-core routing on, plus different NCCL, Engram cache, PDL and session settings between arms. It compares two complete configurations. The 8.5% lower single-stream round time quoted for the later candidate is relative to four-slot #316. **There is no matched proof that the candidate beats the older service.** The candidate's two cold prompts were 95,831 and 95,824 tokens. Its 194,871-token needle took 73.55 s to prefill and returned the right answer.

The checkout under review is `integrate/perf-v1.6.1` at `48d2e2d`. It carries the Dec 24 patch stack. The eight-PR recipe at `6f4230c` uses different patch numbers. For example, local `0136` contributed to RC `0148`, and local `0148` became RC `0151`. The current script still defaults to 1,024 rows beside writers. The tested RC used 512, `SESSION_MARKS=0`, `KV_SPLIT=0` and `SESSION_ASYNC=1`. The working tree also has local changes to environment forwarding and W8 peer settling. Record the effective environment per run.

### Correctness changes the release decision

The last registry entry highlights the drafts-off subset. The head Spark's `unmask/unmask_p2.log`, `exact-rc8pr-d*.json` and `validate-rc8pr.log` give the following fuller picture.

| Six-slot candidate vs four-slot reference | Differences in 23 non-concurrent cases | Differences in all 39 | Checks within the candidate |
|---|---:|---:|---|
| Drafts off vs `next_sprint/exact-stock-d0-fresh` | 0 | 13 | Five solo/concurrent comparisons differed |
| Drafts on vs `out/exact-s1` | **11** | **21** | `repeat_2048` differed from `len_2048`. The first request was cold and the repeat had 2,048 cached tokens |

I checked the input hashes too. Of the 23 drafts-on cases, **10 of 22 with matching prompts differed**. The eleventh difference, `conv_C2`, inherited a different previous reply because the harness appends each response. For the repeat failure, the identical 2,051-token input produced 41 tokens both times. The cold result matched the drafts-off result and the cached repeat matched the four-slot drafts-on reference. That pair is a small reproducer for the next test.

The separate drafts-on validation matched solo output in **4 of 8** concurrent requests and exited with failure. Functional text, thinking, tool, media and needle checks passed. The four-slot stock drafts-on exact record itself failed four solo/concurrent checks. The drafts-on calibration also changed from `a614c9208d9134e6` to `69b45383b0ee3b08`. These comparisons cannot identify a responsible patch. The repeat failure warrants investigation even without any reference.

**Before promotion**, repeat #316 against itself at six slots, then compare the candidate at six slots with identical common flags, compatible calibration content, request order, salt and clean session state. Run drafts off and on in separate starts. Exercise cold, cached repeat, solo and concurrent cases separately. Capture first divergence by token position, chosen draft depth, cache cut, verification shape and rank. Distinguish stable differences from stock variability. Matching output hashes alone cannot prove floating-point equality inside the kernels. The lowest reported worker memory after W1/W8/W10 was 5.9 GiB, only 0.4 GiB above the campaign's 5.5 GiB check.

## Which patches earned their gains?

Patch numbers here use the eight-PR recipe. Values are medians from the indicated arms or the recorded paired comparison. Starts are the independent replication unit.

| Change | Rechecked result | Interpretation |
|---|---|---|
| #331 `0146–47` chat memo and cached reply openers | `out/s1,t1,t2,s2`. First token after +500 at 100 / 200 / 400K went 718 → 509, 864 → 615, 1,342 → 736 ms. 400K +4K went 3,556 → 2,967 ms | Large host-side gain. Earlier 400K preparation was 596 → 15 ms. Most remaining wait is downstream |
| #334 `0148` keep GPU drafts for `top_k=1..64` | `kout/base3,base4,topk1,topk2` at `top_k=20`. 37.81 → 34.31 ms and 54.98 → 60.09 tokens/s, two streams 81.8 → 88.9 | Avoids redundant draft work. Four starts in A/A/B/B order. The larger local stacks buy little more here |
| #338 `0150` escaped JSON shadow lookup | `upout/bench-{base,jsoncopy}-*-p4-d1`. Greedy JSON copy 131.5 → 181.6 tokens/s, sampled +39%, longer JSON +22%, plain code roughly flat | 6.37 → 10.68 tokens/round while accepted fraction moved only 82.1 → 83.1% and rounds got slower. Longer useful spans won |
| #339 `0151` two-tile dense projections for 17–64 rows | `upout/bench-{base,lin2}`. Four-stream copy 176.95 → 158.45 ms, 323 → 377 tokens/s combined. True six-slot copy 274.5 → 261.1 ms. Prose essentially flat | Real width-specific reuse. First four-slot JSON and lin2 legs each carry a foreign flag. Their clean second legs still show 181.7 JSON tokens/s and 162.0 ms for four-stream copy. Treat pooled effect sizes as directional |
| #341 `0152–55` resilience, fences, text memo with vision and fairness | Live W10 long reader 43.11 → 41.13 s with `PREFILL_OWE_ALONE=0`. RC disk-floor stress 6/6 HTTP 200 | Keep the correctness and fairness fixes. W10 was a smoke comparison |
| #342 cache directory retention | Cleans stale compatible-version folders at startup. The earlier full-disk incident saw writes recover from 35–150 MB/s to 4.2–4.9 GB/s after cleanup and trim | Preventing another storage cliff can protect seconds of tail latency. The recovery included maintenance |
| #343 `0156` ordered tiled FP32 router | `overnight/re{0,1}_{1,2}` same-image A/B/B/A. 2,858 → 2,916 tokens/s cold, 37.64 ms unchanged | Strongest recent exact cold gain, +2.0%. The 484 → 460 ms first-token change did not clear the comparison's noise test |
| #344 `0157–58` restore priority and waiting only on needed pages | `overnight/sa{0,1}_{1,2}`. W8 other requests 724 → 716 ms, observed worst ~815 → ~741 ms. Evicted 200K 931 → 917 ms | Modest improvement for other requests. The direct eviction comparison was inconclusive. The old 55–61% figure came from a different path and configuration |

The integrated candidate also recorded 179.4 tokens/s on greedy JSON copy, 344.9 / 307.0 combined on four / six copy streams, and 128.2 / 147.2 on sampled prose. Six concurrent copies actually delivered less aggregate throughput than four in that run. Test an admission limit for long-copy workloads only if queue-inclusive completion time also improves. The C4/C6 prose fixture uses `top_p=0.95` without `top_k`, unlike W1. A C6 request burst on a four-slot server cannot establish six-way scaling.

## How much single-stream speed is left?

### Start with useful tokens, including rejected work

Across seven RC W1/1 requests, 1,299 rounds proposed 2,282 drafts and accepted 1,382. The server emitted 2,681 tokens after the first token of each request in 44.6147 s. Pooling counts gives **34.345 ms, 2.064 emitted tokens per round and 60.09 tokens/s**. This ratio of sums differs slightly from the per-request medians above.

| Target tokens/s | Round budget at today's yield | Time to remove | Extra emitted tokens/round if time stays fixed | Acceptance required at the same 1.757 drafts/round |
|---:|---:|---:|---:|---:|
| 63 | 32.76 ms | 1.59 ms | 0.100 | 66.2% |
| 65 | 31.75 ms | 2.59 ms | 0.169 | 70.2% |
| 70 | 29.48 ms | 4.86 ms | 0.340 | 79.9% |
| 75 | 27.52 ms | 6.83 ms | 0.512 | 89.7% |
| 80 | 25.80 ms | 8.55 ms | 0.684 | 99.5% |

The columns are alternatives. At this observed proposal count, accepting **every** draft at the same cost gives `(1299 + 2282) / 44.6147 = 80.27` tokens/s, +33.6%. This is a counterfactual bound for these proposals. Longer matches or faster rounds change it. Real improvements also change later windows and the sampled path. Five percentage points of acceptance above 60.56% buys 4.26% more output under the same assumptions, or 3.76% on W1/2 using that run's counts. Saving 1 / 2 / 3 ms at fixed yield gives 61.9 / 63.8 / 65.8 tokens/s.

The [Dec 22 phase breakdown, sections 10.4–10.8](2026-12-22_repo_review_and_experiment_plan.md) puts a 96K round at 30.3 ms verification, 3.0 ms draft, 0.02 ms Engram wait and ~0.3 ms other. At 393K verification took 33.3 ms. These historical timings set priorities, pending a fresh trace.

* Reducing verification **time** 5 / 10% would raise throughput about 4.7 / 9.9%. Hiding half the draft pass buys ~4.7%, deleting its entire cost while keeping its yield ~9.8%. The GPU and data dependencies make the latter unrealistic. Even an early start on the 51% of historically fully accepted rounds could hide only about 1.5 ms before paying for a guess, taps and scratch.
* The measured one-stream curve was 33.7 / 34.3 / 34.5 / 36.0 / 36.6 ms at 96 / 168 / 196 / 350 / 393K. Removing **all** growth from 96 to 393K buys about 8.6% at 393K. A faster indexer can capture only some of this. The much higher unconditioned production latencies include interference.
* In the archived `accept.jsonl` I paired one-window choices starting above 90,000 tokens with drafted commits by round ID. Of 1,854 rounds, 576 rejected the first draft. Those rounds accounted for **878 of 1,386 unused positions (63%)**, counting `rows - keep`. The old depth-pricing replay had just 0.2–0.3% left. Prioritize a better first proposal or a verified alternate source. Test by confidence, request class and accepted prefix length. Rejected positions share weights with useful rows, so their fraction cannot be converted directly to milliseconds.
* For structured output, try grammar-forced proposals and earlier escaped source windows, retaining target verification, sampling probabilities and exact reply checks. #338 indexes the last 65,536 tokens. The existing “long” case is 110 source lines. Move the only matching source beyond 64K in a 128–400K prompt, include raw and escaped controls, invalidate the cursor on a window swap, and count hits before allocating more memory. A clean win on copy work says little about unconstrained thinking.

### A bandwidth model from the candidate's actual pack

[NVIDIA specifies 273 GB/s per Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html). Both ranks work in parallel and synchronize. Use per-rank bytes divided by per-rank bandwidth and check the slower rank. The 99.3 GiB per rank loaded at startup includes many inactive experts. Dividing the entire pack by peak bandwidth gives the wrong model.

I summed the tensor dimensions and source byte counts from the RC's rank-0 prepared `manifest.json`, key beginning `92f23b83bbcc`, then applied the TP2 splits in `names.zig`, `plan.zig`, `block_attn.zig` and `block_moe.zig`. This covers a long-context backbone verification window with narrow rows, one weight read per distinct matrix, BF16 mHC projection inputs and sharded Engram WKV. Decimal MB per rank are used throughout.

| Matrix group | MB per one pass | How counted |
|---|---:|---|
| Attention Q-A and KV | 229.4 | Replicated |
| Q-B, O-A, O-B | 1,468.0 | Half the heads, output groups or input columns |
| Shared experts | **442.4** | All 40 layers use 5-bit trellises in this pack. The roadmap's 522 MB used a 2.8 bpw fixture |
| Vocabulary head | 248.2 | Half the vocabulary |
| Engram WKV | 314.6 | Two layers, output sharded, 16-bit |
| Router and mHC mixing | 235.9 | 157.3 + 78.6 at two bytes per value |
| Index and compressor projections | 71.3 | Active long-context source and reindex layers |
| **Fixed subtotal** | **3,009.8** | Excludes routed experts |
| Routed experts | **256.6 × U** | Average over packed widths. U is the mean number of distinct active routed experts per layer across all rows in one verification window |

The packed routed matrices for all 384 experts total 50.111 GB per rank for layers 0–19 and 48.413 GB for 20–39. Dividing their sum by 384 gives the unit above. Actual expert widths and layer traffic vary. Decode uses `EXPERT_TOPP=0.85` and a minimum of three out of six routed experts per row. Overlapping picks across the anchor and drafts affect U. The log lacks U.

For a sensitivity check, use `B = 3.010 + 0.2566 U` GB per rank. Divide by bandwidth and add an illustrative 3.3 ms for draft and other work. Hold yield at 2.064. The 220 GB/s column illustrates sensitivity to a lower sustained rate. Actual sustained bandwidth for this kernel mix is unknown.

| Assumed U | Packed GB/rank | Weight time at 273 GB/s | Tokens/s at 273 GB/s | Tokens/s at 220 GB/s |
|---:|---:|---:|---:|---:|
| 10 | 5.58 | 20.4 ms | 87 | 72 |
| 12 | 6.09 | 22.3 ms | 81 | 67 |
| 14 | 6.60 | 24.2 ms | 75 | 62 |
| 16 | 7.11 | 26.1 ms | 70 | 58 |

**Each estimate depends on the expert count and bandwidth assumptions.** The model omits scales, KV and index reads, activation traffic, padding, multiple passes, sync, network waits and arithmetic limits. Cache residency, overlap and nonuniform routing work in the other direction. A scenario below observed performance rules out that combination of assumptions. The RC's one-row calibration alone is 22.925 ms. At U=3–6 for one row this model gives 13.8–16.7 ms of peak weight time. The 6–9 ms difference has to cover everything omitted. Calling that difference recoverable would overstate the opportunity.

Capture a distribution of **distinct experts and packed bytes per layer**, rows, proposal source, accepted length, effective memory reads/writes, useful GPU time, overlap, inter-rank waits and clocks on both ranks. Separate one/two writers from wide copy windows. Compare the result with the time needed for 65 and 70. A 100 MB transfer occupies 0.37 ms at peak. It can be hidden entirely. A slow kernel on the critical path can also cost more.

The highest-value narrow-window sites are the dense attention projections (`block_attn.zig`), routed and shared gate/up/down paths (`block_moe.zig`, `x3ld_epi.cu`) and prefetch competing with index work (`block_index.zig`). Look for redundant weight loads, insufficient parallelism and barriers on **2–4 rows**. On wide copy, profile shared and hot routed experts separately. At 48–64 rows cutting two full shared passes would remove 885 MB/rank or 3.24 ms at peak, about 2% of a 168 ms round if exposed. A blanket two-tile expert kernel already screened flat. The >16-row mHC path may have work left. Check the existing fused `group_rot_in` before claiming 40 removable launches.

## Where prompt time can move

### Coalesce a shared prefix while it is still being computed

W4 sends eight requests with the same new system prompt and distinct short tails. I removed soak cycle 19 for foreign traffic. In **all 46 bursts** six requests started with zero cached rows. The two queued requests got a cache hit and were the second and third to receive a first token. These are Dec 24 B runs with six slots and marks on. W4 was absent from the integrated candidate run.

| Quantity | Measured or derived |
|---|---:|
| Median total prompt rows per burst | 233,328 |
| Median shared cut actually reused | 28,128 |
| Median computed rows with two hits | 177,068 |
| Median if seven hit the same cut | **36,411** |
| Reduction in rows | **79.4% fewer rows, a 4.86 to 1 work ratio** |
| Median time to first reply, then next two inter-arrival gaps | 10.37 s, 2.38 s, 1.94 s |
| Median last first token over cycle medians | 58.04 s |

The row estimate is the per-burst sum of prompt lengths minus seven times that burst's observed cut. The median of each burst's first response plus seven times the median post-queue hit latency is **23.9 s**. Extrapolating the two observed arrival gaps gives **25.5 s**. These are illustrative serial follower scenarios, roughly **2.3–2.4× faster** to the last first token. The ~12 s estimate from scaling total rows alone ignores lower throughput on short tails. Measure both first and last response. Actual batching, eviction and scheduler behavior could change either.

A cheap control is to let one request reach the checkpoint first, then submit the seven remaining requests and count cache hits. In the engine, let the oldest eligible fill publish one shared cut and defer only matching followers. Have both ranks confirm publication and re-run the normal cache lookup before admission. Preserve cache identity, salt, exact token comparison, media boundaries and isolation. Release waits on cancellation, timeout, failed save or no longer useful overlap. Test identical prompts, almost-identical prefixes, unrelated traffic, eviction and different cache salts.

The RC's `sched_host.zig:89–170` plans from entries found by `ss.find`. `target.zig:454–510` and `kv/marks.zig` decide when to save. The generic `core/lane_host_prefix.zig:41–44` wait requires a host cache. Confirm that path is active for the GPU session store before assuming a wait setting will help. The RC has marks off. Globally enabling marks previously improved W4 from 73.4 to 58.4 s but raised ordinary +4K waits 6–11%. Prefer a single cut when sharing is detected. My suggested gate is fewer than 50K W4 rows, at least 2× faster last response, and unchanged unshared W3 latency.

### Long chats with short additions

From `out/t1,t2` after #331, actual additions were about 500 and 3,850 tokens. Fitting a line through just those two medians gives a useful diagnostic.

| Nominal cached chat | First token +500 | First token +4K | Approximate intercept | Marginal new tokens/s |
|---|---:|---:|---:|---:|
| 100K | 509 ms | 2,007 ms | 283 ms | 2,240 |
| 200K | 615 ms | 2,307 ms | 360 ms | 1,981 |
| 400K | 736 ms | 2,967 ms | 406 ms | 1,504 |

The intercept combines multiple costs and nonlinearities. Only stage timings can identify the removable part. Eliminating the entire 400K versus 100K surcharge would save 227 ms at +500 and 959 ms at +4K. In the RC W1/1, just **36 new rows** still took a median 317 ms of server prefill out of 327 ms client time to first token. That is the place to time next.

* Split timing by prompt preparation, admission, RAM lookup or disk restore, rewind, encoder pieces, snapshot, decoder replay, first verification and stream flush. Use 16 / 64 / 128 / 512 / 1,500 / 4,096 new tokens at 100 / 200 / 400K, with separate restore tiers and a fixed earlier conversation. Record actual rows and page reuse.
* Under replay prefill, `block_prefill.zig:345–347` stops inside layer 20 after its site and compressor. `ced.zig:33–39` and `forward_prefill_finish.zig:188–221` run layers 20–39 on **up to 127 tail rows** once at the end, followed by the final token. Layer 20's full candidate selection is a tail cost. The earlier layer 2/8/14 indexers can use streaming selection. Profile exact, page-aware score reuse and joint token/block selection at layer 20 separately from that earlier work. Preserve ordering, ties, counts and the forced last block.
* The packed expert sizes explain why short pieces can be expensive. A uniform independent six-of-384 routing model touches a fraction `1 − (1 − 6/384)^n` of experts in n rows. For 127 rows this is 86.5% or ~41.9 GB of routed decoder weights per rank. For 512 encoder rows it is almost the full 50.1 GB. These scenarios correspond to 153 and 184 ms at peak for one weight pass. Real routing is skewed and kernels can reread weights. Count distinct experts before drawing conclusions.
* **Test batching finished tails.** The engine already has `TF_DSV41_REPLAY_RUNS`, `TF_DSV41_PIECE_RUNS` and `TF_DSV41_TAIL_JOIN` in `draft/lanes.zig`. Verify forwarding, AOT coverage on both ranks and actual activation counters. `target.zig:714–741` needs two eligible tails in the same round. `block_prefill_emit.zig:24–40` requires unsplit KV, text, more than 32 rows per decoder tail or 16 per encoder segment and a combined size within the prefill budget. Avoid making lone writers wait to form batches. Six simultaneous 77-row tails would touch ~204 GB of routed decoder weights separately vs ~48 GB together under the same uniform model. The 156 GB difference is 0.57 s at peak if every byte reaches memory once. W9's six small prompts took 1.89 s to the last first token. The older 7% improvement for piece batching came in a bundled probe. Verify these features independently and then together on W9 and concurrent cached turns.
* W5 is different. Six unrelated ~96K prompts had median first token 125.3 s, median queue 87.2 s, last first token 220.6 s, and no one-second common decode window in any clean soak cycle. About 575K cold rows alone take ~179 s at the soak's isolated 3,206 tokens/s. The RC admits one prompt over 32,768 tokens at a time. Separate admission policy and actual KV pressure from the cost of doing the work. The Dec 22 `kv1aw5` used 8K prompts and 262,144 reserved tokens per request.

### Cold throughput with the same outputs

For the common 2,048-row encoder segment, 6 routed outputs × 5,120 columns × 4 bytes × write and read × 20 layers gives **10.07 GB** of logical FP32 down-projection intermediate traffic per rank. Halving this removes 5.03 GB, equivalent to 18.4 ms at peak on a roughly 704 ms segment. The separate 127-row decoder replay is additional. Counting 40 full layers doubles the estimate in error.

WP-23D FP16 output storage measured 2,913 → 2,970 tokens/s A/B/B/A. BF16 screened at 2,968. FP16 changed **18/23** drafts-on and **15/23** drafts-off comparisons. BF16 changed **19/23** drafts-on. Passing functional examples and one needle does not establish quality equivalence. Older FP8 and tensor-core bundles around 3,177–3,234 illustrate a 9–11% raw gap to the RC, with different arithmetic and other settings.

For an exact version, prototype a smaller column panel or producer/consumer layout that keeps the FP32 intermediate local and combines in the original expert order (`block_prefill_moe.zig`, `gm2pf.zig`, `x3gm3.cu`). Count real writes, cache hits and added launches. Reject unordered atomics or changed reductions. Also check small ragged expert groups. Uniform mean memberships are 2 / 8 / 16 / 32 at 128 / 512 / 1,024 / 2,048 rows. Existing code already specializes some small groups.

The old cold trace spent 3.8/30.0 s at 96K and 15.0/165.1 s at 393K waiting for Engram. Completely hiding those waits would have yielded 14.5% and 10.0% on those runs. The candidate already requests the next segment or piece (`forward_prefill.zig:400–426`, `PREFETCH_AHEAD=1`). Measure residual wait on representative text before reviving WP-13. Even a 10% speedup restricted to cold prompts saves only ~0.64% of the historical prefill time budget.

## Scheduling and storage

**Protect writers while processing prompts.** The #341 A/B/B/A confirms why a bigger fixed piece is a poor general default.

| 512 → 1,024 rows | Reader improvement | Cost to existing writers |
|---|---:|---:|
| W2, 20K prompt beside one writer | 20.18 → 17.38 s | Longest pause 311 → 535 ms |
| W2, beside three writers | 21.06 → 17.73 s | 362 → 574 ms |
| W7, repeated short turns | 1,643 → 1,172 ms | 19.36 → 11.71 tokens/s per writer, share 39.5 → 25.9% |

Keep 512 for a balanced comparison. The 768-row experiment also changed the share and short-piece settings. At 512, carrying time debt alone hurt turn latency with little writer relief. A useful scheduling experiment is to bound time to the next writer token using the measured cost of each piece and final replay. Report writer p95/p99 gaps and reader completion together. Narrower pieces risk repeatedly streaming the same experts.

The split-GPU plan lives at `git show main:plans/sm-partition.md` (local `main` at `621906f`). Stage G0 measured isolated partitions. G1 was staged. I found no G1 result. For 32 SMs decoding and 16 reading, `33.5/35 + 1498/3246 = 1.419` units of unconstrained joint work. The reverse gives 1.556 but the writer retains just 76% even before contention. Both partitions share memory bandwidth. Refresh `main:tools/probes/sm_verdict.py`'s 33.5 ms and 3,246 tokens/s reference values with the exact candidate and add representative small pieces to the sweep.

Proceed to a two-workload prototype only if contention still allows the plan's 1.15× joint work and ≤45 ms/round. Require private scratch, independent ordered RoCE mailboxes and collectives, a graph memory budget on each rank and identical mixed-pair replies. The end-to-end gate is ≥80% writer speed retained, ≤150 ms longest pause, reader first token no more than 10% later, W1/W3 unchanged. The 3–7% illustration above uses `1 / (0.78 + 0.22 / S)`. The historic 22% interference share is a proxy. It does not tell us how much work can run simultaneously.

**Separate queueing from transfer latency.** W8 on the candidate reported 541 ms after eviction and 529 ms on immediate retry. All six rank-0 lines in `20261227-003820-rank0.log.gz` say 95,824 tokens resumed from NVMe. Both arms went to disk. The older matched 383K tier observation was around 140 ms extra for disk and just 6.5% of historical resumes used NVMe.

* In the clean B soak, 9/138 W6 three-turn edits exceeded 1 s, against a 420 ms median with ~408 new rows. In cycle 17, 2.60 s passed between the request line and the NVMe-resume message for a 2.99 s first token. The very next resume message took ~44 ms. Cycle 23 had gaps of 1.76 and 0.99 s. Server queue time was near zero. These logs locate the wait before resume completion. They do not separate a busy background worker, flash latency, peer stalls and restore processing. Repeat on #344 with timestamps for enqueue, start, bytes, sync, rank agreement and publish. Try preemptible background writes (WP-18) only if restore waits behind an active write.
* WP-08 remains unproven. Both the zero and 0.1 GiB probes reported `disk_files=0`. In the latter, both arms resumed 162,304 tokens in 1.81 s. Prove a completed oversized disk entry, no eligible RAM or shorter entry, an actual rejection on the control, bytes read on both ranks and identical output after prefix replay. A true 162K miss would cost roughly 56 s at 2,909 tokens/s before context effects. Measure prevalence before implementing more. The old covered-entry suppression experiment saved writes but took three-turn edits from 0.48 to 12.1 s.
* Count storage written per request only after draining prior writes on **both** ranks. W6 starts with a whole-drive counter and waits for settling at the end. It can charge unrelated and earlier work to the turn. Keep free-space, trim and old-cache retention checks in place.

## Reconcile the open plans with later results

The [roadmap](2026-12-25_unexplored_performance_frontier_roadmap.md), [follow-up](2026-12-25_todo_followup_and_frontier_combined.md), [Carbon review](reviews/2026-12-26_step0_4_audit_carbon.md), [Neon review](reviews/2026-12-26_step0_4_audit_neon.md) and local task list are useful for experiment design. Later `next_sprint` and `unmask` measurements supersede several priorities. Compute image `a4cda96d60d0` and session image `5c28dcaa5a0c` tested different subsets. In particular the former lacked #334. Its ~38 ms W1 readings are not regressions of the eight-PR candidate.

| Area | Current disposition |
|---|---|
| WP-01 head, WP-02 expert tiles, WP-16 cluster reuse, WP-20 wide mHC | Drop head tiling as tested. Four-start C4 copy went 156.6 → 163.7 ms inside noise. Broad MT2 was flat on copy and split greedy vs sampled prose in one leg. Only revisit measured hot experts or a distinct wide bottleneck. Some C6 screens were at four slots |
| WP-03 bucket, WP-04 calibration, WP-12 early draft | Bucket 14 replay gave zero. Per-slot calibration changed 6/23 cases and the six-slot copy → prose test slowed 2.4%. Recalibration alone moved C4 copy +10.4% and greedy prose −5.1%. Full early drafting needs an unknown anchor. First try a trace of ingest-only overlap |
| WP-05 save turn, WP-06 staging, WP-08 partial restore, WP-18 park, WP-21 combined resume | Turn-end save stayed flat even with thinking disabled (1.141 → 1.144 s) and had two differences in the earlier exact check. Staging 928 → 927 ms. Investigate the two restore questions above before combining changes |
| WP-07 / WP-22 index work | Corrected four-stream nominal 365K probe 116.49 → 116.61, flat. Its short SSE runs do not report actual visible keys, verification rows or fallback counts. `R × nvis × 12 > 64 MiB` at R=16 starts above 349,525 keys. Only revisit the blocked path with measured exposure. Page-aware scoring and prompt replay are separate opportunities |
| WP-09 / WP-17 copy and grammar | Do the earlier-source and constrained-proposal tests. The historical ~30 ms GPU grammar mask saving was a synchronization timing artifact. End-to-end results were flat |
| WP-10 graphs, WP-11 prefill, WP-13 Engram, WP-19 refits | Graphs/programs 24/64 → 96/256 improved 0/15 metrics and cost 0.3–0.9 GiB. Larger graph caches need evidence of visible capture stalls. GU2 and the refused GU3 templates concern 4K pieces, while RC uses 2K. Helper threads were flat. Consider integer-only changes or pacing after profiling |
| WP-14 fabric, WP-15 SM split | The G1 contention test is worthwhile. A second rail needs simultaneous traffic. Direct MoE RDMA, huge pages, column halves and PDL have no reproducible general gain on this baseline |
| WP-23 A–F | Keep the ordered router. Draft expert pruning and overlap alone did little. The no-index-prefetch variants slowed W1 from 37.65 to 38.33 / 38.63 ms. Keep the FP16/BF16 intermediate results outside unchanged-output estimates |

The Dec 20–21 archive, [calibration review](2026-12-22_repo_review_and_experiment_plan.md), [gap report](2026-12-22_research_gap_report.md), [dropped ideas](2026-12-22_unvalidated_and_dropped_ideas_index.md) and [unselected patch audit](reviews/2026-12-25_unselected_patches_audit_carbon.md) also argue against repeating the full integration. Earlier short greedy results, kernel times and synthetic bandwidth probes are informative only in their own regimes. Local `0137` changed FP32 operations, `0144` could choose a costly row step, and the INT4 draft head bought about 0.15 ms for 177.5 MiB/rank. Preserve arithmetic and measure output per second together with time per round.

## Order of work and evidence trail

1. **Establish a comparable six-slot reference and resolve repeatability.** Capture W1/W3 at 100, 200 and 400K, true P6, drafts on and off. Classify long-context queue time, shared prefixes, restore tiers and draft behavior with aggregate counters. Keep prompt and draft text logging opt-in.
2. **Run the inexpensive discriminating tests.** Stagger the W4 leader, time cached turns by stage, verify eligibility for batched replay, rerun the W6 outliers and execute the G1 contention sweep. These can eliminate expensive ideas before changing kernels.
3. **Pick one production-weighted change.** If bursts are common, coalesce fills. Otherwise focus on the measured short-append bottleneck or 2–4-row verification and first-draft yield. Promote only with a repeated benefit and no deterioration on the other common workload.
4. **Repeat matched starts.** Use identical calibration contents and request order where compatible, equal warmup, sessions and thermal state, both ranks' memory and storage telemetry and no unrelated traffic. Start with A/B/B/A and repeat across time blocks for marginal effects. Estimate uncertainty over starts or paired blocks. Thousands of tokens in one start share the same conditions.

**Supporting data** — [per-run metrics CSV](2026-12-26_performance_headroom_review.csv.gz) contains 3,614 aggregate medians from 143 source files with 15,983 request rows, including warmups and flagged legs. Blank settings were absent in the artifact. `file_rows` and `foreign_flags` repeat for each metric in the same file. `samples` counts requests or groups as defined by the workload. The CSV uses ab_bench.py and `bench_patches.py:extract_metrics`, plus per-request W1 decode rate, server first-token time and draft statistics. Pooled paired results in this report use underlying samples, so medians of the CSV medians can differ.

* Local `ab-perf-v1.6.1/` holds the four Dec 24 legs. On the head Spark, `runs/` maps to `~/.local/state/dsv41-tensorfold/fix-20261222/runs/`, with `accept.jsonl` alongside that directory. `soak-perf-v1.6.1/` maps to `~/.cache/dsv41-tensorfold/logs/soak-perf-v1.6.1/`. The remaining six directories are under `~/pr-v1.6.1/`. These include 92 timing files with 5,450 rows. Exactness and validation logs were reviewed separately.
* W4 and W6 use 23 clean soak cycles (7,383 rows), excluding cycle 19 with five foreign flags. The coefficient of variation across cycle medians was 0.31% for cold throughput, 0.63% for W1/1 ms/round, 2.01% for single-stream tokens/s, 1.70% for two-stream throughput and 26.6% for W2/1 writer share. The older soak measures repeatability within that setup. It cannot set a universal significance cutoff. The RC C4/C6/JC run's foreign flag covers the preceding needle, which finished before the first benchmark request.
* For code, inspect `git show 6f4230c` and its `zig/patches-upstream/` files. Engine filenames above refer to the assembled candidate's `zig/src/families/deepseek_v41/` unless otherwise specified. The checkout's `main`-only probe files are accessible with `git show main:tools/probes/sm_gates.sh` and `git show main:tools/probes/sm_verdict.py`. The [registry](BENCHMARK_REGISTRY.md) remains unchanged.
