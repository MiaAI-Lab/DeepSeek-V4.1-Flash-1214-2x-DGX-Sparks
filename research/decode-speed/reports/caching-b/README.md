> **Reading fewer weight bytes, report B.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. Written separately from report A, without seeing it.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# Read fewer weights per solo decode round — DeepSeek-V4.1 Flash, TP2 on GB10

**Start with a token-only lookup before the first attention in each network.** On a hit it removes matrix reads, not just load instructions. The larger bet is to share most of the output-head scan, but only a shadow replay can justify building it. I found no evidence for closing the full gap.

**M** = measured (source named; new measurements are CPU only). **C** = computed, including code shapes/counts. **G** = guessed input, timing or design budget. A label covers its clause or table unless superseded. Numbers in names, references and ranks are identifiers.

All savings are **per rank per round**, decimal MB, never summed across Sparks. C times use M **231 GB/s** (supplied synthetic read probe): divide MB by 231. These are bandwidth equivalents, **not measured speedups**. Positive means faster. Order is the order I'd test, not the biggest upper bound.

| Rank / idea | MB avoided → ms, basis | Extra memory/rank | Why exact | Effort G / main risk |
|---|---|---|---|---|
| 1. Cache both entry projections, not attention | C **22.64–34.56 → 0.098–0.150**, M held-out token proxies, one verify + one draft | C 639.37 MB | Same stored bits, all rows hit or stock launch | Medium / wrong row plan or cache misses on bad guesses |
| 2. Stop issuing already-consumed prefetch pieces | C **0 / 5.24 / 55.66 → 0 / 0.023 / 0.241**, G effective LRU space 12 / 8 / 6 MiB | G <32 kB masks | Remove hints only | Small / late may still be a hit; may lose useful warming |
| 3. Pair today's verify head with **next** draft head | C **185.30 → 0.802 gross**; G 90% joint hit → C 130.73 MB, **0.474 ms** after replay, before overhead | G ~3 MB isolated state plus graph variants | Full logits for both; discard wrong speculation | Very high / serial dependency, lost overlap, misses |
| 4. Split only SWA KV output behind Q-B | C **25.40 → 0.110** gross; G 2 µs exposed/site → C 0.048 ms | C 6,144 B staging at R4, reused | Whole output blocks, original reduction | High / extra gathers, less parallelism |
| 5. Give each mixer output one owner | C **26.21 → 0.1135** gross on heavier rank; G 1 µs extra/site → C 0.033 ms | C 768 B extra per live send + receive pair at R4 | Never split a floating-point sum | High / exchange stride and join costs |

M `replay.txt:2`: W1/1 has eight starts but the same three seeded replies. Per start 254 rounds, 495 proposals verified, 319 accepted. M mean server 35.1925 ms, median client 63.0913 tok/s. C 2.949 rows, 2.256 emitted/round, 0.693 discarded rows.

C client-rate scaling to 70 gives a gap of 3.47 ms; server counters give 35.1925 − 1,000 × (573/254) / 70 = 2.97 ms (`replay.txt:6`). Different denominators. I retain the requested **3.6 ms = 831.6 MB** hurdle. M supplied 32 vs 48 SM result (35.0 vs 33.5 ms) suggests bandwidth matters, not that every byte is exposed.

C even the high proxy for #1 plus #4 and #5, excluding the duplicate first mixer, is only **34.56 + 25.40 + 79 × 0.32768 ≈ 86 MB / 0.37 ms** before overhead. Do not add #2 or #3 as expected wins: the former may save nothing and the latter can regress. G supplied budget ~6 GB/rank is ample for the tests, not a substitute for L2.

Paths: model Zig files below `zig/src/families/deepseek_v41/`, CUDA below `zig/kernels/cuda/`. `ROOT` is the top of this research folder; `prior/` means `[unpublished notes]/`. Source snapshot `ce801c33`.

## Weight reads by launch

M `ledger.txt:1` checks both baseline environments and the checkpoint header. C below: **one pass over each large matrix**, per launch at **each** of R=1,2,3,4. T = target, D = DSpark. No row rounding here (`rowtab.zig:5`). This is not a memory-controller trace.

| Matrix launch or site, C MB | T, per layer unless noted | D, per block unless noted | Other rank |
|---|---:|---:|---|
| X: Q-A + KV | 4.096 + 1.6384 | 3.2768 + 1.31072 | identical |
| Q-B; O-A groups; O-B | 13.1072; 10.48576; 13.1072 | 10.48576; 8.388608; 10.48576 | complementary shards |
| Router; mHC per site (twice) | 3.93216; 0.98304 | 1.31072; 0.98304 | identical |
| Gate+up; down (shared part) | 7.3728; 3.6864 | 5.89824; 2.94912 | sharded |
| Gate+up; down per **distinct routed ID** | (3.6864; 1.8432) or (4.42368; 2.21184) | 5.89824; 2.94912 | sharded |
| Index Q; weights; K, long context | 3.93216 × 8; 0.32768 × 8; 0.131072 × 4 | — | identical |
| Compressor; Engram projection | 5.24288 × 7; 157.2864 × 2 | — | replicated; sharded respectively |
| Output head, once per pass | 248.2176 | **same** 248.2176 | sharded by vocabulary |
| Ingest, once per solo draft | — | main_proj 39.3216 + KV 1.31072 × 3 | identical |

C matrix footprints exclude activations, KV scans, fabric, norms, biases and small scales. Add e.g. 37,632 B of scales per active expert, 0.1395 MB/head and 0.1188 MB/non-index dense layer (`ledger.txt:111`). Embedding fetch is 10,240 B per owned row before the all-gather. Library GEMM reloads are unknown.

**Target:** C router selects up to six, prunes at M 0.85 with C minimum three, adds shared once (`block_moe.zig:241`). `deepseek_v41/router_gemv.cu:268` puts shared first. `exl3_block/x3ld_epi.cu:215` uses one row tile through R16; `exl3_block/x3ld_epi.cu:234` exits idle planes **before** loading trellises. Common IDs across rows already share weights. K splits partition bytes, not copies.

C for mean distinct routed count U/layer: **3,009.774 + 256.573 U MB** at header-average widths. Exact routed cost is the sum of 5.5296 or 6.63552 MB per selected (layer, ID); M header counts 3,072 vs 12,288 (`ledger.txt:65`). A skew to wider IDs matters. The illustrative C mean below uses 384 × [1 − (1 − 5/384)ᴿ], not a route trace.

| C rows | C feasible U | G five independent uniform picks/row, distinct within row: C mean U | C target MB under that guess |
|---:|---:|---:|---:|
| 1 | 3–6 | 5.00 | 4,293 |
| 2 | 3–12 | 9.93 | 5,559 |
| 3 | 3–18 | 14.81 | 6,808 |
| 4 | 3–24 | 19.61 | 8,042 |

**Draft:** C **386.433 + 26.542 U_D + 43.254** MB, U_D averaged over three layers, plus Markov. M full FP8 W2 enabled in a prior boot with matching knobs (`prior/micro26/followup/results/receipts/100-base-a/boot.log:79`); C solo width W3 normally emits J=3 steps, not the multi-slot compact two (`dspark_slots_device.zig:69`). Count eligible full passes, not every server path.

`dspark_dev.zig:432` rereads the **same** local W2 each step: C 16.564 MB × J, including scales. W1 is one 512 B row/slot/step requested by 8,080 CTAs; not 4.137 MB compulsory (`deepseek_v41/glue.cu:520`). G U_D=6, W3: C 605.50–638.63 MB if W2 stays hot vs always cold. G T U=10–16 gives C 6.18–7.75 GB/pair (`ledger.txt:113`).

**Repeated within a round:** D `wkv` runs on taps **and** pass inputs (`dspark_emit.zig:143`, `dspark_emit.zig:228`); the two heads use the very same rank-local strips, different inputs/rounding. Both embed from one table. M no overlapping text tensor extents (`ledger.txt:3`); equal layer shapes or expert numbers do not identify the same weights. C CSA reuses KV/selection, not Q/O matrices (`config.zig:75`).

**Requests are not misses:** C at K2=12 each head tile holds 192 B, yet each of 32 lanes requests three words. Counting 32 B sectors per scalar load gives 576 B before merging, or 744.65 MB/head vs 248.22 MB unique (`layouts.txt:2`). The narrow dispatch is `linear`, not `lin2` (`zig/src/cuda/exl3_block_dense.zig:359`).

### What might still be resident

M external GB10: [NVIDIA table 4](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf) **24 MiB** L2; [device query](https://github.com/devteapot/Sparkles/blob/main/docs/hardware_profile.md) **18 MiB maximum** persisting, not reserved or guaranteed here. No access-policy window found in this path. See [CUDA set-aside](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html) and [PTX eviction hints](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-eviction-priority-hints).

`common/cp_async.cuh:72` + `common/cp_async.cuh:82`: L1 no-allocate, L2 evict-first for dense3, x3ld, linear head and narrow gate words (`exl3_block/dense3.cu:73`, `exl3_block/x3ld.cu:24`, `exl3_block/linear.cu:93`, `deepseek_v41/router_narrow.cuh:37`). Inputs/temporary results can get evict-last; mHC fn uses plain no-allocate (`deepseek_v41/mhc_cuda.cu:54`); W2 uses ordinary loads. Hints neither pin nor invalidate.

M same boot `prior/micro26/followup/results/receipts/100-base-a/boot.log:72`: bulk ON through 16 rows; O/F/X/H caps 16/11/16/16 MiB, F2, both masks on. `block_prefetch.zig:184` bursts target O after Q-B; F after attention, X for **next** layer, H before final exchange are paced, as are D sites (`block_prefetch.zig:244`). X moves after Engram projection at L1/L14 (`block_moe.zig:398`). No X at either entry.

C T O/F/X/H = 671.09/452.26/654.31/16.78 MB; D = 50.33/21.63/30.27/16.78 MB. H table built once, issued twice. C **1,913.44 MB of hints**, mostly to bytes also demanded, **not** that much extra DRAM. O covers O-A and part of O-B; F covers gate and shared gate/up, not routed weights; X covers input projections then part of Q, index Q first where present (`block_prefetch.zig:37`).

C 24 MiB is only 109 µs of fresh bytes at the probe rate. T F + following X already span 28.08 MB vs 25.17 MB L2, even ignoring routed traffic in between. Adjacent pieces, first D KV and W2 between steps could survive; a head alone is nearly ten L2s and a full round hundreds. Actual residency/duplicates require counters. No decode profile in `../../data/README.md:10`.

## 1. Two entry lookups keyed by a single token

`block.zig:723` → `block_attn.zig:303` → `block_attn.zig:351`: L0 is SWA, no Engram, compressor or previous post. `dspark_emit.zig:387` → `dspark_emit.zig:238`: D starts from anchor + fixed noise (`dspark_rows.zig:63`), **not** taps until attention. The two projections differ. Neither needs history or position before the KV store and Q rotation.

C cache the post-sum embedding once (four identical streams, `deepseek_v41/glue.cu:25`), and **per site** rank-local pre-RoPE BF16 Q and raw KV plus FP32 pre/post/comb. Per ID: 10,240 + 2 × [2 × (16,384 + 512) + 24 × 4] = 78,016 B. C 8,192 IDs including noise plus a u16 index over 129,280 IDs = 639.366 MB. Full table would exceed budget.

C all-hit saving before lookup reads: T 19.82464, D 16.05632 MB (X + Q-B + first mixer). Charge 44,128 B/row per hit. If any ID misses, run that **whole site** normally. Keep the original position, norm-store, attention, residual, coefficient bank flips and tap behavior. No credit for dropping embedding communication.

M CPU local tokenizer, sorted files first two thirds for dictionary, rest held out: 82,048 note and 166,938 Zig tokens. M all-hit T proxy under old R mix 90.6%/95.8%; D anchor 96.5%/98.5% (`tokens.txt:22`, `tokens.txt:44`). Cross-domain T 51.9–66.3%; C 22.64–26.81 MB/pair. G actual proposals resemble these texts.

**Stress:** replay old (R,keep), inject G uniform rejects. M frozen T hit falls to 43.3%/45.8%; C still 23.92/24.71 MB including D. An online direct map with train-like rejects gives C 26.92/31.39 MB across requests but 17.19/23.25 with cold-file resets (`tokens.txt:26`, `tokens.txt:48`). These are proxies, not user traces.

**Prove/kill:** count all-hit masks on actual windows including wrong guesses. Bake a few IDs with the actual decode kernels; byte-compare every cached tensor against that rank's baseline across positions, row lanes, widths and capture/replay. A dependence on another row or position kills that key. Don't populate from prefill. Time forced hits and misses; weight by observed rates and include amortized table construction.

**Build:** first T-only frozen table, then D. Keep embed collectives unconditional initially (`batch_graph.zig:67`, `dspark_slots_device.zig:774`); the residual then comes free with that baseline work, so the table budget is conservative. Use a common all-hit predicate after IDs land, skip producers before any counter moves, restore the same buffers. Preserve graph joins, no host readback. Key/version by model, plan, dtype and rank; miss on overrides/vision. Never reuse rotated KV or attention output.

## 2. Clip late pieces without advancing the rest

`deepseek_v41/l2pace.cu:49` walks spans in C 32 KiB chunks, two CTAs, due every 218 ns at M configured 150 GB/s. This is **issue** timing, not completion. F2 stripes (`block_prefetch.zig:73`) run through gate/up for C 16 K stripes in sequence, whereas split-K consumers can touch all stripes at once. X streams Q-B by strip, but CTA waves and warp-local K order set deadlines (`exl3_block/dense3.cu:105`).

C F shared pieces due at 26.38–81.97 µs, X non-index Q-B subset 39.46–112.49 µs. G consumer start/span in µs F 45/32 simultaneous, X 50/60 with 48 strips/wave: C 76.06 + 131.23 MB nominally issued >5 µs **after last use**. G later starts F 85 and X 115 erase the opportunity (`pace.txt:4`, `pace.txt:13`).

**Stress:** a late hint can hit the very line just demanded. C direct credit **207.29 × actual refetch fraction** MB, not a prediction. CPU LRU stress with G 256 B atomic granules and only these addresses gets C 151.29 MB at 4 MiB available but **zero** at 12–24 MiB (`pace.txt:33`). Includes indirect displacement; ignores real priority, in-flight merges and other traffic.

**Prove/kill:** sparse timestamp samples of pacer and consumer first/last loads by stripe, both ranks. On a replay compare read bytes at the memory controller and L2 sector misses with just the consistently late pieces suppressed, then uninstrumented latency. Kill on no byte drop or lost overlap. Prior blanket no-index-prefetch slowed W1 (`prior/2026-12-26_performance_headroom_review.md:211`).

**Build:** offline common per-site/row mask intersecting the two ranks' late sets. Predicate only the bulk instruction; preserve k, due times, waits and demand reads. Start F-only, then X; reprofile if #4 changes X. No clock-dependent routing.

## 3. One shared head stream, with a checked prediction of the frontier

Ordinary concatenation is circular: the next D input depends on target **keep length and bonus ID** (`draft/spec.zig:207`, `draft/lanes.zig:476`). Current overlap can ingest all provisional tap rows but cannot know that anchor (`dspark_slots_ingest.zig:30`). Neither vocabulary may lose any scores.

G solo chain R≤4, W3. First compute T logits on 128 of 505 whole 128-column panels/rank: 96 static + up to 29 recent other panels + all three proposal panels, fill vacancies deterministically. Gather a **provisional** rank-consistent draw using original IDs, positions and seed. It cannot commit, stream, stop or update policy.

Stage D on that provisional path in scratch. Stack T+D rotated inputs for remaining panels, D alone for the pilot panels. C ≤7 rows fit the same 16-row MMA (`exl3_block/linear.cu:159`). Keep original K ranges, warp sums, FWHT and indices. Store T with BF16 kit rounding and D as FP32 (`block_moe.zig:440`, `dspark_emit.zig:445`, `exl3_block/linear.cu:39`).

Run the **unchanged full** target sampler once for real. Only an exact match of path, bonus, slot generation and params may publish D. Else discard its ring writes and redo D from the clean ingest. Defer Markov until confirmed. No provisional data may enter target KV, RNG state, taps, grammar or logs. Use stock path for trees, masks, stops or unsupported samplers.

C pilot P = 128 × 128 × 5,120 × 6/8 = 62.915 MB. Saving S = 248.218 − P = 185.303 MB, because D rereads P. G U_D=6, reuse ingest, one Markov: C net MB = S − (1−h) × 545.69. G price a miss at M short-prompt W3 3.279 ms (`replay.txt:24`): C net ms = 0.802 − (1−h) × 3.279 − overhead. Break-even h **75.54%**, or **83.16%** with G 0.25 ms extra (`tokens.txt:10`).

**Stress:** M proxy bonus coverage 85.0% notes/92.8% Zig, **not** joint hits. M benchmark request temperature 1.0, top-k 20 (`prior/micro26/followup/ab_bench.py:78`). G replace five candidates, shared Gumbels, no other filters. C survival given that the winner is present = old top-k mass / (old + newly admitted mass); raise to keep length under G independent races. M CPU Monte Carlo checks this conditional calculation (`tokens.txt:15`).

C equal through steep Zipf weights give −0.717 to +0.275 ms notes, −0.557 to +0.525 Zig **before** overhead (`tokens.txt:38`, `tokens.txt:60`). Real filters and correlated errors could overturn either.

**Prove/kill before graph work:** mask already-produced full logits in a shadow buffer and replay real selection (`sampling_pipe.zig:97`), including ties, top-p and both ranks. Count joint path+bonus agreement h, not top-k recall. Kill below measured cost threshold or if delaying target completion worsens streaming latency unacceptably.

**Build:** isolated panel-indexed `linear` with per-row store mode and immutable T logits; byte-compare against both standalone heads. Split the device start which now waits for real picks (`dspark_slots_device.zig:155`); move ingest after taps, shadow one D ring (C 3 × 256 × 584 B, `dspark_layout.zig:11`), pause `dspark_slots_device.zig:729` before the head, retarget H hints, compare plans across ranks before commit or rollback. Force misses and wraparound in testing.

## 4. Shard only KV whose gather can run under Q-B

Keep Q-A replicated. Unlike a blocking joint Q-A/KV split (`prior/tp2/2026-12-20_tp2_adjudication.md:54`), on non-index layers KV goes to a side branch (`block_attn.zig:319`), Q-B needs only Q-A, and both join at `block_attn.zig:359`. M branches enabled. Exclude L0 and C eight indexers.

C each rank produces two of four complete KV strips, gathers BF16 **after** output transform, then runs the original full norm/store. C 31 × 0.8192 = 25.395 MB less; 512 B/row/rank wire. Q-B is 56.74 µs of streaming equivalent, **not** guaranteed slack. Any exposed cost >3.546 µs/site loses.

Trap: changing the fused group from C 14 to 12 strips automatically changes (SK,WK) from (2,8) to (4,8) **also for Q-A** (`block.zig:512`). M CPU generated pre-Hadamard FP32 partials: replanning changed 3,891/5,120, fixed split zero; misreading rank-major as row-major changed 3,069/5,120 BF16 words (`layouts.txt:14`). Not a GPU parity test.

**Prove/kill:** inject a dummy gather plus unpack in the existing fork and measure exposed join cost and Q-B slowdown. Then time one real smaller X; fewer CTAs can erase the byte gain.

**Build:** hold original segment plans/offsets, prune only whole KV strips from demand **and X hints**, all-gather in branch (`run.zig:249`), transpose rank/row before normalization. Serialize all RoCE epochs; no other collective before join. Compare Q-A and ring bytes.

## 5. Split mHC by output dependency, not input stream

M `ledger.txt:2`: projection-defer minimum six excludes these rows. Use normal narrow boundary + deferred coefficients (`block_moe.zig:103`, `block_moe.zig:126`). The current collapse needs **previous** coefficients; the next ones need only arrive with the following attention/MoE partial. Not the older stream-halves proposal (`prior/tp2/2026-12-20_tp2_adjudication.md:48`).

C one rank owns eight pre/post dots, the other all sixteen coupled Sinkhorn dots. Both compute norm sums. Preserve each 128-term FMA chain, 160-entry ordered sum and coefficient operations (`deepseek_v41/mhc_cuda.cu:153`, `deepseek_v41/mhc_tail.cuh:28`, `deepseek_v41/mhc_cuda.cu:172`). Send final FP32 bits, not partial sums.

M CPU six real fn slices × generated BF16 inputs: 0/1,440 projection bit differences by output; negative control regrouping by stream changed 1,199. C slower side skips 80 × 8 × 20,480 × 2 B; average 39.32 MB is **not** the critical path. R4 messages grow 40,960 → 41,216 B with padded trailers (`layouts.txt:6`).

**Prove/kill:** first measure the earlier deferred join + empty trailer; kill at C ≥1.419 µs extra/site. Compare all coefficients after transport, not just the dot products.

**Build:** skip non-owned fn loads (`deepseek_v41/mhc_cuda.cu:385`), extend contiguous send/receive slabs, write trailers directly, join before the existing gather (`forward_glue.zig:153`), adjust rank stride and coefficient views including `block_moe.zig:160` and final. Check slot limit (`zig/src/fabric/tp/roce.zig:403`). Test one site then the full chain, including taps and Engram transitions.

## Evidence to collect first, and reproduction

* M `../../data/README.md:8`: old log, no chosen IDs, routes, logits or sampling details. C 1,854 long solo drafted rounds, 1,386/5,455 rows unused, 878 on first miss. R≤4 clairvoyant shrink-to-keep repriced at M 220-token sampled calibration saves C 2.50–2.52 ms, **not** achievable or a long-context bound (`replay.txt:15`, `replay.txt:26`).
* C the gap is 3.24 fewer unique target experts/layer or **4.68 unique IDs per discarded row** at every layer. M four real gates, G correlated random BF16 inputs, zero bias: third-row marginal U drops from 5.53 to 1.65 as correlation rises from 0 to 0.9 (`routes.txt:5`). No estimate based on six independent experts per extra row is reliable.
* Cheapest next run: append picks **after pruning** to a device ring in the router tail (`deepseek_v41/router_gemv.cu:310`), C 2,240 B/window for 40 × 4 × 7 u16 incl sentinel values, plus D picks. Drain after run. Join by slot/generation/round to `draft/acclog.zig:38` and `draft/acclog.zig:54`; compute prefix unions weighted by actual widths, cross-round reuse distances, D pass counts and all-hit flags. Keep IDs local. Shadow #3 on logits already resident; collect #2 counters separately.
* Before credit: both ranks must agree on the shared plan, token-ID map, hit decision and fallback before branching. Compare each rank's logits, choices, committed KV/carry, next drafts and emitted token bytes with its own stock reference on identical seeds, greedy/sampled, forced hits/misses, replay and fresh requests. Any difference kills the variant. Alternate warmed stock/test starts without profiling; report paired round time, yield, client throughput and worst free memory on **both** ranks.
* CPU rerun from repo root: `python3 -B ledger.py "ROOT"`, `python3 -B replay.py "ROOT"`, `python3 -B pace.py`. Likewise `layouts.py "ROOT"`, `routes.py "ROOT"` and `tokens.py "ROOT" TEXTS`. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`. Matching stdout is in `out/*.txt`.

## Rejected or parked

* Cache whole expert outputs or pin hot experts between rounds: different hidden states, GB-scale gaps; even a perfect C 18 MiB saved once is only 0.082 ms.
* Repack head lanes: M 5,592,320 identical trellis windows with planted error caught; C 992.87 MB fewer **sector requests** across both heads, but adjacent loads may merge/hit. Credit zero DRAM until measured (`layouts.txt:1`).
* Merge ingest/pass KV: C only 3.93 MB repeated, risks losing side-stream overlap. Half main_proj is C 0.085 ms gross but needs both halves before RMS (`dspark_emit.zig:128`).
* Extra W2 persistence: C W3 repeat ceiling 33.13 MB if both rereads miss; it already fits, and reserving space displaces other traffic.
* Plain split router + independent shared expert: already proposed (`prior/tp2/2026-12-20_tp2_work_dist_staggered.md:61`); no fresh timing evidence.
* Defer suffix experts on low confidence and redo false alarms: M q<0.25 caught 25/30, C −0.029 ms under G three marginal IDs. Wider cuts worse (`replay.txt:40`).
* Withdraw only expensive last guesses: G five-ID tail one quarter of the time, C +0.047 ms with perfect classification, −0.011 at G 75% recall/10% false alarms (`replay.txt:83`).
* Substitute near-tied already-paid IDs in the final D layer only: C ≤0.029 ms on tested proxies; one lost acceptance/start costs C 0.061 ms (`routes.txt:24`).
* Recycle stale verification draws as guesses: M 657 mismatches leave only one prediction; C need 0.780 matches even if free. No actual bonus-conditioned IDs (`replay.txt:88`).
* Whole-reply reuse: M only three distinct hashes across starts; a cold process cannot exploit that, and equal prompts do not establish equal decode state.
* Changing target pruning, rounding or reduction order is out: output parity is mandatory, not average quality.
