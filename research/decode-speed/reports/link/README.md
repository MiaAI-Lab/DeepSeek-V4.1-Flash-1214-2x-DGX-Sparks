> **Can the two Sparks split the work better over the link?** Written by an AI agent on 27 December 2026 and published with only paths and names changed. Final version. Nothing in it was run on the Sparks.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# Can the two Sparks split the work better over the link?

1. **Yes, but it is not the way to 70 tokens/s.** The two Sparks already read different bytes for 90% of a round. For one writer at 96K the rest is worth about 0.5 ms of 35.2: 63.9 -> 64.9 tokens/s (computed; 64.7 to 65.3), same tokens.
2. Even a perfect split over a link that costs nothing would end near 68.4 tokens/s (68 to 70). The rest has to come from reading fewer bytes.
3. Long contexts gain more: let each Spark search half of the old context. 0.7 ms a round at 196K, 2.0 ms at 393K, for four small exchanges. A better search kernel would give about as much without the link: try that first.
4. Prompts gain most: 8 to 12% less time, by giving each Spark half of the rows of the work both do now. Two other teams measured 8 to 14%.
5. The price of latency: the link is ten times slower than memory, so it should carry small results, never weights. One exchange costs about 12 us, as much as reading 2.8 MB. The splits I recommend still pay at 30 us; the two big ones left, the query projection (`wq_a`) and the expert router, lose at 20.

**M** = measured (where), **C** = computed, **G** = guessed. Bytes are per rank. Code paths without a folder are in `zig/src/families/deepseek_v41/`; measurements are in `../../data/`; dated notes are working notes that are not included; other projects are named as owner/repository. The scripts and their output are beside this file.

## 1. The round as it is

One writer, 96K cached, 3 rows (M: 2.95), 2.25 tokens. A rank reads 6.61 GB (C): 28 ms at 236 GB/s, the rate of the expert launches (C from M, `../rows-a/README.md:40`; the brief's 170 does not show there).

| Launches of one layer, in order | MB a rank | Same on both? | What overlaps |
|---|---|---|---|
| mHC mixing | 0.98 | **yes** | prefetch X, 16 MiB: `wq_a`, `wkv`, then `wq_b`, since the last exchange |
| `wq_a`, `wkv` | 4.10 + 1.64 | **yes** | mostly prefetched |
| `wq_b`; on 8 layers the search beside it | 13.11; keys 49 in all | no; search **yes** | the search has a stream of its own (`block_attn.zig:328`) but outlasts `wq_b` |
| attention, `wo_a`, `wo_b` | 1.0 of KV rows, 10.49, 13.11 | KV rows **yes** | prefetch O, 16 MiB |
| **exchange 1**, 10,240 B a row (`block.zig:737`) | | | prefetch F, 11 MiB: router, shared expert |
| mHC mixing | 0.98 | **yes** | |
| router | 3.93 | **yes** | mostly prefetched |
| shared expert, about 11.3 routed ones | 11.06 + 75 | no | |
| **exchange 2**, 10,240 B a row (`block.zig:747`) | | | prefetch X |

Elsewhere: Engram 315 MB and 4 exchanges, head 248, compressor 37 and search projections 35 (**both**), draft pass 620 (67 on **both**) and 9 exchanges. In all 690 MB are read twice (C). 94 exchanges a round move 2.7 MB each
way, 0.3% of what the link could carry (C). Both ranks are equally busy, 38.89 and 38.87 ms (M, `jayleaton/deepseek-v41-tensorfold-spark`, G9): each waits only for the other's bytes, about 1.1 ms a round (C).

## 2. The most a better split can give

| One writer, 96K (C, `candidates.txt`) | ms a round | tokens/s |
|---|---|---|
| nothing done twice, exchanges as today | -1.4 (-1.5 to -1.2) | 66.6 |
| the work of today, exchanges free | -0.9 (-1.1 to -0.7) | 65.6 |
| **both: the upper bound** | **-2.3 (-2.6 to -2.2) -> 32.9 ms** | **68.4 (68.1 to 69.1)** |

By hand: half of 690 MB is 1.5 ms, half of the search's own time 0.3, 94 exchanges 1.1, less what prefetch and exchange already hide in each other. The search is the least certain input (5.2): from its low to its high end the bound moves from
67.7 to 69.9.

**The model** (`link_model.py`) walks the launches: bytes at the bus rate, fixed times, prefetch, exchanges. Against `fixed-p6.json` it is off by +0.40, -0.49, +0.59 and -0.48 ms at 1 to 4 rows; two starts of that table differ by
up to 0.54 ms themselves (M). It puts W1/1 at 34.5 to 35.1 ms (M: 35.19). Ranges below are four readings that fit equally well, because nobody has a decode profile.

## 3. What an exchange costs

10.7 to 12.7 us on the critical path (M, `jayleaton/deepseek-v41-tensorfold-spark`, G14a: traces on both ranks, 10 KB); about 20 with jitter (C). `docs/roce-gather.md:18` (10.4 and 11.6) is close, but timed `roce_gather.cu`; DSV4.1 launches `tp_roce`
(`zig/src/fabric/tp/mailbox_ce.cuh:357`). Size hardly matters: 83 transfers take 0.62 ms at 1 row and 0.68 at 6 (M, G9). Sources: `exchange.md`. So a matrix both ranks read is worth halving behind an exchange of its own only
above 5.7 MB a layer. `wq_a` + `wkv` have 5.74, the router 3.93.

## 4. Ranked: one writer, 96K (all C; nothing here needs more memory; effort S small, M medium)

| # | Layout | MB less | Exchanges | ms a round at 12 us | tokens/s | Break-even, us | Same output | Effort | Main risk |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Search keys by position, 4 layers | 16 | +4, beside `wq_b` | -0.20 (-0.07 to -0.43) | 64.3 | 63 (38 to 120) | yes | M | a better search kernel makes it smaller (5.2) |
| 2 | `wkv` by halves on 32 layers (0750 `wkv`) | 26 | +32, beside `wq_b` | -0.15 (-0.17 to -0.11) | 64.2 | 23 to 55 | yes | built | the exchange does not hide |
| 3 | mHC by output (0750 `mhc`) | 26 | 0 | -0.12 (-0.13 to -0.11) | 64.1 | none added | yes | built | rank 0 keeps 16 of 24 outputs |
| 4 | Drafter's `main_proj` by halves | 20 | +1 | -0.07 (-0.07 to -0.06) | 64.0 | 71 to 86 | yes | M | races the window's exchanges (5.3) |
| | **1 to 4 together** | 88 | +37 | **-0.54 (-0.77 to -0.44)** | **64.9** | 33 to 59 | yes | | |
| 5 | Engram's 4 exchanges under layer 0 | 0 | 4 hidden | -0.05 | 64.0 | - | yes | M | needs a second mailbox |
| 6 | `wq_a` by halves (0750 `all` adds it) | 82 | +40 | -0.01 (-0.38 to +0.23) | 63.9 | 6 to 36 | yes | built | a coin flip |
| 7 | Router 192 + 192, behind the shared expert | 79 | +40 | +0.07 (-0.13 to +0.07) | 63.8 | 0 to 47 | yes | M | +0.47 if it does not hide |
| 8 | Search query `ix_wq_b` by halves | 16 | +8 | +0.12 (-0.08 to +0.12) | 63.7 | 0 to 64 | yes | S | it makes the longer side longer |

| ms a round if an exchange, old or new, costs | 8 us | 12 us | 20 us | 30 us |
|---|---|---|---|---|
| 1 to 4 together | -0.57 | -0.54 | -0.46 | -0.33 |
| 0750 `all`: 2, 3 and 6 | -0.40 | -0.28 | +0.09 | +0.59 |
| Router, hidden / exposed | +0.07 / +0.31 | +0.07 / +0.47 | +0.22 / +0.79 | +0.65 / +1.19 |

## 5. The best three, largest gain first

Order of work: 5.3 is built, so test it first; then the one-Spark timing of 5.2, which takes minutes; then port 5.1.

### 5.1 Prompts: each Spark takes half of the rows

- **Today.** 19.2 of 68.8 s of GPU time do the same work on both ranks (M, `../../data/profile-188a-pm.json`): search 7.4, mHC 7.0, router 3.1, `wq_a` + `wkv` 1.0, norms and Engram fusion 0.7 s.
- **Change.** Rows are independent. After an exchange each rank adds up only its own rows, mixes them and sends the finished input on. The all-gather of all rows (`block_prefill.zig:351`, `:357`) becomes two of half the size: equal
  bytes. The router (`block_prefill_moe.zig:73`) and the search (`block_prefill_select.zig:190`) run on own rows and gather their short lists.
- **Arithmetic** (`prompt.txt`). Half of mHC, router and search is 8.75 s; the added exchanges cost 0.5 s (0.2 to 1.2). **-11.9% time (-12.4 to -11.0), +13.6% rows/s**; -8.6% if the faster search under test (`STREAM_SEARCH=1`) comes first.
  `wq_a` + `wkv` stay whole: 0.5 s saved, 1.0 s of gathering.
- **Others measured it.** PLI Labs, same engine commit as ours: patch `0220` (mHC by rows in one fused kernel, own-row projections) took a 97K prompt from 34.0 to 31.3 s, -8.1%, same replies
  (`ProprietaryLegal/MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2/RESULTS-2026-12-24.md:32`). PlusTen, all repeated work, another engine: -12.3%, and -14.1% at 131K (`PlusTen-AI/Deepseek-V4.1-1214-TP2/CHANGELOG.md:42`).
- **The reviewer** lists search and router by row; I agree. It drops mHC because the exchange costs more than it saves. That holds for one more full exchange, not for this swap, and mHC is the largest part that `STREAM_SEARCH` leaves.
- **Same bits**, one trap: the BF16 projection for the search's head weights rounds differently on fewer rows (christopherowen, `experiments/2026-09-29-indexer-split`). Run it on all rows.
- **Cheapest test.** Port `0220`: 54 of the 60 hunks for files we have fit as they are (checked); 18 more belong to a series we lack. One cold 96K prompt, three runs an arm. Expected -4.5% from the split, -6% with the fused kernel.
  **Kill** under -3%. Then router (-2.2%) and search (-5.2%). Gate: KV pages and the next 256 tokens equal.

### 5.2 Long contexts: each Spark searches half of the keys

- **Today.** Layers 2, 8, 14 and 20 score every old key for every row (`block_index.zig:125`) and keep the best 512 (`block_index.zig:211`). Both ranks hold all keys (`KV_SPLIT=0`) and both do all of it.
- **What it costs.** 3,273 one-writer windows of our own log (M, `search_live.txt`): with the rows held equal, a window grows by 0.6 ms from 2K to 100K tokens and by 3.0 (1 row) to 3.4 ms (4 rows) from 100K to 390K. That is
  2.4 to 4.3 ns a key, against 0.6 for reading its bytes. The cause is the search: in christopherowen's traces of this model a step grows by 2.4 to 3.1 ms from 4K to 1M, and its search kernels by 3.1 (M,
  `christopherowen/spark-ds41f/experiments/2026-11-17-indexer-decode-share`).
- **Change.** Each rank scores one half of a row's keys, keeps its best 512 and sends score and position, 8 bytes each, on the stream the search already has (the early KV exchange, `block_attn.zig:344`, does the same). One more
  selection over the 1,024 gives the list; layer 20 does it for its 2,048 best blocks too.
- **Same bits.** A score depends on one row and one key, and the best 512 of all are among both halves' best. Ties go to the first in scan order (`topk_b.cu:112`); rank order keeps that, so attention adds the same rows in the same order.
  fly9i ships this split for this model from 65,536 keys on and can check every call against the whole search (`fly9i/spark-engine/docs/ds41.md:178`). For ours it was proposed (`2026-12-25_todo_followup_and_frontier_combined.md:87`), never run.
- **Arithmetic.** With half of the keys a rank searches like a context half as long; four exchanges with packing cost 0.08 ms. 96K: **-0.2** (-0.07 to -0.43). 196K: -0.7 to -1.0. 393K: **-2.0 ms, 5.5%**; the served rounds say the same, 36.6 ms at
  393K and 34.5 at 196K (M, `2026-12-22_repo_review_and_experiment_plan.md:392`). 1M: about -5, extrapolated.
- **The rival without the link.** christopherowen's search costs 0.41 ms per 100K tokens (M, same place), ours 0.6 to 1.1. A kernel as good would save 0.2 to 0.6 ms at 96K and 2.1 to 2.6 at 393K (C), with no exchange; the split would then still
  take 0.7 at 393K. I suspect our top 512: it runs on at most 8 blocks a row, on one past 184,320 keys. fly9i's runs on many, a row of 1M in 59 us instead of 870 (M, same page). Sharing keys among rows, which our notes dropped, would give little:
  1 row costs nearly as much as 4.
- **Traps.** Cut each row's own keys, not the graph's bucket, which ends up to 25% past the last key (`graphs.zig:33`). Do not give each rank half of the writers instead: rows run side by side, so half of them take nearly as long as all (C).
- **Cheapest test.** One Spark, no server, minutes: time `_scores_b` and the top 512 apart, for 1 and 3 rows at 48K, 96K, 196K and 393K keys. Three times the first plus the second is the search at 96K (expected 0.6 to 1.0 ms), three times the third
  plus the fourth at 393K (about 4 ms). **Kill** the split if the latter is under 1.5 ms. After building: W1/1 at 393K, two starts an arm, expected -2.0 ms, pass at -1.0; tokens and round counts equal.

### 5.3 One writer: `mhc` + `wkv` of 0750, then the drafter's `main_proj`

- **How.** `mhc`: each rank adds up its own outputs, 64 bytes a row ride on the next exchange. `wkv`: two of its four blocks of 128 columns a rank, gathered while `wq_b` runs, on the fork those layers already have (`block_attn.zig:320`).
- **Arithmetic.** On the slower rank 26 + 26 MB, 0.22 ms at 236 GB/s, 0.26 at 200, plus shorter launches; the 32 exchanges hide beside `wq_b` (55 us each). **-0.27 ms (-0.30 to -0.22), 64.4 tokens/s.**
- **0750 cannot do this yet.** Its words are `probe`, `mhc`, `wkv` and `all`, and `all` brings `wq_a` with 40 exposed exchanges. **Ask the builder for a word that means `mhc` + `wkv`.**
- **Limit.** From 6 rows on (`MHC_PROJ_MIN_ROWS=6` in the baseline) 0750 leaves mHC whole, so four to six writers gain about 0.15 ms.
- **`main_proj`** (`dspark_emit.zig:91`), 39 MB in one launch: 20 of its 40 blocks a rank, 5 KB a row gathered before `main_norm` (`dspark_emit.zig:128`). fly9i does it by default (`fly9i/spark-engine/docs/ds41.md:176`). Trap: our ingest runs beside the window's
  last layer (`DRAFT_OVERLAP=1`, `dspark_slots_ingest.zig:18`), and a second stream of exchanges could cross that layer's on one rank. So gather behind the window. 0753 folds the same matrix away for as many bytes, but its guesses may change: take one.
- **Cheapest test.** W1/1 varies by 0.072 ms between starts (M, 8 starts): two starts an arm show 0.14 ms, four 0.10. First `probe`, two starts: 40 exchanges cost 0.17 ms if they hide, 0.48 if not (C). **Above 0.35 drop `wq_a`**, that is all it
  can save. Then `mhc` + `wkv`, two starts, expected -0.27. **Kill** above -0.14. Tokens and round counts equal.

## 6. Several writers, long contexts, prompts

| | Round today, ms | Weights (5.3) | Search (5.2) | Both |
|---|---|---|---|---|
| 1 writer, 96K | 35.2 (M) | -0.34 | -0.20 (-0.07 to -0.43) | -1.5% |
| 2 writers, 96K each | 45.9 (M) | -0.23 to -0.34 | -0.20 (-0.15 to -0.55) | -1.1% |
| 4 writers, 96K each | 62.7 (M) | -0.23 | -0.29 (-0.22 to -0.71) | -0.8% |
| 6 writers | 88.9 (M, short prompts) | -0.24 | -0.44 at 96K each | -0.8% |
| 1 writer, 196K / 393K | 36.2 / 38.1 (C) | -0.34 | -0.7 / -2.0 | -2.9 / -6.2% |
| Prompts | 2,788 rows/s (M) | | | -11.9% time; -8.6% with `STREAM_SEARCH=1` |

All gains C. High ends for 2 and 4 writers: half of all that context adds to a round over the start's cost table (`context.txt`). Writing is bound by reading weights, so cut it by **columns**: each rank reads less. Prompts are bound by computing,
so cut them by **rows**: each rank computes less.

## 7. Rejected, same output

- **Layers in a pipeline**: a stage reads whole matrices, 58 ms a round for one writer (C). Two groups in turn: 57 against 42 ms at 2 writers, 80 against 62 at 4 (C). christopherowen measured 56.7 against 25.1 ms on four Sparks.
- **Attention on one Spark, experts on the other**: the experts alone are 197 GB (C), a Spark has 128; and one waits while the other works. **Prompts on one, writing on the other**: each would need the whole model.
- **Drafter on one, verification on the other**: verification needs both. The draft pass on one Spark takes about 5.5 ms instead of 3.3 (C) while the other waits.
- **Drafting the next round meanwhile**: the drafter starts from hidden states that this round's verification produces (`dspark_emit.zig:120`).
- **Fewer exchanges in the drafter** (its guesses may change, so late sums are allowed): at most 3 of 9, 0.04 ms; one accepted guess in a hundred lost costs 0.2 ms (C).
- **Uneven splits**: both ranks are equally busy (M).
- **mHC cut 12 to 12**: 0.06 ms more than 16 to 8, but the 16 mixing sums are finished together, so it needs a launch more at every site.
- **Attention computed twice to save an exchange**: 37 MB more a layer, 156 us for 12 (C). **Embedding table on both**: 0.66 GB for 0.02 ms (C).
- **Each layer's result in two halves**: run on 23 December (`0160`), no difference. The wait is for the other rank, not for bytes.
- **Bulk transfers**: 1 MB takes 41 us on the wire and 8.5 us of the receiver's bus, against 4.2 us to read its own copy (C). So send only what the other would have to compute; weights, KV rows and Engram rows are not that.
- **Second cable or port**: one cable already fills both PCIe Gen5 x4 links of the network chip, 196 Gb/s with both devices, 109 with one (M, `2026-12-22_repo_review_and_experiment_plan.md:422`;
  [NVIDIA](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html)).
- **A faster bulk path for prompts**: exchanges are 7% of the time at 16.2 of 24.5 GB/s, so at most -2.4% (C).

## 8. Would change the output

- **Whole experts, each on one Spark**: sums in another order, and slower: the busier rank reads 0.5 to 1.1 GB more, +2.0 to +4.5 ms; placed perfectly still +0.5 (C).
- **Compressor by halves** (18 MB, -0.06 to -0.09 ms): its cuBLASLt product is not provably equal on half of the columns. The builder keeps it whole; I agree.
- **mHC by stream**: 83% of the sums differ (M, `CACHING.md`).
- **Attention and experts of a layer side by side, or an exchange that arrives a layer late**: about -0.5 ms (C: 40 exchanges), but another model.

## 9. Where I differ from earlier reports

- **0750** (`CACHING.md` 3.1, 0.39 ms): the right idea, but `wq_a` is a coin flip, not the main part, and mHC saves a third on the slower rank, not half. I get -0.28 (-0.71 to +0.04) for `all`, -0.27 for `mhc` + `wkv`.
- **Router split, 0.22 ms** (`CACHING.md`): charges no exchange. **603 MB read alike** (same): leaves out search keys and KV rows, 86 MB.
- **Reviewer, split decode search "under 0.09 ms"**: counts bytes only. Measured windows say 0.2 at 96K and 2.0 at 393K.
- `roce_guard.zig:12` ("400 Gbps") and an earlier TP2 report (50 GB/s) are twice too high. that report's case against `wq_a` assumed 20 to 30 us.

## 10. Not known

Which half of the search is slow, scores or top 512 (5.2 settles it), and how much of an exchange the prefetch hides (`probe` settles it). Other texts give other row counts; savings a round stay about the same.
