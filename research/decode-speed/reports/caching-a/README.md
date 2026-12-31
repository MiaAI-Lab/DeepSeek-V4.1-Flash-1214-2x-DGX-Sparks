> **Reading fewer weight bytes, report A.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. Two of its inputs were corrected later: the gain of a smaller drafter word list (see claims-review) and the value of splitting wq_a (see link).
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# Reading fewer weight bytes a round: what is left to reuse

Base `ce801c33`, one stream, 96K of context, two ranks. Wanted: 3.6 ms less of a 35.2 ms round (63.1 -> 70 tokens/s).

Every number carries its basis: **M** measured (where), **P** published measurement on GB10 by others, **C** computed,
**R** computed by my L2 and bus model (`l2_replay.py`, not a measurement), **G** guessed. Bytes are a rank a round. Bytes become ms at
231 GB/s (the brief); X8's own result, 0.87 ms for 157 MB (M, `../compression/measure.txt`), would make them 1.3 times larger.

**Answer.** L2 cannot carry weights from round to round: 24 MB of 5.8 GB is 0.10 ms at best (C). What is left are reads that need not
happen: both ranks read the same 603 MB (C), and about 527 MB of experts are read for rows that are thrown away (C). Five new ideas
come to 0.7 to 1.6 ms, middle 1.0 (sum of the rows below; C, R, G). With what you already have (word list up to 1.07, X8 0.87, 12 bits 0.26)
and the known router split (0.22) that is about 3.4 ms, a little less where they overlap: close to the goal, not past it.
Measure row 6 first: it moves no bytes, but it can be worth more than any other row, or cost.

## 1. Ranked table

| # | Idea | Bytes | ms (basis) | Memory | Why exact | Effort | Main risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Split what both ranks compute alike before the attention: `wkv`, mHC by output on exchanges that exist, `wq_a` and the compressor behind one small new exchange | -172 MB (C) | 0.39 middle, 0.27 worst of 24 settings (R), half of it without a new exchange (R); 0.75 if the exchange hid fully (C) | none | every output column is its own chain of additions; the gather moves finished bits | M: emitter, one kernel argument, exchange tail | the `wq_a` half is gone if an exchange costs 20 to 30 us (R) |
| 2 | Drop the rows behind a draft that is already lost, in mid-window | about -80 MB (G) of 527 (C) | 0.3, range 0.15 to 0.45 (G); bound 1.1 at layer 20 (C) | 168 MB (C) | a dropped row is never committed; a wrong drop only shortens the round | M: probe kernel, a flag in the router, a cap in the accept | nobody has shown that this model gives a lost draft away by layer 24 |
| 3 | Layer 0 and the drafter's block 0 start cold: prefetch them in the idle gap, or keep their projections by token id | 0, or -36 MB (C) | 0.08 (R), or 0.13 to 0.18 (hit rates M, time C and R) | 0, or 139 MB (C) | the input is the token alone; stored bits are the computed bits | S, or M | small gain; the table needs a second graph a shape |
| 4 | One matrix instead of `main_proj`, `main_norm` and three drafter `wkv` | -19.6 MB in FP8, -31.5 in 4 bits (C) | 0.085, or 0.136 (C) | -20 MB or -31 MB (C) | only the drafter's ring rows change, so only its guesses | S for FP8 | acceptance must hold |
| 5 | Keep the selected KV rows in L2 for the 4 to 6 layers that read the same ones | -26.5 MB (C) | 0.115 (C); 0.10 at the survival others saw (P) | 0.9 MB of L2 (C) | loads only | S: two small launches a group | stale `evict_last` lines push out the prefetch (P) |
| 6 | Today's prefetch: pace the O window (200 GB/s), cut X from 16 to 9 MB | 0 | -2.5 / **-0.5** / +0.2, lowest, middle, highest (R) | 0 | a prefetch writes nothing | S: an env value and one line | the sign is open |
| - | Known, for scale: router split 192/192 (D28 in `docs/research`) | -78.6 MB (C) | 0.22, range 0.06 to 0.50 (R) | -79 MB | rows of the router are independent | - | never run |

## 2. What is really read

One plain layer (C, checkpoint headers, `bytes.txt`; it reproduces the brief's 3,009.8 and 256.6 MB):

| Launch | MB a layer | Same bytes on both ranks | ms a round | Already in L2 when it starts (R) |
| --- | --- | --- | --- | --- |
| mHC mixing, two sites | 0.98 + 0.98 | yes | 0.34 | no |
| `wq_a`, `wkv` | 4.10 + 1.64 | yes | 0.99 | most of `wq_a` |
| `wq_b` | 13.11 | no | 2.27 | 0.8 MB |
| `wo_a`, `wo_b` | 10.49 + 13.11 | no | 4.09 | what O brought: 16.8 of 23.6 MB |
| router | 3.93 | yes | 0.68 | most |
| shared expert | 11.06 | no | 1.92 | 3.3 MB of gate and up |
| one routed expert | 6.64 (5.53 in layers 18 to 25) | no | 1.11 | no |

Elsewhere: Engram 314.6 MB, head 248.2, index projections 34.6, compressor 36.7 (the last two alike on both ranks), scale vectors at most 19 at 3 rows (C).

| Rows | Distinct experts a layer (brief) | Verification reads | At 231 GB/s | Measured (`fixed-p6.json`, 220 tokens) |
| --- | --- | --- | --- | --- |
| 1 | 4.7 | 4.22 GB | 18.2 ms | 22.8 ms |
| 2 | 8.2 | 5.11 GB | 22.1 ms | 27.5 ms |
| 3 | 10.8 | 5.78 GB | 25.0 ms | 30.0 ms |
| 4 | 13.6 | 6.50 GB | 28.1 ms | 34.1 ms |

The draft pass reads 430 MB plus 26.5 MB for each distinct expert on its three layers: 0.62 GB with 7 of them (G), 2.7 ms (C) of 3.28 (M).

**L2.** 24 MiB [1][2]; flat to about 18 to 22 MiB, then a cliff (P [3]). The 16 MB system cache does not add to it (P [4]).

**What the prefetch leaves in it (R).** X (16 MB at 150 GB/s) is too slow for its window: when `wq_b` starts, 0.8 of its 13.1 MB are there,
and about 7 of X's 16 MB arrive after the kernel loaded them itself. At the end of a layer L2 holds only weights that are done with, so
nothing reaches the next layer, let alone the next round. `evict_first` on the weights does not protect other lines on GB10: an 8 or 16 MB
buffer read normally was gone after a 96 MB stream with or without it, while `evict_last` lines stayed whole (P [5]).

**Read twice in a round.** The head, 248 MB, by verification and draft pass (your word list removes it). Selected KV rows, 26.5 MB (row 5). The
drafter's `wkv`, 3.9 MB, by ingest and pass (row 4 removes it). Lines prefetched and lost: 0 to 80 MB in the four main settings (R).
**Read by both ranks alike:** 536.6 MB in verification, 66.8 in the draft pass; a perfect split saves half, 1.3 ms (C).
**By level.** Rows of one window: each distinct expert is already read once. Draft and verification share the head. Rounds and requests: nothing stays in L2, only
results that depend on the token alone come back (row 3). Layers: the selected KV rows (row 5). Ranks: 603 MB (row 1). Not needed: experts of dead rows (row 2).

## 3. The best five

### 3.1 Split the attention's front, and mHC by output

- **How.** Both ranks run all 14 blocks of 128 columns of `wq_a` and `wkv` (`block_attn.zig:288`), and the compressor on layers 2, 8, 14 and 20. A block
  is one chain of additions, so each rank can run 7 and gather the rest, 1.8 KB a row, before `wq_b` (`block_attn.zig:351`). mHC's 24 outputs
  are 24 chains as well (`mhc_cuda.cu:122`). Rank 0 takes the 16 mixing outputs, rank 1 the 8 of pre and post; each finishes its own
  coefficients (`mhc_cuda.cu:162`) and appends 64 or 32 bytes a row to the next exchange, before the next site first reads them (`block_moe.zig:37`).
- **Arithmetic (C).** Halves of 163.8 + 65.5 + 36.7 + 78.6 MB = 172 MB = 0.75 ms. Against it 40 exchanges of about 11 us = 0.44 ms (10.4 us at
  4 KiB and 11.6 at 8 KiB, M, `docs/roce-gather.md:18`). They hide in part, because X is still loading `wq_b` while they run.
- **Measured (CPU).** Splitting by output changes 0 of 1,152 sums on real mHC weights; splitting by stream, the old proposal, 83% (`exact_check.txt`).
- **Tried to break it.** The price of an exchange decides: the model gains 0.42 ms at 12 us, 0.38 at 20 and nothing at 30 (R, `exchange_cost.txt`; the table's 0.39 mixes 7 to 18 us; an older
  study assumed 20 to 30, `2026-12-20_tp2_work_dist_staggered.md:97`). `wkv` and mHC need no new exchange: 0.21 to 0.34 ms, a gain in every setting (R).
  The older rejection (`2026-12-20_tp2_adjudication.md:54`) set 8 us saved against 10 to 12, counted the exchange in full and used 3.35 MB
  a layer (`2026-12-20_tp2_work_dist_staggered.md:80`); today it is 5.73.
  A trap: `block.zig:512` picks the K split from the group's size, so 7 blocks would get 4 parts instead of 2. That changes 80% of the fp32
  sums and about 25 stored values a round (M on real router weights, scaled up: C). The split must stay at 2.
  mHC's 16 to 8 share is modelled as even; it costs rank 0 13 MB, 0.06 ms (C), unless the router split evens it out.
- **Smallest experiment.** Only the cost: 40 extra exchanges of 2 KB a row behind the `x` group, nothing else changed, W1/1. If the round grows by more
  than 0.35 ms, all that `wq_a` can save (C), leave it out; `wkv` can gather on the side stream behind `wq_b`, like the early KV exchange (`block_attn.zig:344`).
- **Build.** In this order: mHC, `wkv`, `wq_a`. An output range for the mHC kernel and a tail on the exchange; a block range a rank in `xGroup`; the K split
  pinned; gather and put columns in order. Gate: every layer's streams byte-equal at 1 to 16 rows, on both ranks.

### 3.2 Drop rows behind a lost draft

- **How.** W1/1 rejects 0.69 drafts a round (M, `requests.csv`). Their rows cost 2.2 ms a round at 3.2 ms a row (C from M), nearly all experts. At layers
  20, 24, 28 and 32 a small kernel on the deferred stream scores the next draft against the drafter's own candidates, using the row's normed state
  and 16-bit head rows of the 16,384 commonest tokens (168 MB). If the draft is clearly beaten, the rows behind it are marked dead: the
  router writes `drop` for all their picks, as the top-p prune does already (`router_gemv.cu:83`), so their experts are not loaded. The
  accept stops at the first dead row. Both ranks hold the same state bits, so they decide alike.
- **Arithmetic.** Net ms a round (C, `accept_replay.txt`; wrong drops priced at 15.6 ms a lost token, 1.55 tokens each):

| Lost drafts found / good ones dropped | layer 20 | layer 24 | layer 28 | layer 32 |
| --- | --- | --- | --- | --- |
| 100% / 0 (bound) | 1.11 | 0.89 | 0.67 | 0.44 |
| 50% / 0.2% | 0.49 | 0.38 | 0.27 | 0.16 |
| 50% / 1% | 0.25 | 0.14 | 0.03 | -0.08 |
| 30% / 0.2% | 0.27 | 0.21 | 0.14 | 0.07 |

- **Side effect.** Cheaper lost rows make deeper drafts pay: 0.41 instead of 0.33 ms at 50%, layer 28 and no wrong drops (C, 1,854 logged rounds).
- **Outside evidence (P [6]).** FASER does this on 32B and 70B models: a top-10 signal finds the rejected suffix "up to 95%" right at several middle layers, and
  8.8 to 14.5% of all drafts leave early. Here that share would be 0.17 to 0.28 rows a round: 0.15 to 0.45 ms (G).
- **Tried to break it.** The full head cannot serve as the probe: 248 MB a look. One wrong drop in a hundred eats half the gain or more. Dropped rows look like
  rejections to the depth policy, so they must be logged apart.
- **Smallest experiment.** No kernel: record the normed state of each row after layers 16 to 32, the drafter's candidates and the accepted count for W1/1
  (10 KB a row a layer, about 40 MB), and score offline. **Kill it** if no layer up to 28 finds 30% of the lost drafts at 0.2% wrong drops.
- **Build.** Trace; probe kernel; dead flag in `prune_pass`; cap in the accept; log field.

### 3.3 Layer 0 and the drafter's block 0

- **How.** X is only issued for the layer after the running one (`block.zig:741`, `dspark_emit.zig:432`), so both first layers read 19.8 and 16.1 MB cold. Step
  one: issue their X tables in gaps where the bus idles, layer 0's behind the drafter's chain (the host's policy step is priced at 0.5 ms, `baseline-env.rank0:36`),
  block 0's behind the verification head. Step two, only if worth it: before its attention, layer 0 sees nothing but the token
  (`block.zig:723`, mode `site1`), and so does block 0, whose noise rows are one fixed token (`dspark_emit.zig:387`). A table by token id can hold
  q, kv and the mHC coefficients, 33.9 KB a token (C). The host knows the ids before launch (`forward_graph.zig:72`), and layer 0 is already
  its own graph (`forward_graph.zig:86`), so a hit picks a graph without those launches.
- **Measured (CPU).** Tables filled as they go, starting empty, on 280K tokens of notes and 564K of Zig, wrong drafts included (`token_cache.txt`). All
  rows of the window hit / the anchor hits: 64 and 83% / 87 and 96% with 2,048 tokens; 81 and 93% / 93 and 98% with 4,096 (139 MB); 92 and 97% / 97 and
  99% with 8,192. That is 0.134 to 0.148 ms of 0.155 with 4,096 (C).
- **Tried to break it.** The prefetch alone takes layer 0's front from 108 to 63 us (R), so the table adds only about 0.06 ms a layer to it.
- **Smallest experiment.** Step one, timing layer 0's front in the decode profile of section 4 (W1/1 will hardly show 0.05 ms, G). Stop if it falls by less than 30 us.
- **Build.** Step one: `prefetchXDecode(e, 0)` behind the drafter's chain, `dsPrefetchX` for block 0 behind the head (`block_prefetch.zig:226`, `:254`); a table is
  filled once a program names it (`l2pf.zig:128`). Step two: a host map from id to table row, filled from the launches' own outputs, and a layer 0 graph without its front.

### 3.4 One matrix for the drafter's context rows

- **How.** An ingest runs `main_proj` (15,360 -> 5,120), a norm, and in each block `wkv` (-> 512) and `kv_norm` (`dspark_emit.zig:127`, `:143`). The last norm
  cancels the first one's scale, so each block needs one 512 x 15,360 matrix: `wkv` x diag(`main_norm`) x `main_proj`.
- **Arithmetic (C).** 39.3 + 3.9 MB become 23.6 in FP8 or 11.8 in 4 bits. The ingest runs beside the head read, where the bus is full, so they count.
- **Measured (CPU)** on random matrices at a quarter of the size, with a noise model for EXL3 (G): error of the ring rows 0.10 today, 0.10 for a matrix made from
  the 4-bit weights, 0.03 for one made from the release weights. Acceptance should not fall; it may rise (G).
- **Tried to break it.** 0.3 points of acceptance cost as much as FP8 gives (C), and the 495 drafts of W1/1 cannot show it: their standard error is 2.2 points (C).
- **Smallest experiment.** Store the three matrices as bf16 (47 MB, no speed gain). The tokens are the same in both arms, so compare draft by draft over
  50,000 drafts or more. Kill it if the new matrix loses 0.2 points.
- **Build.** Offline product from the release weights; the FP8 kernel Engram uses; ingest without the first two steps.

### 3.5 Selected KV rows

- **How.** Layers 2-7, 8-13, 14-19, 20-23 and so on read the same 512 rows of the same pool (`block_attn.zig:370`): 38 reads for 8 distinct sets. About
  134 MB pass between two of them (R), so none survive. After each new selection, prefetch its rows with `evict_last`; after the group's last
  layer, hand them back with `applypriority.L2::evict_normal` [11].
- **Arithmetic (C).** 299 KB a row a layer x 2.95 rows: 33.5 MB read, 7.1 distinct. Others saw 81 to 88% of such a prefetch survive a 96 MB stream (P [5]).
- **Measured.** Nothing here: survival in L2 needs a GPU.
- **Tried to break it.** Do not put the hint into the attention kernel: rows lie 584 bytes apart (`block.zig:182`), so it copies 8-byte pieces
  (`attn_split.cuh:138`), the very form that ptxas 13.0.88 miscompiled with a hint on GB10 (P [5]). Gathering the rows once a group is a known idea (`ARCH-LEVERAGE.md:401`
  in the recipe collection); this gets the same reads without a copy.
- **Smallest experiment.** One idle Spark: 0.9 MB prefetched that way, 134 MB of our loads, time the re-read. Kill below 70% survival.
- **Build.** A line prefetch over the selection's rows (`l2pf.cu:24` does plain lines): one launch behind each new selection keeps them, one behind the group's last attention releases them.

### 3.6 First measure this: the O prefetch

O is the only backbone window that is not paced: 512 requests of 32 KB from 4 blocks at once (`block_prefetch.zig:202`), just as the attention starts loading KV
rows. The drafter's O is paced (`block_prefetch.zig:246`). On GB10 a dependent load took 2,049 ns beside four blocks issuing at once, 436 beside a paced
fill, 427 alone (P [7]); an unpaced fill stretched another engine's `wo_a` from 29.8 to 65.6 us a layer, 1.43 ms a round (P [8]). In my model pacing O at
150 GB/s gives -1.05 ms if the memory serves requests in order and +0.73 if loads and prefetches take turns (R). All prefetches share one
stream (`run.zig:273`), so X's late half also holds O back. Arms on W1/1, eight starts each: today; `TF_DSV41_L2PF_X_MB=9`; O through `paced`; both, O at 200 GB/s.
**Do not raise the pace of X and F.** The model likes it (-0.73, R), measurements do not: 185 GB/s cost 13% on copy drafts in a build of this engine (P [9]), and a faster
fill made another engine's step 0.5 to 0.6% slower (P [10]).

## 4. Evidence that is missing, cheapest way first

1. **Decode launch times.** `TF_DSV41_PROFILE=<file>` with `TF_DSV41_GRAPHS=0` for one W1/1: it times eager windows only (`run.zig:402`), which is why both
   existing profiles show prefill. An attention near 36 us means turns, near 100 us in order (R): that settles row 6 and the cost of an exchange.
2. **Chosen experts.** In the same run copy each layer's `ids` and `count` (`block_moe.zig:206`), about 3 KB a round: distinct experts by rows, and
   what the dead rows alone load. All my expert bytes rest on the brief's averages.
3. **Row states by layer** for 3.2 (above). 4. **L2 survival** for 3.5 (above). There is no DRAM counter in any file I could read.

## 5. Rejected

- Weights kept in L2, the system cache or the CPU's cache between rounds: at most 24, 16 and 32 MB a round, 0.10, 0.07 and 0.14 ms (C).
- Prefetcher and kernel loading the same bytes twice: my first favourite; the model finds 0 to 0.35 ms in the main settings (R). Reversing X's order has no clear sign.
- Skipping the draft pass when the next draft will fail: no group in the log falls below 61% acceptance (M); it pays only below 43% (C).
- Leftover drafts for the next round: 9% of rounds could skip a pass, 0.30 ms, but two more drafter rows cost 0.33 every round (C).
- One head read for verification and draft pass: the pass needs the token that this read produces.
- Results of earlier rounds: an accepted row never comes back, and a rejected row has the wrong token from layer 0 on.
- Compressor every other round: a row must see its own pooled key.
- Engram skipped when its gate is zero: the gate is a sigmoid, never zero.
- Router in two steps, 8 bits for all and exact rows for the 24 to 120 still possible: 2.1 to 2.6 MB against 2.95 for your 12 bits (M on real gates, made-up inputs), for a second dependent read a layer.
- Verification head cut by norm bounds: known (D21), at most 0.1 ms (G).
- Index keys of layers 24 to 36 held in L2: 19 MB a round (C), but 6 MB of L2 taken from the prefetch for 12 layers.
- Expert-parallel ranks, mHC split by stream: rejected in `docs/research`; the second also changes bits (M).
- Tree branches, depth chosen by shared experts: a further row needs 0.205 acceptance (C); branches bring about 0.11 (G), and no expert trace exists.
- Weights read from the other rank's memory: the cable carries 25 GB/s (200 Gb/s, P [2]), about a tenth of the memory bus (C).
- Changes the output, so not pursued: a lower expert top-p for draft rows only.

## 6. Files and sources

`bytes.py`, `l2_replay.py`, `exchange_cost.py`, `token_cache.py`, `accept_replay.py`, `exact_check.py`, `router_two_step.py`, each with its `.txt` (`bytes.json` feeds two of them).
In the Sparks repository: the `tp2` files under `docs/research/tp2/`, the clones named below under `docs/research/micro26/overnight/recipe-hunt/clones/`.
[1] https://hc2025.hotchips.org/assets/program/conference/day2/21_nvidia_skende_final.pdf [2] https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf
[3] https://github.com/devteapot/Sparkles/blob/main/docs/hardware_profile.md [4] https://chipsandcheese.com/p/analyzing-nvidia-gb10s-gpu
[5] https://github.com/christopherowen/spark-ds41f/tree/main/experiments/2026-10-25-moe-overlap [6] https://arxiv.org/html/2604.20503
[7] clone `jasonchen18616/dsgb10`, `ds41f-4xgx10-switchless/docs/engine.md:7067` [8] clone `christopherowen/spark-ds41f`, `experiments/2026-11-16-c61-decode/README.md:330`
[9] clone `npushkarev/dsv41-1214-dgx-spark-toolkit`, `README.md:356` [10] clone `christopherowen/spark-ds41f`, `experiments/2026-11-18-ffn-prefetch-pace/README.md:129`
[11] https://instructionsets.com/ptx/applypriority. Older GPUs treat `evict_first` differently (https://doi.org/10.1145/3725843.3756116); the model runs both rules.
