# Register of ideas

> **Results are in [FINDINGS.md](FINDINGS.md).** This page keeps what was expected before the tests and how to decide each idea. "Waiting for a GPU" and "not built" below are the state of 27 December.

One row per idea, so that nobody has to try it twice. Gains are for one writer at 96K context unless a row says otherwise; a round is 35.2 ms.
**Measured** means timed on two Sparks. Everything else is computed, modelled (M*) or guessed (G). [How to test](TESTING.md) · [Patches](patches/README.md)

## 1. Measured on two Sparks

| Idea | Result | Remark |
|---|---|---|
| `ENGRAM_X8=1`, 8-bit Engram projection for 2 to 16 rows ([#325](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/325), [#349](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/349)) | 34.46 -> 33.59 ms per round, -2.5% [-3.9, -0.5]; same tokens | 150 MiB per Spark. Shown for one writer; no clear gain for two |
| `STREAM_SEARCH` with `GM_AHEAD` ([#318](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/318), [#324](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/324), [#355](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/355)) | +10.8% cold prompt speed [+10.4, +11.2], **6% less GPU energy per prompt token** | Prompts only. The energy comes from `STREAM_SEARCH`; `GM_AHEAD` alone saves none |
| Full-vocabulary 4-bit head for the drafter | -0.21 to -0.25 ms per draft pass | Older build; not part of the baseline here |
| Exchange of a layer's result in two halves | no difference | The wait is for the other Spark, not for bytes |
| Fusing the expert exchange with its neighbours | 34.3 against 34.4 ms: none | |
| Overlapping decode launches (PDL) | 0.0 ms | |
| RoCE buffers in 2 MiB pages | 33.63 against 33.47 ms: none | |
| `IX_WP_KERNEL=1`, own kernel for the search heads at 2 to 12 rows | the kernel: 36.9 -> 16.4 us a call, same bytes. A round: 34.52 ms, controls 34.57 to 34.65; with X8 33.87, X8 alone 33.82. No clear gain | One start each at 24K. Eight calls a round would allow 0.16 ms, so most of it is probably hidden behind other work. Two more runs at 96K are queued |
| Expert grid cap, wide reads, two reads, fill 1/2/4, router and attention variants | 34.4 to 34.8 ms, controls 34.6 | One start each |
| 32 of 48 GPU cores | 35.0 against 33.5 ms | Shows that memory is the limit |
| FP8, FP16 or BF16 arithmetic in the main model | changes 9 to 19 of 23 replies | Not acceptable here |

## 2. Built, waiting for a GPU (state of 27 December)

**Since then:** all of these ran except 0710, 0751 and the word `probe` of 0750. 0720 is #365, 0750 is #366, 0174 is #369, 0175 is #370.

All are off by default. **The recipe passes only the switches it knows to the containers**: without the line in [patches/README.md](patches/README.md) a test measures the unchanged engine.
0750 to 0754 have a [plan with six starts](reports/ideas/ARMS.md) that tests them together, probes first.

| Patch | Idea | Switch | Expected | First test | Stop if |
|---|---|---|---|---|---|
| 0173 | Join the short leftover piece of a cached prompt to its neighbour | `TF_DSV41_PF_CED_JOIN=1` | -50 ms on cached turns where `(prompt - cached - 1) % 16` is not 0 | suffixes of 400 to 417 tokens on one cached prefix | replies change |
| 0174 | Fuse the shared and routed expert sums | `TF_DSV41_PF_W2_COMBINE=1` | +0.6 to +1.3% cold prompt speed | cold 96K prompts | the fused kernel is not launched: it falls back without a message |
| 0175 | Aligned stores in mHC | `TF_DSV41_PF_MHC_STORES=1` | about +0.3% cold | `tools/check_mhc_stores.cu` | any mismatch. The speed effect is below the noise |
| 0176 | Expert passes of 32 instead of 64 for short pieces | `TF_DSV41_PF_GM32=1` | 0.1 to 0.25 ms of a 400 ms first token | `TF_DSV41_PF_GM_HIST=1`: 32 members at 127 and 128 rows, 64 at 129 | the speed effect is below the noise |
| 0700 | Exact maximal coupling for top_k 1 to 64 | `TF_DSV41_EMC_TOPK=1` to `4`: four ways to do it, not yet compared on a GPU | +0.08 to +0.14 tokens per round (made-up distributions). **Other text for the same seed**, soonest with `4` | `TF_DSV41_EMC_LOG=1`, `2`, then `3`: forecasts the gain without changing a token, but may read high | the forecast is under +2%, or less than two standard errors above it |
| 0710 | Time each launch by row count; count distinct experts | `TF_DSV41_PROFILE_ROWS=n` (every n-th window) or `first:k` (the first k of each row count, less overhead) | none, it measures | replies equal to the control | - |
| 0720 | Host work beside the draft pass | `TF_DSV41_GAP=1` for all, or words: `count` (only measures), `collect`, `head`, `shared_keep` (several writers), `spec_warm` | 0.07 to 0.12 ms | `count` against `collect,head,shared_keep` against `1` | `choose` to `commit` grows: a cold Engram row waits |
| 0750 | Split what both Sparks compute alike: mHC, `wkv`, `wq_a` | `TF_DSV41_FRONT_SPLIT=probe, mhc, wkv, all` | `mhc` 0.11 to 0.12 ms, `wkv` 0.11 to 0.15; `wq_a` is a coin flip | `probe`: 40 more exchanges and nothing else | `probe` costs over 0.35 ms: drop `wq_a` (`all`), that is all it can save. There is no word yet for `mhc` with `wkv` |
| 0751 | See in a middle layer that a draft is lost, and skip the experts behind it | `TF_DSV41_DEAD_TRACE=path` (trace only) | 0.15 to 0.45 ms (G) | trace, then `tools/dead_score.py` | no layer up to 28 finds 30% of lost drafts with 0.2% wrong drops |
| 0752 | Prefetch layer 0 and the drafter's first block | `TF_DSV41_ROUND_PREFETCH=both` | 0.08 ms (M*) | word `time` as control | layer 0's front falls by less than 30 us |
| 0753 | One matrix instead of five for the drafter's context rows | `TF_DSV41_DRAFT_FOLD=bf16, fp8` | 0.09 ms; only guesses can change | `bf16`, then `tools/accept_pair.py` over 50,000 drafts | acceptance falls by 0.2 points |
| 0754 | Keep the selected context rows in L2 for the layers that reuse them | `TF_DSV41_KV_KEEP=after, before` | 0.04 to 0.12 ms, more when the rows of a window read different context | `tools/check_kv_keep.cu` | under 70% of the lines survive |

**"Stop if" means: not proven to help, do not build further on it yet.** It does not mean that a small gain is worthless. An exact change that is not slower stays a candidate for the combined test, see [TESTING.md](TESTING.md#small-gains-count).

0753 and "main_proj by halves" (below) save the same bytes: take one. 0720 fills the moment in which 0752 prefetches: test them together before keeping both.

## 3. Designed, not built (state of 27 December)

**Since then built and tested:** search and router of prompts by halves (#376), `L2PF_X_MB=9` (#364), pacing of the O prefetch, 12-bit weights (#367, closed), word lists, tables of layer 0 inputs and Engram results, parallel weight readers (#327).

| Idea | Expected | Cheapest test | Report |
|---|---|---|---|
| **Prompts: each Spark takes half of the rows** of mHC, router and search | 8 to 12% less prompt time. Others measured 8 to 14% | mHC alone on one cold 96K prompt; stop under 2% | [link](reports/link/README.md) 5.1 |
| **Search old context by halves** on layers 2, 8, 14, 20 | 0.2 ms at 96K, 0.7 at 196K, 2.0 at 393K | time the search kernel alone; stop if it takes under 1.5 ms at 393K | link 5.2 |
| A faster kernel for that search | 0.2 to 0.6 ms at 96K, 2.1 to 2.6 at 393K, no exchange. Try before the split | same | link 5.2 |
| Drafter's `main_proj` by halves | 0.07 ms | with 0750 | link 5.3 |
| Pace the O prefetch, cut X from 16 to 9 MB (`TF_DSV41_L2PF_X_MB=9`) | from 2.5 ms faster to 0.2 slower, middle 0.5 faster (M*) | the X part needs no patch; two starts per arm | [caching A](reports/caching-a/README.md) 3.6 |
| Stop prefetching lines that arrive too late | 0 to 0.24 ms (G) | count late lines first | [caching B](reports/caching-b/README.md) 2 |
| 12-bit router and mHC weights | 0.16 to 0.23 ms for about 185 MB per Spark | CPU round trip of all weights, then one kernel | [claims review](reports/claims-review/README.md) E3 |
| **Word lists for the drafter, chosen by name** (0730): `en_us`, `en_us+lang_rust`, or the user's own list | +1.4 to +1.8% with every Latin-script token (45,056 of 64,640 rows a rank), +1.9 to +2.5% with 24,576 rows on technical text. So a narrow list adds at most about half a point. Final text stays the same; words off the list are never drafted. About 160 MiB per Spark | acceptance with the 4-bit copy of the head, then ms per draft pass; stop if the pass is under 0.2 ms shorter | being built, report to follow |
| Weights kept in the L2, system or CPU cache from one round to the next | at most 0.10, 0.07 and 0.14 ms | no design yet: the lines would have to survive a whole round | caching A |
| Table of layer 0 inputs by token id | 0.10 to 0.18 ms for 140 to 640 MB | after 0752 | caching A 3.3, B 1 |
| Cache of Engram results | 0.13 to 0.20 ms on top of X8 for 0.5 GB | log repeat rates on real replies; ours come from notes and source code | claims review E5 |
| One read of the output head for verification and the next draft | -0.7 to +0.5 ms before overhead | offline replay; needs over 75.5% correct predictions | caching B 3 |
| Read prepared weights in parallel at start-up | about 60 s less per start | two starts, compare hashes | [process review](reports/process-review/README.md) 4 |
| Stop layer 39 of the prompt replay after its context rows | 4 ms per prompt | compare rows and taps byte for byte | same |
| Router of prompts by rows | 1.1% of a cold prompt | byte-compare the picks | same |
| Fewer rows when rewinding an edited prompt | 0.3 to 0.45 s per rewind | count rewinds in real logs first | same |
| Cache for repeated images (the switch exists, off) | about 0.15 s per image | 256 MiB, one chat twice | same |

### Being built since the evening of 27 December

| Area | Idea | Upper bound |
|---|---|---|
| 0760 | Keep the memory bus full: one prefetcher that runs ahead of the whole round, faster reads in the slow launches, small steps beside big reads | 7.2 ms a round: 35.2 measured, 28.0 for the bytes alone. Not a forecast |
| 0770 | Spend free memory on fewer reads: Engram results, layer 0 inputs, word-pair scores | about 0.4 ms for 0.7 to 2 GB (computed) |

## 4. Rejected

| Idea | Why |
|---|---|
| A very short fixed word list for the drafter (8,192 a rank) | Needs 97.6% coverage to break even; 77 to 96% on unseen text. Longer lists look better, see section 3 |
| Hunting for a cheaper 2- or 4-row window | No jump exists in real replies |
| Starting the draft pass on a guess | Right in about 9% of rounds |
| Depth tuning, draft trees, draft temperature | Depths are within 0.3% of the best; trees and temperature were flat or worse in other builds |
| Layers in a pipeline over the two Sparks | 57 ms a round for one writer (computed); another project measured 56.7 against 25.1 ms |
| Attention on one Spark, experts on the other | The experts alone need 197 GB, a Spark has 128 |
| Drafter on one Spark, verification on the other | Verification needs both; the draft pass would take 5.5 instead of 3.3 ms |
| Whole experts on one Spark each | The busier Spark reads more: 0.5 to 4.5 ms slower. Also changes the sums |
| Splitting the router | 40 more exchanges cost what it saves |
| Second cable | One cable already fills both PCIe Gen5 x4 links: 196 Gb/s measured |
| Bulk transfer of weights or context rows | The link is ten times slower than memory |
| More compression of EXL3 weights | At most 0.02% left |
| Results of earlier rounds | An accepted row never comes back, a rejected row starts from a wrong token |
| Compressor by halves, mHC by stream | Not provably the same bits; by stream 83% of the sums differ |
| Raising the pace of the X and F prefetch | Two other builds measured it as slower |

## 5. Defects found on the way

- **A failed session write on one Spark can hang the other.** A rank with an error outside `diskFault` returns before the vote. Fixed in [#341](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341);
  patch 0152 in `patches/base` still has it. The review found the same pattern in TensorFold's own `zig/src/sessions/store.zig`.
- **[#347](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/347):** empty expert slots are still multiplied by zero, so an infinity there would become NaN. Not known whether it can happen.
- **Drafts on and off give different greedy text** in 11 of 20 distinct test prompts, on the unchanged engine too (measured). The shortest case has 2,051 tokens. Not explained yet.
- `TF_DSV41_EMC=1` silently turns off `MARKOV_FULL` and the Markov tail.
- 0710 and 0720 together run layer 0 twice in a profiled window. This was found in their first versions and not checked again in the final ones; git does not report it.

## 6. Future follow-ups

Worth testing later, and deliberately left out of the current tests.

### Cap the GPU clock while decoding (energy)

- **Idea.** Decoding mostly waits for memory, while the GPU runs at about 2,380 MHz (measured, 45 to 59 W). A lower clock limit should save energy and cost little speed. It changes timing only, so the output stays the same.
- **Expected.** 15 to 27% less GPU energy a token at less than 0.5% of the speed. This is one reviewer's estimate. Nothing was measured, and that a DGX Spark accepts the command was not checked on ours.
- **First test.** On both Sparks `nvidia-smi -lgc 0,2100`, then 1900, 1700 and 1500 MHz. For each, 50 replies with one writer: ms a round, J a token, equal replies. `nvidia-smi -rgc` undoes it. Both commands normally need administrator rights and act on everything that uses the GPU, so reset them before other work.
- **Rule it out** if 1900 MHz saves less than 8% a token or costs more than 0.30 ms a round.
- **Also measure prompts.** They depend more on the clock, so a fixed limit may slow them down.
- **Then, only if that works:** a setting in the engine that limits the clock during decoding and lifts it for prompts (about 90 lines, through NVML). Rule it out if switching adds more than 0.2 ms a round of jitter.

### `DRAFT_ALPHA_TAIL=0.9`: understand how the output changes

- **Measured.** Two starts on image p80, 50 replies each, one writer at 96K: 71.46 and 71.61 against 70.52 and 70.35 tokens/s. A round takes 0.07 to 0.14 ms longer but yields 2.321 instead of 2.276 tokens. Time a token -1.3 to -1.5% (standard error 0.63). Both starts gave the same 50 replies, so this is one sample of replies, not two.
- **Output.** Only 6 of 49 replies equal the control. That is why it is not in the set with unchanged output.
- **Open first: what kind of change is it?** Either sampling still follows the same distribution and only the random path differs, or accepted drafts shift the distribution. Read the acceptance rule in the engine, then compare the distribution of sampled tokens at fixed positions with drafts off, at 1.0 and at 0.9.
- **Then the quality.** The same task set with the setting at 1.0 and 0.9, enough samples to see a small loss.
- **Then the speed.** Other seeds, a second prompt and a coding prompt.
- **Rule it out** if the distribution shifts measurably, or if the gain over new seeds is under 0.5%.
