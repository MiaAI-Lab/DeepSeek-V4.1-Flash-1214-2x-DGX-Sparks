# Findings: what was tried and what came out

**Current state, 30 December 2026.** Update this page when you learn something: [rules](../AGENTS.md).

Unless a row says otherwise, everything is **measured** on one pair of DGX Sparks with one writer, 96K tokens of context, temperature 1 and top_k 20, mostly on one benchmark text. "Same replies" means equal in tokens and number of rounds. Less time is a minus.

## Where things stand

| Build | One writer | A round | 96K prompt |
|---|---:|---:|---:|
| `main` (v1.6.1) with #368 | 60.3 tokens/s | 38.1 ms | 2,858 tokens/s |
| The same with the settings of the open pull requests together | **63.3 (+5.0%)** | 36.3 ms | **3,125 (+9.4%)** |
| Research build, 27 December | 65.0 | | 2,929 |
| Research build, best set (best8) | **73.1** | 31.1 ms | 3,295 |

- The research build is `main` with many more patches, among them open pull requests of others. Its numbers come from another set of replies than those of `main`, so compare within a build.
- **The limit is about 80 tokens/s (computed):** 6.61 GB a round at 236 GB/s.

## In open pull requests, measured on `main`

All give the same replies. Each setting alone, two starts against four; `L2PF_X_MB=9` and the prompt settings come from 24 mixed starts. Details: [RESULTS-MAIN](RESULTS-MAIN-2026-12-29.md).

| Setting | PR | Effect |
|---|---|---|
| `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` | [#381](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/381) | -0.90 ms a round, +2.4% |
| `BUS_PIECES=4 BUS_LEAD_US=18` | [#375](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/375) | -0.68 ms, +1.8%; still -0.57 ms on top of the others |
| Engram reader off the engine thread's CPU, no switch | [#368](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/368) | -0.63 ms |
| `DRAFT_TOPK=1` | [#371](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/371) | -0.52 ms, +1.4% |
| `L2PF_X_MB=9` (was 16) | [#364](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/364) | -0.38 ms |
| `L2PF_O_LATE=1 REINDEX_FIRST=1` | [#374](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/374) | -0.27 ms alone, about -0.12 with the others |
| `GAP=1` | [#365](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/365) | -0.13 ms |
| `FRONT_SPLIT=mhc,wkv` | [#366](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/366), draft | -0.09 ms, within the spread of equal starts |
| `PF_SEARCH_SPLIT=all PF_ROUTER_SPLIT=1` | [#376](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/376) | 96K prompt +7.6% |
| `PF_W2_COMBINE=1` | [#369](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/369) | 96K prompt +1.0% |
| `PF_MHC_STORES=1` | [#370](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/370) | 96K prompt +0.36% |

By others, confirmed in our build: `ENGRAM_X8=1` (#325, #349) -0.75 to -0.87 ms; `STREAM_SEARCH` (#318, #355) prompt +7.8% with 6% less GPU energy; `GM_AHEAD=1` (#324) prompt +2.5 to 2.7%; `PREFETCH_LATE=1` (#321) +1.1 to 1.3%; parallel weight readers (#327) ready in about 62 s instead of 163, with 1.3 to 2 GiB less memory free.

## Same replies, no gain shown

One start each unless noted. **Not proven is not useless**, but do not build on these without a stronger test.

| Idea | Setting | Result |
|---|---|---|
| 12-bit router and mHC weights | `PACK12=both` | On `main` -0.04 ms for about 183 MB a Spark; #367 closed. In the research build router alone -0.11 to -0.16 ms, `both` with `FRONT_SPLIT=wkv` +0.31 |
| Prefetch layer 0 and the drafter's first block | `ROUND_PREFETCH=both` | -0.07 ms |
| Keep selected context rows in L2 | `KV_KEEP=after` | -0.05 ms |
| These two with `GAP`, `FRONT_SPLIT` and 12-bit router | | **-0.65 ms together** (research build) |
| Table of layer 0 inputs, drafter's entry memo | `ENTRY_MEMO_MIB=64 DRAFT_ENTRY_MEMO_MIB=24` | 0.00 ms |
| Memo of Engram results | `ENGRAM_MEMO_MIB=128 ROOM_MODE=memo` | -0.06 ms |
| Overlapping the dense launches | `DENSE_PDL=1` | -0.09 ms. Turns the drafter's entry memo off |
| Expert passes of 32 for short prompt pieces | `PF_GM32=1` | none |
| Faster choice of the next token | `CHOOSE=par` | +0.11 ms on `main` (error 0.13) |
| Host and graph switches | `CARRY_BATCH`, `HASH_PREFIX`, `TERMINAL_PASS=count`, `INGEST_JOIN=pass` | -0.10 ms and prompt +0.4% together |
| Router and attention for several writers | `ATTN_WRITE=1 ROUTER_ROUND=1` | +0.6 and +3.3% with two writers, +1.7 and +1.0% with four; equal starts differ by up to 3% |
| Exchange in two halves, fused exchange, 2 MiB pages for RoCE | `ROCE_BLOCKS` and others | none |

## Slower: leave these off

| Setting | Effect |
|---|---|
| `BUS_DOWN=8` | +3.8 ms a round |
| `DENSE_OCC=1` | +1.13 |
| `DENSE_HALF=reuse` | +0.55 |
| `BUS_PREFETCH=mhc L2PF_O_PACE_GBPS=135`, on `main` | +0.52. In the research build it was part of a set that gained |
| `L2PF_SITE_MASK=6` | +0.43 |
| `QNORM_FUSE=both` | +0.40 |
| `L2PF_X_MB=5` instead of 9 | +0.27; 7 gives +0.08, 11 gives -0.02 |
| `SEARCH_FIRST=1` | +0.25 in one start, -0.05 in an earlier build |
| `L2PF_F_MB=3 ROCE_BLOCKS=2` | +0.70 |
| `GM_GU3=1` | 96K prompt 2.9% slower |

## Changes the replies

| Setting | Result |
|---|---|
| `EMC_TOPK=1`, exact maximal coupling | 1.9% less time a token (error 1.0). Forecast from logs +2.0%. No reply equal. By design the probabilities stay the same |
| `DRAFT_ALPHA_TAIL=0.9` | 1.1 to 1.5% less time a token (error 0.6), 6 of 49 replies equal. Two starts gave the same replies, so this is one sample |
| Word lists `DRAFT_VOCAB=en_us`, `en_us+lang_rust` | No gain: -0.1% and +0.1% (error 0.8) over 50 replies. A coding prompt was not tried |
| `DRAFT_FOLD=fp8` | -0.10 ms a round, but time a token -0.3% (error 0.75): not shown |
| `DRAFT_ALPHA`, `DRAFT_BETA`, `DRAFT_BETA_TAIL`, `DRAFT_TOPP` | No clear gain; `DRAFT_BETA=0.9` 1.8% slower |
| `PF_CED_JOIN=1` (0173) | Changes greedy replies, no faster |
| `TAIL_JOIN=1` | 0 of 10 replies equal. Keep it off |
| FP8, FP16 or BF16 arithmetic in the main model | Changes 9 to 19 of 23 greedy replies |

## Where a round's time goes

From GPU traces of both Sparks ([report](reports/decode-trace/README.md)):

- **The GPU is almost never idle.** In a later build a round took 32.28 ms, and 31.89 of them had a kernel running. Hiding host work can win back 0.4 ms at most.
- **The loss is inside the kernels.** Experts take 14 of 34 ms and come within 7% of full memory speed. The exchange between the Sparks takes 2 to 3 ms, of which only 1.2 is the exchange itself. The rest is one Spark waiting for the other.
- Next in line, each 0.3 to 0.9 ms over the time for its bytes: mHC, one dense matrix (`wo_a`), context search, attention.

## Not tried

| Idea | First step |
|---|---|
| Even out the experts between the Sparks | Up to 0.74 ms a round is spent waiting here (measured); a gain of 0.3 to 0.5 is computed. Replay recorded expert ids first |
| Count distinct experts by row count (0710) | The patch exists, it never ran |
| See early that a draft is lost, skip its experts (0751) | The patch exists, it never ran. Record a trace, then `tools/dead_score.py` |
| `FRONT_SPLIT=probe`, `tools/check_kv_keep.cu`, `tools/check_mhc_stores.cu` | Built, never run |
| Prompts: mHC by halves | Search and router are done (#376), this part is not |
| Faster search over old context | Time the kernel at 393K tokens first |
| Lower GPU clock while decoding, to save energy | [IDEAS.md](IDEAS.md#6-future-follow-ups) |
| The three `L2PF` values of #381 one by one | Two starts each |

## Open questions

1. **Why do simultaneous greedy requests have two possible sets of replies?** Both also appear on `main` with everything off.
2. **Why can one greedy reply depend on earlier work?** One of 23 cases has two replies, depending on what ran before.
3. **How do the gains look on other texts, and with several writers?** On `main` the set gives +4.5% with two writers and +2.9% with four, two starts each.
4. **Why do parallel weight readers leave less memory free?**

## Corrected

| We said | It is | Why |
|---|---|---|
| `BUS_PIECES` adds only 0.1 ms to the other settings | 0.57 ms | First an estimate from mixed starts, then measured directly |
| `CHOOSE=par` helps | No gain on `main` | It had only been tested together with `DRAFT_TOPK=1` |
| `BUS_PREFETCH` helps | 0.52 ms slower on `main` | It had only been tested inside a set that gained |
| A trace is missing, and it will show where the bus is empty | The trace exists. The GPU is busy 99% of a round | |
| The remaining known changes end at 66 to 68 tokens/s | 73.1 in the research build | Several gains were not predicted, most of all the prefetch sizes |

Older corrections are in the [README](README.md#conclusions-we-withdrew).
