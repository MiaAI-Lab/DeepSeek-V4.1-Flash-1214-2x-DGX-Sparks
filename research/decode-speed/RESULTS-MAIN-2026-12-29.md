# The open pull requests, measured on `main` (December 29 and 30, 2026 UTC)

One image: `main` with the ten patches `0174`, `0175`, `0177` to `0180` and `0182` to `0185`. 24 starts, each of 14 settings on in 12 and off in 12, any two on together in 6. One writer, a cold 96K prompt and 10 replies a start. All replies were equal in every start. `python3 -IB data/main_24_starts.py` recomputes this table.

| Setting | PR | Prompt speed (error 0.07) | Writing, ms a round (error 0.13) | Verdict |
|---|---|---:|---:|---|
| `PF_SEARCH_SPLIT=all` | #376 | **+5.56%** | -0.09 | confirmed |
| `PF_ROUTER_SPLIT=1` | #376 | **+2.06%** | 0.00 | confirmed |
| `PF_W2_COMBINE=1` | #369 | **+1.03%** | +0.02 | confirmed |
| `PF_MHC_STORES=1` | #370 | **+0.36%** | -0.01 | confirmed |
| `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` | #381 | -0.08% | **-0.71** | confirmed |
| `DRAFT_TOPK=1` | #371 | -0.01% | **-0.53** | confirmed |
| `L2PF_X_MB=9` | #364 | +0.09% | **-0.38** | confirmed |
| `FRONT_SPLIT=mhc,wkv` | #366 | -0.05% | -0.29 | probably, not certain |
| `PACK12=both` | #367 | +0.09% | -0.27 | probably, not certain |
| `BUS_PIECES=4 BUS_LEAD_US=18` | #375 | -0.10% | -0.26 | probably, not certain |
| `L2PF_O_LATE=1 REINDEX_FIRST=1` | #374 | -0.03% | -0.12 | no clear gain |
| `GAP=1` | #365 | +0.01% | -0.06 | no clear gain |
| `CHOOSE=par` | #371 | +0.02% | +0.11 | no gain |
| `BUS_PREFETCH=mhc L2PF_O_PACE_GBPS=135` | #375 | -0.18% | **+0.52** | slower |

- **The error for writing is large** because settings change each other's effect. Equal starts differ by only about 0.05 to 0.1 ms. Allowing for one such pair (`GAP` with the `L2PF` group) moves `FRONT_SPLIT` to -0.11 and `PACK12` to -0.45, so those two need starts of their own. `FRONT_SPLIT=mhc` with `PACK12=both` leaves the 12-bit mixers mostly unused.
- **`0177` (#368)** has no switch. Two images, four starts (with, without, without, with): 38.01 and 38.11 against 38.72 and 38.65 ms a round, -0.63 ms.
- **Several writers, two starts each:** #371 +1.0% with two and +2.2% with four; #364 +0.9% and +1.3%.
- **Everything on against everything off,** one start each: one writer 63.8 against 60.1 tokens/s, two 47.0 against 44.3 each, four 31.4 against 30.1 each; prompt 3,109 against 2,847 tokens/s.
- **Full checks with everything on:** 23 of 23 greedy cases equal, tool call, one fact in 194,871 tokens. "concurrent == solo" fails with 5 of 8 equal, as on `main`.
- **`0151` (#339) and prompts:** no effect in four starts. Two starts of the same image differed by up to 2.3% in prompt speed. The slowdown another user saw came from the 4K workspace being freed after every prompt.

## Each setting alone (December 30, 2026 UTC)

The same image, everything off except one setting. Two starts for each, four with everything off, in turn. All 10 replies were equal in every start. Raw data: `data/main-alone-18-starts-20261230.csv`.

| Alone | Writing, ms a round | One writer | PR | Verdict |
|---|---:|---:|---|---|
| `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` | **-0.90** | +2.4% | #381 | clear |
| `BUS_PIECES=4 BUS_LEAD_US=18` | **-0.68** | +1.8% | #375 | clear |
| `DRAFT_TOPK=1` | **-0.52** | +1.4% | #371 | clear |
| `L2PF_O_LATE=1 REINDEX_FIRST=1` | **-0.27** | +0.7% | #374 | clear |
| `GAP=1` | **-0.13** | +0.4% | #365 | small, all starts faster |
| `FRONT_SPLIT=mhc,wkv` | -0.09 | +0.2% | #366 | no larger than the spread of equal starts |
| `PACK12=both` | -0.04 | +0.1% | #367 | none |

- **Four equal starts spread over 0.10 ms** (38.05 to 38.16).
- **Several writers:** `DRAFT_TOPK` +1.8% with two (both starts faster); the `L2PF` values +0.9% with two. With four writers equal starts gave 30.06 and 31.14 tokens/s, so nothing below 4% can be told apart from two starts.
- **The gains do not add up.** From the 24 mixed starts (`python3 -IB data/main_24_pairs.py`, 6 starts a cell): the `L2PF` values take about 0.8 ms without `L2PF_X_MB=9` and 0.6 with it; for `BUS_PIECES` this estimate gave 0.1 ms on top of the `L2PF` values, which was wrong: measured directly it is 0.57 ms, see the next section.
- **Taken out:** `CHOOSE=par` from #371 (no gain), `BUS_PREFETCH` and `L2PF_O_PACE_GBPS` from #375 (slower).

## All together (December 30, 2026 UTC)

The set: `L2PF_X_MB=9 L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6 DRAFT_TOPK=1 GAP=1 L2PF_O_LATE=1 REINDEX_FIRST=1 PF_W2_COMBINE=1 PF_MHC_STORES=1 PF_SEARCH_SPLIT=all PF_ROUTER_SPLIT=1`. Two starts for each column, all 10 replies with one writer equal in every start. `python3 -IB data/main_together.py` recomputes this from `data/main-together-20261230.csv`.

| On `main` | Everything off | The set | The set + `BUS_PIECES=4 BUS_LEAD_US=18` |
|---|---:|---:|---:|
| 1 writer, tokens/s | 60.31 | 62.34 (+3.4%) | **63.33 (+5.0%)** |
| 2 writers, tokens/s each | 44.73 | 46.37 (+3.7%) | 46.74 (+4.5%) |
| 4 writers, tokens/s each | 30.54 | 31.14 (+2.0%) | 31.43 (+2.9%) |
| 96K prompt, tokens/s | 2,858 | 3,125 (+9.4%) | 3,125 (+9.4%) |
| 1 writer, ms a round | 38.10 | 36.86 | **36.28** |

- **#368 (`0177`)** has no switch and was active in every column. Its 0.6 ms a round comes on top.
- **`L2PF_O_LATE` with `REINDEX_FIRST`** brings 0.12 ms in the last column (one start without them: 36.40 ms), 0.27 alone.
- **Checks:** both sets give 23 of 23 sequential greedy replies of `main`, a tool call and one fact in 194,871 tokens.
- **Simultaneous greedy requests have two possible sets of replies on `main`.** Four starts gave one (the earlier `main` image with `0182` off and on, all patches on, the set with `BUS_PIECES`), three the other (everything off, the set twice). So a difference in "burst and solo" between two single starts says nothing about a setting.

**Next:** the three `L2PF` values one by one; a GPU check of the bytes of `FRONT_SPLIT`'s kernels; why simultaneous greedy requests have two outcomes.
