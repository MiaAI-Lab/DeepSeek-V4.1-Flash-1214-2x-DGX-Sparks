# BUS_PIECES: 0.68 ms less a round on `main`

## Alone on `main`

Measured on December 30, 2026 UTC. Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`.

| | Starts | tokens/s | ms a round, each start | Average |
|---|---:|---:|---|---:|
| off | 4 | 60.27 | 38.16, 38.15, 38.12, 38.05 | 38.12 |
| **`BUS_PIECES=4 BUS_LEAD_US=18`** | 2 | **61.37** | 37.47, 37.41 | **37.44** |

All 10 replies had the same tokens and rounds in every start. `main` with my ten open patches in one image, everything off except this setting. One writer, a 96K prompt, 10 replies of 192 tokens a start. The starts with and without it took turns.

**On top of the other settings it gains 0.57 ms less a round,** see the next section.

`BUS_PREFETCH=mhc` and `L2PF_O_PACE_GBPS=135` were part of this patch and are taken out: together they made a round 0.52 ms slower in 24 starts on `main` (standard error 0.13).

## Together with the other settings, on `main`

Measured on December 30, 2026 UTC. Run `python3 -IB together.py` in this folder to recompute the table from `together-on-main.csv`.

| On `main` | Everything off | The set | The set + `BUS_PIECES` |
|---|---:|---:|---:|
| 1 writer, tokens/s | 60.31 | 62.34 (+3.4%) | **63.33 (+5.0%)** |
| 2 writers, tokens/s each | 44.73 | 46.37 (+3.7%) | 46.74 (+4.5%) |
| 4 writers, tokens/s each | 30.54 | 31.14 (+2.0%) | 31.43 (+2.9%) |
| 96K prompt, tokens/s | 2,858 | 3,125 (+9.4%) | 3,125 (+9.4%) |
| 1 writer, ms a round | 38.10 | 36.86 | **36.28** |

Two starts for each column, in turn. With one writer all 10 replies had the same tokens and rounds in every start. **The set** is the settings of my open pull requests that are ready: `L2PF_X_MB=9` (#364), `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` (#381), `DRAFT_TOPK=1` (#371), `GAP=1` (#365), `L2PF_O_LATE=1 REINDEX_FIRST=1` (#374), `PF_W2_COMBINE=1` (#369), `PF_MHC_STORES=1` (#370) and `PF_SEARCH_SPLIT=all PF_ROUTER_SPLIT=1` (#376). `BUS_PIECES=4 BUS_LEAD_US=18` is #375. The CPU fix of #368 has no switch and was active in every start, so its gain is not in the table.

With two and four writers the difference that `BUS_PIECES` makes is too small to be sure of from two starts. One more start of the last column without `L2PF_O_LATE` and `REINDEX_FIRST` took 36.40 ms a round.

With the set and `BUS_PIECES`, 23 of 23 sequential greedy cases equal `main`, a tool call works, and one fact in 194,871 tokens is found. `validate.py` passes 7 of 8 checks; the eighth, "concurrent == solo", fails on `main` too. Greedy requests sent at the same time have two possible sets of replies. Both occurred with everything off, so this comes from `main` and not from the settings.

## Before, on our own build

On December 28 and 29, 2026 UTC, `BUS_PIECES=4 BUS_LEAD_US=18` alone took **0.29 ms less a round** with one writer on two DGX Sparks. A set of all the settings took 0.35 ms less. All 10 replies of every start had the same tokens and the same number of rounds.

Run `python3 -IB reproduce.py` in this folder to recompute the numbers from `replies.csv`.

**One by one**, against five starts with everything off (33.06 ms on average, 32.96 to 33.15):

| Start | Setting | Difference, ms a round |
|---|---|---:|
| **D4** | **`BUS_PIECES=4 BUS_LEAD_US=18`** | **-0.29** |
| D2 | `BUS_PREFETCH=mhc` | +0.11 |
| D3 | `L2PF_O_PACE_GBPS=135` | +0.01 |
| D1 | `L2PF_PACE_GBPS=200 L2PF_X_MB=12` (both already in `main`) | -0.18 |
| D5, D6 | D1 + D2 + D3 and `L2PF_F_MB=10.75` | -0.38, -0.48 |

**As a set**, on a later build, against three starts with everything off (32.42 ms on average, 32.37 to 32.45):

| Start | Setting | Difference, ms a round |
|---|---|---:|
| B1 | D1 + D2 + D3 and `L2PF_F_MB=10.75` | -0.31 |
| **B2** | **the same with `BUS_PIECES=4 BUS_LEAD_US=18`** | **-0.35** |

- `BUS_PREFETCH=mhc` and `L2PF_O_PACE_GBPS=135` gain nothing alone. Together with the existing settings of D1 they did.
- On top of that set, `BUS_PIECES` added only 0.04 ms, which is within the noise. So `BUS_PIECES` and the set are two ways to about the same gain.

## Setup

- Two GB10 (SM121), TP2. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- One writer on a cached prompt of about 96K tokens, temperature 1, `top_k` 20, 10 replies of 192 tokens a start, a fixed seed for each reply.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316 and further patches that are not in `main`.
- With everything off, the starts used `L2PF_X_MB=9` and `L2PF_O_MB=6`. The recipe's defaults are 16 and 16.
- The five starts with everything off ran up to three hours before the starts they are compared with; those of the second table ran in the same session, before, between and after.

## Limits

- One start for each row, except D5 and D6, which are two starts of the same setting.
- One benchmark text, one writer, one pair of Sparks.
