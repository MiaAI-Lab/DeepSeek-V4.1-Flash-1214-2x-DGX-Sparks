# BUS_PIECES: 0.68 ms less a round on `main`

## Alone on `main`

Measured on December 30, 2026 UTC. Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`.

| | Starts | tokens/s | ms a round, each start | Average |
|---|---:|---:|---|---:|
| off | 4 | 60.27 | 38.16, 38.15, 38.12, 38.05 | 38.12 |
| **`BUS_PIECES=4 BUS_LEAD_US=18`** | 2 | **61.37** | 37.47, 37.41 | **37.44** |

All 10 replies had the same tokens and rounds in every start. `main` with my ten open patches in one image, everything off except this setting. One writer, a 96K prompt, 10 replies of 192 tokens a start. The starts with and without it took turns.

**On top of better `L2PF` values it gains less.** With `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` (a separate pull request) it took only about 0.1 ms less, against about 0.4 ms without them. That is an estimate from 24 starts with 14 settings mixed, 6 for each combination.

`BUS_PREFETCH=mhc` and `L2PF_O_PACE_GBPS=135` were part of this patch and are taken out: together they made a round 0.52 ms slower in 24 starts on `main` (standard error 0.13).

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
