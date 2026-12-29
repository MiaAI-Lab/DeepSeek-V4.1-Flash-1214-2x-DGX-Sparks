# A smaller L2 prefetch budget at site `.x`: 9 MiB instead of 16

On December 28, 2026 UTC, `L2PF_X_MB=9` took **0.44 to 0.48 ms less a round** than the old default of 16 with one writer on two DGX Sparks: 65.0 to 65.9 tokens/s (+1.3%). All 50 replies had the same tokens and
the same number of rounds. The setting only changes what is fetched into the L2 cache ahead of use, never a value.

## Results

Run `python3 -IB reproduce.py` in this folder to recompute both tables from `replies.csv`. Each row is one fresh start of both ranks and 50 replies of 192 tokens. Every reply is compared with the same reply of the control.

The recipe's settings:

| Start | `L2PF_X_MB` | tokens/s | ms a round against A1 | Equal replies |
|---|---:|---:|---:|---:|
| A1 | 16 | 64.97 | | |
| B1 | 9 | 65.86 | -0.475 | 50/50 |
| A2 | 16 | 65.04 | -0.039 | 50/50 |

A sweep on a faster build (ten more exact switches and three opt-in prompt patches, the same in every row):

| Start | `L2PF_X_MB` | tokens/s | ms a round against S9 | Equal replies |
|---|---:|---:|---:|---:|
| S5 | 5 | 67.22 | +0.279 | 50/50 |
| S7 | 7 | 67.60 | +0.089 | 50/50 |
| S9 | 9 | 67.78 | | |
| S11 | 11 | 67.80 | -0.009 | 50/50 |

9 and 11 are equal within the noise. 9 is the smaller of the two. The two controls lie 0.039 ms apart, so differences below about 0.05 ms mean nothing here.

## On `main`, with one, two and four writers

Measured on December 29, 2026 UTC. Run `python3 -IB on_main.py` in this folder to recompute the table from `on-main.csv`.

| Writers | Starts | `L2PF_X_MB=16`, tokens/s each | `L2PF_X_MB=9`, tokens/s each | Change | ms a round |
|---:|---|---:|---:|---:|---:|
| 1 | 3 and 2 | 59.25 | **59.82** | **+1.0%** | -0.37 |
| 2 | 2 and 2 | 43.91 | **44.29** | **+0.9%** | -0.55 |
| 4 | 2 and 2 | 30.15 | **30.52** | **+1.3%** | -0.35 |

Every start with the change was faster than every start without it, at each number of writers. With one writer all 10 replies had the same tokens and rounds in every start. With several writers the replies are not compared: they change from start to start on `main` too (2 of 7 groups equal between two starts without the change with two writers, 0 of 7 with four).

One image: `main` (`1035d44`) with patch `0182`, both of its settings off. One, two and four writers, 192 tokens a reply, 10 replies with one writer and 7 groups of simultaneous replies with several, a fixed table of draft costs. The settings are otherwise as below.

## Setup

- Two GB10 (SM121), TP2, dual-port 200 Gb/s RoCE. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- Recipe v1.6.1 (`1035d44`), TensorFold `83b5b7f1`, plus #316 and further patches that are not in `main`. Their switches were off in A1, A2 and B1.
- One writer on a cached context of 100K nominal tokens, temperature 1, `top_k` 20, a fixed seed for each reply, and a fixed table for the draft costs, so that every start drafts alike.

## Limits

- One start with 9 at the recipe's settings, one benchmark text, one pair of Sparks.
- The sweep over 5 to 11 MiB was run with one writer only.
- Energy was not different: 1.769 and 1.788 J a token for the controls, 1.768 with 9 (GPUs only, one reading about every 4 s).

The saved table of draft costs is keyed to this setting, so the first start after the change measures it again.

To go back, set `L2PF_X_MB=16` and restart both ranks.
