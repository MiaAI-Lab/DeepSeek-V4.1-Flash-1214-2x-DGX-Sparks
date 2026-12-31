# New defaults for the L2 prefetch: 0.9 ms less a round with one writer

On December 30, 2026 UTC, `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` instead of `150`, `11` and `16` took **0.90 ms less a round** with one writer on two DGX Sparks: 60.3 to 61.7 tokens/s (+2.4%). All 10 replies had the same tokens and rounds in every start.

| Writers | Starts, old and new | Old values, tokens/s each | New values, tokens/s each | Change | ms a round |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 and 2 | 60.27 | **61.72** | **+2.4%** | **-0.90** |
| 2 | 2 and 2 | 44.69 | 45.08 | +0.9% | -1.08 |
| 4 | 2 and 2 | 30.60 | 30.81 | +0.7% | -0.27 |

**Only the gain with one writer is clear.** There, both starts with the new values were faster than all four with the old ones. With two and four writers the starts differ too much to tell (30.06 and 31.14 tokens/s in two equal starts with four writers); they show no loss.

Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`. The starts with the old and the new values took turns.

**Together with #364** (`L2PF_X_MB=9`) the gains do not fully add up. In 24 starts with 14 settings mixed, the new values took about 0.6 ms less on top of `L2PF_X_MB=9`, and about 0.8 ms without it. That is an estimate from 6 starts for each combination. `python3 -IB on_main.py` prints the average effect of all 14 settings from `starts-on-main.csv`.

## Setup

- Two GB10 (SM121), TP2. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`, `L2PF_X_MB=16`.
- One image: `main` with ten open patches (`0174`, `0175`, `0177` to `0180`, `0182` to `0185`), all switched off. `0177` has no switch and was active in every start.
- A cached prompt of about 96K tokens, temperature 1, `top_k` 20, replies of 192 tokens, a fixed seed for each reply and a fixed table of draft costs. 10 replies with one writer, 7 groups of simultaneous replies with several.

## Limits

- The three values were only measured together.
- One benchmark text, one prompt length, one pair of Sparks. With several writers the replies are not compared, because they change from start to start with the old values too.
