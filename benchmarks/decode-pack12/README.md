# Router gates and mHC mixers in 12 bits (`PACK12`)

On December 28, 2026 UTC, `PACK12=both` took **0.15 to 0.17 ms less a round** with one writer on two DGX Sparks: 67.8 to 68.1 tokens/s (+0.5%). `PACK12=router`, the router gates alone, took 0.10 to 0.12 ms less. All 50 replies of each start were the same token for token.

Run `python3 -IB reproduce.py` in this folder to recompute the table from `replies.csv`. Each row is one fresh start of both ranks. Every reply is compared with the same reply of a control. "Equal" means the same tokens and the same number of rounds.

| Start | Setting | tokens/s | ms a round against A1 | against A2 | Equal replies |
|---|---|---:|---:|---:|---:|
| A1 | off | 67.78 | | -0.021 | 50/50 |
| A2 | off | 67.74 | +0.021 | | 50/50 |
| B1 | `PACK12=router` | 67.99 | -0.101 | -0.122 | 50/50 |
| **B3** | **`PACK12=both`** | **68.09** | **-0.151** | **-0.171** | **50/50** |

The standard error of each difference is about 0.02 ms. Two starts of one setting lay 0.02 to 0.05 ms apart.

## Alone on `main`

Measured on December 30, 2026 UTC: `PACK12=both` took 0.04 ms less a round (+0.1%). **No gain that stands out from the noise.** Equal starts differ by up to 0.10 ms. On our own build it was 0.15 ms. Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`.

| | Starts | tokens/s | ms a round, each start | Average |
|---|---:|---:|---|---:|
| off | 4 | 60.27 | 38.16, 38.15, 38.12, 38.05 | 38.12 |
| **`PACK12=both`** | 2 | **60.33** | 38.07, 38.09 | **38.08** |

All 10 replies had the same tokens and rounds in every start. `main` with my ten open patches in one image, everything off except this setting. One writer, a 96K prompt, 10 replies of 192 tokens a start. The starts with and without it took turns.

## Setup

- Two GB10 (SM121), TP2, dual-port 200 Gb/s RoCE. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- One writer on a cached context of 100K nominal tokens, temperature 1, `top_k` 20, 50 replies of 192 tokens a start, a fixed seed for each reply, and a fixed table of draft costs, so that every start drafts alike.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316 and further patches that are not in `main`. The same faster settings were on in every start: `ENGRAM_X8=1`, `IX_WP_KERNEL=1`, `MHC_BOUND_WAITERS=1`, `ROUTER_MATCH=1`, `ATTN_WRITE_FEW=1`, `MARKOV_SNAKE=1`, `DRAFT_ATTN_SPLIT_ROWS=5`, the three `X3LD_EPI` settings of #328 (2, 1, 4), `L2PF_X_MB=9`, and three prompt patches. Expect other absolute speeds on `main`.

## Limits

- Measured when the setting was still a number: `router` was `1` and `both` was `3`. `replies.csv` keeps the numbers.
- The time that packing and reading back add to a start was not measured.
- **"Equal" means between starts that served the same requests before.** In another test, 17 of 50 replies differed between a start with 12 short requests first and one without, also without this patch. The cause is not known yet.
- **Energy:** no change shown. 1.750 J a token with the router's gates and 1.758 with both, against 1.733 and 1.757 for the controls (GPUs only, equal starts differ by about 1%).
- **Draft costs:** the saved table of draft costs is keyed to this setting. The first start with it measures a new table, and other costs can give other drafts. The runs here used one fixed table.
- One start with the setting on, one benchmark text, one writer, one pair of Sparks.
- The measured engine had an earlier form of this patch. The packers, the loader and the kernels are the same files; the launch code also handled router settings that `main` does not have. The form in this repository was not started on Sparks yet.
- `mhc` in `FRONT_SPLIT` (patch `0179`) reads the mixers in 16 bits, so it cannot be combined with `PACK12=mhc` or `both`.