# Sampled drafts from the best `top_k` alone (`DRAFT_TOPK=1`)

## `DRAFT_TOPK=1` alone, on `main`

Measured on December 30, 2026 UTC. Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`.

| Writers | Starts, off and on | Off, tokens/s each | On, tokens/s each | Change | ms a round |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 and 2 | 60.27 | **61.10** | **+1.4%** | **-0.52** |
| 2 | 2 and 2 | 44.69 | **45.51** | **+1.8%** | -1.19 |
| 4 | 2 and 2 | 30.60 | 31.10 | +1.6% | -1.15 |

With one and two writers, both starts with it were faster than every start without it. With four writers that is not certain: one of the two starts without it was as fast (31.14 tokens/s, the other 30.06). With one writer all 10 replies had the same tokens and rounds in every start.

One image: `main` with ten open patches, everything off except this setting. The starts with and without it took turns.

## Before, with `CHOOSE=par`

**`CHOOSE=par` is no longer in the patch:** it showed no gain by itself. The starts below were measured while it was, with both settings on.

On December 29, 2026 UTC, the two settings together took **0.61 ms less a round** with one writer on two DGX Sparks: 58.6 to 59.5 tokens/s (+1.6%). All 11 replies of every start had the same tokens and the same number of rounds.

Run `python3 -IB reproduce.py` in this folder to recompute the numbers from `replies.csv`.

| Start, in this order | Setting | Tokens/s | ms a round |
|---|---|---:|---:|
| A1 | off | 58.58 | 38.86 |
| **B1** | **`DRAFT_TOPK=1 CHOOSE=par`** | **59.49** | **38.27** |
| **B2** | **`DRAFT_TOPK=1 CHOOSE=par`** | **59.52** | **38.24** |
| A2 | off | 58.57 | 38.86 |

Two equal starts lay at most 0.02 ms apart.

## On `main`, with one, two and four writers

Measured on December 29, 2026 UTC. Run `python3 -IB on_main.py` in this folder to recompute the table from `on-main.csv`.

| Writers | Starts | `off`, tokens/s each | `on`, tokens/s each | Change | ms a round |
|---:|---|---:|---:|---:|---:|
| 1 | 3 and 3 | 59.25 | **59.97** | **+1.2%** | -0.46 |
| 2 | 2 and 2 | 43.91 | **44.35** | **+1.0%** | -1.54 |
| 4 | 2 and 2 | 30.15 | **30.80** | **+2.2%** | -1.46 |

Every start with the change was faster than every start without it, at each number of writers. With one writer all 10 replies had the same tokens and rounds in every start. With several writers the replies are not compared: they change from start to start on `main` too (2 of 7 groups equal between two starts without the change with two writers, 0 of 7 with four).

One image: `main` (`1035d44`) with patch `0182`, the image of the starts above. One, two and four writers, 192 tokens a reply, 10 replies with one writer and 7 groups of simultaneous replies with several, a fixed table of draft costs. The settings are otherwise as below.

## Setup

- Two GB10 (SM121), TP2. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- The engine is this branch: `main` (`1035d44`) with patch `0182` and nothing else. All four starts use the same image.
- One writer on a cached prompt of 95,855 tokens, temperature 1, `top_k` 20, 11 replies of 192 tokens a start, a fixed seed for each reply.
- A fixed table of draft costs (`TF_DSV41_CALIB_FILE`), so that every start drafts alike. `scripts/config.sh` does not forward that setting, so one line was added to the test copy of the script.

## Limits

- One benchmark text, one pair of Sparks.
- Only requests with a temperature above 0 can gain. `DRAFT_TOPK=1` also needs a `top_k` of 1 to 64 and no `min_p`.
- `main` throws away the drafts that the GPU starts for a request with `top_k` and drafts again; #334 changes that. The gain together with #334 was not measured.
