# Sampled drafts from the best `top_k` alone (`DRAFT_TOPK=1 CHOOSE=par`)

On December 29, 2026 UTC, the two settings together took **0.61 ms less a round** with one writer on two DGX Sparks: 58.6 to 59.5 tokens/s (+1.6%). All 11 replies of every start had the same tokens and the same number of rounds.

Run `python3 -IB reproduce.py` in this folder to recompute the numbers from `replies.csv`.

| Start, in this order | Setting | Tokens/s | ms a round |
|---|---|---:|---:|
| A1 | off | 58.58 | 38.86 |
| **B1** | **`DRAFT_TOPK=1 CHOOSE=par`** | **59.49** | **38.27** |
| **B2** | **`DRAFT_TOPK=1 CHOOSE=par`** | **59.52** | **38.24** |
| A2 | off | 58.57 | 38.86 |

Two equal starts lay at most 0.02 ms apart.

## Setup

- Two GB10 (SM121), TP2. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- The engine is this branch: `main` (`1035d44`) with patch `0182` and nothing else. All four starts use the same image.
- One writer on a cached prompt of 95,855 tokens, temperature 1, `top_k` 20, 11 replies of 192 tokens a start, a fixed seed for each reply.
- A fixed table of draft costs (`TF_DSV41_CALIB_FILE`), so that every start drafts alike. `scripts/config.sh` does not forward that setting, so one line was added to the test copy of the script.

## Limits

- The two settings were only measured together.
- Two starts each, one benchmark text, one writer, one pair of Sparks.
- Only requests with a temperature above 0 can gain. `DRAFT_TOPK=1` also needs a `top_k` of 1 to 64 and no `min_p`.
- `main` throws away the drafts that the GPU starts for a request with `top_k` and drafts again; #334 changes that. The gain together with #334 was not measured.
