# L2PF_O_LATE and REINDEX_FIRST: 0.15 ms less a round in one start

On December 29, 2026 UTC, `L2PF_O_LATE=1 REINDEX_FIRST=1` took **0.15 ms less a round** (31.72 instead of 31.87 ms) with one writer on two DGX Sparks. All 10 replies had the same tokens and the same number of rounds.

That was one start, between two starts without the settings, on our own build. The measurement on `main` is below.

Run `python3 -IB reproduce.py` in this folder to recompute the numbers from `replies.csv`.

| Start | Setting | ms a round |
|---|---|---:|
| A1 | off | 31.85 |
| **B** | **`L2PF_O_LATE=1 REINDEX_FIRST=1`** | **31.72** |
| A2 | off | 31.89 |

## Alone on `main`

Measured on December 30, 2026 UTC: `L2PF_O_LATE=1 REINDEX_FIRST=1` took 0.27 ms less a round (+0.7%). **A clear gain.** Both starts with it were faster than all four without it. Run `python3 -IB on_main_alone.py` in this folder to recompute the table from `on-main-alone.csv`.

| | Starts | tokens/s | ms a round, each start | Average |
|---|---:|---:|---|---:|
| off | 4 | 60.27 | 38.16, 38.15, 38.12, 38.05 | 38.12 |
| **`L2PF_O_LATE=1 REINDEX_FIRST=1`** | 2 | **60.70** | 37.83, 37.87 | **37.85** |

All 10 replies had the same tokens and rounds in every start. `main` with my ten open patches in one image, everything off except this setting. One writer, a 96K prompt, 10 replies of 192 tokens a start. The starts with and without it took turns.

## Setup

- Two GB10 (SM121), TP2. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- One writer on a cached prompt of about 96K tokens, temperature 1, `top_k` 20, 10 replies of 192 tokens a start, a fixed seed for each reply.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316 and further patches that are not in `main`.
- All three starts also had the settings of patch `0185` on, among them a clock pace of 135 GB/s for this prefetch (`L2PF_O_PACE_GBPS=135`), and `L2PF_O_MB=6`. `0185` is not in `main` and not in this patch. The recipe's default for `L2PF_O_MB` is 16.

## Limits

- Without that pace, the late prefetch asks for all its bytes at once. That is how it ran on `main`.
- The two settings were only measured together.
- Contexts too short to search cannot gain.
