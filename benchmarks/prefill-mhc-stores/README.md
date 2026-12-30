# PF_MHC_STORES: cold prompts 0.3% faster

On December 28, 2026 UTC, a cold prompt of 96K tokens was read **0.31% slower without `PF_MHC_STORES`** than with it, on two DGX Sparks. The replies were the same.

## On `main`

Measured on December 29 and 30, 2026 UTC. Run `python3 -IB on_main.py` in this folder to recompute the numbers from `starts-on-main.csv`; it prints all 14 settings.

| On `main`, 96K prompt | Without it, tokens/s | With it, tokens/s | Change |
|---|---:|---:|---:|
| **`PF_MHC_STORES=1`** | 2,978.0 | **2,988.6** | **+0.36%** |

12 starts with it and 12 without. The standard error is 0.07 percentage points. All 10 sampled replies had the same tokens and rounds in all 24 starts.

The engine was `main` with my ten open patches (`0174`, `0175`, `0177` to `0180`, `0182` to `0185`) in one image. Each of the 14 settings was on in 12 of the 24 starts and off in 12, and any two were on together in 6, so the others cancel out. This patch was not started alone.

One cold prompt of 95,855 tokens and 10 replies a start, a fixed table of draft costs, otherwise the setup below.

## On our own build

Run `python3 -IB reproduce.py` in this folder to recompute the tables from `prompts.csv`.

**All three prompt patches together**, four fresh starts in the order off, on, on, off: **+1.41%**.

**Each patch on its own**, by switching one off:

| Start | `PF_W2_COMBINE` | `PF_MHC_STORES` | `PF_GM32` | 96K prompt, tokens/s |
|---|---|---|---|---:|
| A1 | off | off | off | 2,915.4 |
| B1 | on | on | on | 2,956.4 |
| B2 | on | on | on | 2,956.5 |
| A2 | off | off | off | 2,915.4 |

The second table:

| Start | `PF_W2_COMBINE` | `PF_MHC_STORES` | `PF_GM32` | 96K prompt, tokens/s |
|---|---|---|---|---:|
| C1 | on | on | on | 2,945.8 |
| C2 | on | on | on | 2,946.5 |
| W | **off** | on | on | 2,911.6 |
| M | on | **off** | on | 2,937.0 |

Without `PF_W2_COMBINE` a prompt is read 1.17% slower, without `PF_MHC_STORES` 0.31% slower. Together that is close to the 1.41% above. `PF_GM32` (`0176`) acts only on prompt pieces of up to 128 rows and showed no gain on these prompts.

## Same output

- Each patch alone: 23 of 23 sequential greedy cases equal, with drafts on.
- C1, C2, W and M: 11 of 11 sampled replies have the same tokens and the same number of rounds.

## Setup

- Two GB10 (SM121), TP2, dual-port 200 Gb/s RoCE. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- Cold prompts of about 95,900 tokens, nothing in the cache: four in each of A1, B1, B2 and A2, one in each of C1, C2, W and M.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316 and further patches that are not in `main`. Within each table only the settings shown differ. The two tables come from two builds with different decode settings, so compare only within a table.

## Limits

- One start without the setting, against two with it that lay 0.02% apart. Starts with other decode settings spread over about 0.3%, so this small gain deserves a repeat.
- One benchmark text, one prompt length, one pair of Sparks.
- The measured engine had this patch in our own series. The form in this repository compiles to the same GPU code but was not started on Sparks yet.
