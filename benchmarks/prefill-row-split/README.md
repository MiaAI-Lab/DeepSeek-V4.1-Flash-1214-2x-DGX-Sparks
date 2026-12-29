# PF_SEARCH_SPLIT and PF_ROUTER_SPLIT: cold prompts 6.9% faster

On December 29, 2026 UTC, `PF_SEARCH_SPLIT=all PF_ROUTER_SPLIT=1` read a cold prompt of 96K tokens **6.9% faster** on two DGX Sparks: 3,093 to 3,306 tokens/s. The replies were the same.

**This was measured on our own build, not on `main`.** The form in this repository has not been started on Sparks yet.

Run `python3 -IB reproduce.py` in this folder to recompute the numbers from `starts.csv`.

**24 starts**, each setting on in 12 of them and off in 12 (group `many`):

| Setting | With it, tokens/s | Without it, tokens/s | Difference |
|---|---:|---:|---:|
| **`PF_SEARCH_SPLIT=all`** | **3,287.5** (3,265 to 3,308) | 3,108.7 (3,090 to 3,129) | **+5.75%** |
| `PF_ROUTER_SPLIT=1` | 3,215.1 | 3,181.1 | +1.07% |

The slowest start with `PF_SEARCH_SPLIT=all` was faster than the fastest start without it.

**Four more starts** with a fixed set of other settings and `PF_ROUTER_SPLIT=1` in all of them, `PF_SEARCH_SPLIT` in the order off, all, all, off (group `pair`): 3,120.6, **3,291.7**, **3,299.0**, 3,109.9 tokens/s.

## Same output

- 24 starts: all sampled replies had the same tokens and the same number of rounds in every start.
- The four further starts: 50 of 50 sampled replies equal.
- With both settings on, 23 of 23 greedy cases, a tool call and a search for one fact in 194,871 tokens gave the expected results.

## Setup

- Two GB10 (SM121), TP2, dual-port 200 Gb/s RoCE. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- One cold prompt of 95,855 tokens a start, nothing in the cache.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316, #324, #321, #351 and further patches that are not in `main`.
- In the 24 starts, 18 other settings were also on in half of the starts, arranged so that any two settings are on together equally often. Their effects cancel out in the table.

## Limits

- One benchmark text, one prompt length, one pair of Sparks. `PF_SEARCH_SPLIT=stream` was not measured.
- `main` reads prompts more slowly than the measured build, so the gain there can differ.
