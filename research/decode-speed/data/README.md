# Measurements

All from one pair of DGX Sparks. No prompts, replies or token ids are included, only counts, times and hashes.

| File | What it is |
|---|---|
| `requests.csv`, `batches.csv` | Every request of the eight starts behind the baseline, 27 December. `W1/1` is one writer: three seeded replies of 192 tokens, 254 rounds, 495 drafts, 319 accepted per start |
| `baseline-env.rank0`, `.rank1` | The environment of those starts |
| `fixed-p6.json`, `fixed-p4.json` | Cost tables of the depth rule: verification by rows, draft pass. Six and four slots, a text of 220 tokens |
| `calib/` | 16 older cost tables, 20 and 21 December |
| `accept-20261222.jsonl.gz` | Decisions of the draft policy in an older build: confidences, depths, accepted rows, times. For long single-writer rounds take one window, a start past 90,000 tokens and a drafted commit: 1,854 rounds |
| `phases-20261220.json` | Host timers per phase, 20 December |
| `profile-139-prof.json`, `profile-188a-pm.json` | GPU time per launch site. **Prompts only**: for decoding see `reports/decode-trace` |
| `energy-20261227.csv` | GPU energy and power of the eight starts, made with `tools/energy.py`. Series under a minute are rough |
| `single-starts-20261228.csv` | **145 starts of 28 and 29 December, one line each:** image, settings that differ from the control, verdict of our script, effect. Mostly one start per setting, so a hint and not proof. `PARKED` means no difference seen |
| `replies-20261229.csv` | Tokens, rounds and time of every reply behind `RESULTS-2026-12-29.md` |
| `best8.env` | Settings of the fastest set of the research build |
| `main-*.csv`, `main_*.py` | Measurements on `main` and the scripts that make the tables of `RESULTS-MAIN-2026-12-29.md` |
| `emc_estimate.py` | The first simulation of maximal coupling. Its distributions are made up and its weights add up to 1.009; the scripts in `reports/emc-a` replace it |
| `baseline-host-tests.txt` | Host tests of the unchanged engine, with the 11 that fail there |
| `extract_weights.py` | Makes the two inputs below from your copy of the model |

## Running the scripts

Python 3.9 or newer with `numpy`; `scipy` for `emc_rules.py` and `tokenizers` for the text statistics.

```bash
gunzip -k data/accept-20261222.jsonl.gz
python3 data/extract_weights.py MODEL_DIR      # only for scripts that read weights
cd reports/link && python3 candidates.py       # the output should equal candidates.txt
```

- `bytes.py`, `exact_check.py`, `router_two_step.py`, `ledger.py`, `layouts.py`, `routes.py` and `measure.py` need the extracted weights.
- `token_cache.py`, `tokens.py`, `measure.py` and `verify_numbers.py` also count tokens in texts. We used working notes and the engine's Zig source, which are not included, so your numbers will differ. Put `*.md` files into
  `data/texts/` and an engine checkout into `engine/`.
- Before publishing we ran the scripts from this folder. Those with a saved output gave the same output again, except `tokens.py`, which used a selection of our notes, and `emc_rules.py`, which we did not run again.
- `expert_bench.py` read raw benchmark logs that are not included; its output is.
