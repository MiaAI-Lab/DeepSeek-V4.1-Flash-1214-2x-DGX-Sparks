# Prompt segments that share one read of the experts' weights

Patches `0213` and `0214`, January 1, 2027, two DGX Sparks. With `PREFILL_FAST=1` and the default `PREFILL_PIECES=1`, prompts were read one 2,048-row segment at a time, so `PF_PAIR` never found a second segment to pair with. Now a prompt that is read alone takes 2 segments a round (default), or up to 4 with `PF_SEGMENTS=4`.

## Results

Cold prompts, tokens a second: the median of the runs' medians, and the change against the unpatched engine. The number of runs is in brackets; every run is a fresh start of both ranks.

| Prompt | Unpatched | 2 segments | 4 segments |
|---|---:|---:|---:|
| 2K | 2,393 [9] | 2,399 (+0%) [2] | 2,350 (-2%) [2] |
| 8K | 3,156 [9] | 3,449 (+9%) [2] | 3,817 (+21%) [2] |
| 32K | 3,497 [11] | 4,045 (+16%) [2] | 4,396 (+26%) [2] |
| 128K | 3,524 [7] | 4,114 (+17%) [2] | 4,429 (+26%) [2] |
| code 32K | 3,446 [4] | 3,974 (+15%) [2] | 4,258 (+24%) [2] |
| Russian 11K | 3,130 [4] | 3,583 (+14%) [2] | 3,664 (+17%) [2] |
| random 32K | 4,320 [4] | 4,566 (+6%) [2] | 4,624 (+7%) [2] |
| random 128K | 4,384 [3] | 4,626 (+6%) [2] | 4,638 (+6%) [2] |

- Random words, as `tools/needle.py` and `tools/bench.py` send them, gain least. They reach fewer experts, so the unpatched engine already reads them faster than real text and there is less to share.
- At 2K there is nothing to pair, and the differences are noise.

| | Unpatched | 2 segments | 4 segments |
|---|---:|---:|---:|
| First token of a short request sent while a 43K prompt is read, median / worst | 1.52 / 1.73 s | 1.42 / 2.02 s | 1.98 / 2.89 s |
| Memory available after the start, rank 0 / rank 1, GiB | 6.4 / 8.3 | 6.4 / 8.2 | 5.5 / 7.3 |
| Writing alone, tokens/s: code / prose / Russian | 103.3 / 54.2 / 66.8 | 103.3 / 54.5 / 66.8 | 103.0 / 54.6 / 66.7 |
| Three writers beside a 30K prompt, tokens/s each, longest pause | 32.8 / 20.4 / 20.3, 0.39 s | not measured | 32.5 / 20.1 / 20.3, 0.39 s |
| That 30K prompt, tokens/s | 1,140 | not measured | 1,138 |

A short request waits for the piece that is being read, which is longer with 4 segments. That is the price of `PF_SEGMENTS=4`, and why 2 is the default.

## Twenty languages

English and Russian are two of many, so the same test was run in the 20 most spoken languages of Ethnologue 2026 that have a text at hand. Nigerian Pidgin, Egyptian Arabic and Hausa have none; Turkish, Tagalog and Tamil, which come later in the list, take their places. The text is the same 3,258 messages in every language: the translations inside Google Chrome. Cold prompts of 32K tokens, tokens a second. The number of requests is in brackets: 3 runs of 2 requests each, without those that had another client's request next to them.

| Language | Unpatched | 2 segments | 4 segments |
|---|---:|---:|---:|
| English | 3,539 [3] | 4,051 (+14%) [3] | 4,303 (+22%) [3] |
| Chinese | 3,531 [5] | 4,106 (+16%) [4] | 4,193 (+19%) [5] |
| Hindi | 3,648 [5] | 4,180 (+15%) [3] | 4,426 (+21%) [6] |
| Spanish | 3,582 [4] | 4,079 (+14%) [5] | 4,378 (+22%) [5] |
| Arabic | 3,630 [3] | 4,094 (+13%) [4] | 4,316 (+19%) [5] |
| French | 3,599 [3] | 4,080 (+13%) [4] | 4,436 (+23%) [4] |
| Bengali | 3,634 [4] | 4,081 (+12%) [5] | 4,424 (+22%) [3] |
| Portuguese | 3,607 [6] | 4,111 (+14%) [5] | 4,433 (+23%) [5] |
| Indonesian | 3,563 [5] | 4,105 (+15%) [5] | 4,360 (+22%) [4] |
| Urdu | 3,654 [5] | 4,124 (+13%) [5] | 4,457 (+22%) [4] |
| Russian | 3,574 [4] | 4,071 (+14%) [4] | 4,370 (+22%) [6] |
| German | 3,607 [2] | 4,127 (+14%) [4] | 4,414 (+22%) [6] |
| Japanese | 3,594 [3] | 4,079 (+13%) [4] | 4,330 (+20%) [5] |
| Marathi | 3,686 [5] | 4,132 (+12%) [4] | 4,485 (+22%) [4] |
| Vietnamese | 3,599 [6] | 4,066 (+13%) [5] | 4,389 (+22%) [4] |
| Telugu | 3,674 [5] | 4,127 (+12%) [5] | 4,427 (+21%) [4] |
| Swahili | 3,685 [4] | 4,116 (+12%) [5] | 4,414 (+20%) [4] |
| Turkish | 3,619 [4] | 4,085 (+13%) [5] | 4,414 (+22%) [4] |
| Tagalog | 3,637 [4] | 4,156 (+14%) [4] | 4,447 (+22%) [5] |
| Tamil | 3,660 [4] | 4,131 (+13%) [4] | 4,452 (+22%) [6] |

- Every language gains: +12 to +16% with 2 segments, +19 to +23% with 4. The slowest request of the patched engine against the fastest of the unpatched one is still +7% and +6%.
- The gain with 4 segments is smaller than on the English documents above. These are short messages from a user interface, not prose.
- **Writing** a 300-token story: the medians of the languages move between -2.5% and +1.4% with 2 segments, and between -2.2% and +4.0% with 4. With one or two requests for each language that is noise.
- **Replies** with `DRAFTS=0`: 16K tokens retold in 200, greedy. With 4 segments 19 languages could be compared and all 19 have the same text as the unpatched engine; English could not, because another client's request ran next to each of its replies, and it is covered by the 15 prompts below. With 2 segments 14 languages could be compared, and all 14 are the same.
- The patched engine was built again for this test from the patches in this directory's branch. The unpatched side is 3 runs of the everyday engine: one on the server as it stood, two after a restart. One of those two (`base-0`) had `PF_SEGMENTS=4` set by mistake, which that engine does not know and ignores.

`languages.csv` has every request, `languages.py` repeats the test on a running server. In `languages.csv`, replies with `drafts` 1 and 0 come from runs with different calibration files, so they say nothing about whether drafted replies equal plain ones.

## Replies do not change

With `DRAFTS=0`, greedy replies of 200 tokens to 15 prompts of 3K–55K tokens have the same text on the unpatched engine (2 runs) and with `PF_SEGMENTS=4`. 12 of the 15 were compared on the published build and the other 3 on the build without `0213`, where all 15 match across 2 runs; `0213` only moves threads to other CPUs. Replies that ran beside another client's request are left out, because company changes how a prompt is cut: that happens to the unpatched engine too. With drafts on, a few of these replies differ from run to run on the unpatched engine itself, so they cannot be used for this check.

`tools/smoke.py`, `tools/toolcheck.py`, `tools/needle.py short` / `long` (23,634 and 194,871 tokens) and `tools/prefill_yield_check.py` pass with `PF_SEGMENTS=4`.

Engine tests on the host (`test-dsv41-kv`, `-env-host`, `-startup-env-host`, `-forward`, `-cuda-host`, `-prompt-split-host`, `-prefill-contract-host`, `-engram-alloc`, `-serve-host`, `test-tp`): the planner's new test passes, and the same 14 tests fail with and without the patches on my aarch64 build host.

## 0213 matters only together with 0214

The bulk Engram readers (`ENGRAM_BULK=16`) inherited the plan thread's one-CPU pin. Moving them away changes nothing at one segment a round: 3,484–3,509 tokens/s at 32K, inside the unpatched range. At 4 segments it decides the result:

| Prompt | Unpatched | 4 segments, 0214 alone | 4 segments, both |
|---|---:|---:|---:|
| 8K | 3,156 [9] | 3,638 (+15%) [4] | 3,817 (+21%) [2] |
| 32K | 3,497 [11] | 4,114 (+18%) [4] | 4,396 (+26%) [2] |
| 128K | 3,524 [7] | 4,271 (+21%) [4] | 4,429 (+26%) [2] |
| code 32K | 3,446 [4] | 3,949 (+15%) [3] | 4,258 (+24%) [2] |
| Russian 11K | 3,130 [4] | 3,500 (+12%) [3] | 3,664 (+17%) [2] |
| random 32K | 4,320 [4] | 4,054 (-6%) [3] | 4,624 (+7%) [2] |
| random 128K | 4,384 [3] | 4,158 (-5%) [3] | 4,638 (+6%) [2] |

## What did not help

One run each on the unpatched engine:

| Setting | Result |
|---|---|
| `ENGRAM_BULK=64` | no change |
| `GM_AHEAD=1` | 32K +2.4%, writing unchanged |
| `ENGRAM_X8=1` | prompts unchanged, writing about +2% |
| `BUS_PIECES=8` | writing +2.3 to +2.7% |
| `L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6` | no change |
| `PREFILL_DECODE_ROWS=1024` / `2048` | a prompt beside writers +11% / +21%, but their longest pause grows from 0.37 to 0.51 / 0.81 s |

## Reproduce

- Recipe v1.7.2 (`308cad0`), TensorFold `83b5b7f1`, GB10, driver 580.178.04, kernel 7.0.0-1025-nvidia, Ubuntu 24.04.5, HCA firmware 28.50.1002.
- Settings: the recipe's defaults with `PREFILL_FAST=1`.
- "Unpatched" is this pair's everyday engine, v1.7.2 with four server patches from open pull requests. The run `clean` is plain v1.7.2, and it reads and writes at the same speed.
- `samples.csv` has every request behind the tables of prompts and waiting. It was recorded with a longer private script on the same kinds of text. `measure.py` is its portable form and sends comparable requests to a running server: `PORT=8888 python3 benchmarks/prefill-segments/measure.py LABEL`.
- The pair was not isolated: 2–4 short requests from another client arrived during each run. Medians are used for that reason.
