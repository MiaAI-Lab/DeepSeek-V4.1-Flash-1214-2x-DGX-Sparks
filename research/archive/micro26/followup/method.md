> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

## Which code ran

* [Streamed search, #318](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/318) by hackenschere is at `9bdc31c`. The timed `stream_search.cu` and that PR have the same Git blob `948a887d70d958ff2e912f1d225d3838a7abb7ab`. The installation and restore checks in this follow-up run outside the inference loop. They receive no credit for faster inference.
* [Weight prefetch, #324](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/324) by ProprietaryLegal is at `49bc944`. The measured `x3gm3.cu` has Git blob `0d7f2a9d5a27b6abf08022844924c584f8501eec`. Its kernel changes match #324, adapted in the integration build from [PLI Labs' 0217](https://github.com/ProprietaryLegal/MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2/blob/e11724004f26c1e15cebb565368796c858b4a8b3/patches/engine/0217-dsv41-0217-expert-weights-ahead.patch). The weight-prefetch switch is an independent experiment and requires a build with that feature.
* The serving comparison used the same ARM64 integration image for every start, `tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a`, ID `sha256:efd73fd4cc6d67f74a04fb4d82dcf4fa03f3697dad06c337644c4a1d56efaafd`. TensorFold was `83b5b7f186570f74066f31454b43f499d54a8628`, patched tree `8fe87c159d9356ebe0e545c538cc83f1c9b56be5`. The recipe combined v1.6.1 with #316, #331, #334, #338, #339, #341, #342, #343, #344 and the test kernels. Exact rates are specific to this stack. This follow-up can be applied over #318 without weight prefetch.

## Repeat the experiment

Use two GB10s, TP2, SM121 and dual 200 Gb/s RoCE. The test pair used HCA firmware 28.45.4028, NVIDIA driver 580.159.03, Ubuntu 24.04.4 and kernel 6.17.0-1018-nvidia. Both ranks ran DERISKED 1214 EXL3 v3 2.9 bpw mul1 at `CONTEXT=1048576`, `POOL_TOKENS=1572864` shared, `PARALLEL=6`, vision on the worker, `SESSION_REWIND=0`, `EXPERT_TOPP=0.85`, `MHC_PROJ_DEFER=14`, `PREFILL_DECODE_ROWS=512`, `PF_DENSE_FP8=1`, `PF_MOE_FP8=0`, `PF_OVERLAP=0`, `ENGRAM_X8=0`, `PREFETCH_LATE=0` and `STREAM_RB=2`.

Use the same prepared weights read-only, clean test session directories per restart and two separate asset directories on each GPU. Start both from identical Triton assets. Verify the requested search mode by hashing the live files on both ranks before each launch. The manifest and six pairs of cubin hashes identify what actually ran. An environment flag alone is insufficient. For rollback, set `STREAM_SEARCH=0`, run preparation again, verify the restored hashes and restart both ranks.

| Arm | Search | GM_AHEAD |
|---|---|---:|
| A | Triton | 0 |
| S | CUDA | 0 |
| H | Triton | 1 |
| B | CUDA | 1 |

First start A0 and B0 with `DRAFTS=0` for correctness checks. For the timed runs use `DRAFTS=1`, `CALIB=zig` and the same fixed six-slot table mounted at `TF_DSV41_CALIB_FILE=/cache/fixed-p6.json` in both rank environments. This feature requires calibration file support in the engine and launcher. The control generated the table separately, `calib-zig-af16c865cd0c2fcf`, SHA-256 `b1c7dfca2e65be131bb4d3ae61063785c7f8493c66bfe9c9c5d4279a01c8bcc0`. It is specific to this setup.

Run **A1 B1 S1 H1 H2 S2 B2 A2**, with a fresh service on both GPUs every time. Wait for warmup and vision health, ensure no other clients, then run W1 before other requests. Keep the salt `factor27-cold4` across all eight starts. The earlier screen uses another salt and contributes no observations here.

1. For widths 1, 2 and 4, introduce only the new prefixes, in increasing index order starting from 0. Use `prose(int(100000 / 0.82), f"factor27-cold4/base100000/{i}")` from `tools/bench.py`, followed by two newlines and “Reply with OK.” Use the system message “You are a careful assistant.” Enable thinking and stream with usage throughout. Send each new prefix alone at temperature zero with four output tokens. Require zero cached tokens and measure the time from submission to the first nonempty delta other than role.
2. Keep the same conversation for each prefix with a fixed assistant turn “OK”. For repetitions 0, 1 and 2 append “Question {rep}: pick three words from the text above and explain at length how they could be connected in a story.” as a user turn. Send one request per active prefix simultaneously at temperature 1, top_k 20, seed equal to the repetition, and up to 192 tokens. Each repetition branches off the same assistant turn. This gives four cold reads and 21 writer requests per start.
3. Measure each writer's decode milliseconds per round and (output tokens − 1) per round. For aggregate streaming rate count deltas during the common interval from the latest first output to the earliest last output across the writers. Store the interval and count. Compare request hashes by writer count, repetition and actual prompt length, independent of completion order.
4. Run `tools/exact.py record` with `--like benchmarks/stream-search/like.json --streams 8`, the matching `--drafts off` or `--drafts on`, a label, URL and output file. Check all timed starts except S2 and H2. Use `tools/exact.py compare` both within each mode and across modes. Run `tools/validate.py`, `tools/toolcheck.py` and `tools/needle.py` on A0, B0, A1 and B1. Compare validation against saved A0 replies for B0 and A1, and B0 for B1.

Run `python3 -IB reproduce.py` in this directory to recompute rates and intervals without GPUs. The primary comparison is B versus A, using median uncached prompt tokens per second of client time to first output. Each bootstrap draw samples two starts per setting with replacement, then resamples within each selected start. Use 4,000 draws, seed 1, and the 2.5th and 97.5th percentiles. The reporting threshold requires the gain to exceed the larger absolute within-setting difference in restart medians, with the interval excluding zero. The script also resamples whole concurrent batches as a sensitivity check. There are only two restarts per cell. Secondary comparisons and interaction estimates are exploratory.
