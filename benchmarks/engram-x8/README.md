# Verification of Engram X8 on two DGX Sparks

On December 27, 2026 UTC, the median one-writer decode round fell from **38.184 to 37.336 ms** with X8. The fractional change was −2.22% with a 95% bootstrap interval of −2.76% to −1.17%. The largest within-arm difference was 0.28%. This measures the optional projection from [#325](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/325). Both arms included the same launch catalog changes. Those changes do not select a different kernel or change a default. The launch checks measured here have since been split into `0160` (routers, the same file as in #351) and `0161` (Engram X8, which now also refuses a matrix whose output count is not a multiple of 64). Both kernels compile to the same machine code as before; the pair was not measured again.

## Reproduce the comparison

Run `python3 -I reproduce.py` in this directory to recompute each result from the per-leg samples. Each comparison pools independent restarts A1 and A2 against B1 and B2. The statistic is the percent change in pooled medians. Draw two restarts with replacement per arm, then draw observations with replacement within each selected restart. Use 4,000 draws, seed 1, and the 2.5th and 97.5th percentiles. The spread is the larger absolute change between the two restart medians **within** each arm. A positive result requires the primary metric to improve by more than that spread and its interval to exclude zero. Two restarts per arm limit precision. Secondary intervals are descriptive.

* Hardware was two GB10s, SM121, TP2, dual-port 200 Gb/s RoCE, HCA firmware 28.45.4028, NVIDIA driver 580.159.03 and Ubuntu 24.04.4 with kernel 6.17.0-1018-nvidia.
* The recipe was v1.6.1 (`1035d44`) with #325 (`2bfffb4`) and launch checks (`9242fdf`). TensorFold was `83b5b7f186570f74066f31454b43f499d54a8628`. Both ranks used `tensorfold-dsv41:dsv41-mul1-tp2-70d6b4c85b05`, image ID `sha256:fb69c73576347e858075d76872fd961f16f6a3f976c34f24df610829f3537774`.
* Use DeepSeek-V4.1-Flash-1214-DERISKED EXL3 v3 2.9 bpw, mul1, `CONTEXT=1048576`, shared `POOL_TOKENS=1572864`, `PARALLEL=4`, `VISION=1` on the worker, `EXPERT_TOPP=0.85`, `MHC_PROJ_DEFER=14`, `PF_DENSE_FP8=1`, `PF_MOE_FP8=0`, `PREFILL_DECODE_ROWS=512`, `STREAM_RB=2`. The engine environment had no overrides for `SESSION_ASYNC`, `DSPARK_INT4_HEAD` or `L2PF_EXPERTS`. All timed starts had `DRAFTS=1`.
* Use independent empty session stores and identical assets and prepared weights. The harness mounted prepared weights read-only with writes disabled, set a loopback test endpoint and used private test paths. It passed `TF_DSV41_CALIB_FILE=/cache/fixed-p4.json` directly in the Docker environment on both ranks with `CALIB=zig`. Mount the included file at this path for comparable pricing. A separate four-slot control launch measured it once (`calib-zig-b3e947cba495fb97`, SHA-256 `a33c23bda2d2ef876022beef94f6a91fb7b548752dc23df88d0cce8696c8443f`). Both timed arms loaded the same table. It is specific to this setup.
* Change only `ENGRAM_X8` from 0 (A) to 1 (B) in A/B/B/A order. Restart both ranks for each leg. Check both layer messages for exact weights and matching 2–16 row outputs. The startup checks reported one K partition at all tested row counts. X8 keeps another 150 MiB per rank. To return to the normal path, set `ENGRAM_X8=0` and restart.

## W1, series 143

Use the W1 workload in `ab_bench.py` with `--context 100000 --reps 7 --decode-tokens 384 --salt exdec26-standard`. The four starts had one-writer medians of 38.238, 37.291, 37.382 and 38.130 ms per round. No failed requests or other clients were observed in 92 requests. Both new contexts per restart had zero cached tokens. Their actual lengths were 95,805 and 95,806 tokens.

To construct this workload with the recipe's `tools/bench.py`, use `prose(int(100000 / 0.82), f"exdec26-standard/base100000/{i}")` for streams 0 and 1. Use the system message “You are a careful assistant.” Warm each new prefix once, appending two newlines and “Reply with OK.” to its prose, with temperature 0 and four output tokens. Add the assistant message “OK” to that prefix. For each repetition numbered 0 through 6, append “Question {rep}: pick three words from the text above and explain at length how they could be connected in a story.” Use streaming, thinking on, temperature 1.0, top_k 20 and seed equal to the repetition number. Run one stream first, then two starting together, reusing prefix 0. Compute round time as 1,000 times server decode seconds divided by rounds. Compute aggregate rate only over the shared decoding interval.

| Metric | A | B | Change | 95% interval | Observations per arm |
|---|---:|---:|---:|---:|---:|
| One writer, ms/round | 38.184 | 37.336 | −2.22% | −2.76 to −1.17% | 14 |
| One writer, tokens/round | 2.128 | 2.128 | 0.00% | −5.57 to +5.90% | 14 |
| One writer, first token ms | 492.12 | 493.65 | +0.31% | −2.22 to +4.24% | 14 |
| Two writers, ms/round | 48.76 | 48.11 | −1.33% | −3.66 to +0.27% | 28 |
| Two writers, aggregate tokens/s | 82.55 | 83.64 | +1.32% | −0.93 to +3.29% | 14 |
| Cold input tokens/s | 2839.67 | 2839.27 | −0.01% | −0.33 to +0.20% | 4 |

Median one-writer decode throughput was 55.51 versus 56.67 tokens/s. Both arms accepted 2,810 of 4,756 drafted tokens. Median per-request p95/p99 stream gaps were 39.79/43.60 versus 38.74/42.45 ms. All seven one-writer token hashes matched across all restarts. Sampled two-writer outputs varied between restarts of the same setting. No two-writer or prefill speedup is established here.

## Mixed workload checks, series 185

A separate four-start A/B/B/A series used `--workloads W2,W10 --writers 1 --reps-w2 3 --salt mix426-beside` at the same four-slot settings. There were 48 requests, no errors and no foreign requests. Two additional weekly controls ran between A1 and B1 on fresh starts. These data are diagnostic. The workloads evicted 36, 34, 34 and 40 graph keys per rank, respectively.

W2 starts a 20K reader after one writer has streamed at least 60 tokens. The writer is stopped deliberately 1.5 seconds after the read completes, so its final usage and hash fields are absent. Reader TTFT was 20.196 versus 20.177 s. The median longest writer pause was 323.6 versus 341.2 ms (+5.44%, 95% interval −3.20% to +11.97%). Median writer rate while reading was 32.79 versus 37.39 tokens/s (−14.14% to +32.16%). W10 starts a 60K read and adds a short request eight seconds later. Reader TTFT was 42.59 versus 42.77 s and joiner TTFT was 3.080 versus 3.101 s. All six intervals include zero. This sample does not rule out longer pauses.

## Control drift

An independent six-slot release-candidate control (`44f5e7f96d3a`) repeated W1/W2/W3/W6/W8 with the fixed weekly salt four times. Its first pair differed by 0.89% in W1/1 ms per round, above the local 0.6% warning. The repeat pair differed by 0.22%. Comparing pooled medians of the first and second pairs gave 34.746 versus 34.737 ms (−0.024%) and 2,907.7 versus 2,919.2 cold tokens/s (+0.40%). All 832 requests succeeded without foreign traffic. No persistent clock, fabric or storage change was observed. This is the first weekly series here. The same-image results above also exceed the larger observed one-writer variation.

## Greedy checks, series 142

Use `python3 -IB tools/exact.py record --url "$API" --like benchmarks/engram-x8/like.json --streams 8 --label "$LEG" --drafts "$MODE" --out "$LEG.json"` from the repository root. Use `off` and `on` for the drafts label and change the actual engine setting at restart. Compare the resulting records using `tools/exact.py compare`. Also run `tools/validate.py` with saved replies, `tools/toolcheck.py` and `tools/needle.py` on each start. The tests used the same scripts as #325. The video client used PyAV.

| Leg | Drafts | X8 | Intra-run checks passed | Concurrent matches from validate.py | Needle prefill s | Head/worker GiB available after needle |
|---|---:|---:|---:|---:|---:|---:|
| 142a | 0 | 0 | 8/12 | 5/8 | 74.96 | 11.02 / 9.94 |
| 142b | 0 | 1 | 9/12 | 4/8 | 74.99 | 10.36 / 9.63 |
| 142c | 1 | 0 | 12/12 | 6/8 | 75.43 | 6.28 / 6.45 |
| 142d | 1 | 1 | 12/12 | 4/8 | 75.29 | 6.14 / 6.42 |

Within each drafting mode, **all 23 sequential cases and all eight saved solo replies matched X8 off versus on**. Including the burst and its solo replays, the totals were 26/39 plain and 39/39 drafted. Plain intra-run failures were limited to burst versus solo. With either X8 setting, switching drafts off versus on matched 9/23 sequential cases and 6/8 saved solo replies. All four runs passed text, thinking, tool call and result, image, video, long prompt, toolcheck and the 194,871-token needle. All four validate commands returned failure on concurrent equality. Both cross-mode comparisons also failed saved-reply equality. These results do not establish drafted/plain equivalence or deterministic concurrent replies.

The post-run floor exceeded 5.5 GiB on both machines. Worker memory briefly reached 5.05 GiB during the X8 drafted checks and 5.09 GiB during the drafted control. Neither GPU showed sustained memory pressure or throttle flags. The seven oversized GM kernels refused at startup were unchanged. No row graph evictions occurred in the W1 timing runs. The separate exactness and needle workload crossed the 48-key cache limit on both arms. See the shutdown counts in `graphs.csv`. Only the head prints the two X8 layer messages.

**Network counter coverage correction.** The head and worker used opposite active connector numbers. The original collector sampled the first connector on both machines. It recorded both active 200 Gb/s interfaces on the head and inactive interfaces on the worker. In `hardware.csv`, `active_ports_sampled=0` means the worker's recorded zero increases apply only to the inactive interfaces. The active head counters did not increase. On December 27 at 15:34 UTC a separate read of both active worker interfaces found zero error and retry counts and three received pause frames on each interface, matching the head's unchanged transmit totals. That later snapshot cannot establish a worker delta for each earlier run. Repeat with active interfaces on both ranks before relying on small effects.

## Files

`requests.csv` gives synthetic request timing and hashes. `samples.csv` contains the raw metric observations per leg used by `reproduce.py`. `greedy.csv` contains the short server token digests reported by exact.py. The parity counts above also checked the full text digests, prompt identity, lengths and finish reasons. `hardware.csv` records both ranks, with memory in KiB, pressure in percent and NVMe I/O in sectors. `graphs.csv` records counts at graceful shutdown. Host addresses, request content and service credentials are excluded.
