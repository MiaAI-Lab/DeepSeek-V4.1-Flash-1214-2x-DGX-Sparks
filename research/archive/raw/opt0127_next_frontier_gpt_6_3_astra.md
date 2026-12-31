> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

## 1. Net-new experiments and builds, ranked

**The most consequential finding is that the apparent R=64 calibration improvement is an accounting artifact.** After restoring the slot overhead that the calibrator subtracts, Exp 2 actually beats `0127` at every measured wide-window bucket. This does not invalidate `0127`’s serving records, but it changes the next experiment substantially.

For compact citations below, `D/` denotes `docs/research/`, `P/` denotes `docs/research/profiles/`, and `Z/` denotes `/tmp/tf1214-src/zig/src/`; `F/` denotes `Z/families/deepseek_v41/`. The three calibration filenames are `P/calib-0127-50fbe62fd21c559a.json`, `P/calib-0126-exp2-a74c9da701dde3c1.json`, and `P/calib-stock-38b747bc5bd654fd.json`, respectively.

### A. Zero rebuild: isolate cluster dispatch, using physical rather than normalized costs

Run `0127` with only `LIN2_CLUSTER=0` versus `1`, forcing fresh calibration for both arms. Do **not** compare whole Exp 2 and `0127` images as the causal experiment. The implementation permits **one-tile launches as well as two-tile launches**: `clusterSplits()` accepts 1–32 rows, provided every segment has identical aligned split count 2–8; the launch condition explicitly accepts `!two`. Consequently, the validation document’s description of clusters as an R=17–32 feature is incomplete. Eligibility is not proof of dispatch for a particular projection, so count eligible calls by shape before changing policy (`Z/cuda/exl3_block_lin2.zig:32–39`, `Z/cuda/exl3_block_dense.zig:422–434`, `D/2026-12-20_opt0127_tp2_fixes_and_validation.md:19`).

**Target:** recover 0.8–1.8 ms at R=16, or ≥2% sustained greedy C4/C6, while retaining sampled throughput. Negligible persistent RAM change. If the effect depends on shape, build an R/`SK`/`wk` dispatch allowlist rather than disabling clusters globally. Preserve all PDL and fence fixes.

### B. Zero rebuild: tune prefill scheduling against ongoing decode, not isolated prefill

Test `PREFILL_DECODE_ROWS=256` against 512, then independently `PREFILL_OLDEST_PCT=25` versus 0 with two waiting long prompts. The former caps a round only when decoding is active; the latter reserves a fraction for the oldest eligible prefill when multiple requests wait. This is a real scheduler intervention, not a change to the existing 2,048-row isolated prefill kernel (`scripts/config.sh:131–134,436,492`; `F/kv/sched.zig:172–191,527–546,809`).

Run four established 1,024-token streams, then inject a 64K prompt and an 8K prompt. Measure active-stream inter-token gaps, both joiners’ TTFT and total completion time. **Target:** ≥20% lower p99 decode gap for ≤5% worse aggregate completion time; reject starvation even if mean TTFT improves. No additional model or KV allocation; existing pool only. This is considerably cheaper than expanding memory or changing prefill geometry.

### C. `0128` build: correct pricing for greedy and high-concurrency windows

The sampled cost table covers only S≤4, R≤16; greedy always uses generic `rowsMs + slot*(S−1)`. That scalar comes from **one** two-slot 4+4 versus single-slot 8 comparison, not a measured marginal cost at arbitrary stream counts (`F/draft/costs.zig:6–14,74–89`; `F/draft/calib_measure.zig:285–293,394–403`). In `0127`, greedy S4/R8 is therefore priced at 60.451 ms, versus sampled S4/R8 at 49.520 ms. They are different regimes; this discrepancy does **not** justify substituting sampled timings. It justifies measuring greedy S2–6 directly.

Add sparse per-regime S/R timings for observed high-frequency cells, log predicted versus actual window times, and replay the existing depth selector offline before enabling revised prices. Address padded-bucket interpolation explicitly: S4/R13–15 are constructed from R16 rather than directly timed (`F/calib_gpu.zig:287–300,451–481`; `P/calib-0127-50fbe62fd21c559a.json:175–191`). **Target:** ≥25% reduction in median absolute pricing error, ≥2% aggregate greedy C4/C6 gain, no acceptance or correctness loss. Budget <1 MiB for tables/counters; boot time, not RAM, is the cost.

### D. `0128` build: split Engram timing by cause and request class before buying cache

Add per-rank histograms for gated decode, prefill read-ahead, and fallback, separating gate synchronization, prior-job completion, hash/issue, queue wait, and device visibility. Existing `TF_DSV41_WIN_PROF=1` already records gate-arm subphases on teardown (`scripts/config.sh:545`; `F/engram_gate.zig:110–125,178,270`). Correlate with actual read and miss counters, especially immediately after a long prefill. If prefill hashing is still prominent, combine both layers’ index generation in the read-ahead caller, an independently verified path even when gating is on (`D/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:45–52`).

**Target:** remove ≥0.2 ms exposed wait per affected round or ≥5% mixed-workload p99 latency; cap instrumentation at 16 MiB/rank. All four proposals comfortably fit the documented 5.9/5.0 GiB post-benchmark headroom (`D/2026-12-20_opt0127_tp2_fixes_and_validation.md:60`).

## 2. Hidden regressions and disagreements

**“All-time lowest calibration across the curve” is false.** The crucial equations are `slot = max(0, measured_4plus4 − V8)` and `wide_normalized = measured_wide − (ceil(R/16)−1)×slot` (`F/draft/calib_measure.zig:398–403`; `F/draft/costs.zig:6–9`). Reversing those equations gives:

| Physical measurement, ms | Exp 2 | `0127` | Δ |
|---|---:|---:|---:|
| Single-slot R16 | 59.348 | 61.174 | +1.826 |
| Two-slot 4+4 | 47.814 | 48.303 | +0.489 |
| R24, two slots | 87.763 | 88.329 | +0.566 |
| R32, two slots | 107.113 | 107.273 | +0.160 |
| R48, three slots | 154.386 | 154.409 | +0.023 |
| R64, four slots | 202.119 | 202.772 | +0.653 |

Sources: all three calibration JSONs `:3–18,26,34,50,66–69,204–230`. Stock R64 reconstructs to 203.134 ms, not 188.239 ms; `0127`’s physical improvement there is only 0.18%. The raw retained R16 also increased, so that regression is not interpolation. The five deep repetitions and two additional essential pairs cannot establish causation from one boot (`F/draft/calib_measure.zig:34–35,231–245,285–293`).

**The serving improvement is workload-specific.** Exp 2→`0127` moves `multi.4` 134.55→132.71, 64K prefill 3284.5→3261.0, C1 sampled prose 67.36→65.09, and C4 top-k TTFT 617→793 ms, despite better warmed C4 throughput (`D/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:55–64`; `D/2026-12-20_opt0127_tp2_fixes_and_validation.md:41–51`). Neither one warmed run nor uncontrolled random salts resolves those tradeoffs. `bench.py` randomizes salts, aggregates from earliest first token to latest last token, and takes the median of per-request acceptance ratios (`tools/bench.py:16–20,206–233,279–281`). I could not verify a `0127` acceptance of 0.52 in the specified receipts; obtain underlying counts before assigning blame.

**Engram phase time is not synonymous with NVMe stall.** Exp 1’s wall time is 273.471 s; `engram.wait` totals 6.282 s but row-stat `wait_ms` is only 1.151 s. The 200,930 misses are not the 2,617,337 reads. Even eliminating the entire phase would save only 2.30% of that wall time assuming no overlap; phase totals overlap substantially (`P/2026-12-20_phases_exp1.json:1`; `F/engram_rows_linux.zig:26,291`). Reprofile `0127`, not the earlier configuration.

## 3. Two architecture-specific wildcards

1. **GB10 shape-aware cluster selection:** sweep launch eligibility against occupied clusters and shared-memory residency. The dispatch adds 8 KiB per tile to reduction scratch; 48 SMs and portable cluster sizes make partial final waves worth measuring. Retain ordinary reduction for losing shapes, using measured per-op timings rather than a global boolean (`Z/cuda/exl3_block_dense.zig:422–434`). No persistent GPU allocation.

2. **Grace contention-aware Engram completion placement:** measure whether bursts on CPU 19 coincide with gate latency before relocating completion work to an otherwise idle P-core. CPU 19 already shares PlanLink with heavy NVMe and NIC interrupts; CPU 15 handles RoCE (`D/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:13–18`). Test worker placement separately from IRQ affinity; no UAR redesign. Require ≥15% lower p99 gate-arm time and no networking regression. The queued direct-RDMA and indexer proposals remain higher-risk alternatives, not new discoveries (`D/tp2/2026-12-20_tp2_adjudication_hydrogen.md:32–43`).

## 4. Cheapest decisive next tests

**Test 1 — paired physical-cost A/B.** On the recipe host, during an authorized restart window, run each arm in ABBA order, substituting `0,1,1,0`; no source edits:

```bash
env LIN2_CLUSTER=0 CALIB=measure ./start.sh restart
python3 tools/bench.py --url http://127.0.0.1:8888 \
  --suite decode,multi --streams 2,4,6 --decode-tokens 512 \
  --reps 7 --seed 1234 --salt cluster-pair1 --health --metrics
```

Repeat with matching salts per pair, identical warm-up, recording cached counts and fresh calibration logs. Environment precedence and forced measurement are supported (`scripts/config.sh:1–23,463–465`; `start.sh:284`; `F/serve_engine.zig:118–128`). **Go:** repeatable ≥0.8 ms R16 recovery and ≥2% serving gain, with ≤1% sampled degradation; otherwise no global reversal.

**Test 2 — live long-context correctness, no restart:**

```bash
python3 tools/bench.py --url http://127.0.0.1:8888 \
  --suite needle --needle-sizes 128k,256k,512k \
  --depths 0.1,0.5,0.9 --salt long0127 --health --metrics
```

Require 9/9 correct, zero errors and ≥3 GiB free/rank; stop escalation on memory pressure. Depths reuse a common haystack per size, so independently salt separate invocations for cold TTFT (`tools/bench.py:239–250,355–371`). Do not interpret cached later depths as cold-prefill records.

**Files inspected:** all nine requested research/config artifacts plus the fourth profile, `tools/bench.py`, `start.sh`, and cited Zig calibration, dispatch, scheduler, Engram and engine sources. No modifications, SSH or live executions.

**Confidence:** 0.95 in reconstructed timings; 0.65 in optimization rankings pending controlled tests. **Parent next step:** lead with the corrected physical-cost table and run Test 1 before allocating `0128` kernel work.
