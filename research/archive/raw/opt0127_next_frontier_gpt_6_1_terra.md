> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.1-terra | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

# Findings: next steps after `0127`

**Highest-priority finding:** the apparent improvements at wide verify sizes are not necessarily improvements in measured multi-slot latency. The calibration file’s `verify[64]` is a *slot-adjusted model value*, and the increased slot adjustment reverses the apparent result when reconstructed. The second priority is an on-image `LIN2_CLUSTER` ablation: source dispatch shows it can affect **R=16 and below**, despite the `0127` summary describing it as an R=17–32 optimization.

These are hypotheses and proposed gates, not new live measurements. I inspected files only; I did not restart services, benchmark, modify files, or SSH.

## 1. Net-new tests and builds

### Zero-rebuild tests

1. **A/B `LIN2_CLUSTER=0/1` on the same `0127` image.** The current results conflate the cluster switch with the `0127` code changes. Cluster dispatch accepts split counts 2–8 for **1–32 rows**, and uses the single-tile cluster kernel at R≤16; it is not limited to the two-tile R=17–32 path (`/tmp/tf1214-src/zig/src/cuda/exl3_block_lin2.zig:32`, `:57`; `/tmp/tf1214-src/zig/src/cuda/exl3_block_dense.zig:422`). Test R=1, 4, 8, 12, 16, 17, 24, 32 and 64, raw 4+4 timing, and C1/C4 serving. **Target:** recover ≥1 ms at R=16 or ≥0.3 ms in the 4+4 slot differential without a ≥2% C1/C4 regression. Expected additional RAM: approximately zero, subject to measurement.

2. **Test rank-1 vision embedding cache, `VISION_EMBED_CACHE_MIB=64`, only for repeated-image workloads.** It is already wired; the adjudication explicitly identifies this as the config-only route, although it still incurs the inter-Spark transfer. Target ≥10% lower repeated-image TTFT, with no regression in mixed decode or image correctness. Budget **64 MiB plus overhead on rank 1**, leaving nominally about 4.94 GiB from the reported 5.0 GiB, before transient-load measurement. Do not use the rank-0 CLI cache flag alone: it requires `--vision`, which the recipe does not normally pass (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:31-36`; `scripts/config.sh:243`; `start.sh:224-234`).

3. **Measure workload-specific draft/lookup settings, not expert pruning.** The C1 example proposes `DSPARK_NARROW=0 DSPARK_FORCE_W=5` and `LOOKUP_MIN=3`; the recipe’s lookup default is 4 (`scripts/local.sh.c1-example:25-27`, `:42-57`; `scripts/config.sh:160-165`, `:230`, `:602`). Test width and lookup **separately**, first on C1 code/repetitive-edit workloads, then C4 prose. Target ≥3% median decode throughput or ≥5% lower completion latency, with no acceptance or quality deterioration. These are hypotheses, not established wins on `0127`; memory delta should be measured rather than assumed. Avoid the example’s unrelated 4K-prefill options, which require preparation (`scripts/local.sh.c1-example:66-73`).

### Code changes

4. **Eliminate duplicate prefill Engram hash work.** `Host.prefetch()` still loops through layers and invokes `shardIndex` separately; the existing `shardIndexAll()` is already used by the gate (`/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_host.zig:122`, `:151-159`; `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_gate.zig:392`). The adjudication traces this path to prefill read-ahead even with `ENGRAM_GATE=1` (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:45-51`). Target a measurable ≥10% reduction in **that host function’s** CPU time, then require ≥1% end-to-end 64K prefill improvement before prioritizing deployment. This is not a promise of a 10% prefill gain. Budget temporary hash buffers and verify peak memory on both ranks; no persistent cache increase is required.

5. **Single-pass prompt rendering/tokenization with provenance**, gated by exact-token tests. Four full render/encode passes are reported for normal chats; reducing them is most relevant to long, changing prompts and TTFT, not a general decode optimization (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:70`). Target ≥25% lower measured prompt-preparation CPU time and ≥5% lower uncached long-prompt TTFT. Require exact token IDs across BPE boundaries, tools, thinking, and vision; budget transient buffers, with no persistent RAM growth assumed.

## 2. Hidden regressions and assumptions to challenge

- **“All-time lowest calibration across the curve” is false against Exp 2 at R=16 and incomplete at wide R.** R=16 rises from **59.348 to 61.174 ms**; slot rises **5.572 to 6.074 ms**, while R=1 improves only 0.022 ms (`docs/research/profiles/calib-0126-exp2-a74c9da701dde3c1.json:2-18`, `:66-69`; `docs/research/profiles/calib-0127-50fbe62fd21c559a.json:2-18`, `:66-69`). Cluster dispatch is a plausible cause, not a proven one: the image and several other changes also differ.

- **R=64 is especially misleading if read as a direct measurement.** Calibration defines slot as the measured 4+4 window minus the single-slot R=8 table value, then subtracts slot contributions from wide buckets (`/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/calib_measure.zig:203-204`, `:232-244`, `:380-403`; `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/costs.zig:6-9`). Reconstructing the 64-row shared value gives approximately **185.403 + 3×5.572 = 202.119 ms** for Exp 2 versus **184.550 + 3×6.074 = 202.772 ms** for `0127`: **0.653 ms worse**, despite the displayed adjusted verify improvement. This is a reconstruction of calibration values, not a new direct timing. Collect raw rank-local samples and the actual selected slow rank before assigning cause.

- **The `single_hca_bytes=16384` benefit remains unisolated.** It changed alongside coalescing, fences, cluster and Engram policy; R=1’s 0.022 ms calibration difference is not a controlled network measurement. At 10 KiB it removes one doorbell/poll, but R≥2 remains dual rail (`docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:16-20`; `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md:9`). Measure per-rank RTT/tails before claiming a serving win. Any future threshold comparison needs **both compiled constants changed in lockstep**, not an environment-only toggle.

- **`engram.wait=1.402 ms/call` is not automatically 1.402 ms of NVMe latency.** The phase record separately reports 6,281.93 ms phase time, 1,151.25 ms Engram wait counter, 200,930 misses and 2.02 GB read (`docs/research/profiles/2026-12-20_phases_exp1.json:1`). These are different counters with potentially overlapping scopes, collected on Exp 1—not post-`0127`. Instrument gate issue-to-ready, actual critical-path blocking, per-rank misses and prefill/decode classification before enlarging caches.

- **Benchmark coverage and variance remain open.** `bench.py` defaults to greedy, thinking-off requests and random per-run prompt salt; fixed salt can instead create cache reuse (`tools/bench.py:16-22`, `:355-371`). The reported `0127`/Exp 2 multi.4 values are 132.71/134.55 tok/s, not enough alone to establish a regression (`docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:47-52`; `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:53-58`). Add repeated, cache-state-labelled 128K–512K needles, sustained C6, mixed vision/decode and multi-turn thinking.

## 3. Two architecture-specific wildcards

1. **CX7 two-half direct RDMA into mHC:** prototype standalone `x3ld_epi.down → mhc` first. The proposed overlapping halves remove staging/launch work; the documented **1.2–2.2 ms/round** is an engineering estimate, not a verified `0127` gain. Gate at ≥0.70 ms/round at R=3–4 and bit-exact output before integration. Account for registered buffers and preserve graph-safe sequence handling (`docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md:29-35`; `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:77-80`, `:88`).

2. **Long-context alternating-owner indexer:** split indexer computation between Sparks while retaining `s.kv.ik` and transferring L20 `w.cand`; estimated 50% less indexer compute/scanning at ≥32K is not an end-to-end speed claim. Target ≥5% long-context decode improvement, exact needle/greedy results, and measure RDMA bytes and transient buffers. Do **not** drop L20 index KV: later reindex layers use it (`docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md:42-47`).

## 4. Two cheapest decisive tests

**A. Cluster ABBA, same image, fresh calibration.** In a maintenance window, from the live `0127` recipe directory, alternate:

```bash
LIN2_CLUSTER=1 CALIB=measure ./start.sh restart
LIN2_CLUSTER=0 CALIB=measure ./start.sh restart
LIN2_CLUSTER=0 CALIB=measure ./start.sh restart
LIN2_CLUSTER=1 CALIB=measure ./start.sh restart
```

These commands **restart serving**; they were not run here. Save each calibration and raw 4+4 samples externally. Go for `0` only if repeated median R=16 improves ≥1 ms or slot differential ≥0.3 ms, with C1/C4 throughput within 2%, exact greedy and no errors. Otherwise retain `1`. Config forwarding is at `scripts/config.sh:198`, `:201`, `:463-466`; an ordinary start does not replace an already-running service (`start.sh:284`).

**B. Repeated baseline and long-context coverage, no restart:**

```bash
python3 -I tools/bench.py --suite decode,multi --streams 1,2,4,6 \
  --reps 5 --decode-tokens 512 --salt 0127-check-a --metrics --health
python3 -I tools/bench.py --suite prefill,needle \
  --prefill-sizes 128k,256k --needle-sizes 128k,256k \
  --depths 0.1,0.5,0.9 --reps 2 --salt 0127-long-a --metrics --health
```

Repeat with another salt; record `cached_tokens` and separate cold from warm samples. `bench.py` supports these flags (`tools/bench.py:355-371`). Gate: **all needles correct, zero errors, rank-1 free RAM ≥3.5 GiB**, and no promotion of an optimization unless paired medians improve ≥3% without ≥2% regression in the other tested serving regime. Treat 512K, sustained mixed traffic and thinking as follow-up coverage, not covered by these commands.

## Files inspected and confidence

Inspected both `0127`/Exp 2 reports; all three requested calibration JSONs; Exp 1 phase JSON; TP2 and caching adjudications; `scripts/config.sh`, `scripts/local.sh.c1-example`, `start.sh`, `tools/bench.py`; and the cited TensorFold dispatch, calibration, Engram and benchmark sources under `/tmp/tf1214-src/zig`. No live Spark state was independently verified.

**Confidence: 0.91** in the source-level calibration reconstruction and dispatch finding; lower in projected end-to-end gains until controlled measurement.

**Next step for parent:** prioritize the same-image cluster ABBA and retain raw 4+4/wide timings, rather than deciding from adjusted `verify` values alone.
