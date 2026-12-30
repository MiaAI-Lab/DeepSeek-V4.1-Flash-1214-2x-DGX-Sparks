> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0122_0123_spark | Date: 2026-12-20 -->

## 1. Four expanded ideas and operational modes

**Citation key:** `F` = `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`; `Δ` = `docs/research/opt0122_0123_combined.diff`. Engine paths below are relative to `/tmp/tf1214-src/zig/`; `DS/` abbreviates `src/families/deepseek_v41/`.

### A. Fix a newly introduced double-application of draft temperature

This is a concrete correctness/performance issue outside the reported default profile. The lane scheduler constructs asks through `Params.ofScaled`, which **already multiplies** the original sampling temperature by the configured draft scale (`DS/draft/lanes.zig:554`, `DS/draft/spec.zig:208`, `DS/draft/dspark.zig:70–75`). The speculative device launch computes `si.temperature * x.draft_temp_scale` from the original sampling information (`DS/sampling_gpu.zig:365–368,668`, `DS/dspark_slots_device.zig:214–233`).

However, `0122` newly multiplies the already-scaled ask temperature again, both when validating pending speculation and when launching an ordinary full device round (`Δ:1870–1889`, `DS/dspark_slots_device.zig:375–388,435–449`). At request T=1, static scale 0.7, this produces **0.70 versus 0.49**. The comparison rejects the speculative device launch, incrementing `device_dropped`; the subsequent ordinary full launch can use 0.49 rather than the intended 0.70.

Preserve the new top_k comparison but use `a.params.temperature` directly in both affected expressions. Add coverage for scale 0.7, scale 1, top_k 0/20/64, both full and ordinary proposals. Until verified, keep static scale 1.0. This is **not** my explanation for deployed greedy drift: the engine defaults to 1.0 and the recipe supplies no scale unless configured (`DS/draft/dspark.zig:455–457`, `scripts/config.sh:223–224,523`).

### B. Introduce a row-conditioned reference mode

The most informative performance unit is not just C1 or C4 but the actual number of target verifier rows, proposal width, and attention branch. Target `r1` attention passes `attnSplitFor(n, ratio == 0)`; the changed SWA threshold maps **only n=3,4,5,6** from P=1 to P=4. Other compressed and draft-attention thresholds are independently controlled (`DS/block_attn.zig:371–378`, `DS/block_index.zig:56–71`, `Δ:1707–1719`). All four affected sizes have distinct graph buckets (`DS/rowtab.zig:5,18–20`).

Record counts and timing per `(target rows, draft width, active slots, SWA split, cache-hit class)`. Compare stock and opt against a shared histogram rather than their own workload distributions. A change in accepted drafts changes subsequent verifier shapes; a flat mean can therefore hide faster individual kernels and more expensive row selections. Conversely C4 may spend relatively little time in the affected SWA range. The existing 53.4–56.6 ms/round C4 per-stream figures cannot resolve that question (`F:80–85`).

### C. Separate calibration identity from benchmark identity

The cache key is more sophisticated than the findings suggest. It hashes the model directory, row buckets, version string `dsv41-calib-v13-p0070`, and numerous environment values including X3LD_EPI_PD, ATTN_SPLIT_SWA_ROWS, and DENSE_PDL. But it hashes raw environment strings, not resolved defaults, so changing a compiled default without setting an environment variable preserves the old identity (`DS/serve_engine.zig:238–268,285–288,324–334`). The filename separately hashes slots/world/DSpark/context/config ID (`DS/draft/calib_env.zig:160–169`).

Run two distinct comparisons: first **freeze the identical old table** using `TF_DSV41_CALIB_FILE` during kernel ablation; second remeasure each winning profile using `CALIB=measure` and compare scheduler decisions. Otherwise merely explicitly setting a previously implicit default may silently turn the kernel comparison into a calibration comparison (`DS/draft/calib_env.zig:50–63`, `DS/serve_engine.zig:119–128`, `scripts/config.sh:201,465`). For future releases, incorporate resolved launch defaults and a kernel-cost ABI version into the calibration ID.

### D. Split the 71K joiner benchmark into cache service and GPU service

The joiner result is compelling but not yet a prefill throughput result. Session reconciliation recovered 438 conversations, sessions remain enabled, and the 71K measurement reports total elapsed time and chunk gaps without uncached prompt count or the joiner’s time in queue (`F:53,110–112`, `.env:25–27`). The ordinary harness already reads cached tokens and calculates uncached throughput (`tools/bench.py:159–168`).

Run fresh-prefix and deliberately reused-prefix joiners separately, with identical incumbent decode token budgets. Record admission-to-first-prefill, active prefill, cached tokens, finalization, and incumbent rounds. At the standalone ~2,965 tok/s rate, **8.4 seconds corresponds to roughly 24,900 tokens** of equivalent work (`F:93,112`), a useful scale for detecting prefix reuse or scheduling differences. Do not call it kernel acceleration until uncached work is matched.

## 2. Where I disagree with the current interpretation

**The seven refused `gm_kernel` instances are not evidence that `0123` increased x3gm3 shared memory.** I independently enumerated all 84 gate/up combinations from the host shape formula. Exactly seven exceed the limit: `xm=2`, zero-based `gu_tiles[3]={1,16,4,3,4}`, K2={3,4,5,6,7,8,10}. The dynamic requirement is `98304 + 3072*K2`, yielding 107520, 110592, 113664, 116736, 119808, 122880, and 129024 bytes—an exact match to the reported endpoints (`src/cuda/exl3_block_x3gm.zig:14–18,29–37,184–186`, `F:135–138`).

Moreover, those symbols resolve from the **x3gm module**, not x3gm3. Resolution enumerates all candidates and marks refused ones `per_sm=0`; ordinary tuning already checks `gmFits` (`src/cuda/exl3_block_exl3.zig:190–202,214–233`, `src/cuda/exl3_block_x3gm.zig:146–149,163–181`). The changed x3gm3/FP8 hunks concern bit-window extraction (`Δ:1102–1155`). Historical stock logs remain unverified, but the refusal mechanism is explained. Audit forced configurations instead: explicit overrides bypass that tuner’s fit check.

**“Bit-exact kernel polish” is not a sufficient deployment-level guarantee.** The attention change replaces CTA-wide threadfence/atomic ticket handling with release GPU atomics, an acquire-release fence and plain ticket reset (`Δ:89–132`). The attention split selection also changes independently. This deserves multi-CTA replay and self-cleaning-ticket tests, not merely inspection of floating-point expressions. I am not asserting a proven memory-ordering violation. Short SWA can bypass the ticket entirely (`kernels/cuda/deepseek_v41/attn_split.cuh:949–960`), making compressed/multichunk cases essential negative controls.

**The top_k gain is not evidence of broadly reduced greedy kernel latency.** The new comparison eliminates an unconditional nonzero-top_k rejection, while pre-ingest runs specifically before nucleus status synchronization (`Δ:1870–1879,1996–2004`). Neither mechanism inherently accelerates greedy verification. Also, the BF16 merge change reconstructs bits from an integer key; it is the nucleus partial sum that changes from double exponentials to FP32 with a −88 cutoff (`Δ:534–566`). These deserve separate numerical tests.

## 3. Two architecture-specific wildcard mechanisms

**GB10: direct-SMEM SWA versus partitioned attention as a shape-specific policy.** Exploit the existing direct-SMEM path’s avoidance of global partials and ticket traffic for qualifying rows (`kernels/cuda/deepseek_v41/attn_split.cuh:208–210,949–962`). Benchmark P=1 versus P=4 separately for rows 3–6 and partition by direct-merge eligibility. Select the crossover per GB10 profile, rather than globally raising a threshold based on aggregate decoder throughput. Include the simultaneous MHC projection threshold at six rows as a potential interaction (`scripts/config.sh:603–604`).

**CX7: size-stratified completion and flag polling.** The verbs path uses one HCA for small writes and stripes larger messages, while reaping every 16 logical posts or when any HCA reaches half-ring occupancy (`src/fabric/tp/roce_verbs.zig:558–575,729–732`). The GPU wait adds sleep immediately after a failed fast check (`Δ:1499–1534`). Test a short initial spin budget for latency-sensitive flags followed by backoff, measuring first-check hit rate, per-HCA outstanding depth and p99 wait by message size. The existing host proxy enters 20 µs sleeps when idle but checks abort only every 64 idle iterations (`Δ:1568–1585`); nominal abort observation can consequently stretch toward 1.28 ms plus scheduling overhead. Include fault-detection latency alongside throughput.

## 4. Two cheapest decisive falsification tests

1. **CPU-only temperature invariant.** Exercise request temperatures {0.5,1,1.5}, static scales {0.7,1}, top_k {0,20,64}. Compare the bit patterns of `ofScaled`, speculative full parameters, `takeDevice`’s expected temperature and ordinary full parameters. **Go:** 18/18 agree, zero temperature-only drops. **No-go:** any mismatch; the current expressions predict nine mismatches. This needs no model or GPU (`DS/draft/dspark.zig:70–75`, `DS/dspark_slots_device.zig:229,378,447`).

2. **Zero-rebuild SWA crossover test.** Compare opt with `ATTN_SPLIT_SWA_ROWS=2` and `=6`, explicitly pinning the same calibration file on both ranks. Recipe forwarding is already available (`scripts/config.sh:535–537`). Replay matching `f0ead5d2-{rep}` requests with equal cache state, seed and thinking setting; the harness varies the actual prompt per repetition (`tools/bench.py:116–118,199`). Use at least ten paired warmed runs. **Go for P=4:** ≥2% paired median improvement in affected rows, <1% C4 regression and zero unexplained same-shape output mismatches. **No-go:** reproducible mismatch or ≥2% slowdown. If reverting to 2 restores both historical prefixes, prioritize attention dispatch over speculative SFU changes.

**Files inspected:** Both research files, `.env`, `scripts/config.sh`, `start.sh`, `tools/bench.py`, and the engine Zig/CUDA files cited above, plus `block.zig`, `block_moe.zig`, `dspark_slots.zig`, `x3ld_epi.cu`, `sampling.cu`, and `roce.zig`. Read-only; no remote access or GPU execution.

**Confidence:** 0.94 on temperature and shared-memory findings; 0.68 on proposed performance mechanisms pending paired measurements.

**Next step for parent:** Prioritize the double-scaling regression as a standalone correctness finding, then run the calibration-pinned SWA crossover before changing further defaults.
