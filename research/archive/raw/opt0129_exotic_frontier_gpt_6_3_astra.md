> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0129_exotic_frontier | Date: 2026-12-21 -->

## 1. Four expanded optimization ideas

Path shorthand: `F/` = `/tmp/tf1214-src/zig/src/families/deepseek_v41/`; `C/` = `/tmp/tf1214-src/zig/kernels/cuda/`; `T/` = `/tmp/tf1214-src/zig/src/fabric/tp/`. Sibling paths are relative to the active repository.

**A. Replace extrapolated C5/C6 pricing with measured, regime-specific costs (0129 follow-on).** The live configuration has six slots, but `max_draft_slots` is **four**. Both draft lookup functions clamp the slot index; sampled verify lookup uses its measured surface only through four slots and 16 rows. Beyond that it adds a linear per-slot penalty derived from a two-slot experiment (`F/draft/costs.zig:6–14,38–50,74–89`; `F/draft/calib_measure.zig:286–292,396–403`). The current calibrator even provisions the supplemental portfolio sweep specifically for S=1–4 (`F/calib_gpu.zig:70–71,138–145`). Measure C5/C6 directly at the actual joint-depth candidate totals, initially R=6/8/10/12/14/16, W=3/5 where legal. Keep separate greedy and sampled costs; collect marginal accepted tokens per added row, not merely pass time. Use existing fallback outside the measured hull. This targets a demonstrable blind spot rather than repeating the rejected host-overhead sweep.

**B. Frontier-conditioned Engram admission, not just frontier-conditioned drafting (GLM draft-hints + MindReader).** GLM’s implementation extracts confidence at the accepted frontier, piggybacks a rank-local logsumexp on candidate traffic, and explicitly excludes capped rounds from normal drafter learning (`../glm53-tensorfold-spark-draft-hints/patches/0720-glm-frontier-hint.patch:1–22`). MindReader correctly distinguishes sampled-distribution overlap from greedy matching (`../mindreader/FURTHER_RESEARCH.md:27–37`). Here the Engram warmer already splits anchor plus two drafts from the remaining tail, **using a fixed cutoff of three** (`F/engram_gate.zig:392–403,410–437`). First run a shadow predictor using existing DSpark confidence, recent accepted prefixes, workload class and queue depth. Prioritize likely-to-survive tail accesses when NVMe is idle; withhold low-probability speculative tail reads under contention. Never suppress compulsory demand fetches. This is cache-only warming (`F/engram_gate.zig:252`), not another L14 demand-path `issue()` experiment. Measure wasted pages, demand stalls and tail latency by confidence decile.

**C. Small admission-controlled Markov bias cache (1017 transfer).** The earlier engine’s 4,096-row cache decreased misses from 52.2% to 24.2% and saved 0.20–0.22 ms/pass, at **473 MiB/rank** (`../DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/best-runtime.md:5`). The current model exposes a rank-256 Markov factorization with separate embedding/head tables (`F/draft/dspark.zig:14,90–97`); the old result is not automatically portable. Count unique predecessor IDs and reuse distance across all six slots first. Simulate 128/256/512-entry caches with second-touch admission, partitioning hot punctuation/code delimiters from transient prose. Cache exact computed row representations only if their dtype and arithmetic match the existing path. Reject if the head is already fully hidden or cache lookup competes with EXL3 streaming. This protects the limited RAM margin and avoids naively copying the old 473 MiB footprint.

**D. Extend zero-bounce specifically to uncomplicated DSpark attention (0129 follow-on).** Backbone `wo_b` writes directly into the receiving rank slice (`F/block_attn.zig:408–412`; `F/block.zig:795–800`). DSpark still writes `L.part` in **both** its fused and ordinary output paths, and then exchanges that buffer (`F/dspark_emit.zig:325,338,420–429`). For noncompact BF16 passes, propagate the same rank-slice view end-to-end. Exclude compact-final initially: it consumes the original partial using the pre-compaction shape, changes `e.n`, and emits a distinct compact buffer (`F/dspark_emit.zig:406–424`). This is a narrow, independently ablatable extension with a clear correctness invariant: the exact source address must equal `out + rank*nbytes`; the transport already skips its local copy only on that equality (`T/mailbox_ce.cuh:422–427`).

## 2. Where I disagree with the current interpretation

### Puzzle 1: The strongest suspect is the new cross-CTA readiness protocol, but the exact corruption is not proven

The producer combines fixed-order weighted partials, writes directly into the ping-pong send slot, synchronizes, and increments a system-scope acquire/release arrival counter. Only its final arrival publishes the byte count and sequence (`C/exl3_block/x3ld_epi.cu:375–408`). That is appreciably stronger than an unfenced “last block rings early” explanation. The consumer also retains rank-ordered BF16 widening and FP32 addition (`C/deepseek_v41/mhc_cuda.cu:559–574`).

The more consequential change is that **only CTA (0,0) actually checks both active NIC flags**. It releases a GPU-scope readiness word; every other CTA spins on that word and performs one additional unchecked system acquire from **rail 0 only**, before loading NIC-written data (`C/deepseek_v41/mhc_cuda.cu:489–545,560–562`). Ordinary mailbox processing instead waits on every active rail per participating block (`T/mailbox_ce.cuh:429–460`). The threshold is 16 KiB: with D=5,120 BF16, R=1 uses one rail and R≥2 uses two. This makes rail-specific stale visibility a particularly useful falsifiable hypothesis. GPU release/acquire transitivity could make the relay sufficient; reading source alone does **not** prove that the second rail is stale.

There is also a concrete **progress defect** independent of numerical divergence: follower CTAs have no local timeout and depend on a particular CTA being scheduled. The normal timeout is inside the leader, not the follower loop (`C/deepseek_v41/mhc_cuda.cu:491–520,527–538`). Remove designated-leader scheduling dependence or give followers bounded independent flag polling. This defect predicts hangs rather than the observed character divergence.

I would not blame premature epoch reset without stronger evidence. The non-tail code elects the last arrival after phase B; tail code additionally counts departures before resetting the state (`C/deepseek_v41/mhc_cuda.cu:663–681`; `C/deepseek_v41/mhc_tail.cuh:88–124`). Backbone skips direct mode before Engram/wide/nonconsumer boundaries, and DSpark explicitly forwards the pending bit into final mHC (`F/block.zig:803–816`; `F/block_moe.zig:68–69,121–130`; `F/dspark_emit.zig:368–375,436–446`). Neither path establishes an obvious deterministic wrong-rank addition. Keep trace mode out of diagnosis: `!e.o.trace` itself disables backbone direct mode (`F/block.zig:805`).

### Puzzle 2: The supplied calibration comparison mixes incompatible numbers

The actual saved files (`docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json` and `docs/research/profiles/calib-0129-v2-a0c8c0f39b58af10.json`, **both** `:26,34,50,66,68–78,195–211`) say:

| Metric, ms | 0128 | 0129 |
|---|---:|---:|
| R24 normalized | 82.706 | 83.315 |
| R32 normalized | 100.697 | 102.625 |
| R48 normalized | 143.827 | 144.549 |
| R64 normalized | 183.225 | 184.353 |
| Draft, one slot | 3.297 | 3.196 |
| Draft narrow, four slots | 4.804 | 4.903 |
| Slot | **6.228** | **5.387** |

The wide measurement explicitly subtracts `slot*(ceil(R/16)-1)` (`F/draft/calib_measure.zig:396–403`). Restoring it gives physical R24 **88.934→88.702**, R48 **156.283→155.323**, R64 **201.909→200.514**. Those three physical measurements improved, not regressed. The 0128 report independently records physical R64=201.91 (`docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md:39–45`).

At C6/R12, legacy pricing therefore changes from 51.055+5×6.228=82.195 to 52.300+5×5.387=79.235 ms. That can alter planner decisions despite a slower single-slot row table. It is not evidence of actual equal-depth acceleration; separate scheduler effects from execution. Nor is the one-slot draft record a universal draft win. The published baseline records only two matching greedy passes and C1 code 76.24 (`docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md:61`), so the reported 74.18 is a workload-specific regression worth preserving in the scorecard.

## 3. Two architecture-specific wildcards

**Dual-rail column ownership.** Stripe the BF16 payload by 128-column mHC groups instead of arbitrary byte ranges; assign CTAs to rail-local groups and let them begin once their own NIC sequence arrives. The producer already uses 128-column tickets (`C/exl3_block/x3ld_epi.cu:369–381`), and mHC uses NB-column grids (`C/deepseek_v41/mhc_cuda.cu:685–688`). Preserve the final all-CTA ticket. Prototype only after the independent all-rail reference is clean.

**Grace proxy adaptive wake budget.** The pinned proxy spins, periodically reaps completions, then sleeps **20 µs** (`T/roce.zig:366–383`). Measure doorbell-to-post latency against sleep state. During a captured decode burst, use a bounded hot polling interval informed by preceding inter-exchange gaps; revert immediately between batches. Keep Engram workers off that core. Do not assume physical LPDDR chip placement: the sibling allocator explicitly lacks a GB10 decoder and durable ATS pinning (`../vllm-memory-layout/README.md:5–16`).

## 4. Two cheapest decisive tests

1. **CPU-first calibration reconstruction and replay.** Reconstruct physical wide times as above; score identical recorded confidence/acceptance paths against both tables, then swap only slot terms. Go if changed depth choices explain a material fraction of the C6 gain; no-go on pricing attribution if choices remain identical. Explicitly set six slots: `scripts/config.sh:98–99` defaults to four.
2. **Minimal-GPU correctness matrix.** Fixed tokenized thinking prompt, identical starting cache, deterministic greedy; compare direct off/on and independent all-rail polling versus relay, holding zero-bounce constant. Capture per-sequence, per-rail sender/consumer checksums before addition without enabling trace. Then isolate zero-bounce if needed. Go only with zero payload mismatch and zero token divergence over at least 30 replayed trials; one mismatch blocks promotion. Preserve GB10 clock-lock unchanged.

**Files inspected:** both patches, calibration JSONs, validation report, configuration, CUDA/transport/emitter/calibration sources and sibling research files cited above. No edits or live benchmarks. **Confidence: 0.96** on calibration reconstruction; **0.55** on the proposed numerical-race mechanism. **Parent next step:** correct the calibration baseline immediately and run the all-rail correctness reference before treating 0129 as deployable.
