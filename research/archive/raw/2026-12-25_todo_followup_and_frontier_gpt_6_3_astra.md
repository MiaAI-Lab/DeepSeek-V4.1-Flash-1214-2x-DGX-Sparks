> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: 2026-12-25_todo_followup_and_frontier | Date: 2026-12-25 -->

# Independent GB10 inference expansion review

**Primary finding:** The next campaign should start by correcting the experimental baseline, not adding another CUDA optimization. The checked-out launcher silently enables three features the roadmap expressly defers or rejects. Separately, two of the five proposed `k-set` settings may be irrelevant to a cold-prefill experiment. These are inexpensive findings to resolve before occupying both Sparks.

**Citation shorthand:** `E/` means `engine/zig/`; `F/` means `E/src/families/deepseek_v41/`; `D` means `engine/spark_diagnostics.txt`; `A` means `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md`; patch numbers refer to local `zig/patches-upstream/` filenames, not upstream numbering.

## 1. Ranked fixes and follow-ups

### 1. Establish a genuinely clean baseline and close the remaining #341 verification gap

**Evidence:** The launcher defaults `SESSION_ASYNC=1`, `DSPARK_INT4_HEAD=1`, and `L2PF_EXPERTS=64` when unspecified (`scripts/config.sh:529–532`). These contradict the roadmap’s async deferral, measured expert-prefetch regression, and INT4 rejection for permanent 177.5 MiB/rank consumption (`todo.md:37–42,76,79`). Moreover, the launcher selects 1024 decode-adjacent prefill rows, explicitly forwarding that setting, while the live engine default is 512 (`scripts/config.sh:145,462`; `F/kv/sched.zig:172,188`).

**Fix:** Make the three experimental features explicitly opt-in. Record the effective container environment, image ID, calibration identifier and rank-specific settings for each start. Pin 512 rows for the upstream reference; do not infer defaults from the engine source alone.

Then smoke-test #341 as a combined image. Its anti-phantom-debt behavior still requires explicitly selecting `PREFILL_OWE_ALONE=0`: the checked implementation defaults true and conditionally charges `piece_s` (`F/kv/sched.zig:176,195,596`; `scripts/config.sh:522–526`). Require 23/23 exactness, W10, vision-enabled text-memo hits, tool and needle checks (`todo.md:26–28`). The fresh #339 drafts-on transcript is an inexpensive secondary verification, not another throughput campaign.

### 2. Restore cross-version session-directory pruning before tuning NVMe

The former 4.5 GB/s → 35 MB/s collapse and full filesystems are larger operational risks than another small decode improvement (`todo.md:21–24`). Current `scripts/nodes.sh` actually ends at line 539, before the handoff’s referenced `541–637`; recover the named commit rather than assuming the cleanup exists. The engine’s free-space guard only rejects an incoming write; it cannot reclaim abandoned compatibility trees (`E/src/sessions/disk.zig:246–250`; `scripts/config.sh:140–143`).

Extract the proposed keep-two cleanup independently of asynchronous writes. Test active-directory protection, unknown names, symlinks, partial upgrades, dry-run behavior and asymmetric peer inventories. Require zero active-directory deletions and identical retention decisions for repeated inventories.

### 3. Isolate actual prefill overlap before graph-cache tuning

`set1` reached 3,177 versus 2,844–2,854 tok/s, but mixed eleven switches, including three precision changes (`A:671–685`). W1 remained 37.9 ms versus ordinary 37.3–37.9 ms (`D:25–28,34`). This is a prefill lead, not decode evidence.

Start with **only** `PF_OVERLAP=2 PF_OVERLAP_SITE=1`, preserving all precision defaults. The emitter requires TP2, branches, no TBO, non-short segments and at least 512 rows; its site mode records per-piece stream marks (`F/block_prefill.zig:40,76–113`; `scripts/config.sh:178–180,190–193,509–510`).

Verify generated piece counts, actual side-stream overlap, 100K/400K cold prefill, W2 and 23/23 exactness in both draft modes. Promote to ABBA only after a reproducible ≥3% isolated cold-read improvement.

### 4. Re-test 1024 rows as a workload profile, not a universal default

Six prior measurements showed 20.8 → 17.5 s W2 TTFT but 0.32 → 0.51–0.55 s writer pauses (`todo.md:16–19`). The scheduler caps aggregate budget, exempts sufficiently short remaining requests from ordinary fairness, and permits grid-step budget overrun (`F/kv/sched.zig:503,528–543`).

Compare explicit 512/1024 with #341 billing fixed and `OWE_ALONE=0` in both. Test sustained W7 arrivals as well as W2. At 1024, independently consider local `0157` carry behavior: prior writers recovered 18% → 47–51%, but turn TTFT rose 1.00 → 1.60–1.65 s (`A:593–600`; `0157:20–47`). Recommend 1024 only for profiles accepting that pause budget.

### 5. Repair async session scheduling before another eviction benchmark

The earlier 200K eviction improvement was 55–61%, but one subsequent 400K restore took 9–11 s rather than 1.5 s (`A:540–554`). The tier runner has one FIFO worker; parks can accumulate four deep, and `settleFor` waits in submission order (`E/src/sessions/jobs.zig:78–97,111–145`; `0152:158–183`; `0154:29–40`).

First port the pending-job rewind guard: live `findInside` checks RAM/file state and capacity but not an in-flight park (`E/src/sessions/store.zig:190–202`). Prioritize restores over **not-yet-started** parks while preserving rank-consistent settlement. Fix the peer flush and report actual large-eviction latency separately from tiny chats (`todo.md:40–42`). Keep async disabled until both the race test and restore-tail test pass.

## 2. New performance directions

The winning pattern is removing **critical-path work**: #331 removed repeated host processing (400K+500: 1,342 → 736 ms), #334 preserved already-started device work (37.8 → 34.3 ms), #338 increased accepted copy output by exploiting JSON representation, and #339 reduced repeated weight streaming (`continue.md:15–18`). Raw C4 copy remained 14.19 tokens/round while time fell from 176.90–177.07 to 154.60–162.01 ms (`D:70–79,86–95`).

Conversely, the tested integer/FP32 bundle and RoCE polish clustered around 34.1–34.5 ms, not meaningfully beyond #334 (`D:29–32,38`). FP32 rewriting altered ten greedy replies; helper threads failed to improve 96K prefill; mailbox hugepages and column splitting produced no useful win (`todo.md:72,78–83`). Preserve expression order and measure exposed—not merely relocated—latency.

### A. New: restore only the usable prefix of an edited NVMe session

`findInside` explicitly assumes the whole longer entry must be restored before cutting it. Yet disk reads already accept page extents, compute owned-page intersections and drain checked chunks (`E/src/sessions/store.zig:190–202`; `E/src/sessions/disk.zig:323–353,375–395,407–422`).

Introduce a prefix-limited restore plan with a compatible checkpoint boundary. Restore only required pool extents, obtaining recurrent/SWA state from a valid earlier snapshot and replaying the missing suffix if necessary. Never truncate opaque model-state blobs blindly. The opportunity is proportional to discarded suffix bytes, especially edited 400K sessions resuming around 100K. Measure transferred bytes, replay cost and exact restart parity.

### B. New: source-window selection for JSON copies beyond the 64K tail

The successful implementation hard-caps the indexed source at the last 65,536 tokens, with 256 candidate scans and a guarded cursor (`engine/zig/src/core/lanes/json_copy.zig:7–8,98–104,135–163`). The current proposer consults it after weak raw matches (`engine/zig/src/families/deepseek_v41/draft/lookup.zig:393`).

Instead of raising the cap, maintain compact block-level source fingerprints. On escape evidence, select up to two likely earlier windows within the same total indexing budget. Preserve full token verification, tail guards and fallback behavior. Test 128K–400K prompts copying from the first quartile, middle and tail, plus no-copy controls. This extends rather than repeats the previously proposed cap increase (`docs/research/2026-12-22_unvalidated_and_dropped_ideas_index.md:38`).

### C. New: separate graph admission from graph capacity

Row graphs are keyed by row/context bucket, with split-window head/tail caching and explicit capture/eviction counters (`F/batch_graph.zig:156–185`). Program generation separately materializes row-transformed programs (`F/batch_graph.zig:26–42`).

Use a probationary cache admission policy: retain recurrent decode shapes preferentially; let one-off long-context shapes execute eagerly until their second occurrence. Account for capture cost and estimated resident bytes, not just entry count. Replay a real mixed-request key trace offline against current capacity and enlarged capacity. This differs from the existing proposal simply to raise caps (`docs/research/2026-12-22_unvalidated_and_dropped_ideas_index.md:52,79`).

### D. New: separate learning of copy-rich versus ordinary DSpark acceptance

The engine shares calibration across slots, splitting sampled versus greedy only; resetting a slot does not reset calibration (`F/draft/depth.zig:139–142,184–196`). The grammar experiment compared differently warmed histories (`A:67–72`; `D:44–51`).

Maintain small, confidence-shrunk acceptance summaries for copy-rich versus ordinary rounds, while retaining existing verify-cost tables. Transition only on observed proposer provenance, not token-content heuristics. Evaluate JC→GM→prose versus reversed ordering, paying attention to acceptance, depth, throughput and seeded output stability. Do not repeat `0144`’s sampled-cost extrapolation: an archived S4 calibration itself jumps 63.134 → 74.740 ms at rows 12→13 (`docs/research/profiles/calib-0134-v2.json:175–191`; `F/draft/costs.zig:74–87`).

## 3. Disagreements with current consensus

**First, the proposed five-knob “bit-exact half” is not a coherent experimental arm.** `PF_WS_SHARE` is evaluated inside a workspace conditional requiring K4 or replay-TBO. Workspace estimation returns zero otherwise (`F/forward_prefill.zig:137–146`; `F/forward_prefill_k4.zig:87–100`). Meanwhile TBO specifically disables ordinary piece overlap (`F/block_prefill.zig:81–85`). With launcher K4 off (`scripts/config.sh:192`), establish workspace eligibility before claiming this flag contributes. Graph capacity deserves separate mixed-serving testing.

**Second, 80 graphs held does not prove a 24-key cache thrashes.** Split graphs double capacity and row graphs have their own accounting (`F/batch_graph.zig:165–185`). The audit infers opportunity from aggregate occupancy (`A:685`); require actual evictions, recaptures and host milliseconds. Further, the earlier cross-version comparison already had high caps and overlap on both arms, yet still lost 1.16% cold and 2.76% W1 (`A:654–669`; `docs/research/ab-perf-v1.6.1/compare.json:3–33`).

**Third, grammar parity is promising, not completely settled.** Drafts-off matched all 15, but drafts-on greedy rep0 differed even between grammar legs (`D:3–5`; `A:57–59`). Different warmup is a plausible confound, not causal proof. Require matched-history reproduction before closing the issue. Remove redundant staging only afterward (`engine/zig/src/families/deepseek_v41/grammar_gpu.zig:245–258`).

## 4. Two architecture-specific wildcards

**GB10 unified-memory, chunk-preemptible park pipeline.** Instead of introducing competing disk workers, turn park serialization into resumable bounded batches. The existing writer gathers pool pages into staging, submits asynchronous lanes, waits, writes the header, synchronizes and renames (`E/src/sessions/disk.zig:264–295`). Reserve staging credits for urgent restores and yield between completed batches, keeping the temporary file unpublished. This bounds LPDDR contention and foreground waiting without changing durability ordering. Measure stalls specifically during `fdatasync`, which remains non-preemptible.

**TP2 Engram deadline-aware tail admission.** Current warmup statically issues anchor plus two drafts for L1/L14, then the remaining tails; demand publishes layers in forward order (`F/engram_gate.zig:395–403,418–465`). Use each rank’s measured outstanding read time and recent accepted depth to suppress *optional* tail warms unlikely to complete before demand, reserving local NVMe credits for urgent L1 rows. Never change required rows or collective ordering. Unlike `0141`’s blanket 256 bulk cap (`0141:201–203`), adapt only speculative traffic and judge the slower rank’s exposed wait.

## 5. Cheapest decisive falsification tests

1. **CPU-first effective-configuration and emission test.** Generate both ranks’ environment and prefill plans at 256, 512, 1024 and 4096 rows. Go only if the clean baseline has zero unintended experimental switches, eligible ≥512-row non-short TP2 segments produce exactly two pieces, ineligible segments remain one, and the workspace-sharing arm demonstrably changes allocated bytes. Otherwise eliminate the ineffective arm before GPU testing (`F/block_prefill.zig:40,81–95`; `F/forward_prefill_k4.zig:87–102`).

2. **CPU-first deterministic tier-worker simulation.** Inject four 250-ms parks followed by a 20-ms foreground restore; test both pending-job rewind and low-page admission. Go if restore completion is ≤300 ms with simple priority, or ≤100 ms with bounded park batches, with zero incorrect page ownership, premature publications or rank settlement-order differences across 1,000 randomized interleavings. Reject unchanged FIFO behavior near 1,020 ms. These are proposed gates, not measured hardware results (`E/src/sessions/jobs.zig:111–145`; `0154:29–40`).

---

**Verification and confidence:** Read-only inspection; no files changed, builds or benchmarks executed. Inspected `todo.md`, `continue.md`, Carbon audit, raw diagnostics, launcher scripts, patch headers 0136–0160 and relevant deferred hunks, the four engine worktrees, comparison JSON, stock/0134 calibration samples and both prior idea inventories. **Confidence: 0.92** in baseline/configuration and code-path findings; proposed performance directions remain hypotheses, not proven improvements. **Next step:** lock down the effective baseline and isolate the two overlap flags before scheduling another four-start campaign.

**PR references recorded in `continue.md:15–19`:**

- https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331
- https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334
- https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/338
- https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/339
- https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341