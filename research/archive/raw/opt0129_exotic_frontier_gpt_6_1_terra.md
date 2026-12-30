> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.1-terra | Swarm: opt0129_exotic_frontier | Date: 2026-12-21 -->

# Independent review

**Disposition:** Keep `0128` as the correctness fallback. The `0129` speedup is promising, but the supplied thinking-mode divergence is not explained conclusively by static inspection. The most important finding is a **testable publication/visibility suspect**, not a proven race. Do not change the GB10 clock lock.

Paths below are absolute for `/tmp/tf1214-src`; other paths are relative to `../`.

## 1. Expanded optimization ideas and operating modes

### 1. Confidence-conditioned draft depth — GLM draft-hints + MindReader

Port the *measurement and policy*, not the GLM implementation wholesale. Its proposed frontier-confidence hint caps low-confidence rounds to one MTP row or skips drafting; its own testing document says it had only CPU/fake-model testing at that point (`glm53-tensorfold-spark-draft-hints/TESTING.md:1-5,31-41`). First log frontier confidence, attempted and accepted positions, committed tokens, verification rows, and actual complete-round time. Evaluate thresholds offline by workload and concurrency.

Unlike a fixed `DEPTH_HOST_MS` sweep, this changes the **decision based on per-round evidence**. Require target-equivalent verification, greedy token equality, and explicitly defined seeded-sampling semantics. MindReader’s separation of proposal selection, rejection accounting, and rollback identifies the necessary state boundaries (`mindreader/PIPELINE_RESEARCH.md:55-68`). At high concurrency, compare against the existing plain-stream threshold rather than assuming drafting is always profitable (`/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/depth.zig:25`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/policy.zig:100`).

### 2. Bounded, candidate-aware Engram preparation — MindReader + 1017

Once draft candidates are known, deduplicate exact Engram row IDs across candidates and slots, then issue a **bounded** lookahead rather than waiting for layer-by-layer demand. The distinction is crucial: raw rows can be reused under an exact table identity, while gated contributions depend on hidden state and cannot be predicted away (`mindreader/PIPELINE_RESEARCH.md:23-32,55-65`). Measure useful bytes, cache hits, wasted reads after rejection, NVMe queue delay and exposed Engram wait.

This is not the falsified “issue L14 before L1” change: that experiment caused L14 reaping of background-prefill I/O and 10–18 ms spikes (`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md:26-30`). Use distinct request ownership/completion accounting, cancellation, and bounded queue credits. The 1017 lane also warns that changing reader placement and batching can be harmful: its tested 64-reader pin and AIO batch 64 slowed prefill (`DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/best-runtime.md:27-28`).

### 3. Structured-output execution mode — MindReader

For real tool schemas, measure allowed-token-set sizes and forced-token run lengths on CPU traces first. Where the *exact token-level* grammar permits one continuation, batch its target processing while preserving KV/recurrent state, limits, stop conditions and RNG semantics. Where an allowed set is small, investigate restricted output projection **only if** mask, penalties, sampling and logprob ordering make it equivalent (`mindreader/SYSTEMS_RESEARCH.md:157-173`).

This is distinct from improving speculation: it can eliminate decision rounds. No shortcut is justified for unconstrained strings or a guessed vocabulary shortlist.

### 4. Workload-specific operating modes — 1017 + Inkling + K2

Do not optimize solely for one aggregate `multi.6` number. The 1017 experiments found an eight-switch cold-prefill bundle that improved long prefill while reducing four-stream warm output materially (`DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/best-runtime.md:5-10`). Test separately controlled modes for interactive decode, cold ingestion, structured tools and retained long sessions, with explicit memory budgets and rollback.

Use Inkling’s round counters as a low-overhead attribution pattern, not its retracted KV layout: that lane distinguished verify from drafter time and found some cache-order candidates lacked same-bit proof (`Inkling-2-Small-DGX-Sparks/decisions.md:91-102,142-161`). K2’s transferable lesson is operational rather than a ready-made kernel: the two 128 GB machines remain separate memory domains, and CPU work consumes the same local unified-memory budget (`k2-horizon-stuff/PROJECT_PLAN.md:55-67`).

## 2. Where I disagree with current interpretations

### Puzzle 1: the exact root cause is **not yet established**

The highest-priority suspect is the new direct path’s **cross-thread/system publication chain**. Each producer thread writes a BF16 result into the host-visible send slot; after a CTA barrier, thread 0 participates in a system-scope arrival counter, and the final arriver publishes the host doorbell (`/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3ld_epi.cu:375-405`). The host proxy then posts the corresponding RDMA operation (`/tmp/tf1214-src/zig/src/fabric/tp/roce.zig:366-400`). On receive, the MHC lead CTA observes HCA flags and publishes a GPU-scope ready word; other CTAs wait on that word, and peer data are subsequently read from the receive slot (`/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/mhc_cuda.cu:475-545,557-566`).

This creates a precise audit question: **does the documented CUDA/PTX/NIC ordering guarantee cover every writer thread, CTA barrier, system-scope RMW, host doorbell, and every consumer thread/HCA stripe?** The static code alone does not prove it fails; barriers and transitive ordering may be sufficient on this platform. Nor does it prove that thinking changes the kernel. The MHC tail resets the shared transport state and advances the epoch (`/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/mhc_tail.cuh:114-123`), so epoch/slot lifetime deserves concurrent scrutiny.

A separate suspect is unconditional zero-bounce attention: the output is redirected into the rank’s gather destination (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block_attn.zig:408-412`), and the gather skips its local copy when pointers match (`/tmp/tf1214-src/zig/src/fabric/tp/mailbox_ce.cuh:422-426`). It has no independent toggle in `zeroBounceAttn`, whereas direct MoE defaults on but can be disabled (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block.zig:454-470`). DSpark also uses direct MoE in its own compact/final path (`/tmp/tf1214-src/zig/src/families/deepseek_v41/dspark_emit.zig:403-448`). **Do not label any one of these the proven bug without the isolation test below.**

### Puzzle 2: calibration is not a live-throughput prediction

The cited files do show slower `0129` verify entries, but they also show **draft 3.297 → 3.196 ms and slot 6.228 → 5.387 ms**, which can offset verify cost in a multi-stream scheduler (`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json:2-18,68-69`; `DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/docs/research/profiles/calib-0129-v2-a0c8c0f39b58af10.json:2-18,68-69`). Live throughput additionally depends on accepted tokens, row/slot mix, scheduling and exposed overlaps. Direct MoE is gated at narrow rows, but zero-bounce attention is not restricted to those same rows (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block.zig:463-470,795-805`). Noise or changed thermal/load conditions remain alternatives.

There is also a **receipt mismatch**: the specified `0128` JSON says R24 **82.706 ms**, R48 **143.827 ms**, draft **3.297 ms**, slot **6.228 ms**, not the brief’s 81.07/141.61/3.23/4.96. Its metadata and the `0129` file both show six slots and the same nominal median method, but different timestamps and configuration IDs (`calib-0128-final-4e7c31dd733b69b3.json:19-26,43-50,194-211`; `calib-0129-v2-a0c8c0f39b58af10.json:194-211`, both under the profiles directory above). Resolve artifact provenance before attributing the discrepancy. I did not locate primary `0129` live-throughput or thinking-divergence receipts in the inspected docs; those figures remain user-supplied.

## 3. Two architecture-specific wildcards

1. **Phase-selected L2 retention for compact metadata or Markov/Engram rows.** On `sm_121`, compare no hint, fixed retention and phase-selected retention; treat large EXL3 streams as competitors, not free bandwidth. L2 hints are not pinning and must improve whole rounds (`mindreader/SYSTEMS_RESEARCH.md:135-143`). The separate Spark diagnostic reports ordinary allocations around 234–241 decimal GB/s but explicitly establishes **no physical-placement gain or package decoder** (`vllm-memory-layout/docs/spark-bandwidth-2026-10-06.md:1-8,58-78`). Do not infer a DRAM chip mapping.

2. **Dual-rail, tile-ready direct transport.** Investigate publishing independently complete, correctly aligned MoE tiles to the two CX7 rails while later tiles compute, with per-stripe sequence ownership and an explicit lifetime proof. Current code waits for all row/block arrivals before ringing one doorbell (`/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3ld_epi.cu:395-405`); the receiver waits for active HCA flags (`/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/mhc_cuda.cu:489-525`). This is a new protocol, **not** a knob change: measure extra proxy work and contention, and implement only after `0129` correctness is resolved.

## 4. Cheapest decisive falsification tests

1. **Correctness isolation, minimal GPU.** Reproduce the exact thinking request with token IDs and per-layer checksums; run `0128`, `0129` direct MoE off, then direct on. If divergence persists with direct off, separately build an attention-zero-bounce-off arm; then isolate DSpark direct. Capture both ranks, sequence/slot numbers and first unequal intermediate. **Go:** repeated equality in controls and an independently reproducible first mismatch confined to one arm. **No-go:** promote `0129` if any deterministic gate fails; absence of a failure in a few runs is not proof of safety.

2. **CPU-first calibration/live decomposition.** Reconcile the JSON provenance, then replay logged per-round row counts, active slots, acceptance and costs from paired matched requests. Compare predicted committed tokens per second with observed throughput and bracket control runs. **Go:** a component explains the observed delta and survives held-out paired runs; otherwise report the cause unresolved. Preserve exact sampler fields, per-request receipts, boot/assignment units and full workload mix; do not treat repeated windows as independent treatment assignments.

## Files inspected and confidence

Inspected the cited active source, both calibration JSONs, `0128` report, `0129` patch, live config, transfer facts, and the cited draft-hints, Inkling, 1017, MindReader, K2 and memory-layout research. This was read-only; no GPU test or file change was performed.

**Confidence: 0.78** in the receipt discrepancy and the proposed isolation plan; **0.35** that the publication chain is the actual divergence cause.

**Next step for parent:** run the direct-MoE-off correctness isolation first, retain the first unequal intermediate and both ranks’ transport sequence evidence, and keep `0128` available for rollback.
