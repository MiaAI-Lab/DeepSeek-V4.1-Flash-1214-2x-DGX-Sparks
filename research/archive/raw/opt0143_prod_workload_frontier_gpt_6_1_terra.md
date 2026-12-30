> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.1-terra | Swarm: opt0143_prod_workload_frontier | Date: 2026-12-22 -->

## 1. Net-new or expanded ideas

**Scope.** The engine source inspected under `/tmp/tf1214-src` ends at `0135`; observations about `0141`–`0143` come from their patch files, not an applied tree. The proposals below preserve stock weights and do not require changes to `block.Options`. They are hypotheses, not measured gains.

### A. Exact, context-aware sparse-index streaming for decode

At long context, decode computes scores across the visible compressed-key set, materializes them, and then selects top-k; the blocked path additionally materializes 64-bit sort keys (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block_index.zig:93-109`, `:146-175`). Prefill already has an exact split-stream selection and merge path, although its existing eligibility excludes candidate-source layers (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block_prefill_select.zig:122-127`, `:189-207`; `/tmp/tf1214-src/zig/src/families/deepseek_v41/longpf.zig:8-23`).

Prototype a **decode-specific exact streaming selector**: score a tile, retain its local top-k, and merge using the existing score-plus-position ordering. Candidate-source layers also need exact per-block maxima for their downstream reindex consumers; do not silently reuse the prefill eligibility rule. This targets the 62% of decode time at ≥128K rather than an unrepresentative short-context kernel (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:95-105`).

Measure score time, selection time, scratch bytes, and total round time separately. Require identical selected positions and counts, including ties, masking and page boundaries; reject any approximate shortcut. The hypothesis may fail if repeated top-k merge overhead exceeds saved memory traffic, especially for one-row decode.

### B. Shared-index-key reuse across cached-append rows

A 500- or 4K-token append has many query rows scanning largely the same old prefix. Prefill’s `_scores` grid currently has a query-row dimension and 64-key tiles (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block_prefill_select.zig:39-70`). Its streaming path already offers row groups of two and four, but only for eligible non-candidate-source layers (`:122-127`, `:208-237`).

Investigate a **shared-key tile** for candidate-source scores as well: load a 64-position FP8 key tile once into shared memory, evaluate several query rows, and emit exactly the existing score and candidate-block ordering. Choose row count from context and shared-memory pressure, not a global fixed choice. This goes beyond “profile appends”: it targets repeated prefix-key reads and the candidate-source exclusion specifically.

The possible failure is register/shared-memory occupancy or changed floating-point ordering, not just throughput. Require selection equality under the engine’s reference tie policy, both ranks, ragged rows, and append positions around compression boundaries. The reported extra 0.8–1.0 s is a symptom, not evidence that indexing is its cause (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:199-203`).

### C. Backpressure as a joint KV, session and Engram resource policy

`0143` counts in-flight parks as eventually reclaimable but must settle them before their pages can actually be taken; a resident-byte policy can force a synchronous settlement (`zig/patches-upstream/0143-sessions-0143-write-saved-sessions-to-NVMe-in-the-background.patch:406-421`, `:459-479`). Meanwhile Engram issues NVMe reads through io_uring, AIO or reader threads and records wait and byte counters (`/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_rows_linux.zig:26-37`, `:75-92`).

Introduce a **bounded, two-rank-agreed parking-credit policy** based on pending bytes, reclaimable page debt, disk headroom and measured Engram read latency—not just number of pending jobs. Stop initiating low-value parks when they threaten decode’s reads; prefer retaining a reusable session or dropping an explicitly disposable covered snapshot. Never count pending pages as *physically free*. Apply hysteresis to avoid oscillation, and preserve rank-identical decisions and existing failure cleanup.

This is a hypothesis that async session traffic can interfere with foreground inference, not proof it currently does. Instrument per-rank queue age and read p99 before changing policy. Protect edited-old-turn hit rate and ensure full-disk behavior still serves the request.

### D. Context-priced speculative depth, not merely five- and six-stream calibration

Draft costs cover one to four slots and extrapolate beyond that (`/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/costs.zig:5-14`, `:38-54`). But long-context verify costs can differ substantially even at the dominant one or two streams, while the review’s calibration concern focuses on five and six (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:139-141`).

Add **coarse context buckets and prefill-overlap state** to the runtime pricing table, outside session-serialized options. Use measured verify milliseconds and accepted tokens per round to choose depth; keep the target verifier and its sampling semantics unchanged. Start with offline replay of recorded policy events (`/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/acclog.zig:1`) and only later collect counterfactual GPU timings. Logged outcomes do *not* reveal the acceptance of unchosen drafts: an offline policy replay alone cannot establish a speedup.

This could reduce expensive rejected long-context verification, or justify *more* drafts when avoiding another round dominates. Gate separately on sampled thinking traffic and p95 latency, not acceptance percentage alone.

## 2. Where I disagree with the current consensus

1. **Fair-share accounting is necessary, but a blocking wait is not necessarily the best steady-state scheduler.** `0141` waits for GPU completion before charging the piece (`zig/patches-upstream/0141-core-0141-count-a-prefill-piece-s-GPU-time-as-prefill-time.patch:38-42`, `:252-255`). Its fake test establishes attribution for a serialized pending-work model (`:56-62`), not that host synchronization is free or that the measured interval excludes unrelated queued work. Compare it with event-timestamped debt charged at a later safe planning boundary; retain deterministic two-rank ordering. The existing fix may still win; this is a performance and measurement objection, not a correctness claim.

2. **The new harness is not yet a decisive production proxy.** Warm-up discards the actual generated assistant response and inserts literal `"OK"` despite thinking being enabled and `max_tokens=4` (`tools/ab_bench.py:63-68`, `:114-121`). A subsequent request may therefore share less of the prefix than intended. Verify actual `cached_tokens` and warm completion content before admitting a sample. The harness also counts SSE delta events as tokens (`:84-90`, `:226-229`), which is valid only if one content-bearing event equals one token; validate against usage counts. Failed members are excluded before group aggregation, so an incomplete group can appear as a smaller successful group (`:239-245`, `:259-264`). Require the expected membership and report failures as outcomes.

3. **Do not treat independent-request bootstrap intervals as independent-restart evidence.** `compare()` pools request samples across legs and independently resamples them (`tools/ab_bench.py:288-300`, `:311-324`), although requests share restart, thermal, cache and temporal conditions. Use paired or clustered bootstrap at the leg/block level and preserve A-B-B-A ordering. The review’s seven-per-arm suggestion is a useful starting point, not a validated sample size for long-context runs (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:153-161`).

## 3. Two architecture-specific wildcards

**Engram speculative I/O.** Engram indices are deterministic hashes of token IDs and up to eight-token history (`/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_host.zig:6-9`, `:67-86`); its source exposes asynchronous issue and later blocking retrieval (`:11-20`). For a small set of proposed draft continuations, issue *bounded, low-priority* reads before verification, promote only rows on the accepted path, and cancel or deprioritize the rest. Existing window read-ahead already exists, so measure incremental benefit rather than calling basic prefetch novel (`/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_engram.zig:75-83`, `:127-143`). Guard against cache pollution and contention with session writes; hashes must use each branch’s exact history.

**Small-row split-KV deduplication over RoCE.** At ≤16 rows the exchange sends dense `n × K` rows, while larger windows can use a union (`/tmp/tf1214-src/zig/src/families/deepseek_v41/block_attn.zig:101-118`). Measure repeated selected positions across speculative rows and streams. If duplication is high, pack unique 584-byte records plus a lossless inverse map, retaining exact selection order and handling rank ownership and buffer lifetime. For TP=2, evaluate the 16-KiB one-HCA threshold explicitly: reducing bytes may change the rail path, and host and fatbin must agree (`zig/patches-upstream/0142-tp-0142-refuse-a-RoCE-kernel-image-built-for-another-single-HCA-limit.patch:7-12`, `:28-45`). Do not assume fewer bytes automatically means lower latency.

## 4. Two cheapest decisive falsification tests

1. **CPU-first harness and trace audit.** With saved SSE/request records, independently reconstruct generated text, event-to-token multiplicity, cached-prefix counts, expected group membership and leg-level confidence intervals. Include synthetic warm responses that do not equal `"OK"` and one failed member of a two-stream group. **Go:** every reported group has all expected members; cached-token count confirms the intended prefix; event rates agree with token counts within 1%; clustered intervals support the same direction. **No-go:** any systematic mismatch or a material verdict reversal. This validates measurement, not GPU performance.

2. **One-restart, instrumented long-context screen.** After applying and host-testing the intended patch set in a separate controlled run, use warmed 128K and 300K contexts, one and two sampled thinking streams, and 500/4K cached appends. Capture per-rank score/select, Engram wait, park bytes/age, round and TTFT timings, plus actual cached tokens. Interleave repeated observations within the same image; include an unchanged A/A baseline. **Go for the index prototype:** index score/select accounts for ≥10% of median round time or ≥15% of append TTFT in at least one production-relevant cell, and the proposed exact implementation preserves all selected IDs/counts on a representative capture. **No-go:** neither contribution threshold is met, or any selection mismatch occurs. Escalate to restart-level A/B only after this screen; do not infer causal speedup from profiling alone.

## Verification and handoff

**Files inspected:** the two named research receipts; `tools/ab_bench.py`; `scripts/config.sh`; patches `0141`–`0143` and `0142`; and the cited `/tmp/tf1214-src/zig/src/families/deepseek_v41/` index, attention, Engram, long-prefill and draft-cost source files. No files were changed and no tests or GPU runs were executed. Previous swarm syntheses were not read.

**Confidence:** 0.83 in the cited code observations; materially lower for projected performance, which remains unmeasured.

**Next step for parent:** prioritize the CPU harness audit, then collect the per-phase long-context screen before selecting an optimization to implement.
