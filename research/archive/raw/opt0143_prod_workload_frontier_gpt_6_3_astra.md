> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0143_prod_workload_frontier | Date: 2026-12-22 -->

## 1. Four expanded ideas and operational modes

**Citation key:** `F/` = `/tmp/tf1214-src/zig/src/families/deepseek_v41/`; `Z/` = `/tmp/tf1214-src/zig/`; `R` = `docs/research/2026-12-22_repo_review_and_experiment_plan.md`; `H` = `docs/research/2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head.md`; `P0141`–`P0143` refer to the corresponding numbered files under `zig/patches-upstream/`, listed below. The following are proposals derived from source inspection, not measured optimizations.

### A. Make the sparse indexer's algorithm transitions first-class performance events

The review treats context length as a continuous variable, but this engine has discrete selection-algorithm transitions. `F/block_index.zig:11–19,203–216` caps its CUDA selection plan at eight CTAs × 512 threads × 45 entries = **184,320 keys**, then falls back to Triton `_dtopk`. Candidate-block selection has a separate threshold (`F/block_index.zig:230–247`). The release geometry specifies compression ratios 1 and 2, candidate source layer 20, 512 selected keys and 2,048 eight-key candidate blocks (`F/config.zig:74–82`). Thus the relevant full-scan transition points are around 184,320 and 368,640 tokens, subject to actual emitted layer modes and window bounds, not the review’s generic 128K/512K bins.

Add per-layer counters for effective `nk`, selection implementation, candidate-source status, blocked versus whole execution, and score/top-k elapsed time. Compare identical-prefix runs immediately below and above each transition. If a cliff exists, prototype **exact independently partitioned top-k plus deterministic merge**: each partition retains its best 512 keys using the existing ordering, then merge those subsets. A key outside its partition’s top 512 cannot be in the global top 512. Candidate-block ranking must remain separately correct; do not simply derive it from those 512 winners.

This targets the actual production distribution (`R:95–105,215–218`) without approximate key pruning or changing session representation. Reject if the existing fallback is already faster or the affected layer share is too small.

### B. Replace static row allowances with a deadline-constrained, costed prefill scheduler

`P0141:34–44` correctly waits before charging prefill time when decoders are active. However, `F/kv/sched.zig:23–47` repays debt **after** the piece; `F/kv/sched.zig:522–570` budgets rows before it. Two equally sized pieces can impose radically different writer pauses depending on cached context, selection path, replay, snapshot boundaries and memory pressure.

Keep fair-share debt as the long-term constraint, but add a separate short-term writer-gap budget. Rank 0 maintains conservative service-time estimates indexed by context band, rows, snapshot status and prefill mode. Choose the largest grid-aligned piece whose predicted upper-tail cost fits the remaining pause allowance, subject to the existing memory limit. Preserve minimum progress, checkpoint cuts and the oldest reservation (`F/kv/sched.zig:10–15,535–569,808–819`). For cold buckets, start conservatively and increase only with evidence.

An important extension: price the **whole planned round**, not each piece independently. Multiple small prompts can consume one budget, each incurring fixed overhead. Distinguish encoder pieces from replay finals; replay is the recipe default (`scripts/config.sh:187–189`; `F/forward_prefill.zig:54–58,193–206`). Track whether costly finals escape the ordinary piece allowance. This enables larger pieces opportunistically without promising that a 2,048-row interruption is acceptable.

### C. Introduce reclaim-aware admission instead of draining background writes

The most consequential residual coupling in `0143` is `applyAdmit`: if spilling is required or immediately available pages are insufficient, it calls `settleAll()` (`P0143:236–243`). Meanwhile `planSpill` counts pending releases as available and explicitly accounts for shared page references (`P0143:470–505`). Background saves therefore remove routine blocking but can recreate a synchronization barrier precisely under pool pressure.

Prototype an admission mode that computes the **shortest ordered prefix of pending parks sufficient to satisfy the actual reservation**, settling that prefix only, checking physical availability again, and retaining later jobs in flight. Maintain identical rank decisions through the existing agreement mechanism (`P0143:406–420`). Never reserve against speculative pages. Recheck split-pool residue feasibility, failed writes, restore dependencies and shared-page ownership; scalar released-page counts alone are not a sufficient safety argument.

Add a second limit based on pending physical page bytes and estimated drain time, not just job count. A hundred-thousand-token eviction and a tiny checkpoint should not consume equivalent queue capacity. Preserve the special resident-byte policy’s synchronous semantics until its accounting can be proved (`P0143:455–463`). This directly attacks queue tails without requiring a new KV format.

### D. Benchmark and schedule cached appends by residency transition, not just context

The review’s 0.8–1.0-second append penalty (`R:199–203`) and subsequent evidence of 450–500 ms eviction stalls and catastrophic SSD degradation (`R:254–259`) imply several different mechanisms are being averaged together.

Create four controlled modes: RAM hit without spill; RAM hit triggering unrelated eviction; NVMe hit with free destination pages; NVMe hit requiring spill. Use identical new-token counts and equivalent prefix histories, and record actual restore tier **at execution**, not merely at planning. `P0143:221–233` specifically fixes the distinction because admission may settle a park after lookup. Record bytes read/written, pending jobs, immediately available pages, wait-for-park time and replay-final time.

Then implement one policy intervention: preferentially admit a ready RAM-hit append over a spill-dependent request **only within a bounded age allowance**. Once the blocked request reaches its deadline, reserve the reclaim path for it rather than continually admitting cheap requests. This is more targeted than applying shortest-prompt-first to every request and risks less starvation. Measure total completed turns, p95 queue delay and oldest-request age together.

## 2. Where I disagree with current consensus

**First, fair-share enforcement does not make large pieces intrinsically safe.** The review acknowledges 0.3–0.7-second pauses but makes “the longest pause is acceptable” an unspecified gate (`R:191–197`). Worse, `tools/ab_bench.py:276–277` only includes gaps whose beginning is within 50 ms before reader submission and whose end is within 500 ms after first token. A long writer blackout crossing either boundary can disappear when shorter qualifying gaps exist. Compute every inter-delivery interval intersecting the reader window, retain its full duration and overlap, and explicitly flag missing observations at either edge. Report p95/p99 as well as maximum.

**Second, the current A/B confidence intervals are not sufficient for promotion.** `tools/ab_bench.py:288–300,311–322` flattens samples across legs, then resamples individually within each arm. Concurrent streams share rounds, and repetitions share warmed state and restart conditions. Treating them as independent risks understating uncertainty. Use matched restart blocks, group-level statistics and cluster resampling; report insufficient independent blocks as inconclusive. `tools/ab_bench.py:239–264` also drops failed rows before computing “all streams decoding,” potentially reporting a surviving subset as the complete group. Require expected cardinality and separate failure rates.

**Third, INT4 acceptance parity is not established by the cited evidence.** `H:48–60` uses 16 constructed hidden states and pooled six-stream acceptance of 0.7759 versus 0.7742. Neither demonstrates equivalence under the dominant sampled, long-context workload. The review correctly notes later drafting changes were tested at temperature zero (`R:107`). Compare accepted tokens per GPU millisecond and output-quality checks at matched row shapes, with a prespecified equivalence margin—not only pooled draft acceptance.

## 3. Two architecture-specific wildcards

**GB10 paged-key reuse for the candidate-source layer.** Existing streaming prefill already supports `_stream_rb2` and `_stream_rb4` (`F/block_prefill_select.zig:189–215`), but the candidate source is explicitly excluded from streaming (`F/block_prefill_select.zig:122–127,169–184`). Prototype a candidate-source-specific two/four-row scoring tile sharing paged key loads while producing both per-key scores and eight-key block summaries. The generic CUDA family demonstrates eight-row key reuse (`Z/kernels/cuda/sparse_index.cu:53–68,183–187`), but its Zig wrapper explicitly rejects paged keys and multiple streams (`Z/src/cuda/sparse_index.zig:46–52`). Borrow the reuse pattern, not the incompatible launcher. Preserve causal masks and score reduction order.

**RoCE startup contract matrix, not just an ABI symbol.** `P0142:7–12,28–45,52–58` prevents the observed mismatched-threshold image. Extend startup with bidirectional payload-and-flag canaries at 4 KiB, 10 KiB, 16,384 and 16,400 bytes, plus asymmetric peer lengths. The kernel decides how many rails to wait for using the peer’s padded length. Verify sequence progression and received contents on each active rail before readiness. This catches a matching symbol but broken transport or padding behavior without changing the production collective algorithm.

## 4. Two cheapest decisive falsification tests

1. **CPU-only admission simulation:** extend `0143`’s two-rank slow-store fixtures (`P0143:327–378,542–554`) with shared pages, asymmetric completion, failed parks, split residues and immediate re-hits. Compare full-drain and prefix-settle plans over at least 10,000 randomized sequences. **Go:** zero rank disagreement, page overcommit, restore corruption or leaked references; ≥25% lower simulated p95 admission blocking under queued parks. Otherwise reject.

2. **One-image index-cliff probe:** after host contract checks, use cached single-stream sampled requests at ±4,096 tokens around both predicted transitions, logging actual selection paths and controlling verify rows. Alternate shorter/longer measurements with at least seven paired repetitions and an A/A control. **Go:** confirmed path change plus ≥1 ms/round discontinuity exceeding A/A noise, attributable predominantly to selection. Otherwise deprioritize the partitioned kernel and investigate smooth bandwidth scaling instead.

**Files inspected:** `R`, `H`, `scripts/config.sh`, `tools/ab_bench.py`; `F/{config,block_index,block_prefill_select,forward_prefill,kv/sched}.zig`; `Z/src/cuda/{sparse_index,roce_layout}.zig`; `Z/kernels/cuda/sparse_index.cu`; `zig/patches-upstream/0141-core-0141-count-a-prefill-piece-s-GPU-time-as-prefill-time.patch`, `0142-tp-0142-refuse-a-RoCE-kernel-image-built-for-another-single-HCA-limit.patch`, `0143-sessions-0143-write-saved-sessions-to-NVMe-in-the-background.patch`. No files changed or workloads executed.

**Confidence: 0.87** in source findings; performance hypotheses remain unverified. **Next step:** prioritize the two-rank admission simulation before allocating production GPU time.
