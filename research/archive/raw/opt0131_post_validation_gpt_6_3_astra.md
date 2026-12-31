> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0131_post_validation | Date: 2026-12-21 -->

## Findings — `opt0131_post_validation`

**Recommendation: retain the stack, but make the next optimization cycle about actual execution shapes rather than additional global switches.** The strongest opportunities are correcting speculative cost estimation, specializing the direct-RDMA boundary by workload, and removing synchronous grammar masking. Several apparent bottlenecks are misleadingly named counters.

I inspected the source and calibration artifacts read-only. Below, `F/` means `/tmp/tf1214-src/zig/src/families/deepseek_v41/`, `Z/` means `/tmp/tf1214-src/zig/`, `P/` means `docs/research/profiles/`, and `V` means `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md`. I did not find `ph_0130.json` in the repository; phase values below are supplied telemetry, independently checked against their implementations. The launcher is `start.sh:746`, not `scripts/start.sh`. `scripts/config.sh:98–113` defaults to parallel 4 and 24 graphs; the specified live overrides are important.

### 1. Four remaining high-leverage improvements

**A. Measure and price the actual C5/C6 draft groups, then eliminate the R12→16 padding cliff.**

The new C6 pricing is incomplete. `F/draft/costs.zig:39–56` clamps draft costs to four slots. `F/calib_gpu.zig:230–235,258–269,287–294` calibrates at most four slots, selecting a sparse portfolio of widths and verify shapes. Yet the device actually partitions requests by `activeGroup(width)` and only enables FULL when there is one group (`F/dspark_slots_device.zig:225–240,415–426`). A six-slot draft can therefore have a different number of launches and a different candidate-processing path from the four-slot measurement.

The saved L2-off profile has **no measured W1/W2 costs**, and W5 exists only at S1/2 (`P/calib-0130v2-l2exp0-e4822010bfd1e6c6.json:82–119`). Do not enable narrower widths blindly. First collect `(requested S,W; executed groups,width; FULL; elapsed; accepted tokens)` and price group compositions, not simply `min(S,4)`. Explicitly measure common S5/6 greedy and sampled verify cells instead of extrapolating the S3→4 slope (`F/draft/costs.zig:75–108`).

Then trial **one additional physical R14 bucket**, not a universal expansion. Current buckets jump from 12 to 16 (`F/rowtab.zig:5,18–21`). S4 verify goes 62.011→74.569 ms at logical R12→13; R13–15 are interpolated, not measured (`P/calib-0130v2-l2exp0-e4822010bfd1e6c6.json:187–191`; `F/calib_gpu.zig:455–475`). A 14-row execution could unlock profitable marginal drafts currently rejected by that ~12.6 ms cliff. Require a histogram showing enough R13/14 demand or rejected profitable proposals before spending capture memory.

**B. Split direct-RDMA selection between backbone and DSpark, and between physical row buckets.**

The 0129 mechanism remains costly even after reducing arrival atomics. The down epilogue writes both local output and mapped send buffer, then executes a system fence and system-scope atomic (`Z/kernels/cuda/exl3_block/x3ld_epi.cu:397–423,452–459`). The receive side still performs leader polling, follower wakeup, and follower acquisition of each active HCA flag (`Z/kernels/cuda/deepseek_v41/mhc_cuda.cu:490–525,531–565`). This is not a free replacement for the original collective.

Replace the single cached decision (`F/block.zig:449–460`) with capture-time policy keyed by **backbone/DSpark × physical R × padded payload/rail count**. Retain direct mode where measured beneficial, but permit the old path for large backbone verifies while retaining direct DSpark. Separately toggle the newly added DSpark zero-bounce write. It applies only to noncompact attention; the compact final path uses separate buffers (`F/dspark_emit.zig:413–436`). Preserve all system-scope visibility and graph-split protections (`F/round_graph.zig:39–50`). This is preferable to reverting the entire fusion.

**C. Keep grammar masks on-device; stop downloading the vocabulary to apply a bitset.**

`F/grammar_gpu.zig:193–205` already stages and distributes masks. But `:208–231` downloads each constrained logits run, synchronizes the entire stream, runs a CPU loop, then uploads the logits. This happens before both greedy and sampled picks (`F/forward_sample.zig:40`; `F/sampling_gpu.zig:126,602`).

First implement a stream-ordered CUDA mask kernel reading packed words and writing `-inf` for disallowed local columns. Preserve rank-local global-token offsets, missing-word rejection, and once-only masks (`F/grammar_gpu.zig:101–118,227–230`). Then fuse the predicate into local argmax/top-k when practical. Keep grammar state advancement and branch pruning on Grace (`Z/src/core/lanes/grammar_window.zig:23–45`).

The supplied 38.948 ms is **not** the removable masking cost: it includes queued GPU work drained at synchronization. Use CUDA events around the actual transfer/kernel and compare end-to-end structured generation. Even eliminating the entire reported interval would represent only 0.557 ms averaged over all 11,809 rounds; target structured workloads specifically.

**D. Make JsonCopy compete with ordinary suffix proposals instead of being their last resort.**

`F/draft/lookup.zig:429–455` consults the JSON shadow only when the ordinary proposal is empty. A short raw match can suppress a much longer escaped continuation. Both then use the same length-band confidence and scalar verify pricing (`:461–478`), although JSON feedback is separately observed (`:506–508`).

Once the escape cue activates, score both candidates when raw confidence is low or the raw continuation crosses an escaping boundary. Maintain separate acceptance statistics per source and choose the higher expected surplus, retaining EOS/vocabulary guards and target verification. Add a cursor for the escaped source analogous to the existing raw cursor (`:134–161`). This targets mixed natural-language/code/tool responses rather than retesting the already excellent pure-copy case. Report actual wall throughput separately: 512/3.48 = **147.1 tok/s**, not 173.5; those figures evidently use different time denominators.

### 2. Where I disagree with current interpretation

**The calibration comparison mixes files.** `P/calib-0128-final-4e7c31dd733b69b3.json:3–18,68–69` records R2 **27.337**, not 26.25. `P/calib-0130v2-l2exp0-e4822010bfd1e6c6.json:3–18,68–69` records R8 **42.620** and slot **5.601**, not 42.8/5.84. The latter values correspond to L2-on (`P/calib-0130v2-238f1d9098ca2005.json:10,69`). Correct off-minus-0128 deltas at R1/2/4/8/16 are **+0.203/+0.310/+0.257/+0.500/+1.141 ms**. R10/11 actually improved. This is shape-dependent, not uniform regression.

**The 3.196→3.320 ms bounce does not establish a general draft regression.** `F/calib_gpu.zig:186–196` overwrites scalar draft with narrow S1. Compare `P/calib-0129-v2-a0c8c0f39b58af10.json:68–80` against the L2-off profile `:68–80`: narrow S1 +124 µs, S2 +11 µs, S3 +66 µs, S4 **−7 µs**; wide S1/S2 **−12/−6 µs**. Calibration uses only three to five interleaved passes (`F/calib_gpu.zig:307–308,430–438`). The S1 anomaly deserves isolation, not a DSpark-wide rollback. Width selection also depends on slot-specific EMA and thresholds (`F/draft/depth.zig:108–115,364–381`), confounding C1/C4 comparisons.

**The direct-RDMA tax is not proven repaired.** `V:39–42` attributes the v2 tax to atomics and coefficient placement, but v2 R16 60.906→current 60.491 recovers only 0.415 ms of 1.556 ms versus 0128. The latest direct-off counterfactual is missing.

**Neither Engram nor graph timing is a clean stall measurement.** `F/forward_engram.zig:62–72,91–101` times both synchronous row construction and gate arming; `F/engram_gate.zig:260–278` includes previous-buffer synchronization. `F/batch.zig:248–260,293–320` includes transaction setup, fingerprinting and captures inside `launch_ns`. Subtract captures and separate replay-only timing before targeting the advertised 396 µs. Likewise `draft.wait` nests inside `draft.pass` (`F/phases.zig:22–29`).

### 3. Architecture-specific wildcards

1. **Grace-managed deadline-aware Engram cache.** Reserve an initial 256–512 MiB per rank, not all available headroom. Track per-layer reuse and late-on-critical-path misses, admit repeated misses preferentially, and split speculative pending batches from urgent reads. Current pending hits wait by whole batch (`F/engram_rows_linux.zig:263–291`); prefill already reads ahead (`F/forward_prefill.zig:400`). Use a P-core for deadline completions, E-cores for admission bookkeeping. Reject if GPU gate stalls are already hidden.

2. **Payload-aware CX7 rail crossover.** The receive kernel hardcodes single-HCA operation at ≤16,384 padded bytes (`Z/kernels/cuda/deepseek_v41/mhc_cuda.cu:490`). Benchmark coordinated sender/receiver crossover thresholds by actual payload and peer completion skew. Two rails can increase tail latency for tiny messages. Preserve matching protocol on both ranks; this is distinct from changing RoCE block count or NCCL channels (`scripts/nodes.sh:276–291`).

### 4. Two cheapest decisive tests

1. **CPU-first pricing replay:** replay recorded per-slot confidences, group shapes, accepted depths and bucket choices through existing versus corrected cost tables. **Go** if ≥3% predicted improvement on held-out C4/C6 traces with ≤0.5% C1 loss; otherwise reject. Validate surviving shapes with short GPU measurements before shipping.

2. **Minimal paired GPU factorial:** fixed prompts, fixed widths, warmed captures, unchanged clock-lock, randomized ABBA direct backbone on/off × DSpark zero-bounce on/off; measure S1 W3/W5 and R8/12/16 independently, ≥20 paired observations. **Go** for specialization if R16 saves ≥0.5 ms or S1 W3 ≥75 µs with paired confidence excluding zero, exact fixed-shape outputs, no gate failures, and no >1% C6 loss. Otherwise retain current execution.

**Files inspected:** all four patch headers/diffs, launcher/configuration, validation report, four calibration profiles, and cited patched CUDA/Zig implementations. No files modified or live tests run. **Confidence: 0.91** for code and measurement interpretation; proposed speedups remain hypotheses. **Next step:** prioritize the paired shape-specific direct-RDMA test before another combined build.
