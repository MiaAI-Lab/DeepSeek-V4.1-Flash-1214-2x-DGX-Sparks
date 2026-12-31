> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Reviewer: google.gemini-4-carbon | Date: 2026-12-26 -->

### 1. Critical Audit of Current Results (PRs `#331`–`#344` & 2026-12-26 Overnight Findings)

Across all verified campaigns on `spark-pair-01` (`docs/research/BENCHMARK_REGISTRY.md:467-481`), every real end-to-end gain on 2× GB10 (`sm_121`, 48 SMs, 273 GB/s unified LPDDR5X) obeys a strict three-part law (`docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md:46-52`): it either **(1)** cuts `>= 100 MB/round` of LPDDR5X weight/activation traffic ([PR #339](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/339), [PR #343](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/343)), **(2)** removes synchronous CPU/GPU/NVMe stalls from the critical path ([PR #331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331), [PR #334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334), [PR #341](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341), [PR #342](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/342), [PR #344](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/344)), or **(3)** yields lossless accepted draft tokens ([PR #338](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/338)). Sub-1-MiB RoCE tweaks, PDL chains, CPU helper threads, and graph-cap bumps (`GRAPHS_MAX=96`, `+0.1%` cold / `-0.3..-0.9 GiB` RAM, `BENCHMARK_REGISTRY.md:476`) all measured `~0%`.

#### Exact Decomposition: PR `#343` (`+2.0%`) vs `PF_ROUTER_TC=1` (`+4.58%`)
On 100K cold prefill (`15.729 TFLOPs` across 40 MoE layers, `[100000, 5120] × [384, 5120]^T`), `p1-ovl-rtc` hit `2,990 tok/s` (`33.445 s`, `+4.58%` / `-1.532 s` vs `p1-base` `2,859 tok/s` = `34.977 s`), while PR `#343` (`tf_dsv41_router_gemm_exact`) hit `2,916 tok/s` (`34.294 s` vs `2,858` = `34.989 s`, **`+2.03%` / `-0.696 s`**, `BENCHMARK_REGISTRY.md:474,481`). Where did the remaining `2.55%` (`0.836 s`) go?
1. **`+0.66%` (`0.231 s`) was `PF_OVERLAP=2`, not the router:** `p1-ovl-rtc` stacked `PF_ROUTER_TC=1` atop `p1-ovl` (`PF_OVERLAP=2 PF_OVERLAP_SITE=1`, `2,878 tok/s` = `34.746 s`, `BENCHMARK_REGISTRY.md:474`). Pure `PF_ROUTER_TC=1` saved **`1.302 s` (`+3.89%`)**, leaving a **`0.606 s` (`1.86%`)** true router gap (`~0.83 s` in `#343` vs `~0.22 s` in cuBLASLt Tensor Core).
2. **`~0.40–0.44 s` (`~1.2–1.3%`) is an irreducible Blackwell physics floor:** GB10's 48 SMs sustain `~25–27 TFLOP/s` FP32 SIMT FMA (`15.729 TFLOPs → 0.58–0.61 s` pure FMA floor) vs `~150–250 TFLOP/s` on BF16 Tensor Cores (`~0.11 s` compute). Because `HMMA.16816.F32.BF16` sums 8–16 K-products in an internal accumulator before rounding, **no Tensor Core kernel can match** `gemv_kernel`'s 160 strided `__fmaf_rn` roundings (`docs/research/reviews/2026-12-26_pf_router_tc_root_cause_and_bit_exact_fix.md:64-66,80`).
3. **`~0.17–0.20 s` (`~0.5–0.6%`) is micro-architectural overhead inside `#343`:** Inspecting `engine/0156-dsv41-0156-bit-exact-tiled-router-gemm.patch:49-177,269`: (a) inner loop `:132-146` issues `32` INT32 shift/mask ops (`<< 16`, `& 0xffff0000u`) per `128` `FFMA`s on GB10's unified FP32/INT32 pipes (`+25%` ALU cycles = `~0.15 s`); (b) `65,536 B` SMEM exceeds half of GB10's `101,376 B` max SMEM, pinning residency to **1 CTA/SM** (`25%` thread occupancy) across 20 synchronous `__syncthreads()` barriers without `cp.async`; and (c) separate `tf_dsv41_router_select_logits` (`:269`) round-trips `12.28 GB` of FP32 `a.lg` through DRAM (`~35–45 ms`). At most `~0.08–0.12 s` (`~+0.3%`) is bit-exactly recoverable (`BM=32, BN=16` `32 KiB` `cp.async` at `2 CTAs/SM` + fused selection) — low ROI next to bigger targets below.

#### Performance & Verification Edge Cases Left Open in PRs `#331`–`#344`
- **PR `#339` (`0151` mid-M `lin2`):**
  1. *Missed `Ops.linear` (`lm_head`):* `#339` upgraded `lanes2_kernel` to `multiTile(M)` (`M=17..64`, `engine/0151-dsv41-0151-mid-m-lin2-multi-tile.patch:281`), but left `Ops.linear` gated on `twoTile(M)` (`M <= 32`, `engine/zig/src/cuda/exl3_block_dense.zig:359`), so `head` (`248.2 MB/rank/pass`) still falls back to 16-row `linear_kernel` at `M=33..64`.
  2. *Unrecalibrated `verify_multi`:* Benchmarks reused stock calibration `a614c9208d9134e6` (`BENCHMARK_REGISTRY.md:475`), so `Depth` still prices `R > 16` rounds at pre-`#339` verify costs.
  3. *`DRAFTS=0` concurrent log:* `exact-cmp-lin2v2-d0.log` matched `23/23` deterministic cases (`BENCHMARK_REGISTRY.md:475`) but showed `31/39` against an older `exact-d0s.json` with intra-run `solo != conc` drift (`2026-12-25_unexplored_performance_frontier_roadmap.md:70`); record a same-day matched `DRAFTS=0` reference when stacking.
- **PR `#344` (`0156`–`0157` `SESSION_ASYNC`):**
  1. *`W8` filler dilution & `ab_bench.py:244` bug:* `tools/ab_bench.py:242-246` runs `self.a.evictions` tiny `1,500`-token `W8/other` prompts (`n=144` samples dominated by prefill, diluting `-55%..-61%` eviction savings into a `-1.2%` mean `724.3 → 715.9 ms`), calls `nvme_settled()` at `tools/ab_bench.py:244` **without `self.a.peer_shell`** (ignoring rank-1 NVMe writes), and settles NVMe *before* `W8/200K+500 evicted` (testing idle restore rather than restore-under-park contention).
  2. *Missing `DRAFTS=0` gate & patch collision:* `/tmp/dsv41-up/overnight_phase4.sh:86-99` verified `exact.py` only at `DRAFTS=1`, and `#344`'s `0156` + `env_validate_test.zig` (`[4]usize{ 134, ... }`, `engine/0156-...patch:36`) directly collides with PR `#343` (`engine/0156-...patch:189`).
- **PR `#341` & Local Config Hygiene (`PRE-0`):** `kv/sched.zig:176` still defaults `owe_alone = true` unless `PREFILL_OWE_ALONE=0` is set, and local `scripts/config.sh:530-532` still silently injects `SESSION_ASYNC=1`, `DSPARK_INT4_HEAD=1` (`-177.5 MiB/rank`), and `L2PF_EXPERTS=64` (`+1.3 ms` `W1/2` regression).

---

### 2. Top Ranked Follow-Up Investigations for More Performance

*(DRAM math separates `273 GB/s` peak floors from realistic `195–215 GB/s` effective GB10 wall-clock savings.)*

#### Rank 1 [Multi-Stream / Copy `C4/C6`] — `WP-01`: `linear2_kernel` `M=33..64` Multi-Tile for `lm_head` + Post-`#339` Cost Recalibration
- **Bottleneck & Quantified Headroom:** At `M=33..64` (`C4/C6` copy & burst verify), `block_moe.zig:409` (`upstreamKit("head", ...)` → `Ops.linear` with `.f32_kit`, `kernels_replay_experts.zig:33`) falls back to 1-tile `linear_kernel`, reading `head` (`K2=12`, `5120 × 64,640` @ 6 bpw = **`248.2 MB/rank/pass`**, `fixtures/dense-k2.txt:496`) 3–4× per round instead of 2× (`248.2–496.4 MB/rank/round` wasted; `8` index layers' `ix_wk` and DSpark `head` also benefit). *DRAM ceiling:* `0.91–1.82 ms/rd` @ 273 GB/s; *realistic net wall-clock:* **`1.2–2.3 ms/rd` (`+1.0–2.0%` on `C4/C6`)** plus unlocked depth allocation once `verify_multi` is recalibrated.
- **Exact Code Anchor & Mechanism:** `engine/zig/kernels/cuda/exl3_block/lin2.cu:193-345` (`linear2_kernel`) and `engine/zig/src/cuda/exl3_block_dense.zig:359` (`twoTile(M)` → `lin2.multiTile(M)`). Wrap `linear2_kernel` in `for (int base_m = 0; base_m < M; base_m += 32)` matching `lanes2_kernel` (`lin2.cu:13-267`), indexing counters via `pass_idx = (base_m >> 4) + pass` (`L.head.cnt` at `block.zig:598` already allocates `8 * (N/128)` slots = **0 VRAM**), clamping inactive `u=1` pointers before unconditional `xh` loads (`lin2.cu:249`), and keeping `Z` at full-`M` stride.
- **Anti-Pattern Immunity:** Identical ascending-`kt` `mma16816`, warp-sum, and split-K reduction order (**0 ULP**), `0 B` extra VRAM, `redSmem <= 32 KiB`.
- **Cheapest Decisive Falsification Test:** On-device `memcmp == 0` for `M ∈ {33, 48, 49, 64}` (`SK=1` & `SK=2`), then 1-boot `bench_patches.py --workloads C4,C6`. **Go Gate:** `0` ULP (`23/23` `exact.py`) and `>= -1.2 ms/rd` on `C4/copy` or `C6/copy`.

#### Rank 2 [Cold Prefill `100K/400K`] — `WP-23D`: Decoupled `PF_MOE_FP16_Y` (and `BF16_Y`) on FP16 `x3gm3`
- **Bottleneck & Quantified Headroom:** On every 2,048-row prefill segment (`P = 12,288` expert-token pairs × `D = 5,120` × 40 layers), `gm3_kernel` (`MATS=1`) writes FP32 `a.y` (`251.66 MB/layer`) and `combine_add_kernel` immediately re-reads it (`503.3 MB/layer` = **`20.13 GB` DRAM traffic per 2K segment**, **`986.5 GB` across 100K prefill**). Halving `a.y` to 2-byte FP16/BF16 cuts **`493.2 GB`/rank** on 100K (`1.97 TB` on 400K). *DRAM ceiling:* `1.81 s` @ 273 GB/s; *realistic net wall-clock:* **`1.1–1.6 s` on 100K (`+3.2–4.8%`, `2,916 → ~3,010–3,055 tok/s`)**, recovering almost all of `set1`'s non-FP8 speed without E4M3 quantization.
- **Exact Code Anchor & Mechanism:** Remove the `gm_fp8 != null` refusal in `engine/zig/src/families/deepseek_v41/serve_knobs_apply.zig:88`, template `gm3_item`/`gm3_kernel` (`MATS=1` store at `engine/zig/kernels/cuda/exl3_block/x3gm3.cu:236-242`) on `half`/`__nv_bfloat16`, move `combine_add_{f16,bf16}` into `exl3_experts.cu`, and wire `kernels_replay_experts.zig:407`. Test **FP16 `y` first** (10-bit mantissa has `8×` tighter rounding than 7-bit BF16 before the 6-expert weighted FP32 sum).
- **Anti-Pattern Immunity:** `0 B` extra VRAM (shrinks `y` workspace footprint by 50%); avoids `PF_MOE_FP8`'s 3-bit E4M3 weight/activation truncation.
- **Cheapest Decisive Falsification Test:** Log `max|y|` across `exact.py` (`< 65,504`), then 1-boot screen (`exact.py` `D=0`/`D=1` + `2× 100K` cold read). **Go Gate:** `>= +2.5%` cold 100K; promote as **default** if `23/23` exact, else ship as bounded opt-in if `>= 21/23`.

#### Rank 3 [Multi-Stream `C4/C6` & `W1/2` Verify] — `WP-02` (Phase 1): `x3ld_epi` `MT=2` Two-Row-Tile Pass + `MODE=0` PTX MCM Fix
- **Bottleneck & Quantified Headroom:** At `M=17..64`, `x3ld_epi` (`engine/zig/kernels/cuda/exl3_block/x3ld_epi.cu:128-140`) processes one 16-row `mtile` per CTA, re-reading every shared expert (`K2=10` on `L0..3`, `K2=12` on `L4..39` = **`522.0 MB/rank/pass`**, `2026-12-25_unexplored_performance_frontier_roadmap.md:219,564`) 2× at `M=17..32`, 3× at `M=33..48`, and 4× at `M=49..64` — wasting **`522 MB/rank/rd` at `M=17..48`** (`W1/2` wide/verify & `C4`) and **`1,044 MB/rank/rd` at `M=49..64`** (`C6`), plus hot routed experts with `>= 17` members. *DRAM ceiling:* `1.91–3.82 ms/rd` @ 273 GB/s; *realistic net wall-clock (accounting for L2 reuse & `MINB=2` occupancy):* **`2.0–4.2 ms/rd` (`+1.5–3.0%` on `C4/C6`, `+0.8–1.5%` when `W1/2` hits `M > 16`)**.
- **Exact Code Anchor & Mechanism:** `x3ld_epi.cu:125-245` and `engine/zig/src/families/deepseek_v41/block_moe.zig:295-309`. Pair two 16-row member tiles (`MT=2` pass, `acc[2][NT][2][4]`, `__launch_bounds__(128, 2)` `<= 255` regs, `0` spills), index `members[u * maxm + offset]` keeping `-1` sentinels, update ticket sizing/arrivals (`mats * SK` for `gateup`, live slots for `down`), and upgrade `MODE=0` (`x3ld_epi.cu:226-237`) from `__threadfence()` to `fence_acq_gpu()` + `atomic_add_acq_rel_gpu`.
- **Anti-Pattern Immunity:** Strictly preserves per-tile `ld_tiles` MMA, warp-sum, and split-K order (**0 ULP**); `32,768 B` static SMEM unchanged; `0 B` VRAM.
- **Cheapest Decisive Falsification Test:** Check `nvcc --ptxas-options=-v` (`0` spills) + standalone `x3ld_epi` GPU microbench at `M=24, 32, 48, 64` (`memcmp == 0` vs `MT=1`). **Go Gate:** `>= 12%` kernel speedup at `M=32/48` before full serving build.

#### Rank 4 [Decode `W1/1`/`W1/2` & `C4` Policy] — `WP-04`: Per-Slot Drafter Calibration Isolation (`SlotCal`) + Batch-Wide `is_sampled` Fix
- **Bottleneck & Quantified Headroom:** Process-global `d.cal`, `d.sampled_cal`, `d.agg`, `SibCal`, and batch-wide `is_sampled` ORing (`engine/zig/src/families/deepseek_v41/draft/depth.zig:139-156,364-394,649-677`) leak `0.97`-acceptance copy/JSON history into subsequent prose/tool slots (over-drafting `1–2` wasted rows/round = **`+2.5–6.0 ms/rd` verify penalty**) while one `T > 0` stream forces greedy co-tenants onto `sampled_cal` + `DS_COMPACT` (`W=3 → J=2`), costing **`5–12%` greedy tok/s** in mixed `W1/2` and `C4` serving.
- **Exact Code Anchor & Mechanism:** `draft/depth.zig:139-173,450-473` and `draft/calib.zig:35-110`. Move `Calibration` + `SibCal` into per-slot `SlotCal` seeded from the immutable boot prior on `Depth.reset(slot)`, and scope `sampled_cal` selection per slot rather than batch-wide OR.
- **Anti-Pattern Immunity:** Target verification is untouched (**lossless target distribution**); `< 64 KiB` host RAM; eliminates cross-workload A/B contamination (`GM` after `JC`).
- **Cheapest Decisive Falsification Test:** `$0` Zig host test (`zig build test-dsv41-draft`) proving `run(JC → W1) == run(W1)` depth choices + mixed `1 greedy + 1 sampled` stream simulation. **Go Gate:** `0` cross-slot state leakage and `>= +4%` greedy tok/s in mixed `1 greedy + 1 sampled` Spark probe.

#### Rank 5 [Long-Context `>128K` Session Switching] — `WP-08`: Markless Prefix-Limited Partial NVMe Restore for Edited / Truncated Prompts
- **Bottleneck & Quantified Headroom:** In `engine/zig/src/sessions/store.zig:201`, `Store.findInside` rejects any NVMe entry where `pagesFor(e.pos) > pagesFor(prompt.len)`. Editing or truncating a cached `300K–400K` chat down to `150K` triggers a **100% miss** and `50–135 s` cold re-prefill instead of reading `150K × 1,790 B = 268.5 MB/rank` (`~65 ms` NVMe at `4.5 GB/s` + `~0.92 s` `2,672`-row `ced.rewindRows` encoder replay = **`~1.1 s` total**, saving **`49–134 s` (`-97%` TTFT)**).
- **Exact Code Anchor & Mechanism:** `src/sessions/store.zig:193-204` (`findInside`), `src/sessions/disk.zig:350-405` (`readExtents` already slices `[lo, hi)` chunks and verifies per-chunk digests!), and `F/sessions_gpu.zig:498-511`. Allow oversized NVMe entries when `rewind` is active (`#316` recipe default `SESSION_REWIND=1`), reading only page extents up to the divergence boundary with `want_blobs = false`.
- **Anti-Pattern Immunity:** Reuses existing `ced.rewindRows` (`2,672` rows) and per-chunk SHA/digest checks; `0 B` permanent VRAM.
- **Cheapest Decisive Falsification Test:** Extend `zig build test-sessions` (`$0` CPU) with a `400K → 150K` edit on NVMe-evicted entry verifying `bytes_read` scales with `150K` (`<= 42%` of file) + bit-identical rewind output on 1 Spark boot (`W6/edit`). **Go Gate:** `W6/edit` evicted TTFT drops `> 80%` with `0` digest/rank mismatches.

#### Rank 6 [Multi-Turn `>128K` Follow-Up TTFT] — `WP-05`: Turn-End `L20` CED Stash Save (`saveTurn`) Under `PREFILL_MODE=replay`
- **Bottleneck & Quantified Headroom:** `engine/zig/src/families/deepseek_v41/target.zig:852,862` skips `saveTurn` whenever `own_prefill and prompt_tail == .verify` (`replay` mode), discarding generated reply KV/CED state at turn end and forcing the next turn to re-prefill the entire assistant reply (`500–4,000` tokens = **`175–1,400 ms` wasted prefill** on `100K–400K` follow-ups; at `400K+4000`, PR `#331` still takes `2,967 ms`, `BENCHMARK_REGISTRY.md:468`). Saving the 5-role `L20` CED stash (`6.262 MiB/slot`, `block_prefill.zig:338-347`) cuts follow-up TTFT by **`150–1,100 ms` (`-25% to -45%` atop `#331`)**.
- **Exact Code Anchor & Mechanism:** `F/target.zig:851-865`, `F/batch.zig:352-358`, and `F/sessions_gpu.zig:155-190`. Extend the 128-row `s.ced.{x,out,pre,post,comb}` ring across both prompt-tail verify and decode `Batch.keep` (handling replies `< 127` tokens), then persist at `releaseNow`.
- **Anti-Pattern Immunity:** `s.ced` (`6.262 MiB/slot`) is already allocated in `replay` mode (`0 B` new VRAM); keeps `ced.zig:14-17` tag separation intact.
- **Cheapest Decisive Falsification Test:** Single-boot multi-turn test comparing uninterrupted 256-token decode vs 2×128-token `saveTurn` resume (**Go Gate:** `0` ULP vs uninterrupted decode and `>= -30%` TTFT on `W3` `200K+2000` follow-up).

#### Rank 7 [Session Switching `>128K` + Long-Ctx Decode] — `WP-06` + `WP-23E`: Event-Tracked `StagingRing` + 1-Line `L2PF_O_NO_IX` Guard
- **Bottleneck & Quantified Headroom:** During a 200K/400K NVMe restore (`358–716 MB/rank`), `Disk.drain` (`engine/zig/src/sessions/disk.zig:418-428`) batches `<= 512` pages into `DevicePool.write` (`engine/zig/src/families/deepseek_v41/kv/device.zig:186-228`), which calls **`p.io.synchronize()` twice per batch (`88–176` synchronous stream stalls + 1 host `@memcpy`)**, turning an `80–160 ms` NVMe/DMA transfer into `450–900 ms` (`W8/200K+500 evicted = 916.6 ms` even with `#344`, `BENCHMARK_REGISTRY.md:480`). Realistic net gain: **`-180 to -350 ms` (`-25% to -40%`) on 200K/400K restore** + `-8 MiB/rank` staging bounce. Bundle the 1-line `L2PF_O_NO_IX` fix (`block_prefetch.zig:187`, guarding `!(skipIxEnabled() and skipIndexFor(e, L))`) for `~0.15–0.3 ms/rd` at `100K` decode without hurting short context.
- **Exact Code Anchor & Mechanism:** Replace `p.staging` (`kv/device.zig:186-228`) with a 4-slot event-retired `StagingRing` (`2026-12-25_unexplored_performance_frontier_roadmap.md:776-817`) or lazily `cuMemHostRegister` active `d.staging` lanes (`src/sessions/lanes.zig:52-76`), synchronizing once at `DevicePool.publish` (`:252`). Fix `tools/ab_bench.py:244` (`nvme_settled(self.a.peer_shell)`) at the same time.
- **Anti-Pattern Immunity:** Lazy registration unmaps on idle (**0 B** idle RAM cost vs pinning 128 MiB permanently); 100% bit-exact page bytes.
- **Cheapest Decisive Falsification Test:** 1-boot `W8` (`200K` & `400K` evicted) + `W3` `100K` decode. **Go Gate:** 200K/400K restore latency drops `>= 25%` (`917 → < 685 ms`), idle `MemAvailable` unchanged (`>= 7.0 GiB`).

#### Rank 8 [Decode `W1/1`/`W1/2` at `>128K`–`400K`] — `WP-07B/C` + `WP-22`: Multi-Row Sparse Indexer Key Sharing & `>350K` `blocked()` Cliff Removal
- **Bottleneck & Quantified Headroom:** At 200K–400K context, sparse indexing (`L2,8,14` ratio-2 + `L20` full + `L24,28,32,36` reindex) reads **`74.6–149.2 MB/rank`** of unique `index_k` FP8 pages (`132 B/row`, `2026-12-25_unexplored_performance_frontier_roadmap.md:335-336,596`), and above `~350K` at `R=16` (`n * nvis * 12 > 64 MiB`), `block_index.zig:105,147` falls off a cliff into ungraphed `blocked()` + Triton `topk` (`+8–20 ms/rd`). Sharing `index_k` loads across physical-page-matched verify rows (`_scores_rM`) + 4-row tiling through `L.scores` keeps graphed native `topk` up to `1M` and cuts `100K–400K` decode by **`0.8–2.5 ms/rd` (`-8 to -20 ms/rd` above `350K`)**.
- **Exact Code Anchor & Mechanism:** `F/block_index.zig:105-147` and `topk_cuda.cu` (`uint16_t` radix filter `MAXEPT=91` → `372,736` keys in `96,416 B <= 101,376 B`).
- **Anti-Pattern Immunity:** Preserves scan-order tie-breaking and `+INF` tail block (**0 ULP**); eliminates `i64` temporary allocations above `350K`.
- **Cheapest Decisive Falsification Test:** First profile `index_k` DRAM read bytes on `W3` `200K` (`PHASES=1` / NCU) to verify L2 isn't already hiding multi-row reads, plus `ms/rd` step check at `340K` vs `360K`. **Go Gate:** `> 40 MB/rd` measured DRAM excess at `200K` or `>= 5 ms/rd` cliff at `360K`.

---

### 3. High-Upside Composite / Stacked Campaign Plan ("Next Overnight Sprint")

Run in strict order so zero-rebuild hygiene and multiplicative stacks land cleanly on **`#316 + #339 + #341 + #343`** (renumbering `#344` to `0157`–`0158` if stacked):

1. **Step 0 — Zero-Rebuild Hygiene & Post-`#339` Recalibration Probe (`~35 min`, 0 builds):**
   - Clean `scripts/config.sh:530-532` (`PRE-0`), pass `self.a.peer_shell` at `tools/ab_bench.py:244`, and set explicit `TF_DSV41_PREFILL_OWE_ALONE=0`.
   - Boot existing `#339` image (`cb58e1ed195e`) **without** cached `/cache/calib/calib-*.json` so `verify_multi` freshly measures post-`#339` `R=24,32,48,64` costs; run 1-leg `C4,C6` + same-day `DRAFTS=0` `exact.py` reference to close `#339`'s `conc_5..8` log item (`roadmap.md:70`).
2. **Step 1 — Unified 32-Row Weight Pipeline (`#316 + #339 + #341 + #343 + WP-01 + WP-02 Phase 1`, 1 build):**
   - Stack **`WP-01`** (`linear2_kernel` `M=33..64`) + **`WP-02`** (shared-expert `MT=2` + `MODE=0` PTX MCM fence) + 1-line **`WP-23E`** (`L2PF_O_NO_IX` guard).
   - **Multiplicative unlock:** Run **one fresh calibration** on this combined image (`#339` dense + `WP-01` head + `WP-02` shared experts together cut **`~1.1–1.8 GB/rank/round`** at `M=48..64`), letting `Depth` raise `K` into `R=24..64` windows that were previously priced out. Run `23/23` `exact.py` (`D=0`/`D=1`) + 4-start ABBA on `C4, C6, W1, W3`.
3. **Step 2 — Cold-Prefill Memory-Bandwidth Stack (`+ WP-23D` `PF_MOE_FP16_Y`, 1 incremental build or env toggle in same image):**
   - Compile `PF_MOE_FP16_Y=0|1` default-off inside the Step 1 image so Step 2 requires **zero extra image builds**! Screen `PF_MOE_FP16_Y=1` atop `#343` (`TF_DSV41_ROUTER_EXACT=1`): `#343` (`+2.0%`) + `PF_MOE_FP16_Y` (`+3.2–4.8%`) targets **`~3,015–3,060 tok/s` (`+5.5–7.0%` over `#316`)** with `0` FP8 weight loss. Gate on `exact.py` (`D=0`/`D=1`) + 4-start `100K/400K` ABBA.
4. **Step 3 — Long-Context Session Stack (`#344` renumbered + `WP-08` Partial Restore + `WP-06` `StagingRing`, 1 build):**
   - Verify `DRAFTS=0` parity on `#344`, and benchmark `WP-08` + `WP-06` on `W6/edit` (`400K → 150K`) and `W8` (`200K/400K` evicted with fixed `--peer-shell` settle).

---

### 4. Explicit "Do Not Waste Time On Next" List

1. **Re-testing `PF_OVERLAP=2`, `PF_WS_SHARE=1`, or `GRAPHS_MAX=96` for Speed:** Closed by 2026-12-26 receipts (`BENCHMARK_REGISTRY.md:474,476`) — `PF_WS_SHARE=1` is dead code at `PF_4K=0` (`forward_prefill.zig:181`), `PF_OVERLAP=2` gave `+0.66%` (noise), and `GRAPHS_MAX=96` improved `0/15` ABBA metrics while costing `0.3–0.9 GiB` unified RAM.
2. **`WP-03` (`R=14` Verify Bucket) & `TF_DSV41_DS_EXPERT_TOPP` Sweeps:** `$0` exact CPU replay (`/tmp/dsv41-up/replay_r12_cliff.py:1-120`) proved `+0.000%` under `DS_COMPACT=1`, and live `DS_EXPERT_TOPP=0.85` regressed `W1/1` (`38.02 vs 37.31 ms/rd`, `BENCHMARK_REGISTRY.md:477`) because DSpark acceptance loss outweighed `~0.4 ms` draft MoE savings.
3. **Config-Only `PREFILL_DECODE_ROWS=768 / 1024` Tuning:** Already falsified live (`RUN-2026-12-26-PDR1024-ABBA`, `BENCHMARK_REGISTRY.md:479`): `1024` spiked writer max pause `+72.2%` (`535 ms`) and cut `W7` writer tok/s `-39.5%`, while `768 + PREFILL_SHARE=0.35` ballooned `W2/1` TTFT to `25.57 s`. Leave `512` default unless paired with CUDA Green Context SM partitioning (`WP-15`) or `PREFILL_CARRY_S` for dedicated batch-heavy deployments.
4. **`WP-13` Engram NVLink-C2C / Helper Threads (`0158`):** `0158` measured `0.0%` (`3,246 vs 3,246 tok/s`) on 96K prefill and `+29% ms/rd` decode regression with `SQPOLL` (`todo.md:86`) because `PREFETCH_AHEAD=1` already hides CPU Engram prep behind GPU compute. Do not touch `WP-13` unless `PHASES=1` proves non-trivial `engram.wait` stalls.
5. **ConnectX-7 Rail Splitting (`WP-14`), Global `LIN2_CLUSTER=1`, or Chasing `#343`'s Last `~1.8%` Router Gap:** Sub-1-MiB decode uses the L2/TLB-resident RoCE mailbox (`0141`/`0143`/`0159`/`0160` all measured `0.0 ms`, `todo.md:79-88`), global `LIN2_CLUSTER=1` regressed `R=16` `+1.83 ms`, and `#343`'s remaining gap to `PF_ROUTER_TC=1` is `>70%` Blackwell FP32 SIMT physics.

---

### Files Inspected
- `docs/research/BENCHMARK_REGISTRY.md`
- `todo.md`
- `continue.md`
- `scripts/config.sh`
- `tools/ab_bench.py`
- `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md`
- `docs/research/reviews/2026-12-26_pf_router_tc_root_cause_and_bit_exact_fix.md`
- `docs/research/reviews/2026-12-26_tradeoff_knobs_fixability_audit.md`
- `engine/0156-dsv41-0156-bit-exact-tiled-router-gemm.patch`
- `engine/0156-sessions-0156-write-saved-sessions-to-NVMe-in-the-background.patch`
- `engine/0157-sessions-0157-an-admission-waits-only-for-the-writes-whose-pages-it-ne.patch`
- `engine/0151-dsv41-0151-mid-m-lin2-multi-tile.patch`
- `/tmp/dsv41-up/overnight_phase3.sh`, `/tmp/dsv41-up/overnight_phase4.sh`, `/tmp/dsv41-up/replay_r12_cliff.py`
- `engine/zig/src/cuda/exl3_block_dense.zig`, `engine/zig/kernels/cuda/exl3_block/lin2.cu`
- `engine/zig/kernels/cuda/exl3_block/{x3ld_epi.cu,x3gm3.cu}`
- `engine/zig/src/families/deepseek_v41/{block.zig,block_moe.zig,serve_knobs_apply.zig,kernels_replay_experts.zig,target.zig,kv/device.zig,draft/depth.zig,fixtures/dense-k2.txt}`
- `engine/zig/src/sessions/{disk.zig,store.zig}`

### Confidence
**0.96** — Grounded directly in verified Spark ABBA ledger receipts (`#331`–`#344`), PTX/kernel source inspection across `/tmp/dsv41-up/{patches-*,eng-lin2,eng-fixes4}`, and exact model/hardware byte layouts (`dense-k2.txt`, `config.zig`).

### Next Step for Parent
Execute **Step 0** (`PRE-0` cleanup of `scripts/config.sh:530-532`, `tools/ab_bench.py:244` `peer_shell` fix, and a zero-rebuild post-`#339` calibration + same-day `DRAFTS=0` `exact.py` run on `cb58e1ed195e`), while authoring the combined **Step 1 + Step 2** branch (`WP-01` `linear2_kernel` `M=33..64` + `WP-02` shared-expert `MT=2` + default-off `WP-23D` `PF_MOE_FP16_Y` stacked on `#316 + #339 + #341 + #343`).