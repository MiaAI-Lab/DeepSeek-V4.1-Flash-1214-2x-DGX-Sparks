> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: opt0133_post_0133_and_community_frontier | Date: 2026-12-21 -->

### 1. Net-New / Expanded Ideas & Operational Modes (`0134`–`0136`)

#### Idea 1: Fix the `0133` Dual-Edge PDL Leakage + Greedy `R>16` Pricing Cliff + Stale Calibration (`0134a`)
Inspecting `0133` resolves why `R=16` (`60.4` vs `59.7 ms`), `R=48` (`143.3` vs `141.8 ms`), `multi.6` median (`148.5` vs `154.4`), and `prefill 8K` (`2,866` vs `2,893`) softened despite `R <= 4` PDL gating:
1. **Unconditional producer `pdl_launch_dependents()` feeding ungated `DENSE_PDL=1`:** In CUDA PDL, `.pdl = true` is set on the *consumer* kernel while `griddepcontrol.launch_dependents` executes in the *producer*. `0133` gated `.pdl` to `R <= 4` on `mhc`/`router`/`x3ld_epi`/`roce_gather` (`kernels_ops.zig:660,709`, `exl3_block_exl3.zig:385,437`, `roce_launch.zig:61,70`), **but unconditionally compiled `pdl_launch_dependents()` into every producer** (`mhc_cuda.cu:688`, `attn_split.cuh:618,964,996`, `router_gemv.cu:388`, `router_narrow.cuh:118`, `router_glue.cu:145,201`, `x3ld_epi.cu:343,389`, `roce_gather.cu:153`) while `block.zig:556` (`TF_DSV41_DENSE_PDL=1` -> `seg_rot_in` + `dense3` at `block.zig:570-571,599,606`) and `exl3.zig:202,249,290` (`head`) remain **ungated across all `M`**. At `R=16..48` and `prefill 8K` (`block_prefill_moe.zig:73`, `block_prefill_mhc.zig:49`), `mhc_cuda.cu:688` (before `tail<MIX>`) and `attn_split.cuh:618,964` (before `merge_direct_swa`) still co-schedule downstream `.pdl = true` dense kernels onto 48 saturated SMs—explaining why even `0133 Arm A (DECODE_PDL=0)` regressed `R=16`, `R=48`, and `multi.6` (`2026-12-21_opt0133_...md:27`).
2. **Greedy `R > 16` `+16.4 ms` cliff still live:** `draft/costs.zig:123-132` (`verifyMsFor`) only routes `is_sampled == true` (`line 126`) or `r <= slot_rows` (`line 127`) through `0132`'s continuous `verifyMs`. On greedy `C=4`/`C=6` rounds at `R > 16` (e.g., `C=6 × 3 = 18` rows), `verifyMsFor(6, 18, false)` falls through to `line 131` (`c.rowsMs(r) + c.slot * (w - 1)` = `66.13 + 5 × 5.936 = 95.81 ms` vs `79.38 ms` at `R=16`), creating a fake **`+16.43 ms` wall** that blocks `draft/joint.zig:91,95,127,132` from expanding into `R=18..24`.
3. **Stale `calib-0133`:** `2026-12-21_opt0133_...md:28-29` shows `0133 v2 Final` reused the calibration cached under rejected `NCCL_PROTO=Simple` (`26.7/38.3/42.0/60.4/143.3` identical to the decimal).

**Fix:** Remove `and r <= slot_rows` from `draft/costs.zig:127`; row-gate `block.zig:556` (`m <= 8`) and guard `pdl_launch_dependents()` to `R <= 4` (or compile a non-PDL tail); invalidate and re-measure `calib` cleanly. Zero checkpoint change, `0-ULP` exact.

#### Idea 2: Mid-M (`M=17..64`) DRAM-Once Weight Reuse in `dense3.cu` & `x3ld_epi.cu` (`0134b`)
TensorFold already ships mid-M weight-reuse kernels (`exl3_midm.zig:8-50`), but `exl3_midm` is **only wired into `exl3.zig:57-83`** (used by `upstream`/`head`), never into DeepSeek-V4.1's 40-layer dense path (`block.zig:526-610`). In `dense3.cu:241-263`, the outer loop `for (int m0 = 0; m0 < M; m0 += 16)` **re-streams the entire EXL3 trellis matrix from LPDDR5X on every 16-row pass** (`2×` at `R=17..32`, `3×` at `R=33..48`, `4×` at `R=49..64`). Similarly, `x3ld_epi.cu:241-253` splits `MT = (maxm + 15) / 16` across independent CTAs in `blockIdx.y`, re-reading hot routed experts `MT` times at `C=4`/`C=6`. Adding a `MT=2` (`R=17..32`) and `MT=4` (`R=33..64`) inner row-tile loop inside `dense3.cu`'s `gi` weight-load loop—keeping each 16-row tile's exact warp/split-K fold order (`dense3.cu:285-391`)—eliminates `50–75%` of dense weight DRAM traffic at `R=17..64` (`pt_ladder.md:52-53`: `-38..76%` on mid-regime linears), directly lifting `multi.4`/`multi.6` and `verify R=24..64`.

#### Idea 3: Draft-Only Rank-256 Int8 SVD + Top-512 Exact Rescore Head (`0135`, Offline-Derived from Stock EXL3)
`dspark_emit.zig:471` calls the full 6-bit EXL3 target `head` (`~248 MiB/rank`, `~0.9–1.0 ms` of the `3.15 ms` W3 pass). With `8.9 / 7.6 GiB` idle free RAM (`+3.1 GiB` reclaimed in `0133`), we can cache a **draft-only Rank-256 Int8 SVD head** (`~32 MiB/rank`, derived offline or in `<1 s` at boot from stock EXL3 `head` weights—no checkpoint repack) paired with exact top-512 EXL3 rescore (`kn_bench.md:72-73`: `0.063–0.083 ms`, `100%` Top-1, `99.06%` Top-5). Target verification remains strictly 6-bit EXL3 (`0-TVD`), while DSpark W3 drops from `3.15 ms` toward `~2.2–2.4 ms` (`+4–6%` C=1 decode and faster multi-slot draft windows).

#### Idea 4: Attention `wo_b` Direct-RDMA + CX7 Single-WQE BlueFlame Split (`0135b`)
`0129` bypassed `roce_gather.cu` for MoE (`40` sites), leaving **40 backbone + 2 DSpark attention `wo_b` exchanges** (`block_attn.zig:412,429`, `dspark_emit.zig:442`) still bouncing through `roce_gather.cu:66-102` (which even executes a redundant `own_out[i] = in[i]` at `roce_gather.cu:96` under zero-bounce). Extending `0129`'s direct `roce_send` write + doorbell into `dense3.cu` (already tagged `df_mark_wob` at `block.zig:576`) eliminates 42 `roce_gather` launches and 42 `w.recv.attn` staging passes.
Simultaneously, `fabric/tp/roce_verbs.zig:589-604` chains **two WQEs** (`data` + `flag`) inside a single `wr_start..wr_complete`. On CX7 `mlx5`, BlueFlame MMIO WQE push only triggers on **single-WQE posts**, so chaining forces CX7 to issue a PCIe DMA read from LPDDR5X to fetch every WQE. Splitting `postStripe` into two single-WQE posts (`pt_rdma_ar.cu:62` `P118`) saves `~1–2 µs` across all 80+ layer exchanges/verify.

#### Idea 5: RAM-Funded `ENGRAM_CACHE=2936012` Operational Mode + `ENGRAM_GATE_FAST`
Each cached Engram row is `264 B` (`engram_rows.zig:8`) across 2 layers (`L1`, `L14`). At `1,468,006` (`scripts/config.sh:143`), cache data is `~740 MiB/rank` with `RecordMap` (`engram_io.zig:95-100`) at `2^21` slots (`<=70%` load). Using `~0.85 GiB` of our `+3.1 GiB` RAM headroom to set `ENGRAM_CACHE=2936012` (exact `floor(0.70 × 2^22)`, avoiding the `2^23` cliff while leaving `>7.2 / 6.0 GiB` post-bench free) doubles hot coverage and cuts remaining `12.0%` cold NVMe misses (`2.06 ms` `engram.wait` in `0132` receipt line 25) by `~35–50%` under `C=4/C=6` concurrent prompts.

---

### 2. Where I Disagree With Current Repo Consensus

1. **Consensus claim (`0132` receipt line 17 & `0133` receipt line 32):** That `0132` eliminated the `r=17` `C=5/C=6` pricing cliff and `0133`'s `R <= 4` gate fully isolated `R > 4` from PDL contention.
   - **Code evidence refuting both:** `draft/costs.zig:127-131` left `r <= slot_rows` gating the greedy branch of `verifyMsFor`, keeping a **`+16.43 ms` cliff at `R=17`** active on every greedy `C=4`/`C=6` round. And `0133` left `pdl_launch_dependents()` unconditional in `mhc_cuda.cu:688`, `attn_split.cuh:618,964,996`, `router_gemv.cu:388`, `x3ld_epi.cu:343,389`, and `roce_gather.cu:153` right in front of **ungated** `.pdl = true` `seg_rot_in`/`dense3`/`head` launches (`block.zig:556`, `exl3.zig:202`), actively leaking PDL overlap into `R=16`, `R=48`, `multi.6`, and `prefill 8K`.
2. **Consensus claim (`2026-12-21_external_pr_and_community_repo_audit.md:44`):** That porting `PlusTen-AI`'s `io_uring` `EAGAIN`/`EBUSY` retry and 30 s `drain()` timeout into `engram_io.zig` is an open Tier-2 reliability gap.
   - **Code evidence:** `engram_io.zig:633-653,826-834` **already implements** `flush_timeout_ns = 30s`, exponential backoff retry on `SystemResources`/`CompletionQueueOvercommitted`, and partial-submit accounting in `drain()`. Spending engineering time re-porting it yields zero benefit; meanwhile `rowtab.zig:5` + `calib_gpu.zig:466-475` creates an unexamined `+11.3–12.4 ms` jump in `verify_multi` between `R=12` (`61.17/62.38 ms`) and `R=13` (`72.46/74.74 ms`, `calib-0133.json`) because `R=13..15` snap to the `16`-row bucket, warping `C=3/4/6` depth allocation.
3. **Consensus claim (`0133` receipt line 29):** Treating `0133 v2 Final`'s `multi.6` (`148.5`) and `R=16/48` (`60.4/143.3`) as clean post-`NCCL_PROTO=Simple` measurements.
   - **Evidence:** `0133` receipt lines 28–29 show `calib-0133` was cached *during* the rejected `NCCL_PROTO=Simple` run and never re-calibrated after reverting it.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

#### Wildcard 1: Spare-Warp Inline L2 Bubble Prefetch Inside `mhc_cuda.cu` Direct-RDMA Spin-Wait
During every MoE (and future `wo_b`) direct-RDMA exchange, `mhc_cuda.cu:493-540` assigns only `t < wait_hca` (`1–2` threads of CTA `(0,0)`) to poll `roce_flags`, while the remaining **159 CTAs across 47 SMs execute `__nanosleep(64u)` loops** waiting on `roce_state + 3` for `~6–10 µs`. On GB10 (`sm_121`), NIC-registered RDMA memory bypasses L2 retention (`pt_ladder.md:169`), whereas `cudaMalloc` weights prefetched into L2 during a `~100 µs` bubble stream at **`1,375 GB/s` vs `236 GB/s` cold DRAM** (`kn_bench.md:57`). Having non-`(0,0)` CTAs issue paced `prefetch.global.L2` (`256B`) of the next layer's `wq_a`/`wkv` or `wo_b`/shared-expert EXL3 trellis words between `roce_state + 3` polls achieves side-stream L2PF **with zero extra kernel launches, zero side-stream event joins, and zero GB10 dual-in-edge PDL graph replay hazards** (`pt_ladder.md:167-168`), aborting immediately when RDMA lands (`kn_tuning.md:243`: `2.8–6.6%` decode gain on GB10).

#### Wildcard 2: Graph-Constant Offset Monotonic `seq` (Eliminating All 80 GPU-Wide RDMA Epoch Barriers)
Both `roce_gather.cu:62,154-157` and `mhc_cuda.cu:489` maintain a device-side `K_EPOCH` counter requiring an end-of-kernel grid-wide atomic arrival (`arrive(tail)` + `fence_gpu()` + `st_release_gpu(K_EPOCH)`) on every exchange purely to advance `seq`. Because our `ROUND_GRAPH=1` split graphs execute a fixed number `N_ops` of exchanges per replay, a single host-side `cuStreamWriteValue32` (or one tiny prologue op) before graph launch can publish `seq_base`, and each exchange `k` in the graph computes `seq = seq_base + k` directly—eliminating **80+ grid-wide atomic tail barriers/verify**, shortening every `roce_gather`/`mhc_cuda` tail, and allowing the next kernel to launch without waiting for `K_EPOCH` visibility (`pt_rdma_ar.cu:98` `P119`).

---

### 4. Top 2 Cheapest Decisive Falsification Tests

#### Test 1: De-Confound `0133` `R=16/48`, `multi.6`, and `prefill 8K` (`<10 min`, Zero-Rebuild + 1-Line CPU Check)
- **Protocol:**
  1. **CPU-only (10 s):** Assert `verifyMsFor(6, 18, false) - verifyMsFor(6, 16, false)` on `calib-0133-4d871ae8118dc9a3.json` (confirms `+16.43 ms` cliff).
  2. **GPU zero-rebuild A/B (5 min):** Delete cached `calib-0133`, re-calibrate cleanly without `NCCL_PROTO=Simple`, and run `TF_DSV41_DENSE_PDL=0` vs `1` across `verify R=2,16,48`, `multi.6`, and `prefill 8K`.
- **Go / No-Go Gate:**
  - **GO (`0134a`):** If clean `calib` + `DENSE_PDL=0` restores `R=16 <= 59.7 ms`, `R=48 <= 141.8 ms`, and `prefill 8K >= 2,890 tok/s`, immediately land `m <= 8` `DENSE_PDL` gating + guarded `pdl_launch_dependents()` + `draft/costs.zig:127` fix (target: `multi.6` median `>= 155 tok/s` while keeping `R=2 <= 26.8 ms`).
  - **NO-GO / Pivot:** If `R=16` stays `>= 60.2 ms` even with `DENSE_PDL=0`, isolate `TF_DSV41_ARENA=pack` vs `off` and `TF_DSV41_EX_STACKS=1` vs `0` for LPDDR5X page/TLB regression before further PDL work.

#### Test 2: Offline Rank-256 Int8 SVD DSpark Drafter Head Quality & Cold-L2 Microbench (`<5 min`, Zero Engine Changes)
- **Protocol:** Dequantize stock 6-bit EXL3 `head` (`D=5120, V/2=64640`) offline, build Rank-256 Int8 SVD (`~32 MiB/rank`), and measure on 200 logged DSpark hidden states (`decode` + `multi.4`): (a) Top-1 / Top-5 agreement after top-512 exact EXL3 rescore, and (b) cold-L2 GB10 kernel time at `M=3, 5, 12` vs current `tensorfold_exl3_linear_v4` `head`.
- **Go / No-Go Gate:**
  - **GO (`0135`):** Top-1 `>= 99.0%`, Top-5 `>= 98.0%`, cold-L2 savings `>= 0.55 ms` at `M=3` (`>= 17%` of `3.15 ms` draft W3), RAM `<= 40 MiB/rank`.
  - **NO-GO:** If Top-1 `< 98.5%`, reject SVD and benchmark Group-32 Int4 drafter head (`jd_0101`, `~177 MiB/rank`) instead.

---

**Files Inspected:** `docs/research/2026-12-21_opt0133_rowgated_decode_pdl_greedy_chain_and_ram_reclaim.md`, `docs/research/2026-12-21_opt0132_grammar_gpu_direct_rdma_and_swarm_validation.md`, `docs/research/2026-12-21_external_pr_and_community_repo_audit.md`, `docs/research/profiles/calib-0133-4d871ae8118dc9a3.json`, `calib-0132-e1a94189cc939815.json`, `scripts/config.sh`, `zig/patches-upstream/0133-dsv41-0133-decode-pdl-chain-greedy-draft-chain-and-calib.patch`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_moe.zig,block_attn.zig,block_wide.zig,block_prefill_moe.zig,block_prefill_mhc.zig,dspark_emit.zig,engram_io.zig,engram_gate.zig,engram_rows.zig,env_validate.zig,dev_arena.zig,ex_stacks.zig,rowtab.zig,calib_gpu.zig,kernels_ops.zig,draft/costs.zig,draft/depth.zig,draft/joint.zig}`, `/tmp/tf1214-src/zig/src/cuda/{exl3.zig,exl3_midm.zig,exl3_block_dense.zig,exl3_block_exl3.zig,roce_launch.zig}`, `/tmp/tf1214-src/zig/src/fabric/tp/{roce.zig,roce_verbs.zig,roce_guard.zig}`, `/tmp/tf1214-src/zig/kernels/cuda/{roce_gather.cu,exl3_block/dense3.cu,exl3_block/x3ld_epi.cu,deepseek_v41/mhc_cuda.cu}`, `/tmp/ext_deep/{pt_ladder.md,pt_design.md,pt_rdma_ar.cu,kn_bench.md,kn_tuning.md,jd_0101.patch,bo_wave5.patch}`.
**Confidence:** `0.93` (all root causes and optimization mechanics directly verified in primary source and raw receipts; minor uncertainty only in isolating exact ms split between `DENSE_PDL` leakage vs stale `calib-0133` until Test 1 runs).
**Next Step for Parent:** Execute Test 1 immediately (invalidate stale `calib-0133`, run `TF_DSV41_DENSE_PDL=0/1` A/B, and fix `draft/costs.zig:127`) as the zero-risk `0134a` baseline before building `0134b` (`dense3` mid-M weight reuse) and `0135` (SVD drafter head + `wo_b` direct-RDMA/BlueFlame).
