> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

## 1. Five Net-New / Untested High-ROI Experiments, Knobs & `0128` Builds

*(Strictly distinct from all landed `0122`–`0127` changes, falsified ideas, and the three TP=2 prototypes already queued in `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:13` — 2-half direct-RDMA `x3ld_epi.down -> mhc`, sharded `router_gemv`, and inline-RDMA `ctrl_off`.)*

### A. Zero-Rebuild Config Tests (Live on `04a31aff438b`)

1. **Prefill Tier-2 Suite (`GM_GU2=1`, `PF_OVERLAP=1`, `PF_OVERLAP_SITE=1`, then `PF_4K=1` + `PF_WS_SHARE=1`)**
   - **Evidence:** `0127` enabled `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, and `PF_ROUTER_TC=1` (`64K` prefill `3,261 tok/s`), leaving the rest of the compiled prefill stack off (`scripts/config.sh:179-183,525-529`). `GM_GU2=1` switches `x3gm` gate/up to 128-member tiles (`scripts/local.sh.c1-example:87`), `PF_OVERLAP=1` overlaps shared-expert + RoCE across `>=256`-row pieces (`zig/src/families/deepseek_v41/block_prefill.zig:40`, `block_prefill_moe.zig:164`), and `PF_4K=1` doubles segments `2048 -> 4096` rows (halving MoE expert-weight LPDDR5X reloads across 40 layers) while `PF_WS_SHARE=1` reuses forward workspace roles (`forward_prefill.zig:47,145,179-181`, freed on prompt finish at `forward_prefill_finish.zig:176,218`).
   - **Expected gain & RAM:** `+2–5%` from `GM_GU2=1 + PF_OVERLAP=1` (`~0 MiB` RAM, zero rebuild); `+8–15%` cumulative (`3,550–3,800 tok/s` at `64K`, needle TTFT `18.85 -> ~16.5 s`) once `PF_4K=1 + PF_WS_SHARE=1` is added (requires one-time `./scripts/prepare.sh` for 4K Triton AOT cubins per `scripts/local.sh.c1-example:89` and `~0.8–1.4 GiB/rank` transient workspace — must clear Rank 1's `5.0 GiB` free above `FLOOR_HARD_GIB=2.0`).

2. **Decode Communication, Graph-Cache & Speculative Planner Sweep (`ROCE_BLOCKS=8`, `DEPTH_HOST_MS=0.05..0.15`, `GRAPHS_MAX=48`, `LOOKUP_MIN=3`, `DSPARK_W1=1`, `DRAFT_ALPHA/BETA/TOPP`)**
   - **Evidence:**
     - `TF_TP_ROCE_BLOCKS` defaults to `16` (`zig/src/fabric/tp/config.zig:76,159`; `scripts/config.sh:619`), launching 16 CTAs/collective even on `10–40 KiB` `R=1..4` exchanges; `scripts/local.sh.c1-example:76` sets `ROCE_BLOCKS=8`.
     - `DEPTH_HOST_MS=0.5` (`scripts/config.sh:203,532`, added every round in `draft/depth.zig:311,414`) over-prices measured host gap (`host = 0.026 ms/call` across `26,831` calls in `docs/research/profiles/2026-12-20_phases_exp1.json`) by **19×**, biasing the joint depth planner toward overly deep low-acceptance drafts.
     - `GRAPHS_MAX=24` (`scripts/config.sh:111`) halves the engine's `48` default (`platform/environment_deepseek.zig`, `unset: 48`); `phases_exp1.json` recorded `76` graph captures (`468.13 ms`), indicating avoidable LRU evictions.
     - `LOOKUP_MIN=3` (`scripts/config.sh:230`, `local.sh.c1-example:72`), `DSPARK_W1=1` (`dspark_slots.zig:745`, adds `W=1 FULL1` challenger for `S>=3`), and sampled-only `DRAFT_ALPHA/BETA/ALPHA_TAIL/BETA_TAIL/DRAFT_TOPP` (`platform/environment_dsv41_rules.zig:43-47`) tune acceptance without lossy `DS_EXPERT_TOPP` pruning.
   - **Expected gain & RAM:** `+2–6%` C1/C4 decode; `0 MiB` (`ROCE_BLOCKS`/`DEPTH_HOST_MS`/`LOOKUP_MIN`/`DSPARK_W1`) + `~120–240 MiB/rank` for `GRAPHS_MAX=48` (safe inside `5.9 / 5.0 GiB` free).

3. **Isolated `L2PF` / `DS_L2PF_MASK` / `BRANCHES_PRIO` Sweep**
   - **Evidence:** Never swept on GB10 (`docs/research/opt0126_spark_perf_ceiling_combined_hydrogen.md:27-28`). Notably, `scripts/config.sh:604` forces `TF_DSV41_DS_L2PF_MASK=15` (`O+F+X+HEAD`), overriding the engine's own default `8` (`HEAD` only, `block.zig:87`, `block_prefetch.zig:243-262`), while `L2PF_PACE_GBPS=150` runs 2-CTA prefetch loops across 136 tables (`1,808.8 MiB`) up to `R=16` (`scripts/config.sh:144-156`) and `TF_DSV41_BRANCHES_PRIO` (`branches.zig:29,133`) remains untested.
   - **Expected gain & RAM:** `-0.4 to -1.5 ms/round` (`+1–4%` C1/C4), `0 B` RAM.

### B. `0128` Code Builds

4. **Move `engram_gate` `gatedEnd()` From `L39` to Post-`L14` (Parity-2 Overlap) — Reclaiming `~0.8–1.2 ms/round`**
   - **Evidence:** DeepSeek-V4.1 only has **two** Engram layers: `L1` and `L14` (`fixtures/config.json:144-147`), and `engram_gate.zig:70,199-201` *already* allocates a 2-slot ping-pong parity buffer `[2][layers][rows][cols]`. Yet `gatedEnd()` is recorded only after the entire 40-layer window (`batch.zig:320-323`, `forward.zig:342,367`, `forward_engram.zig:105-109`), and `Gate.arm()` (`engram_gate.zig:262-269`) synchronously calls `syncGatedEnd` (`f.gated_end.synchronize()`, `engram_gate_fwd.zig:27,71-73`) before queueing the next round's Engram reads (`4,352` syncs across `4,353` gate rounds in `phases_exp1.json`).
   - **Fix:** Record `gated_end[seq & 1]` right after `L14`'s `gateCopy`, and sync only `gated_end[(seq + 1) & 1]` (round `N-2`, already finished ~`60+ ms` earlier).
   - **Expected gain & RAM:** **`-0.8 to -1.2 ms/round`** (`+2–3.5%` C1/C4 decode), `0 B` RAM, bit-exact.

5. **Calibration & Host-Path Cleanup (`V[S, 13..15]` + `LIN2_CLUSTER` `M`-Gate + `engram_host.shardIndexAll()` + Single-Pass Prompt Render)**
   - **Evidence:** `calib_gpu.zig:465-480` skips measuring `R=13..15` in `verify_multi` and backfills from `R=16` (`y1 - 0.15*(15-k)`), creating an artificial `+10.5 to +11.4 ms` cliff at `R=12->13` (`calib-0127-50fbe62fd21c559a.json:169-170,187-191`); `engram_host.zig:152-159` still hashes all `2048` prefill read-ahead rows twice under `ENGRAM_GATE=1` (`forward_prefill.zig:407-421`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:45-53`); and `server/prompt.zig:295-311` + `server/chat.zig:432` run 4 full `renderDeepseek` + BPE passes per chat turn.
   - **Expected gain & RAM:** Removes planner distortion at `C=3..4`, fixes `0127`'s `R=16`/`slot` regression (below), cuts prompt-prep CPU `3–4×`; `0 B` RAM.

---

## 2. Where We Disagree With Current `0127` Conclusions & Hidden Regressions

1. **`0127`'s "All-time lowest calibration across the curve (`LIN2_CLUSTER=1` active)" (`2026-12-20_opt0127_tp2_fixes_and_validation.md:20,28-31`) Is Misstated AND Masks a Real `LIN2_CLUSTER=1` Regression via a `slot`-Subtraction Artifact.**
   - **Factual error in `0127` doc:** Line `:20` describes `LIN2_CLUSTER=1` as "`R=17..32` DSMEM split-K." In reality, `zig/src/cuda/exl3_block_lin2.zig:33-38` (`if (m < 1 or m > 32)`) dispatches `lanesc_kernel` for **`M = 1..32`** — including ALL modal decode windows (`R=1..16`)!
   - **Observed regressions (`calib-0126-exp2-a74c9da701dde3c1.json` -> `calib-0127-50fbe62fd21c559a.json`):**
     - `verify R=16`: `59.348 -> 61.174 ms` (**+1.826 ms / +3.08%**)
     - `verify R=3 / R=4`: `29.565 -> 29.916 ms` (**+0.351 ms**), `33.194 -> 33.649 ms` (**+0.455 ms**)
     - `verify_multi S2 R=11/12`: `59.887 -> 61.127 ms` (**+1.240 ms**); `S3 R=3..6`: `+0.30..+0.58 ms`
     - `slot`: `5.572 -> 6.074 ms` (**+0.502 ms**, now `+1.109 ms` above Stock `4.965 ms`)
   - **Why `R=32/48/64` *appeared* faster in `0127`:** `draft/calib_measure.zig:392-397` computes `per_slot = max(0, T(4+4) - verify[8])` and **subtracts `per_slot * (ceil(b/16) - 1)`** from measured `b = 24, 32, 48, 64`. Adding `slot` back reveals the **raw multi-slot wall times actually got SLOWER in `0127`**:
     - Raw `R=24` (2 slots): `87.76 -> 88.33 ms` (**+0.57 ms**)
     - Raw `R=32` (2 slots): `107.11 -> 107.27 ms` (**+0.16 ms**)
     - Raw `R=48` (3 slots): `154.39 -> 154.41 ms` (**+0.02 ms**)
     - Raw `R=64` (4 slots): `202.12 -> 202.77 ms` (**+0.65 ms**)
   - **Root cause in `lanesc_kernel`:** (a) `0127` moved `pdl_trigger()` in `lin2.cu:466` *after the second `cl.sync()`*, blocking PDL until the slowest CTA in the `SK`-CTA cluster finishes `store_or_rot` + cluster barrier; (b) `exl3_block_dense.zig:433` adds `+8 KiB` SMEM (`part`, `40 KiB` at `WK=8, M=16`) and runs two `rlo=0,8` passes (`lin2.cu:428-451`) instead of `0065`'s single-pass `lanesRedSmem` (`exl3_block_dense.zig:324-327`); (c) `cluster.x = sk` constrains `SK` CTAs onto one GPC on 48-SM GB10; and (d) `Lin2.resolve` (`exl3_block_lin2.zig:79-82`) never calls `allowDynamicShared(48 * 1024)` on `lanesc` (unlike `dense3` at `exl3_block_dense.zig:278`). Worse, greedy multi-stream pricing (`draft/costs.zig:84-88`) charges `rowsMs(r) + slot * (S - 1)` directly, which helps explain why `0127` regressed `multi.4` (`134.55 -> 132.71 tok/s`, `-1.4%`) and `C1 top_k=20` (`67.36 -> 65.09`, `-3.4%`) vs Exp 2 (`docExp12:51-57`, `doc0127:39-47`).

2. **`engram.wait` (`1.402 ms/call`, `6.28 s`) Was Misattributed to NVMe Misses Alone.**
   - `2026-12-20_phases_exp1.json` shows `engram.wait = 6,281.93 ms` (`4,482` calls), yet actual `io_uring` NVMe `engram.wait_ms` was only **`1,151.25 ms`**. The other **`5,130.68 ms` (`81.7%`, `~1.15 ms/call`)** comes from `forward_engram.zig:98` timing `Gate.arm()`, which calls `syncGatedEnd` (`engram_gate.zig:262-269`, `4,352` GPU event syncs on `L39`) plus host hashing/mutex wait. `0127`'s `bulk_limit=256` (`engram_rows_linux.zig:223`) only addresses prefill LRU eviction and leaves that `~1.15 ms/call` stall intact.

3. **Benchmark Variance & Four Unmeasured Production Regimes.**
   - Single-rep sampled `bench_ds41.py` runs show `±5–9%` stochastic noise (`C4 top_k=20` jumped `+9.1%` in `0127` while `C1 top_k=20` fell `-3.4%` and deterministic `multi.4` fell `-1.4%`).
   - `tools/bench.py:4-20,114-119` tests *only* `temperature=0`, `thinking OFF`, `<=64K` context, `<=4` streams, text-only. Completely unmeasured on `0127`: **(a) `128K–512K` long-context decode/needle** (dynamic `index_k` scan `30–121 MB/round`); **(b) sustained `C6`** (`calib-0127` configures `shape.slots = 6`, yet `verify_multi` caps at `S=4` and `S=5..6` falls back to inflated `slot = 6.074 ms`); **(c) multi-turn `enable_thinking=true`** (`SESSION_MARKS=1` + missing `saveTurn`); and **(d) concurrent Vision (`VISION_MAX_ROWS=40000`) + C4 decode** against Rank 1's `5.0 GiB` free RAM.

---

## 3. Two Architecture-Specific Wildcard Mechanisms

1. **Grace 10P/10E Asymmetric Core Partitioning + Zero-Copy Unified-Memory RoCE Directly From `engram_gate` Staging (`engram_gate.zig:68-73,338`, `engram_gate_fwd.zig:76-81`, `docExp12:15-19`)**
   - Today, `PlanLink` on `CPU 19` (`3.9 GHz` X925) shares its core with `nvme0q20` (`270M / 461M` IRQs) and `mlx5_comp19` (`6.7M / 6.0M` IRQs, `docExp12:19`), while `engram_gate.loop` (`engram_gate.zig:338`) floats unpinned across `2.8 GHz` A725 E-cores. Furthermore, even though GB10's C2C LPDDR5X is physically unified, `gateCopy` (`engram_gate_fwd.zig:76-81`) still launches a GPU kernel to copy host-pinned `g.mem.staging` into GPU `send` before `allGather`.
   - **Mechanism:** Pin `ROCE_CPU=15`, `PlanLink=19`, `EngramGate.loop=17`, and `io_uring` `IORING_SETUP_SQPOLL=16` onto dedicated `3.9 GHz` X925 P-cores while steering `nvme0q*` + `mlx5_comp*` IRQs onto `2.8 GHz` A725 E-cores (`CPUs 0–4, 10–14`); then register `g.mem.staging` directly as an `ibv_reg_mr` RoCE send slot so `engram_rows` RDMA-sends straight out of `engram_gate`'s unified-memory staging once `ctl_ready` flips — deleting the `engramGate` copy kernel and one full LPDDR5X round-trip on `L1`/`L14`.
2. **`sm_121` Fire-and-Forget TMA L2 Prefetch (`cp.async.bulk.prefetch` / `prefetch.global.L2`) Replacing 2-CTA `l2pace.cu` + Dynamic `(M, SK)`-Gated `LIN2_CLUSTER`**
   - `l2pace.cu` occupies **2 of GB10's 48 SMs (`4.2%`)** running software-paced load loops at `150 GB/s` during `R<=16` decode (`opt0126_spark_perf_ceiling_combined_hydrogen.md:27`).
   - **Mechanism:** Replace the 2-CTA spin-loop with Blackwell `sm_121` hardware TMA `cp.async.bulk.prefetch` / `prefetch.global.L2::evict_normal` descriptors issued by 1 warp in the preceding kernel's epilogue (before `pdl_trigger()`), reclaiming `2` SMs (`+4.3%` SM capacity) with zero SM-slot contention, and gate `clusterSplits` (`exl3_block_lin2.zig:33-38`) to `m > 16 and m <= 32` (or empirically winning `(M, SK)` cells) plus `allowDynamicShared(48 * 1024)` so `M=1..16` retains `0065`'s fast single-pass `lanes_linear_kernel`.

---

## 4. Top 2 Cheapest Decisive Next Tests (Live on `0127`, Zero Rebuild)

### Test #1 (~5 min): `LIN2_CLUSTER=0` Isolation + `WIN_PROF=1` `engram_gate` Breakdown + Low-Risk Decode Knobs
- **Commands (2 runs against live `04a31aff438b` using fixed salt & `--reps 3`):**
  1. **Run A (Isolate `LIN2_CLUSTER` + diagnose `engram.wait`):** Set `LIN2_CLUSTER=0 TF_DSV41_WIN_PROF=1 TF_DSV41_PHASES=1 TF_DSV41_PHASES_OUT=/tmp/phases_0127_nocl.json` (everything else identical to `.int0127/.env`); capture new `calib-*.json` + `python3 -I tools/bench.py --suite decode,multi --streams 1,4 --reps 3 --salt 0127ab --out /tmp/bench_nocl.json`.
  2. **Run B (Decode knob bundle on winner of A):** Add `ROCE_BLOCKS=8 DEPTH_HOST_MS=0.10 GRAPHS_MAX=48 LOOKUP_MIN=3 DS_L2PF_MASK=8`; re-run the exact same fixed-salt `bench.py` + `bench_ds41.py`.
- **Go / No-Go Gates:**
  - **Revert `LIN2_CLUSTER=0` immediately** if Run A drops `verify R=16` by `>= 1.0 ms` (`<= 60.1 ms`), drops `slot` by `>= 0.35 ms` (`<= 5.72 ms`), and raises `multi.4` `>= +1.0%` (`>= 134.0 tok/s`).
  - **Green-light `0128` post-`L14` `gatedEnd()`** if `WIN_PROF=1` confirms `sync_ns / (sync_ns + wait_ns) >= 50%` (`>= 0.7 ms/call`).
  - **Promote Run B knobs** only if `multi.4` improves `>= +1.5%` with `0` errors and Rank 1 free RAM `>= 4.5 GiB`.

### Test #2 (~8 min): Zero-Rebuild Prefill Tier-2 (`GM_GU2=1 PF_OVERLAP=1`) + Blind-Spot Stress Suite (`128K/256K`, `C6`, Thinking, Vision+C4)
- **Commands:**
  1. Enable `GM_GU2=1 PF_OVERLAP=1 PF_OVERLAP_SITE=1` (zero AOT rebuild) and run:
     `python3 -I tools/bench.py --suite prefill,needle,multi --prefill-sizes 8000,64000,131072 --needle-sizes 64000,131072 --streams 4,6 --reps 2 --salt 0127pf --out /tmp/bench_pf2.json`
  2. Run a 2-turn `--thinking` `bench.py` check + concurrent `tools/vision_order.py` alongside `C4` decode while polling `free -h` on both ranks.
- **Go / No-Go Gates:**
  - **Promote `GM_GU2=1 PF_OVERLAP=1`** if `prefill.64000` `>= 3,360 tok/s` (`>= +3%`) AND `needle.131072` passes `2/2` with Rank 1 min free RAM `>= 3.0 GiB` (above `FLOOR_HARD_GIB=2.0`); only then pay the one-time `./scripts/prepare.sh` cost to test `PF_4K=1 PF_WS_SHARE=1` (Go gate: `prefill.64000 >= 3,600 tok/s` and Rank 1 min free `>= 2.8 GiB`).

---

### Research Summary Footer
- **Key Findings (`path:line`):** `LIN2_CLUSTER=1` runs on `M=1..32` (`exl3_block_lin2.zig:33-38`, `exl3_block_dense.zig:422-434`), lacks `allowDynamicShared` (`exl3_block_lin2.zig:79-82`), delays PDL past 2nd `cl.sync()` (`lin2.cu:466`), regresses `R=16` (`+1.83 ms`) & `slot` (`+0.50 ms`), and artificially deflates reported `verify R=24..64` via `slot` subtraction (`calib_measure.zig:392-397`); `81.7%` (`5.13 s / 6.28 s`) of `engram.wait` is `L39` `syncGatedEnd` GPU-event blocking (`forward_engram.zig:98,105-109`, `engram_gate.zig:262-269`, `engram_gate_fwd.zig:27,71-73`, `fixtures/config.json:144-147`); `DEPTH_HOST_MS=0.5` is `19×` measured `0.026 ms` (`scripts/config.sh:203`, `draft/depth.zig:311`); `PF_4K`/`PF_WS_SHARE`/`GM_GU2`/`PF_OVERLAP`, `ROCE_BLOCKS=8`, `GRAPHS_MAX=48`, and `L2PF`/`DS_L2PF_MASK` remain un-swept (`scripts/config.sh:111,179-183,604,619`).
- **Files Inspected:** `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md`, `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md`, `docs/research/profiles/calib-0127-50fbe62fd21c559a.json`, `docs/research/profiles/calib-0126-exp2-a74c9da701dde3c1.json`, `docs/research/profiles/calib-stock-38b747bc5bd654fd.json`, `docs/research/profiles/2026-12-20_phases_exp1.json`, `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `docs/research/opt0126_spark_perf_ceiling_combined_hydrogen.md`, `scripts/config.sh`, `scripts/local.sh.c1-example`, `tools/bench.py`, `zig/patches-upstream/0127-dsv41-0127-planlink-hold-roce-single-hca-lin2-pdl-engram-cap.patch`, and `/tmp/tf1214-src/zig/` (`exl3_block_lin2.zig`, `exl3_block_dense.zig`, `lin2.cu`, `dense3.cu`, `block.zig`, `block_prefetch.zig`, `block_prefill.zig`, `forward_prefill.zig`, `forward_engram.zig`, `engram_gate.zig`, `engram_gate_fwd.zig`, `engram_rows_linux.zig`, `round_graph.zig`, `phases.zig`, `calib_gpu.zig`, `draft/calib_measure.zig`, `draft/costs.zig`, `draft/depth.zig`, `fabric/tp/config.zig`, `platform/environment_dsv41_rules.zig`, `platform/environment_deepseek.zig`, `fixtures/config.json`).
- **Confidence:** `0.94` (every regression, discrepancy, and knob behavior is verified directly in source and calibration JSONs; only exact live tok/s deltas await Test #1/#2 execution).
- **Next Step for Parent:** Run **Test #1 Run A** (`LIN2_CLUSTER=0` + `TF_DSV41_WIN_PROF=1` + `PHASES=1` + 3-rep fixed-salt `bench.py`) on the live `0127` Sparks immediately to confirm both the `LIN2_CLUSTER` `R=16`/`slot` regression and the `engram_gate` `sync_ns` share before cutting `0128`.