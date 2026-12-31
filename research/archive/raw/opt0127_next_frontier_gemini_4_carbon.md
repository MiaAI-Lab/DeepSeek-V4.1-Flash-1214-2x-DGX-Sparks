> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-carbon | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

### 1. Net-New High-ROI Experiments, Knobs & `0128` Builds

#### A. Zero-Rebuild Config & OS Tests (Immediate on `.int0127`)

1. **Fix `GRAPHS_MAX=24 -> 96` + `DSPARK_NARROW=0` / `LOOKUP_MIN=3` + CPU 15/19 IRQ Isolation**
   - **Why it was missed:** `0126` raised `PROGRAMS_MAX=64 -> 256` (`scripts/config.sh:112`), but left `GRAPHS_MAX=24` (`scripts/config.sh:111`), which **halves the engine's own `48` default** (`/tmp/tf1214-src/zig/src/families/deepseek_v41/graphs.zig:30,55`). Under `ROUND_GRAPH=1`, the split head/tail cache holds `2 * GRAPHS_MAX = 48` graphs = only **24 `(rows, ctx)` pairs** (`/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_graph.zig:176`). In `docs/research/profiles/2026-12-20_phases_exp1.json:1`, even a short `bench.py` run built `builds=36` programs (`72` split graphs needed) and hit **`captures=76`** (4 LRU evictions + synchronous 2-rank `Agreement` + `cuGraphInstantiate` stalls). Meanwhile, `calib-0127` (`docs/research/profiles/calib-0127-50fbe62fd21c559a.json:71,77`) shows `W=5` (`3.573 ms`) costs just **`+0.381 ms`** over `W=3` (`3.192 ms`) at `S=1`, and `CPU 19` (`PlanLink`) currently shares its X925 P-core with `nvme0q20` (`461M` IRQs) and `mlx5_comp19` (`6.7M` IRQs) (`docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:18`).
   - **RAM & Expected Gain:** Each split `(rows, ctx)` pair costs `~12–16 MiB` (`docs/research/profiles/2026-12-20_profile_0125_rank0.log:109-173`), so `GRAPHS_MAX=96` budgets `<= 1.0 GiB` on demand, auto-shedding at `GRAPH_FLOOR_GIB` (`scripts/config.sh:371-381`, `graphs.zig:36-37`) well inside `5.9 / 5.0 GiB` free RAM (`DSPARK_NARROW=0`, `LOOKUP_MIN=3`, and `smp_affinity` cost `0 B`). Expected: **`0` graph re-captures** in multi-turn/long-context serving and **`+3–6%` C1/code tok/s**.

2. **Prefill RoCE Overlap (`PF_OVERLAP=2 PF_OVERLAP_SITE=1`) & Guarded `PF_4K=1 PF_WS_SHARE=1 GM_GU2=1`**
   - **Mechanism:** Neither prefill overlap (`scripts/config.sh:179-180`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/serve_knobs_apply.zig:110-122`) nor `PF_4K=1` (`/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_prefill_k4.zig:95-102,140-156`) has been tested atop `0127`'s `PF_MOE_FP8=1 PF_MOE_BF16_Y=1` stack. `PF_OVERLAP=2 PF_OVERLAP_SITE=1` pipelines prefill attention/MoE RoCE exchanges in `1,024`-row pieces on `branches` (`block_prefill.zig:40,74-78`). `PF_4K=1 PF_WS_SHARE=1` reuses forward buffers (`k4Trim`) and dynamically checks `MemAvailable >= PF_WS_FLOOR_GIB` across both ranks via `wsAgreed()` before allocating, falling back to `2,048` rows if tight.
   - **RAM & Expected Gain:** `PF_OVERLAP=2` adds `~40 MiB` (`L.xrows`); `PF_4K=1` with `PF_WS_KEEP=0` (`scripts/config.sh:170`) frees its workspace immediately after prefill (`0 B` steady decode cost). Expected: **`+8–18%` prefill tok/s** (`3.26k -> 3.55–3.85k tok/s`, `-1.5..3.0 s` 64K TTFT).

#### B. `0128` Surgical Engine & Kernel Builds

3. **Restrict `LIN2_CLUSTER` to `M=17..32` (or Fix `lanesc` `has_hi`), Add `dense3` `RH=16` + Bucket `14`, and Fix `denseGb10Enabled()`**
   - **Mechanism (`0 B` RAM):**
     1. Gate `l2.lanesc` in `/tmp/tf1214-src/zig/src/cuda/exl3_block_dense.zig:423-425` to `twoTile(M)` (`M=17..32`), and fix `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/lin2.cu:392,401` to pass `has_hi = (R > 8)` instead of calling the 5-arg `load_a` wrapper (`dense3.cu:178`) that hardcodes `has_hi = true`.
     2. Extend single-pass SMEM reduction in `dense3.cu:217` and `exl3_block_dense.zig:289,318` from `M<=12` to `M<=16` (`WK=8 -> 64 KiB <= 101,376 B`), add `14` to `/tmp/tf1214-src/zig/src/families/deepseek_v41/rowtab.zig:5`, and time `R=13..15` in `/tmp/tf1214-src/zig/src/families/deepseek_v41/calib_gpu.zig:293,469`.
     3. Drop the `k2 != 10` filter in `/tmp/tf1214-src/zig/src/families/deepseek_v41/block.zig:503` so `K2 ∈ {4,6,8,12}` dense projections use GB10 wave sizing instead of Hopper `blocks=192` (`exl3_block_dense.zig:20`).
   - **Expected Gain:** Recovers **`-1.83 ms` at `R=16`**, **`-0.36..0.50 ms` on `R=3..4` & `slot`**, **`-2..4 ms` on `R=13..15`**, and **`-0.4..0.8 ms/round`** across `R=1..12`.

4. **Remove Layer-42 Host Stall in `EngramGate.arm` + Vectorize Prefill Engram (`0 B` RAM)**
   - **Mechanism:** `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/engram_gate.cu:29` reads a single scalar `ctl[0]` (`ctl_want`), forcing `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_gate.zig:265` (`syncGatedEnd`, `engram_gate_fwd.zig:70-73`) to call `f.gated_end.synchronize()` — where `f.gated_end` is recorded **after Layer 42** (`/tmp/tf1214-src/zig/src/families/deepseek_v41/batch.zig:320`), 28 layers after Layer 14 finished reading `staging`! Indexing `ctl_want` by `(seq & 1)` (or advancing a GPU-side counter after Layer 14's `gateCopy` at `batch_graph.zig:74`) plus switching prefill `engram_host.zig:152-159` to `shardIndexAll()` eliminates `~1.1 ms/round` host sync serialization.

5. **2-Half Direct-RDMA `x3ld_epi.down -> mhc_cuda` + `192/192` Sharded `router_gemv` (`0 B` RAM)**
   - **Mechanism:** As adjudicated in `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md:10-11,29-36`, validate `K=2` mid-kernel HCA 0/1 doorbells in `tf-tp-test` first, then fuse `x3ld_epi.down` (`nb=0..19` / `20..39`) -> half-polling `mhc_cuda`, and shard `[384,5120]` BF16 `router_gemv` (`157.29 MB/round`, `block_moe.zig:201-212`) 50/50 *before* `shared_expert` with `<=924 B` inline RDMA overlapped behind `shared_expert`. Expected: **`-1.6 to -2.8 ms/round`** (`+8–13%` modal decode), 0-bit greedy diff.

---

### 2. Disagreements With `0127` Conclusions & Hidden Regressions

1. **`LIN2_CLUSTER=1` Did NOT Improve the Full Curve — It Caused the `R=16` (`+1.82 ms`), `slot` (`+0.50 ms`), `multi.4` (`-1.4%`), and `C1 top_k=20` (`-3.4%`) Regressions vs. Exp 2**
   - `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:19,28,38-51` compares `0127` only against Stock `int0121` and states `LIN2_CLUSTER=1` targets `R=17..32`. Direct comparison of `calib-0126-exp2-a74c9da701dde3c1.json` vs `calib-0127-50fbe62fd21c559a.json` and `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:55-64` shows `0127` **regressed** `R=3` (`29.55 -> 29.92 ms`), `R=4` (`33.19 -> 33.65 ms`), `R=16` (`59.35 -> 61.17 ms`, **`+1.826 ms`**), `slot` (`5.572 -> 6.074 ms`, **`+0.502 ms`** — computed as `V(4+4) - V(8)` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/calib_measure.zig:276,398`, which inflates greedy multi-slot pricing `slot*(S-1)` in `costs.zig:89`), `multi.4` (`134.55 -> 132.71 tok/s`), and `C1 top_k=20` (`67.36 -> 65.09 tok/s`).
   - **Why:** `/tmp/tf1214-src/zig/src/cuda/exl3_block_lin2.zig:33-38` (`clusterSplits` allows `m = 1..32`) and `exl3_block_dense.zig:423-425` (`!two`) route **all `M=1..16` split-K launches** into `lanesc_kernel<..., T=1>`. Unlike `lanes_linear_kernel` (`dense3.cu:171-176,252,378-380`), `lanesc_kernel`: (a) calls 5-arg `load_a` (`lin2.cu:392,401`), **doubling dead `xh` global loads for `M=1..8`**; (b) adds `+8 KiB` `part` SMEM (`24 KiB` at `WK=4, MINB=3`) and forces `SK=8` GPC cluster co-residency across 48 SMs; and (c) traps all `SK` CTAs across **two `cl.sync()` barriers** (`lin2.cu:455,466`) before `0127`'s moved `pdl_trigger()` (`:467`), whereas `dense3.cu` releases `SK-1` SMs immediately.

2. **`engram.wait = 1.402 ms/call` (`6.28 s`) Is 81.7% Host-GPU Sync & Prefill CPU Staging, NOT NVMe Latency**
   - In `docs/research/profiles/2026-12-20_phases_exp1.json:1`, actual NVMe I/O wait across all `200,930` misses is `engram.wait_ms = 1,151.25 ms` (`0.26 ms/round`). The other **`5,130.68 ms`** comes from `/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_engram.zig:98-100` wrapping `Gate.arm`, which executed **`gate_syncs = 4,352`** `f.gated_end.synchronize()` stalls waiting for **Layer 42** of the prior round (`batch.zig:320`), plus `129` ungated 2,048-row prefill `fillEngramRows` calls (`forward_engram.zig:44,64`) doing CPU N-gram hashing, page-aligned `O_DIRECT` allocs (`engram_io.zig:597`), and scalar LUT expansion (`engram_rows_linux.zig:300-304`).

3. **`single_hca_bytes = 16384` Had Near-Zero Impact on Modal Decode (`-22 µs` at `R=1`) and Halves `R=2` Engram Gather BW**
   - `R=1` verify moved `21.846 -> 21.824 ms` (`-0.022 ms`, inside unlocked-clock noise), `R>=2` (`>=20 KiB`) backbone collectives still use 2 HCAs (`roce_guard.zig:99-102`), and `engram_rows` at `R=2` (`2 * 3072 * 2 B = 12,288 B <= 16,384 B`, `rank0.log:106`) dropped from `400 GbE` dual-rail to `200 GbE` single-rail.

4. **Critical Unmeasured Regimes & `bench.py` Blind Spots**
   - **Zero `128K–512K` tests under `KV_SPLIT=0`:** `/tmp/tf1214-src/zig/src/families/deepseek_v41/longpf.zig:11,26` (`256 MiB` `stream_topk` scratch) + `1.57M` replicated KV pool have never been stressed past `64K` against Rank 1's `5.0 GiB` margin (`FLOOR_GIB=3.5`).
   - **Zero VLM-under-decode, `C=6` (`calib-0127:197`), or multi-turn `thinking=true` benchmarks:** `tools/vision/vision_encoder.py:147` runs PyTorch ViT on `--gpus all --memory=6g` competing for Rank 0 SMs/LPDDR5X; `tools/bench.py:16,360` uses `thinking=False, T=0, reps=3` under unlocked clocks (`C4 top_p` TTFT swung `614 -> 797 ms`, `opt0127:44`); and `saveTurn` remains disabled under `PREFILL_MODE=replay` (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:12-22`).

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Unified-LPDDR5X Zero-Copy GPU-Decompressed Engram Cache (`GB10 C2C + sm_121 FP8`)**
   - `engram_io.zig:532` stores `524,288 × 264 B = 138.4 MB/layer` (`276.8 MB/rank`) of E4M3+scale records in host RAM, which `EngramGate.run` (`engram_gate.zig:447-461`) scalar-expands via a `128 KiB` CPU LUT (`engram_rows_linux.zig:303`) into `6 KiB/row` pinned `staging`, then copies again in `gate_copy_kernel` (`engram_gate.cu:50`). On GB10's coherent `900 GB/s` Grace-Blackwell C2C unified memory, `cuMemHostRegister(DEVICEMAP)` the `276.8 MB` `t.recs` slab once (`0 B` extra RAM), publish `u32` slot IDs (`32 B/row` = **192× smaller** host writes), and decode `264 B` E4M3+scale -> BF16 on `sm_121` directly into `send_slots` — deleting CPU LUT expansion, `staging` (`~3 MiB`), and one full LPDDR5X copy on both decode and prefill.

2. **Turn-End CED Encoder Re-Stash (`saveTurn`) + Rank-0 Zero-Hop Vision Cache (`CED + Vision + Asymmetry`)**
   - At `finish_reason`, run a 1-chunk `encoderLayers(0..19)` + `ced_stash` pass over the last `min(reply_len, 127)` generated tokens (`~8–10 ms` once/turn, `0 B` new GPU buffers) so `saveTurn` safely populates `s.ced.*` (`0125_adjudication_caching_hydrogen.md:20-21`), cutting Turn 2+ tool/thinking agent re-prefills from `1–4 s` to `<50 ms`. Pair with relaxing `server/cli.zig:269` for `TF_DSV41_VISION_ADDR` so `--vision-image-cache-mib=128` lives on **Rank 0** (`5.9 GiB` free vs `5.0 GiB` Rank 1), bypassing ViT GPU contention and TCP serialization on repeated images.

---

### 4. Top 2 Cheapest Decisive Next Tests (Live `.int0127`, Zero Rebuild)

1. **Test 1 — Isolate `LIN2_CLUSTER=0` + `GRAPHS_MAX=96` + `DSPARK_NARROW=0` & IRQ Pinning (`~15 min`)**   - **Run on `<spark0-ip>` (`~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0127`):**
     ```bash
     # Pin nvme0q20 / mlx5_comp19 off CPUs 15 & 19 onto P-cores 5-9 on both Sparks, then A/B:
     LIN2_CLUSTER=0 GRAPHS_MAX=96 DSPARK_NARROW=0 LOOKUP_MIN=3 \
       TF_DSV41_PHASES=1 TF_DSV41_PHASES_OUT=/cache/phases_ab1.json TF_DSV41_WIN_PROF=1 ./start.sh restart
     python3 -I tools/bench.py --salt opt0127ab --reps 5 --out /tmp/bench_ab1.json --label lin2c0_g96_w5
     ```
   - **Go / No-Go Gates:** `calib` `R=16 <= 59.60 ms` (`>=1.5 ms` faster than `0127`'s `61.17 ms`), `slot <= 5.65 ms`, `multi.4.aggregate_tok_s >= 134.5 tok/s`, `C1 top_k=20 >= 67.5 tok/s`, `phases_ab1.json` `rowgraphs.captures == 2 * rowgraphs.builds` (zero evictions), Rank 1 `MemAvailable >= 4.2 GiB`, 0-bit greedy SHA match (`7f9174042188`).

2. **Test 2 — `PF_OVERLAP=2` + `128K/256K` Long-Context `KV_SPLIT=0` Headroom Gate (`~20 min`)**
   - **Run on `<spark0-ip>`:**
     ```bash
     PF_OVERLAP=2 PF_OVERLAP_SITE=1 GRAPHS_MAX=96 ./start.sh restart
     python3 -I tools/bench.py --salt opt0127pf --suite prefill,needle \
       --prefill-sizes 8k,64k,128k,256k --needle-sizes 64k,128k,256k --reps 3 --out /tmp/bench_pf_long.json
     ```
   - **Go / No-Go Gates:** `prefill.64000.tok_s >= 3,450 tok/s` (`>= +5.8%` over `3,261`), `needle.{64000,128000,256000}.correct == 2/2`, `errors == 0`, Rank 1 `MemAvailable >= 3.5 GiB` (`FLOOR_GIB`) throughout `256K` (`memguard` triggers = `0`; if `<3.5 GiB`, enable `STREAM_LAZY=1` at `longpf.zig:26` to reclaim `256 MiB`/rank).

---

### Research Summary
- **Key Findings:**
  - `LIN2_CLUSTER=1` hijacks `M=1..16` split-K launches (`/tmp/tf1214-src/zig/src/cuda/exl3_block_lin2.zig:33-38`, `/tmp/tf1214-src/zig/src/cuda/exl3_block_dense.zig:423-425`) into `lanesc_kernel`, which hardcodes `has_hi=true` (`/tmp/tf1214-src/zig/kernels/cuda/exl3_block/lin2.cu:392,401` -> `dense3.cu:178`) and adds two `cl.sync()` barriers before `pdl_trigger()` (`lin2.cu:455,466-467`), explaining `0127`'s `+1.83 ms` `R=16` and `+0.50 ms` `slot` (`calib_measure.zig:276,398`) regressions vs `0126` Exp 2 (`docs/research/profiles/calib-0126-exp2-a74c9da701dde3c1.json:18,70` vs `docs/research/profiles/calib-0127-50fbe62fd21c559a.json:18,69`).
  - `scripts/config.sh:111` caps `GRAPHS_MAX=24` (`48` split graphs < `72` needed for `builds=36` in `docs/research/profiles/2026-12-20_phases_exp1.json:1`), causing live CUDA graph LRU evictions (`captures=76`).
  - `81.7%` (`5.13 s` / `6.28 s`) of `engram.wait` (`docs/research/profiles/2026-12-20_phases_exp1.json:1`) is `Gate.arm` host synchronization on Layer-42 `f.gated_end` (`/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_gate.zig:265`, `batch.zig:320`, `forward_engram.zig:98-100`) plus ungated prefill CPU staging, not NVMe I/O (`wait_ms = 1.15 s`).
- **Files Inspected:** `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md`, `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md`, `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`, `docs/research/2026-12-20_0125_profile_reviews_and_caching_summary.md`, `docs/research/opt0126_spark_perf_ceiling_combined_hydrogen.md`, `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `docs/research/profiles/{calib-0127-50fbe62fd21c559a.json,calib-0126-exp2-a74c9da701dde3c1.json,calib-stock-38b747bc5bd654fd.json,2026-12-20_phases_exp1.json,2026-12-20_0126_metrics.txt,2026-12-20_profile_0125_rank0.log}`, `scripts/{config.sh,local.sh.c1-example}`, `start.sh`, `tools/{bench.py,vision/vision_encoder.py}`, `zig/patches-upstream/0127-dsv41-0127-planlink-hold-roce-single-hca-lin2-pdl-engram-cap.patch`, `/tmp/tf1214-src/zig/src/platform/environment_dsv41_rules.zig`, `/tmp/tf1214-src/zig/src/cuda/{exl3_block_dense.zig,exl3_block_lin2.zig,roce_launch.zig}`, `/tmp/tf1214-src/zig/src/fabric/tp/roce.zig`, `/tmp/tf1214-src/zig/kernels/cuda/{exl3_block/dense3.cu,exl3_block/lin2.cu,deepseek_v41/engram_gate.cu,roce_gather.cu}`, and `/tmp/tf1214-src/zig/src/families/deepseek_v41/{batch.zig,batch_graph.zig,batch_target.zig,block.zig,block_moe.zig,calib_gpu.zig,catalog_geometry.zig,engram_gate.zig,engram_gate_fwd.zig,engram_host.zig,engram_io.zig,engram_rows_linux.zig,forward_engram.zig,forward_graph.zig,forward_prefill.zig,forward_prefill_glue.zig,forward_prefill_k4.zig,forward_types.zig,graphs.zig,host_stage.zig,longpf.zig,round_graph.zig,rowtab.zig,serve_knobs_apply.zig,draft/calib_measure.zig,draft/costs.zig,draft/depth.zig,draft/lookup.zig}`.
- **Confidence:** `0.97`
- **Next Step:** Run **Test 1** (`LIN2_CLUSTER=0 GRAPHS_MAX=96` A/B on `.int0127` with `PHASES=1` and fixed `--salt`) to immediately confirm recovery of the `+1.83 ms` `R=16` / `+0.50 ms` `slot` / `C1` / `multi.4` regressions before cutting `0128`.