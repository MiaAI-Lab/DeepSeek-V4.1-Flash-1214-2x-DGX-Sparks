> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-hydrogen | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

## 1. Net-New / Untested High-ROI Experiments, Knobs, and `0128` Builds

*(Excluding everything already landed in `.int0127/.env`, everything falsified, and `opt0127:12`'s already-queued `K=2` direct-RDMA `x3ld_epi.down -> mhc`, sharded `router_gemv`, and `ctrl_off` control ring.)*

### A. Zero-Rebuild Config Tests (Live `0127` Image, `$0` Rebuild)

1. **Untested Prefill Accelerator Stack: `PF_4K=1` + `PF_WS_SHARE=1` + `GM_GU2=1` + `PF_WS_KEEP=1` vs. `PF_TBO=1` + `TF_DSV41_PF_TBO_GM_SMS=24` (`scripts/config.sh:170,181-183,525-529,559`, `serve_knobs.zig:82-91`)**
   - **What it does:** `.int0127/.env` (`opt0127:5`) still leaves `PF_4K=0`, `GM_GU2=0`, `PF_WS_SHARE=0`, `PF_WS_KEEP=0`, and `PF_TBO=0`. `PF_4K=1` doubles CED encoder segment size (`2048 -> 4096`), halving `pfdense`/`x3gm` weight traffic; `GM_GU2=1` upgrades `gateup2` from `64`- to `128`-member tiles (`gm2pf.zig:20-26`); `PF_WS_SHARE=1` + `PF_WS_KEEP=1` reuses forward buffers and caches the `k4~` allocation across segments (`forward_prefill_k4.zig:23-42,126,205-213`). Separately, `TF_DSV41_PF_TBO=1` + `TF_DSV41_PF_TBO_GM_SMS=24` runs two encoder micro-batches `1` layer apart on `main` + `branches` (`forward_prefill.zig:306-398`), overlapping `40` CX7 RoCE collectives/segment with `x3gm` capped at half of GB10's 48 SMs.
   - **RAM budget (vs. `5.9 / 5.0 GiB` free):** Transient only; `wsAgreed()` (`forward_prefill_k4.zig:140-157`) enforces `PF_WS_FLOOR_GIB` (`3.0 GiB` default at `scripts/config.sh:331` > `MEMGUARD_GIB=2.0`) and falls back cleanly to 2K if tight.
   - **Expected gain:** **`+12–22%` 64K prefill** (`3,261 -> 3,650–3,980 tok/s`; `-2.0..3.4 s` needle TTFT).

2. **Untested `ATTN_SPLIT_ROWS=4` + `L2PF` Contention Sweep + `KV_SKIP_CLEAN_SYNC=1` + `TF_CUDA_SCHED=spin` (`block_index.zig:57-68`, `l2pf.zig:28-51`, `cuda_kv.zig:22-25,135-142`, `dev_arena.zig:12-26`)**
   - **What it does:** `ATTN_SPLIT_ROWS` defaults to `2` (`block_index.zig:58`), leaving `ATTN_SPLIT=4` disabled on **modal `R=3, 4`** (`56.8%` of rounds at `rank0.log:154`). Meanwhile, `L2PF` streams `1,808.8 MiB` across `136` tables at `150 GB/s` (`rank0.log:70`) and has never been swept on `0127` (`L2PF=0` vs. `L2PF_SITE_MASK=3` vs. `L2PF_PACE_GBPS=220`). `KV_SKIP_CLEAN_SYNC=1` skips `compute.synchronize()` inside `DevicePool.syncTables()` (`cuda_kv.zig:135-142`) on the `~99.6%` of decode rounds where no new 256-token KV page is allocated; `TF_CUDA_SCHED=spin` eliminates host sleep/wake latency on `greedy`/`gatedEnd`.
   - **RAM budget:** **`0 B`** (`ATTN_SPLIT_ROWS`, `KV_SKIP_CLEAN_SYNC`, `TF_CUDA_SCHED`); `L2PF=0` frees small L2PF table buffers.
   - **Expected gain:** **`-0.5..1.4 ms/round`** (`+2–5%` `C=1..4` tok/s).

3. **DSpark Portfolio Width & Regime Tuning: `DSPARK_NARROW=0` / `DSPARK_FORCE_W=5` (`C=1`) vs. `DSPARK_W2=1` / `DSPARK_W1=1` + `SAMPLED_CAL=1` (`C=4..6`) (`calib-0127:70-78`, `scripts/config.sh:160-165,206,600-603`, `dspark_slots.zig:730-769`)**
   - **What it does:** On `0127`, `W=5` (`3.573 ms`) costs only **`+0.381 ms`** over `W=3` (`3.192 ms`) at `S=1` (`calib-0127:71,77`), yet `DSPARK_NARROW=3` restricts `C=1` to `W=3` (`J=2` compacted). For `C=4..6` (`S>=3`), `scripts/config.sh:600` forces `DSPARK_W2=0` and `DSPARK_W1=0`, leaving `FULL2` / `FULL1` untested since `0126`.
   - **RAM budget:** **`0 B`** for `DSPARK_NARROW=0 DSPARK_FORCE_W=5`; `<100 MiB` graph captures for `W2=1`.
   - **Expected gain:** **`+3–6%` `C=1` code/greedy** (`W=5` chains); **`+2–4%` `C=6`** (`W=2` cheaper draft + fewer `R>16` spills).

### B. Net-New `0128` Code Builds

4. **Restrict `LIN2_CLUSTER` to `twoTile(M)` (`M=17..32`) + `dense3` `RH=16` Single-Pass + Bucket `14` (`exl3_block_dense.zig:289,317-319,423-436`, `exl3_block_lin2.zig:33-39`, `dense3.cu:217,285`, `rowtab.zig:5`, `calib_gpu.zig:293,469`)**
   - **What it does:** Gate `clusterSplits` on `twoTile(M)` (`M=17..32`) to stop `lanesc_kernel` from regressing `M=1..16` (§2.1); bump `allowDynamicShared(64 * 1024)` at `exl3_block_dense.zig:289` and set `RH=16` for `M=13..16` (`64 KiB <= 101,376 B` on `sm_121`) to eliminate `dense3.cu:335`'s 2-pass `rlo=0,8` loop; add bucket `14` to `rowtab.zig:5` and replace `calib_gpu.zig:469`'s synthetic `V[4,16]-0.45` backfill (`+13.36 ms` cliff at `R=12->13`) with real measurement.
   - **RAM budget:** `~10–20 MiB` host RAM (1 extra bucket under `PROGRAMS_MAX=256`); `0` GPU KV RAM.
   - **Expected gain:** Recovers `0127`'s **`+1.83 ms` at `R=16`** + cuts `R=13..15` by **`2–5 ms`** (**`+4–8%` `C=4..6` tok/s**).

5. **Safe `saveTurn` under `PREFILL_MODE=replay` + Parallel `L1`/`L14` `Gate.run` + `shardIndexAll()` + `denseGb10Enabled()` `K2` Fix (`target.zig:851`, `batch.zig:423-429`, `engram_gate.zig:447-460`, `engram_host.zig:152-159`, `block.zig:503`)**
   - **What it does:**
     - Run a turn-end `encoderLayers` (`0..19` + `glue.ced_stash`) pass over `[ced.hi, pos)` inside `Batch.saveTurn` (`batch.zig:423-429`) before `ss.save()` so `target.zig:851` can safely save multi-turn replies with **zero decode-loop overhead** (`adjudication_caching:20-23`).
     - In `Gate.run` (`engram_gate.zig:447-460`), call `g.src.vtable.issue(L1)` and `issue(L14)` *before* `rows(L1)`/`rows(L14)` (parallelizing `L1`+`L14` NVMe reads), and switch `engram_host.zig:152-159` `prefetch()` (still invoked on every prefill `readAhead()` at `forward_prefill.zig:420`) to `shardIndexAll()`.
     - Remove `block.zig:503`'s `k2 != 10 and !(mtp_gb10 and k2 == 8)` filter so `K2 ∈ {4,6,12}` dense groups use GB10 `48`-SM `dense.plan`, plus `STAGES=2` refit for the 7 refused `x3gm` kernels (`rank0.log:33-39`: `107.5–129 KiB > 101,376 B`).
   - **RAM budget:** `0` GPU KV pool growth (`saveTurn` uses existing `SESSION_RAM_MIB=256` / `SESSION_DISK_GIB=80`).
   - **Expected gain:** **`2–5×` Turn-2+ multi-turn TTFT**, **`-0.2..0.5 ms`** per Engram miss round, **`-0.3..0.7 ms/round`** decode + **`+3–6%`** prefill.

---

## 2. Disagreements With `0127` Conclusions & Hidden Regressions

1. **`LIN2_CLUSTER=1` Is Hurting `M=1..16` (`R=16` `+1.83 ms`, `R=4` `+0.46 ms`, `slot` `+0.50 ms`, `multi.4` `-1.84 tok/s`)!**
   - `opt0127:20,28-31` celebrates `LIN2_CLUSTER=1` as "All-time lowest calibration across the curve" (`R=17..32` DSMEM split-K).
   - **Source proof of regression:** `exl3_block_lin2.zig:33-39` defines `clusterSplits(tab, m)` for **`1 <= m <= 32`** (not `17..32`!), so `exl3_block_dense.zig:423-436` dispatches `lanesc_kernel` on **every `M=1..16` launch** whose segments share `SK in 2..8` — specifically **`xGroup` (`wq_a+wkv`, `total_nb=16 < 28` -> `SK=2, WK=8` at `block.zig:508-515`)** across ~36 layers + DSpark!
   - Why `lanesc_kernel` loses at `M=1..16` vs. `dense3.cu`:
     (a) `lin2.cu:392,401` omits `dense3.cu:169-176`'s `has_hi = (R > 8)` skip, firing **2× dead `ld_evict_last32` loads** on `R<=8` (`calib-0127:6,69` vs `exp2:6,69`: `R=4` rose `33.19 -> 33.65 ms`, `slot` rose `5.57 -> 6.07 ms`, meaning `V[4+4]` = `table[7]+slot` at `calib_measure.zig:397-399` rose `47.81 -> 48.30 ms`).
     (b) At `M=16`, `xGroup`'s `Z` buffer (`256 KiB`) fits in L2 via `st_f4_evict_last` + `discard.global.L2` (`dense3.cu:331,398`), whereas `lanesc_kernel` inflates SMEM to `40,960 B` (`exl3_block_dense.zig:433`) and forces cluster co-scheduling + **two `cl.sync()` barriers** (`lin2.cu:455,466`). Net result vs. `Exp 2`: `R=32` gained only `-0.34 ms` (`101.54 -> 101.20`) while **`R=16` regressed `+1.826 ms` (`59.35 -> 61.17`)**, `multi.4` dropped `134.55 -> 132.71 tok/s`, and `C1 top_k=20` dropped `67.36 -> 65.09 tok/s` (`opt0127:41,48` vs `exp1_exp2:55,60`).

2. **`engram.wait` (`1.402 ms/call` / `6,282 ms`) Is 82% Stream-Sync & Lock Serialization, Not NVMe (`1,151 ms`), and `Gate.run` Serializes `L1 -> L14`!**
   - `exp1_exp2:27` conflates `engram.wait = 6,282 ms` with NVMe misses (`200,930`, `2.02 GB`).
   - **Source proof:** `2026-12-20_phases_exp1.json:1` proves actual `io_uring` wait (`engram.wait_ms` from `engram_rows_linux.zig:284-291`) is only **`1,151.25 ms` (`0.257 ms/call`)**! The remaining **`5,131 ms` (`81.7%`)** is inside `armEngram` (`forward_engram.zig:98-100`) -> `Gate.arm` (`engram_gate.zig:263-276`), which executes `syncGatedEnd` / `syncRunner` (`engram_gate_fwd.zig:70-74`) and `g.wait(prev)` (`engram_gate.zig:269`) under `.@"engram.wait"` — absorbing previous-round GPU tail waits, `g.lock` contention against `warm` jobs (`engram_gate.zig:372`), and CPU LUT expansion (`engram_rows_linux.zig:300-304`). Worse, `Gate.run` (`engram_gate.zig:447-460`) calls `rows(L1)` synchronously before issuing `L14`, serializing two `O_DIRECT` NVMe round-trips on every miss.

3. **Critical Benchmark Blind Spots in `0127` Validation:**
   - `0127` never tested **sustained `C=6` (`PARALLEL=6` in `.env:23`)**, **`128K–256K` long-context decode/needle** (where `nk > 184,320` triggers `block_index.zig:11-12`'s Triton `dtopk` fallback under `KV_SPLIT=0`), **thinking-enabled multi-turn (`bench.py:16` forces `--thinking` off)**, or **`tools/smoothness.py` `interrupted_c2`/`c3`** (decode P99 stalls under concurrent 20K cold prefill on `KV_SPLIT=0` + `bulk_limit=256`). Also, `C1 top_k=20` (`128` tokens, random salt) swings `±4–5%` (`69.71 -> 67.36 -> 65.09`) from draft acceptance variance alone, making unpinned `<4%` C1 deltas noisy.

---

## 3. Architecture-Specific Wildcard Mechanisms

1. **GB10 Coherent Unified-LPDDR5X Zero-Copy `tp_roce` Collectives (`roce.zig:212-216,250`, `mailbox_ce.cuh:397,423,465`, `mhc_cuda.cu:37,399-405`)**
   - Because GB10 shares one physical LPDDR5X pool over NVLink-C2C, `tp_roce` currently wastes **`240` full-tensor LPDDR5X staging copies/round** (`80` layers × `3` `copy_any` passes in `kGather`: `a.in -> send_slots` at `:397`, `a.in -> w.recv[rank]` at `:423`, `recv_slots -> w.recv[1-rank]` at `:465`).
   - Registering `L.part`/`L.moe` (or a persistent 2-slot `send` ring) directly with `ibv_reg_mr` and switching attention/MoE collectives to `kExchange` (`mailbox_ce.cuh:468-470`) — or teaching `mhc_cuda.cu:37,399` to read local `L.part`/`L.moe` + GPU-mapped `recv_slots[slot]` (`roce.zig:250`) directly — eliminates **`160–240` DRAM copies + `w.recv` traffic** per round (`-0.6..1.2 ms/round`) with zero PCIe BAR constraint.

2. **Grace 10× X925 P-Core / IRQ Isolation + Autonomous Rank-1 `dscr` Engram Pre-Warm (`opt0126_exp1:14-18`, `engram_gate.zig:128`, `dspark_slots_device.zig:281-285`, `dspark_dev.zig:456-458`)**
   - Today `PlanLink` (`CPU 19`) shares its `3.90 GHz` X925 P-core with `nvme0q20` (`270M`/`461M` IRQs) and `mlx5_comp19` (`6.7M`/`6.0M` IRQs), while `EngramGate.loop` (`engram_gate.zig:128`) floats unpinned (risking `2.81 GHz` A725 E-cores). Pinning `mlx5` IRQs to X925 `CPU 16–17`, `nvme0` + `EngramGate.loop` to `CPU 18`, and keeping `ROCE_CPU=15` / `PlanLink=19` clean eliminates C2C/TCP preemption spikes.
   - Pairing this with a `192 B` Rank-1 `dscr`/`full_out` D2H after Rank 1's local DSpark pass lets Rank 1 autonomously call `warmLocal` (`seq=0`, zero bit impact) during Rank 0's `~0.5–1.0 ms` host gap before `op_rows` arrives.

---

## 4. Top 2 Cheapest Decisive Next Tests / Benchmarks
### Test 1: Zero-Rebuild `LIN2_CLUSTER` Regression Isolation + Decode/Prefill Knob A/B (No Recompile)
- **Step 1A (isolate `LIN2_CLUSTER=1` regression on `0127`):** Boot `.int0127` with `LIN2_CLUSTER=0 ATTN_SPLIT_ROWS=4 KV_SKIP_CLEAN_SYNC=1 TF_CUDA_SCHED=spin`, run `calib` + `bench.py --suite prefill,decode,multi --streams 1,4,6 --reps 5 --salt fixed0127` + `tools/smoothness.py`.
- **Step 1B (prefill & DSpark sweep):** Test `PF_4K=1 PF_WS_SHARE=1 GM_GU2=1 PF_WS_KEEP=1` (and separately `TF_DSV41_PF_TBO=1 TF_DSV41_PF_TBO_GM_SMS=24`) + `DSPARK_NARROW=0 DSPARK_FORCE_W=5` (`C=1`) vs. `DSPARK_W2=1` (`C=4,6`).
- **Go/No-Go Gates:**
  - **1A Go:** `verify R=16 <= 59.5 ms`, `slot <= 5.65 ms`, `multi.4 >= 134.5 tok/s` (`> +1.3%` over `0127`), `multi.6` 0 errors, `smoothness.py` `interrupted_c3` P99 `< 250 ms`.
  - **1B Go:** `prefill.64000 >= 3,600 tok/s` (`>= +10%`), `needle.64000` `2/2`, Rank 1 `MemAvailable >= 3.0 GiB` (above `MEMGUARD_GIB=2.0`), `0` `ws_fallbacks`.

### Test 2: Full Blind-Spot Stress + `PHASES=sync` Attribution (`0127` Live Sparks)
- **Command:** Restart once with `TF_DSV41_PHASES=sync TF_DSV41_WIN_PROF=1 TF_DSV41_PHASES_OUT=/tmp/phases_0127.json` and run:
  `python3 -I tools/bench.py --prefill-sizes 8k,64k,128k --needle-sizes 64k,128k,256k --streams 1,4,6 --thinking --reps 3` + `python3 tools/smoothness.py --suite all`.
- **Go/No-Go Gates:**
  - **256K Needle & `C=6` Go:** `needle.128k` & `needle.256k` `100%` correct, `multi.6` stable with `0` `memguard` dips `< 2.5 GiB`.
  - **Attribution Gate for `0128`:** Confirm exact `engram.wait` vs. `engram.wait_ms` split and `window` `R=1..16` delta; if `LIN2_CLUSTER=0` wins Test 1A, ship `twoTile(M)`-gated `LIN2_CLUSTER` + `RH=16` + bucket `14` + parallel `L1`/`L14` `Gate.run` + `saveTurn` re-stash in `0128`.

---

**Files Inspected:** `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md`, `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md`, `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`, `docs/research/opt0126_spark_perf_ceiling_combined_hydrogen.md`, `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `docs/research/profiles/{calib-0127-50fbe62fd21c559a,calib-0126-exp2-a74c9da701dde3c1,calib-stock-38b747bc5bd654fd,2026-12-20_phases_exp1}.json`, `docs/research/profiles/2026-12-20_profile_0125_rank0.log`, `scripts/{config.sh,local.sh.c1-example}`, `.env`, `start.sh`, `tools/{bench.py,smoothness.py,vision_order.py,prefill_yield_check.py,session_marks_check.py,prompt_reuse.py,vision/vision_encoder.py}`, `/tmp/tf1214-src/zig/src/cuda/{exl3_block_dense.zig,exl3_block_lin2.zig,launch.zig,roce.zig,roce_launch.zig}`, `/tmp/tf1214-src/zig/kernels/cuda/{exl3_block/{dense3.cu,lin2.cu,x3ld_epi.cu},deepseek_v41/{mhc_cuda.cu,router_gemv.cu}}`, `/tmp/tf1214-src/zig/src/fabric/tp/{roce.zig,mailbox_ce.cuh}`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_attn.zig,block_index.zig,block_moe.zig,block_wide.zig,block_prefetch.zig,block_prefill.zig,block_prefill_attn.zig,block_prefill_mhc.zig,block_prefill_moe.zig,gm2pf.zig,batch.zig,batch_engram.zig,batch_target.zig,calib_gpu.zig,calib_lanes.zig,config.zig,cuda_kv.zig,cuda_model.zig,dev_arena.zig,dspark_dev.zig,dspark_slots.zig,dspark_slots_device.zig,dspark_slots_ingest.zig,engram_gate.zig,engram_gate_fwd.zig,engram_host.zig,engram_io.zig,engram_rows_linux.zig,forward.zig,forward_engram.zig,forward_glue.zig,forward_graph.zig,forward_prefill.zig,forward_prefill_finish.zig,forward_prefill_k4.zig,phases.zig,phases_timed.zig,round_graph.zig,rowtab.zig,run.zig,sched_host.zig,serve_knobs.zig,serve_knobs_apply.zig,serve_lanes.zig,sessions_gpu.zig,target.zig,draft/{calib.zig,calib_env.zig,calib_measure.zig,costs.zig,depth.zig,joint.zig,lanes.zig},kv/{device.zig,layout.zig},fixtures/dense-k2.txt}`, `/tmp/tf1214-src/zig/src/server/{cli.zig,prompt.zig}`.

**Confidence:** `0.94`

**Recommended Next Step for Parent:** Run **Test 1A** (`LIN2_CLUSTER=0 ATTN_SPLIT_ROWS=4 KV_SKIP_CLEAN_SYNC=1 TF_CUDA_SCHED=spin` with fixed `--salt` on `bench.py --streams 1,4,6` + `calib`) to immediately confirm and recover the `+1.83 ms` `R=16` / `-1.84 tok/s` `multi.4` `LIN2_CLUSTER` regression before starting `0128` edits.