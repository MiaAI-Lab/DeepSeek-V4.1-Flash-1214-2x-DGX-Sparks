> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-hydrogen | Swarm: opt0126_spark_perf_ceiling | Date: 2026-12-20 -->

## Roofline Baseline & Where the Milliseconds Hide

On **2× DGX Spark** (`GB10 sm_121`, 48 SMs, 101,376 B SMEM, ~273 GB/s unified LPDDR5X, dual-rail 200 GbE CX7 RoCEv2), `DeepSeek-V4.1-Flash-1214` (`mul1` EXL3 2.92 bpw, TP=2, `99.1 GiB`/rank at `docs/research/profiles/2026-12-20_profile_0125_rank0.log:53`) moves the following **active bytes per Spark per decode round** (`zig/src/families/deepseek_v41/config.zig:56-102`, `fixtures/config.json:15-16,37-169`, `partition.zig:7-47`):

- **Dense attention (`40` backbone layers):** `wq_a` (`5120×1280`), `wkv` (`5120×512`), `wq_b` (`1280×16384`), `wo_a` (`4×4096×1024`), `wo_b` (`4096×5120`), plus `4×(comp_wkv+ix_wk)`, `3×comp_wgate`, `8×ix_wq_b` = **2.776B params/rank** (**~1.39–1.74 GB** at 4–5 bpw).
- **Shared experts (`40 × 3 × 5120 × 1152`):** **707.8M params/rank** (**~0.354 GB** at 4 bpw).
- **Fixed per-round matrices:** Router gates (`40 × 384 × 5120 × 2 B = 157.3 MB`), LM head (`5120 × 64640 × 6/8 = 248.2 MB`), `mhc.*.fn16` (`78.6 MB`), sharded FP8 `engram.wkv` (`26.2 MB`, `block_moe.zig:365-370`, `rank0.log:51-52`), KV/activations/RoCE (`~10–25 MB`).
- **Routed experts (`384/layer`, `17.695M` params/expert/rank):**
  - `R=1` (`EXPERT_TOPP=0.85`, `min_k=3`, `k_eff ≈ 4.5–5.5`): ~`1.12–1.37 GB` routed ⇒ **~3.4–3.9 GB total/rank** → **12.5–14.3 ms roofline** @ 273 GB/s vs **`22.14 ms`** observed (`calib-0126-6d3c95f306f274dc.json:3`, **56–64% BW**, **~8–9.5 ms missing**).
  - `R=3` (~14 unique experts/layer): ~`5.8 GB` → **~21.2 ms roofline** vs **`29.48 ms`** (`calib-0126:4`, **~72% BW**).
  - `R=16` (~55–70 unique experts/layer): ~`17–19.6 GB` → **~62–72 ms roofline** vs **`63.83 ms`** (`calib-0126:18`, **>90% BW**).
  - `R=64` (~180–212 unique experts/layer): ~`52–55 GB` → **~190–201 ms roofline** vs **`190.69 ms`** (`calib-0126:66`, **~100% LPDDR5X roofline**).

**Key takeaway:** `R=16..64` is already at GB10's 273 GB/s physical ceiling, whereas **low-row decode (`R=1..6`, >80% of live C1/C4 rounds) leaves ~36–44% (~8–9.5 ms at `R=1`) on the table** via launch/barrier serialization, redundant RoCE/KV traffic, L2 thrashing, and un-tuned OS/clock/CPU scheduling.

---

## 1. Five Net-New / Expanded Performance Opportunities

### 1. Disable `KV_SPLIT=1` on 1.5M Pool (`.env:50`) to Cut 8 RoCE Collectives + 32+ Kernels/Round
With `SESSION_MARKS=1` + `PROGRAMS_MAX=256`, `0126` retains **7.0 GiB** free on Rank 0 and **5.7 GiB** on Rank 1 (`docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md:85`, `FLOOR_GIB=3.5`). Keeping `.env:50` `KV_SPLIT=1` (`1060 B/tok = 1.55 GiB/rank`, `rank0.log:67`) forces every `index_sources` layer (`L∈{2,8,14,20,24,28,32,36}`) to run `kx_dense` (`block_attn.zig:113,332`): 4 `dedup` kernels (`kvsplit.cu:177-220`) + a `tp_roce` allGather (`0.30 MB` at `R=1`, `4.78 MB` at `R=16`) + `w.kx.recv` copy, and forces `attn_split.cuh` onto `v16 == false` (`cvs=584`, `2×cp8`, `block_attn.zig:95-96`). Switching to `KV_SPLIT=0` (`2.62 GiB/rank`, `README.md:136`) costs `+1.07 GiB/rank` (leaving ~`5.9 / 4.6 GiB` free) while eliminating **8 RoCE barriers + ~32 CUDA launches/round** (**~0.8–1.5 ms/round**, **+3–5% tok/s**). *(If keeping `KV_SPLIT=1` for 1.5M headroom, `KV_SPLIT_EARLY=1` is already active in `scripts/config.sh:117`.)*

### 2. Activate Already-Built Decode Knobs Omitted from `.env` (`MHC_PROJ_MIN_ROWS=2`, `LIN2_CLUSTER=1`, `COEF_LATE=1`, `L2PF_O_NO_IX=1`, `ROCE_BLOCKS=8`) + Fix `DENSE_GB10`'s `K2==10` Dead Filter
Our `0126` deployment runs `scripts/config.sh` defaults rather than the `C=1`-tuned knobs in `scripts/local.sh.c1-example:40-64`:
- **`MHC_PROJ_MIN_ROWS=6` (`scripts/config.sh:612`, `rank0.log:57`):** `0059` (`ALL4 MIX=false` boundary + deferred `proj_coef`, `block_moe.zig:66-101`) is **completely inactive** on `R=1..5` (76%+ of `dsv41 diag` rounds: `rows[1..5]=[18,42,90,52,4]` at `rank0.log:154`)! Lowering to `MHC_PROJ_MIN_ROWS=2` + `COEF_LATE=1` (`scripts/config.sh:196`) unlocks `0059` across `C=1..2` (**~0.3–0.6 ms/round**).
- **`LIN2_CLUSTER=1` (`scripts/config.sh:198`, `exl3_block_lin2.zig:33-39`):** Enables `lanesc_kernel` DSMEM cluster split-K reduction for `R=17..32`, bypassing global `Z` round-trips (**~1–2 ms** on `R=24..32`).
- **`denseGb10Enabled()` (`block.zig:498-516`):** `if (k2 != 10 and !(mtp_gb10 and k2 == 8)) all_gb10 = false;` disqualifies most `2.92 bpw` dense groups (`K2 ∈ {4,6,8,12}`), falling back to Hopper `blocks = 192` (`exl3_block_dense.zig:20`), oversubscribing GB10's 48 SMs with `SK=8` `Z` reductions. Admitting `K2 ∈ {4,6,8,10,12}` cuts split-K barrier/L2 traffic (**~0.4–0.8 ms/round** at `R=1..12`).
- **`L2PF` Retuning (`rank0.log:70`):** `L2PF=1` blindly streams `16+11+16 = 43 MiB/layer` (`~1.72 GB/round`) at `150 GB/s` via `l2pace.cu:42-63`. Since GB10's L2 cannot hold 43 MiB/layer, `L2PF` at `R=1..6` likely evicts live `Z`/`mhc` lines. Test `L2PF_O_NO_IX=1` (`scripts/config.sh:592`) and sweep `L2PF_SITE_MASK` (`7` vs `4` vs `0`) + `L2PF_F_MB=2..4`.

### 3. Flatten the `R=12 -> 13` `+12.8 ms` Multi-Slot Cliff (`dense3.cu:217` `RH=16` + `rowtab.zig:5` Bucket `14`)
In `calib-0126-6d3c95f306f274dc.json:14-15,169-170,187-188`, `verify` jumps `+4.29 ms` at `R=12->13` (`53.60 -> 57.89 ms`), while multi-slot `V[3,12]->V[3,13]` jumps **`+11.18 ms`** (`63.20 -> 74.38 ms`) and `V[4,12]->V[4,13]` jumps **`+13.36 ms`** (`64.03 -> 77.39 ms`). Two design choices cause this:
1. `rowtab.zig:5` lacks an `R=14` bucket, snapping `R=13` directly to `16` (+23% padded rows).
2. `dense3.cu:217,285-374` sets `RH = (M >= 9 && M <= 12) ? M : min(M, 8);`, forcing `M >= 13` into the **two-pass** `rlo = 0, 8` reduction (`dense3.cu:335-373`)—doubling `__syncthreads()`, `st_f4_evict_last(Z)`, and `SK > 1` atomic barriers across ~160 dense launches/round!
Raising `RH = min(M, 16)` in `dense3.cu` (`WK=4 → 32 KiB` SMEM fits `MINB=3`; `WK=8 → 64 KiB` SMEM fits `MINB=1` on `101,376 B` `sm_121`) + adding bucket `14` eliminates the two-pass penalty (**~2–4 ms** on `R=13..16` and `R=24..64`).

### 4. Unprofiled Hardware/OS Stack: Clock Locking (`-lgc`), Grace P/E-Core & NIC IRQ Isolation, `TF_CUDA_SCHED=spin`, and `ROCE` Sweep
- **GPU/CPU Clocks:** `README.md:66` requires `nvidia-smi -lgc 0,2200` on both Sparks, yet `start.sh` and `scripts/fleet-doctor.py:128-144` never verify locked clocks or CPU `performance` governor.
- **Grace CPU Core Collisions:** On GB10, CPUs `0–4, 10–14` are 2.8 GHz A725 E-cores and `5–9, 15–19` are 3.9 GHz X925 P-cores (`CHANGELOG.md:660-661`). `.env:31` sets `ROCE_CPU=15` and `TF_TP_PLAN_PIN=auto` pins planlink to CPU `19` (`rank0.log:100`), while `engram_gate.zig:128` (`Gate` worker), CX7 NIC IRQs (`rocep1s0f0`/`roceP2p1s0f0`), and the GPU-driving HTTP thread float unisolated, and **`TF_CUDA_SCHED=spin`** (`dev_arena.zig:12-26`) / **`TF_CUDA_HOST_WFE=1`** (`host_wait.zig:29-56`) are unset. Note `rank1.log:121` also shows a 7% rail skew (`HCA 0: 33896` vs `HCA 1: 31675`). Pinning `ROCE_CPU=18`, `TF_CUDA_SCHED=spin`, and separating NIC IRQs / `engram_gate` from X925 GPU/RoCE cores targets **~0.5–1.5 ms/round** tail reduction.

### 5. Untapped Prefill Roofline (`PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`) + `engram_host.zig:152` `shardIndexAll()`
`scripts/config.sh:167-169,578-580` keeps `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0` off. Routed MoE prefill (`block_prefill_moe.zig:110-123`) still runs FP16 `x3gm3` + FP32 `y` + `router_gemv` instead of `sm_121` `QMMA.16832` FP8 (`x3gm_fp8.cu`) + BF16 `y` + cuBLASLt Tensor Core router (`kernels.zig:146-178`). Enabling all three (plus `engram_host.zig:152` `shardIndexAll()` for `forward_prefill.zig:420` `readAhead()`, and `ADAPT_BYPASS` decoupled from `EXPERT_TOPP` at `scripts/config.sh:220-222`) targets **+15–30% prefill throughput** (`2,939 → ~3,400+ tok/s`) and avoids `z0=30` (`12%` zero-depth wasted draft passes at `rank0.log:154`).

---

## 2. Where We Disagree With Current Findings / Profile Interpretations

1. **Attributing `0126`'s `R=1: +0.45 ms` / `R=16: +1.11 ms` / `draft: +0.13 ms` Calibration Delta Purely to `0126` Kernel Edits (`fence.acq_rel.gpu`) Without Accounting for Un-Locked GB10 Clock/Thermal Drift:**
   Comparing `calib-0125-f008a0bdd41364b3.json` vs `calib-0126-6d3c95f306f274dc.json`: `R=1` rose `+0.451 ms`, `R=16` rose `+1.110 ms`, `R=48` rose `+1.477 ms`, **yet** `R=13` dropped **`-1.187 ms`**, `R=24` dropped **`-2.116 ms`**, and `R=64` dropped **`-1.485 ms`**! Adding `fence_acq_gpu()` (`dense3.cu:376`, `x3ld_epi.cu:259,304`) adds ~360 `MEMBAR.GPU` barriers (~`0.2–0.4 ms` at `R=1`, consistent with `draft +0.13 ms`), and cannot simultaneously make `R=16` slower and `R=24`/`R=64` faster. The `±1.1–2.1 ms` swings are `calib_measure.zig:21-27` (`reps=5` median, no `nvidia-smi -lgc`, `calib_gpu.zig:203-204` `~2s` LPDDR5X burst noise), corroborated by `0126` `tools/bench.py` `decode.tok_s` actually *rising* (`59.74 → 61.70`, `0126_doc:72`) while `bench_ds41.py` `C1 greedy` dipped (`66.91 → 64.68`, `0126_doc:63`).

2. **Blaming `R=64` (`188.24 → 192.18 / 190.69 ms`) on `DENSE_PDL=1` / `gu_pd=2` Register Pressure (`review_carbon.md:51`, `review_neon.md:79`):**
   At `R=64`, active weight + KV traffic is **~52–55 GB**, whose **273 GB/s LPDDR5X physical floor is `190–201 ms`** (`calib-0126:66` = `190.69 ms`, **~100% roofline**). With `0 B` spill verified (`0124_doc:19`) and `0126` already recovering `-1.49 ms` (`192.18 → 190.69 ms`), the `+1.3%` gap vs stock is `light_reps=3` (`calib_measure.zig:9`) un-locked-clock + `EXPERT_TOPP` variance, not PDL/occupancy.

3. **Under-appreciated Harm of `slot = 5.332 ms` on Greedy `T=0` Multi-Slot Depth Pricing (`draft/costs.zig:92-104`):**
   Even after proving `slot` (`4.965 → 5.332 ms`) is a `recheck=8` artifact (`adjudication_reviews_hydrogen.md:82`), `costs.zig:99-103` (`verifyMsFor`) only uses `verify_multi[S-1][R-1]` when `is_sampled == true`! For greedy (`is_sampled == false`), `S=4` still pays `rowsMs(R) + 3 × 5.332 = +16.0 ms` when actual `V[4,8] - V[1,8]` is only `51.094 - 43.841 = 7.25 ms` (`2.42 ms/slot`), systematically under-drafting multi-slot greedy `C=4`.

---

## 3. Two Architecture-Specific Wildcard Mechanisms

1. **Unified-Memory Zero-Copy RoCE Staging + `roce_gather_post` Fusion (`tp/roce.zig:212-252`, `cuda/roce_launch.zig:7-25`):**
   Unlike discrete PCIe GPUs, Grace CPU and GB10 GPU share **one 128 GB physical LPDDR5X memory**. Today `tp_roce` (`tp/roce_device.cuh:150-226`) copies `L.part` / `L.moe` into `send_slots` (`cuMemHostRegister`), CX7 writes `recv_slots`, and `tp_roce` copies out to `w.recv` (`2×` extra LPDDR5X copies per exchange across ~80 exchanges/round). Registering `w.recv.{attn,moe}` / `L.part` directly (or enabling `cuda/roce_launch.zig:16-25`'s `roce_gather_post` to fuse rank-fold + mHC `post1` directly out of `recv_slots` for `R <= 32`) eliminates ~`80 × 2` full-tensor LPDDR5X copies and 80 `mhc` read passes.

2. **Two-Tier `524,288`-Record Engram Cache Pinning + Intra-Round `RH=16` `dense3` Single-Pass (`engram_rows_linux.zig:222-224`, `dense3.cu:217`):**
   `engram_rows_linux.zig:223` sets `bulk_limit = @min(r.cap / 4, 16384)`, so `PREFILL_ROWS=2048` reads admit directly into the shared decode LRU, evicting hot decode n-grams during `PREFILL_PIECES=1` interleaved 71K joiner runs (`0126_metrics.txt` exposes zero Engram hit/miss counters; `phases.zig:371-373` only writes them when `TF_DSV41_PHASES` is on). Splitting `524,288` into an SLRU/2Q (or capping prefill read-through at `256`) protects decode n-gram hits from NVMe ~90 µs O_DIRECT stalls (`.env:9`). Paired with `dense3.cu:217` `RH = min(M, 16)` (exploiting `sm_121`'s `101,376 B` SMEM to keep `WK=4` at `MINB=3` in 32 KiB), `R=13..64` halves `dense3` reduction/barrier overhead.

---

## 4. Top 2 Cheapest Decisive Profiling / Falsification Tests

### Test 1: Clock-Locked Zero-Rebuild `PHASES=sync` + `WIN_PROF=1` Env Sweep (~5 min, 0 code changes)
On both Sparks, lock `nvidia-smi -lgc 0,2200` (`README.md:66`), inspect `lscpu -e=CPU,MODELNAME,MAXMHZ` + `/proc/interrupts | grep mlx5`, and run `tools/bench.py --suite decode,multi --streams 4` + `/tmp/bench_ds41.py` with `TF_DSV41_PHASES=sync TF_DSV41_PHASES_OUT=/tmp/phases.json TF_DSV41_WIN_PROF=1` across 4 arms:
- **Arm A (`0126` + `-lgc 0,2200`):** establishes clock-locked `PHASES` (`window` vs `draft.pass` vs `engram.wait` vs `host`) and tests whether `0125↔0126` `calib` variance disappears.
- **Arm B (`KV_SPLIT=0` + `POOL_TOKENS=1310720` or `1572864`):** isolates 8 `kx_dense` RoCE gathers/round.
- **Arm C (`MHC_PROJ_MIN_ROWS=2 COEF_LATE=1 LIN2_CLUSTER=1 ROCE_BLOCKS=8` + `L2PF` sweep `L2PF=0` / `L2PF_O_NO_IX=1` / `L2PF_SITE_MASK=4`):** isolates `L2PF` L2 thrashing vs `0059`/`LIN2_CLUSTER`.
- **Arm D (`DENSE_PDL=0` vs `1`, `ROCE_CPU=18`, `TF_CUDA_SCHED=spin`, `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1`):** isolates PDL, CPU spin, and FP8 MoE prefill.
- **Go/No-Go Gate:** Promote any toggle yielding **≥ +2.0% `decode.tok_s` or `multi.4.aggregate_tok_s`** (or **≥ +10% `prefill.64000.tok_s`** with `needle=2/2` for Arm D prefill) while keeping Rank 1 `MemAvailable >= 4.0 GiB` and **0** `memguard` events.

### Test 2: Live `nsys` + `ncu` Kernel-Stall Dissection on `R=1`, `R=4`, `R=16` (~10 min, 0 code changes)
Capture 10 decode rounds (`C=1` and `C=4`) with `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node` (reusing cached `TF_DSV41_CALIB=zig`), plus `ncu --set full` on one launch each of `lanes_linear_kernel` (`dense3.cu`), `dsv41_x3ld_epi_gu`/`dn` (`x3ld_epi.cu`), `split_kernel` (`attn_split.cuh`), and `tp_roce` (`tp/roce_device.cuh`):
- **Falsifies:** (1) exact `dram__bytes.sum.per_second` vs `smsp__warp_issue_stalled_{long_scoreboard,membar,barrier,nanosleep}` explaining the missing **~8–9.5 ms** at `R=1`, and (2) exact GPU idle bubble across `tp_roce` (`wait_flag_shared` + proxy wakeup) and `window → draft.pass → host`.
- **Go/No-Go Gate:** If `R=1` DRAM BW is **< 70% of 273 GB/s** and `stall_membar` + `tp_roce` bubbles ≥ **1.5 ms/round**, greenlight `dense3` `RH=16` + `denseGb10` `K2∈{4..12}` + unified-memory `roce_gather_post` + `TF_CUDA_HOST_WFE` / IRQ pinning patch `0127`.

---

## Files Inspected & Confidence
- **Files Inspected:** `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, `docs/research/profiles/calib-{stock-38b747bc5bd654fd,0125-f008a0bdd41364b3,0126-6d3c95f306f274dc}.json`, `docs/research/profiles/2026-12-20_profile_0125_{rank0,rank1}.log`, `docs/research/profiles/2026-12-20_0126_metrics.txt`, `docs/research/reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `.env`, `README.md`, `scripts/{config.sh,local.sh.c1-example,nodes.sh,fleet-doctor.py}`, `start.sh`, and `/tmp/tf1214-src/zig/` (`config.zig`, `fixtures/config.json`, `block*.zig`, `l2pf.zig`, `dspark_*.zig`, `draft/{depth,costs,calib,calib_env,calib_measure,lanes,joint}.zig`, `calib_gpu.zig`, `batch*.zig`, `rowtab.zig`, `serve_{knobs,knobs_apply,engine}.zig`, `phases.zig`, `dev_arena.zig`, `cuda_model.zig`, `cuda_kv.zig`, `kv/split.zig`, `engram_{host,gate,rows_linux,io}.zig`, `forward*.zig`, `sampling_gpu.zig`, `cuda/{roce,roce_launch,roce_verbs,host_wait,exl3_block_dense,exl3_block_lin2}.zig`, `fabric/tp/{roce,roce_verbs,roce_device.cuh,mailbox_common.cuh,planlink.zig}`, `kernels/cuda/{exl3_block/{dense3.cu,x3ld.cu,x3ld_epi.cu,lin2.cu,x3seg.cu,x3gm_fp8.cu},deepseek_v41/{attn_cuda.cu,attn_split.cuh,mhc_cuda.cu,mhc_pf.cu,router_gemv.cu,kvsplit.cu,l2pf.cu,l2pace.cu}}`).
- **Confidence:** **0.93** (all kernel geometries, knob wiring, memory footprints, and calibration math directly verified in source/logs; exact per-kernel stall percentages await live `PHASES`/`nsys`/`ncu` capture).
- **Next Step for Parent:** Run **Test 1** (`nvidia-smi -lgc 0,2200` + `PHASES=sync` + `WIN_PROF=1` zero-rebuild sweep across Arms A–D) on the live Sparks before writing patch `0127`.