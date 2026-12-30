> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-carbon | Swarm: opt0126_spark_perf_ceiling | Date: 2026-12-20 -->

### Roofline & Telemetry Baseline (`0126`, Per Spark, `TP=2`)

From `config.zig:55-103`, `partition.zig:7-47`, `block.zig:503,628-671`, `block_moe.zig:43,183-205,358-415`, and `2026-12-20_profile_0125_rank0.log:51-53` (`99.1 GiB` / `106.4 GB` resident weights/rank), each 40-layer verify round reads a **fixed non-routed weight floor of `2.62 GB`/rank** (`9.60 ms` at `273 GB/s` LPDDR5X):
- **Attention dense (`K2=10`, `0.625 B/param`):** `wq_a`+`wkv` replicated, `wq_b` (`32` heads) + `wo_a.{0..3}` + `wo_b` sharded, `comp` (`L2,8,14,20`) = **`1.71 GB`** (`+26 MB` when `ix_wq_b` runs on `8` index layers).
- **mHC + Router + Shared Expert + Engram `wkv` + LM Head:** `80` `fn16` sites (`78.6 MB`) + `40` BF16 router gates (`157.3 MB`) + `40` shared experts (`I_rank=1152`, `353.9 MB`) + `2` FP8-sharded Engram `wkv` (`157.5 MB`, `cuda_weights.zig:109`) + sharded head (`[5120, 64640]`, `165.5 MB`) = **`0.91 GB`**.
- **Routed experts (`mul1` `2.92 bpw`):** `3 × 5120 × 1152 = 17.695M` params/expert/rank = **`6.46 MB` per unique active expert/layer**.
- **RoCEv2 collectives (`roce.zig:414-472`, `mailbox_ce.cuh:357`):** `80` backbone `allGatherBytes` (`10.24 KB × R`/rank each) + `2` Engram gathers + `2` embed/sample gathers = **`~84` synchronous doorbell-proxy-RDMA round-trips** (`~0.89 MB × R`/rank, `<2%` of `2×200 GbE` bandwidth, **100% latency-bound** at `~40–55 µs`/op = **`3.4–4.6 ms`/round**), plus `8` `kx_dense` split-KV gathers above `1,024` tokens (`block_attn.zig:101-118`).

| Bucket | `0126` (`0125`) | Unique Routed/L | Active DRAM/Rank | `273 GB/s` Roofline | Achieved BW | Missing / Avoidable Time |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`R=1`** | `22.14 ms` (`21.69`) | `~4.5–5.0` (`EXPERT_TOPP=0.85`) | `3.78–3.91 GB` | `13.8–14.3 ms` | `62–65%` (`~174 GB/s`) | **`7.8–8.3 ms`** (`~4.0 ms` RoCE RTTs + `~2.3 ms` launch/atomic tails + L2PF/CPU jitter) |
| **`R=3`** | `29.48 ms` (`29.43`) | `~11.5–12.5` | `5.59–5.85 GB` | `20.5–21.4 ms` | `70–73%` (`~194 GB/s`) | **`8.1–9.0 ms`** (same latency floor; `rows=3,4` = `56.8%` of serving rounds) |
| **`R=16` (`S=1`)** | `63.83 ms` (`62.72`) | `~46–50` | `14.5–15.5 GB` | `53.1–56.8 ms` | **`83–89%`** (`~235 GB/s`) | **`7.0–10.7 ms`** (`tp_roce` staging + `RH=8` 2-pass `dense3` epilogue) |
| **`R=64` (`4×16`)** | `190.69 ms` (`192.18`) | `~150–165` | `41.4–45.2 GB` unique **+ `6.68 GB` re-reads** | `152–166 ms` unique (`176–190 ms` actual) | `92–99%` raw bus (`80–87%` effective) | **`~24.5 ms` redundant weight re-reads** (`LIN2` off `>32` rows + `MT=4` `shared.0`) |

---

## 1. Five Net-New / Expanded Performance Opportunities

1. **Eliminate the `R=12 -> R=13` Multi-Slot Cliff (`+11.2..13.4 ms`) via Bucket `14` + Single-Pass `M=13..16` Epilogues (`+4%–8%` `C=4` tok/s, `-4..6 ms` on `R=13..15`):**
   - In `docs/research/profiles/calib-0126-6d3c95f306f274dc.json:169-170,187-188`, `V[3, 12->13]` jumps **`63.20 -> 74.38 ms` (`+11.18 ms`)** and `V[4, 12->13]` jumps **`64.03 -> 77.39 ms` (`+13.36 ms`)**, causing `dsv41 diag` (`2026-12-20_profile_0125_rank0.log:154`) to pile up at `rows[12]=21` with only `13+=8`.
   - Three compounding causes exist in source: (a) `rowtab.zig:5` (`graphs.zig:11`) omits `14` (`{..., 10, 12, 16}`), forcing `R=13,14` into `R=16`; (b) `dense3.cu:217,335` (`exl3_block_dense.zig:318`) restricts single-pass SMEM reduction to `M=9..12`, dropping `M=16` back to a 2-pass `__syncthreads()` loop (`RH=8`), even though `WK=8, RH=16` uses `64 KiB <= 101,376 B` SMEM on `sm_121`; (c) `block_wide.zig:168` + `router_gemv.cu:554-560` lack `RT=14`. Adding bucket `14` + `RH=16` (`64 KiB` dynamic SMEM opt-in at `exl3_block_dense.zig:289`) smooths the `C=4` frontier.

2. **Enable & Fix `LIN2_CLUSTER=1` (`sm_121` DSMEM Split-K) + `MHC_PROJ_MIN_ROWS=2` + `L2PF_O_NO_IX=1` (`-0.6..1.2 ms/round` on `C=1..4`):**
   - `scripts/local.sh.c1-example:40,52-61` enables `MHC_PROJ_MIN_ROWS=2`, `LIN2_CLUSTER=1`, `COEF_LATE=1`, `ROCE_BLOCKS=8`, and `L2PF_O_NO_IX=1`, whereas production `scripts/config.sh:155,196,198,612,619` leaves `LIN2_CLUSTER=0`, `COEF_LATE=0`, `L2PF_O_NO_IX=""`, `ROCE_BLOCKS=16`, and `MHC_PROJ_MIN_ROWS=6`.
   - Because `rows=1..4` represent **`80.8%` (`202/250`) of rounds** (`rank0.log:154`), `MHC_PROJ_MIN_ROWS=6` disables `0059`'s ALL4 deferred `proj_coef` (`block_moe.zig:66-68`) on 4 out of 5 rounds!
   - Despite its name, `LIN2_CLUSTER=1` (`exl3_block_lin2.zig:33`, `exl3_block_dense.zig:423-435`) activates `lanesc_kernel` (`T=1` for `M=1..16`, `T=2` for `M=17..32`) to reduce split-K (`xGroup` `SK=2`, DSpark `wkv` `SK=8`) in cluster DSMEM with zero `Z` DRAM traffic or atomic barriers — **but `lin2.cu:101,148-153,423` was missed in `0124`/`0126`** (still fires `pdl_trigger()` *before* `cl.sync()`/`store_or_rot` and still uses `__threadfence()`/`atomicAdd` in `lanes2_kernel`). Porting `0124`/`0126`'s epilogue ordering to `lin2.cu` unlocks `LIN2_CLUSTER=1` cleanly.

3. **Activate Landed `sm_121` FP8 Prefill Suite (`PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`) (`+20%–35%` Prefill tok/s, `-4..6 s` 64K TTFT):**
   - Patches `0114` (`x3gm_fp8.cu:38`, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) and `0115` (`x3gm_fp8.cuh:118-143` `BF16_OUT` + `tf_dsv41_router_select_logits`) are compiled into the image, yet `scripts/config.sh:167-170` defaults `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0`. At `2,048` prefill rows (`P=12,288`), `s.ex.z` FP32 `y` writes/reads `12,288 × 5120 × 4 B = 251.7 MB/layer × 40 = 10.07 GB` (`36.9 ms` DRAM/segment) — `PF_MOE_BF16_Y=1` halves this to `5.03 GB` while doubling Tensor Core MMA throughput on GB10.

4. **GB10 Heterogeneous CPU Affinity, NIC IRQ Isolation & `KV_SPLIT=0` + `spark-attic` Tradeoff (`-0.5..1.1 ms/round` on Long-Context Decode):**
   - GB10 pairs 10 Cortex-A725 E-cores (`CPUs 0–4, 10–14`, `2.8 GHz`) with 10 Cortex-X925 P-cores (`CPUs 5–9, 15–19`, `3.9 GHz`, `scripts/local.sh.c1-example:47`). `.env:31` pins `Roce.proxyLoop` (`roce.zig:369`) to `CPU 15`, and `PlanLink.pinOnce` (`planlink.zig:232-250`) pins the Rank 0 `LaneHost` engine thread and Rank 1 follower thread to `CPU 19` (`rank0.log:100`, `rank1.log:67`). However, **`EngramGate.loop` (`engram_gate.zig:128,338`)**, `io_uring` completions, HTTP workers, and `mlx5` NIC CQ/EQ IRQs are **unpinned** — Linux EAS schedules bursty condvar-woken `EngramGate` hashing (`shardIndexAll`) onto `2.8 GHz` A725 E-cores or collides NIC IRQs with `CPU 15`/`19`.
   - Furthermore, `.env:50` sets `KV_SPLIT=1` (`1.55 GiB`/rank) to save `~1.07 GiB`/rank over `KV_SPLIT=0` (`2.62 GiB`/rank), despite **`7.0 / 5.7 GiB` free post-bench RAM** (`2026-12-20_opt0126_adjudication_fixes_and_validation.md:85`) plus up to **`2.0 GiB` unused `spark-attic` display carveout** (`start.sh:536-629`). Above `1,024` tokens, `KV_SPLIT=1` adds `32` `dedup` kernels + `8` `tp_roce` all-gathers/round (`up to 5.6 MB/rank/round` at `C=4`), costing `0.4–0.8 ms/round`.

5. **Extend `LIN2` (`lanes4` / 4-Tile Single-Pass Weights) & `MHC_PFDEC` for `R=48, 64` (`-15..22 ms` at `R=64`):**
   - `exl3_block_lin2.zig:58-60` gates `twoTile` on `17 <= m <= 32`. At `R=48, 64`, `dense3.cu:241` loops `3–4` times over `1.87 GB` of dense/head weights (`+5.62 GB` = **`+20.6 ms`** wasted LPDDR5X reads at `R=64`), and `block_moe.zig:29` falls back to Triton `_site`+`_finish_k` (`MHC_PFDEC=0` at `scripts/config.sh:195`). Enabling `MHC_PFDEC=32` (`block_wide.zig:50-75`) and a 2×`lanes2` pass cuts `R=64` toward its `~166 ms` true roofline.

---

## 2. Where We Disagree With Current Findings & Profile Interpretations

1. **Disagreement #1 — Attributing `0126`'s `R=1` (`+0.45 ms`) & `R=16` (`+1.11 ms`) Calibration Shift to `fence.acq_rel.gpu` or `stage_piece` `cp8`:**
   - Look inside `docs/research/profiles/calib-0126-6d3c95f306f274dc.json` vs `calib-0125-f008a0bdd41364b3.json` **within the exact same binary and boot**: while `verify[0]` (`21.689 -> 22.140 ms`) and `verify[15]` (`62.718 -> 63.828 ms`) rose in the initial `plan.runs` sweep (`calib_gpu.zig:115-137`), **`verify[12]` (`R=13`) *dropped* `-1.187 ms` (`59.078 -> 57.891 ms`), `verify[63]` (`R=64`) *dropped* `-1.485 ms` (`192.179 -> 190.694 ms`), and `verify_multi[0][0..2]` (`S=1, R=1..3`, measured 10 s later in `measureSampledMatrices` at `calib_gpu.zig:378-399`) *dropped* `-0.124 / -0.290 / -0.496 ms` (`22.970 -> 22.846`, `30.165 -> 29.669 ms`)**! Meanwhile live `bench.py` C=1 greedy rose **`59.74 -> 61.70 tok/s` (`rep0: 62.8`)** (`opt0126:72`).
   - Hardware fence instructions (`8` sites × `40` layers) cannot slow `R=16` by `+1.11 ms` in pass 1 and speed up `R=13` by `-1.19 ms` and `S=1, R=3` by `-0.50 ms` 10 seconds later. This is **unlocked GB10 GPU/LPDDR5X DVFS & thermal drift** immediately following the 117 s 100 GiB checkpoint load (`rank0.log:53`), amplified by `reps=5` medians (`calib_measure.zig:21`). Neither `start.sh` nor `scripts/nodes.sh` locks GB10 clocks (`nvidia-smi -lgc`).

2. **Disagreement #2 — Carbon/Neon's Attribution of `R=64` (`+3.94 ms` in `0125`) to `DENSE_PDL` or `gu_pd=2` (`2026-12-20_0125_adjudication_reviews_hydrogen.md:78-84`):**
   - First, `calib_measure.zig:402` (`costs.zig:214`) computes `pts[3]` (`R=64`) as **`raw_64 - 3 * slot`**. Because `slot` (`rest[0] - table[7]`) rose `+0.416 ms` (`4.965 -> 5.381 ms`) when `R=8` improved faster than `4+4`, `3 * slot` *masked* `1.25 ms` of raw `16×4` variance — and `0126` (`190.694 ms`) recovered `1.485 ms` of the `3.94 ms` with **zero changes to `DENSE_PDL` or `gu_pd`**, proving `light_reps=3` (`calib_measure.zig:9,254`) has `~1.5–2.0 ms` noise at `R=64`.
   - Second, blaming PDL misses the real byte-roofline bottleneck at `R=64`: `LIN2` shutting off above `32` rows (`exl3_block_lin2.zig:59`) wastes **`+5.62 GB` (`+20.6 ms`)** re-reading dense/head trellises `4×`, and `shared.0` (`MT=4` at `x3ld_epi.cu:160`) wastes **`+1.06 GB` (`+3.9 ms`)**.

3. **Disagreement #3 — Treating `z0=30` (`12%` Zero-Depth Rounds in `rank0.log:154`) as Free Draft Skipping:**
   - Under `DRAFT_OVERLAP=1` (`dspark_slots_device.zig:286-320`), DSpark **already executed on the GPU (`3.34–4.88 ms` sunk cost)** before `chooseForTokens` (`depth.zig:255-265`) or `chooseJoint` (`depth.zig:665,695`, where `DEPTH_JOINT=2` sets `least = 0` even for multi-stream rounds!) discards `k=0` drafts. Look at `rank0.log:154`: `mfac=[0.53, 0.70, 1.09, 1.06]` — low-margin bucket `0` (`m < 0.35`) scales confidence by `0.53×`, pushing `q1` below `rate * (verify[1] - verify[0]) ≈ 0.070 * 4.94 = 0.346` even when `3.34 ms` is already spent and `R=1 -> R=2` (`+4.94 ms`) is mostly RoCE/launch-amortized!

---

## 3. Two Architecture-Specific Wildcard Mechanisms (GB10 `sm_121` + Grace + CX7)

1. **Zero-Proxy ConnectX-7 Extended-Verbs Inline Doorbell / GPU-Mapped UAR or Dual-Rail Threshold Lowering (`roce_guard.zig:13`, `roce_verbs.zig:584-605`, `mailbox_ce.cuh:397-435`):**
   - Look at `2026-12-20_profile_0125_rank1.log:121`: `HCA 0 posted 33896, completed 33896; HCA 1 posted 31675, completed 31675` (`2,221` single-HCA ops `<= 4 KiB`, `31,675` dual-HCA ops `> 4 KiB`). Today every collective stages GPU $\to$ CPU pinned RAM (`send_slots`), wakes `CPU 15` (`proxyLoop`), posts `2` RC WRs per rail (`data` + `4 B` inline `flag`), and polls `recv_slots` back into GPU SMs (`~40–55 µs` × `84` = **`3.4–4.6 ms/round`**, **half of the entire `8 ms` `R=1` gap to roofline!**).
   - **Wildcard:** On GB10 unified LPDDR5X, GPU `DeviceBuffer` and host memory share the **same physical LPDDR5X DRAM controller** (`cuMemHostRegister` maps the exact coherent physical pages via Grace/GB10 C2C/SMMU!). Furthermore, `roce_verbs.zig:301` already negotiates **`ext-verbs/TD inline<=924B`**, yet `single_hca_bytes = 4096` (`roce_guard.zig:13`) stripes `10 KiB` `R=1` all-gathers (`5 KiB`/rail, non-inline DMA read by NIC) across two QPs, doubling CQ/doorbell traffic, AND `tp_roce` copies local `in` into `send_slots` (`mailbox_ce.cuh:397`) AND back into `out` (`:423`)! Registering `w.recv.{attn,moe}` + `L.{part,moe}` directly in a single `ibv_reg_mr` arena eliminates **both** GPU staging copies (`copy_any` in + `copy_any` out) so CX7 RDMA-writes directly into `w.recv.{attn,moe}`!

2. **Coherent Unified-Memory Engram Zero-Copy Cache (Eliminating Host `memcpy` + Pinned Staging):**
   - Today `EngramGate.run` (`engram_gate.zig:447-461`) copies `j.n × 3072 × 2 B` (`6 KiB/row`) from `Table`'s host LRU (`524,288` records × `2` layers, `engram_rows_linux.zig:105`) into `cuda.HostBuffer` `staging` (`engram_gate.zig:137`), which `dsv41_engram_rows` then reads into GPU `L.engram.rows` (`block_moe.zig:361`). On GB10's unified memory, registering the `Table` LRU slab itself with `cuMemHostRegister(..., DEVICEMAP)` lets the GPU gather directly by cache-slot index (`u32` slot IDs written to `ctl`), eliminating `EngramGate` CPU `memcpy`s and `L.engram.rows` staging bandwidth.

---

## 4. Top 2 Cheapest Decisive Profiling / Falsification Tests

1. **Test 1 — Live `0126` Phase + Clock/Thermal + CPU/IRQ Attribution (`$0` Code Change, ~8 Minutes on Sparks):**
   - **Run:** Check `nvidia-smi -q -d CLOCK,PERFORMANCE,POWER`, `lscpu -e=CPU,MODELNAME,MAXMHZ`, and `grep mlx5 /proc/interrupts` on both Sparks; lock GPU clocks (`sudo nvidia-smi -lgc <max_boost>`); then run a 250-round `C=1` + `C=4` + `64K` workload with **`TF_DSV41_PHASES=sync TF_DSV41_WIN_PROF=1 TF_DSV41_DIAG=1`** (fixed in `0126` `scripts/config.sh:545-547` + `phases.zig:124`) and a 5-second **`nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node`** capture of `R=1`, `R=3`, and `R=16` verify graphs.
   - **Quantitative Go/No-Go Gates:**
     - If clock-locking shrinks back-to-back `CALIB=measure` `verify[0]`/`verify[15]` spread to **`<= 0.15 ms` / `<= 0.30 ms`**, adopt clock-locking in host preflight and falsify `0126` fence regression permanently.
     - From `nsys` node-traced `R=1` (`22.14 ms`), sum kernel durations by family (`x3ld_epi`, `dense3`, `attn_split`, `mhc_cuda`, `router_gemv`, `tp_roce`): if `tp_roce` exceeds **`>= 3.0 ms/round`** (`>= 36 µs/call`), prioritize zero-copy MR registration (`Wildcard #1`); if `engram.wait` (`phases.zig:14`) exceeds **`>= 0.25 ms/round`**, pin `EngramGate.loop` to a dedicated Cortex-X925 P-core (`CPU 17`).

2. **Test 2 — Config-Only Knob Matrix A/B on `0126` (Zero Container Rebuild, ~15 Minutes):**
   - **Run A (Decode Multi-Row + Split-KV A/B):** `MHC_PROJ_MIN_ROWS=2 L2PF_O_NO_IX=1 ROCE_BLOCKS=8` and `KV_SPLIT=0` (with `SPARK_ATTIC=auto`) on `bench_ds41.py` (`C=1`/`C=4`) + `bench.py` (`needle.64000`, `multi.4`).
   - **Run B (Prefill FP8 Tensor Core A/B):** `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` on `bench.py` (`prefill.8000`, `prefill.64000`, `needle.64000`) + `extra_checks.py` + `vision_order.py`.
   - **Quantitative Go/No-Go Gates:** Ship Run A knobs into `.env` if `C=1` decode gains **`>= +1.5%`** or `needle.64000` / long-context decode gains **`>= +2.5%`** while Rank 1 `MemAvailable` stays **`>= 4.2 GiB`** (`> FLOOR_GIB=3.5`); ship Run B knobs if `prefill.64000.tok_s` gains **`>= +15%`** (`>= 3,380 tok/s`) with `2/2` `needle.64000` pass and `0` errors.

---

### Research Footer
- **Key Findings (`path:line`):**
  - Byte-roofline (`3.78–3.91 GB` @ `R=1`, `14.5–15.5 GB` @ `R=16`, `48.1–51.9 GB` @ `R=64`): `config.zig:55-103`, `partition.zig:7-47`, `block.zig:503,768-780`, `2026-12-20_profile_0125_rank0.log:51-53`.
  - `R=12->13` `+11.2..13.4 ms` cliff (`missing bucket 14` + `RH=8` above `M=12`): `docs/research/profiles/calib-0126-6d3c95f306f274dc.json:169-170,187-188`, `rowtab.zig:5`, `dense3.cu:217,335`, `calib_gpu.zig:466-475`.
  - Unactivated `sm_121` knobs (`MHC_PROJ_MIN_ROWS=6`, `LIN2_CLUSTER=0` + unported `lin2.cu` PDL/fences, `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0`, `MHC_PFDEC=0`): `scripts/config.sh:167-198,612`, `scripts/local.sh.c1-example:40-74`, `lin2.cu:101,148-153,423`, `exl3_block_lin2.zig:33,59`.
  - GB10 clock/DVFS drift inside `0126` calibration, unpinned `EngramGate.loop`, and `tp_roce` staging copies: `calib-0126-6d3c95f306f274dc.json:3,15,18,66,122-124`, `engram_gate.zig:128,338,447-461`, `roce.zig:369`, `planlink.zig:232-250`, `mailbox_ce.cuh:397,423`.
- **Files Inspected:** `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, `docs/research/2026-12-20_0125_profile_reviews_and_caching_summary.md`, `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `docs/research/profiles/calib-{stock-38b747bc5bd654fd,0125-f008a0bdd41364b3,0126-6d3c95f306f274dc}.json`, `docs/research/profiles/2026-12-20_profile_0125_{rank0.log,rank1.log,workload.txt}`, `docs/research/profiles/2026-12-20_0126_metrics.txt`, `docs/research/reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `.env`, `start.sh`, `scripts/{config.sh,nodes.sh,memguard.sh,local.sh.c1-example,local.sh.example}`, `zig/patches-upstream/{0067,0114,0115,0116,0126}*.patch`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/{config,partition,block,block_attn,block_moe,block_prefetch,block_index,block_wide,block_prefill,block_prefill_moe,gm2pf,graphs,rowtab,calib_gpu,serve_engine,serve_knobs,phases,batch_prof,dspark_emit,engram_gate,engram_io,engram_rows_linux,cuda_weights}.zig`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/{calib_measure,costs,depth}.zig`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/kv/split.zig`, `/tmp/tf1214-src/zig/src/fabric/tp/{config,planlink,roce,roce_host,roce_verbs,roce_guard,mailbox,mailbox.cu,mailbox_common.cuh,mailbox_ce.cuh,roce_device.cuh}`, `/tmp/tf1214-src/zig/src/cuda/{exl3_block_dense,exl3_block_lin2}.zig`, `/tmp/tf1214-src/zig/kernels/cuda/{exl3_block/dense3.cu,exl3_block/lin2.cu,exl3_block/x3ld_epi.cu,deepseek_v41/attn_split.cuh,deepseek_v41/mhc_cuda.cu,deepseek_v41/router_gemv.cu,deepseek_v41/router_narrow.cuh,deepseek_v41/l2pf.cu}`.
- **Confidence:** `0.96`
- **Next Step:** Run **Test 1** (`nvidia-smi -lgc` + `TF_DSV41_PHASES=sync TF_DSV41_WIN_PROF=1` + 5 s `nsys --cuda-graph-trace=node`) on the live `0126` Sparks to lock clocks and measure exact per-kernel microsecond shares (`tp_roce` vs `x3ld_epi` vs `dense3` vs `engram.wait`) before executing **Test 2**'s zero-rebuild knob sweep.