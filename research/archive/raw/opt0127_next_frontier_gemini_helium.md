> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0127_next_frontier | Date: 2026-12-20 -->

### Findings & Grounded Technical Audit (`0127` / `04a31aff438b`)

*(Hard constraints respected: GB10 clock-locks untouched; none of the landed `0122`–`0127` knobs or falsified approaches are re-proposed.)*

---

### 1. Net-New / Untested High-ROI Experiments, Knobs & `0128` Builds

#### A. Zero-Rebuild Config Sweeps (`.env` / `scripts/local.sh`)

1. **`PF_OVERLAP=2..4` (+ `PF_OVERLAP_SITE=1`), `PF_TBO=1`, and `PF_WS_SHARE=1` / `PF_WS_KEEP=1` — Untested Prefill Overlap Stack**
   - **Evidence:** Wired in `scripts/config.sh:171,176-180,556` and `serve_knobs_apply.zig:106-135` (`branches` side stream already enabled on TP=2, `PF_MOE_FP8=1` + `PF_MOE_BF16_Y=1` + `PF_ROUTER_TC=1` already live). None of `PF_OVERLAP`, `PF_TBO`, `PF_WS_SHARE`, or `PF_WS_KEEP` are in `.int0127/.env` (`docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:5`).
   - **Expected gain & RAM budget:** `+5–15%` prefill at `8K–64K` (`2,876 / 3,261 -> ~3,050–3,700 tok/s`) by overlapping piece-level RoCE exchanges (`PF_OVERLAP=2..4`) or encoder micro-batches (`PF_TBO=1`) with Tensor Core compute. **RAM:** `PF_WS_SHARE=1` is neutral-to-saving; `PF_WS_KEEP=1` holds prefill workspace (watch Rank 1's `5.0 GiB` free vs `GRAPH_FLOOR_GIB=3.5` / `MEMGUARD_GIB=2.0`, `scripts/config.sh:246-248,286`). Note: `PF_4K=1` + `GM_GU2=1` (`scripts/local.sh.c1-example:72-74`, `serve_knobs_apply.zig:97-120`) is **not** zero-rebuild — it requires `./scripts/prepare.sh` to compile 4,096-row Triton AOT cubins and higher peak workspace RAM; test `PF_OVERLAP`/`PF_WS_SHARE` first, then `PF_4K=1` + `GM_GU2=1` separately.

2. **Decode Kernel / Planner Knobs Sitting Dormant in `scripts/config.sh`**
   - **`LIN2_CLUSTER=0` A/B** (`scripts/config.sh:193`, `exl3_block_dense.zig:422-434`): Re-test against `0127` (see §2.1 below). **`0` extra RAM.**
   - **`GRAPHS_MAX=48`** (`scripts/config.sh:111` overrides the engine's own `48` default at `environment_deepseek.zig:45` down to `24`): Raising from `24 -> 48` avoids CUDA graph churn/evictions under mixed `C4`/`C6` row×context keys. **RAM:** check Rank 1 post-capture headroom (each graph costs a small capture pool; `PROGRAMS_MAX=256` already gave `0` eager windows in `docs/research/profiles/2026-12-20_phases_exp1.json`).
   - **`L2PF` / `X3LD_EPI_GU_PD` / `DENSE_PDL` sweep:** Test `L2PF=0` vs `L2PF_PACE_GBPS=220/400` (`l2pf.zig:34-41`, `scripts/config.sh:145-154`), `X3LD_EPI_GU_PD=1` vs `2` (`block_moe.zig:298`, `scripts/config.sh:564`), and `DENSE_PDL=0` vs `1` (`block.zig:462`). **RAM:** `0`.
   - **C1/C4 Speculation & RoCE Knobs (`scripts/local.sh.c1-example:43-58`):** `DSPARK_NARROW=0` / `DSPARK_FORCE_W=5` (default `DSPARK_NARROW=3` at `scripts/config.sh:161`), `LOOKUP_MIN=3` (default `4` at `scripts/config.sh:230`), and `ROCE_BLOCKS=8`. **Expected gain:** `±0.3–1.2 ms/round` on decode and `2–5%` C1/code throughput if suffix lookup fires earlier or `W=5` beats `W=3`. **RAM:** `0`.

3. **Engram Cache & IO Path Knobs (`ENGRAM_CACHE`, `ENGRAM_AIO`, `ENGRAM_POLL`)**
   - **Evidence:** `row_bytes = 264` (`engram_rows.zig:8`), so `ENGRAM_CACHE=524288` (`scripts/config.sh:144`) holds only `~138.4 MB` of record payload per layer × 2 = `~277 MB` per rank (plus hash map/LRU links). Meanwhile `TF_DSV41_ENGRAM_AIO=1` + `TF_DSV41_ENGRAM_POLL=1` (`engram_io.zig:277-323`) are wired and untested against `io_uring` on GB10 NVMe.
   - **Expected gain & RAM budget:** Doubling `ENGRAM_CACHE` to `1048576` costs only **`~0.30–0.40 GiB/rank`** (`5.9/5.0 -> ~5.5/4.6 GiB` free), targeting the `200,930` NVMe misses (`96.7% -> ~98%+` hit rate) in `2026-12-20_phases_exp1.json`.

#### B. Targeted `0128` Builds (Code Changes)

4. **`engram_host.zig:152-159` `shardIndexAll()` + `LIN2_CLUSTER` `M=17..32`-Only Gate + `saveTurn` CED-Stash Refresh**
   - **Tiny `engram_host.zig:152-159` fix:** `prefetch()` (still called on prefill read-ahead at `forward_prefill.zig:407-421` even with `ENGRAM_GATE=1`) loops over both Engram layers calling `h.shardIndex()` separately instead of `shardIndexAll()`, hashing all `2,048` rows twice and allocating per layer (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:45-52`). **`0` extra RAM.**
   - **`exl3_block_dense.zig:423` + `exl3_block_lin2.zig:32-38` gate fix:** Restrict `lanesc_kernel` to `M=17..32` (or benchmark `T=1` vs `lanes` per `M` bucket) so `M=1..16` stops losing `0065`'s single-pass `lanesRedSmem` epilogue (`exl3_block_dense.zig:318-321`) and eating `cl.sync()` overhead (see §2.1).
   - **Safe `saveTurn` under `PREFILL_MODE=replay`:** `target.zig:850-857` still skips `saveTurn` on decode slot release, forcing full Turn-2 re-prefill past the system mark (`docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:10-26`). Running `encoderLayers(0..19) + glue.ced_stash` over `[pos - min(pos, ced.keep), pos)` into `s.ced.*` before `ss.save()` gives zero decode-loop overhead and unlocks full multi-turn prefix reuse. **RAM:** bounded by existing `SESSION_RAM_MIB=256/512` (`scripts/config.sh:128`).

5. **Queued High-ROI TP=2 `0128` Prototypes (Still Unbuilt)**
   - **First:** Standalone `tf-tp-test` `K=2` direct-RDMA `x3ld_epi.down -> half-polling mhc_cuda` microbenchmark (`43` MoE layers; `-1.2 to -2.2 ms/round`, `0` extra GPU weight RAM, `~1–2 MiB` staging slots), followed by 2-wave `sk=2` `wo_b` (`dense3.cu:230` transpose + `block.zig:508-515`) (`docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md:10-12,92-97`).
   - **Second:** Neon's sharded `192/192` `router_gemv` (`157.29 MB` BF16/round currently duplicated on both Sparks) followed by decoupled `shared_expert` overlapping the `<= 924 B` inline RDMA (`-0.45 to -0.85 ms/round`, frees `~78.6 MB/rank` weight RAM if sharded permanently).

---

### 2. Where I Disagree With Current `0127` Conclusions & Hidden Regressions

1. **`0127`'s "All-time lowest calibration across the curve" is an arithmetic artifact of `per_slot` subtraction — raw `R=16..64` actually regressed vs `Exp 2`.**
   - In `calib_measure.zig:397-402`, `build()` sets `per_slot = max(0, rest[0] - table[7])` (the `4+4` window minus `R=8`), then **subtracts** `per_slot * (ceilDiv(b, 16) - 1)` from `b = 24, 32, 48, 64`!
   - Comparing `calib-stock-38b747bc5bd654fd.json`, `calib-0126-exp2-a74c9da701dde3c1.json`, and `calib-0127-50fbe62fd21c559a.json`, `slot` rose monotonically **`4.965 -> 5.572 -> 6.074 ms`** (`+0.502 ms` vs Exp 2, `+1.109 ms` / **`+22.3%`** vs stock). Adding back `per_slot * mult` reveals the **actual raw measured times**:
     - `R=16 (mult=0)`: Exp 2 **`59.35`** -> `0127` **`61.17 ms` (`+1.826 ms`, `+3.1%` slower!)** — and `R=17..23` are linearly interpolated from `R=16`, poisoning the planner across `R=16..23`.
     - `RAW R=24 (mult=1)`: Exp 2 `87.76` -> `0127` **`88.33 ms` (`+0.57 ms`)**
     - `RAW R=32 (mult=1)`: Exp 2 `107.11` -> `0127` **`107.27 ms` (`+0.16 ms`)**
     - `RAW R=48 (mult=2)`: Exp 2 `154.39` -> `0127` **`154.41 ms` (`+0.02 ms`)**
     - `RAW R=64 (mult=3)`: Exp 2 `202.12` -> `0127` **`202.77 ms` (`+0.65 ms`)**
   - *(Minor doc discrepancy too: `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:36` quotes stock `R=32/48` as `108.5 / 151.0 ms`, whereas `calib-stock-38b747bc5bd654fd.json` records `verify[31]=113.103` and `verify[47]=149.922`.)*

2. **`LIN2_CLUSTER=1` does NOT only affect `R=17..32` — it runs on `M=1..16` too, dropping `lanesRedSmem`!**
   - `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:30` states `LIN2_CLUSTER=1` activates on `R=17..32`. In reality, `clusterSplits()` (`exl3_block_lin2.zig:32-38`) accepts **`m = 1..32`**, and `exl3_block_dense.zig:423-433` routes **all** split-K `dense3` calls at `M=1..16` (`two = false`, `t = 1`) into `lanesc_kernel`.
   - Consequences: (a) `lanesc` replaces `lanesRedSmem` (`exl3_block_dense.zig:318-321`, `0065` single-pass `M=9..12` epilogue) with `redSmem(wk, M)` (8-row 2-pass epilogue for `M=9..16`), (b) increases SMEM at `WK=4, M=16, T=1` to `24,576 B` (`40,960 B` at `WK=8, T=1`; `49,152 B` at `WK=8, T=2`) vs `16,384 B` for `lanes` at `WK=4`, and (c) adds **two `cl.sync()` cluster barriers** (`lin2.cu:455,466`). That directly matches `R=16` jumping `+1.826 ms` and `S2 R=11..12` jumping `+1.24 ms` (`calib-0127` vs `calib-0126-exp2`).

3. **`single_hca_bytes=16384` barely moved `R=1`, and `engram.wait` is mostly NOT decode `engram_io.wait`.**
   - `single_hca_bytes=16384` (`roce_guard.zig:13`, `mailbox_ce.cuh:428`) only fires for `padded <= 16 KiB` (`R=1` only; `R>=2` is `>= 20 KiB`), and `R=1` improved by just **`-0.022 ms`** (`21.846 -> 21.824 ms`) — inside noise.
   - In `docs/research/profiles/2026-12-20_phases_exp1.json`, `engram.wait` is **`6,281.93 ms` (`1.402 ms/call`)**, yet `engram.wait_ms` is only **`1,151.25 ms`**. Because `forward_engram.zig:64,98` wraps both synchronous prefill `fillEngramRows` and `armEngram` in `.@"engram.wait"`, **`5,130.68 ms` (`81.7%`) is prefill blocking + arming overhead**, not decode `O_DIRECT` tail latency. (Note: `bulk_limit=256` landed in `0127` prevents prefill LRU eviction, but `fillEngramRows` still stalls synchronously on `200,930` misses.)

4. **Benchmark Variance & Blind Spots (`tools/bench.py:357-368`)**
   - Single-run `bench_ds41.py` comparisons lack variance bars: between `Exp 2` and `0127`, `C4 top_k=20` jumped **`144.51 -> 157.59 tok/s` (`+9.0%`)**, while `tools/bench.py` `multi.4` *dropped* **`134.55 -> 132.71 tok/s` (`-1.4%`)** and `prefill.64000` *dropped* `3,284.5 -> 3,261.0`.
   - Missing regimes: no `128K–512K` prefill/decode/needle (`tools/bench.py:361,364` defaults stop at `32K` / `128K`, and `0127` only ran `8K/64K`), no sustained `C6` (`slots=6`), no mixed vision+decode throughput test, no `--thinking` (`tools/bench.py:366` defaults OFF), and no multi-turn `saveTurn`/prefix-cache TTFT suite.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **GB10 `sm_121` + Dual-Rail CX7: Same-Order 2-Half Zero-Copy RDMA inside `x3ld_epi.down` -> Half-Polling `mhc_cuda` (Unified-Memory Zero-Bounce Pipeline)**
   - GB10's unified LPDDR5X eliminates GPU-to-host staging bounces, and `sm_121` PTX `fence_acq_gpu()`/`atom.acq_rel.gpu` lets `x3ld_epi.down` write `nb=0..19` directly into CX7 `send_slots` and ring **HCA 0**'s doorbell mid-kernel (50% progress) while computing `nb=20..39` and ringing **HCA 1** on completion. `mhc_cuda` CTAs `0..19` poll only `flag_hca0` and start before Half 1 finishes — hiding ~100% of Half 0's RoCE RTT and ~75% of Half 1's while eliminating `80+` `tp_roce` launches and `160` full-tensor LPDDR5X copies (`docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:74-78`). Gate first in standalone `tf-tp-test`.

2. **Grace 10P+10E + Local NVMe Engram: E-Core (`Cortex-A725`) Engram/IRQ Offload + `ENGRAM_AIO/POLL`**   - Right now `PlanLink` runs on **`CPU 19` (`3.90 GHz` X925 P-core)** alongside **`nvme0q20` (`270M` / `461M` IRQs!)** and **`mlx5_comp19` (`6.7M` / `6.0M` IRQs)** (`docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:17-20`), while `ROCE_CPU=15` shares nothing. Moving `nvme0q20` + `mlx5_comp19` IRQs onto dedicated **A725 E-cores (`CPUs 0–4, 10–14`)** and pinning `EngramGate.loop` (`engram_gate.zig:128`) off `CPU 19` eliminates `20–50 µs` C2C proxy preemption spikes with zero kernel changes, and pairing it with `TF_DSV41_ENGRAM_AIO=1 TF_DSV41_ENGRAM_POLL=1` + `shardIndexAll()` (`engram_host.zig:152`) directly attacks prefill/decode Engram jitter.

---

### 4. Top 2 Cheapest Decisive Next Tests (On Live `0127` Sparks)

1. **Test 1 — Isolate `LIN2_CLUSTER=0` vs `1` + Check Raw `calib` Regression (`0` build, ~4 min)**
   - Run live `0127` with `LIN2_CLUSTER=0` vs `LIN2_CLUSTER=1` (keep everything else in `.int0127/.env` identical), saving both `calib-*.json` files and running `tools/bench.py --suite decode,multi --streams 1,4 --reps 3` (fixed `--salt`!) plus `bench_ds41.py` × 2 warmed runs.
   - **Check:** Recompute `RAW R=24/32/48/64 = verify[b-1] + slot*(ceil(b/16)-1)` and inspect `verify[15]` (`R=16`) and `S2 R=11..12`.
   - **Go/No-Go Gate:** Disable `LIN2_CLUSTER` for `M=1..16` (patch `exl3_block_dense.zig:423`) if `LIN2_CLUSTER=0` cuts `R=16` by **`>= 0.8 ms`** OR improves `multi.4.aggregate_tok_s` / `C4` median by **`>= +1.5%`** without regressing raw `R=24/32` by `> 0.3 ms`.

2. **Test 2 — `PF_OVERLAP=2` + `GRAPHS_MAX=48` + `128K` Prefill/Needle + `C6` Blind-Spot Baseline (`0` build, ~10 min)**
   - On the winning `LIN2_CLUSTER` setting, run `tools/bench.py --prefill-sizes 8k,64k,128k --needle-sizes 64k,128k --streams 1,4,6 --reps 3 --salt 42 --thinking` (plus `TF_DSV41_PHASES=1` on a separate short trace) comparing baseline vs `PF_OVERLAP=2` (then `+ PF_WS_SHARE=1`, `+ GRAPHS_MAX=48`), and capture post-bench free RAM on both ranks.
   - **Go/No-Go Gate:** Promote each flag iff `prefill.64k`/`128k` improves **`>= +3%`** (or `multi.4`/`multi.6` improves **`>= +1.5%`**), `needle.128k` is **100% PASS**, `0` eager windows / `0` errors, and Rank 1 free RAM stays **`>= 4.0 GiB`** (keeping comfortable margin above `GRAPH_FLOOR_GIB=3.5` and `MEMGUARD_GIB=2.0`).

---

### Files Inspected
- `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md`
- `docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md`
- `docs/research/profiles/calib-0127-50fbe62fd21c559a.json`
- `docs/research/profiles/calib-0126-exp2-a74c9da701dde3c1.json`
- `docs/research/profiles/calib-stock-38b747bc5bd654fd.json`
- `docs/research/profiles/2026-12-20_phases_exp1.json`
- `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`
- `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`
- `scripts/config.sh`, `scripts/local.sh.c1-example`, `tools/bench.py`
- `/tmp/tf1214-src/zig/src/cuda/exl3_block_lin2.zig`, `exl3_block_dense.zig`, `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/lin2.cu`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{draft/calib_measure.zig,engram_rows.zig,engram_rows_linux.zig,engram_io.zig,engram_gate.zig,engram_host.zig,forward_engram.zig,forward_prefill.zig,serve_knobs_apply.zig,l2pf.zig}`
- `/tmp/tf1214-src/zig/src/platform/environment_deepseek.zig`, `/tmp/tf1214-src/zig/src/fabric/tp/{roce_guard.zig,mailbox_ce.cuh}`

### Confidence
**0.92** — High confidence on the `calib_measure.zig` `per_slot` subtraction math, `LIN2_CLUSTER=1` running on `M=1..16`, `engram.wait` conflating prefill `fillEngramRows` with decode `armEngram`, and all cited dormant knobs. Residual uncertainty (`0.08`) is purely runtime noise on single-run `bench_ds41.py` / `calib` medians and exact Rank-1 peak RAM under `PF_4K=1` / `GRAPHS_MAX=48` / `128K` context (not live-measured here).

### One Next Step for the Parent
Execute **Test 1 (`LIN2_CLUSTER=0` vs `1` A/B with raw `verify[b-1] + slot*(ceil(b/16)-1)` reporting and fixed `--salt` multi-rep `tools/bench.py`)** before committing to `0128` kernel surgery — it takes ~4 minutes with zero rebuilds and immediately confirms whether `LIN2_CLUSTER=1` is actually hurting `M=1..16` and `R=16..23`.