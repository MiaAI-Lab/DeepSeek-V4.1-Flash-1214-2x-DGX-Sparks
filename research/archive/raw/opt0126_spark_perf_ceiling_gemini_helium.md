> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0126_spark_perf_ceiling | Date: 2026-12-20 -->

### Roofline Baseline: Observed vs. Physical GB10 (`sm_121`, 273 GB/s) Ceiling

From `fixtures/config.json:15-16,33,37-47,65-71,119-168` (TP=2: `D=5120`, `I_local=1152`, `L=40`, `384` routed + `1` shared expert, `topk=6`, `V_local=64640` at 6 bpw, `mul1` 2.92 bpw), per-Spark active weights reconcile to `99.1 GiB` (`2026-12-20_profile_0125_rank0.log:53`) within 0.2%:
- **Per expert (w1/w3/w2 + suh/svh):** `6.496 MB`.
- **Per-round fixed (non-MoE) bytes:** `40 × 24.78 MB` dense EXL3 + `40 × 5.90 MB` BF16 (mHC `fn16` + router `gate`) + `248.2 MB` 6-bpw `lm_head` + `157.3 MB` sharded FP8 `engram.wkv` (2 layers, `K=6144`, `N_local=12800`) = **`1.633 GB`** (`1.648 GB` when `8 × ix_wq_b` is not skipped).
- **RoCEv2 payloads (per rank):** 80 layer all-reduces = `0.82 MB × R`; worst-case `kx_dense` (`KV_SPLIT=1`, 8 indexer layers × `K=512 × 584 B`, `block_attn.zig:101-118`) = `2.39 MB × R`.

| `R` | `0126` obs (ms) | `0125` obs (ms) | Stock obs (ms) | Max GB @ 273 GB/s | Est. GB (pruned/shared) | Eff. GB/s (uniform `k=4.5`) | Physical gap vs 273 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **22.14** | 21.69 | 22.52 | 6.04 | 2.67–3.44 | 138.3 (50.7%) | **9.5–12.4 ms fixed overhead** |
| **3** | **29.48** | 29.43 | 31.43 | 8.05 | 4.88–6.33 | 181.8 (66.6%) | **6.3–10.5 ms** |
| **12** | **53.60** | 53.64 | 56.33 | 14.63 | ~11.0 | *implied* 42–49 exp/L | ~2.6 ms/row slope |
| **16** | **63.83** | 62.72 | 65.37 | 17.43 | ~13.6 | *implied* 52–60 exp/L | ~2.56 ms/row slope |
| **64** | **190.69** | 192.18 | 188.24 | 52.06 | ~47.4 | *implied* 169–193 exp/L | **+2.46 ms vs stock** |

*DSpark `W=3, S=1` (`draft_by_w[3][0]`):* `3.342 ms` (`0126`) vs `~1.45 ms` ideal @ 273 GB/s (~397 MB at 4 bpw `mtp_bits`, `config.json:33`, 3 layers) = **43% bandwidth utilization / ~1.9 ms non-bandwidth overhead**.

**Headline takeaway:** Decode at `R=1..3` (and `rows=3,4` = **56.8%** of live rounds, `rank0.log:154`) spends **~9–11 ms** per round *not* streaming weights at 273 GB/s — while `R=12..64` runs at a flat **`2.64 ms/row`** slope already approaching ~240–270 GB/s *after* accounting for intra-window expert sharing (`calib_gpu.zig:89-99`). Every remaining win is in **cutting the fixed per-round latency floor (`R=1..4`, DSpark), fixing the `R=12 -> 13` bucket/cliff, reducing `KV_SPLIT`/MoE/mHC dead paths, and capturing unmeasured kernel/OS bottlenecks.**

---

### 1. Five Net-New / Expanded Performance Opportunities & Missing Reviews

1. **Add intermediate `rowtab.zig` buckets `14` (and consider `13`/`15`) + stop synthetic `0.15 ms` clamping — eliminating the `R=12 -> 13` cliff (`+11.2..+13.4 ms` in `V[S, R]`).**
   - `rowtab.zig:5` jumps straight from `12` to `16`. Any 13-row batch pads 3 dummy rows up to bucket `16`, and `block_wide.zig:167-168` flips `routerCfg` from `(12,2,0)` to `(16,2,0)`.
   - Consequently, `calib-0126-6d3c95f306f274dc.json` shows `verify_multi[2]` jumping **`63.203 -> 74.380 ms (+11.18 ms)`** at `R=12->13` and `verify_multi[3]` jumping **`64.031 -> 77.387 ms (+13.36 ms)`**, forcing the live row histogram to pile up at `rows=12` (`21` rounds vs `0` at `11` and `8` at `13+`, `rank0.log:154`).
   - Adding bucket `14` (1 extra CUDA graph, ~12 MiB Rank 1 headroom vs `5.7 GiB` free, `opt0126:85`) cuts the 13/14-row padding waste by 50–75% (**~4–6 ms** saved on 13–14-row rounds) and lets `C=4` accept 4th drafts cleanly (**~+2–4% `C=4` tok/s**).

2. **Lower `MHC_PROJ_MIN_ROWS` from `6` to `1..3` (currently dead on 82.4% of live decode rounds).**
   - `scripts/config.sh:612` defaults `TF_DSV41_MHC_PROJ_MIN_ROWS=6` (`rank0.log:57` confirms `min_rows=6` active in production).
   - Per `rank0.log:154`, `rows[1..12]=[18,42,90,52,4,4,0,9,1,1,0,21] 13+=8`: **202/250 rounds (80.8%) have `R<=4`** and **206/250 (82.4%) have `R<=5`**. The `0059` fused `ALL4 MIX=false` boundary + deferred `proj_coef` path (`block_moe.zig:64-101`) never fires for single-stream decode or typical `C=1..2` rounds.
   - Sweeping `MHC_PROJ_MIN_ROWS=1..4` (and testing `COEF_LATE=1`, `scripts/config.sh:196`, currently `0`) cuts `fn16` reads out of the critical-path main stream on `40×2=80` sites per round (**~0.5–1.5 ms/round**, **+2–5% `C=1` decode** if `proj_coef` hides behind attention/MoE).

3. **Benchmark & enable the unexploited prefill/decode kernel flags (`PF_MOE_FP8=1` + `PF_MOE_BF16_Y=1` + `PF_ROUTER_TC=1` + `PF_4K=1` + `PF_WS_KEEP=1` + `LIN2_CLUSTER=1`).**
   - `scripts/config.sh:166-170,181,198` ships `PF_DENSE_FP8=1`, but **leaves `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0`, `PF_WS_KEEP=0`, `PF_4K=0`, and `LIN2_CLUSTER=0`**.
   - Note the hidden coupling at `serve_knobs_apply.zig:87-93`: `PF_MOE_BF16_Y=1` (halving routed down output DRAM traffic in `x3gm` + `combine_add_bf16`, `block_prefill_moe.zig:110-112`) silently falls back to FP32 unless `PF_MOE_FP8=1` is also set.
   - On GB10 LPDDR5X, prefill (`2,939 tok/s` at 64K, `opt0126:77`) is DRAM/TC-bound; halving routed-down output bytes + Tensor Core router + 4K chunks targets **+10–25% prefill throughput** (saving **2–4 s** on 64K needle TTFT) with zero decode RAM cost if `PF_WS_KEEP=0`.

4. **A/B `KV_SPLIT=0` vs `KV_SPLIT=1` (and `ROCE_CHUNKED_KB`) for decode latency and RoCE contention.**
   - `.env:38,50` enables `KV_SPLIT=1` to save `~1.3 GiB/rank` at `POOL_TOKENS=1572864`, even though `opt0126:85` shows **7.0 GiB (Rank 0) / 5.7 GiB (Rank 1)** available post-bench.
   - Every compressed indexer layer with `KV_SPLIT=1` runs `kx_dense` (`block_attn.zig:107-118`, `kvsplit.cu:67-147`) + an extra all-gather of up to `2.39 MB × R` over RoCEv2 (`roce_guard.zig:10` caps posts at `1 MiB`, and `ROCE_CHUNKED_KB=0` at `scripts/config.sh:534` pushes anything `>1 MiB` — i.e., **`R>=4`** for unpruned `512×584 B` — off fast RoCE onto NCCL!).
   - With `5.7 GiB` free on Rank 1, dropping `KV_SPLIT=0` (or reducing `POOL_TOKENS` to `1M` + `KV_SPLIT=0`) completely removes `8` `pack_kernel` launches and up to `8` RoCE/NCCL gathers per round (**~0.8–2.5 ms/round** at long context and `R>=4`).

5. **Audit GB10 hardware/OS/runtime subsystems that are completely absent from the repo.**
   - Repo-wide grep for `nvidia-smi|lgc|cpupower|smp_affinity|governor|taskset|numactl|hugepage` found **zero runtime clock/power/affinity enforcement** (only a manual note `nvidia-smi -lgc 0,2200` in `README.md:66`).
   - Specifically unaudited on both Sparks: (a) **live GPU/CPU clock stability & thermal throttling** across 2-hour sessions; (b) **Grace CPU P-core vs E-core placement** for `ROCE_CPU=15` (`.env:31`) and `plan link` pinned to CPU `19` (`rank0.log:100`) — on Grace-class heterogeneous ARM layouts, pinning the busy-spin `tf-rdma-proxy` (`roce.zig:33,367-404`, `idle_spins=20M`) onto the same cluster as NIC IRQs or an E-core inflates RoCE tail latency; (c) **ConnectX-7 IRQ affinity** (`rocep1s0f0` / `roceP2p1s0f0`), RoCE `ROCE_BLOCKS` (`scripts/config.sh:619`, default `16` CTAs on a 48-SM GPU!), and `TF_DSV41_ENGRAM_REAP_BATCH` / `io_uring` submission depth (`engram_rows_linux.zig:78,93-102`, `25 ms` keepalive + `bulk_limit=16384`, line `223`).

---

### 2. Where I Disagree With Current Findings / Profile Interpretations

1. **The `0126` vs `0125` calibration delta (`R=1 +0.45 ms`, `R=16 +1.11 ms`, `draft +0.13 ms`) is NOT cleanly explained by `fence.acq_rel.gpu` or `stage_piece`.**
   - Look at the *sign-alternating* deltas between `calib-0125` (`23:00:50`) and `calib-0126` (`01:01:50`, 2 hours later): `R=1: +0.45`, `R=6: -0.41`, `R=12: -0.03`, `R=13: -1.19`, `R=16: +1.11`, `R=24: -2.12`, `R=32: +0.03`, `R=48: +1.48`, `R=64: -1.49`.
   - A deterministic `fence.acq_rel.gpu` penalty (`opt0122_0126_combined.diff:1412,1425,1454`, `dense3.cu:376,381`) cannot *speed up* `R=13` by `1.19 ms`, `R=24` by `2.12 ms`, and `R=64` by `1.49 ms`! That ±1–2 ms oscillation across `5` reps is classic **unpinned GB10 clock/power drift or unified LPDDR5X host background noise** during the 22.4 s boot calibration (`calib_gpu.zig:61,520`). Until GPU/CPU clocks are locked and verified with `nvidia-smi -q -d CLOCK,PERFORMANCE,POWER`, single-boot `calib` regressions `<1.5 ms` cannot be attributed to kernel diffs.
   - Also note a minor reporting discrepancy in the prompt baseline: `calib-stock-38b747bc5bd654fd.json` records `slot: 4.965 ms` (not `4.66 ms`), so `0126`'s `slot: 5.332 ms` is `+0.367 ms (+7.4%)`, not `+0.67 ms`.

2. **The `R=12 -> 13` `+11.2..+13.4 ms` jump in `verify_multi` is partially a calibration *artifact*, not purely hardware.**
   - `calib_gpu.zig:466-475` does **not** measure `R=13, 14, 15` (`v_spec` lines `289-294` omits them entirely). Instead it computes `y1 - 0.15 * (15 - k)` between `R=12` (bucket `12`) and `R=16` (bucket `16`), injecting an artificial vertical wall right after `R=12`.
   - Worse, `calib_gpu.zig:130` measures `kept_rank0` (`verify[]`) with `sampling = null` (greedy, single slot), while `calib_gpu.zig:348` measures `verify_multi` with `T=1.0, top_p=1.0` across **disjoint prompt slices** (`slotSlice`, line `47`). That is why `verify_multi[3][11]` (`64.03 ms`) is `+10.4 ms` slower than `kept_rank0[11]` (`53.60 ms`) — conflating *multi-slot expert diversity* with *full-vocab sampling* overhead! The `depth.zig` planner prices `S=4` greedy/sampled streams using mismatched tables (`costs.zig:85-90`).

3. **`R=64` (`+2.46 ms` vs stock in `0126`, `+3.94 ms` in `0125`) is NOT an `x3ld_epi` regression — it hits the `block_wide.zig` Triton fallback cliff.**
   - `block_moe.zig:29` sends `R > 16` to `block_wide.zig`, and `block_wide.zig:44,77` disables **both** `spare` (`xout`) **and** `split=4` for `R > 32`, running unsplit Triton `_site` + `_finish_k` (`MHC_PFDEC=0`, `scripts/config.sh:195`) across `64` rows. That 4× parallelism drop at `R>32` explains the `R=48/64` flattening (`0126` vs stock: `R=32` is `-7.28 ms` *faster*, `R=48` is `-0.31 ms`, `R=64` flips to `+2.46 ms` *slower*).

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Co-designed `block_wide.zig` `mhc_pf` + persistent L2-pinned MoE-shared/router bank on GB10 unified LPDDR5X (`R=1..64`).**
   - On GB10's unified LPDDR5X, the `40` layers' **shared experts** (`40 × 6.50 MB = 260 MB`), `gate` (`157 MB`), and `fn16` (`79 MB`) total **`~496 MB`** — far larger than L2, so every round re-reads them from LPDDR5X. Meanwhile `l2pace.cu:30-63` burns **2 of 48 SMs (4.2% of the GPU)** spinning on `%globaltimer` / `__nanosleep` to pace `cp.async.bulk.prefetch.L2` at `150 GB/s` — **less than 55% of GB10's 273 GB/s peak!**
   - Wildcard test: when `KV_SPLIT=0` (or during `R=1..4` non-exchange phases), raising `L2PF_PACE_GBPS` from `150` toward `220–250` (and testing `L2PF_O_NO_IX=1`, `L2PF_F_MB`, or disabling `l2pace` on `R<=2` where `cp.async` competes directly with `dense3`) lets the hardware pull weights near full LPDDR5X bandwidth without wasting 2 SMs pacing against nonexistent RoCE traffic.

2. **Grace-Coherent Zero-Copy RoCEv2 Ring Tuning + `ROCE_BLOCKS` Shrinking on 48-SM GB10.**
   - `scripts/config.sh:503-509,619` leaves `ROCE_BLOCKS=16` on a **48-SM** GPU: every single one of the `80+` tiny `10 KB` (`R=1`) / `30 KB` (`R=3`) layer all-reduces launches **16 CTAs × 512 threads = 1/3 of the entire GPU** (`roce.zig:18`) just to stage 10–30 KB into host-pinned unified memory (`cuMemHostRegister`, `roce.zig:251`) and ring one doorbell!
   - On GB10, CPU and GPU share coherent LPDDR5X (C2C). For `<=64 KB` collectives (`R<=6`), launching `ROCE_BLOCKS=1` or `2` (or `4` at `R=16`) frees **12–15 SMs** for concurrent `mhc_proj_defer` / `branches` side-stream work (`rank0.log:55-57`), avoids wave scheduling bubbles inside CUDA graphs, and eliminates cross-CTA doorbell contention across `80` barriers/round (**potentially 1–3 ms/round** — and directly explains part of the `9.5 ms` `R=1` fixed gap!).

---

### 4. Top 2 Cheapest Decisive Profiling / Falsification Tests

1. **Test 1 — `PHASES` + `WIN_PROF` + Locked-Clock Telemetry Sweep (~5 min, zero rebuild, uses `0126`'s fixed flush).**
   - On both Sparks: record `nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE` + `numactl --hardware` + `lscpu -e` + `/proc/interrupts` for CX7 IRQs; lock clocks (`nvidia-smi -lgc 2200,2200` if thermals allow, or matched `0,2200`). Run one `bench_ds41.py` + `bench.py` pass with `TF_DSV41_PHASES=1 TF_DSV41_PHASES_OUT=/tmp/phases.json TF_DSV41_WIN_PROF=1` (`scripts/config.sh:545-547`).
   - Also run 3 single-env A/Bs on the same locked clock: (a) `MHC_PROJ_MIN_ROWS=1`, (b) `ROCE_BLOCKS=2` (and `4`), (c) `L2PF_PACE_GBPS=220` (and `0` off-pacing comparison).
   - **Go/No-Go Gate:**
     - If `PHASES` shows `dense3` + `x3ld_epi` + `mhc` < 65% of the `22.14 ms` `R=1` round, focus on the top remaining phase (`roce`, `sampling`, `engram`, or `attn`).
     - If any env toggle drops `R=1` or `R=3` median **>= 0.5 ms** (or raises `C1`/`C4` `agg_dec` **>= +2.0%**) across 3 locked-clock runs without regressing `C=4` >0.5%, promote to `.env`/`config.sh`.
     - If locking clocks collapses the `0125` vs `0126` ±1–2 ms `calib` swing to `< 0.3 ms`, thermal/clock drift is confirmed as the root cause.

2. **Test 2 — `nsys` 2-Round Timeline + `ncu` Kernel Stall Profile on `R=3`, `R=16`, and Prefill `2048` (~10 min, zero code change).**
   - Capture one `nsys profile --trace=cuda,osrt --cuda-graph-trace=node` over a single `C=1` (`R=3`) and `C=4` (`R=12` vs `R=16`) decode burst plus a `8K` prefill, followed by `ncu --set full` on the top 4 kernels (`x3ld_epi`, `dense3`, `mhc_cuda`, `tp_roce`) and `x3gm` (prefill).
   - Simultaneously capture an A/B of `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` on `prefill.8000/64000` and `KV_SPLIT=0` (`POOL_TOKENS=1048576`) on long-context decode.
   - **Go/No-Go Gate:**
     - **Launch/Sync Bubble:** If inter-kernel gaps + `tp_roce` waits exceed **3.5 ms/round** at `R=1..3` (out of the ~9.5 ms fixed gap), prioritize `ROCE_BLOCKS=1..2`, `KV_SPLIT=0`, and graph-fusion of adjacent tiny kernels.
     - **Memory Stall vs Compute:** If `ncu` reports `dram__throughput.avg.pct_of_peak_sustained_elapsed < 65%` on `x3ld_epi`/`dense3` with high `smsp__stall_barrier` or `smsp__stall_long_scoreboard`, tune `gu_pd`/`dn_pd`, `l2pace`, and fence placement; if `> 80%` DRAM, pivot effort strictly to **byte reduction** (`EXPERT_TOPP` / `DS_EXPERT_TOPP` / `PF_MOE_BF16_Y`).
     - **Prefill:** Promote `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` iff `prefill.64000` improves **>= +8%** with `needle.64000` 2/2 and Rank 1 `MemAvailable >= 4.0 GiB`.

---

### Files Inspected
- `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`
- `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`
- `docs/research/2026-12-20_0125_profile_reviews_and_caching_summary.md`
- `docs/research/reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md`
- `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`
- `docs/research/profiles/calib-stock-38b747bc5bd654fd.json`, `calib-0125-f008a0bdd41364b3.json`, `calib-0126-6d3c95f306f274dc.json`
- `docs/research/profiles/2026-12-20_profile_0125_rank0.log`, `2026-12-20_profile_0125_rank1.log`, `2026-12-20_0126_metrics.txt`, `2026-12-20_profile_0125_workload.txt`
- `docs/research/opt0122_0126_combined.diff`, `.env`, `scripts/config.sh`, `README.md`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{calib_gpu,rowtab,block,block_moe,block_wide,block_attn,block_index,block_prefetch,block_prefill_emit,block_prefill_moe,serve_knobs,serve_knobs_apply,cuda_kv,batch_graph,engram_rows_linux,kv/split,kv/split_roce_test,draft/depth,draft/costs,draft/calib_env,draft/calib_measure}.zig`, `fixtures/config.json`
- `/tmp/tf1214-src/zig/src/fabric/tp/{roce,roce_guard,roce_verbs}.zig`
- `/tmp/tf1214-src/zig/kernels/cuda/{deepseek_v41/{kvsplit,l2pace,mhc_cuda},exl3_block/{dense3,x3ld_epi}}.cu`

**Confidence:** `0.86` (all source paths, calibration tables, and roofline byte budgets directly verified; exact achieved GB/s and thermal/clock/IRQ state require live Spark `nsys`/`ncu`/`nvidia-smi` verification).

**Next step for parent:** Execute **Test 1** on the live Sparks (locked clocks + `PHASES`/`WIN_PROF` + `MHC_PROJ_MIN_ROWS=1`, `ROCE_BLOCKS=2`, `L2PF_PACE_GBPS=220` single-env A/Bs) to separate clock drift from fixed-overhead bottlenecks before writing any patch `0127`.