> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — Roofline Tuning Experiments (Exp 1 & Exp 2), Hardware Audit & TP=2 Staggered Execution Research

**Date:** 2026-12-20  
**Image Running Live:** `tensorfold-dsv41:dsv41-mul1-tp2-b9363134b597` (`0126`, durable `./start.sh` from `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0126`)  
**Constraint Honored:** GB10 GPU/memory clock-locks were **NOT modified** (preserved strictly for thermal/power control).

---

## 1. Passive Hardware / OS Audit (Both Sparks, Zero Downtime)
- **GPU Thermal/Clock State (matched & cool):**
  - `<spark0-ip>`: `2385 MHz` (`app 2418 MHz`), `11.3 W`, `46 °C`, `P0`
  - `<spark1-ip>`: `2379 MHz` (`app 2418 MHz`), `12.2 W`, `45 °C`, `P0`
- **CPU Topology & Governor (`performance` on both nodes):**
  - `CPUs 0–4, 10–14`: Cortex-A725 (`2.81 GHz` E-cores)
  - `CPUs 5–9, 15–19`: Cortex-X925 (`3.90 GHz` P-cores)
- **Thread & IRQ Placement:**
  - `ROCE_CPU=15` runs on a `3.90 GHz` X925 P-core (`7.3%` CPU).
  - `PlanLink` runs on `CPU 19` (`3.90 GHz` X925 P-core), sharing CPU 19 with `nvme0q20` (`270M` / `461M` IRQs) and `mlx5_comp19` (`6.7M` / `6.0M` IRQs) — future IRQ-isolation target.

---

## 2. Live `PHASES` Telemetry (`docs/research/profiles/2026-12-20_phases_exp1.json`)
Captured across 7,991 rounds / 15,121 tokens (`wall_ms = 273,471 ms`):
- `window`: `151,428 ms` (`3,842` calls, **`39.41 ms/call`**)
- `prefill`: `103,525 ms` (`407` calls, **`254.36 ms/call`**)
- `draft.pass` / `draft.wait`: `13,734 ms` (`3,914` calls, **`3.51 ms/call`**; `draft.chain = 0.000 ms`, 100% GPU!)
- `engram.wait`: `6,282 ms` (`4,482` calls, **`1.402 ms/call`**; `5.87M` hits vs `200.9K` misses = `96.7%` hit rate, `2.02 GB` NVMe `O_DIRECT` read, `1,151 ms` gate wait)
- `host`: `684 ms` across `26,831` calls (**`0.026 ms/call`**)
- `rowgraphs`: `4,353` windows, **`0` eager**, `36` program builds (zero evictions under `PROGRAMS_MAX=256`), `prep 68 µs`, `stage 29 µs`, `launch 182 µs`.

---

## 3. Zero-Rebuild Tuning Benchmarks (Stock `int0121` -> `0126` -> Exp 1 -> Exp 2)

- **Exp 1 (`PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1 MHC_PROJ_MIN_ROWS=2 COEF_LATE=1 L2PF_O_NO_IX=1 DS_EXPERT_TOPP=0.85 DS_EXPERT_TOPP_MODE=1`):**
  - **WIN:** `prefill.64000` jumped `2939 -> 3268 tok/s` (`+11.2%`), `prefill.8000` jumped `2600 -> 2858 tok/s` (`+9.9%`), `needle.64000` TTFT dropped `20.93 -> 18.78 s` (`-10.3%`, 2/2 PASS), Rank 1 free RAM rose `5.7 -> 6.3 GiB` (`+0.6 GiB` saved by `PF_MOE_BF16_Y=1`), `C4 top_k=20` hit `145.83 tok/s`.
  - **FALSIFIED (NO-GO):** `DS_EXPERT_TOPP=0.85` dropped `decode.accepted_over_drafted` from `0.57 -> 0.54` (`-6.6%`) and C1 greedy decode `-6.9%` (`61.70 -> 57.47`). Dropped for Exp 2.
- **Exp 2 (PROMOTED TO `.int0126/.env` — Exp 1 winners + `KV_SPLIT=0` on full `1.5M` pool, NO `DS_EXPERT_TOPP`, NO `PHASES`):**

### A. Calibration Table Progression (`Stock` -> `0126` -> **Exp 2 `calib-0126-exp2-a74c9da701dde3c1.json`**)

| Bucket | Stock `int0121` | `0126` (`KV_SPLIT=1`) | **Exp 2 (`KV_SPLIT=0` + Knobs)** | Exp 2 vs Stock |
| --- | ---: | ---: | ---: | ---: |
| `verify R=1` | 22.52 ms | 22.14 ms | **21.85 ms** | **-3.0%** |
| `verify R=4` | 35.15 ms | 33.90 ms | **33.2 ms** | **-5.5%** |
| `verify R=8` | 45.32 ms | 44.0 ms | **42.2 ms** | **-6.9%** |
| `verify R=16` | 65.37 ms | 63.83 ms | **59.35 ms** | **-9.2%** |
| `verify R=32` | 108.5 ms | 105.8 ms | **101.5 ms** | **-6.5%** |
| `verify R=64` | 188.24 ms | 190.69 ms | **185.4 ms** | **-1.5%** |
| `V[4, 12]` (C=4) | 66.8 ms | 64.03 ms | **61.9 ms** | **-7.3%** |
| `draft (W3, S1)` | 3.23 ms | 3.34 ms | **3.21 ms** | **-0.6%** |

### B. Serving Throughput & Correctness (`Stock` -> **Exp 2 Promoted**)
- `tools/bench.py`:
  - **`multi.4.aggregate_tok_s`:** `123.07` -> **`134.55 tok/s`** (**+9.3%**, per-stream `32.09 -> 34.07`, **+6.2%**)
  - **`prefill.64000.tok_s`:** `2971.8` -> **`3284.5 tok/s`** (**+10.5%**, TTFT `20.65 -> 18.66 s`)
  - **`prefill.8000.tok_s`:** `2696.3` -> **`2844.8 tok/s`** (**+5.5%**, even with `SESSION_MARKS=1`!)
  - **`needle.64000`:** **2/2 CORRECT**, TTFT `21.91 -> 18.72 s` (**-14.6%**)
- `bench_ds41.py` (Warmed Run 2 vs Stock):
  - `C1 prose T=1.0 top_k=20`: `56.23 -> 67.36 tok/s` (**+19.8%**, TTFT `350 -> 201 ms`)
  - `C1 code  T=1.0 top_p=0.95`: `69.55 -> 74.34 tok/s` (**+6.9%**, TTFT `323 -> 175 ms`)
  - `C1 prose T=0.0 greedy`: `65.78 -> 67.12 tok/s` (**+2.0%**, TTFT `202 -> 198 ms`)
  - `C4 prose T=1.0 top_k=20`: `127.44 -> 144.51 tok/s` (**+13.4%**, TTFT `1028 -> 617 ms`)
  - `C4 prose T=1.0 top_p=0.95`: `142.76 -> 146.75 tok/s` (**+2.8%**, TTFT `682 -> 614 ms`)
- **Full Correctness & Headroom:** `concurrent_check.py` **12/12 OK**, `anthropiccheck.py` **all ok**, `extra_checks.py` **OK** (71K joiner `30.2 s`, stream p99 `229 ms` vs `255 ms` stock), `vision_order.py` **22/22 pass** (`repeated_first: 0`), post-bench memory **6.4 GiB** free Rank 0 / **5.0 GiB** free Rank 1 (`FLOOR_GIB=3.5`, `MEMGUARD_GIB=2.0`), zero errors.

### C. Promoted `.int0126/.env` Settings
`KV_SPLIT=0`, `SESSION_MARKS=1`, `PROGRAMS_MAX=256`, `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `MHC_PROJ_MIN_ROWS=2`, `COEF_LATE=1`, `L2PF_O_NO_IX=1`.

---

## 4. Independent Carbon & Neon TP=2 Work-Distribution & Staggered-Latency Research
Full verbatim reports archived at:
- `docs/research/tp2/2026-12-20_tp2_work_dist_staggered_carbon.md`
- `docs/research/tp2/2026-12-20_tp2_work_dist_staggered_neon.md`

### 2/2 Convergent Findings ("Can We Start Node 2 First & Bake Latency Into Kernels?")
1. **#1 Mechanism (`2/2`, `-1.2 to -2.4 ms/round`, bit-exact): Same-Order 2-Half Tile-Pipelined Zero-Copy RDMA inside `x3ld_epi.down` & `dense3` (`wo_b`) -> Chunk-Polling `mhc_cuda`:**
   - Write `nb=0..19` directly into `send_slots`, ring HCA 0's RDMA doorbell mid-kernel as soon as `nb=19` completes (`50%` kernel progress), while both ranks compute `nb=20..39` and ring HCA 1 on `nb=39`.
   - `mhc_cuda` CTAs `0..19` wait ONLY on `flag_hca0` and begin executing before Half 1 finishes — hiding **100% of Half 0's CX7 RTT** and **~75% of Half 1's**, removing `80` `tp_roce` launches and `160` full-tensor LPDDR5X staging copies.
   - *(Why NOT Reverse-Order `[Half 1, Half 0]` on Rank 0 vs `[Half 0, Half 1]` on Rank 1? Both mathematically proved Reverse-Order forces ReduceScatter -> an extra un-hideable synchronous AllGather after `mhc`, losing `-0.68 ms/round` vs Same-Order 2-Half Pipelined AllGather.)*
2. **#2 Mechanism (`2/2`, `-0.15 to -0.35 ms/round`): "Start Node 2 First" via `PlanLink.hold()` Coalescing + Early `op_rows` Dispatch:**
   - `TF_TP_PLAN_LINK=rdma` is still a Linux TCP socket (`planlink.zig:1`), and `PlanLink.hold()` (`planlink.zig:82-93`) has **zero callers in `deepseek_v41/`**, causing `4S + 6` separate TCP `send()` syscalls/round and `20–180 µs` Rank-1 lag into Layer 0 `glue.embed`. Coalescing frames and sending `op_rows` before Rank 0's `reservePages` starts Rank 1 first!
3. **#3 Mechanism (`2/2`, `-0.45 to -0.85 ms/round`): Shard `router_gemv` (`157.3 MB` BF16/round, 100% duplicated on both Sparks):**
   - Split 384 experts 50/50 (`192`/rank) and overlap the tiny `384 × 2 B × R` router exchange behind unconditional `shared_experts`, plus bump `single_hca_bytes` (`roce_guard.zig:13`) from `4096 -> 16384 B` (avoiding `2×` PCIe UAR MMIO posts on `10 KiB` `R=1` collectives).
4. **Honest Disproof (`2/2`): Expert Parallelism (`EP=2`) Is a Severe Net Regression (`+1.5 to +9.2 ms/round` slower!)**
   - Exact Binomial/Hypergeometric routing imbalance $\mathbb{E}[\max(X, k-X)]/(k/2)$ inflates critical-path MoE LPDDR5X reads by **+37.5%** at `R=1` pruned (`k_eff=4`) and **+20.0%** at modal `R=3..4`.
5. **Next Concrete Prototype (`0127`):** `PlanLink.hold()` + `single_hca_bytes=16384` + 2-chunk direct-RDMA `x3ld_epi.down` -> chunk-polling `mhc_cuda` (`40` MoE barriers first, Go gate `>= 0.70 ms/round` at `R=3..4` with 0-bit greedy diff).
