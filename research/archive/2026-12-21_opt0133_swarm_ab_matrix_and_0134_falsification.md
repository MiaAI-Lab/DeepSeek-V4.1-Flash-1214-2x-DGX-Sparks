> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Post-`0133` Swarm Benchmark Matrix & `0134` Controlled Falsification (2× DGX Spark)

- **Date:** 2026-12-21
- **Hardware:** 2× NVIDIA DGX Spark (`<spark0-ip>` / `<spark1-ip>`, GB10 `sm_121`, 48 SMs, ~273 GB/s LPDDR5X, dual-rail 200 GbE CX7 RoCEv2, local NVMe Engram, `128 GiB`/Spark; GPU clock-lock strictly untouched).
- **Swarm source:** `docs/research/opt0133_post_0133_and_community_frontier_combined_hydrogen.md` (`8/9` active models).
- **Winning Live Configuration (promoted in `scripts/config.sh`, live in `.int0133`):** **`0133` (`R<=4` Decode PDL + 32-warp greedy draft chain + `ARENA=pack` + `EX_STACKS=1` + `STREAM_LAZY=1` + `ENGINE_MALLOC_TUNING=1` + `VISION_EMBED_CACHE_MIB=256`) + `TF_DSV41_DENSE_PDL=0`** (`GRAPHS_MAX=96`, `ENGRAM_CACHE=1468006`, `ROUND_GRAPH=1`, `NCCL_PASSTHROUGH=1` 4ch).

---

## 1. Complete Controlled Live Benchmark Matrix (`salt=p0base0127`, 6-rep `multi.6`)
| Arm / Build | `draft W3` / `W3[3]` / `W5` (ms) | `verify R=1/2/6/8/16/32/48/64` (ms) | `decode` C=1 (acc) | `multi.4` (3-rep med / pk) | `multi.6` (**6-rep med** / pk) | Cold `prefill 8K / 64K` | Idle → Post RAM (R0 / R1) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`0132` Baseline** | `3.18 / 4.83 / 3.55` | `21.9/27.2/38.4/42.6/59.7/101.7/141.8/184.0` | `63.93` *(0.59)* | `137.06` *(142.2)* | `154.37` *(3-rep, 154.4)* | `2,893 / 3,306` | `~7.5/6.5 → 7.2/6.2 GiB` | Prior live |
| **`Arm 0` (`0133` fresh calib, `DENSE_PDL=1`)** | `3.17 / 4.83 / 3.58` | `21.9/26.8/38.1/42.7/59.9/101.7/145.1/184.9` | `58.18` *(0.52)* | `132.24` *(136.4)* | `148.24` *(156.7)* | `2,859 / 3,307` | `8.7/7.2 → 8.3/6.7 GiB` | Clean `0133` baseline (`R=16` `-0.48 ms` vs stale Simple calib!) |
| **`Arm 1` (`0133` + `DENSE_PDL=0`) — WINNER** | `3.27 / 4.83 / 3.56` | `22.1/27.0/38.8/42.7/60.2/100.7/142.3/183.3` | `58.13` *(0.52, 60.9 pk)* | **`139.20` (`141.7`)** | **`151.97` (`157.7` pk!! 5/6 >=150.2)** | **`2,872 / 3,306`** | **`8.7/7.3 → 8.2/6.7 GiB`** | **PROMOTED: `+6.96` `multi.4`, `+3.73` `multi.6`, `-2.8 ms` `R=48`, `+12` `8K`, `3,306` `64K`, `+1.0/+0.5 GiB` post RAM!** |
| **`Arm 2` (`GM256 + ENG2936K + LAZY0`)** | `3.17 / 4.83 / 3.58` | *(cached Arm 0)* | `60.30` *(0.58, 64.8 pk)* | `135.54` *(138.8)* | `144.12` *(147.2)* | `2,862 / 3,304` | `8.4/7.3 → 7.6/6.5 GiB` | **FALSIFIED:** `-4.1` `multi.6`, `0` gain on `8K`, `-0.7 GiB` R0 RAM |
| **`0134` v1 (`DENSE_PDL m<=8` + branched PDL + `R=18` + `verifyMsFor` + BlueFlame)** | `3.26 / 5.32 / 3.55` | `21.9/27.2/38.1/42.0/59.8/101.1/142.3/182.7` (**`R=18=72.06`**) | **`63.20`** *(0.57, 63.9 pk)* | **`140.92` (`144.2`)** | `140.62` *(110.0 cold R18)* | **`2,878 / 3,294`** | `8.4/7.3 → 7.4/5.7 GiB` | **MIXED:** Great C=1/C=4 & `R=16=59.77`, but `R=18` (`72.06 ms`) + branched PDL (`W3[3] +0.49 ms`) hurt `multi.6` |
| **`0134` v2 (`DENSE_PDL m<=8` + branched PDL, no BlueFlame/R=18)** | `3.19 / 5.31 / 3.59` | `22.1/26.8/38.1/42.0/60.2/100.9/141.9/182.4` | `59.72` *(0.54, 61.6 pk)* | `135.46` *(147.8)* | `145.42` *(150.0)* | `2,869 / 3,294` | `8.8/7.3 → 8.0/5.9 GiB` | **FALSIFIED:** Runtime `if (R<=4/8)` around `pdl_launch_dependents()` still regressed `W3[3]` (`5.31` vs `4.83 ms`) & `multi.6` (`145.4` vs `152.0`) |

---

## 2. Exact Findings Adjudicated (What Won vs. What Got Falsified)
1. **WINNER — Purging stale `NCCL_PROTO=Simple` `calib` (`8/8` swarm consensus):** Fresh calibration immediately dropped `R=16` from `60.39 -> 59.91 ms` (`-0.48 ms`) and restored `prefill.64000` to `3,306.7 tok/s`.
2. **WINNER — `TF_DSV41_DENSE_PDL=0` on `0133` (`Camp A` confirmed, promoted in `scripts/config.sh`):** Eliminated ungated `block.zig:556` `DENSE_PDL` contention across `M > 8`, lifting **`multi.4` by `+6.96 tok/s` (`132.24 -> 139.20`)**, **`multi.6` 6-rep median by `+3.73 tok/s` (`148.24 -> 151.97`, ALL-TIME PEAK `157.7 tok/s`, 5/6 reps `>= 150.2`)**, cutting **`R=48` by `-2.8 ms` (`145.1 -> 142.3 ms`)**, lifting `prefill.8000` `+12.3 tok/s`, and keeping **`8.7 / 7.3 GiB` idle → `8.2 / 6.7 GiB` post-bench free RAM**.
3. **FALSIFIED — `GRAPHS_MAX=256` + `ENGRAM_CACHE=2936012` + `TF_DSV41_STREAM_LAZY=0` (`Arm 2`):** Zero gain on `prefill.8000` (`2,861.6` vs `2,859.3`), regressed `multi.6` (`148.24 -> 144.12`), and cost `-0.7 GiB` R0 RAM. Keep `GRAPHS_MAX=96`, `ENGRAM_CACHE=1468006`, `TF_DSV41_STREAM_LAZY=1`.
4. **FALSIFIED — Adding `R=18` bucket + unblocking greedy `verifyMsFor` `r>=17` before `MT=2` kernel reuse (`0134` v1):** Direct hardware calibration measured **`R=18 = 72.06 ms`** (`+12.29 ms` jump over `R=16 = 59.77 ms` due to `x3ld_epi` `MT=1 -> MT=2` weight re-read!). Unblocking greedy `r>=17` pushed `C=6` across that real hardware cliff and dropped `multi.6` to `140.62` (confirming Astra/Sol/Terra's exact warning: do NOT unblock `r>=17` until mid-M `MT=2`/`lin4` DRAM-once weight reuse is implemented!).
5. **FALSIFIED — Runtime `if (R<=4/8)` branches around `griddepcontrol.launch_dependents` (`0134` v2):** Splitting the basic block across the `"memory"` clobber inside `x3ld_epi.cu` / `mhc_cuda.cu` / `router_narrow.cuh` regressed 4-slot draft `W3[3]` from `4.83 -> 5.31 ms` (`+0.48 ms`) and `multi.6` from `151.97 -> 145.42`.
6. **FALSIFIED — CX7 Single-WQE BlueFlame split (`roce_verbs.zig:589`):** Added `+0.09 ms` to `draft W3` (`3.17 -> 3.26 ms`) on `10–80 KiB` non-inline stripes (`2×` MMIO doorbell flushes > `1` chained 2-WQE post).
7. **Highest-ROI Next Frontier (`0134` / `0135` — COMPLETED, see `2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head.md`):** Both structural items were implemented and benchmarked immediately after this matrix:
   - *(a) Drafter head:* Unweighted Rank-256 Int8 SVD (`0135 v1`) was **falsified** on `1214` (only `18.90%` Frobenius energy / `90.05%` residual L2 after 12 power iterations → acceptance `0.54 → 0.27`), and superseded by **`0135 v2` full-vocab Group-32 INT4 Tensor Core (`mma_bf16`) drafter head** (`TF_DSV41_DSPARK_INT4_HEAD=1`, `35 ms` chunked boot, `177.5 MiB/rank`, `draft W3 3.11 / W3[3] 4.69 / W5 3.40 ms`, exact acceptance parity `0.774` vs `0.776`) — **PROMOTED LIVE**.
   - *(b) Mid-M weight reuse:* `x3ld_epi2` 32-row MoE epilogue was **falsified** (register pressure), while **`0134` `lin2` `M=17..64` multi-tile** cut `verify R=48` by `-6.4..-7.7 ms` and `R=64` by `-12.5..-13.3 ms` — **PROMOTED LIVE** (superseding `0133 + DENSE_PDL=0` in commit `96b4311`).
