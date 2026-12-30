> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `opt0126_spark_perf_ceiling` Synthesis (8/8 Active Panelists)

*Panel: `carbon`, `hydrogen`, `neon`, `helium` (Google Gemini), `grok` (xAI Grok 4.7), `terra`, `sol`, `astra` (OpenAI GPT 6.1/6.2/6.3). Slot 6 (`bedrock.amazon-ergo-1.0`) was unavailable and not substituted; all counts are out of **8**.*

---

## 1. Major Cross-Model Agreements (`5–8/8`)

1. **Modal Decode (`R=1..4`, `80.8%` of Rounds) Is Overhead/Latency-Bound Below Peak LPDDR5X (`8/8`)**
   - `docs/research/profiles/2026-12-20_profile_0125_rank0.log:154` records `rows[1..12]=[18,42,90,52,4,4,0,9,1,1,0,21] 13+=8` (`202/250 = 80.8%` at `R<=4`, `142/250 = 56.8%` at `R=3..4`, `184/250 = 73.6%` at `R=2..4`).
   - At `273 GB/s` LPDDR5X, `0126` `R=1` (`22.140 ms`, `calib-0126-6d3c95f306f274dc.json:3`) has a capacity ceiling of `6.044 GB`. Five models (`carbon`, `hydrogen`, `neon`, `helium`, `grok`, `5/8`) estimate active per-Spark traffic at `3.1–3.9 GB` (`~11.8–14.3 ms` roofline, `51–65%` BW), leaving `~8–10 ms` in RoCE RTT/doorbells (`~80–92` collectives/round, `0.82 MB×R` core payload = only `16 µs×R` wire time at `50 GB/s`), launch/atomic tails, and SM underfill. By `R=16..64` (`63.828` / `190.694 ms`), decode approaches the physical `273 GB/s` bus ceiling. *(All `3/8` OpenAI models—`terra`, `sol`, `astra`—concur `R=1` is not bus-saturated and `R=1..4` dominates, while treating exact BW% as unmeasured pending `ncu` DRAM sector counters.)*

2. **GB10 Clocks Are Unlocked & OS/CPU/IRQ Telemetry Is Unaudited (`8/8`)**
   - `README.md:66` notes `-lgc 0,2200`, yet `start.sh`, `.env`, and `scripts/config.sh` enforce neither GPU/memory clock locking nor CPU `performance` governor (`scripts/fleet-doctor.py:128-144`).
   - `.env:31` pins `ROCE_CPU=15` (`roce.zig:369` busy-spins `20M` cycles) and `PlanLink` pins CPU `19` (`rank0.log:100`, `planlink.zig:232-250`), while CX7 MSI-X IRQs (`mlx5`), `EngramGate.loop` (`engram_gate.zig:128,338`), `io_uring`, and HTTP workers float unpinned across Grace's heterogeneous `10× A725 (2.8 GHz)` + `10× X925 (3.9 GHz)` cores (`CHANGELOG.md:660-661`).
   - Engram is **already** `O_DIRECT` + `io_uring` (`524,288` records/layer, `25 ms` keepalive, `rank0.log:102-106`, `engram_rows_linux.zig:73-105`), so generic page-cache advice does not apply; only `engram.wait`, queue residency, and miss rate matter.

3. **Zero Captured `PHASES` / `WIN_PROF` / `nsys` / `ncu` Telemetry Exists (`8/8`)**
   - `0126` fixed `PHASES` SIGTERM flushing (`scripts/config.sh:545-547`, `phases.zig:5-27,124`), but `docs/research/profiles/` contains no `PHASES`, `WIN_PROF`, `nsys`, or `ncu` capture. All kernel-level stall claims are residuals until measured under locked clocks.

4. **Untapped `sm_121` FP8/Tensor-Core Prefill Suite Is Compiled but Off (`8/8`)**
   - `scripts/config.sh:167-170,181` defaults `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0`, `PF_WS_KEEP=0`, `PF_4K=0` (`0126` 64K prefill sits at `2,939 tok/s`, `20.93 s` needle).
   - `x3gm_fp8.cu` (`QMMA.16832`), `PF_MOE_BF16_Y=1` (halving routed `s.ex.z` `y` traffic: up to `251.7 MB/layer × 40 = 10.07 GB` per 2,048-row segment, `block_prefill_moe.zig:104-112`), and cuBLASLt Tensor Core routing (`kernels.zig:146-178`) are already built. *(Direct check of `serve_knobs_apply.zig:87-93` confirms `helium`'s catch: `PF_MOE_BF16_Y=1` silently falls back to FP32 unless `PF_MOE_FP8=1` is also set.)*

5. **`L2PF` (`150 GB/s`, `43 MiB/layer`) Has Never Been Swept (`8/8`)**
   - `rank0.log:70` shows 136 tables (`1,808.8 MiB`, `O=16/F=11/X=16/H=16 MiB`) active `<=16` rows, paced at `150 GB/s` on 2 CTAs (`l2pace.cu:5-68`, `scripts/config.sh:144-156`), with `L2PF_O_NO_IX=""`. Every model prioritizes an isolated `L2PF` / `L2PF_PACE_GBPS` / `L2PF_O_NO_IX` sweep, though they clash on direction (§2).

6. **`KV_SPLIT=1` Trades `+1.07 GiB/rank` Against `5.7 GiB` Free Headroom for Extra Collectives (`7/8`)**
   - `.env:50` keeps `KV_SPLIT=1` (`1,060 B/tok = 1.55 GiB/rank` vs `1,790 B/tok = 2.62 GiB/rank` at `1.57M` pool, `kv/layout.zig:10-22,110-119`), despite `7.0 GiB` (Rank 0) / `5.7 GiB` (Rank 1) post-bench free RAM (`opt0126_adjudication:85`). `carbon`, `hydrogen`, `neon`, `helium`, `terra`, `sol`, `astra` (`7/8`) flag testing `KV_SPLIT=0` (at equal smaller pool `1.0M` first, then `1.57M` under `memguard`).

7. **The `R=12 -> 13` Cliff (`+13.36 ms` in `V[4,13]`) Is Partly a Calibration Interpolation Artifact (`6/8` Explicit; `8/8` Flag Bucket `12->16`)**
   - `calib-0126:14-15,169-170,187-191` jumps `+4.287 ms` single-slot (`53.604 -> 57.891 ms`), `+11.177 ms` at `S=3` (`63.203 -> 74.380 ms`), and `+13.356 ms` at `S=4` (`64.031 -> 77.387 ms`).
   - `neon`, `helium`, `grok`, `terra`, `sol`, `astra` (`6/8`) verify in `calib_gpu.zig:289-294,466-475` that `R=13..15` are **never measured** in `verify_multi`; they are backfilled as `y1 - 0.15 * (15 - k)` from `R=16` because `rowtab.zig:5` jumps from `12` to `16`. Five models (`carbon`, `hydrogen`, `neon`, `helium`, `grok`, `5/8`) also point to `dense3.cu:217,335` (`exl3_block_dense.zig:316-318`), where single-pass SMEM epilogue stops at `M=12`, dropping `M>=13` to a 2-pass `RH=8` loop.

8. **Activate `LIN2_CLUSTER=1` (`6/8`) + `stock slot = 4.965 ms` Correction (`5/8`)**
   - `carbon`, `hydrogen`, `neon`, `helium`, `grok`, `sol` (`6/8`) highlight `LIN2_CLUSTER=0` (`scripts/config.sh:198`, `exl3_block_lin2.zig:33-39`) leaving `lanesc_kernel` DSMEM cluster split-K unused for `R=17..32`. *(See §3 for `carbon`'s `lin2.cu` bug blocking immediate toggle!)*
   - `helium`, `grok`, `terra`, `sol`, `astra` (`5/8`) correct the baseline prompt's `slot` quote: `calib-stock:69` is **`4.965 ms`** (not `4.66 ms`), so `0126`'s `5.332 ms` is `+0.367 ms` vs stock and `-0.049 ms` vs `0125`'s `5.381 ms`.

---

## 2. Sharp Disagreements & Fault Lines

| Axis of Clash | Camp A (Models) | Camp B (Models) | Underlying Assumptions & `path:line` | Direct Source Adjudication |
|---|---|---|---|---|
| **`R=1` Roofline & "Missing Milliseconds"** | **Active-byte bottom-up:** `3.1–3.9 GB` active -> `11.8–14.3 ms` roofline (`51–65%` BW), **`8–10 ms` missing/avoidable** (`carbon`, `hydrogen`, `neon`, `helium`, `grok`, **`5/8`**) | **Capacity-bound rigor:** `6.044 GB` is only a max budget; `15.52 ms` is not measured "missing time"; without DRAM counters/route-reuse logs, BW% is unknown (`terra`, `sol`, `astra`, **`3/8`**) | Camp A sums `config.zig:56-102` + `dense-k2.txt` + `EXPERT_TOPP=0.85` (`k_eff≈4.5`); Camp B notes EXL3 bpw varies per tensor, top-p/route-reuse are unlogged, and `review_carbon.md:113-121` weight arithmetic (`7.4–9.2 ms`) didn't justify `20.5–22.5 ms` | **Both partly right:** Camp A's `~3.2–3.8 GB` weight floor is structurally sound (`config.zig`, `rank0.log:53`), proving `R=1` is not DRAM-saturated; Camp B rightly insists exact L2 hit rate & unique-expert counts need `ncu`/counter logs |
| **`0126` `R=1` (`+0.45 ms`) & `R=64` (`190.69 ms`) Regression Cause** | **Unlocked GB10 DVFS / boot noise:** Non-monotonic deltas (`R=1 +0.45`, `R=13 -1.19`, `R=24 -2.12`, `R=64 -1.49`, `verify_multi[0][2] -0.50`) + `bench.py` rose `59.74 -> 61.70` disprove fence causality (`carbon`, `hydrogen`, `helium`, `grok`, `terra`, `sol`, `astra`, **`7/8`**) | **Deterministic PTX fence L1D flush:** `~400` `fence.acq_rel.gpu` barriers/round (`~1.0–1.5 µs` each = `+0.40–0.60 ms`) directly explain `R=1 +0.451 ms` & 3-layer `draft +0.130 ms` (`neon`, **`1/8`**) | `0126` patch (`dense3.cu:373`, `x3ld_epi.cu:259,304`, `attn_split.cuh:630,972`, `mhc_cuda.cu:330,489`, `router_gemv.cu:276`) vs `calib_measure.zig:21` (`reps=5`, unlocked clocks) | **DVFS noise dominates swings, fence is real sub-ms floor:** `R=13/24/64` *improving* by `1.2–2.1 ms` proves unlocked clock/boot drift exceeds `1 ms`, so single-boot `calib` `<1.5 ms` deltas are confounded until `-lgc` is locked. All **`8/8`** agree **never remove correctness fences** |
| **`L2PF_PACE_GBPS=150` Direction** | **Raise (`220–400`):** `150 GB/s` throttles at 55% of `273 GB/s`, costing up to `~2 ms` if sites wait (`grok`, `helium`, `neon`, **`3/8`**) | **Disable (`L2PF=0`) / Lower / Trim `O/X` + `L2PF_O_NO_IX=1`:** `l2pace.cu:5` intentionally prevents RoCE starvation; `43 MiB/layer` (`1.72 GB/round`) thrashes L2 on `R=1..4` (`carbon`, `hydrogen`, `terra`, `sol`, `astra`, **`5/8`**) | `l2pace.cu:5-68`, `block_prefetch.zig:185-241`, `run.zig:273-284,307-315` | **Source (`run.zig:279-315`)**: `l2pf` runs on an async side stream (`r.l2pf`) joined only at graph end—so it does **not** directly serialize main-stream kernels, it competes for L2/LPDDR5X/C2C and 2 SMs. Both `L2PF=0` and `220` must be A/B'd under locked clocks |
| **`KV_SPLIT=1` Exchange Count & `1.5M` Headroom** | **8 `kx_dense` gathers/round; `KV_SPLIT=0` safe:** `5.7 GiB` free on Rank 1 easily covers `+1.07 GiB` (`carbon`, `hydrogen`, `neon`, `helium`, **`4/8`**) | **4 exchanges (`sol`, `grok`, `2/8`); tight RAM (`terra`, `sol`, `astra`, **`3/8`**):** `5.44 GiB` worst serving estimate (`rank1.log:64`) + `memguard` means test smaller pool first | `config.zig:75-76` (`kv_sources` = 4, `index_sources` = 8), `block_attn.zig:194,304,332` | **Source (`block_attn.zig:194,304,332`)**: `indexer = md == .full or md == .reindex` triggers `e.exchange` on **all 8 `index_sources` layers** (`{2,8,14,20,24,28,32,36}`), NOT 4 |
| **`R=12 -> 13` Cliff: Real Kernel vs Pricing Bug** | **Real kernel/bucket wall:** missing bucket `14` (`rowtab.zig:5`) + `dense3` `RH=8` 2-pass (`dense3.cu:217`) + `S=3,4` uneven remainder (`carbon`, `hydrogen`, `grok`, **`3/8`**) | **Synthetic `calib_gpu.zig` bug:** `R=13..15` unmeasured (`V[4,16] - 0.45`), `T=1.0` sampling overhead (`verify_multi`) vs greedy (`kept_rank0`) (`neon`, `helium`, `terra`, `sol`, `astra`, **`5/8`**) | `calib_gpu.zig:130,289-294,348,466-475`, `rowtab.zig:5,95-102` | **Both true:** `calib_gpu.zig:469-470` synthesizes `+13.36 ms` via `V[4,16]-0.45` even though `rowtab` duplicates row `12` (`0` new experts), *and* single-slot `R=12->13` still rises `+4.29 ms` because bucket `16` + `RH=8` 2-pass penalty is real |
| **`ROCE_BLOCKS=16` SM Contention** | **Consumes 1/3 of GB10's 48 SMs on every `10–30 KB` layer all-reduce** (`helium`, **`1/8`**) | **Launch shape only / test `8` or `4/8/16` if contention appears** (`carbon`, `hydrogen`, `grok`, `sol`, **`4/8`**) | `scripts/config.sh:619`, `roce.zig:438`, `mailbox_layout.zig:25-35` | **Source (`roce.zig:438`, `mailbox_layout.zig:31-35`)**: `blocks = min(blocksFor(n), max_grid)`. `blocksFor(10 KB) = 1`, `blocksFor(30 KB) = 2`, `blocksFor(64 KB) = 4`! **`ROCE_BLOCKS=16` does NOT launch 16 CTAs at `R=1..6`**; it only caps `>64 KB` gathers (`R>=7` or `kx_dense`) |
| **`R=64` (`+2.46 ms` vs Stock) & `slot` Artifact** | **Real `gu_pd=2` occupancy drop (`neon`), `LIN2` off `>32` rows (`carbon`), or `block_wide` Triton `split=4` off `>32` (`helium`)** | **Un-reconstructed baseline + clock noise:** `raw 64 = verify[63]+3*slot` = `203.13 -> 208.32 -> 206.69 ms`; `4+4` actually got `2.57–2.72 ms` *faster* (`neon`, `sol`, `astra`, **`3/8`**; `grok` adds `0126` recovered `1.49 ms` with no `DENSE_PDL` change) | `calib_measure.zig:397-402`, `exl3_block_lin2.zig:58-60`, `block_wide.zig:44,77`, `block_moe.zig:297-305` | **Source**: `calib_measure.zig:397-402` confirms `slot` (`49.38 ms` vs `51.95 ms` stock) and `raw 64` (`206.69 ms` vs `203.13 ms` stock) math; `LIN2` off `>32`, `block_wide` `split=4` off `>32`, and `gu_pd=2` (`161–165` regs) all compound above `R=32` |

---

## 3. Solo (`1/8`) & Rare (`2–3/8`) Unique Differences / Outliers

### Kernel, PTX, and SMEM/Occupancy Mechanisms
- **`lin2.cu:101,148-153,423` Missed by `0124`/`0126` PDL & Fence Fixes (`carbon`, `1/8`, source-verified):** `lanesc_kernel` (`lin2.cu:423`) and `linear2_kernel` (`:101`) still fire `pdl_trigger()` *before* `cl.sync()`/`store_or_rot`, and `lanes2_kernel` (`:148,153`) still uses `__threadfence()` instead of `0126`'s `fence_acq_gpu()`. **Must port `0126` fixes before enabling `LIN2_CLUSTER=1`**.
- **`denseGb10Enabled()` `K2==10` Dead Filter (`hydrogen`, `1/8`, source-verified):** `block.zig:498-516` sets `all_gb10 = false` if `k2 != 10 and !(mtp_gb10 and k2 == 8)`, disqualifying `K2 ∈ {4,6,8,12}` (`2.92 bpw`) dense groups and falling back to Hopper `blocks=192` (`exl3_block_dense.zig:20`) on 48-SM GB10 (`~0.4–0.8 ms/round`).
- **`x3ld_epi` 3-CTA SMEM & Register Cliff (`astra`, `1/8`):** `red[4][16][128]` + `132 B` = `32,900 B/CTA` -> `3 CTAs = 98,700 B` (vs `101,376 B` ceiling), and `149–165 regs/thread` × `128` × `3` = **`57,216–63,360` raw regs** (`x3ld.cu:23`, `x3ld_epi.cu:154-176,365-372`, `opt0124:18-20`). Explains why `gu_pd=2` (`161–165` regs) hits a 3→2 CTA residency wall at `R=64`—matching **`neon` (`1/8`)**'s row-adaptive `X3LD_EPI_GU_PD = (n <= 32 ? 2 : 1)` (`block_moe.zig:297-305`) and **`astra` (`1/8`)**'s small-member `X3LD` specialization for sparse `R=2..4` experts.
- **`st.global.release.gpu.L2::evict_last` Producer Release (`neon`, `1/8`):** Replaces `~400` L1D-invalidating `fence.acq_rel.gpu` producer barriers (`dense3.cu`, `x3ld_epi.cu`, `mhc_cuda.cu`, `router_gemv.cu`) with PTX `>=7.0` `st.global.release.gpu` (or SMEM-staged Warp-0 release + `atom.acq_rel.gpu`), preserving soundness without L1D flush (`~0.35–0.50 ms`).
- **`sm_121` `STAGES=2` Refit for 7 Refused `x3gm` Kernels (`neon`, `1/8`):** `rank0.log:33-39` refuses 7 `x3gm` kernels (`528 + 107,520..129,024 B > 101,376 B`) sized for Hopper/Blackwell `228 KiB` SMEM; `STAGES=2` (`~72–86 KiB`) restores native `M=3..10` grouped-MoE kernels.
- **`lin4` / `2×lanes2` (`R=33..64`) + `MHC_PFDEC=32` (`carbon` `lin4`+`MHC_PFDEC`, `neon` `lin4`, `helium` `MHC_PFDEC`, `2/8` each):** Prevents `3–4×` dense weight reloads (`+5.62 GB`) and `block_wide.zig:44,77` Triton `split=4` fallback above `R=32`.
- **`dense3` `RH=16` Single-Pass + Bucket `14` (`carbon`, `hydrogen`, `2/8` explicit `RH=16`; `grok` `1/8` 2-CTA cluster overlap on `+1` remainder):** `WK=4 → 32 KiB`, `WK=8 → 64 KiB <= 101,376 B` eliminates 2-pass `rlo=0,8` loop for `M=13..16`.
- **Cluster-Local `x3ld_epi` Split-K Handoff (`sol`, `1/8`):** Replace `x3ld_epi.cu:245-268` `evict_last` global `Z` round-trips & fences on `R=3/4` with DSMEM peer loads (`attn_split.cuh:120-127`, `LIN2_CLUSTER` precedent).
- **Occupancy-Aware `attn_split` SMEM Check (`terra`, `1/8`):** Verify via `ncu` whether `attn_split` SMEM exceeds `50,688 B` (`101,376 / 2`), blocking 2-CTA/SM residency.
- **592 B KV Row 16B Alignment (`neon` `2/8` pool-wide, `sol` `1/8` staging-slab-only):** `kv/layout.zig:12` `584 B` (`%16 == 8`) forces `2×cp8` (`attn_split.cuh:135`). `neon` pads pool-wide (`+20 MiB` at 1M); `sol` aligns **only the staging slab** (`attn_split.cuh:448,725`) to keep pool & wire at `584 B`.

### RoCEv2, Unified Memory, KV, and Prefill Outliers
- **Unified-Memory Zero-Copy RoCE Direct Buffers (`carbon`, `hydrogen`, `neon`, `3/8`) + `roce_gather_post` Fusion (`hydrogen`, `1/8`, source-verified):** Register `w.recv.{attn,moe}` / `L.{part,moe}` directly via `cuMemHostRegister`/`ibv_reg_mr` to eliminate `~80×2` GPU↔`send/recv_slots` staging copies on unified LPDDR5X (`mailbox_ce.cuh:397,423`); `cuda/roce_launch.zig:7-25` already defines `roce_gather_post` to fuse rank-fold + mHC `post1` for `R<=32`.
- **`ROCE_CHUNKED_KB=0` Offloads `R>=4` `kx_dense` onto NCCL (`helium`, `1/8`):** `roce_guard.zig:10` caps slots at `1 MiB`, so `ROCE_CHUNKED_KB=0` (`scripts/config.sh:534`) sends any `kx_dense > 1 MiB` (`R>=4` at `512×584 B`) to NCCL instead of chunked RoCE.
- **`single_hca_bytes = 4096` (`roce_guard.zig:13`) Dual-QP Overhead (`carbon`, `1/8`):** Stripes `10 KiB` `R=1` all-gathers (`5 KiB`/rail) across 2 QPs, doubling CQ/doorbell traffic without using `ext-verbs inline<=924B`.
- **`KV_SPLIT_HISTORY=1` `~153K` Token Sync Cliff (`neon`, `1/8`):** `cuda_kv.zig:26,382-438` sends `~2.0 GB`/64K prompt over RoCEv2 and falls back past `~153K` (`union_cap=128 MiB`) to **256 full GPU `stream.synchronize()` + 4 MiB D2H + CPU sorts**.
- **`spark-attic` `2.0 GiB` Carveout (`carbon`, `1/8`):** `start.sh:536-629` holds up to `2.0 GiB` unused display carveout that can fund `KV_SPLIT=0` (`POOL_TOKENS=1.57M`), plus `astra` (`1/8`) boot-time static replicated-vs-split KV policy.
- **`GM_GU2=1` + `PF_OVERLAP=2` (`neon`, `1/8`):** `128`-member passes + side-stream prefill overlap (`scripts/config.sh:179,183`, `serve_knobs_apply.zig:110-119`).
- **Joint LPDDR/L2/CX7 Contention Coupling (`grok`, `terra`, `2/8`):** Do **not** raise `L2PF_PACE_GBPS` until CX7 IRQs & RoCE poller are isolated on one Grace core.

### Decode Runtime, DSpark, and Engram Outliers
- **`MHC_PROJ_MIN_ROWS=6` (`scripts/config.sh:612`) Disables `0059` on `80.8–82.4%` of Rounds + `COEF_LATE=1` (`carbon`, `hydrogen`, `helium`, `sol`, `4/8`):** Lowering to `1..3` activates `0059` deferred `proj_coef` on `C=1..2`.
- **`TF_CUDA_SCHED=spin` (`dev_arena.zig:12-26`) & `TF_CUDA_HOST_WFE=1` (`host_wait.zig:29-56`) (`hydrogen`, `1/8`).**
- **Lossless `DS_EXPERT_TOPP` (`block.zig:95`, `block_moe.zig:215-231`, `scripts/config.sh:605`) (`neon`, `1/8`):** Proposal-only DSpark pruning (`min_k=2`, `MODE=1` anchor protection) cuts 20–30% of `3.34–4.88 ms` draft pass with zero output bias.
- **`verifyMsFor` (`costs.zig:99-103`) Greedy `S=4` Mismatch (`hydrogen`, `2/8` w/ `helium` on `T=1.0` conflation):** Greedy `S=4` pays `+16.0 ms` (`3×5.332`) instead of measured `7.25 ms` (`V[4,8]-V[1,8]`).
- **`DRAFT_OVERLAP=1` Sunk-Cost `z0=30` (`carbon`, `hydrogen`, `2/8` vs `sol`, `astra`, `grok`, `3/8`):** `rank0.log:154` `mfac[0]=0.53` causes `depth.zig:255-265,695` to discard `k=0` drafts *after* DSpark already burned `3.34 ms` GPU time (`dspark_slots_device.zig:286-320`). `sol`/`astra` counter that `z0` increments per eligible ask inside the slot loop (`depth.zig:677-704`), not once per round. Also `sol`/`astra` (`2/8`) note `W3->W5` costs only `+0.395 ms` at `S=1`.
- **Engram Zero-Copy `cuMemHostRegister` LRU Slab (`carbon`, `1/8`):** Eliminates `EngramGate.run` (`engram_gate.zig:137,447-461`) `6 KiB/row` host `memcpy` into pinned `staging`.
- **Engram `2Q/SLRU` Prefill Admission Protection (`hydrogen`, `1/8`, source-verified):** `engram_rows_linux.zig:222-224` `bulk_limit=min(cap/4, 16384)` lets `PREFILL_ROWS=2048` evict hot decode n-grams. Plus `engram_host.zig:152` `shardIndexAll()` + `ADAPT_BYPASS` decoupled from `EXPERT_TOPP` (`hydrogen`, `1/8`) and `264 B` row extent-merging audit (`astra`, `1/8`).

---

## 4. Unified Master Catalog & Top 5 Zero-Regret Actions to Reach Hardware Roofline

### Master Optimization Catalog

| Subsystem | Item / Mechanism | Support (`/8`) | Expected Gain | Cost / Risk |
|---|---|---:|---|---|
| **Profiling/OS** | Lock GB10 clocks (`nvidia-smi -lgc 0,2200`), Grace P/E-core + CX7 IRQ isolation, `PHASES=sync` + `WIN_PROF=1` + `nsys`/`ncu` | **8/8** | Eliminates `±1.5 ms` drift; isolates exact `~8–10 ms` `R=1` gap | `$0` / Zero rebuild |
| **Profiling/OS** | `TF_CUDA_SCHED=spin` + `TF_CUDA_HOST_WFE=1` (`dev_arena.zig`, `host_wait.zig`) | **1/8** | `-0.1..0.4 ms` host/wait tail | `$0` / Env toggle |
| **Decode Kernels** | `MHC_PROJ_MIN_ROWS=2` (`1..3`) + `COEF_LATE=1` | **4/8** | `-0.3..1.0 ms/round` on `80.8%` `R<=4` rounds | `$0` / Env toggle |
| **Decode Kernels** | `L2PF` sweep (`L2PF=0`, `L2PF_O_NO_IX=1`, `L2PF_PACE_GBPS=150/220/400`, `O/X` MB) | **8/8** | `±0.3..1.5 ms/round` (resolve contention vs throttle) | `$0` / Env toggle |
| **Decode Kernels** | Port `0126` PDL/fence fixes to `lin2.cu:101,148-153,423`, then enable `LIN2_CLUSTER=1` | **6/8** (`1/8` bug) | `-1..2 ms` on `R=17..32` (`lin2.cu` fix required first!) | Small `0127` CUDA patch |
| **Decode Kernels** | Bucket `14` (`rowtab.zig:5`) + `dense3` `RH=16` (`dense3.cu:217`) + fix `calib_gpu.zig:293,469` & `costs.zig:99` | **6–8/8** | `-2..6 ms` on `R=13..15`; `+2–5%` `C=4` tok/s | Medium `0127` patch |
| **Decode Kernels** | Fix `denseGb10Enabled()` `K2==10` filter (`block.zig:498-516`) | **1/8** | `-0.4..0.8 ms/round` at `R=1..12` | Tiny `0127` Zig patch |
| **Decode Kernels** | Row-adaptive `gu_pd = (n<=32 ? 2 : 1)` (`block_moe.zig:297`), `lin4` (`R=33..64`), `MHC_PFDEC=32` | **1–2/8** | `-3..20 ms` at `R=48..64` | Medium `0127` patch |
| **Decode Kernels** | `st.global.release.gpu` (`neon`) / DSMEM `x3ld_epi` (`sol`) / sparse `X3LD` (`astra`) / `attn_split` SMEM check (`terra`) | **1/8** each | `-0.35..0.5 ms` (`R=1..4`) | High `0127` PTX/CUDA |
| **Prefill Kernels** | `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` (+ `PF_4K=1` / `PF_WS_KEEP=1` / `GM_GU2=1` / `PF_OVERLAP=2`) | **8/8** | **`+15–35%` prefill** (`2.9k -> 3.5–4.1k tok/s`) | `$0` / Env toggle (check needle + RAM) |
| **Prefill Kernels** | `sm_121` `STAGES=2` refit for 7 refused `x3gm` kernels (`rank0.log:33-39`) | **1/8** | Unlocks native `M=3..10` grouped-MoE | Medium `0127` CUDA |
| **RoCE/CPU** | Unified-memory zero-copy RDMA MR (`w.recv`/`L.part`) + `roce_gather_post` (`roce_launch.zig:7-25`) | **3/8** (`1/8` post) | `-0.5..1.5 ms/round` (`~80×2` copies cut) | Medium-High `0127` |
| **RoCE/CPU** | `ROCE_BLOCKS` sweep (`4/8`), `ROCE_CHUNKED_KB` (`>1 MiB` RoCE vs NCCL), `single_hca_bytes` | **1–4/8** | Prevents `R>=4` `kx_dense` NCCL fallback | `$0` / Env toggle |
| **KV/Memory** | `KV_SPLIT=0` (`POOL_TOKENS=1048576` then `1572864` w/ `spark-attic`) — cuts 8 `kx_dense` RoCE gathers + `KV_SPLIT_HISTORY` `153K` sync cliff | **7/8** (`1/8` 153K) | `-0.5..1.4 ms/round` decode; `-1..2 s` 64K prefill | `$0` / Env toggle (watch Rank 1 RAM) |
| **KV/Memory** | `592 B` 16B KV alignment (`neon`: pool-wide `+20 MiB`; `sol`: staging-slab-only) | **2/8** | Unlocks `cp16` (`v16=true`) on 38 layers | Small `0127` patch |
| **DSpark** | `DS_EXPERT_TOPP=0.85` (`MODE=1`, lossless) + `z0` `mfac[0]` / `W3 vs W5` pricing audit | **1–2/8** | `-0.4..0.8 ms/round` (`+1.5–3%` decode) | `$0` / Env toggle |
| **Engram** | Pin `EngramGate.loop` to P-core (`CPU 17`), `2Q/SLRU` prefill cap (`engram_rows_linux.zig:223`), zero-copy LRU slab (`engram_gate.zig:137`) | **1–8/8** | Cuts `O_DIRECT` tail & prefill LRU thrash | `$0` (pin) / Small-Med `0127` |

---

### Top 5 Zero-Regret Actions (Ordered Strictly by Cost-to-Signal Ratio)

1. **Action 1 — Clock-Lock, CPU/IRQ Isolation Audit, and Ground-Truth `PHASES=sync` + `nsys`/`ncu` Capture (`$0` / 0 Rebuilds, ~15 min)**
   - **Execute:** On both Sparks, lock clocks (`sudo nvidia-smi -lgc 0,2200`, verify `nvidia-smi -q -d CLOCK,POWER,TEMPERATURE,PERFORMANCE`), inspect `lscpu -e=CPU,MODELNAME,MAXMHZ` + `grep mlx5 /proc/interrupts` (isolate CX7 IRQs and `ROCE_CPU` on dedicated X925 P-cores `15–18`, `EngramGate` off `CPU 15/19`), and capture `TF_DSV41_PHASES=sync TF_DSV41_PHASES_OUT=/tmp/phases.json TF_DSV41_WIN_PROF=1` + `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node` (`C=1` `R=1,3`, `C=4` `R=12,16`, `64K` prefill) + `ncu` on `dense3`, `x3ld_epi`, `attn_split`, `tp_roce`.
   - **Go/No-Go Gate:** **GO** if locked-clock `CALIB=measure` `verify[0]`/`[15]` variance drops `<= 0.15 / 0.30 ms` (confirming DVFS noise); prioritize zero-copy RoCE if `tp_roce` `>= 2.5 ms/round` at `R=1`, `dense3`/`x3ld_epi` patches if `dram__throughput < 70%` or `stall_membar >= 0.35 ms/round`.

2. **Action 2 — Zero-Rebuild Decode `.env` Knob Sweep (`MHC_PROJ_MIN_ROWS`, `COEF_LATE`, `L2PF`, `TF_CUDA_SCHED`) (`$0` / 0 Rebuilds, ~15 min)**
   - **Execute (under locked clocks, one arm at a time):**
     - **2a:** `MHC_PROJ_MIN_ROWS=2 COEF_LATE=1` (keep `LIN2_CLUSTER=0` until `lin2.cu` is patched!).
     - **2b:** `L2PF=0`, then `L2PF=1 L2PF_O_NO_IX=1` with `L2PF_PACE_GBPS` at `150`, `220`, and `400` (and `O=8/X=8 MiB`).
     - **2c:** `TF_CUDA_SCHED=spin TF_CUDA_HOST_WFE=1`.
   - **Go/No-Go Gate:** Promote each toggle to `.env` iff locked-clock `C=1` (`decode.tok_s`) or `C=4` (`multi.4.aggregate_tok_s`) improves **`>= +1.5%`** (or `R=1..4` median drops **`>= 0.35 ms/round`**) with `0` p99/RoCE-wait regressions (`< +0.3 ms` wait delta) and exact greedy parity.

3. **Action 3 — Zero-Rebuild Prefill FP8 Tensor Core Activation (`$0` / 0 Rebuilds, ~10 min)**
   - **Execute:** Enable `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` together (`serve_knobs_apply.zig:87-93` requires `PF_MOE_FP8=1` for `BF16_Y`); then optionally A/B `PF_4K=1 GM_V2=1 GM_GU2=1 PF_OVERLAP=2` on `bench.py` (`prefill.8000`, `prefill.64000`, `needle.64000`, `extra_checks.py`, `vision_order.py`).
   - **Go/No-Go Gate:** Promote iff `prefill.64000.tok_s` improves **`>= +10%`** (`>= 3,230 tok/s`; target `+15–35%`), `needle.64000` scores **`2/2`**, `0` quality/vision regressions, and Rank 1 `MemAvailable >= 4.0 GiB` (`> FLOOR_GIB=3.5`).

4. **Action 4 — Zero-Rebuild `KV_SPLIT=0` + `DS_EXPERT_TOPP` A/B (`$0` / 0 Rebuilds, ~10 min)**
   - **Execute:**
     - **4a:** `KV_SPLIT=0` first at `POOL_TOKENS=1048576` (control), then `1572864` (reclaiming `spark-attic` if needed), measuring `needle.64000`, `multi.4`, and `>153K` context.
     - **4b:** `DS_EXPERT_TOPP=0.85 DS_EXPERT_TOPP_MODE=1` (lossless proposal-only DSpark pruning).
   - **Go/No-Go Gate:** Ship `4a` iff long-context decode/multi rises **`>= +2.0%`** or `64K` TTFT drops **`>= 0.8 s`** while Rank 1 worst `MemAvailable >= 4.2 GiB` (`0` `memguard` triggers). Ship `4b` iff `draft` drops **`>= 0.35 ms`** and `decode.tok_s` rises **`>= +1.5%`** with acceptance drop **`< 1.5%`** and `0` correctness diffs.

5. **Action 5 — Surgical `0127` Kernel & Cost-Model Patch Set (Only What Actions 1–4 Greenlight)**
   - **High-Confidence Low-Risk Bundle:** (a) Port `0126` `pdl_trigger()` + `fence_acq_gpu()` fixes to `lin2.cu:101,148-153,423` and enable `LIN2_CLUSTER=1`; (b) Fix `denseGb10Enabled()` (`block.zig:498-516`) to admit `K2 ∈ {4,6,8,10,12}`; (c) Add bucket `14` (`rowtab.zig:5`) + `dense3` `RH=16` (`dense3.cu:217`) + measure real `V[S,13..15]` (`calib_gpu.zig:293,469`) + fix greedy `verifyMsFor` (`costs.zig:99`); (d) Gate `gu_pd = (n<=32 ? 2 : 1)` (`block_moe.zig:297`) + `engram_rows_linux.zig:223` `2Q` prefill cap (`<=256`).
   - **Gated Heavyweights (Only if Action 1 `nsys`/`ncu` Confirms Bottleneck):** Zero-copy RoCE MR + `roce_gather_post` (`roce_launch.zig:7-25`) if `tp_roce >= 2.5 ms`; `st.global.release.gpu` (`neon`) if `stall_membar >= 0.35 ms`; `592 B` staging/pool alignment (`sol`/`neon`) if `cp8` stall `>= 0.25 ms` at `64K`.
   - **Go/No-Go Gate:** Each `0127` commit must yield **`>= +0.3 ms/round`** weighted gain (or **`>= +2.0%`** `C=1`/`C=4` tok/s) under locked clocks with bitwise greedy parity and `0` `memguard`/RoCE errors.

---

### Research Footer
- **Files Inspected:** All 8 archived transcripts (`docs/research/raw/opt0126_spark_perf_ceiling_{gemini_4_carbon,gemini_4_hydrogen,gemini_4_neon,gemini_helium,grok_4_7,gpt_6_1_terra,gpt_6_2_sol,gpt_6_3_astra}.md`), `scripts/config.sh`, and spot-checked sources in `/tmp/tf1214-src/zig/`: `src/fabric/tp/{config.zig,roce.zig,roce_multi.zig,mailbox.zig,mailbox_layout.zig,roce_device.cuh}`, `src/cuda/roce_launch.zig`, `kernels/cuda/{deepseek_v41/l2pace.cu,exl3_block/lin2.cu}`, and `src/families/deepseek_v41/{config.zig,block.zig,block_attn.zig,block_prefetch.zig,l2pf.zig,run.zig,serve_knobs_apply.zig,calib_gpu.zig,engram_rows_linux.zig,kernels_replay_ops.zig,draft/calib_measure.zig}`.
- **Confidence:** **0.94** on cross-model synthesis, code-level fault-line adjudications, and zero-rebuild action plan; **0.65** on exact prospective millisecond splits pending live clock-locked `PHASES`/`nsys`/`ncu` capture.
- **Next Step for Parent:** Execute **Action 1** (`nvidia-smi -lgc 0,2200` + `PHASES=sync` + `WIN_PROF=1` + `nsys`/`ncu`) on the live Sparks to lock clocks and ground kernel/RoCE shares before running the zero-rebuild env sweeps (**Actions 2–4**).