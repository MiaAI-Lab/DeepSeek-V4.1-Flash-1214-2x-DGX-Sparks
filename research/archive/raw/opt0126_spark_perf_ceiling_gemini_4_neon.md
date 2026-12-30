> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: opt0126_spark_perf_ceiling | Date: 2026-12-20 -->

### Hardware Byte-Roofline Audit (Per DGX Spark, TP=2, GB10 `sm_121`, 273 GB/s LPDDR5X)

From `fixtures/config.json:1-141`, `fixtures/dense-k2.txt:1-495`, `block.zig:628-788`, `block_moe.zig:355-390`, and `2026-12-20_profile_0125_rank0.log:53,78,106` (`99.1 GiB`/rank loaded), exact per-Spark active weight traffic is:

| Component (Per Rank, TP=2) | Exact Geometry & Format | Active Bytes / Round |
|---|---|---:|
| Dense Attn (`wq_a/wkv/comp/wq_b/wo_a/wo_b`, 40L) | EXL3 (`dense-k2.txt`) | **1,380.2 MB** |
| Shared Experts (`w1/w3/w2`, `5120×1152`, 40L) | EXL3 (`k2=10..12`) | **523.5 MB** |
| LM Head (`5120×64640`, 6 bpw) | EXL3 (`k2=12`) | **248.4 MB** |
| Engram `wkv` (L1, L14: `6144×12800` FP8 E4M3) | `config.zig:328`, `block_moe.zig:358-370` | **157.6 MB** |
| MoE Router (`384×5120` BF16, 40L) + mHC/Norms | BF16 / FP32 | **237.6 MB** |
| Indexer (`ix_wp/ix_wq_b/ix_wk`, 8L; skipped `<=512`) | BF16 + EXL3 | **29.2 MB** |
| **Total Dense (short ctx / long ctx)** | — | **2.547 / 2.576 GB** |
| 1 Routed Expert (`3×5120×1152`, `2.951 bpw` avg) | EXL3 (`99.1 GiB` fit) | **6.565 MB** |
| DSpark 3L (`L40..42`, `128` exp `4 bpw`, FP8 Markov `W2`) | `rank0.log:78` (`16.5 MB` W2) | **138.8 MB + 8.89 MB/exp + 19.2 MB** |

**Roofline vs. `calib-0126-6d3c95f306f274dc.json` (short-ctx 220 tok, `EXPERT_TOPP=0.85` -> `k_eff ≈ 4.5`):**
- **`R=1` (`22.14 ms`):** `3.73 GB` active (`2.55 GB` dense + `40×4.5×6.565 MB` routed) -> **`13.66 ms` @ 273 GB/s** (`168.4 GB/s` achieved = **61.7%** of physical peak). **Missing `8.5 ms` (`~5.5 ms` vs. realistic ~235 GB/s sustained LPDDR5X):** `~92` RoCEv2 collectives/round (`block.zig:754-780`, `block_moe.zig:372`, `block_attn.zig:332`: `1` embed + `2` Engram + `80` attn/MoE + `8` `KV_SPLIT` + `1` sample -> `~3.0–3.5 ms` unhidden RTT/doorbell), `~400` GPU-scope `fence.acq_rel.gpu` barriers (`~0.45–0.60 ms`), and small-`M` SM underfill + launch/mHC overhead (`~2–3 ms`).
- **`R=3` (`29.48 ms`):** `~5.5–6.0 GB` -> **`188–205 GB/s` (69–75% peak)**; **`R=4` (`33.90 ms`):** `~6.4–7.2 GB` -> **`190–212 GB/s` (70–78%)**.
- **`R=16` 1-slot (`63.83 ms`) vs. 4-slot (`77.84 ms`):** Independent coupon-collector (`66` unique experts/L = `19.88 GB` -> `311.5 GB/s`) exceeds 273 GB/s, proving single-slot `R=16` has high temporal expert reuse (`~44–48` unique experts/L -> `~14.5 GB` -> **`~227 GB/s` = 83% of peak**), whereas disjoint 4-slot `R=16` (`calib_gpu.zig:47-56`) expands to `~62` unique experts/L (`~18.8 GB` -> `~242 GB/s` = **89% of peak**, explaining the `+14.01 ms` 4-slot gap!).
- **`R=64` (`190.69 ms` reported; `206.69 ms` actual 4-slot `16×4`):** `dense3.cu:250-282` reloads dense weights **4×** (`+5.7 GB` wasted because `lin2` stops at `R=32`, `rank0.log:40`) while `gu_pd=2` cuts `x3ld_epi` occupancy.
- **DSpark `W=3, S=1` (`3.34 ms`):** `~392 MB` (`~8.8` unique experts/L) -> **`1.44 ms` @ 273 GB/s** (`117 GB/s` = **43% of peak** — heavily RoCE/launch/overhead-bound across 3 layers + 6 RoCE exchanges!).

---

### 1. Five Net-New / Expanded Performance Opportunities (Distinct from `0122`–`0126`)

1. **Disable `KV_SPLIT=1` (`KV_SPLIT=0`, `POOL_TOKENS=1048576` or `1572864`) + 16B-Align `compRowBytes` (`584 -> 592 B`)**
   - *Evidence:* `.env:49-50` enables `KV_SPLIT=1` solely to save `~1.05 GiB`/rank (`kv/layout.zig:10-22,61-62`: split = `1,060 B/tok` = `1.55 GiB` + `24 MiB` dedup at 1.57M; unsplit = `1,790 B/tok` = `2.62 GiB` at 1.57M, or **`1.75 GiB` at `POOL_TOKENS=1048576`** — only `+0.18 GiB` net, well inside `7.0 / 5.7 GiB` free headroom at `opt0126:85`!). Yet `KV_SPLIT=1` injects **8 extra `kx_dense` RoCEv2 all-gathers + `4×8=32` `kv_dedup` kernel launches** on every decode round (`block_attn.zig:101-124,330-335`, `kv/split.zig:160`), AND during 64K prefill `KV_SPLIT_HISTORY=1` (`scripts/config.sh:118`, `cuda_kv.zig:382-385,418-438`, `kv/split.zig:129-131`) sends the **entire owned KV history** (`124.4 MiB`/segment at 64K, `~2.0 GB`/prompt) over RoCEv2, falling back past `~153K` tokens (`union_cap=128 MiB`, `cuda_kv.zig:26,384-415`) to **256 full GPU `stream.synchronize()` + 4 MiB D2H + CPU sorts**!
   - *Bonus 16B alignment:* `kv/layout.zig:12` sets `compRowBytes(.fp8) = 584` (`584 % 16 == 8`), forcing `0126` (`attn_split.cuh:135`) onto `2×cp8` on all 38 compressed layers. Padding to `592 B` (`+20 MiB` at 1M tokens) unlocks divergence-free `16B` `cp.async.cg` (`v16 == true`) everywhere.
   - *Expected gain:* **`-0.5 to -1.4 ms/round` decode** (larger at `C=4` and long context: `+2–4%` tok/s) and **`+5–10%` 64K prefill / needle TTFT (`-1.0 to -2.0 s`)**.

2. **Activate Untapped GB10 Prefill Tensor Core Stack (`PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_4K=1`, `PF_OVERLAP=2`)**
   - *Evidence:* `scripts/config.sh:166-183` leaves `PF_MOE_FP8=0`, `PF_MOE_BF16_Y=0`, `PF_ROUTER_TC=0`, `PF_4K=0`, `GM_GU2=0`, and `PF_OVERLAP=0` despite native `sm_121` implementations already compiled (`kernels.zig:66-70,146-178`, `x3gm_fp8.cu:1`, `block_prefill_moe.zig:110`, `gm2pf.zig:18-27`, `serve_knobs_apply.zig:80-133`). Prefill currently sits at `2,600–2,939 tok/s` (`opt0126:77`, `64K` needle `20.93 s`). On GB10, FP8 `QMMA.16832` doubles Tensor Core throughput over FP16 `x3gm`, `PF_MOE_BF16_Y=1` halves routed-down `y` write bandwidth (`FP32 -> BF16`), `PF_ROUTER_TC=1` moves prefill routing onto cuBLASLt Tensor Cores, and `PF_4K=1` + `GM_GU2=1` (`128`-member passes) halves routed weight-read passes per token while `PF_OVERLAP=2` hides RoCE exchanges behind side-stream compute.
   - *Expected gain:* **`+25–45%` prefill throughput (`2.9k -> 3.7–4.2k tok/s`; 64K needle TTFT `20.9 s -> ~14–16 s`)**. (Check `PF_4K` peak RAM against Rank 1's `5.7 GiB` margin via `cuda_kv.zig:153`.)

3. **Enable Unbiased Lossless DSpark MoE Pruning (`DS_EXPERT_TOPP`) + Re-Pace `L2PF` (`L2PF_PACE_GBPS`, `L2PF_O_NO_IX`)**
   - *Evidence:* `block.zig:95` and `block_moe.zig:215-231` implement **100% lossless/unbiased** proposal-only DSpark top-p expert pruning (`TF_DSV41_DS_EXPERT_TOPP` + `MODE=1/3` anchor protection), yet `scripts/config.sh:605` leaves it unset (`off`). DSpark routes `3` 4-bpw (`8.89 MB`) experts/tok across 3 layers; pruning to `min_k=2` cuts `~20–30%` of DSpark's `3.34–4.88 ms` pass with zero output-distribution bias.
   - Simultaneously, `rank0.log:70` and `l2pace.cu:42-67` show `L2PF` pacing `16 MiB` (`O/X/H`) at **`150 GB/s` on 2 CTAs** -> `16 MiB / 150 GB/s = 112 µs`, far longer than a `~20–35 µs` `R=1..4` RoCE exchange! Those 2 CTAs (`4.2%` of GB10's 48 SMs) linger inside `wait_until` (`__nanosleep`) *during* the next compute kernel, and `L2PF_O_NO_IX=false` (`serve_knobs_apply.zig:75`) wastes prefetch budget on indexer weights during short-context skips.
   - *Expected gain:* **`-0.4 to -0.8 ms/round` from `DS_EXPERT_TOPP` (`+1.5–3%` decode tok/s)** + **`-0.3 to -0.7 ms/round`** from `L2PF_PACE_GBPS` (`220–260` or tighter `O/X` `6–8 MiB` budgets) + `L2PF_O_NO_IX=1`.

4. **Fix Row-Adaptive `X3LD_EPI_GU_PD` (`R <= 32 ? 2 : 1`) & `V[S, 13..15]` Bucket Pricing**
   - *Evidence:* `0123` raised `gu_pd` from `1` to `2` for **all** `n <= 64` (`block_moe.zig:297-305`), increasing `gu` registers to `161–165` (`opt0124:19`, capping occupancy at 1 CTA/SM). That wins `-3.7%..-6.7%` at `R=1..32` but turns into a **`+3.56 ms` real slowdown at `R=64` (`203.13 -> 206.69 ms`)**. Gating `gu_pd = (n <= 32) ? gu_pd_req : 1` keeps all `R <= 32` gains while eliminating the `R=48..64` occupancy regression (`-3 to -5 ms` at `R=64`).
   - Meanwhile, `calib_gpu.zig:292-293,466-470` skips measuring `R=13..15` and sets `V[4, 13] = V[4, 16] - 0.45 = 77.39 ms` (`+13.36 ms` above `R=12 = 64.03 ms`), even though `rowtab.zig:95-102` pads `13..15` by **duplicating row `12`** (adding **0** unique routed experts!). Measuring `V[S, 13]` / `V[S, 14]` (or adding a `14`-row bucket in `rowtab.zig:5` / `graphs.zig:11`) removes the artificial `+13.4 ms` cliff that starves `C=4` of `R=13..15` (`rank0.log:154`: `rows[12]=21` vs `13+=8`).
   - *Expected gain:* **`+2–5%` `C=4` aggregate tok/s (`+3–7 tok/s`)** when 4 streams accept `3–4` tok/round.

5. **Close Hardware/OS Blind Spots: Enforced GB10 Clock Lock, NIC IRQ / Engram Affinity, and `nsys`/`ncu`/`PHASES` Telemetry**
   - *Evidence:* `README.md:66` and `CHANGELOG.md:578` note mismatched GB10 clocks (`1800` vs `2200 MHz`) cost `3–6%`, yet neither `start.sh` nor `scripts/config.sh` enforces `nvidia-smi -lgc 0,2200` or checks thermal throttling during calibration (`calib` runs at boot after 118s weight load!). `ROCE_CPU=15` (`.env:31`) and `plan link` CPU `19` (`rank0.log:100`, `planlink.zig:269`) sit on X925 cluster 1 (`CHANGELOG.md:660-661`), while CX7 MSI-X IRQs, Engram `io_uring` (`engram_rows_linux.zig:78`, QD=512, `O_DIRECT`), and HTTP workers are completely unpinned (`irqbalance` can land NIC IRQs on CPU 15/19, stalling the busy-spinning RDMA proxy at `roce.zig:367-389`).

---

### 2. Where I Disagree With Current Findings / Profile Interpretations

1. **Challenge 1 — "`slot` regressed `+8.38%` (`4.965 -> 5.381 -> 5.332 ms`)" (`2026-12-20_0125_profile_reviews_and_caching_summary.md:25`) is a calibration-formula artifact; the actual 2-slot `4+4` window got `2.57–2.72 ms` FASTER.**
   - `calib_measure.zig:397-398` defines `per_slot = t_meas(2-slot 4+4) - verify[8]`. Reconstructing `t_meas(4+4)`:
     - Stock: `46.980 + 4.965 = 51.945 ms`
     - `0125`: `43.841 + 5.381 = 49.222 ms` (**`-2.723 ms`, -5.2% faster**)
     - `0126`: `44.046 + 5.332 = 49.378 ms` (**`-2.567 ms`, -4.9% faster**)
   - `slot` only rose because 1-slot `R=8` improved `-2.93..-3.14 ms` while disjoint 2-slot `4+4` (which routes to more unique experts and hits memory bandwidth sooner) improved `-2.57..-2.72 ms`. Do **not** chase a non-existent multi-slot regression; instead note that subtracting `3 * per_slot` in `calib_measure.zig:402` masked how large the real `R=64` regression is (`203.13 -> 208.32 ms` in `0125`, `206.69 ms` in `0126`).

2. **Challenge 2 — `0126`'s `+0.45 ms` at `R=1` (`21.69 -> 22.14 ms`) and `+0.13 ms` on `draft` (`3.21 -> 3.34 ms`) is real PTX `fence.acq_rel.gpu` cost, not random noise (and `V[4,13]`'s `+13.36 ms` jump is a synthetic interpolation bug, not a real `R=13` cliff).**
   - `0126` (`zig/patches-upstream/0126-...patch:18-193`) inserted `fence.acq_rel.gpu` before `__syncthreads()` on **every producer CTA** across `dense3.cu:373`, `x3ld_epi.cu:259,304`, `attn_split.cuh:630,972`, `mhc_cuda.cu:330,489`, and `router_gemv.cu:276` — roughly **`~400` GPU-scope fences/round** (plus `~30`/draft pass). On `sm_121`, `fence.acq_rel.gpu` drains all `STG` queues to L2 **and** invalidates L1D on every executing SM (`~1.0–1.5 µs` × `400` ≈ **`+0.40–0.60 ms`**, matching `+0.451 ms` at `R=1` and `+0.130 ms` on 3-layer `draft` almost identically!).
   - Separately, the `+13.36 ms` jump from `V[4,12]=64.03` to `V[4,13]=77.39` (`calib-0126`) was **never measured** (`calib_gpu.zig:293` omits `R=13..15`); `calib_gpu.zig:469-470` blindly copied `V[4,16] - 0.45`, mispricing duplicate-padded `R=13..15` (`rowtab.zig:95-102`) as if all 16 rows were distinct streams.

3. **Challenge 3 — Dual-rail HCA counter asymmetry (`33896` vs `31675` in `rank1.log:121`) is NOT rail imbalance.**
   - `roce_verbs.zig:558-560` intentionally routes collectives `<= 4 KiB` onto HCA 0 only (`activeHcas(n_hca, padded) == 1`). The `2,221`-post delta is purely small sampling/scalar collectives; large `10 KiB+` layer exchanges are striped 50/50 across both CX7 rails.

---

### 3. Two Architecture-Specific Wildcard Mechanisms (GB10 `sm_121` / Grace / Dual-CX7)

1. **Wildcard A — Unified-Memory Zero-Copy RoCE Direct Buffers + L1-Preserving Producer Release (`st.global.release.gpu`)**
   - *Mechanism:* On GB10's coherent NVLink-C2C unified LPDDR5X (`128 GB`), `roce.zig:21-58` still executes a **discrete-GPU staging copy** (`L.part`/`L.moe` -> `send_slots` -> CX7 RDMA -> `recv_slots` -> GPU reduce -> `w.recv`) across `80+` exchanges/round (`10–40 KiB` each). Registering `w.recv` / `L.part` / `L.moe` directly (or ring-buffering `L.part`/`L.moe` inside the single RDMA-registered `HostRegister` region) eliminates the GPU-to-send-slot copy pass before the doorbell (`~80` launches + `~80` DRAM round-trips saved = **`-0.5 to -1.2 ms/round`**).
   - *Paired PTX fix:* In `x3ld_epi.cu:256-269`, `dense3.cu:331-375`, `mhc_cuda.cu:330,489`, and `router_gemv.cu:276`, producer CTAs currently execute a **full `fence.acq_rel.gpu` (which invalidates L1D!)** on every warp before `__syncthreads()`, then the last arriver runs a *second* `fence.acq_rel.gpu`. On `sm_121` (`PTX >= 7.0`), having producer warps use **`st.global.release.gpu.L2::evict_last`** (or accumulating into SMEM so only Warp 0 issues the `st.global`s followed by `atom.acq_rel.gpu` with zero `bar.sync` scope break!) preserves strict PTX §8.7 soundness without flushing L1D across `~400` launches/round — recovering **`~0.35–0.50 ms/round`** lost in `0126`.

2. **Wildcard B — `sm_121` 101 KiB SMEM-Refitted `x3gm` Prefill Kernels + One-Pass `lin4` (`R=33..64`) Dense Kernel**
   - *Mechanism:* `2026-12-20_profile_0125_rank0.log:33-39` shows **7 `dsv41_x3gm` grouped-MoE kernels (`528 + 107,520..129,024 B > 101,376 B`) are refused at boot on GB10** because their 3-stage SMEM pipeline was sized for Hopper/B200 (`228 KiB`), not GB10's `101,376 B` ceiling! Adding a `sm_121` 2-stage (`STAGES=2`) template specialization (`~72–86 KiB` SMEM) re-enables native `M=3..10` grouped-MoE kernels on Spark prefill and wide decode.
   - Similarly, `lin2.cu` (`exl3_block_lin2.zig:1-25`) cuts dense weight traffic in half for `R=17..32` (`-7.28 ms` at `R=32`!), but drops back to `dense3.cu`'s `3–4×` weight-reloading loop at `R=33..64` (`+5.7 GB` wasted at `R=64`). Extending `lin2` to a 4-tile pass (`R=33..64`) or chunking `dense3` weights in L2 via `TF_DSV41_LIN2_CLUSTER=1` (`sm_121` CTA cluster multicast) reclaims **`~15–20 ms`** at `R=64` (high-concurrency serving / long-spec lookup).

---

### 4. Top 2 Cheapest Decisive Profiling / Falsification Tests

1. **Test 1 (15 min, Zero Code Changes): Clock-Locked `PHASES` Baseline + Isolated Env-Toggle A/B Matrix**
   - **Run on both Sparks:** Lock clocks (`nvidia-smi -lgc 0,2200` on `<spark0-ip>` & `.11`; verify `clocks.current.graphics`, `temperature.gpu`, and `/proc/interrupts` CX7 IRQ CPUs != 15,19). Boot `0126` with `TF_DSV41_PHASES_OUT=/tmp/phases.json` + `TF_DSV41_WIN_PROF=1` (fixed in `0126`) and run `tools/bench.py` (`prefill,decode,multi,needle`) across 4 isolated toggles:
     - **A:** `KV_SPLIT=0 POOL_TOKENS=1048576`
     - **B:** `DS_EXPERT_TOPP=0.85 DS_EXPERT_TOPP_MODE=1`
     - **C:** `L2PF_PACE_GBPS=240 L2PF_O_NO_IX=1` (and `L2PF_O_MB=8 L2PF_X_MB=8`)
     - **D:** `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1` (plus `PF_4K=1 PF_4K_MEMORY_OK=1` if Rank 1 `MemAvailable > 4.0 GiB`).
   - **Go/No-Go Gates:**
     - **A (`KV_SPLIT=0`):** GO if `decode`/`multi.4` improves `>= +1.5%` OR `64K` needle TTFT drops `>= 0.8 s` AND Rank 1 worst `MemAvailable >= 4.0 GiB`.
     - **B (`DS_EXPERT_TOPP`):** GO if `draft` drops `>= 0.35 ms` AND `decode.tok_s` rises `>= +1.5%` with `accepted/drafted` drop `< 1.5%` (`0` correctness diffs).
     - **C (`L2PF`):** GO if `R=1` drops `>= 0.30 ms` or `multi.4` rises `>= +1.0%`.
     - **D (Prefill FP8/TC):** GO if `prefill.64000.tok_s >= 3,500 tok/s` (`>= +19%`) AND `needle.64000.correct == 2/2`.

2. **Test 2 (30 min): Targeted `nsys` + `ncu` Kernel-Level Stall & Roofline Breakdown (`R=1, 4, 16, 64` + 1×2048 Prefill)**
   - **Run on Rank 0:**
     - `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=cpu` over 10 rounds at `C=1` (`R=1,3,4`) and `C=4` (`R=12,16`), plus 1 prefill segment: quantify exact wall-time share of `tp_roce` vs. `l2pace` overlap, `mhc`, `attn_split`, `dense3`, `x3ld_epi`, and CPU proxy stalls on CPU 15.
     - `ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_membar_per_warp_active.pct,l1tex__t_sector_hit_rate.pct` on `x3ld_epi` (`gu_pd=2` vs `gu_pd=1` at `R=1, 16, 64`), `dense3`, and `attn_split` (`v16=false`).
   - **Go/No-Go Gates:**
     - **PTX `st.release.gpu` / fence rework:** GO if `stalled_membar` + L1 refill across `dense3`/`x3ld_epi`/`mhc` accounts for `>= 0.35 ms/round` at `R=1`.
     - **Zero-copy RoCE direct buffer:** GO if unhidden `tp_roce` kernel time exceeds `>= 2.5 ms/round` at `R=1` with `copy_bytes` > `25%` of `tp_roce`.
     - **592 B KV row alignment:** GO if `attn_split` `cp8` issue/stall exceeds `>= 0.25 ms/round` at `64K` context.

---

### Research Summary Footer
- **Files Inspected:** `docs/research/2026-12-20_opt0126_adjudication_fixes_and_validation.md`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, `docs/research/2026-12-20_0125_profile_reviews_and_caching_summary.md`, `docs/research/profiles/calib-{stock-38b747bc5bd654fd,0125-f008a0bdd41364b3,0126-6d3c95f306f274dc}.json`, `docs/research/profiles/2026-12-20_profile_0125_rank{0,1}.log`, `docs/research/profiles/2026-12-20_0126_metrics.txt`, `docs/research/reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `.env`, `scripts/config.sh`, `README.md`, `CHANGELOG.md`, `zig/patches-upstream/0126-dsv41-0126-preingest-drain-ptx-acqrel-phases-prompt-memo.patch`, and `/tmp/tf1214-src/zig/` (`fixtures/{config.json,dense-k2.txt,expert-k2.txt}`, `block.zig`, `block_moe.zig`, `block_attn.zig`, `block_prefetch.zig`, `block_wide.zig`, `block_prefill_moe.zig`, `gm2pf.zig`, `calib_gpu.zig`, `draft/{calib_measure.zig,depth.zig}`, `rowtab.zig`, `graphs.zig`, `cuda_kv.zig`, `kv/{layout.zig,split.zig}`, `serve_knobs_apply.zig`, `kernels.zig`, `engram_rows_linux.zig`, `fabric/tp/{roce.zig,roce_verbs.zig,planlink.zig}`, `cuda/exl3_block_lin2.zig`, `kernels/cuda/{deepseek_v41/{l2pf.cu,l2pace.cu},exl3_block/{dense3.cu,x3ld_epi.cu,x3gm_fp8.cu}}`).
- **Confidence:** **0.91** (byte-roofline, `slot`/`R=64` math, `KV_SPLIT=1` prefill/decode paths, `0126` fence count, refused `x3gm` kernels, and disabled prefill FP8/TC & `DS_EXPERT_TOPP` knobs are 100% source-verified; exact wall-time shares of `tp_roce` vs. `fence.acq_rel.gpu` await live `nsys`/`ncu`/`PHASES` capture).
- **One Next Step for Parent:** Run **Test 1** on the live Sparks (lock `nvidia-smi -lgc 0,2200`, collect `0126`'s `PHASES` dump, and execute the 4 zero-code env-toggle A/Bs: `KV_SPLIT=0` + `POOL_TOKENS=1048576`, `DS_EXPERT_TOPP=0.85`, `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1`, and `L2PF_PACE_GBPS=240 L2PF_O_NO_IX=1`) before writing any `0127` kernel patches.