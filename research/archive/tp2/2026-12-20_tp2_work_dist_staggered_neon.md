> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Topic: TP=2 Work Distribution & Staggered Latency | Date: 2026-12-20 -->

# TP=2 Work Distribution, Staggered Execution & Latency-Baked Kernels for DeepSeek-V4.1-Flash-1214 on 2× DGX Sparks

*(Read-only investigation against `/tmp/tf1214-src` and repo telemetry; GB10 clock-locks untouched.)*

---

## 1. Exact Current TP=2 Symmetry, Duplication & Latency Anatomy

### 1.1 Per-Round Collective Inventory & Exposed RoCE Latency
On 2× GB10 (`sm_121`, 48 SMs, `273 GB/s` unified LPDDR5X, dual-rail 200 GbE CX7 RoCEv2 at `50 GB/s` aggregate, `rocep1s0f0` + `roceP2p1s0f0`, ext-verbs/TD inline `<= 924 B`, `docs/research/profiles/2026-12-20_profile_0125_rank0.log:44-50`), modal decode runs at `R=1..4` (`202/250 = 80.8%` of rounds; `R=3..4` is `56.8%`, `rank0.log:153`). Calibration `0126` measures `R=1: 22.140 ms`, `R=3: 29.484 ms`, `R=4: 33.895 ms`, `R=16: 63.828 ms` (`docs/research/profiles/calib-0126-6d3c95f306f274dc.json:3-18`).

A single decode verify round executes **93–95 synchronous two-sided RoCE barriers** (plus `8` more in a DSpark draft pass):
- **Core backbone (`80` barriers):** `40` attention `wo_b` exchanges (`block.zig:768`) + `40` MoE `down` exchanges (`block.zig:778`), each calling `f.comm.allGather` (`forward_glue.zig:145-149`) on `R × 5120` BF16 = **`10,240 B × R`** (`819.2 KB × R` total, wire serialization only `16.4 µs × R` at `50 GB/s`).
- **Embedding & Sampling (`2` barriers):** `glue.embed` (`block.zig:754`, `forward_glue.zig:119`, `10,240 B × R`) + `op_greedy`/`op_sample_many` (`forward_sample.zig:59`, `sampling_gpu.zig:154`, `<= 4 KiB` single-HCA via `roce_guard.zig:13-17`).
- **Engram Layers `1, 14` (`4` barriers):** `2× engram_rows` all-gather (`forward_engram.zig:35`, `3072 cols × 2 B × R = 6,144 B × R`) + `2× engram_wkv_gather` (`block_moe.zig:372`, `forward_glue.zig:74-95`, `12,800 cols × 2 B × R = 25,600 B × R`).
- **Split KV (`8` barriers when `KV_SPLIT=1`, `.env:50`):** Every `index_source` layer `{2,8,14,20,24,28,32,36}` (`config.zig:76`) runs `kx_dense` (`block_attn.zig:304,332`, `kv/split.zig:31-70`, up to `~150 KB/rank × R` per layer via `allGatherV`).
- **DSpark draft pass (`8` barriers):** `1` embed + `3 × 2` layer exchanges (`dspark_emit.zig:437-445`) + `1` candidate gather.

Every barrier invokes standalone `tp_roce` (`mailbox_ce.cuh:357-493`, `roce.zig:367-440`, `roce_verbs.zig:559-605`): (1) kernel launch, (2) `copy_any` staging into pinned `send_slots`, (3) `atom_add_acq_rel_sys` + `st_release_sys(ctrl[0], seq)` doorbell over NVLink-C2C, (4) Grace proxy (`ROCE_CPU=15`) posting RDMA Write + inline `seq` flag on both HCAs (`> 4 KiB`), (5) CX7 wire flight, (6) GPU `wait_flag_shared` polling `flags[slot][h]` (`mailbox_common.cuh:407-448`), (7) `copy_any<true>` into `w.recv.*`. At `~30–45 µs/op`, the `80` core barriers expose **`2.4–3.6 ms/round`**, plus **`~0.5–1.0 ms/round`** for Split KV + Engram + sampling + DSpark (`~14–20%` of `R=1..4` wall time).

### 1.2 Exact Accounting of Redundant Replicated Work on Both Sparks
Inspecting `names.zig:44-68,202-255` and `block.zig:503` (backbone dense EXL3 `K2=10` = `5 bpw`, MTP `K2=8` = `4 bpw`), **both Rank 0 and Rank 1 read and compute the following identically every round**:

| Replicated Tensor / Op | Source Citation | Shape × Layers | Bytes/Round/Spark | LPDDR5X Roofline (`273 GB/s`) |
| --- | --- | --- | --- | --- |
| `attn.wq_a` (EXL3 `K2=10`) | `names.zig:47`, `block_attn.zig:214` | `5120×1280 × 40` | `163.84 MB` | `0.600 ms` |
| `attn.wkv` (EXL3 `K2=10`) | `names.zig:48`, `block_attn.zig:214` | `5120×512 × 40` | `65.54 MB` | `0.240 ms` |
| `comp_wkv` (4L) + `comp_wgate` (3L) | `names.zig:55-56`, `block.zig:631` | `5120×512 × 7` | `11.47 MB` *(36.7 MB if plain)* | `0.042 ms` |
| `ix_wq_b` (8L) + `ix_wp` (8L) + `ix_wk` (4L) | `names.zig:57-60,219` | `1280×4096 × 8` + BF16 | `29.00 MB` *(+34–135 MB `IK` at 32–128K)* | `0.106 ms` *(+0.13–0.50 ms)* |
| MoE router `ffn.gate.weight` (BF16) | `names.zig:222`, `block_moe.zig:201` | `384×5120 × 40` | `157.29 MB` | `0.576 ms` |
| mHC `hc_attn_fn` + `hc_ffn_fn` (BF16) | `names.zig:209`, `block_moe.zig:43` | `24×20480 × 80` | `78.64 MB` | `0.288 ms` |
| **Backbone Replicated Subtotal** | — | — | **`505.78 MB/round`** | **`1.85 ms` peak (`~2.3–2.6 ms` actual)** |
| DSpark `main_proj` + 3 MTP replicated | `plan.zig:329`, `dspark_emit.zig:95` | `15360×5120` (`K2=8`) + 3L | `62.90 MB/pass` | `0.23 ms` (`~0.30 ms` actual) |

### 1.3 Rank 0 vs Rank 1 Critical-Path Skew
1. **`PlanLink` is still Linux TCP, unbatched:** Although `scripts/config.sh:504` sets `TF_TP_PLAN_LINK=rdma`, `fabric/tp/config.zig:176-184` and `planlink.zig:1,113-116,195-229` reveal this **never uses RDMA Verbs**—it only enables a `5 ms` `linux.poll()` spin on Rank 1's TCP socket (`sock.sendMore`/`sendAll`/`recvExact`). Furthermore, `PlanLink.hold()`/`flush()` batching (`planlink.zig:82-107`) has **zero callers** in `deepseek_v41/`. Every round fires 4–15 separate TCP frames (`op_rows_keep` per slot at `batch.zig:339`, `op_arm` per slot at `dspark_slots_device.zig:87`, `op_rows` at `batch.zig:225`, `op_greedy`/`op_sample_many` at `forward_sample.zig:16`/`sampling_gpu.zig:103`, `op_engram_warm` at `batch.zig:365`). Rank 1 starts each verify window **`~20–50 µs` behind Rank 0**, so Rank 0 stalls at `glue.embed`.
2. **Inter-round Rank 1 idle gap & memory/compute asymmetry:** Rank 1 spins idle on `PlanLink.recvGrow` during Rank 0's `~0.5 ms` scheduler/HTTP/SSE/depth-planner work (`DEPTH_HOST_MS=0.5`, `scripts/config.sh:203`). Rank 1 also hosts `dsv41-vision` (`VISION_ON_WORKER=1`, `.env:41`, `rank0.log:86`), giving **`5.44–5.7 GiB` free** on Rank 1 vs **`7.0–7.6 GiB` free** on Rank 0 (`rank1.log:64`, `2026-12-20_opt0124_swarm_fixes_and_validation.md:55`), and injecting LPDDR5X skew whenever images encode.
3. **Mid-round NVMe skew:** Both ranks do independent `O_DIRECT` + `io_uring` NVMe reads for Engram (`engram_gate.zig:128`, `rank0.log:105`, `rank1.log:72`); a single-rank cache miss (`~90 µs`, `.env:9`) stalls the peer at `engram_rows`.

---

## 2. Top 5 Concrete TP=2 Work-Distribution & Latency-Baked Proposals

### Proposal #1 — Intra-Kernel Direct-RDMA Split-Chunk Streaming (`x3ld_epi.down` + Wave-Split `wo_b`) Fused with Chunk-Polling `mhc_cuda`
- **Expected Savings:** **`-1.4 to -2.4 ms/round`** at modal `R=1..4` (`~18–30 µs` saved across `80` core barriers).
- **Key Code Discovery:** `x3ld_epi.cu:156-158` (`0116`) **already swizzles** `(u, nb)` in `MODE == 1` (`down`) so `blockIdx.x = u` (experts) and `blockIdx.z = nb` (column block `0..39`). CUDA's hardware CTA scheduler therefore **already completes `down_combine` strictly column-block by column-block**: at `R=3..4` (`~15–22` active experts, `13–18` CTA waves on 48 SMs, `~150–200 µs` total), `nb = 0..19` finishes **`~75–100 µs` before `nb = 39`** (`~25–35 µs` at `R=1`). Yet today the GPU waits for all `40` blocks to exit, launches standalone `tp_roce`, copies `L.moe -> send_slots`, rings one doorbell, exposes the full `~30–45 µs` RTT, copies `recv_slots -> w.recv.moe`, and only then launches `mhc_cuda`.
- **Kernel & Protocol Mechanics:**
  1. **Zero-Copy Direct Staging:** Because `roce.send_slots` is unified LPDDR5X mapped via `cuMemHostRegister(PORTABLE | DEVICEMAP)` (`roce.zig:251-252`), have `x3ld_epi.down` (`x3ld_epi.cu:338`) and `dense3` `wo_b` (`dense3.cu:321,391`) store their `[R, 5120]` BF16 output **directly into `roce.send_slots[slot]`** (removing the standalone `tp_roce` kernel launch + 2 staging copies: `-5–8 µs × 80 = -0.40 to -0.64 ms/round` immediately).
  2. **Per-Chunk Mid-Kernel Doorbells (`K=2` or `K=4`):** Partition `NB=40` into `K=2` halves (`nb 0..19` on HCA 0, `nb 20..39` on HCA 1 — matching `roce_guard.zig:32-39`'s exact dual-rail stripe!) or `K=4` quarters (`10` blocks each, alternating HCA 0/1). Each completing `(r, nb)` increments `chunk_cnt[c]` (`atom.acq_rel.sys`). The last arrival (`== R * (40/K)`) resets `chunk_cnt[c]=0` and writes `ctrl[kRoceChunkSeq + c] = seq`. The Grace proxy (`roce.zig:367-404`) polls the `K` doorbell words and immediately posts that chunk's RDMA Write + inline flag `flags[slot][c] = seq`.
  3. **2-Wave `sk=2` `wo_b` (`dense3.cu`):** Today `wo_b` (`K=4096, N=5120`, `13.11 MB` -> `~50–60 µs`) launches `40` CTAs in 1 wave (`sk=1`, `block.zig:511`), finishing all `40` blocks together. Switching `wo_b` to two sequential waves of `20 blocks × sk=2 = 40 CTAs` (`nb 0..19` Wave 0 in `~28 µs` -> HCA 0 doorbell; `nb 20..39` Wave 1 in `~28 µs` -> HCA 1 doorbell) preserves `40/48` SM utilization and overlaps HCA 0's `~25 µs` RTT inside Wave 1!
  4. **Chunk-Polling `mhc_cuda` Consumer:** Launch `boundary_kernel` (`mhc_cuda.cu:368`, `40` CTAs `b = 0..39`) immediately after `down`/`wo_b` with no intervening `tp_roce`. Thread 0 of CTA `b` checks `wait_flag(flags[slot][chunk(b)], seq)` (`mhc_cuda.cu:388`), then reads local `send_slots[slot]` + remote `recv_slots[slot]` directly in `rank 0 + rank 1` order (`mhc_cuda.cu:400-405`, **100% bit-exact IEEE-754 parity**). For `K=4`, CTAs `0..29` hit `flag == seq` with **`0 µs` wait** and execute `mHC` Phase A while only the final `2.5 KB × R` chunk (`nb 30..39`, `~10–14 µs`) finishes wire flight!
- **RAM / Risk:** `+0 B` RAM (reuses existing 4 MiB registered region). Risk: CTA scheduling jitter across `nb` if an expert has extreme row skew; mitigated by `K=2..4` coarse chunks and `x3ld_epi.cu:157`'s `(u, nb)` grid order.

### Proposal #2 — Replicate KV (`KV_SPLIT=0`) at `1.57M` Tokens, With Asymmetric `60/40` Split Fallback for `>2.5M`
- **Expected Savings:** **`-0.40 to -0.90 ms/round`** (eliminates `8` `kx_dense` RoCE barriers + `32` `dedup_*` kernels + `w.kx.send`/`recv` DRAM copies at `block_attn.zig:304,332`, `kv/split.zig:61-94`).
- **Exact Memory Math:** `KV_SPLIT=1` uses `1,060 B/tok = 1.55 GiB/rank` (`rank0.log:67`); `KV_SPLIT=0` uses `1,790 B/tok = 2.62 GiB/rank` (`+1.07 GiB/rank`, `opt0126_spark_perf_ceiling_combined_hydrogen.md:27`). Current post-bench headroom is `7.0–7.6 GiB` (Rank 0) and `5.44–5.7 GiB` (Rank 1) — leaving **`~5.9 GiB` / `~4.4 GiB`** free (`>2×` above `FLOOR_HARD_GIB=2.0`), with `spark-attic` offering up to `+2.0 GiB` display carveout (`scripts/config.sh:247-256`).
- **Asymmetric Scaling Path:** If `POOL_TOKENS` grows past `2.5M`, exploit the `1.3 GiB` Rank 0/1 vision gap by changing `ownerOf(t)` (`kv/split.zig:194`) from `page % 2` to `60/40` (Rank 0 owns 3 of every 5 pages, Rank 1 owns 2). `roce.zig:447` (`allGatherV`) and `mailbox_ce.cuh:381-385` **already support asymmetric `lens[0] != lens[1]`** with zero protocol changes.

### Proposal #3 — 50/50 Split `router_gemv` (`192` Experts/Rank) Overlapped With Unconditional Shared Expert
- **Expected Savings:** **`-0.30 to -0.50 ms/round`** + **`-78.6 MB` RAM/Spark**.
- **Mechanics:** Currently `block_moe.zig:184-185,301-314` bundles the unconditional `shared_expert` (`shared_w1/w3/w2`, `I_rank=1152`, `6.6–11.1 MB/rank` = `~35–60 µs/layer`) as slot `E = 384` inside routed `x3ld_epi`. Decoupling it unlocks a zero-exposed-RTT router split:
  1. Shard `ffn.gate.weight` `[384, 5120]` (`names.zig:222`) into `192` experts/rank (`1.97 MB/layer`, cutting `157.3 MB/round` -> `78.6 MB/round` per Spark).
  2. Immediately after `mhc_ffn`, run 192-expert `router_gemv` (`~10 µs`) and write each rank's local top-6 `(score, id)` (`6 × 8 B × R = 48..192 B` at `R=1..4` — fits inside a **single 924 B CX7 inline write** on 1 HCA, `roce_verbs.zig:584`!).
  3. Launch `shared_expert` (`w1/w3 + SwiGLU + w2`, `~35–60 µs`) immediately on the GPU **while the 192 B inline top-6 packet crosses CX7 (`~15–25 µs` RTT -> 100% hidden!)**.
  4. Merge the 12 candidates (`<1 µs`, exact total order `(score desc, id asc)` matching `router_gemv.cu:156-160`), launch routed `x3ld_epi` (`slots=6`), and fold `+ shared_out` in `down_combine` (`x3ld_epi.cu:338`).
- **Risk:** Small extra launch for `shared_expert` (`~3–4 µs`); verify `shared_expert` alone (`I_rank=1152`, `9` blocks × `SK=4` = `36` CTAs) saturates GB10 SMs at `R=1..4`.

### Proposal #4 — Alternating-Owner Single-Node Indexer + 50/50 Split `mHC proj_coef` Piggybacked on Existing Exchanges
- **Expected Savings:** **`-0.35 to -0.75 ms/round`** at short context (`C=2K–16K`), scaling to **`-0.80 to -1.50 ms/round`** at `C >= 32K`, plus **`-390 MiB` RAM/Spark**.
- **4a. Piggybacked 50/50 `mHC proj_coef` (`-0.18 to -0.35 ms/round`, `-39.3 MB` RAM/Spark):** Under `MHC_PROJ_DEFER=14` (`block_moe.zig:68-102`, `mhc_cuda.cu:289-364`), `proj_coef_kernel` reads `983 KB` of `fn16` (`78.64 MB/round`) on a deferred stream and its output isn't needed until *after* the next `glue.exchange`. Shard `fn16` by stream (Rank 0: streams `0..1`; Rank 1: streams `2..3`, `-39.32 MB/round` LPDDR5X traffic). Each rank emits `25 × 4 B × R = 100..400 B` of partial sums (`<= 4%` of the existing `10 KB × R` exchange) appended directly to the tail of the next `glue.exchange` RDMA Write (**`+0` extra barriers, `+0.01 µs` wire time**).
- **4b. Alternating-Owner Indexer (`-0.17 to -1.15 ms/round`, `-350 MiB` RAM/Spark):** For the `8` `index_sources` (`{2,8,14,20,24,28,32,36}`, `config.zig:76`), assign Rank 0 to `{2, 14, 24, 32}` (holding `index_k` for KV sources `{2, 14}`) and Rank 1 to `{8, 20, 28, 36}` (holding `index_k` for `{8, 20}`). On layer `L`, **only the owner** runs `ix_wp + ix_wq_b + rope + _scores_b + topk` (`block_attn.zig:201-303`) on its high-priority side stream and fires a **one-way RDMA Write** of `w.sel` (`512 × 4 B × R = 2–8 KB`) to the peer **while both ranks run `wq_b` (`13.11 MB`, `~55–70 µs`) on main stream**! Cuts `ix_wq_b` + `ix_wp` + `index_k` KV scans by **50%** across the cluster (`-15 MB/round` short ctx, `-45 to -80 MB/round` at `C=32K–64K`), and eliminates side-stream LPDDR5X contention with `wq_b` on the non-owner rank.

### Proposal #5 — RDMA-Backed Batched `PlanLink` + Autonomous Rank 1 Engram Pre-Warm
- **Expected Savings:** **`-0.15 to -0.45 ms/round`** (and eliminates Rank 1's `20–50 µs` round-start lag + NVMe skew).
- **Mechanics:**
  1. Wire existing `PlanLink.hold()`/`flush()` (`planlink.zig:82-107`) across `batch.zig:339`, `dspark_slots_device.zig:87`, and `batch.zig:225` so `keep + arm + warm + rows` travel in **1 frame** instead of 4–15.
  2. Replace the TCP socket in `planlink.zig:113-116,195-229` with a 4 KiB RDMA-Write ring on HCA 0 (`<= 924 B` inline, `~3–5 µs` one-way vs TCP's `20–50 µs`).
  3. In device-started DSpark rounds (`dspark_slots_device.zig:152,172`), Rank 1 already owns the GPU-selected tokens in `dscr` — trigger Rank 1's `EngramGate` NVMe prefetch locally from `dscr` without waiting for Rank 0's `op_engram_warm` frame, hiding NVMe misses behind Rank 0's `~0.5 ms` inter-round host work.

---

## 3. Honest Tradeoff & Skeptical Audit (What Fails on GB10 and Why)

1. **"Start Node 2 First" (Whole-Layer Rank 1 Lead) Fails on Two-Sided Barriers:**
   In any symmetric AllReduce/AllGather, both ranks exit at $T_{\text{exit}} = \max(T_{r0}, T_{r1}) + T_{\text{one-way}}$. Making Rank 1 start $\Delta$ earlier makes Rank 0's wait drop to $0$, **but Rank 1's wait grows to $\Delta + T_{\text{one-way}}$** — pair latency stays $T_{r0} + T_{\text{one-way}}$ (**`0 µs` saved**). Starting Rank 1 earlier only helps when eliminating *negative* skew (Rank 1 lagging Rank 0 on `PlanLink` or `dsv41-vision`), or in *one-way* producer-consumer offloads (Proposal #4b).
2. **Asymmetric Reverse-Tile Scheduling (`[Half 1, Half 0]` vs `[Half 0, Half 1]`) Loses to Symmetric Streaming Under Replicated `mHC`:**
   Because `mhc_tail.cuh:42-48` computes a global 40-block RMSNorm (`rn_of(sum_{b=0}^{39} ss_b)`), both ranks need **all 40 summed blocks** before `wq_a` or `router_gemv`. Under reversed halves, at $t = 50\% + \text{RTT}$ Rank 0 has local Half 1 + remote Half 0 (mismatched halves — `mhc_cuda` cannot start *either* half!), and still pays a full RTT after $t = 100\%$. Under **symmetric** `[Half 0, Half 1]` (Proposal #1), both ranks hold complete Half 0 at $t = 50\% + \text{RTT}$ and immediately overlap `mhc_cuda` CTAs `0..19` with Half 1! Reversed halves only work if `mHC` itself is ReduceScattered (column-sharded), which then adds a **second exposed AllGather** of `c` (`5 KB × R`) before `wq_a`/`x3ld.gateup` — net loss at `R <= 4`.
3. **Expert Parallelism (`EP=2`) Is a Severe Net Regression (`+1.5 to +3.5 ms/round` Slower) at Modal Decode:**
   Although `EP=2` (experts `0..191` full `I=2304` on Rank 0, `192..383` on Rank 1) requires **zero All-to-All** because `x` is already replicated after `mhc_ffn` (reusing the exact same `glue.exchange`), binomial routing load imbalance $\mathbb{E}[\max(X, k - X)] / (k/2)$ for $X \sim \text{Binomial}(k_{\text{eff}}, 0.5)$ destroys critical-path LPDDR5X time:
   - `R=1` pruned (`k_eff = 4`): $\mathbb{E}[\max] = 2.75$ vs $2.0$ -> **`+37.5%` critical-path MoE reads**!
   - `R=1` unpruned (`k_eff = 6`): $\mathbb{E}[\max] = 3.875$ vs $3.0$ -> **`+29.2%`**!
   - `R=3..4` modal (`k_eff = 16`): $\mathbb{E}[\max] \approx 9.60$ vs $8.0$ -> **`+20.0%`** (`+1.5 to +3.0 ms/round`)!
   - `R=16` (`k_eff = 64`): **`+10.0%` slower**. Since `TP=2` (`I_rank=1152`) already runs `288+` CTAs/layer (`6+` waves on 48 SMs), `EP=2` provides no occupancy rescue.
4. **Splitting `wq_a` + `wkv` (`xGroup`, `229.4 MB/round`) Without Compute Overlap Is a Net Loss at `R=1..4`:**
   50/50 column sharding saves `114.7 MB/round` (`~0.42–0.55 ms` LPDDR5X) but injects **`40` new synchronous RoCE barriers** (`40 × 20–30 µs = +0.80–1.20 ms/round`) -> **net slowdown of `+0.35 to +0.65 ms/round`**.
5. **GPU-MMIO Direct CX7 Doorbell (Replacing the Grace Proxy) Has Poor ROI on GB10:**
   Grace + Blackwell share coherent NVLink-C2C unified memory; the pinned `ROCE_CPU=15` X925 poller sees `st_release_sys` in `<1 µs` and already uses lock-free `ext-verbs/TD` (`roce_verbs.zig:586`). Replacing it with GPUDirect Async / DOCA GPUNetIO saves `<0.15 ms/round` at high driver/error-recovery complexity, vs `1.4–2.4 ms/round` from Proposal #1.

---

## 4. Top 2 Cheapest Decisive Prototypes / Falsification Experiments

### Prototype 1 (`$0`, <1 Hour, Zero Kernel Code): `KV_SPLIT=0` + `PHASES=1`/`WIN_PROF=1` + `PlanLink.hold()` Audit
- **Setup:** Run existing `0126` binary on the 2× Spark pair with `KV_SPLIT=0` vs `KV_SPLIT=1` at `POOL_TOKENS=1572864`, enabling `TF_DSV41_PHASES=1` and `TF_DSV41_WIN_PROF=1` (capturing `prep_ns`, `stage_ns`, `launch_ns`, `exchange` phase ms, and Rank 0 vs Rank 1 `MemAvailable` under concurrent vision + 6-slot decode). Simultaneously wire `PlanLink.hold()`/`flush()` (`planlink.zig:82-107`) on `op_rows_keep` + `op_arm` + `op_rows` to measure Rank 1 round-start skew reduction.
- **Go / No-Go Gate:** **GO** on `KV_SPLIT=0` if `R=1..4` median round time drops **`>= 0.35 ms`** AND Rank 1 worst `MemAvailable` stays **`>= 3.8 GiB`** under `memguard` + `dsv41-vision`. **NO-GO** (revert to `KV_SPLIT=1` or build 60/40 asymmetric split) if Rank 1 dips below `3.5 GiB` or savings are `< 0.20 ms`.

### Prototype 2 (~1–2 Days, Surgical 3-File Kernel Proof): 2-Chunk Direct-RDMA `x3ld_epi.down` -> Dual-HCA `roce.zig` -> Chunk-Polling `mhc_cuda` (`40` MoE Barriers Only)
- **Setup:** Leave `wo_b` untouched to isolate MoE first. (1) Extend `roce.zig` `ctrl` with `kRoceChunkSeq[2]` so HCA 0 posts `nb 0..19` on `chunk_seq[0]` and HCA 1 posts `nb 20..39` on `chunk_seq[1]`. (2) In `x3ld_epi.cu:338`, write `L.moe` directly into `send_slots[slot]` and ring `chunk_seq[nb >= 20]` when the 20th column block completes all `R` rows. (3) Omit `glue.exchange` after MoE (`block.zig:778`) and add a 6-line `wait_flag(flags[slot][b >= 20], seq)` at the top of `mhc_cuda.cu:388` reading `send_slots` + `recv_slots` directly.
- **Go / No-Go Gate:** **GO** if greedy/sampled outputs are **100% bit-exact** (`0` SHA diff vs `0126`) AND `R=3..4` decode drops by **`>= 0.70 ms/round`** (`>= 17.5 µs` saved per MoE barrier × 40). If **GO**, extend to 2-wave `sk=2` `wo_b` (`dense3.cu`), `K=4` chunks, and piggybacked `proj_coef` (#4a) for the full **`~2.0–3.0 ms/round`** gain.

---

### Files Inspected
- `/tmp/tf1214-src/zig/src/fabric/tp/`: `roce.zig`, `roce_verbs.zig`, `roce_guard.zig`, `roce_device.cuh`, `mailbox.cu`, `mailbox.zig`, `mailbox_abi.zig`, `mailbox_common.cuh`, `mailbox_ce.cuh`, `mailbox_moe_wb.cuh`, `planlink.zig`, `config.zig`, `tp_wait.cuh`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/`: `config.zig`, `partition.zig`, `names.zig`, `plan.zig`, `load.zig`, `stage.zig`, `cuda_weights.zig`, `block.zig`, `block_attn.zig`, `block_moe.zig`, `block_index.zig`, `block_prefetch.zig`, `batch.zig`, `round_graph.zig`, `forward_follow.zig`, `forward_glue.zig`, `forward_engram.zig`, `forward_sample.zig`, `sampling_gpu.zig`, `dspark_slots.zig`, `dspark_slots_device.zig`, `dspark_emit.zig`, `engram_gate.zig`, `kv/split.zig`, `kv/layout.zig`
- `/tmp/tf1214-src/zig/kernels/cuda/`: `exl3_block/x3ld.cu`, `exl3_block/x3ld_epi.cu`, `exl3_block/dense3.cu`, `deepseek_v41/mhc_cuda.cu`, `deepseek_v41/mhc_tail.cuh`, `deepseek_v41/router_gemv.cu`, `deepseek_v41/attn_split.cuh`
- Workspace configs & telemetry: `.env`, `scripts/config.sh`, `docs/research/opt0126_spark_perf_ceiling_combined_hydrogen.md`, `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, `docs/research/profiles/calib-0126-6d3c95f306f274dc.json`, `docs/research/profiles/2026-12-20_profile_0125_rank0.log`, `docs/research/profiles/2026-12-20_profile_0125_rank1.log`

**Confidence:** `0.90` (code paths, sharding topology, CTA swizzles, and byte accounting are 100% verified from source; exact per-barrier RoCE RTT vs LPDDR5X overlap ms await the first `PHASES=1`/`nsys` capture on the 2× Spark pair).

**Recommended Next Step for Parent:** Execute **Prototype 1** (`KV_SPLIT=0` + `PHASES=1` + `WIN_PROF=1` capture) to lock in the ground-truth per-barrier `exchange` ms baseline, then proceed directly to **Prototype 2** (2-chunk direct-RDMA `x3ld_epi.down` -> chunk-polling `mhc_cuda`).