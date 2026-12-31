> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0133_post_0133_and_community_frontier | Date: 2026-12-21 -->

### 1. 3–5 Net-New / Expanded Ideas or Operational Modes

**1. Draft-Only Rank-256 Int8 SVD Drafter Head (Zero Target Repack, ~34 MiB/rank)**
Today, DSpark calls the **full 6-bit EXL3 target `head` (`K2=12`)** through the legacy `v4` linear kernel: `dspark_emit.zig:471` emits `e.upstream("head", try e.buf("w.out", ...), D, V, logits)`. Per rank (`D=5120`, `V=64,640`), 6-bit EXL3 weights are `~248 MB`; at GB10's measured ~230 GB/s effective streaming ceiling (`pt_ladder.md:39`), that single projection consumes **`~1.08 ms` — roughly 34% of the entire `3.15 ms` `W3` draft pass** (`calib-0133-4d871ae8118dc9a3.json`). Adapting `knapcio`'s Rank-256 Int8 SVD drafter head (`kn_arch.md:21`) **exclusively inside `dspark_emit.zig:471`** drops draft-head weight traffic from `~248 MB` to `~34 MB` (~`0.15–0.30 ms`), targeting **`draft W3` `3.15 → ~2.3 ms`** and **`W5` `3.53 → ~2.7 ms`**. Because verification still hits the unmodified stock 6-bit EXL3 `head` in `block_moe.zig:445-447`, target distribution and `block.Options` remain 100% lossless and NVMe-compatible. Cost: ~`34 MiB`/rank out of our new **`8.9 / 7.6 GiB`** idle RAM headroom. *(Note: offline-derived draft-only artifact; zero checkpoint repack of target weights.)*

**2. Upgrade Target `head` (`K2=12`) Off Legacy `v4.linear` to `dense3` + K-Split + 448 B Quad-Loads**
Both `block_moe.zig:445-447` (`upstreamKit("head")`/`upstream("head")`) and `dspark_emit.zig:471` route through `block.zig:622-638`, which dispatches `tensorfold_exl3_linear_v4.linear_kit` / `.linear` and **hard-rejects K-split (`if (pl[0] != 1) return error.Unsupported;` at `block.zig:632`)** with no PDL, no `dense3` 32-bit fragment extraction (`dense3.cu`), and no `448 B` quad-tile loads (`pt_ladder.md:37-39`: `224 B` hits `~202 GB/s`, `448 B` hits `~230 GB/s`). Even with stock `EXL3 mul1` weights, writing a dedicated `K2=12` `dense3`/quad-load kernel with `SK` split-K and `R<=4` PDL cuts `head` latency on every verify round (`R=1..64`) without touching weights or session metadata. (Also check `block.zig:539`, where `denseGb10Enabled()` stops splitting once `total_nb * sk >= 28` on a 48-SM GB10 — leaving up to 42% of SMs idle on small dense shapes.)

**3. `R=18` Row Bucket + Bucket-Aware `verifyMs` Pricing + Mid-Regime `x3ld` Weight Reuse (`multi.6` Fix)**
`rowtab.zig:5` defines `buckets = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64 }` — there is **no `R=13..15` and no `R=18` bucket**. At `C=6` (`multi.6`), `6` slots × `W=2` (`3` rows/slot) = **`18` rows**, which pads to **`R=24`** (33% phantom rows!). Simultaneously, `x3ld_epi.cu:241-252` computes `MT = (maxm + 15) / 16`: once `R > 16`, `MT` jumps `1 → 2`, doubling `gridDim.y` and **re-streaming expert trellis weights** whenever a hot expert receives `>=17` rows instead of dispatching `x3pf` (`MTL=2`, reading each trellis tile once across both row tiles; `pt_ladder.md:48-51` notes `-38…76%` on mid-regime linears). Adding an `R=18` bucket (plus optionally `R=14`), switching `R >= 17` MoE to `MTL=2` reuse, and updating `draft/costs.zig:111-114` to price rounded-up bucket rows rather than linearly interpolating `verify[16..23]` directly eliminates the `multi.6` padding cliff.

**4. Raise `ENGRAM_CACHE` Past `2^21` `RecordMap` Step (`1,468,006 → 2,936,012`) Using `+3.1 GiB` Reclaimed RAM**
`scripts/config.sh:143` pins `ENGRAM_CACHE=1468006` solely because `engram_io.zig:97-100` maintains `<= 70%` load factor (`ceil(1468006 * 10 / 7) = 2,097,152 = 2^21`). With `row_bytes = 264` (`engram_rows.zig:8`), doubling capacity to `2,936,012` (`0.7 * 2^22`) costs only **`~388 MB`/layer** of row storage (`~775 MB` across L1+L14) plus **`~130–150 MB`** for the larger `RecordMap` and LRU index arrays — **`~0.9 GiB`/rank total**, leaving `~8.0 / 6.7 GiB` idle RAM free (`0133`: `8.9 / 7.6 GiB`). On `multi.6` (6 independent conversations) and `prefill 64K`, that cuts cold misses well below `0132`'s `12.0%` (`2.063 ms/call` `engram.wait`).

**5. Template-Specialize `PDL=false` Out of `R > 4` and Prefill Kernels**
`0133` gated the launch attribute `.pdl` to `R <= 4` (`exl3_block_exl3.zig:495,504`, `roce_launch.zig:538,547`, `kernels_ops.zig:626,634`), **but left `asm volatile("griddepcontrol...;" ::: "memory")` compiled unconditionally inside every kernel body** (`0133` patch: `mhc_cuda.cu:477,688`, `router_gemv.cu:139,147`, `router_narrow.cuh:195,203`, `router_glue.cu:167,169,177,185`, `x3ld_epi.cu:417,425,433`, `roce_gather.cu:453,461`, and **`attn_split.cuh:963,995`** where `.pdl` is not even passed!). Specializing `<bool PDL>` removes both the hardware control instruction and the compiler `"memory"` barrier from `R > 4` (`R=16`, `R=48`) and prefill.

---

### 2. Where You Disagree With Current Repo Consensus

**Disagreement 1: "`0133`'s `R <= 4` launch gate fully shields `R > 4` and prefill from PDL overhead."**
The `0133` receipt attributes the `multi.4`/`multi.6` recovery to gating `.pdl` at launch time. Primary code inspection shows **two leaks** explaining why `R=16` (`59.74 → 60.39 ms`), `R=48` (`141.80 → 143.31 ms`), `prefill 8K` (`2,893 → 2,866 tok/s`), and `multi.6` median (`154.37 → 148.49 tok/s`) still softened vs `0132`:
1. Unconditional `griddepcontrol.wait` / `.launch_dependents` with `"memory"` clobbers execute even when `.pdl = false`, preventing load/store reordering across `__ldcg(ucount)`, `pick[p]`, `roce_state`, and attention merge (`attn_split.cuh:963,995`; `0133` patch lines `139–203, 417–461`).
2. `block.zig:552` sets `const pdl = densePdlEnabled();` with **no `m <= 4` row gate** across `x3seg_v3.rot_in` and `dense3_v1.linear` (`m <= 64`), unlike `mhc`/`router`/`x3ld_epi`/`roce`.
3. `0133` also turned on `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, and `MALLOC_ARENA_MAX=2` simultaneously without an isolated `0133`-with-`0132`-RAM-flags arm, confounding `prefill 8K` (`-27 tok/s`) and `multi.6` variance.

**Disagreement 2: "Multi-slot verify overhead is a nearly constant per-slot fee (`slot`), and `calib` accurately prices `R=13..24`."**
Comparing `calib-0133-4d871ae8118dc9a3.json` `verify_multi[3]` (`S=4`) directly against single-slot `verify` (`S=1`) refutes constant-slot pricing:
- `R=4`: `35.22 - 33.20 = +2.02 ms` (`0.67 ms/extra slot`)
- `R=6`: `42.79 - 38.26 = +4.53 ms` (`1.51 ms/slot`)
- `R=8`: `49.39 - 42.02 = +7.37 ms` (`2.46 ms/slot`)
- `R=12`: `62.38 - 51.64 = +10.74 ms` (`3.58 ms/slot`)
- `R=16`: `75.19 - 60.39 = +14.80 ms` (`4.93 ms/slot`)

That **7.3× growth** happens because `calib_gpu.zig:48-55` assigns 4 disjoint prompt slices, driving higher distinct MoE expert counts (`ucount`) and Engram misses as `R` grows. Worse, `R=12 → 13` jumps **`+12.35 ms`** (`62.382 → 74.735 ms` for `S=4`; `61.168 → 72.461 ms` for `S=3`), and `calib_gpu.zig:462-463` backfills `R=13..15` using `-0.15 ms/row` off the `R=16` measurement (`72.611/72.761/72.911`, `74.885/75.035/75.185`). Meanwhile `costs.zig:111-114` extrapolates `S=6, R=18` off linearly interpolated `verify[17]` (`66.13 ms`, up `+0.70 ms` in `0133` because `verify[15]` rose `+0.65 ms` and `verify[23]` rose `+1.04 ms`) — **underpricing the real `R=24` execution bucket**.

**Disagreement 3: "`ENGRAM_CACHE=1468006` is a hard `RecordMap` ceiling."**
It is merely the `70%` load-factor threshold of `2^21` (`engram_io.zig:97`). With `engram_rows.zig:8` (`row_bytes = 264`) and `8.9 / 7.6 GiB` idle free RAM, crossing to `2^22` (`2,936,012` entries) is completely safe (~`0.9 GiB`/rank) and avoids artificially capping hot Engram residency during `multi.6`.

---

### 3. 2 Architecture-Specific Wildcard Mechanisms

**Wildcard 1: Host-Supplied `seq` + BlueFlame Dual-WQE Inline Doorbell (`pt_rdma_ar.cu:53-98`) for Direct-RDMA `x3ld_epi.down → mhc`**
In `x3ld_epi.cu:475-479`, the last arriving CTA of every MoE layer executes a GPU load `ld_relaxed_gpu_u32(a.roce_state + 2)`, writes `roce_ctrl + 4 + roce_slot`, and issues `st_release_sys_u32(a.roce_ctrl + 0u, roce_seq)` over Grace C2C to wake the CPU proxy. `PlusTen-AI`'s `pt_rdma_ar.cu:62-98` demonstrates three GB10+CX7 primitives that cut this control plane out of the critical path: **`P119` host-supplied `seq`** (removing the GPU `ctl` poll), **`P118` BlueFlame single-WQE posts** for both data and inline completion flag (`Flag`, `alignas(64)` at `:53`, carrying only `10–80 KiB` at `R=1..8` over dual-rail 200 GbE CX7), and **`P131` `cuStreamWriteValue` stream memory ops**. Across ~40+ MoE layers per verify step, even `3–5 µs` saved per layer yields `0.15–0.25 ms` pure latency reduction (`0-ULP` bitwise identical!).

**Wildcard 2: Zero-Write `k+1` Sparse KV-Page `cp.async.bulk.prefetch.L2` Ring Overlapped Behind Direct-RDMA `down` RTT**
Today `block_moe.zig:287-297` launches `dsv41_l2pf_experts_ptrs_bulk` (`l2pf.cu:17,110`) **serially on the main stream before `rot_in`**, gated to `n <= 6` and `ucount <= 16` — doing nothing at `C=4`/`C=6` and nothing for cold sparse KV pages on `>=16K` contexts. Borrowing `bonellisystems`' bounded per-slot/per-layer `prev_topk` ring (`bo_wave5.patch:2695-2810`) and issuing **`cp.async.bulk.prefetch.L2.global` / `prefetch.global.L2`** (`l2pf.cu:17`) for the **predicted `k+1` layer's sparse KV pages** during the preceding layer's MoE `down` CX7 RDMA flight + post-`down` `placeProjCoef` window hides LPDDR5X DRAM page latency with **zero writes and guaranteed `0-bit` diff**. Even partial overlap across `needle.64000` and long-context `multi.4`/`multi.6` uses free SMs during RDMA wait without touching `L2` bandwidth during compute.

---

### 4. Top 2 Cheapest Decisive Falsification Tests

**Test 1 — Zero-Rebuild `0133` Isolation & `ENGRAM_CACHE=2936012` Probe (< 4 min GPU, zero recompile)**
On staged `.int0133` (clock-lock untouched), run 3 single-factor arms against current `0133` baseline (`R=16 = 60.4 ms`, `multi.6 = 148.5`, `prefill 8K = 2,866`, `engram.wait = 2.063 ms`):
- **Arm 1A:** `TF_DSV41_DENSE_PDL=0` (keeps `DECODE_PDL=1` at `R<=4`; isolates `block.zig:552` ungated dense PDL).
- **Arm 1B:** `TF_DSV41_ARENA=off TF_DSV41_EX_STACKS=0 TF_DSV41_STREAM_LAZY=0` (isolates whether memory-reclaim flags touched `prefill 8K` or `multi.6` medians).
- **Arm 1C:** `ENGRAM_CACHE=2936012` (crosses `2^21 → 2^22` `RecordMap` step at `engram_io.zig:97`).
- **Go/No-Go:** Proceed to `<bool PDL>` kernel templating if Arm 1A lowers `R=16 ≤ 59.8 ms` or recovers `multi.6 ≥ 153 tok/s` while keeping `R=2 ≤ 26.9 ms`. Promote `ENGRAM_CACHE=2936012` iff cold Engram miss drops from `12.0% → ≤ 7.0%`, `engram.wait` improves `≥ 0.25 ms/call` (`≤ 1.81 ms`), **and** post-bench free RAM stays `≥ 5.5 GiB` on both ranks.

**Test 2 — CPU-Only Offline Rank-256 Int8 SVD `head` Recall + Standalone Timing Check (< 10 min, zero engine patch)**
On CPU (no server restart), compute Rank-256 Int8 SVD of the existing stock 6-bit EXL3 `head` (`64,640 × 5,120`/rank) and evaluate **top-64 candidate recall** (matching `dspark_dev.zig` `k=64` chain search) and **top-1 greedy match** against stock 6-bit `head` logits on the 220-tok calibration prompt + `json_copy` trace. In parallel, time a standalone `256`-rank two-GEMM (`~34 MB`) kernel vs live `v4.linear` `head` (`~248 MB`).
- **Go/No-Go:** **Go** on `dspark_emit.zig:471` integration **iff** top-64 recall `≥ 98.5%`, top-1 delta `≤ 1.5%`, **and** measured draft-head latency drops `≥ 0.70 ms` (`~1.08 → ≤ 0.38 ms`, pushing `draft W3 ≤ 2.45 ms`). Otherwise **No-Go** SVD and pivot immediately to lossless `K2=12` `dense3` + `SK` + 448 B quad-load for both `block_moe.zig:445` and `dspark_emit.zig:471`.

---

### Files Inspected
- `docs/research/2026-12-21_opt0133_rowgated_decode_pdl_greedy_chain_and_ram_reclaim.md`
- `docs/research/2026-12-21_opt0132_grammar_gpu_direct_rdma_and_swarm_validation.md`
- `docs/research/2026-12-21_external_pr_and_community_repo_audit.md`
- `docs/research/profiles/calib-0133-4d871ae8118dc9a3.json`, `calib-0132-e1a94189cc939815.json`
- `scripts/config.sh`, `zig/patches-upstream/0133-dsv41-0133-decode-pdl-chain-greedy-draft-chain-and-calib.patch`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_moe.zig,dspark_emit.zig,draft/costs.zig,calib_gpu.zig,rowtab.zig,engram_io.zig,engram_rows.zig,ex_stacks.zig,dev_arena.zig}`
- `/tmp/tf1214-src/zig/src/cuda/exl3_block_exl3.zig`
- `/tmp/tf1214-src/zig/kernels/cuda/{deepseek_v41/attn_split.cuh,deepseek_v41/l2pf.cu,exl3_block/x3ld_epi.cu,exl3_block/x3ld.cu,exl3_block/x3pf.cu,exl3_block/dense3.cu}`
- `/tmp/ext_deep/{pt_ladder.md,pt_design.md,pt_rdma_ar.cu,kn_arch.md,kn_bench.md,kn_tuning.md,bo_wave5.patch}`

- **Confidence:** `0.90` (all architectural claims, buffer sizes, and `calib` cliffs verified directly in primary code and JSON receipts; `head` standalone latency and `ENGRAM_CACHE` post-`2^21` hit rate await Test 1/2 measurements).
- **One Next Step for Parent:** Run **Test 1** (`0133` single-factor `DENSE_PDL=0` / memory-flag isolation / `ENGRAM_CACHE=2936012` sweep) on `<spark0-ip>/11` while dispatching **Test 2**'s offline CPU SVD recall check in parallel.
