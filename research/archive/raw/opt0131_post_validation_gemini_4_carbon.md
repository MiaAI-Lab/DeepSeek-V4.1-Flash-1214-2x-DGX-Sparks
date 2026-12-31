> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-carbon | Swarm: opt0131_post_validation | Date: 2026-12-21 -->

## 1. Remaining High-Leverage Improvements (`0131` Stack on 2× DGX Spark)

### 1. Eliminate 4× NVLink-C2C `roce_recv` Read Amplification + Enable `ALL4` `MHC_PROJ_DEFER=14` on `R >= 2` (Fixes `R=1..16` `+0.20..+1.14 ms` & `draft` `+0.12 ms`)
- **Root-cause evidence:** `scripts/config.sh:196,461` never exports `TF_DSV41_MHC_PROJ_DEFER`, so `/tmp/tf1214-src/zig/src/families/deepseek_v41/branches.zig:76,126` defaults `mhc_proj_defer = 0` (`use_proj_defer == false` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/block_moe.zig:64-67`). Every post-MoE `hc_attn` boundary (~37 backbone + 2 DSpark boundaries across `mtp_layers = 3` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/config.zig:94`) dispatches `mode = 0` (`ALL4 = false`, `grid(40, 4) = 160 CTAs` at `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/mhc_cuda.cu:706,723`). In `0129` v3, all **4** `j`-stream CTAs (`j = 0..3`) per column block independently execute `mhc_ld_relaxed_sys_v4(a.roce_recv + ...)` (`mhc_cuda.cu:577-586`) over NVLink-C2C against `MADV_NOHUGEPAGE` 4 KiB host pages (`/tmp/tf1214-src/zig/src/fabric/tp/roce_verbs.zig:54`), plus `159 × wait_hca` `.sys` flag acquires (`mhc_cuda.cu:556-560`). Unlike `0128` (`tp_roce` copying `roce_recv` **1×** into GPU L2 `w.recv.moe`), `0129` v3 suffers **4× C2C read amplification** (`640 KiB/layer` = `24.3 MiB/pass` at `R=16`) and serializes producer writes in `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3ld_epi.cu:416-450` behind **3 `__syncthreads()` barriers** and half-warp `if (threadIdx.x < 16)` stores.
- **Fix:**
  1. Export `TF_DSV41_MHC_PROJ_DEFER=14` (`backbone-only`, `exch/direct_down` placement, already repaired in `0129` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/block.zig:332-340`) with `TF_DSV41_MHC_PROJ_MIN_ROWS=2`: switches backbone boundaries to `ALL4 = true` (`grid(40, 1) = 40 CTAs`, `block_moe.zig:76-94`), cutting C2C `roce_recv` reads **4× → 1×** and follower `.sys` acquires **159 → 39**.
  2. In `x3ld_epi.cu:415-425`, widen `s_bf` staging across all 4 warps or vectorize 2-byte pairs via `__shfl_xor_sync` so 64 threads write `uint2`/32 threads write `uint4` with **one** barrier instead of two per row (`:419,:433`), and in `mhc_cuda.cu:524-561` promote CTA `(0,0)`'s wakeup (`roce_state + 3`) to `.sys` scope (`st.release.sys` / `ld.acquire.sys` on a single host-mapped word or device `.sys` atomic) so follower CTAs drop the inner `for (h < wait_hca)` HCA-flag loop (`:556-560`).
- **Expected gain:** Recovers the full `-0.5..1.14 ms` `R=2..16` gap vs. `0128` (`calib-0130v2-l2exp0:4-18`) and drops `draft` back below `3.18 ms`.

### 2. Device-Native Grammar Bitmask Kernel (`grammar_gpu.zig` `38.948 ms/call` → `<0.08 ms`, Unblocking `preIngest`)
- **Root-cause evidence:** `/tmp/tf1214-src/zig/src/families/deepseek_v41/grammar_gpu.zig:209-232` copies `258.56 KiB/row` (`64,640 × 4 B`) of `w.logits` DtoH, calls **`try r.stream.synchronize()` (`:226`)** while the entire row-graph forward is still running (causing `.grammar` to absorb ~37 ms of GPU forward + ~2 ms PCIe/C2C round-trip + scalar CPU `maskRow` loop at `:108-119`), copies `258.56 KiB/row` HtoD (`:231`), and runs **before** `f.before_sample_sync` (`preIngest`) in `/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_sample.zig:40,49-51` and `/tmp/tf1214-src/zig/src/families/deepseek_v41/sampling_gpu.zig:126`—**destroying DSpark `DRAFT_OVERLAP=1` on every structured/JSON-schema round** (`6.58 s` across 169 calls in `ph_0130.json`) while holding `33.1 MiB` pinned host RAM (`grammar_gpu.zig:173`). Meanwhile, Metal already has GPU bitmasking (`/tmp/tf1214-src/zig/src/core/grammar_mask.zig:68-75`).
- **Fix:** Upload only the compact bitmask (`rows × 2,020` `u32` words = **`8.08 KiB/row` per rank** for `[vocab_lo..vocab_hi)`, half of `4,040` words!) via async `copy_source.enqueue` into a `518 KiB` device buffer, and launch a 20-line CUDA `dsv41_grammar_mask_kernel` on `r.stream` with **zero `stream.synchronize()`**, moving `f.before_sample_sync` (`preIngest`) ahead of `topk`/sampling undisturbed. Also slice `st.encode` (`grammar_gpu.zig:65-75`) so Rank 0 sends Rank 1 only Rank 1's upper-half `2,020` words (`8 KiB` vs. `16.2 KiB` on TCP `planlink`).

### 3. Attack `engram.wait = 2.501 ms/call` (`12.84 s` Total, `12.1%` Cache Hit Rate) Using Newly Freed `7.5 / 6.2 GiB` Unified RAM + Worker Pinning + O_DIRECT Slab Pool
- **Root-cause evidence:** In `ph_0130.json`, Engram cache hit rate is only **`622,100 / 5,127,662 = 12.13%`** (`4.53 GB` across `5,876,406` NVMe reads). Three compounding bottlenecks drive `engram.wait = 2.501 ms/call`:
  1. `ENGRAM_CACHE=524288` (`scripts/config.sh:143`) uses just **`312 MiB`/Spark** (`2 × [524,288 × 280 B + 1,048,576 × 16 B]` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_rows.zig:8` and `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_io.zig:531-543`), leaving `7.5 / 6.2 GiB` free RAM idle.
  2. `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_gate.zig:128,338-445` spawns **one unpinned worker thread** (free to drift onto 3.29 GHz Grace E-cores while `.env:31` pins `ROCE_CPU=15`), and a running `warm` job (`j.seq == 0`, 4 separate `issue()` + `flushSq` `io_uring_enter` batches at `:419,:440`) holds `g.lock` non-preemptively while an urgent demand `arm()` (`j.seq > 0`) waits behind it.
  3. `engram_io.zig:597,244` executes fresh page-aligned `gpa.alignedAlloc` + `gpa.free` on **every NVMe batch**, triggering multi-core ARM64 `mmap`/`munmap` TLB shootdowns across all 20 Grace cores.
- **Fix:** (a) Raise `ENGRAM_CACHE=2097152` (`1.25 GiB`/Spark, leaving **`6.2 GiB` R0 / `4.9 GiB` R1** free above `GRAPH_FLOOR_GIB=3.5`) for **4×** hot n-gram residency; (b) pin `Gate.loop` (`engram_gate.zig:338`) to a dedicated Grace Cortex-X925 P-core disjoint from `ROCE_CPU=15` and Rank 0's main thread, and check `g.jobs` between `early` (`:421`) and `tail` (`:422`) warm batches to abort `tail` immediately if a demand job (`seq > 0`) arrived; (c) replace per-batch `alignedAlloc`/`free` (`engram_io.zig:597`) with a ring of 16 pre-allocated `256 KiB` page-aligned `O_DIRECT` buffers.

### 4. Switch `ROUND_GRAPH=1` → `ROUND_GRAPH=gate` (`rowgraphs launch_ms` `1,947 ms` → `<400 ms`) + Bucket-Scoped `L2PF_EXPERTS` for `n <= 6`
- **Root-cause evidence:**
  1. `scripts/config.sh:199` sets `ROUND_GRAPH=1`, which `/tmp/tf1214-src/zig/src/families/deepseek_v41/round_graph.zig:17-20,73` decodes as **`.split = true, .gate = true`**. Look at `/tmp/tf1214-src/zig/src/families/deepseek_v41/batch.zig:246,298-319`: with `ENGRAM_GATE=1`, `stageEngram` arms the gate *before* `parts[0]`, and `parts[0]` (`head`) + `parts[1]` (`tail`) are launched **back-to-back with zero host work in between**! `.split = true` is pure legacy deadweight under `ENGRAM_GATE=1`: it **doubles** `cuGraphLaunch` per window, **doubles** graph captures (`130` captures = `65` keys × 2 parts, whose `capture_ns` + `260` `Agreement.all` `stream.synchronize()` stalls at `/tmp/tf1214-src/zig/src/families/deepseek_v41/graphs.zig:338-348` account for the bulk of `launch_ms = 1,947.11 ms` via `defer b.lap(&tp, &b.stats.launch_ns)` at `batch.zig:248`!), and forces a stream barrier at Layer 1. Setting `ROUND_GRAPH=gate` keeps `syncGatedEnd` while running **1 whole-window graph**.
  2. In `block_moe.zig:287-298`, gating `experts_ptrs` by **`n <= 6`** (e.g., `TF_DSV41_L2PF_EXPERTS=64` active only when `n <= 6` in row-bucketed graphs) recovers `C=1` **`62.03 tok/s`** and `tool_stream` **`71.3 tok/s`** (`validation.md:50`) while keeping `C=4`/`C=6` (`R=8..16`) at **zero** expert-L2PF bandwidth contention (`149.64+ tok/s`).

### 5. `JsonCopy` Cursor Lock-On + Dominance Over Short Raw Matches (`0131` Follow-On)
- **Root-cause evidence:** In `zig/patches-upstream/0131-dsv41-0131-json-copy-shadow-lookup-proposer.patch:96-105`, `JsonCopy` is queried **only when `r.out.items.len == 0`**. Inside JSON-escaped code, any 4-token unescaped identifier hit in `SuffixIndex` blocks `JsonCopy` and truncates at the next `\n` or `\"`. Furthermore, `/tmp/tf1214-src/zig/src/core/lanes/json_copy.zig:7,122-171` lacks `SuffixIndex.tryCursor` O(1) lock-on (`lookup.zig:135-153`), scans unbounded `positions` (`no max_scan`), caps prompts at `16,384` tokens (`:7`), and misses `\\`/`\t` cues (`:164`).
- **Fix:** Add O(1) cursor lock-on + `max_scan = 64` + `\\`/`\t` cues to `json_copy.zig`, raise `max_prompt_tokens` to `65,536` (matching `0130`), and in `lookup.zig` let an already-built `r.json` supersede raw `SuffixIndex` whenever `jm.len >= length + 4`.

---

## 2. Where I Disagree With Current Repo Consensus (`0129v3`–`0131`)

1. **Disagreement 1 — `zeroBounceAttn` (`0129` `block_attn.zig:408`, `block.zig:798` & `0130v2` `dspark_emit.zig:325,342,414`) saves ~0 µs on the critical path and contributed to DSpark `draft` regression (`3.196 → 3.320 ms`):**
   - Inspect `/tmp/tf1214-src/zig/src/fabric/tp/mailbox_ce.cuh:397-448`: `tp_roce` stages `a.in → a.send_slots` (`:397`), **rings the NIC doorbell (`a.ctrl[kRoceSeq] = seq` at `:408`)**, and *then* runs `if (dst_mine != a.in + off) copy_any(dst_mine, a.in)` (`:422-426`) **before** spinning on peer RDMA arrival (`wait_flag_shared` at `:443`). That `10–60 KiB` local L2 copy took `<0.5 µs` inside an `8–15 µs` CX7 RDMA wire wait—it was **100% hidden**! Meanwhile, `0129` v3's 3-barrier 16-lane `x3ld_epi.cu:419-450` + follower dual-HCA `.sys` loop (`mhc_cuda.cu:556-560`) + `0130v2`'s `ds_zero_bounce` writing into larger strided `w.recv.attn` instead of hot `L.part` pushed `draft_narrow[0]` (`S=1, W=3`, `padded = 30,720 B > 16 KiB → wait_hca = 2`, overwriting `costs.draft` at `/tmp/tf1214-src/zig/src/families/deepseek_v41/calib_gpu.zig:191-193`) from `3.196 ms` (`calib-0129-v2:68`) back to `3.309–3.320 ms` (`calib-0130v2:68`, `calib-0130v2-l2exp0:68`). Revert `ds_zero_bounce` in `dspark_emit.zig` (or test against fixed `x3ld_epi`).

2. **Disagreement 2 — `L2PF_EXPERTS=0` did NOT save `+2.4 / +1.4 GiB` RAM (`validation.md:26,51`), and globally disabling `L2PF_EXPERTS` was a false dichotomy:**
   - `dsv41_l2pf_experts_ptrs_bulk` (`zig/patches-upstream/0130-dsv41-0130-costs-c6-greedy-l2pf-experts-dspark-zero-bounce.patch:33-47`) allocates **0 B** (`tp_g`/`tp_u` are bound unconditionally at `block_moe.zig:285-286`). Comparing `/tmp/build_0130.sh` (which ran 64K prefill/needle + `session_marks` + `130` context-bucket graph captures → `5.1 / 4.8 GiB`) against `/tmp/ab_l2exp0.sh:9-14` (fresh restart running **only** short-context `decode,multi` + `smoothness` → `7.5 / 6.2 GiB`) conflated workload/graph-cache footprint with `L2PF_EXPERTS`. Gating `experts_ptrs` to `n <= 6` captures the `+3.4 tok/s` `C=1` win without hurting `C=6`.

3. **Disagreement 3 — `0129` v3 did NOT fix the `R=8..16` direct-RDMA regression (`validation.md:41`):**
   - `0129` v3 cut `R=16` from `60.906 ms` (`calib-0129-v2:18`) to `60.491 ms` (`calib-0130v2-l2exp0:18`), still **`+1.141 ms` slower than `0128`'s `59.350 ms` (`calib-0128-final:18`)**, because `placeProjCoef` (`block.zig:332`) was dead code under unset `MHC_PROJ_DEFER=0`, leaving `grid(40,4)`'s 4× uncached C2C `roce_recv` read (`mhc_cuda.cu:582`) untouched!

---

## 3. Two Architecture-Specific Wildcard Mechanisms
### Wildcard A: True Zero-Copy Device-Registered Verbs (`cuMemHostGetDevicePointer` Removal via Peer-Mapped `DeviceBuffer` / Hugepage MR on Unified LPDDR5X)
- `/tmp/tf1214-src/zig/src/fabric/tp/roce_verbs.zig:54` forces `MADV_NOHUGEPAGE` (4 KiB pages) on `roce_send`/`roce_recv`, causing GPU `.sys` reads/writes (`x3ld_epi.cu:423`, `mhc_cuda.cu:582`) over NVLink-C2C to thrash 4 KiB SMMU/GMMU translations on unified LPDDR5X. On GB10's coherent Grace–Blackwell LPDDR5X fabric, allocating `roce` slots from **2 MiB `MAP_HUGETLB` / `madvise(MADV_HUGEPAGE)`** (guarded behind a Spark-only knob when `ibv_reg_mr` succeeds) OR staging `roce_recv` into SMEM once in `lead` (`j == 0`) via cluster DSMEM (`cluster.map_shared_rank` across the 4 `j` CTAs of column block `b` on `sm_121`) collapses C2C TLB misses and cuts `roce_recv` traffic **4×** even when `MIX = true`.

### Wildcard B: Idle Grace CPU Asymmetric Speculative Engram + Suffix/JsonCopy Co-Processor
- During every `37–42 ms` GPU verify window, **17 of 20 Grace ARMv9 cores sit idle** (`host = 0.025 ms/call`). Using `1.5 GiB` of the freed RAM + 2 pinned Grace P-cores, pre-materialize a **top-2M frequency-ranked static pinned Engram L1/L14 table** (computed once at pack/boot from token unigram/bigram priors, lookup-only with **zero lock and zero LRU mutation** alongside the dynamic `RecordMap` LRU) AND pre-hash all **top-4 Markov/DSpark branch continuations** into NVMe `io_uring` during the first `5 ms` of the verify window—turning `waited + misses` (`87.9%` today) into zero-wait L1/L14 hits before `gate_copy_kernel` (`engram_gate.cu:25`) executes.

---

## 4. Top 2 Cheapest Decisive Falsification Tests

1. **Test 1 (Zero-Rebuild Env A/B, ~6 min GPU):**
   - Boot existing `0131` image with **`TF_DSV41_MHC_PROJ_DEFER=14 TF_DSV41_MHC_PROJ_MIN_ROWS=2 ROUND_GRAPH=gate ENGRAM_CACHE=2097152`** (deleting cached calib JSON so boot re-measures `calib`).
   - **Go/No-Go Gate:** **GO** if `calib` `R=16 <= 59.65 ms` (vs. `60.491 ms`), `engram.wait` drops **`>= 30%`** (`< 1.75 ms/call`) with hit rate **`>= 30%`**, `rowgraphs launch_ms/win <= 0.15 ms`, and `multi.4` / `multi.6` match or beat `136+ / 150+ tok/s` with R1 free RAM `>= 4.5 GiB`; **NO-GO** on any knob that regresses `R=1..4` or drops R1 free RAM `< 4.0 GiB`.

2. **Test 2 (Tiny Single-File Kernel/Zig A/B, ~12 min):**
   - Add `n <= 6` guard on `experts_ptrs` (`block_moe.zig:287` with `TF_DSV41_L2PF_EXPERTS=64`) + 20-line GPU `grammar_mask_kernel` replacing `DtoH + stream.synchronize() + HtoD` in `grammar_gpu.zig:222-231`.
   - **Go/No-Go Gate:** **GO** if `decode` (`C=1`) recovers **`>= 61.5 tok/s`** *simultaneously* with `multi.6 >= 149.5 tok/s`, and `.grammar` phase time drops from **`38.95 ms/call` to `< 0.25 ms/call`** (`>150×` speedup) with 100% structured-output gate parity.

---

### Files Inspected
- `scripts/config.sh`, `scripts/nodes.sh`, `start.sh`, `.env`
- `zig/patches-upstream/{0067,0128,0129,0130,0131}*.patch`
- `docs/research/{2026-12-20_opt0126_adjudication_fixes_and_validation.md,2026-12-20_opt0128_swarm_tuning_and_validation.md,2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md,opt0129_exotic_frontier_combined_hydrogen.md}`
- `docs/research/profiles/{calib-0128-final-4e7c31dd733b69b3.json,calib-0129-v2-a0c8c0f39b58af10.json,calib-0130v2-238f1d9098ca2005.json,calib-0130v2-l2exp0-e4822010bfd1e6c6.json}`
- `/tmp/{ab_l2exp0.sh,build_0129_v2.sh,build_0130.sh,build_0131_pf4k.sh,boot_0131_final.sh,bench_ds41.py}`
- `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/{mhc_cuda.cu,engram_gate.cu,topk_keys.cu}` & `exl3_block/x3ld_epi.cu`
- `/tmp/tf1214-src/zig/src/fabric/tp/{mailbox_ce.cuh,roce.zig,roce_verbs.zig,tp.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_moe.zig,block_prefill.zig,branches.zig,batch.zig,batch_engram.zig,batch_graph.zig,batch_prof.zig,calib_gpu.zig,config.zig,cuda_model.zig,dspark_dev.zig,dspark_emit.zig,dspark_gpu.zig,dspark_slots.zig,dspark_slots_device.zig,engram_gate.zig,engram_io.zig,engram_rows.zig,engram_rows_linux.zig,env_validate.zig,float_linear.zig,forward_engram.zig,forward_glue.zig,forward_sample.zig,forward_types.zig,grammar_gpu.zig,graphs.zig,phases.zig,round_graph.zig,sampling_gpu.zig,serve_knobs.zig,serve_knobs_apply.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/{calib_measure.zig,costs.zig,depth.zig,joint.zig}`
- `/tmp/tf1214-src/zig/src/core/{grammar_head_subset.zig,grammar_mask.zig,lanes/grammar.zig,lanes/grammar_parallel.zig,lanes/json_copy.zig}` & `zig/src/cuda/{graph.zig,graph_cache.zig}`

**Confidence:** `0.94`

**Next Step:** Run **Test 1** (zero-rebuild env A/B: `TF_DSV41_MHC_PROJ_DEFER=14 TF_DSV41_MHC_PROJ_MIN_ROWS=2 ROUND_GRAPH=gate ENGRAM_CACHE=2097152`) on the live `0131` image first to immediately validate the `R=2..16` C2C read-amplification fix, single-graph replay, and 4× Engram cache expansion before compiling `0132`.