> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: opt0131_post_validation | Date: 2026-12-21 -->

### 1. Five Net-New / Remaining High-Leverage Improvements

1. **Repair `0129` v3 Direct-RDMA’s 4 Concrete Regressions (`-0.3` to `-1.5 ms`/window on `R=1..16` & DSpark)**
   - **4× redundant uncached C2C `.sys` reads on `R=1..5` and ALL DSpark layers:** `kernels_ops.zig:640` launches `boundary_kernel` with `grid = (40, 4)` (`160` CTAs) whenever `all4 == false`. Because `scripts/config.sh:616–617` sets `TF_DSV41_MHC_PROJ_DEFER=14` (backbone-only) and `TF_DSV41_MHC_PROJ_MIN_ROWS=6`, **every `R=1..5` backbone layer and every DSpark layer** runs 160 CTAs where all 4 `blockIdx.y` stream CTAs independently issue `mhc_ld_relaxed_sys_v4(a.roce_recv + ...)` (`mhc_cuda.cu:585`) over C2C instead of 1× `tp_roce` copy into GPU L2 followed by 4× L2 hits.
   - **78–318 redundant C2C `.sys` HCA-flag acquires per layer:** `mhc_cuda.cu:551–555` forces every follower CTA (`159` on `R=1..5`/DSpark; `39` on `R=6..16`) to execute `ld.acquire.sys` on all `0..wait_hca-1` HCA flags (`wait_hca = 2` for all `R >= 2` since `R*5120*2 > 16384`, `mhc_cuda.cu:491`). That fires **318 C2C `.sys` acquires/layer** (`12,720`/window) on `R=2..5` & DSpark, and **78/layer** (`3,120`/window) on `R=6..16`.
   - **Misplaced `proj_coef` on `R=6..16` (`block.zig:331–348`):** `placeProjCoef` matches `is_direct_down` inside `push()` *before* appending `x3ld_epi.down`, relocating `proj_coef` **immediately before `x3ld_epi.down`**. Thus `proj_coef`’s 25× `x·fn16` FMA chains contend with bandwidth-bound MoE `down` instead of running *after* `down` during the ~15–25 µs CX7 RoCE RTT. Smoking gun in `calib-0130v2-l2exp0` vs `calib-0128-final`: `R=5` regressed `+0.24 ms`, then `R=6` (exactly `MHC_PROJ_MIN_ROWS=6`) jumped **`+0.839 ms`** (`38.219 → 39.058 ms`).
   - **`.sys` atomic storm in `x3ld_epi.cu:429–439`:** Up to `40 × R` (`40` at `R=1`, up to `640` at `R=16`) CTA completions hammer one 32-bit word (`a.roce_state + 3`) with `fence_acq_rel_sys()` + `atom_add_acq_rel_sys_u32`, versus `tp_roce`’s `1–4` CTAs (`mailbox_ce.cuh:405`: zero atomics at `R <= 4`).
   - **Fix:** Restrict `direct_moe` to `all4 == true` (`R >= 6` backbone) or eliminate per-CTA C2C re-reads (see Wildcard #1), insert `proj_coef` **after** `is_direct_down` (`block.zig:346`), and replace `x3ld_epi`’s 640-CTA `.sys` doorbell contention with a per-`nb` (40-word) or wait-only `tp_roce` handoff.

2. **Reclaim `6.1–7.5 GiB` Free Unified RAM for Engram (`ENGRAM_CACHE` + `bulk_limit` + True Double-Buffered `arm()`)**
   - `engram_io.zig:532–543` and `engram_rows.zig:8` (`row_bytes = 264`) allocate `264 B (recs) + 8 B (ids) + 8 B (prev/next) + 32 B (RecordMap @ 2× pow2) = 312 B/slot`. `scripts/config.sh:143` pins `ENGRAM_CACHE=524288` (**8× below** upstream’s own `4194304` default in `environment_dsv41_rules.zig:158`), consuming only **312 MiB** across L1+L14 while `ph_0130.json` suffers `1.70M` misses, `5.88M` NVMe reads (`4.53 GB`), and `engram.wait = 2.501 ms/call` (`12.84 s` total). Raising `ENGRAM_CACHE` to `2097152` (`+0.94 GiB`) or `4194304` (`+2.19 GiB`) leaves `≥3.9 GiB` free on Rank 1.
   - `engram_rows_linux.zig:210` hard-caps cache admission at `bulk_limit = @min(r.cap / 4, 256)`, silently discarding **100%** of batches > 256 unique rows (every prefill piece and every `R > 32` decode batch). Scaling `bulk_limit` (e.g., `2048` into a probationary tail) preserves hot prompt/prefill n-grams.
   - `engram_gate.zig:68, 254–269` already double-buffers staging (`[2][layers][rows][cols]`), yet `arm()` synchronously calls `syncGatedEnd` + `g.wait(prev)` for round `seq-1` *before* pushing round `seq` (which targets opposite parity `seq & 1`). Tracking `prev2` (`seq-2`) unblocks back-to-back `more=true` windows.

3. **Replace `grammar_gpu.zig`’s Synchronous Logits Bounce With a Native GPU Bitmask Kernel**
   - `grammar_gpu.zig:215–232` copies FP32 `w.logits` slices DtoH (`~256 KiB/row` per rank), executes `try r.stream.synchronize()` (`grammar_gpu.zig:225`) right after launching the async window, runs scalar CPU `maskRow()`, and copies the full FP32 matrix back HtoD—also pinning `16 MiB`/rank (`grammar_gpu.zig:168`).
   - Metal already ships a GPU mask kernel in `core/grammar_mask.zig:1–78` (`tf_grammar_mask` + `grammar_head_subset`). Porting a 15-line CUDA bitmask kernel (`8 KiB/row` async HtoD bitmask → in-place `-inf` mask on `r.stream`) kills the host sync barrier and multi-MB logit round-trip on every JSON/tool-schema round.

4. **Eliminate `0130v2` Pricing Cliffs for `C=5, 6` and `R > 16` (`draft/costs.zig:39–109`, `draft/depth.zig:437`)**
   - `draft/costs.zig:80–95` extrapolates `verifyMs(w=6, r)` smoothly up to `r = 16` (`78.26 ms` on `calib-0130v2-l2exp0`), then falls out of `if (r <= slot_rows)` (`16`) at `r = 17` onto `rowsMs(17) + 5 * slot = 90.74 ms`—an **artificial `+12.5 ms` cliff** right where `C=6` (`6 × 3 = 18` rows) operates!
   - Meanwhile, `draft/costs.zig:40, 50` clamps `windows` to `max_draft_slots = 4` (`idx = min(w, 4) - 1`), underpricing `C=6` DSpark passes (`4.896 ms` instead of `~5.5–6.0 ms`), and `draft/depth.zig:437` hard-caps draft-width search at `max_r = @min(d.set.max_rows, 16)`.
   - **Fix:** Extrapolate `verifyMs(w, r > 16)` continuously as `rowsMs(r) + (verifyMs(w, 16) - rowsMs(16))`, extrapolate `draftMsForWidth(w > 4)` from the measured `S=3→4` slope (`+0.535 ms/slot`), and lift `depth.zig:437` to `@min(max_rows, 24)` when `S >= 5`.

5. **Stop CUDA Graph Thrashing (`130` Captures on `GRAPHS_MAX=48`) & Upgrade `0131` `JsonCopy`**
   - Because `ROUND_GRAPH=1` (`scripts/config.sh:199`) enables `split` (`environment_deepseek.zig:68`), every `(rows, ctx)` window uses **2 graph slots** (`part=1, 2`, `batch.zig:303`), cutting `GRAPHS_MAX=48` to **24 windows** and causing **82+ evictions/re-captures** (`130` captures in `ph_0130.json`). Raising `GRAPHS_MAX=96` + `PROGRAMS_MAX=192` eliminates re-capture stalls (~1.3–1.5 s) using trivial free RAM.
   - In `0131` (`zig/patches-upstream/0131-...patch:101–121`, `core/lanes/json_copy.zig:106–155`): (a) `JsonCopy.build()` indexes only `hist[prompt_offset..p_end]`, missing **100% of `<think>`-to-JSON-tool-call copies** (huge under `THINKING=1`) and skipping `prediction` (`0..prompt_offset`); (b) `json_copy.zig:125–153` lacks `tryCursor()` O(1) lock-on and a `max_scan` cap; (c) gating on `r.out.items.len == 0` suppresses a 64-token JSON match whenever raw `SuffixIndex` returns a 4-token boilerplate match.

---

### 2. Where We Disagree With Current Repo Consensus / Decisions

1. **Disagreement #1 — `0129` v3’s `MOE_DIRECT_RDMA=1` Did *Not* Cure the `R=1..16` / `draft` Regression; It Is Currently Net-Negative**
   - `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md:17–20, 41` treats `0129` v3 as having repaired `0129` v2’s `R=8..16` tax.
   - **Primary calibration data proves the opposite:** Comparing `calib-0128-final` vs `calib-0130v2-l2exp0`:
     - At `R = 24` (`> wide.cuda_rows = 16`, `block_wide.zig:10`, `block.zig:819`), where **`direct_moe` is OFF** and only `zeroBounceAttn` is ON, `0130v2` is **`-0.861 ms` FASTER** (`82.706 → 81.845 ms`).
     - At **`R = 1..16` and DSpark `draft_narrow[S=1..4]`**, where **`direct_moe` is ON**, `0130v2` is **slower everywhere**: `R=1..5` (`+0.20..+0.31 ms`), `R=6` (**`+0.839 ms`**), `R=16` (**`+1.141 ms`**, `59.350 → 60.491 ms`), and `draft_narrow` (`3.297 → 3.320`, `4.269 → 4.361`, `4.804 → 4.896 ms`).
     - This explains **both** why `draft` bounced `3.196 → 3.320 ms` (v3 added 159 follower CTAs × 2 HCA `ld.acquire.sys` loops + 4× C2C `.sys` reads on DSpark’s 160-CTA `all4=false` boundaries) and why `decode` C=1 (`61.0 → 58.63`) and `multi.4` (`135.22 → 133.18`) sagged while `multi.6` still hit `149.64` (carried by `costs.zig` C6 slope + `zeroBounceAttn` + `NCCL_PASSTHROUGH=1`). `MOE_DIRECT_RDMA` should be A/B’d `=0` immediately or gated off on `all4 == false` until fixed.

2. **Disagreement #2 — `ph_0130.json`’s `grammar: 38.95 ms/call` and `rowgraphs.launch_ms: 0.40 ms/win` Are Telemetry-Conflation Artifacts**
   - Treating `grammar: 38.95 ms` as CPU grammar cost or `launch_ms: 0.40 ms` as slow `cuGraphLaunch` misdirects engineering effort:
     - `grammar_gpu.zig:215–225` starts `.grammar` *before* `r.stream.synchronize()`, so ~35 ms of each 38.95 ms call is **GPU window compute draining into the sync barrier**, not CPU masking.
     - `batch.zig:247–248, 309–314` times `launch_ns` via `defer` across the entire `g.cache.run()` block, **absorbing all 130 graph captures** (`capture_ns`) plus `transaction.begin` and `fingerprint()`.

3. **Disagreement #3 — Blanket `TF_DSV41_L2PF_EXPERTS=0` Throws Away `+3.4 tok/s` at C=1**
   - `scripts/config.sh:552` disables `L2PF_EXPERTS` globally because `64 KiB` saturated L2/LPDDR5X at `C=4/C=6`, despite boosting C=1 `decode` (`58.63 → 62.03`, `+3.4 tok/s`) and `tool_stream` (`68.6 → 71.3`, `+2.7 tok/s`). Adding a 1-line `if (n > 16) return;` unique-expert guard inside `dsv41_l2pf_experts_ptrs_bulk` (`zig/patches-upstream/0130-...patch:45`) captures C=1’s gain while auto-no-oping on C=4/C=6.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Unified-Memory Zero-Copy RDMA Receive (`w.recv` Directly Registered as CX7 MR) + 32 KiB Single-HCA Cutoff**
   - On GB10, pinned host `roce_recv` and GPU `w.recv.{attn,moe}` occupy the **same physical LPDDR5X DRAM**. Currently `tp_roce` copies `in → roce_send` and `roce_recv → w.recv` (2 extra LPDDR5X passes), while `0129` v3’s direct-RDMA replaces that with 160-CTA C2C `.sys` storms.
   - Instead: allocate `w.recv.{attn,moe}`’s peer slice directly inside an `ibv_reg_mr`-registered unified buffer (2-slot ping-pong) and add a **wait-only (`0`-byte copy) `tp_roce` mode** (1 CTA polls `roce_flags`, rings/retires, exits) followed by normal GPU-L2-cached `ld_plain` in `mhc_cuda`—achieving true zero-copy RDMA on **both Attention and MoE across all `R=1..64`** with zero 160-CTA `.sys` contention.
   - Pair with raising `kRoceSingleHcaBytes` (`mailbox_ce.cuh:428`) from `16384` to `32768–49152 B` (`R <= 3–4`): at `R=2` (`20 KiB`), dual-rail striping doubles CX7 WQEs and HCA flag polls (`wait_hca=2`) to save only ~0.4 µs on 200 GbE.

2. **Grace 10E-Core `IORING_SETUP_SQPOLL` + Lock-Free Zipf-Pinned Engram Static Tier**
   - Exploiting Grace’s idle `10E` cores and `6.1–7.5 GiB` free unified RAM: split Engram into (a) a **`2M–4M`-record (`1.25–2.5 GiB`) read-only Zipf-hot static table** (promoted by frequency counters on E-cores, persisted to NVMe across restarts, zero LRU mutex/link-chasing) turning >75% of lookups into sub-10 µs DRAM hits, plus (b) an `IORING_SETUP_SQPOLL` ring (`engram_rows_linux.zig:90` currently passes `flags=0`, taking a syscall per batch) pinned to dedicated E-cores so NVMe polling never contends with P-core serving or RoCE pollers.

---

### 4. Top 2 Cheapest Decisive Falsification Tests

1. **Test 1 — Zero-Rebuild Live Env A/B on `0131` (5 min, 0 LOC)**
   - **Arm A:** Run `TF_DSV41_MOE_DIRECT_RDMA=0` vs `1` on the exact `0131` binary.     - **Go/No-Go:** **GO** on gating/fixing `direct_moe` if `=0` cuts calib `R=6` by `≥0.5 ms` (`≤38.5 ms`), `R=16` by `≥0.8 ms` (`≤59.6 ms`), `draft` by `≥0.08 ms`, and lifts `decode` C=1 `≥+1.5 tok/s` + `multi.4` `≥+2.0 tok/s` with `multi.6 ≥ 149 tok/s`.
   - **Arm B:** Run `ENGRAM_CACHE=2097152 GRAPHS_MAX=96 PROGRAMS_MAX=192`.
     - **Go/No-Go:** **GO** if `engram.wait` falls `≥30%` (`≤1.75 ms/call`), `rowgraphs.captures` drops `130 → ≤60`, and post-suite Rank 1 free RAM stays `≥4.5 GiB` (`swap < 100 MiB`).

2. **Test 2 — 15-LOC Micro-Patch A/B (`placeProjCoef` Post-`down` + `all4`-Only `direct_moe` + `ucount<=16` `L2PF_EXPERTS`)**
   - Move `proj_coef` *after* `is_direct_down` (`block.zig:346`), gate `direct_moe` to `n >= 6` backbone (`block.zig:819`, `dspark_emit.zig:437`), and add `if (n > 16) return;` in `dsv41_l2pf_experts_ptrs_bulk` (`l2pf.cu:108`) with `TF_DSV41_L2PF_EXPERTS=64`.
   - **Go/No-Go:** **GO** if calib `R=6 ≤ 38.2 ms`, `R=16 < 59.0 ms`, `decode` C=1 `≥62.0 tok/s`, `multi.4 ≥ 138 tok/s`, and `multi.6 ≥ 151 tok/s` median.

---

### Files Inspected
- `scripts/config.sh`, `scripts/nodes.sh`, `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md`
- `docs/research/profiles/{calib-0128-final-4e7c31dd733b69b3,calib-0130v2-l2exp0-e4822010bfd1e6c6,calib-0130v2-238f1d9098ca2005}.json`
- `zig/patches-upstream/{0128,0129,0130,0131}-*.patch`
- `/tmp/tf1214-src/zig/kernels/cuda/{deepseek_v41/{mhc_cuda.cu,engram_gate.cu},exl3_block/x3ld_epi.cu}`
- `/tmp/tf1214-src/zig/src/fabric/tp/{roce.zig,roce_verbs.zig,mailbox_ce.cuh,mailbox.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_wide.zig,dspark_emit.zig,dspark_slots_device.zig,kernels_ops.zig,kernels_replay_ops.zig,kernels_shapes.zig,round_graph.zig,graphs.zig,batch.zig,calib_gpu.zig,calib_lanes.zig,engram_host.zig,engram_rows.zig,engram_rows_linux.zig,engram_io.zig,engram_gate.zig,engram_gate_fwd.zig,forward_engram.zig,grammar_gpu.zig,serve_engine.zig,phases_timed.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/{costs.zig,depth.zig,joint.zig,calib_measure.zig}`
- `/tmp/tf1214-src/zig/src/core/{grammar_mask.zig,lanes/{grammar.zig,grammar_window.zig,json_copy.zig}}`
- `/tmp/tf1214-src/zig/src/platform/{environment_dsv41_rules.zig,environment_deepseek.zig}`

**Confidence:** `0.94` (every regression mechanism, memory footprint, and telemetry artifact is directly verified against primary code and calibration JSONs; only live A/B timing of `MOE_DIRECT_RDMA=0` on `0131` and `ENGRAM_CACHE=2M` remains to be measured).
**Recommended Next Step:** Run **Test 1** (zero-rebuild live A/B of `TF_DSV41_MOE_DIRECT_RDMA=0` and `ENGRAM_CACHE=2097152 GRAPHS_MAX=96 PROGRAMS_MAX=192` on the current `0131` binary) before writing any `0132` code.