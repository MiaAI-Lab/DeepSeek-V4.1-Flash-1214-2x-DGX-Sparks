> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: 2026-12-25_todo_followup_and_frontier | Date: 2026-12-25 -->

### 1. Ranked Fixes & Follow-Ups to Try First (Impact ÷ Effort/Risk)

1. **Bit-exact prefill overlap + graph-cap isolation (`PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256` — omitting no-op `PF_WS_SHARE=1`)**
   - **Data:** `kout/set1.json` lifted 100K cold prefill from `2,844–2,854 → 3,177 tok/s` (`+11.5%`, `todo.md:13`), then was discarded whole only because `PF_MOE_FP8=1` drifted `9/23` `exact.py` replies. Meanwhile `docs/research/ab-perf-v1.6.1/compare.json` shows a `-1.16%` cold-100K gap (`3,233.57 → 3,196.01 tok/s`) where `settrim1` omitted `NCCL_PASSTHROUGH=1` (`todo.md:67`).
   - **Root cause:** `scripts/config.sh:118-119,190-191` default `PF_OVERLAP=0`, `PF_OVERLAP_SITE=0`, `GRAPHS_MAX=24`, `PROGRAMS_MAX=64`, whereas `graphs.zig:55-56` defaults to `48`/`128` and serving holds ~80 CUDA graphs (`todo.md:13`). Crucially, `forward_prefill.zig:179-181` gates `PF_WS_SHARE` on `state(f).k4` (`PF_4K=1`), so `PF_WS_SHARE=1` is a pure no-op at default `PF_4K=0` (`scripts/config.sh:192`).
   - **Minimal fix & verification:** Test `PF_OVERLAP=2 PF_OVERLAP_SITE=1` (prefill) and `GRAPHS_MAX=96 PROGRAMS_MAX=256` (multi-context decode) separately from `PF_MOE_FP8=0` (and check `NCCL_PASSTHROUGH=1`); verify `exact.py` `23/23` (`DRAFTS=0` & `1`), 100K/400K prefill, `W1`/`W3`/`W5`, and post-`needle.py` `MemAvailable`.

2. **Companion script PR: `session_cache_check` + `SESSION_DISK_KEEP=2` (from commit `ed228c800f`)**
   - **Data:** Four orphaned `<compat>/rank<r>` folders filled `/` to 100% on 2026-12-22, triggering untrimmed TLC SSD write collapse (`4.5 GB/s → 35 MB/s`, `todo.md:25`; `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md:513`).
   - **Root cause:** `sessions/disk.zig:179` namespaces files under `{compat[0..8]}/rank{rank}`, so `SESSION_DISK_GIB=64` only bounds the active directory; `scripts/nodes.sh` on this branch contains zero pruning logic.
   - **Minimal fix & verification:** Cherry-pick only `session_cache_check` + `SESSION_DISK_KEEP=2` + unit tests onto `#316`; verify with `scripts/test_scripts.py` and `DRY_RUN=1 ./start.sh` (zero engine rebuild).

3. **`PREFILL_DECODE_ROWS` `512 → 1024` A/B on `#316` (paired with conditional `0157` Part A `PREFILL_CARRY_S=1`)**
   - **Data:** Prior 6× runs cut `W2` 20K prefill TTFT beside active writers `20.8 → 17.5 s` (`-15.9%`, `todo.md:19`), trading writer max pause `0.32 → 0.51–0.55 s` (`compare.json` at local default `1024`: `W2/1 reader=17.05 s`, `longest pause=498 ms`). At `1024`, `W7` writer speed share dropped to `18%` without `PREFILL_CARRY_S=1` (`todo.md:55`).
   - **Root cause:** Local `scripts/config.sh:145` already defaults to `1024`, while upstream `#316` uses `512`.
   - **Minimal fix & verification:** 4-start ABBA on `#316` (`PARALLEL=4`) comparing `512` vs `1024` vs `1024 + CARRY_S=1` on `W1`, `W2`, and `W7`.

4. **Unblock `0152` + `0154` (`SESSION_ASYNC=1` + `Store.settleFor`) by splitting `sessions/jobs.zig` FIFO**
   - **Data:** `-55%` to `-61%` eviction latency (`780–870 → 304–352 ms` on 200K eviction, `todo.md:39`), blocked by `9–11 s` foreground NVMe restore stalls (`w1` vs `1.5 s` on `s1`).
   - **Root cause:** `sessions/jobs.zig:75-145` uses a **single FIFO `queue` and one worker `thread`** for both `.park` (`writeFile + fdatasync`) and `.restore` (`readFile`). With `most_parks = 4` (`zig/patches-upstream/0152-...patch:158`), foreground restores stall behind up to 4 background writes. Additionally, repo `0152` omits the `#316` `Store.findInside` guard for `e.extra.job != null` (`todo.md:42`).
   - **Minimal fix & verification:** Split `Runner` in `sessions/jobs.zig:75-145` into a priority `.restore` queue (or dedicated restore thread, sharing `Disk.lanes`), port the `#316` `findInside` guard, fix `ab2.py:254-258` `nvme_settled(peer_shell)`, and re-run `W8` 200K eviction/restore ABBA.

5. **Close live Spark verification gaps on open PRs `#339` (`0151` `lin2`) & `#341` (`0152`–`0155`)**
   - **Data:** `#339` needs one post-`cba10ee` `exact.py` (`DRAFTS=1`) check to confirm `23/23` parity without the `calibConfigId` bump (`todo.md:30`); `#341` has passed all host/CPU tests + `nvcc -arch=sm_121` (`continue.md:27`) and only needs one combined smoke test (`exact.py`, `needle.py`, `W10` `PREFILL_OWE_ALONE=0`, `prompt_memo` hits under `VISION=1`).

---

### 2. Net-New / Unexplored Performance Improvement Directions

**Empirical 2× GB10 Physics:** On 2× GB10 (`sm_121`, 273 GB/s unified LPDDR5X, 48 SMs, 101,376 B SMEM, 2× CX-7), every real win came from **(a)** reducing LPDDR5X weight/activation reads in mid-M kernels (`lin2` `-12.8%` on `C4/copy`, `177 → 154.6 ms/rd`, `spark_diagnostics.txt:62,74`), **(b)** removing host-GPU sync bubbles / CPU bottlenecks (`#334` `takeDevice` `37.8 → 34.3 ms/rd`, `#331` tokenizer memo), **(c)** zero-cost drafting (`#338` JSON copy), or **(d)** hiding TP=2 prefill comm behind compute. Conversely, RoCE micro-tweaks below mailbox ceiling (`0141`, `0143`, `0159`, `0160`), `--fmad=true` FP32 rewrites (`0137`, 10/23 drift), decode PDL chains (`0147`), CPU threads hidden behind GPU (`0158`), `verify_multi` cliff mispricing (`0144`), and large-VRAM micro-wins (`0149`) repeatedly yielded `0.0 ms` or regressions.

1. **[Revived-Untested — Multi-Stream & Copy Decode] `x3ld_epi` Two-Row-Tile (`MT=2`, 32-Row Pass) Weight Reuse for Shared + Hot Routed Experts (`M=17..64`)**
   - **Code anchor:** `engine/zig/src/families/deepseek_v41/block_moe.zig:305`, `kernels/cuda/exl3_block/x3ld_epi.cu:141-178`, `kernels/cuda/exl3_block/x3ld.cu:45-103`, `config.zig:84`.
   - **Mechanism:** `lin2` (`0151`) eliminated repeated DRAM weight reads for dense linears at `M=17..64`, cutting `C4/copy` by `-12.8%` (`spark_diagnostics.txt:62,74`). However, `x3ld_epi` still hardcodes `rows_sh[16]` (`x3ld_epi.cu:141`) with `mt = divCeil(n, 16)` (`block_moe.zig:305`). Every token hits the shared expert (`shared_experts=1`, `D=5120`, `I=2304`, `config.zig:84-86`) and popular routed experts exceed 16 members at `M=48..64` — forcing `x3ld_epi` to reload those EXL3 trellises **2×–4× from LPDDR5X**. Adding a `lanes2`-style 2-tile (`32`-row) accumulator pass inside `x3ld_epi.cu` (identical per-16-row MMA order to `lin2.cu:44-65`) halves shared/hot-expert DRAM reads at `M=17..64` with zero VRAM cost and bit-exact outputs.

2. **[Revived-Untested — Long-Context `>128K` & Concurrent Decode] Multi-Row Indexer Scoring (`_scores_rM`) + 16-bit MSB-Filter `topk_cuda` (`184K → 368K+`)**
   - **Code anchor:** `block_index.zig:11,106-135,193-211`; `kernels/cuda/deepseek_v41/topk_cuda.cu:17,77-110`; `config.zig:90`.
   - **Mechanism:** `scoreRows` (`block_index.zig:106`) launches grid `.{ rows, ceil(nk/64), 1 }`, so each query row independently streams the entire FP8 `IK` tensor (`128 B/key`, ~25 MB/layer at 200K) from LPDDR5X across all 8 index layers (`config.zig:90`). At `R=16` (`C4` decode), `IK` is read **16× redundantly from DRAM**. Sharing each 64-key FP8 `IK` tile across `4–8` query rows per CTA cuts indexer DRAM bandwidth `4×–8×`. Simultaneously, `topk_cuda.cu:17,77` stores 32-bit `img[]` in SMEM (`92,160 B + 3,232 B ≤ 101,376 B`), capping `MAXEPT=45` (`184,320` keys) before falling back to Triton `_dtopk` (`block_index.zig:193-211`). Storing only the 16-bit MSB prefix in SMEM doubles capacity to `368,640` keys (re-reading global `srow` only for the `<0.5%` threshold-bucket ties during LSB passes), keeping long-context (`184K–368K`) decode inside the fast cluster radix kernel.

3. **[Net-New — Concurrent Speculative Decode] Eliminate the `verify_multi` `R=12→13` Bucket Cliff (`rowtab` Bucket `14`) + Per-Slot Online `Depth.cal` Blending**
   - **Code anchor:** `rowtab.zig:5`, `calib_gpu.zig:343-348,464-476`, `draft/costs.zig:138-142`, `draft/depth.zig:139-140,195-205`, `draft/calib.zig:25-33,73-105`, `docs/research/profiles/calib-0134-lin2-00d926328b853571.json`.
   - **Mechanism:** Two compounding defects throttle `C=3..6` speculative decode: (a) `rowtab.zig:5` jumps `12 → 16`, and `calib_gpu.zig:345-346,469-470` skips `R=13..15` in `v_spec`, back-filling `R=13` as `V[S,16] - 0.45 ms` — creating an `+11.2 / +11.6 ms` cliff (`61.35 → 72.54 ms` at `S=3`, `63.06 → 74.62 ms` at `S=4` in `calib-0134-lin2.json`) that pins sampled `S=3,4` rounds at `R ≤ 12`; adding bucket `14` and measuring `V[S,14]` removes this distortion. (b) `Depth.cal` and `sampled_cal` (`draft/depth.zig:139-140,195-197`) are process-global, so concurrent high-acceptance copy/JSON streams poison calibration for prose streams and vice versa (proven by `GM/1_sampled` hash divergence in `spark_diagnostics.txt:6-11`). Blending a fast per-slot EWMA (`Slot` in `draft/depth.zig:199`) with the global prior prevents cross-workload mispricing.

4. **[Net-New — Prefill TTFT] Bit-Exact `PF_ROUTER_TC=1` + `GM_GU2=1` Isolation**
   - **Code anchor:** `scripts/config.sh:180,194`, `block_prefill_moe.zig:60-72`, `gm2pf.zig:18,89`, `kernels_ops.zig:38`.
   - **Mechanism:** Both `PF_ROUTER_TC` (cuBLASLt FP32 TC router GEMM for 2048-row prefill segments instead of `router_gemv_v2` in `block_prefill_moe.zig:62-72`) and `GM_GU2` (128-member gate/up passes in `gm2pf.zig:18,89`) already exist in the engine, default to `0` (`scripts/config.sh:180,194`), and have never been isolated on `#316` alongside `PF_OVERLAP=2`.

---

### 3. Where I Disagree With Current Repo Consensus

1. **`todo.md:11-15` & `audit_carbon.md:519` misattribute `PF_WS_SHARE=1` and `GRAPHS_MAX=96` to `set1`'s `+11.5%` 100K cold prefill jump:**
   - `todo.md:11-15` bundles `PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `GRAPHS_MAX=96`, and `PROGRAMS_MAX=256` as the "bit-exact subset" of `set1` (`+11.5%` cold 100K prefill).
   - **Refutation:** `forward_prefill.zig:179-181` explicitly gates `PF_WS_SHARE` on `state(f).k4` (`PF_4K=1`), making `PF_WS_SHARE=1` **100% dead code** at default `PF_4K=0` (`scripts/config.sh:192`). Likewise, `graphs.zig:1-58` and `forward_graph.zig:43-50` restrict CUDA graphs strictly to decode windows (`rows ≤ 64`), so `GRAPHS_MAX=96` has **zero effect on cold prefill**. Thus `set1`'s `+11.5%` came solely from `PF_OVERLAP=2` + `PF_OVERLAP_SITE=1` + `PF_MOE_FP8=1`; `PF_OVERLAP` alone will yield only the comm-overlap fraction, while `GRAPHS_MAX=96` must be judged on multi-context decode graph thrash, not cold prefill.

2. **`todo.md:80` & `audit_carbon.md:273,451` drop `0144` `draft/costs.zig` while leaving the underlying `verify_multi` `R=12→13` cliff actively throttling `#316` sampled `C=3,4` traffic:**
   - The audit blames `0144` for exposing greedy/`C=6` to `calib_gpu.zig:469-470`'s `+11.83/+13.25 ms` `R=12→13` cliff and closes the issue by dropping `0144`.
   - **Refutation:** In untouched `#316`, `draft/costs.zig:138-140` (`verifyMsFor`) **already routes all sampled (`T > 0`) `S=3,4` streams through `verify_multi`**, meaning standard production chat (`temperature > 0`, `top_p < 1`) at `C=3..4` is hitting that exact `+11.2 / +11.6 ms` synthetic cliff (`calib-0134-lin2.json`) today. Dropping `0144` only hid the bug from greedy and `C=6`; fixing `calib_gpu.zig` + `rowtab.zig` bucket `14` is still required.

3. **`todo.md:48` defers `0146` GPU `dsv41_grammar_mask` based on a confounded A/B and undervalues sync elimination:**
   - `spark_diagnostics.txt:45-51` proves `base` ran `--workloads JC,GM,C4` (`126` rows, warming process-global `Depth.cal` with `JC`) while `grammar` ran `--workloads GM` (`41` rows, cold `Depth.cal`), invalidating their end-to-end tok/s comparison. Moreover, CPU `maskRow`'s `r.stream.synchronize()` (`audit_carbon.md:150`) stalls the host-GPU pipeline on every grammar round — defeating `#334` `takeDevice` overlap — while `dsv41_grammar_mask` is proven `15/15` bit-exact (`spark_diagnostics.txt:1-19`) and saves `15.5–16.5 MiB/rank` pinned host RAM once double-staging is removed.

---

### 4. Two Architecture-Specific Wildcard Mechanisms (2× GB10 `sm_121` + DeepSeek-V4.1-Flash)

1. **Coherent Unified-LPDDR5X Zero-Copy Engram Cache + In-Graph GPU Gather (`sm_121` NVLink-C2C)**
   - **Primitives:** GB10's CPU and GPU share the same 128 GB physical LPDDR5X over coherent NVLink-C2C (no PCIe), while Engram (`engram_rows_linux.zig:33-50`, `cap=524,288` rows/layer) runs only on layers `1` and `14` (`config.zig:96`) with >95% hot-vocab RAM hit rates in decode.
   - **Mechanism:** Today `forward_graph.zig:19-25,68-74` and `engram_gate_fwd.zig:70-74` copy hit rows from the CPU LRU cache into pinned staging, HtoD-DMA via `st.commit`, poll `engramGate`, copy again into device staging, and `allGather` over CX-7. Registering the Engram RAM LRU arena as coherent zero-copy memory (`cuMemHostRegister`) lets `engramGate` / `gatherCols` gather cache-hit rows **directly from unified LPDDR5X inside the CUDA graph** via a tiny per-round index table (falling back to `io_uring` only on NVMe misses), removing CPU staging, HtoD copies, and `gateCopy` bounce memory on the decode critical path.

2. **Speculative Top-1 DSpark Pre-Launch in the Shadow of `lm_head` + Sampling + RoCE Sync**
   - **Primitives:** DeepSeek-V4.1-Flash writes its final DSpark tap inside layer `39`'s `mhc` boundary *before* `lm_head` (`block_moe.zig:61-68`), and DSpark uses an independent 1-layer SWA ring (`dspark_emit.zig:118`). At `R=1..4` (1-stream decode), GB10's 48 SMs are heavily underutilized during the `129,280 × 5,120` EXL3 `lm_head` + `sampling` + CX-7 token all-reduce tail (`~2.5 ms`), yet DSpark (`3.32–4.94 ms`, `calib-0134-lin2.json`) currently waits until the round fully synchronizes.
   - **Mechanism:** Immediately after layer `39` writes `w.taps` (still hot in L2), launch DSpark's KV-ingest + draft step on a low-priority side stream **conditioned on the previously drafted next-token (or top-1 fast speculative token)** concurrently with `lm_head` + sampling + RoCE sync. On acceptance (~65–95% on prose/copy), the DSpark pass is already 60–80% complete when sampling finishes; on rejection, discard and re-run cleanly — hiding `2.0–3.0 ms/round` (~6–9% W1 decode gain) with zero target-logit changes.

---

### 5. Top 2 Cheapest Decisive Falsification Tests

1. **Test 1 (Zero-Rebuild, Single Boot, ~5 min GPU): Env-Only Isolation of `PF_OVERLAP=2 + PF_OVERLAP_SITE=1` and `PF_ROUTER_TC=1`**
   - **Protocol:** On stock `#316`, run 3 cold 100K prefill reps + `exact.py` (`DRAFTS=0` & `1`) across: (A) baseline, (B) `PF_OVERLAP=2 PF_OVERLAP_SITE=1`, (C) `B + PF_ROUTER_TC=1` (explicitly keeping `PF_MOE_FP8=0`, `PF_WS_SHARE=0`).
   - **Go/No-Go Gate:** **GO** to 4-start ABBA if `(B)` or `(C)` gains **≥ +3.5% (`≥ +100 tok/s`, ≥ `2,950 tok/s`)**, maintains **`23/23` `exact.py` (`DRAFTS=0`) SHA-256 parity**, and costs **≤ 250 MiB `MemAvailable`**. **NO-GO** (attributing `set1`'s `+11.5%` to `PF_MOE_FP8=1` and dropping `PF_OVERLAP` from top priority) if `(B)` gains **< +2.0% (`< +57 tok/s`)** or drifts any `exact.py` hash.

2. **Test 2 (CPU-First Replay + 22 s Single Calib Run, 0 Full ABBA): `verify_multi` Row-Bucket-`14` Cliff Falsification**
   - **Protocol:** (a) CPU-only: replay `calib-0134-lin2-00d926328b853571.json` + logged `C4`/`C6` traces replacing `V[S,13..15]`'s `+11.2..11.6 ms` cliff with midpoint interpolation (`V[S,14] = V[S,12] + 0.5*(V[S,16]-V[S,12])`) to compute predicted `E(K)/ms` gain on sampled `S=3,4`. (b) If CPU replay passes, add bucket `14` to `rowtab.zig:5` & `graphs.zig:11` and run one `calib_gpu` boot (`~22 s`) to measure real `V[3,14]` and `V[4,14]`.
   - **Go/No-Go Gate:** **GO** to full Spark ABBA if CPU replay predicts **≥ +3.0% `tok/s`** on sampled `S=3,4` **AND** measured `V[4,14] - V[4,12] ≤ 5.5 ms` (proving the cliff was bucket-16 padding). **NO-GO** if measured `V[4,14] - V[4,12] ≥ 9.0 ms` (proving a genuine 48-SM wave-quantization cliff above `R=12`).

---

**Files Inspected:** `todo.md`, `continue.md`, `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md`, `engine/spark_diagnostics.txt`, `scripts/config.sh`, `scripts/nodes.sh`, `docs/research/ab-perf-v1.6.1/compare.json`, `docs/research/profiles/calib-0134-lin2-00d926328b853571.json`, `docs/research/2026-12-22_unvalidated_and_dropped_ideas_index.md`, `docs/research/2026-12-22_research_gap_report.md`, `zig/patches-upstream/{0142,0152,0154}`, `engine/zig/src/sessions/{jobs,store,disk}.zig`, `engine/zig/src/families/deepseek_v41/{calib_gpu,rowtab,graphs,forward_graph,forward_prefill,block,block_index,block_moe,block_wide,block_attn,block_prefill,block_prefill_emit,block_prefill_attn,block_prefill_moe,block_prefill_mhc,round_graph,config,dspark_emit,dspark_slots,engram_gate_fwd,engram_rows_linux,kv/sched,draft/costs,draft/depth,draft/calib}.zig`, `engine/zig/kernels/cuda/{exl3_block/{x3ld,x3ld_epi,dense3}.cu,deepseek_v41/{topk_cuda.cu,attn_split.cuh}}`, `engine/zig/{kernels/cuda/exl3_block/lin2.cu,src/cuda/exl3_block_lin2.zig}`, `engine/zig/src/families/deepseek_v41/grammar_gpu.zig`.
**Confidence:** `0.93` (every root cause, dead-code gate, and calibration cliff verified directly in source and raw campaign diagnostics; performance magnitudes for net-new mechanisms are bounded by LPDDR5X/SM physics pending Test 1 & Test 2).
**Recommended Next Step for Parent:** Execute **Test 1** (5-min env-only isolation of `PF_OVERLAP=2 PF_OVERLAP_SITE=1` and `PF_ROUTER_TC=1` on `#316`) and open the zero-rebuild **`session_cache_check` (`SESSION_DISK_KEEP=2`)** companion PR in parallel, while running **Test 2a** (CPU replay of the `verify_multi` `R=12→13` cliff) before writing any new CUDA kernel.