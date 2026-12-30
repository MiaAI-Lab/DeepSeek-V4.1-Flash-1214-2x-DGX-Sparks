> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Reviewer: google.gemini-4-carbon | Target: docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md | Date: 2026-12-25 -->

# Adversarial Technical Review: `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md`

---

## 1. Technical Accuracy & Error Audit (`§1`, `§2`, `WP-01`..`WP-19`)

Direct verification against `engine/zig/`, `scripts/config.sh`, `todo.md`, and `docs/research/profiles/` uncovered **13 substantive factual, mathematical, or invariant errors** that would mislead an autonomous coding agent or cause data races, OOMs, or guaranteed falsification failures:

1. **`§1:19`, `§2.3:83`, `WP-19A:454`, `§4.1:487` — Misread Mangled C++ Symbols (`K2` vs `M=3..10`):**
   - `docs/research/profiles/2026-12-20_profile_0125_rank0.log:33-39` logs 7 refused symbols `_ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi{3,4,5,6,7,8,10}ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE`.
   - Per `kernels/cuda/exl3_block/x3gm.cu:56,314` (`template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>` and `#define GM_GU3 1, 16, 4, 3, 4`) and `kernels/cuda/exl3_block/x3gm2.cuh:63`, the 3rd template argument `{3,4,5,6,7,8,10}` (7 values because `K2=9` is absent) is **`K2` (`1.5–5.0 bpw`)**, **not** `M=3..10` expert group sizes! `GM_GU3` is a **`BM = NG * 8 = 128`-row 4K-prefill tile** (`NSA=3` stages: `3 * (32,768 + 1,024 * K2) = 98,304 + 3,072 * K2` B dynSMEM + `528` B static = `107,520..129,024 B`), never dispatched at `M=3..10` on 2K prefill.
   - **Stage-0 Gate Bug (`§2.3:83`):** Requiring *"zero refused kernels in `rank0.log`"* on stock `#316` false-fails every PR until `WP-19A` lands (`rank0.log` always emits those 7 info lines at boot).

2. **`WP-01:117,119` — Split-K Counter Race, `Z` Offset Bug, and `redSmem` Misstatement:**
   - `:117` instructs setting `pass = base_m >> 5` (`2 * (N / 128)` counter slots) and offsetting `Z` per pass. In `eng-lin2/zig/kernels/cuda/exl3_block/lin2.cu:277,324`, `linear2_kernel` *already* loops `pass ∈ {0,1}` inside a single 32-row pass. Extending to `M=33..64` runs up to **4** 16-row tiles and **must** index `pass_idx = (base_m >> 4) + pass` (`4 * (N / 128)` slots, matching `lanes2_kernel` at `lin2.cu:113,157`), or `u=0` and `u=1` race on `counters` when `SK > 1` (drafter projections).
   - `Z` (`[SK, M, N]`, `lin2.cu:317,329`) already indexes rows via `m0 = base_m + 16 * pass`; pointer-offsetting `Z` per pass overflows `Z`.
   - `:119` claims `redSmem(WK, M)` caps at `32` rows; `eng-lin2/zig/src/cuda/exl3_block_dense.zig:312-314` (`wk * @min(m, 8) * 128 * 4`) caps at **`RH = 8` rows** (`<= 32 KiB`).

3. **`WP-02:134-138,142-146` — `2×` Shared-Expert Byte Underestimate, Wrong Op Name & Stale Lines:**
   - `config.zig:84-86` is `hc_sinkhorn_iters`/`hc_eps`/`hc_post_alpha`; `hidden=5120`, `shared_experts=1`, `expert_width=2304` live at `src/families/deepseek_v41/config.zig:57,68,70` (TP2 shard `I = 1152` via `block_moe.zig:186`). The op at `src/families/deepseek_v41/block_moe.zig:297` is `tf_dsv41_x3ld_epi_v1.gateup` (not `.gate_up`).
   - `:135` assumes `K2 ≈ 6` (`~3 bpw` → `6.6 MB/layer`, `265 MB/round`). Per `src/families/deepseek_v41/fixtures/dense-k2.txt:10-24,33-495`, backbone shared experts are **`K2 = 10` (`L0..3`, 5.0 bpw = `11.06 MB/layer/rank`) and `K2 = 12` (`L4..39`, 6.0 bpw = `13.27 MB/layer/rank`)** — **1 pass = `522.0 MB/rank`** (`1.97×` larger than claimed), saving **`522 MB/rank` at `M=17..48` and `1,044 MB/rank` at `M=49..64`**.
   - `:146` claims `x3ld_epi` already uses `#341`'s acquire/release everywhere, but `kernels/cuda/exl3_block/x3ld_epi.cu:226-237` (`MODE == 0` `gateup`) still uses plain `__threadfence()` + `atomicAdd` (only `MODE == 1` `:273-298` uses `fence_acq_gpu` / `atomic_add_acq_rel_gpu`). Also `ld_tiles` (`kernels/cuda/exl3_block/x3ld.cu:88-99`) aliases `&red[warp][0][0]` (`x3ld_epi.cu:158`) as per-warp weight SMEM staging.

4. **`WP-03:160,172` — Stale `S=3` Profile Numbers & Automatic `calibConfigId` Invalidation:**
   - `:160` cites `calib-0135-v2-int4.json` (missing `-920feb908aa617df`) and quotes `S=3` `R=12→13` as `61.35 → 72.54 ms (+11.19 ms)`. Actual lines `169-170` are **`61.462 → 72.586 ms (+11.124 ms)`** in `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json:169-170` and **`62.177 → 72.197 ms (+10.020 ms)`** in `docs/research/profiles/calib-0134-v2.json:169-170`.
   - `src/families/deepseek_v41/serve_engine.zig:242-246` already hashes `rowtab.zig.buckets` into `calibConfigId`, so inserting `14` automatically forces fresh calibration. Note `src/families/deepseek_v41/draft/costs.zig:93-106` (`encode`/`decode`) serializes only `[draft, slot, verify...]` and omits `verify_multi`.

5. **`WP-04:188-196` — Incomplete Process-Global Drafter State List:**
   - Beyond `d.cal`, `d.sampled_cal`, and `close()`, `d.agg` (`src/families/deepseek_v41/draft/depth.zig:144`), `chooseDraftWidth`'s `any_sampled` batch OR (`depth.zig:364-369`), `SibCal` (`src/families/deepseek_v41/draft/calib.zig:106`), and adaptive bypass state (`depth.zig:149-155`) also persist across `Depth.reset(slot)` and leak request-order state under `DRAFTS=1`.

6. **`WP-05:208-221` — Wrong Layer Boundary (`L19` vs `L20`), Missing `1.25 MiB` `s.ced.out`, Non-Existent `L43..45`, Short-Turn Gap:**
   - **Wrong layer:** `ced.decoderStart` is **`20`** (`src/families/deepseek_v41/ced.zig:138`). `encoderLayers` (`src/families/deepseek_v41/forward_prefill.zig:211-216`) runs `L0..20` inclusive and stops in `src/families/deepseek_v41/block_prefill.zig:338-347` **after `L20.hc_attn` and `L20`'s KV compressor (`encoderEnd(20)`)** — **not** after Layer 19!
   - **Wrong roles & size:** `ced.roles` (`ced.zig:133-134`, `block_prefill.zig:395-400`) has **5** buffers — `s.ced.x` (`[128, 4*D]` BF16 = `5.00 MiB`), **`s.ced.out` (`[128, D]` BF16 = `1.25 MiB`, omitted by WP-05!)**, and `s.ced.{pre,post,comb}` (`12 KiB`) = **`6.262 MiB/slot`**, already allocated and slot-swapped (`src/families/deepseek_v41/slots.zig:81`).
   - **Wrong layer topology:** Backbone is `L0..39` and the 3 MTP layers are **`L40..42`** (`config.zig:58,74,96`), **never `L43..45`**. Only `L0, L1, L40..42` have `ratio=0` SWA rings (`[256, 576]` + `[256, 8]` u8 at `src/families/deepseek_v41/block_prefill_attn.zig:53-54`); `L20..39` are `ratio=1` MLA/reuse.
   - **Short-turn invariant:** `ced.keep = 127` (`src/families/deepseek_v41/forward_types.zig:7,34`). If an assistant reply is `< 127` tokens, Turn `N+1`'s `tailOf(end)` reaches back into the prompt tail; **both** prompt-tail verify and decode `Batch.keep` must extend `s.ced.*`, and `src/families/deepseek_v41/target.zig:854` (`!(t.own_prefill and t.prompt_tail == .verify)`) is the guard to update.

7. **`WP-06:234-247` & `§4.1:474` — Inverted `-128 MiB/rank` RAM Math & `io_uring` Misattribution:**
   - `DevicePool.stage()` (`src/families/deepseek_v41/kv/device.zig:186-195`) sizes `p.staging` to a single chunk (**`<= 8 MiB/rank`**, `src/sessions/disk.zig:54,278,426`), **not** `128 MiB`! Meanwhile, `Staging.release()` (`src/sessions/lanes.zig:70-76`) currently **unmaps all `16 × 8 MiB = 128 MiB` of `d.staging` when idle**. Permanently pinning `d.staging` via `cuMemHostRegister` at `Disk.init` (`:240`) **decreases** idle `MemAvailable` by **`~120–128 MiB/rank`**, guaranteed to fail `:247`'s `+128 MiB` gate unless buffers are registered only while active or shrunk (e.g., `4 × 8 MiB = 32 MiB`).
   - Pool restores (`disk.zig:380`) use 4 `Lanes` `preadAll` threads, **not** `disk_uring.zig` (which only serves `readIds`, `disk.zig:60`), and `drain()` (`disk.zig:418-428`) chunks writes at `512` pages, causing `> 88` `p.io.synchronize()` stalls.

8. **`WP-07:264-284` — `2.8×` Indexer `IK` Overestimate & `27×` Understated `L20` RoCE Payload:**
   - `index_sources` is at `config.zig:76` (not `:90`). At `200K` tokens (`src/families/deepseek_v41/block_index.zig:91-97`), only **`L20`** (`1` layer) has `200K` keys (`26.4 MB`); `L2, L8, L14` are `ratio=2` (`100K` keys = `13.2 MB/layer`, hitting `184,320` only past **`368,640` tokens**), and `L24, L28, L32, L36` are `.reindex` capped at `2048 × 8 = 16,384` keys (`2.16 MB/layer`). Unique `IK` across all 8 layers is **`74.6 MB`**, not `8 × 26 = 208 MB`.
   - In **7A** (`:265,276`), `L20` also emits `candidate_blocks = 2,048` (`J.mode == 2`, `kernels/cuda/deepseek_v41/topk_cuda.cu:91-99`), costing `2,048 × 8 B = 16 KiB/row` (`20 KiB/row` with top-512 → **`320 KiB/rank` at `R=16`**, not `<= 12 KiB`), and `topk_cuda.cu:98` forces block `(nvis - 1) / 8` to `+INFINITY`, which Rank 0 must not trigger on its lower half!

9. **`WP-08:299-308` — Misdiagnosed `findInside` Miss, `SESSION_MARKS`, and `.tfs` Digests:**
   - On a `400K → 100K` edit of an NVMe-parked session, `Store.findInside` (`src/sessions/store.zig:201`: `pagesFor(e.pos, page) > pagesFor(prompt.len, page)`) currently **returns `null` (0% hit, re-prefilling 100K from 0)** rather than restoring 400K and truncating!
   - `rewindAs`/`rewindOn` (`src/families/deepseek_v41/sessions_gpu.zig:592-636`) **does not need `SESSION_MARKS=1`**: it discards blobs (`want_blobs = false` in `disk.zig:324,360`) and runs `pf.rewind` over `ced.rewindRows = 2,672` tokens (`ced.zig:140`) to deterministically rebuild SWA + `s.ced.*`. And `.tfs` headers **already store per-8-MiB-chunk SHA-256 digests** (`disk.zig:356-358,380`).

10. **`WP-10A:341,351-352` — 8 Indexer Layers Violate the `<= 6` Graph-Split Rule:**
    - All **8** index layers (`L2,8,14,20,24,28,32,36`, `block_index.zig:97`) plus `SHORT_IDX_SKIP` (`<=512`/`<=1024`, `src/families/deepseek_v41/graphs.zig:89-95`) depend on `ctx_bucket`, slicing the backbone into **9** sub-graphs (`> 6` max at `:352`). `WP-10A` must use `cuGraphExecKernelNodeSetParams` (for `ctx > 1024`) rather than sub-graph splitting.

11. **`WP-11B:365` — `bulk_limit = 256` Hurts High-M Decode:**
    - At TP2 (`12` cols/rank, `src/families/deepseek_v41/engram_host.zig:103`), a `2,048`-row cold prefill issues up to `24,576 > 16,384` lookups, whereas `W2`'s `512`/`1,024`-row pieces (`6,144`/`12,288 <= 16,384`) *do* pollute the LRU (`src/families/deepseek_v41/engram_rows_linux.zig:248`). However, `M=32..64` decode windows issue `384..768` lookups, so hardcoding `256` blocks high-M decode caching; pass an explicit `is_prefill` flag or cap at `768`.

12. **`WP-12:386-388` — `0.0%` Draft Hit Rate on Rejected Tokens & Unpredicted Bonus on Full Accept:**
    - `w.taps` finishes right after `L39.hc_attn` (`block_moe.zig:51-57`), before `L39` attn/MoE + `lm_head`. However, if draft `d_{a+1}` (`a < K`) is rejected, the target replacement token `b` satisfies **`b != d_{a+1}` 100% of the time** under greedy and maximal coupling `(p - q)_+`; if all `K` drafts accept (`a == K`), **no `d_{K+1}` was drafted**! Only **DSpark KV-ingest (`dspark_emit.zig:114-129`)** can pre-launch unconditionally unless Round `t` drafts `K + 1` tokens while verifying `K`.

13. **`WP-13B:399,402` & `WP-19C:456` — Physically Impossible / Already Upstream:**
    - **WP-13B (`0.0%` overlap):** `engram_host.zig:60-63,98-118` and `src/families/deepseek_v41/engram_rows.zig:5,25-29` pack **disjoint global row ranges** per rank (`r0of2`: cols `0..11` `[lo_0, hi_0)`; `r1of2`: cols `12..23` `[lo_1, hi_1)`). Rank 1 never holds Rank 0's rows in RAM or NVMe — drop **13B** immediately.
    - **WP-19C (already implemented):** `kernels/cuda/exl3_block/x3ld.cu:24` (`ldg_v4`) already uses `tf_common::ld_nc_evict_first` (`x3ld_epi.cu:270,316` only writes/discards `a.y`). Also note `§2.2:76` rightly cites `tools/ab_bench.py:243-244` (`nvme_written` at `:249`), whereas `todo.md:42` cites non-existent `ab2.py`.

---

## 2. Concrete Expansions to Make It an Extensive Technical Reference

To let an agent implement Tier 1/2 packets zero-shot without source archaeology, add four reference appendices:

1. **Master Model & Memory-Layout Reference Table (`config.zig:53-110`, `kv/layout.zig:10-63`, `ced.zig:133-134`):**
   - **Topology:** `40` backbone layers (`L0..1` SWA `ratio=0`; `L2..19` MLA `ratio=2` with KV sources `L2,8,14`; `L20..39` MLA `ratio=1` with KV source/candidate-source `L20` and `.reindex` `L24,28,32,36`; Engram `L1,14`) + `3` MTP layers (`L40..42`, `dspark_targets={37,38,39}`).
   - **Exact Byte Contracts:** `comp.L` = `584 B/row` (`page=256`), `index_k.L` = `132 B/row` (`1,790 B/tok` replicated, `1,060 B/tok` `KV_SPLIT=1`); SWA ring = `s.L{d}.swa.{v,s}` `[256, 576]` + `[256, 8]` u8; CED ring = `5` roles (`s.ced.{x,out,pre,post,comb}` = `6,565,888 B/slot`); Engram shard = `264 B/row` (`12` cols/rank at TP2).

2. **EXL3 Kernel & Multi-CTA Synchronization Reference (`lin2.cu`, `x3ld.cu`, `x3ld_epi.cu`, `exl3_block_dense.zig`):**
   - **Trellis Geometry:** `bits/weight = K2 / 2`; tile `16 × 128` = `32 * K2` `u32` words (`strips`: `[N/128, K/16, 8, 4*K2]`; `lanes`: `dense3` warp-interleaved).
   - **Bit-Exactness Law:** Each 16-row tile (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) must execute ascending `kt` per warp (`kt0 .. kt0 + per_warp`), warp-ordered `red[WK][RH][128]` FP32 reduction (`w = 0..WK-1`), `fwht128` (`HAD_SCALE = 1/sqrt(128)`), and `f32_kit` rounding (`block.zig:580`).
   - **Multi-CTA Ticket Contracts:** Document `pass_idx = (base_m >> 4) + pass` (`counters` size `8 * (N / 128)`), `Z` layout `[SK, M, N]`, and PTX MCM `atomic_add_acq_rel_gpu` + `fence_acq_gpu` required on *both* `MODE=0` (`x3ld_epi.cu:229`) and `MODE=1` (`:286`).

3. **Zig Struct & Call-Graph Map for Tier 1/2:**
   - **Drafting (`WP-03/04`):** `serve_engine.zig:calibConfigId` → `calib_gpu.zig:v_spec` → `costs.zig:Costs.verifyMsFor` → `joint.zig:allocateWindows` / `depth.zig:{chooseDraftWidth, close, Slot}` → `calib.zig:{Calibration, SibCal}`.
   - **Sessions & CED (`WP-05/06/08`):** `target.zig:854 (releaseNow)` → `batch.zig:{keep, saveTurn}` → `sessions_gpu.zig:{save, findInside, rewindOn}` → `store.zig:{findInside, beginRestore, beginPark}` → `jobs.zig:Runner` → `disk.zig:{writeFile, readFile, drain}` → `kv/device.zig:DevicePool.{read, write, publish}`.

4. **Copy-Pasteable Build/Test/Profile Commands & Failure Playbooks (Honoring `AGENTS.md` `--local` ATC Rule):**
   - Include exact container/host commands: `nvcc -O3 -arch=sm_121a --ptxas-options=-v` (checking `0 bytes spill stores/loads` and `shared + static <= 101376`), `zig build test-exl3-cuda-host test-sessions test-dsv41-kv test-kv-pool test-dsv41-env-host`, `DRY_RUN=1 ./start.sh`, `TF_DSV41_PHASES=1 TF_DSV41_WIN_PROF=1`, and `atc who <file> --json` / `atc claim --local` before upstream work. Add failure playbooks for: (a) `10/23` `exact.py` drift → bisect `--fmad=true` vs ticket ordering; (b) `DRAFTS=1`-only drift → check `Depth.cal` / `calibConfigId`; (c) `CUDA_ERROR_INVALID_VALUE` at launch → missing `allowDynamicShared()` opt-in above `48 KiB` (`exl3_block_dense.zig:289`).

---

## 3. Missing High-Value Work Packets & Cross-Packet Synergies

1. **WP-20 — Mid-M (`M=17..64`) `block_wide.zig` mHC `proj_defer` + Fused Router Grouping (Synergy with `#339` + `WP-01` + `WP-02`):**
   - Once `#339`, `WP-01`, and `WP-02` cut `1.0–1.5 GB/round/rank` of EXL3 weight reads at `M=33..64`, two `M > 16` cliffs in `src/families/deepseek_v41/block_moe.zig:29,197-199,262-274` become exposed: (a) `e.n > wide.cuda_rows (16)` bypasses `0059`'s 40-CTA deferred `proj_coef_kernel` (`block_moe.zig:68`), falling back to `wide.decode`; and (b) `rc[2] != 0` disables in-router grouping (`grouped = false`), adding 40 extra `group_rot_in` / `group` launches per round. Extending `mhc_cuda` + narrow-style fused router grouping to `M=17..64` removes `~80` launches and `[M, 4, D]` stream bounce reads per round.

2. **WP-21 — Unified Multi-Turn `saveTurn` + Markless Prefix Rewind + `K+1` Anchor-Ahead Speculation (`WP-05` + `WP-08` + Fixed `WP-12`):**
   - Combining continuous `L20.hc_attn` `s.ced.*` capture (`WP-05`) with `beginRestorePrefix(..., want_blobs=false)` + `pf.rewind` (`2,672` rows, `WP-08`) handles *both* append-only turns (`0`-rewind `saveTurn`, `<100 ms` TTFT) and `drop_thinking` / edited turns (partial NVMe read + `2,672`-row encoder rewind, zero `SESSION_MARKS=1` overhead). Separately, extending DSpark to emit `K + 1` tokens while target verifies `K` supplies the missing `d_{K+1}` anchor needed to unlock `WP-12` full-draft pre-launch on all-accept rounds (`60–85%` in JSON/code copy).

3. **WP-22 — Eliminating the `64 MiB` `block_index.zig:105,147` `blocked()` Cliff at `>350K` Multi-Row Decode:**
   - At `R=16` and `ctx >= 350K`, `n * nvis * 12 > 64 MiB` (`INDEX_BUDGET_MIB=64`) diverts execution into `block_index.zig:147` (`blocked()`), bypassing `WP-07` (`scoreRows` + `topk_cuda`) and running ungraphed `_keys` + `glue("topk")` + `_block_keys`! Fusing `WP-07C` (`_scores_rM`) with `WP-07B` (`uint16_t` `topk_cuda`) over `4`-row tiles inside the existing `64 MiB` `L.scores` scratch (`0` `i64` `_keys` allocation) extends graphed native `topk_cuda` all the way to `1M` context.

---

## 4. Hardware-Variation Benchmark Registry Recommendations (`docs/research/BENCHMARK_REGISTRY.md`)

Every benchmark entry in `docs/research/BENCHMARK_REGISTRY.md` should record a machine-generated JSON header from **both** Sparks (`<spark0-ip>` head, `<spark1-ip>` worker) before and after each ABBA run:

- **SoC / GPU Clocks, Power & Thermals:** GPU/GR clock, memory clock, TGP draw, `tjoint`/skin temp, and throttle bitmask:
  `nvidia-smi --query-gpu=name,driver_version,vbios_version,pstate,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv` and `cat /sys/class/thermal/thermal_zone*/temp`.
- **Grace CPU, Unified LPDDR5X & `spark-attic` Carveout:** Kernel/OS (`uname -rv`), CPU governor (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`), `MemAvailable`/`AnonHugePages`/`Dirty` (`grep -E 'MemTotal|MemAvailable|Dirty|Writeback|AnonHugePages' /proc/meminfo`), THP mode (`cat /sys/kernel/mm/transparent_hugepage/enabled`), `spark-attic` (`cat /run/spark-attic/status.json`), and ECC/retired pages (`nvidia-smi -q -d ECC,PAGE_RETIREMENT`).
- **TLC NVMe Health, Free Space & Write-Cliff State:** Model/FW, free GiB (`df -BG / "$SESSIONS_DIR"`), orphaned `<compat>/rank*` count (`du -sh "$SESSIONS_DIR"/*`), APST state, SMART wear/throttling (`sudo nvme smart-log /dev/nvme0n1 -o json`), `/proc/diskstats` sectors written, and last `fstrim` timestamp (`systemctl status fstrim.timer`).
- **Dual ConnectX-7 RoCE Fabric:** HCA FW/rate/link (`ibstat`), MTU/pause/PFC/ECN/out-of-sequence/CNP counters (`ethtool -S <ifname> | grep -E 'rx_out_of_buffer|oob|pause|pfc|cnp|retrans'`), GID index & DSCP/ToS (`mlx5_0`/`mlx5_1`).
- **Software, Container & Calibration Provenance:** `TF_REF`, patch list SHA-256 (`image_hash` from `scripts/config.sh:83-89`), `docker inspect --format '{{.Id}} {{json .Config.Env}}' dsv41-1017-exl3-tf` on **both** ranks, `nvcc --version`, active `/cache/calib/calib-*.json` `meta.shape.id` (`calibConfigId`), and `rank0.log` refused-kernel / graph-eviction counts.

---

### Summary Metadata
- **Files Inspected:** `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md`, `scripts/config.sh`, `scripts/nodes.sh`, `todo.md`, `tools/ab_bench.py`, `docs/research/profiles/{2026-12-20_profile_0125_rank0.log,calib-0134-v2.json,calib-0135-v2-int4-920feb908aa617df.json}`, `engine/zig/{src/cuda/exl3_block_dense.zig,kernels/cuda/exl3_block/lin2.cu,kernels/cuda/exl3_block/linear.cu}`, `engine/zig/{src/core/lanes/json_copy.zig,src/families/deepseek_v41/draft/lookup.zig}`, `engine/zig/src/families/deepseek_v41/grammar_gpu.zig`, `engine/zig/{kernels/cuda/exl3_block/{x3ld.cu,x3ld_epi.cu,x3gm.cu,x3gm2.cuh},kernels/cuda/deepseek_v41/topk_cuda.cu,src/sessions/{disk.zig,disk_uring.zig,jobs.zig,lanes.zig,store.zig},src/families/deepseek_v41/{batch.zig,batch_graph.zig,block.zig,block_attn.zig,block_index.zig,block_moe.zig,block_prefill.zig,block_prefill_attn.zig,block_prefill_moe.zig,calib_gpu.zig,ced.zig,config.zig,dspark_emit.zig,engram_host.zig,engram_io.zig,engram_rows.zig,engram_rows_linux.zig,fixtures/dense-k2.txt,forward_prefill.zig,forward_prefill_glue.zig,forward_types.zig,gm2pf.zig,graphs.zig,rowtab.zig,serve_engine.zig,session_codec.zig,sessions_gpu.zig,target.zig,draft/{calib.zig,costs.zig,depth.zig,joint.zig,twin.zig},kv/{device.zig,layout.zig,sched.zig}}}`.
- **Confidence:** `0.98` (every audited discrepancy was cross-checked directly against live Zig/CUDA/profile files).
- **Recommended Next Step:** Patch the 13 factual/math fixes above (especially dropping impossible `WP-13B` and already-upstream `WP-19C`, fixing `WP-01` counter indexing, `WP-05` `L20`/`s.ced.out` geometry, `WP-06` `d.staging` RAM accounting, `WP-07` `L20`/reindex math, `WP-08` `findInside` + `pf.rewind`, and `WP-19A` `K2`/`GM_GU3` naming) into `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md` and create `docs/research/BENCHMARK_REGISTRY.md` before opening the reference PR.