> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-carbon | Swarm: 2026-12-25_todo_followup_and_frontier | Date: 2026-12-25 -->

### 1. Ranked Fixes & Follow-Ups to Try First (Ordered by Expected Impact ÷ Effort/Risk)

1. **Extract `session_cache_check` with `SESSION_DISK_KEEP=3` (Companion Script PR to `#341`)**
   - **Evidence:** Upstream `v1.6.1` caps only the active `<compat>/rank<r>` directory (`SESSION_DISK_GIB=64`, `scripts/config.sh:141`). Across image/knob upgrades, orphaned directories filled both `/` filesystems to 100%, collapsing TLC NVMe sustained writes from `4.5 GB/s → 35–150 MB/s` and aborting requests `>= 3K` chars with `error.NoSpaceLeft` (`todo.md:21-24`; `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md:520-522,689`).
   - **Root Cause:** `engine/zig/src/sessions/disk.zig:171-176` scopes `Disk.used` strictly inside `{compat[0..8]}/rank{d}`, leaving prior `<compat>` siblings untouched on `start.sh`.
   - **Minimal Fix:** Port `session_cache_check` onto `#316` (`scripts/nodes.sh`, `scripts/config.sh`), defaulting `SESSION_DISK_KEEP=3` (not `2`, avoiding cold-cache eviction when A/B/B/A toggles across base + two test configs; `2026-12-25_unselected_patches_audit_carbon.md:689`).
   - **Verification:** CPU-only: `python3 -I scripts/test_scripts.py` + `DRY_RUN=1 ./start.sh` (0 Spark hours).

2. **Split & Re-Test the Bit-Exact `k-set` Knobs (`GRAPHS_MAX=96`/`PROGRAMS_MAX=256` vs. `PF_OVERLAP=2` Subset + `NCCL_PASSTHROUGH=1`)**
   - **Evidence:** `set1` (`k-set`) jumped `100K` cold prefill from `2,844–2,854 → 3,177 tok/s` (`+11.5%`), then was discarded whole because bundled `PF_MOE_FP8=1` changed `9/23` `exact.py` replies (`todo.md:11-14`; `2026-12-25_unselected_patches_audit_carbon.md:675`). Separately, `ab-perf-v1.6.1/compare.json:3-17` showed a `-1.16%` `100K` cold-read regression (`3,233.6 → 3,196.0 tok/s`) when `NCCL_PASSTHROUGH=1` was omitted (`2026-12-25_unselected_patches_audit_carbon.md:666,676`).
   - **Root Cause:** Two distinct config bottlenecks in `scripts/config.sh`:
     1. `scripts/config.sh:118-119` overrides engine defaults (`max = 48`, `programs_max = 128` in `engine/zig/src/families/deepseek_v41/graphs.zig:55-56`) **downward** to `GRAPHS_MAX=24` / `PROGRAMS_MAX=64`. Because `ROUND_GRAPH=1` (`scripts/config.sh:210`) sets `Settings{ .split = true, .gate = true }` (`engine/zig/src/families/deepseek_v41/round_graph.zig:17-19,67-68`), every window captures **two** graphs (`part = 1, 2` at `engine/zig/src/families/deepseek_v41/batch.zig:295-302`). Thus `GRAPHS_MAX=24` holds only **12 `(rows, ctx)` pairs** — completely filled during boot calibration (`ctx=0`), guaranteeing mid-serving graph eviction/recapture jitter (`80` graphs needed in serving).
     2. `scripts/config.sh:190-193` defaults `PF_OVERLAP=0`, `PF_OVERLAP_SITE=0`, `PF_WS_SHARE=0`, disabling the bit-exact 2-piece side-stream all-gather overlap in `engine/zig/src/families/deepseek_v41/block_prefill.zig:81-116`.
   - **Minimal Fix:** Raise `GRAPHS_MAX=96` and `PROGRAMS_MAX=256` (`scripts/config.sh:118-119`), and isolate `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1` (+ `NCCL_PASSTHROUGH=1`) without `PF_MOE_FP8`.
   - **Verification:** Falsification Gate 2 first (§5), then 4-start ABBA on `#316` checking `exact.py` (`23/23` `DRAFTS=0` & `1`), `100K`/`200K` cold read, `W1`/`W2`, and `MemAvailable` after `needle.py`.

3. **Close Verification Gaps on Open PRs `#341`, `#339`, and `#331`**
   - **Evidence:** PR `#341` (`0152`–`0155`) was host-tested only (`continue.md:19`); PR `#339` (`0151` `lin2`) dropped its `calibConfigId` bump (`cba10ee`) after stale-vs-fresh `calib` caused `11/23` `DRAFTS=1` divergence (`2026-12-25_unselected_patches_audit_carbon.md:28-31`); PR `#331`'s live description still contains a stale `DRAFTS=0` disclaimer (`2026-12-25_unselected_patches_audit_carbon.md:579`).
   - **Root Cause & Catch:** In `engine/0155-core-0155-prefill-owe-alone-and-runfinals-billing.patch:127`, `Settings.owe_alone` defaults to `true` in Zig to preserve `sched_test.zig` goldens while relying on `scripts/config.sh` (`PREFILL_OWE_ALONE=0`) to fix the 8-second solo-reader freeze (`W10`). Direct CLI/benchmark invocations bypassing `config.sh` still suffer phantom debt unless `PREFILL_OWE_ALONE=0` is exported.
   - **Minimal Fix:** Push updated PR `#331` body; run one combined live Spark smoke + `exact.py` (`DRAFTS=1` & `0`) on `#339` and `#341` (`W10` reader + `prompt_memo` hit counter under `VISION=1`).
   - **Verification:** Single Spark boot per PR image (`23/23` `exact.py`, `validate.py`, `toolcheck.py`, `needle.py`, `W10`).

4. **Test `PREFILL_DECODE_ROWS=1024` Jointly With `#341` (`0155`) + `0157` Part A (`PREFILL_CARRY_S=0.5..1.0`) — Not Alone**
   - **Evidence:** `PREFILL_DECODE_ROWS=1024` cut `W2` 20K TTFT beside active writers by `-15.9%` (`20.8 → 17.5 s`), but without `CARRY_S` collapsed `W7` writer speed to `18%` (`CARRY_S=1` + `0153` restored it to `47–51%`; `2026-12-25_unselected_patches_audit_carbon.md:595-598`).
   - **Root Cause:** At `decode_rows = 1024` and `short = 512` (`zig/patches-upstream/0157-core-0157-let-a-prompt-s-debt-outlive-it-and-owe-nothing-for-a-read-beside.patch:57,95,113`), a 1,500-token turn runs as `1024` + `476` (`<= 512` `short` bypass) and zeroes `f.debt` on completion (`Fairness.after`), starving decoders unless `carry_s > 0` holds back consecutive short turns and `0155:35` bills `runFinals` (~60 ms) to `piece_s`.
   - **Minimal Fix:** Pair `PREFILL_DECODE_ROWS=1024` with `#341` (`0155`) + `PREFILL_CARRY_S=0.5`.
   - **Verification:** 4-start ABBA on `#316 + #341` measuring `W1`, `W2`, `W7` (writer share & turn TTFT), and `W10`.

5. **Unblock `0152` + `0154` (`SESSION_ASYNC=1` + `settleFor`) via Single-Thread Priority Dequeue (Do NOT Use Two Threads)**
   - **Evidence:** `SESSION_ASYNC=1` cut 200K eviction stalls `-55%` to `-61%` (`780–870 → 304–352 ms`), but caused a `9–11 s` restore stall on `w1` vs `1.5 s` on `s1` (`todo.md:37-42`; `2026-12-25_unselected_patches_audit_carbon.md:541-555`).
   - **Root Cause:** `engine/zig/src/sessions/jobs.zig:83-84,135-140` (`Runner.loop`) drains a strict FIFO queue where up to `most_parks = 4` (`zig/patches-upstream/0152-...patch:158`) `700 MB` `.park` + `fdatasync` jobs head-of-line block foreground `.restore` jobs; meanwhile repo `0152:51` lacks the `#316` `findInside`/`resumeHit` guard for `e.extra.job != null`.
   - **Minimal Fix:** Keep **one** `Runner` thread (see §3.1 for why two threads race `DevicePool`), scan `r.queue.items[r.head..]` in `jobs.zig:136-139` to pop any `.restore` job ahead of unstarted `.park` jobs, include the `wt/sess` `0149` `findInside` guard, and pass `peer_shell` to `nvme_settled()` in `ab_bench.py`.
   - **Verification:** `zig build test-sessions` + 2-start `W8` ABBA with `200K`/`400K` evictions reporting `p50`/`p95`/`max`.

---

### 2. Net-New / Unexplored Performance Directions

**Distilled Empirical Physics on 2× GB10 Sparks:**
Metrics moved **only** when patches cut multi-hundred-MB LPDDR5X weight/KV traffic (`#339` `lin2`: `-33..50%` dense reads at `M=48/64` → `+16.6%` `C4/copy`), eliminated host-CPU bottlenecks or GPU→CPU sync stalls (`#334` `takeDevice`: `-9.3%` `ms/rd`; `#331` chat memo: `-45%` TTFT at `400K+500`), added zero-GPU-cost exact drafting (`#338` `JsonCopy`: `+38–39%`), or hid multi-MB NCCL prefill collectives (`PF_OVERLAP=2`). Conversely, decode RoCE micro-tweaks (`0141`, `0143`, `0159`, `0160`), `--fmad=true` FP32 rewrites (`0137`: `10/23` greedy drift, `0.0 ms` at `R=1`), PDL chains (`0147`), CPU Engram helpers hidden behind `PREFETCH_AHEAD=1` (`0158`: `+29%` `SQPOLL` decode regression), permanent-VRAM INT4 draft heads (`0149`: `0.15 ms` for `177.5 MiB/rank`), and cliffy `verify_multi` tables (`0144`: `-3..6%` `C4/C6` prose) consistently yielded `0.0 ms` or regressions.

1. **[Completely New] Extend `lin2.cu`'s `linear2_kernel` to `M = 33..64` (`multiTile`) for `lm_head` (`head`)**
   - **Code Anchor:** `engine/zig/src/cuda/exl3_block_dense.zig:358-361` vs. `:438-441`; `engine/zig/kernels/cuda/exl3_block/lin2.cu:193-344`; `engine/zig/src/families/deepseek_v41/block_moe.zig:409`; `engine/zig/src/families/deepseek_v41/fixtures/dense-k2.txt:496`.
   - **Mechanism:** PR `#339` (`0151`) upgraded `lanesLinearRaw` (`:438`) from `twoTile(M)` (`17..32`) to `lin2.multiTile(M)` (`17..64`), but left `Ops.linear` (`:359`) gated on `twoTile(M)`. Yet `head` (`5,120 × 64,640`/rank @ `K2=12` = **`248.2 MB`/rank**) dispatches via `e.upstreamKit("head")` → `Ops.linear` (`linear.cu:159`), looping `m0 += 16` (**3 passes at `M=48`, 4 passes = `992.9 MB`/rank at `M=64`**). Wrapping `linear2_kernel` (`lin2.cu:219-344`) in the identical `for (int base_m = 0; base_m < M; base_m += 32)` loop cuts `248–496 MB`/rank of pure LPDDR5X reads (`~1.2–2.3 ms`/round on `C4/C6` copy & burst verify) with 0 B RAM and 100% bit-exactness (`counters` already allocates `8 * (N / 128)` at `block.zig:598`).

2. **[New Root-Cause + Revived Untested `D10`] Fix Stock `#316`'s `C=3..4` Sampled (`T>0`) `R=12→13` Cliff via `R=14` Row Bucket & `calib_gpu.zig` Sampling**
   - **Code Anchor:** `engine/zig/src/families/deepseek_v41/calib_gpu.zig:292-293,469-470`; `engine/zig/src/families/deepseek_v41/draft/costs.zig:78-88`; `engine/zig/src/families/deepseek_v41/rowtab.zig:5`; `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json:169-191`.
   - **Mechanism:** In untouched `#316`, `verifyMsFor(w, r, true)` (`costs.zig:87`) **already** consults `verify_multi` for `T > 0` (`95%` of production thinking traffic!). Because `v_spec` (`calib_gpu.zig:292-293`) omits `r = 13..15` and `bucket_verify` (`:469-470`) back-fills `R=13..15` from `R=16` (`74.60 ms` vs. `62.77 ms` at `R=12`), stock `#316` inflicts a `+11.83 ms` (`S=4`) / `+11.12 ms` (`S=3`) single-row cliff at `R=12→13`, pinning `base` `C4/prose_topp` to `K_avg = 1.44–1.60` (`R_avg = 9.8–10.4`) vs. `C4/prose_greedy`'s `K_avg = 2.21–2.36` (`engine/spark_diagnostics.txt:72-73,80-81`). Adding `14` to `rowtab.buckets` (`rowtab.zig:5`, `graphs.zig:11`) and `{.s=3,.r=14}, {.s=4,.r=14}` to `v_spec` splits the `12..16` gap in hardware and pricing, targeting `+4–8%` `C=3..4` sampled `tok/s`.

3. **[Revived Untested `S8`, Re-Designed for Unified LPDDR5X] Zero-Bounce Registered `Disk.Staging` + Pipelined Async KV Restore/Park**
   - **Code Anchor:** `engine/zig/src/sessions/lanes.zig:46-55`; `engine/zig/src/sessions/disk.zig:275-282,375-396`; `engine/zig/src/families/deepseek_v41/kv/device.zig:186-228`.
   - **Mechanism:** Never tried in `0136..0160`. Restoring a 400K session (`~700 MB`/rank) currently reads `O_DIRECT` into unpinned `d.staging`, hashes SHA-256 on Grace CPU (`7.6 GB/s` CPU read BW; `docs/research/2026-12-22_research_gap_report.md:261`), `@memcpy`s into `p.staging`, issues `cuMemcpyHtoDAsync`, and executes **`p.io.synchronize()` on every 8 MiB chunk** (`device.zig:227`, ~88 serial sync stalls!). Registering `d.staging`'s `16 × 8 MiB` buffers once via `cuMemHostRegister` eliminates `p.staging` (`-128 MiB`/rank transient RAM), deletes the CPU `@memcpy`, and lets `DevicePool.write` enqueue async copies directly from `d.staging[i]` on `p.io` using per-buffer `cuda.Event` completion before `d.staging.put()`, syncing once in `publish()` (`device.zig:252`). Cuts `>128K` session-switch latency ~40–55% even with `SESSION_ASYNC=0`.

4. **[Completely New] Per-Slot Online Draft Calibration Isolation (`Depth.cal` / `sampled_cal`)**
   - **Code Anchor:** `engine/zig/src/families/deepseek_v41/draft/depth.zig:139-140,195-197`; `engine/zig/src/families/deepseek_v41/draft/calib.zig:25-33,88-102`.
   - **Mechanism:** `spark_diagnostics.txt:1-19` revealed that `d.cal` and `d.sampled_cal` (`group_kept[g][b]`) are process-global and never cleared in `Depth.reset(slot)` (`depth.zig:195`). After a high-acceptance JSON/code copy turn (`acc ~ 0.97`), inflated `factor(j)` and `marginFactor` persist for `~90+` rounds (`0.97^90 ≈ 0.06`), causing the subsequent `<think>` reasoning turn (`acc ~ 0.62`) to systematically over-draft (`K` too deep, wasting verify rows) and making `DRAFTS=1` non-deterministic across request orderings. Moving `Calibration` into per-slot `Slot` state (initialized from neutral priors on `Depth.reset(slot)`) eliminates cross-request verify-row waste and restores per-request reproducibility.

---

### 3. Where I Disagree With Current Repo Consensus

1. **`todo.md:40`'s "Or Two Worker Threads" Suggestion for `0152`+`0154` Would Cause an Unsynchronized CUDA/Memory Race and Staging Deadlock**
   - `todo.md:40` proposes fixing `Runner` HOL blocking (`sessions/jobs.zig:82-145`) via *"separate priority/restore vs background-park queues (or two worker threads)"*.
   - **Counter-evidence:** Two concurrent worker threads running `.park` (`disk.zig:278` → `DevicePool.read` at `engine/zig/src/families/deepseek_v41/kv/device.zig:197-212`) and `.restore` (`disk.zig:395` → `DevicePool.write` at `device.zig:214-228`) both call `DevicePool.stage(len)` (`device.zig:186-195`) with **zero mutex**, simultaneously freeing/reallocating `p.staging` and racing on `p.io: cuda.Stream`! Furthermore, `readFile` (`disk.zig:371`) claims `window = d.staging.count - 1 = 15` of the 16 shared `Staging` buffers (`lanes.zig:46-55`), starving/contending with in-flight `writeFile` chunks and triggering TLC NVMe read-under-`fdatasync` latency collapse (`disk.zig:291`). `Runner` **must** remain single-threaded with priority `.restore` dequeue ahead of unstarted `.park` jobs.

2. **Carbon Audit (`2026-12-25_unselected_patches_audit_carbon.md:297,309,332,417`) Misread `C4/prose_topp` as an Unbroken Control and Inverted `ROUND_GRAPH=1` Semantics**
   - Carbon (`:297,309`) treated `C4/prose_topp` (`tok/rd = 2.01–2.12`, `K_avg = 1.44`, `R_avg = 9.8`) as a healthy control proving `0144`'s greedy regression. In reality, `C4/prose_topp` stayed flat in `0144` **only because stock `#316` (`draft/costs.zig:87`) was already routing `(w=4, sampled=true)` into the broken `R=12→13` `+11.83 ms` `verify_multi[3]` cliff** (`calib-0135:187-191`), depressing `C=4` sampled throughput by ~5–7% in baseline `#316`!
   - Carbon (`:332,417`) also asserted `b.rg.split == false` under default `ROUND_GRAPH=1` (`scripts/config.sh:210`). `engine/zig/src/families/deepseek_v41/round_graph.zig:17-19,67-68` explicitly proves `TF_DSV41_ROUND_GRAPH="1"` sets `split = true` (`bits & 1 != 0`), doubling graph-cache occupancy (`part = 1, 2` at `batch.zig:300`) so `GRAPHS_MAX=24` holds only **12** `(rows, ctx)` pairs, not 24.

3. **`todo.md:16-19,49-51` Wrongly Tests `PREFILL_DECODE_ROWS=1024` Alone While Deferring `0157` Part A (`PREFILL_CARRY_S`)**
   - Testing `PREFILL_DECODE_ROWS=1024` on `#316` without `#341` (`0155`) and `PREFILL_CARRY_S > 0` is guaranteed to reproduce the known `41% → 18%` `W7` writer starvation (`zig/patches-upstream/0157-...patch:174-187`; `2026-12-25_unselected_patches_audit_carbon.md:595-598`) because 1,500-token turns split into `1024 + 476` (`476 <= short=512`), forgiving 100% of debt at turn end. They are a coupled mechanism and must be A/B'd together.

---

### 4. Two Architecture-Specific Wildcard Mechanisms

1. **Dual-Spark Cooperative Indexer Scoring Over Replicated `index_k` (`12 KiB` RoCE Top-K Merge at `>128K` Context)**
   - **Hardware/Model Exploitation:** Under `KV_SPLIT=0` (`scripts/config.sh:121`), `index_k` (`132 B/tok` FP8+scale across `L2/L8/L14` ratio-2 and `L20` ratio-1; `engine/zig/src/families/deepseek_v41/kv/layout.zig:18,62,103-107`) is **100% replicated** on both Sparks, and both GPUs redundantly scan all `nk` keys in `_scores_b` + `topk` (`block_index.zig:96-110`), spilling past `topk_max_ept = 45` (`184,320` keys, `:11`) into Triton `_dtopk` above `184K` (`L20`) / `368K` (`L2/8/14`).
   - **Mechanism:** Keep `index_k` replicated (zero `KV_SPLIT` KV-gather cost, zero session format change), partition key scoring `[0, nk/2)` on Rank 0 and `[nk/2, nk)` on Rank 1, exchange local top-512 (`+` `L20` half-block maxima = `<= 12 KiB`) over the idle CX-7 RoCE mailbox (`~1.5 µs` wire time), and merge deterministically. Halves long-context indexer DRAM traffic on both 273 GB/s buses and doubles native `topk_cuda` reach from **`184K → 368K` tokens** (100% bit-exact).

2. **CED Layer-19 `128`-Row Ring Capture Enabling Turn-End `saveTurn` Under `PREFILL_MODE=replay`**
   - **Hardware/Model Exploitation:** DeepSeek-V4.1-Flash's CED architecture (`engine/zig/src/families/deepseek_v41/ced.zig:14-17,22-30,134-140`) separates ratio-2 MLA encoder layers `0..19` (including both NVMe Engram layers `L1` & `L14`) from `window=128` SWA/ratio-1 decoder layers `20..39` + DSpark `43..45`. Today, `replay` sessions snapshot **prompts only** (`sessions_gpu.zig:447-470`): every multi-turn chat discards all generated assistant `<think>...</think>` + tool-call KV at turn end (`target.zig:854-858`, `ced.zig:14`), re-prefilling thousands of assistant tokens on the next turn!
   - **Mechanism:** `Batch.keep` (`batch.zig:352-358`) already commits exact `comp`/`index_k` pages for `L2, L8, L14, L20` and updates `L20..39` + `L43..45` 128-row rings during decode. Recording only Layer 19's `[128, 4D]` boundary streams + mHC coeffs (`s.ced.*`, `~5.0 MiB`/slot in unified LPDDR5X; `ced.zig:134`) for the last `128` decoded tokens makes turn-end `saveTurn` (`batch.zig:420`) a valid `ced.tag` resume point — turning 4,000-token reasoning follow-ups into `<100 ms` incremental appends.

---

### 5. Top 2 Cheapest Decisive Falsification Tests

1. **CPU-Only `joint.allocateWindows` Replay of Stock `#316` `C=4` Sampled `R=12→13` Cliff (`0` GPU Hours, ~15 min)**
   - **Setup:** Write a 40-line Zig host test in `draft/cost_table_test.zig` loading `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json:175-192` (`verify_multi[3]`: `62.766 ms` at `R=12` → `74.599 ms` at `R=13`) vs. an `R=14`-bucketed linear curve (`R=12..16`: `62.77, 65.84, 68.91, 71.98, 75.05 ms`), sweeping `joint.allocateWindows(..., windows=4, is_sampled=true, ...)` (`engine/zig/src/families/deepseek_v41/draft/joint.zig:73-103`) over empirical `C4/prose_topp` survival curves (`q_0 ∈ [0.65, 0.82]`, decay `0.75/step`).
   - **Explicit Go/No-Go Gate:** **GO** (implement `R=14` bucket + `v_spec` `{s=3..4, r=14}`) if modeled `E[tokens] / (verifyMs + draftMs)` improves **`>= +3.0%`** and mean `R_avg` unpins from `<= 10.5` to `>= 12.5`. **NO-GO** if modeled throughput gain is **`< +1.5%`**.

2. **2-Boot Zero-Rebuild Config Isolation of `GRAPHS_MAX=96` vs. `PF_OVERLAP=2` Subset (`~25 min` on Sparks, Before Any 4-Start ABBA)**
   - **Setup:** Using the existing `#316 + #334` image (0 builds):
     - **Boot A:** `GRAPHS_MAX=96 PROGRAMS_MAX=256` alone → run `W1 + W2 + needle.py`, inspect `programs: eviction` (`graphs.zig:148`) / `row graphs: capture` (`batch.zig:309`) logs and `MemAvailable`.
     - **Boot B:** Add `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1 NCCL_PASSTHROUGH=1` (`PF_MOE_FP8=0`) → run `exact.py` (`DRAFTS=0` & `1`) + `2× 100K` cold read (`A/A` noise floor is `0.52%`, `ab-perf-v1.6.1/compare.json:15`).
   - **Explicit Go/No-Go Gate:**
     - `GRAPHS_MAX=96`: **GO** if post-warmup `programs: eviction == 0` AND post-`needle.py` `MemAvailable >= 5.5 GiB` on both Sparks (`FLOOR_GIB=3.5`, `scripts/config.sh:284`); **NO-GO** (drop to `64`) if `MemAvailable < 5.5 GiB`.
     - `PF_OVERLAP=2` subset: **GO** to 4-start ABBA only if `exact.py` passes **`23/23`** bit-exact AND `100K` cold read achieves **`>= 2,935 tok/s` (`>= +3.0%` over `2,850 tok/s`)**; **NO-GO** if `< +2.0%` (proving `PF_MOE_FP8=1` caused `set1`'s entire `+11.5%` jump).

---

### Atlas Research Summary

- **Key Findings (`path:line`):**
  - `scripts/config.sh:118-119,210` + `engine/zig/src/families/deepseek_v41/round_graph.zig:17-19,67-68` + `batch.zig:295-302`: `ROUND_GRAPH=1` enables `split = true` (2 graphs per `(rows, ctx)`), so `GRAPHS_MAX=24` holds only 12 pairs (contrary to `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md:332,417`).
  - `engine/zig/src/cuda/exl3_block_dense.zig:359` + `lin2.cu:193-344` + `engine/zig/src/families/deepseek_v41/block_moe.zig:409`: PR `#339` (`0151`) left `Ops.linear` (`head` = `248.2 MB`/rank @ `K2=12`, `fixtures/dense-k2.txt:496`) on `twoTile(M)` (`17..32`), causing 3–4× weight re-reads at `M=33..64`.
  - `engine/zig/src/families/deepseek_v41/draft/costs.zig:87` + `calib_gpu.zig:292-293,469-470` + `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json:187-191`: Stock `#316` already routes `C=4` sampled (`T>0`) traffic into the `+11.83 ms` `R=12→13` `verify_multi[3]` cliff, explaining `C4/prose_topp`'s depressed `K_avg = 1.44` (`spark_diagnostics.txt:73,81`).
  - `engine/zig/src/families/deepseek_v41/kv/device.zig:40-44,186-228` + `sessions/jobs.zig:82-145` + `sessions/disk.zig:268-291,371-396`: `DevicePool.stage()` and `p.io` are unsynchronized single-instance state (making `todo.md:40`'s two-thread suggestion a data race) and synchronize synchronously per 8 MiB chunk.
  - `engine/zig/src/families/deepseek_v41/draft/depth.zig:139-140,195-197` + `draft/calib.zig:25-33`: Process-global `d.cal`/`sampled_cal` persist across requests, over-allocating verify rows when reasoning turns follow copy bursts.
- **Files Inspected:** `todo.md`, `continue.md`, `scripts/config.sh`, `scripts/nodes.sh`, `docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md`, `engine/spark_diagnostics.txt`, `docs/research/ab-perf-v1.6.1/compare.json`, `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json`, `docs/research/2026-12-22_unvalidated_and_dropped_ideas_index.md`, `docs/research/2026-12-22_research_gap_report.md`, `zig/patches-upstream/0141..0160`, `/tmp/dsv41-up/pr-fixes4.md`, `engine/0150..0155`, `engine/zig/{src/cuda/exl3_block_dense.zig,src/cuda/exl3_block_lin2.zig,kernels/cuda/exl3_block/lin2.cu}`, `engine/zig/src/families/deepseek_v41/grammar_gpu.zig`, and `engine/zig/{src/sessions/jobs.zig,src/sessions/disk.zig,src/sessions/disk_pages.zig,src/sessions/lanes.zig,src/cuda/exl3_block_dense.zig,src/cuda/exl3_block_lin2.zig,src/families/deepseek_v41/{calib_gpu.zig,rowtab.zig,round_graph.zig,graphs.zig,batch.zig,batch_graph.zig,block.zig,block_moe.zig,block_wide.zig,block_prefill.zig,block_index.zig,ced.zig,forward_prefill_finish.zig,target.zig,sessions_gpu.zig,dspark_emit.zig,engram_rows_linux.zig,engram_gate_fwd.zig,engram_inplace.zig,kernels_replay_experts.zig,fixtures/dense-k2.txt,kv/device.zig,kv/layout.zig,draft/costs.zig,draft/joint.zig,draft/calib.zig,draft/depth.zig,draft/lanes.zig},kernels/cuda/exl3_block/{linear.cu,x3ld.cu,x3ld_epi.cu}}`.
- **Confidence:** `0.95`
- **Next Step for Parent:** Run the $0 CPU `joint.allocateWindows` falsification replay (§5.1) alongside extracting the `SESSION_DISK_KEEP=3` script PR (§1.1) and executing the 2-boot `GRAPHS_MAX=96` / `PF_OVERLAP=2` isolation gate (§5.2) before committing 4-start Spark ABBA runs.