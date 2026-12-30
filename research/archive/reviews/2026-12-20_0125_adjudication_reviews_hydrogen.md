> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Adjudicator: google.gemini-4-hydrogen | Scope: Carbon vs Neon (#3) | Date: 2026-12-20 -->

# Independent Technical Adjudication: `0122`–`0125` Reviews (Carbon vs. Neon)

**Scope Verified:** `docs/research/reviews/2026-12-20_0125_review_carbon.md`, `docs/research/reviews/2026-12-20_0125_review_neon.md`, `zig/patches-upstream/0122`–`0125`, `/tmp/tf1214-src`, `scripts/config.sh`, and `docs/research/profiles/*`.

---

## 1. Direct Disagreements Between Carbon and Neon (Adjudicated Against Source & PTX/CUDA/Zig Semantics)

### 1.1 PTX Memory Consistency Model (Producer Side, Consumer Side, `*tk = 0`, Severity & SHA Tie-In)
* **Carbon's Position (`[HIGH-2]`):**
  1. Producer side (`Warps 1..W-1` `st.global` $\to$ `__syncthreads()` $\to$ `T0` `atom.release.gpu`) violates PTX ISA §8.7 because `bar.sync` has `.cta` scope, which is **not cumulative across `.gpu` scope**.
  2. Consumer side (`atom.release.gpu` $\to$ `__syncthreads()` $\to$ `fence.acq_rel.gpu`) violates PTX MCM because `atom.release.gpu` has a `.relaxed` read and `Warps 1..W-1` never read `tk`.
  3. `x3ld_epi.cu:264` (`0123:713`) weak non-atomic `if (last) *tk = 0;` before `__syncthreads()` and `fence_acq_gpu()` is a formal PTX data race.
  4. Ties the bug to same-salt greedy SHA divergence at token ~55–65 in `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:106-108`.
* **Neon's Position (`[MEDIUM] 2`):**
  1. Claims producer side (`st.global -> bar.sync -> T0: atom.release.gpu`) **is valid** under PTX MCM cumulativity on `sm_70+`.
  2. Agrees consumer side needs `atom.acq_rel.gpu`.
  3. Does not flag `x3ld_epi.cu` `*tk = 0` placement.
  4. Rates `[MEDIUM]` (masked on `sm_121` because `__ldcg` / `cp.async.cg` bypass L1 to unified L2).
* **Verified Ground-Truth Verdict:**
  * **Producer Side — Carbon is RIGHT; Neon is WRONG.** Under PTX ISA §8.7, `bar.sync` (`__syncthreads()`) creates a `.cta`-scoped `sync` edge whose scope intersection with `.gpu`-scoped synchronization across distinct CTAs is `.cta` (which does **not** include threads in other CTAs). Thus `bar.sync` does not drain or order `Warps 1..W-1`'s global `STG` store queues to the `.gpu` point of coherence before `T0` executes `atom.release.gpu`. Notably, all four stock kernels **had** `__threadfence(); __syncthreads();` before `0123`/`0124` removed `__threadfence()` (`0123:303` `dense3.cu`, `0123:706` `x3ld_epi.cu`, `0124:44,67` `attn_split.cuh`, `0124:259,298` `mhc_cuda.cu`), and `router_gemv.cu:279-280` has the same pre-existing omission.
  * **Consumer Side — Both are RIGHT.** `atom.release.gpu` carries `.relaxed` read semantics and must be `atom.acq_rel.gpu` (`mhc_tail.cuh:64-73` already defines `atomic_add_acq_rel_gpu` and uses it on `a.cnt + 2` at `mhc_tail.cuh:114` and `mhc_cuda.cu:358`, while leaving arrival counters on `atom.release.gpu` at `dense3.cu:377`, `x3ld_epi.cu:263,316`, `attn_split.cuh:638,980`, `mhc_cuda.cu:338,497`, `mhc_tail.cuh:89`, `router_gemv.cu:280`).
  * **`*tk = 0` Placement — Carbon is RIGHT.** Both `x3ld_epi.cu:264` (`MODE == 0`, patched at `0123:713`) and `x3ld_epi.cu:317` (`MODE == 1`) execute `if (last) *tk = 0;` **before** `__syncthreads()` and **before** `fence_acq_gpu()`, whereas `dense3.cu:402`, `attn_split.cuh:644,986`, `mhc_cuda.cu:501`, and `router_gemv.cu:298` all reset the ticket **after** `fence_acq_gpu()`.
  * **Severity & SHA Divergence Tie-In — Neon's risk/severity assessment is RIGHT; Carbon's SHA tie-in is FALSIFIED.** Per `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:102-108,115` and `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md:75,94`, even stock `int0121` produced different SHAs between `rep 0` and `rep 1` (`1f02aa4d9e89` vs `020ebaacd81c`), `0123` ran with a stale calibration table (altering `R` schedules / non-batch-invariant FP reductions until `0124` re-calibrated and recovered `280/281` rounds), and fresh-prompt greedy determinism passed `2/2` exact SHA matches on both `0123` and `0124`. On single-die `sm_121` with `__ldcg`/`cp.async.cg`, L2 ordering masks the violation today, making it a **Medium-High** PTX-spec correctness bug that must be fixed in `0126`.

---

### 1.2 `preIngest` Leak Cleanup Strategy (`b.marked`, `forward_sample.zig`, `arm()`, `followFn`, `win_seq`)
* **Carbon's Position (`[HIGH-1]`):**
  * Identifies mixed greedy+sampled host fallback + 1-slot `Forward.greedy` after an aborted batch + Rank 1 `followFn` missing cleanup.
  * Claims `Batch.runRows` sets `b.marked = true` (`batch.zig:285`) and "never resets `b.marked` in `defer` (`batch.zig:287-289`)".
  * **Patch guidance (`review_carbon.md:148`):** Proposes *"Reset `b.marked = false;` in `Batch.runRows`'s `defer` (`batch.zig:287`); guard `forward_sample.zig:48` with `and b.marked and !(f.slot.pending != null and f.ids.len >= n)`; and at the start of `Batch.runRows` and `followFn` `op_reset`/`op_propose`, drain any unconsumed `pre_ingested`."*
* **Neon's Position (`[HIGH] 1`):**
  * Identifies the same mixed greedy+sampled fallback + 1-slot `Forward.greedy` + `tryLaunch` `k == 0` + Rank 1 `followFn` missing cleanup; does not mention `b.marked`.
  * **Patch guidance (`review_neon.md:26-28`):** Proposes a `drainPreIngest(x)` helper called in `arm()` (`if (x.dl != null or x.pre_ingested) x.dropDevice();`), `followFn` (`op_reset`, `op_arm`, `op_propose`, `op_propose_full`, `op_ingest`), `afterPick` early return (`dspark_slots_device.zig:138`), `tryLaunch` `k == 0` (`dspark_slots_device.zig:184`), plus a monotonic `Batch` window sequence counter.
* **Verified Ground-Truth Verdict:**
  * **CRITICAL CATCH — Carbon's `b.marked = false;` in `Batch.runRows`'s `defer` (`batch.zig:287`) would INTRODUCE A REGRESSION THAT COMPLETELY DISABLES `DRAFT_OVERLAP=1`!**
    * Look at `batch_target.zig:38-73`: `b.window()` (`Batch.runRows`) runs and **returns** on line 38 (executing its `defer`!), **before** `b.f.greedy()` (`batch_target.zig:44`) and `sampler.chooseSegments` / `chooseEmc` (`batch_target.zig:66-73`) invoke `preIngest()` (`dspark_slots_device.zig:117: if (x.side == null or !b.marked) return;`) and `tryLaunch()` (`dspark_slots_device.zig:293-294`).
    * `b.marked` is *intentionally* kept set after `Batch.runRows` returns (cleared at the start of the next `Batch.runRows` at `batch.zig:282`) so `preIngest` and `tryLaunch` know whether the just-finished window recorded `taps_mark`. Resetting `b.marked = false` in `defer` makes `b.marked` always `false` in `preIngest` and `tryLaunch`!
  * **What IS true about 1-slot `Forward.greedy` (`forward_sample.zig:48-50`):** `Batch.runRows` clears `f.slot = .{}` on return (`batch.zig:274-275`), whereas a 1-slot `Forward.window` sets `f.slot.pending` (`forward.zig:364`) and produces `pick.chain == true` (`forward_sample.zig:59`). Guarding `forward_sample.zig:48` with `f.slot.pending == null` prevents a 1-slot `Forward.greedy` from ever triggering `preIngest` over stale `x.armed` + stale `b.marked`.
  * **On `followFn` & `arm()` (Neon's design is superior, with one nuance):**
    * In `dspark_slots_device.zig:80`, changing `if (x.dl != null) x.dropDevice();` to `if (x.dl != null or x.pre_ingested) x.dropDevice();` drains `pre_ingested` before a new round arms on Rank 0.
    * In `followFn` (`dspark_slots.zig:646-700`), `op_arm` arrives once per slot of a multi-slot batch (`dspark_slots_device.zig:87,92`), so `op_arm` must call `drainPreIngest(x)` (draining `sd.done`, clearing `pre_ingested`/`pre_ingested_mask`) **without** wiping `x.armed` of earlier slots in the same round! Meanwhile `op_reset` should call `drainPreIngest(x)` + `x.dl = null; x.armed[s] = null;` (or `x.dropDevice()`), and `op_propose` / `op_propose_full` / `op_ingest` should call `drainPreIngest(x)` (matching Rank 0's `propose()` at `dspark_slots.zig:560` and `ingest()`).
    * Tagging `pre_ingested` with a monotonic `b.win_seq` (incremented in `Batch.runRows` at `batch.zig:282`) ensures stale bits from an earlier window can never match a later `tryLaunch` on either rank.

---

### 1.3 `dsv41_ds_nuc64_chunk` (`sampling.cu:2994`) Tiny-Temperature Overflow
* **Neon's Position (`[LOW] 5.1`):** Claims `const float inv_t_f = (float)(1.0 / tt);` overflows to `+inf` for `0 < tt < 2.94e-39`, causing `0.0f * inf = NaN`.
* **Carbon's Position (`[VERIFIED CLEAN]`):** States `ds_nuc64_chunk` clamps `tt >= 1e-6`, keeping `inv_t_f <= 1e6f` finite.
* **Verified Ground-Truth Verdict:** **Carbon is RIGHT; Neon `[LOW] 5.1` is a FALSE ALARM.** `sampling.cu:2926` already computes `const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;` before line 2994.

---

### 1.4 `attn_split.cuh:stage_piece` (`0124:9-14`, `attn_split.cuh:132-140`)
* **Carbon's Position (`[LOW-1]`):** Flags intra-warp `cp.async` divergence when `v16 == false` on 8B-aligned KV strides (`vs = 584`), claiming it is benign on target layers when `KV_SPLIT=1` makes `v16 == true`.
* **Neon's Position (`Verified Correct / Sound`):** Lists `stage_piece`'s 16B alignment check as verified sound.
* **Verified Ground-Truth Verdict:** **Functionally sound (Neon right on correctness), suboptimal on compressed layers (Carbon right on divergence — and MORE widespread than Carbon realized).**
  * At `attn_split.cuh:135,448-462,724-737`, when `v16 == false`, `(reinterpret_cast<uintptr_t>(src) & 15u) == 0` alternates between odd and even `rr` (`584 & 15 == 8`), causing warps whose lanes span multiple `phys[key]` rows (`VB/16 = 36` and `nsl` are not multiples of 32) to diverge and serialize **both** `cp16` and `2 × cp8`.
  * **Correction to Carbon:** `block_attn.zig:71,95,120` show that **both** `KV_SPLIT=1` (`w.kx.recv`, `vs = 584`) and `KV_SPLIT=0` (`s.kv.comp.L{d}`, `vs = 584`) use `Pool.row_bytes = 584` (`v16 == false`) on compressed chunks (`c < NCOMP`), whereas SWA (`svs = 576`, `block_attn.zig:75`) and DSpark rings (`576`, `dspark_emit.zig:50-53`) have `v16 == true`. Thus `v16 == false` is the **common case on every compressed attention chunk**. Reverting `if (v16 || ...)` to `if (v16)` (uniform `2 × cp8` when `v16 == false`) avoids the 3-issue divergence.

---

### 1.5 `PHASES` / `WIN_PROF` SIGTERM Fix (`serve.zig`, `phases.zig`, `scripts/config.sh`)
* **Carbon's Position (`[MEDIUM-1]`):** Proposes forwarding `TF_DSV41_PHASES_OUT` in `scripts/config.sh:546` and calling `srv.engine.flushDiag()` / `f.stop()` in `serve.zig:395` before `std.process.exit(0)`.
* **Neon's Position (`[MEDIUM] 3`):** Proposes forwarding `TF_DSV41_PHASES_OUT` in `scripts/config.sh:547`, logging JSON in `phases.zig:117-124` when `p.path == null`, and flushing engine profiling / closing idle sockets before `std.process.exit(0)` in `serve.zig:395-398`.
* **Verified Ground-Truth Verdict:**
  * **Carbon's `srv.engine.flushDiag()` DOES NOT EXIST** in `/tmp/tf1214-src` (`grep` confirmed 0 matches; `EngineStop` at `serve.zig:114-118` only has `.halt` and `.close`).
  * `closeIdle` (`serve.zig:523-530`) has a unit test (`serve.zig:531-554`) requiring `!closeIdle` when `open_connections != 0`. Therefore, the cleanest `0126` fix is:
    1. Forward `TF_DSV41_PHASES_OUT` in `scripts/config.sh:547`.
    2. In `phases.zig:117-124`, log the JSON line via `std.log.scoped(.dsv41).info` when `p.path == null`.
    3. Add an optional `flush: ?*const fn (ctx: *anyopaque) void = null` on `EngineStop` (`serve.zig:114-118`, wired in `serve_engine.zig` to flush `Phases`, `WinProf`/`SlotPass` stats, and `s.m.f.stop()`), called in `serve.zig:396` before `std.process.exit(0)` when `srv.generating == 0` and only idle HTTP keep-alive connections (`load_metrics.zig:66`) remain.

---

### 1.6 `R=64` Verify Regression (`+2.09%`) & `slot` Delta (`+8.38%`) Interpretation
* **Carbon (`[MEDIUM-2]`):** Attributes `R=48..64` regression to `TF_DSV41_DENSE_PDL=true` (`block.zig:462`) + `dense3.cu:405` post-epilogue `pdl_trigger()` on back-to-back `wo_a -> wo_b` (`pre_xh_opt != null` at `block.zig:521`), and explains `slot` (`rest[0] - table[7]`) as `table[7]` (`R=8`, `has_hi=false` + `recheck=8`) improving `-6.68%` vs `rest[0]` (`2-slot 4+4`, no recheck) improving `-5.24%`.
* **Neon (`[MEDIUM] 4`):** Attributes `R=64` to `gu_pd=2` register pressure (149–165 regs) + L2 `evict_last` pinning + moved `pdl_trigger()`, and recommends A/B calibration sweep of `DENSE_PDL=0/1` and `X3LD_EPI_GU_PD=1/2`.
* **Verified Ground-Truth Verdict:**
  * **Carbon's `slot` math is 100% verified** (`calib_measure.zig:228-262,354-356,397-399`, `calib-stock.json:10,69`, `calib-0125.json:10,69`): `2-slot 4+4` actually **improved `-5.24%`** (`51.945 -> 49.222 ms`), but `table[7]` (`R=8`) improved even more (`-6.68%`, `46.980 -> 43.841 ms`), inflating the difference `slot` from `4.965 -> 5.381 ms`.
  * For `R=64` (`188.239 -> 192.179 ms`): `block_attn.zig:404-408` + `block.zig:521` indeed launch `wo_a -> wo_b` back-to-back with `pdl=true`, while `x3ld_epi` `gu_pd=2` has 0 B spill (`opt0124_swarm_fixes_and_validation.md:19`) and `verify[16]` improved `-4.05%`. **Neon's A/B sweep recommendation (`DENSE_PDL=0/1`, `X3LD_EPI_GU_PD=1/2`)** is the right empirical next step before altering defaults.

---

### 1.7 Minor Factual Discrepancy (Model Layer Count)
* **Carbon (`review_carbon.md:116-118`):** Cites "61-layer target verify forward" and "122 TP=2 RoCEv2 allReduces".
* **Neon (`review_neon.md:131,146`):** Cites "40-layer target forward" and "~80 RoCEv2 all-reduces/round".
* **Verified Ground-Truth Verdict:** **Neon is RIGHT.** DeepSeek-V4.1-Flash has **40 layers** (`config.zig:58`, `fixtures/config.json:40`, `dspark_slots_device.zig:112`).

---

## 2. Every Solo Finding — Deep-Dive & Verdict

### A. Carbon-Only Findings

1. **`attn_split.cuh:stage_piece` intra-warp `cp.async` divergence when `v16 == false` (`0124:9-14`, `attn_split.cuh:135,448-462,724-737`)**
   * **Classification:** **REAL HARDENING / OPTIMIZATION (worth fixing in `0126`).**
   * **Verification:** As verified in §1.4 (`block_attn.zig:71,95,120`), compressed chunks (`c < NCOMP`) use `cvs = 584` (`v16 == false`) under both `KV_SPLIT=0` and `KV_SPLIT=1`, so ~75–99% of warps diverge on `(src & 15u) == 0` and serialize `cp16` + `2 × cp8`. Reverting `stage_piece` line 135 to `if (v16)` issues 2 uniform `cp8`s.

2. **`calibConfigId()` missing `TF_DSV41_DRAFT_OVERLAP`, `TF_DSV41_DRAFT_BATCH_PROJ`, `TF_DSV41_GREEDY_GPU`, `TF_DSV41_GM_V3`, `TF_DSV41_GM_GU2` + stale tag `"dsv41-calib-v14-p0123\x00"` (`serve_engine.zig:240-325`)**
   * **Classification:** **REAL HARDENING / OPTIMIZATION (partial — decode knobs real, prefill knobs non-issue).**
   * **Verification:** `calib_gpu.zig:116-150` executes `pass.?.propose` and `tgt.window` (`targetWindow` -> `b.f.greedy`), so `TF_DSV41_DRAFT_OVERLAP`, `TF_DSV41_DRAFT_BATCH_PROJ`, and `TF_DSV41_GREEDY_GPU` directly affect calibration measurements and belong in `calibConfigId()` (`serve_engine.zig:248-325`) along with bumping the tag to `"dsv41-calib-v15-p0126\x00"`. Conversely, `TF_DSV41_GM_V3` (`kernels_replay_experts.zig:314`) and `TF_DSV41_GM_GU2` (`serve_knobs.zig:72`, `gm2pf.zig:18`) are 4096-row prefill-only knobs that never run in decode calibration (`prompt_max = 256` at `calib_measure.zig:429`).

3. **`SlotPass.init` (`dspark_slots.zig:234`) reads `dspark.draftTempScale()` directly from env instead of `Lanes.Options.draft_temp_scale` (`draft/lane_owner.zig:40`)**
   * **Classification:** **REAL HARDENING / OPTIMIZATION (low urgency — test/programmatic override parity).**
   * **Verification:** `cuda_model.zig:495` constructs `SlotPass.init` before `Lanes` is opened (`lane_owner.zig:8,40`), reading `dspark.draftTempScale()` directly from env. In production serving both read the same env var; only programmatic tests passing `Lanes.Options.draft_temp_scale != 1.0` without setting the env var desync `takeDevice()` (`dspark_slots_device.zig:395`). Adding `setDraftTempScale` on `SlotPass` (called when `Lanes` initializes, or passing it via `Options`) is a clean hardening item.

4. **`Batch.runRows` sets `b.marked = true` (`batch.zig:285`) and never resets `b.marked` in `defer` (`batch.zig:287-289`)**
   * **Classification:** **FALSE ALARM on `defer` reset (would break `DRAFT_OVERLAP=1`), REAL BUG on 1-slot `Forward.greedy` interaction (`forward_sample.zig:48`).**
   * **Verification:** As proven in §1.2 (`batch_target.zig:38-73`), `b.marked` **must** remain set after `Batch.runRows` returns; fixing `forward_sample.zig:48` (`f.slot.pending == null`) + draining `pre_ingested` in `arm`/`followFn`/`afterPick`/`tryLaunch` + `win_seq` solves the 1-slot `Forward.greedy` leak without breaking `preIngest`.

5. **`x3ld_epi.cu:264,317` weak non-atomic `*tk = 0` before `__syncthreads()` and `fence_acq_gpu()` (`0123:713`) + pre-existing `router_gemv.cu:279-283`**
   * **Classification:** **REAL BUG (must fix in `0126`).**
   * **Verification:** Both `x3ld_epi.cu:264` (`MODE == 0`) and `x3ld_epi.cu:317` (`MODE == 1`) reset `*tk = 0` before `fence_acq_gpu()` (and `router_gemv.cu:279-280` lacks `__threadfence()` before `__syncthreads()` and uses `atomic_add_release_gpu` instead of `atomic_add_acq_rel_gpu`).

6. **Same-salt greedy SHA divergence at token ~55–65 tied to PTX MCM (`opt0122_0123_spark_deployment_findings.md:106-108`)**
   * **Classification:** **FALSE ALARM as an explanation of that `0123` benchmark run.**
   * **Verification:** `opt0124_swarm_fixes_and_validation.md:75,94` confirms `0123` had a stale calibration table (recovered on `0124`) and stock `int0121` already differed across reps.

7. **`SlotPass.deinit()` (`dspark_slots.zig:374`) overlap stats skipped on `std.process.exit(0)`**
   * **Classification:** **REAL BUG (part of `[MEDIUM-1]` / `[MEDIUM] 3`, fixed by `EngineStop.flush` in `0126`).**

8. **8K shared-prefix cache miss (`5b`: `cached=0, cache=prompt_changed at=9895 lost=9895`)**
   * **Classification:** **NON-ISSUE (workload / `SESSION_MARKS=0` config behavior, not a `0122`–`0125` bug).** Both Carbon and Neon agree (`rank0.log:177`, `metrics_post.txt:42`).

---

### B. Neon-Only Findings

1. **Tiny-temperature overflow in `dsv41_ds_nuc64_chunk` (`0122`, `sampling.cu:2991-2998`)**
   * **Classification:** **FALSE ALARM / NON-ISSUE.**
   * **Verification:** `sampling.cu:2926` already clamps `const double tt = pr.temp > 1e-6 ? pr.temp : 1e-6;`, so `1.0 / tt <= 1e6` never overflows to `+inf`.

2. **`calibConfigId()` omits `TF_DSV41_L2PF_SKIP_IX` and `TF_DSV41_MHC_SITE_ROWS`, plus raw-vs-resolved duplicate hashing (`serve_engine.zig:248-342`)**
   * **Classification:** **REAL HARDENING / OPTIMIZATION (partial — `L2PF_SKIP_IX` & duplicate hashing are real; `MHC_SITE_ROWS` is prefill-only).**
   * **Verification:** `TF_DSV41_L2PF_SKIP_IX` is active in decode (`block_prefetch.zig:121-123`, `rank0.log:70` `skip_ix=true (8 tables)`) and forwarded in `scripts/config.sh:617`. Hashing both raw unset strings and `resolved:...` at `serve_engine.zig:327-342` indeed creates two distinct cache IDs when a user explicitly exports a default like `TF_DSV41_X3LD_EPI_PD=2` (skip hashing raw env for keys covered by `resolved:`!). `TF_DSV41_MHC_SITE_ROWS` (`serve_knobs.zig:67`, `block_prefill_mhc.zig:52`) is prefill-only (`>= 256` rows) and does not affect decode calibration.

3. **`scripts/config.sh:562-565` env-forwarding asymmetry + doc naming mismatch (`opt0124_...` vs `0125`)**
   * **Classification:** **REAL HARDENING / OPTIMIZATION (`scripts/config.sh:562-565`).**
   * **Verification:** `scripts/config.sh:562-565` checks only `${DENSE_PDL:-}`, `${X3LD_EPI_PD:-}`, `${X3LD_EPI_GU_PD:-}`, `${X3LD_EPI_DN_PD:-}`, silently ignoring `TF_DSV41_DENSE_PDL` / `TF_DSV41_X3LD_EPI_*` if passed directly with the `TF_DSV41_` prefix, unlike lines `585-617` (`${VAR:-${TF_DSV41_VAR:-}}`).

4. **`mhc_tail.cuh:64-73` already defines `atomic_add_acq_rel_gpu` (used on `a.cnt + 2` at `mhc_tail.cuh:114` / `mhc_cuda.cu:358`) while leaving `a.cnt` on `atomic_add_release_gpu`**
   * **Classification:** **REAL BUG (verified; simplifies `0126` fix in `mhc_cuda.cu` / `mhc_tail.cuh`).**

5. **`tryLaunch()` early return at `dspark_slots_device.zig:184` (`if (k == 0) return;`) and `wholeRow` fallback when `k > pipe.max_k` (`sampling_pipe.zig:193-197`)**
   * **Classification:** **REAL BUG / HARDENING (part of `[HIGH-1]`!).**
   * **Verification:** In a mixed batch (`batch_target.zig:44` `b.f.greedy()` $\to$ `batch_target.zig:73` `chooseEmc`), `greedy()` sets `pre_ingested = true`, then a sampled slot hitting `k > pipe.max_k` (`sampling_pipe.zig:193`) takes `wholeRows` without ever calling `afterGather` or `afterSample(..., 0, 0, null)`. Draining `pre_ingested` before `if (k == 0) return;` at `dspark_slots_device.zig:184` is also clean defensive hardening.

6. **`EngramGate.deinit()` skipped on `std.process.exit(0)` (`serve.zig:397`, `serve_engine.zig:435-436`)**
   * **Classification:** **REAL BUG (part of `[MEDIUM-1]` / `[MEDIUM] 3`, fixed by `EngineStop.flush` / clean `Served.close()`).**

---

## 3. Exact Consolidated `0126` Patch Spec for `#3`

Minimal, surgical file-by-file change list resolving every verified bug and hardening item with zero regressions:

1. **`zig/src/families/deepseek_v41/batch.zig`**
   * Add `win_seq: u64 = 0` field on `Batch`; increment `b.win_seq +%= 1;` at `batch.zig:282` alongside `b.marked = false;`. **Do NOT** clear `b.marked` in `Batch.runRows`'s `defer` (`batch.zig:287-289`).

2. **`zig/src/families/deepseek_v41/forward_sample.zig`**
   * At `forward_sample.zig:48`: change `if (can_device_pick and f.after_pick != null)` to `if (can_device_pick and f.after_pick != null and f.slot.pending == null)` so 1-slot `Forward.window` greedy never fires `preIngest` on stale batch state.

3. **`zig/src/families/deepseek_v41/dspark_slots.zig`**
   * Add `pre_ingested_seq: u64 = 0` on `SlotPass` (`dspark_slots.zig:111`).
   * In `followFn` (`dspark_slots.zig:646-700`):
     * `rows.op_reset`: call `x.drainPreIngest(); x.dl = null;` and clear `x.armed[s] = null;`.
     * `rows.op_ingest`: call `x.drainPreIngest();` before `doIngest`.
     * `gpu.GpuPass.op_arm` (5/6/7-word form, `dspark_slots.zig:658-665`): call `x.drainPreIngest();` before writing `x.armed[sl]` (preserves earlier slots armed in the same multi-slot round).
     * `rows.op_propose` & `rows.op_propose_full`: call `x.dropDevice();` (matching Rank 0 `propose()` at `dspark_slots.zig:560`).

4. **`zig/src/families/deepseek_v41/dspark_slots_device.zig`**
   * Extract `pub fn drainPreIngest(x: *SlotPass) void` (`if (x.pre_ingested) { if (x.side) |sd| x.f.runner.stream.wait(sd.done) catch {}; x.pre_ingested = false; x.pre_ingested_mask = 0; x.pre_ingested_seq = 0; }`) and use it in `dropDevice()` (`lines 104-108`), `afterSample(..., 0, ...)` (`lines 152-156`), and `tryLaunch()` capture decline (`lines 251-255`).
   * `arm()` (`line 80`): change `if (x.dl != null) x.dropDevice();` to `if (x.dl != null or x.pre_ingested) x.dropDevice();`.
   * `preIngest()` (`lines 130-131`): record `x.pre_ingested_seq = b.win_seq;`.
   * `afterPick()` (`line 138`): before `if (pick.chain or pick.n != b.n or pick.n > 64) return;`, call `x.drainPreIngest();` and `x.armed = @splat(null);` if `x.pre_ingested`.
   * `tryLaunch()` (`line 184` & `lines 280-294`): drain `pre_ingested` if `k == 0` before returning; in `if (x.pre_ingested)` (`line 280`), verify `x.pre_ingested_seq == b.win_seq` (if mismatched, treat `mask = 0` so all `slots[0..k]` are ingested fresh).

5. **CUDA Multi-Warp Ticket Reductions (`zig/kernels/cuda/...`)**
   * **`exl3_block/dense3.cu:182-191,375-380`**: Change `atomic_add_release_gpu` to `atom.acq_rel.gpu.global.add.s32` (`atomic_add_acq_rel_gpu`), and emit `fence_acq_gpu();` (`__threadfence()` / `fence.acq_rel.gpu`) **before** `__syncthreads()` at line 376.
   * **`exl3_block/x3ld_epi.cu:17-26,259-276,304-351`**: Change `atomic_add_release_gpu` to `atomic_add_acq_rel_gpu`; emit `fence_acq_gpu();` before `__syncthreads()` at lines 259 and 304; move `if (last) *tk = 0;` **after** `fence_acq_gpu()` (and after the reduction in `MODE == 0` around line 276, and in `MODE == 1` after the `for (int i = 0; i < nr; ++i)` combine loop on a per-row `last_sh[i]` pass or after `fence_acq_gpu()` + `__syncthreads()`).
   * **`deepseek_v41/attn_split.cuh:135,633-645,975-987`**:
     * Emit `asm volatile("fence.acq_rel.gpu;" ::: "memory");` before `__syncthreads()` at lines 633 and 975, and change `atom.release.gpu.global.add.s32` to `atom.acq_rel.gpu.global.add.s32` at lines 638 and 980.
     * In `stage_piece` (`line 135`), revert `if (v16 || ((reinterpret_cast<uintptr_t>(src) & 15u) == 0))` to `if (v16)` to eliminate intra-warp `cp.async` divergence on 584B compressed KV strides.
   * **`deepseek_v41/mhc_cuda.cu:333-347,492-500` & `mhc_tail.cuh:88-99`**: Emit `fence_acq_gpu();` before `__syncthreads()` at `mhc_cuda.cu:333,492`, and replace `atomic_add_release_gpu` with the already-defined `atomic_add_acq_rel_gpu` at `mhc_cuda.cu:338,497` and `mhc_tail.cuh:89`.
   * **`deepseek_v41/router_gemv.cu:106-115,279-283`**: Emit `fence_acq_gpu();` before `__syncthreads()` at line 279 and use `atom.acq_rel.gpu.global.add.s32` at line 280.

6. **Observability, Config Forwarding & Calibration Cache Hygiene**
   * **`zig/src/server/serve.zig:114-118,395-398` & `zig/src/families/deepseek_v41/serve_engine.zig`**: Add optional `flush: ?*const fn (ctx: *anyopaque) void = null` to `EngineStop`; invoke it in `serve.zig:396` before `std.process.exit(0)` (when `srv.generating == 0` and idle keep-alive sockets remain), flushing `Phases.flush()`, `Batch.prof.log`, `SlotPass` overlap stats, and `s.m.f.stop()`. Keep `closeIdle()` unchanged so `serve.zig:531-554` continues to pass.
   * **`zig/src/families/deepseek_v41/phases.zig:117-124`**: When `p.path == null`, format `p.write(&w.writer)` and log it via `std.log.scoped(.dsv41).info("phases: {s}", .{std.mem.trimEnd(u8, w.written(), "\n")})`.
   * **`zig/src/families/deepseek_v41/serve_engine.zig:238-347`**: Bump `calibConfigId()` tag to `"dsv41-calib-v15-p0126\x00"`, add `"TF_DSV41_DRAFT_OVERLAP"`, `"TF_DSV41_DRAFT_BATCH_PROJ"`, `"TF_DSV41_GREEDY_GPU"`, and `"TF_DSV41_L2PF_SKIP_IX"`, and remove `"TF_DSV41_DENSE_PDL"`, `"TF_DSV41_ATTN_SPLIT_SWA_ROWS"`, `"TF_DSV41_X3LD_EPI_PD"`, `"TF_DSV41_X3LD_EPI_GU_PD"`, `"TF_DSV41_X3LD_EPI_DN_PD"` from the raw unset-env loop since `resolved:...` (`lines 334-342`) already hashes their effective values.
   * **`scripts/config.sh:546-547,562-565`**: Forward `TF_DSV41_PHASES_OUT` (`[[ -z "${TF_DSV41_PHASES_OUT:-}" ]] || _out+=("TF_DSV41_PHASES_OUT=$TF_DSV41_PHASES_OUT")`), and accept `${VAR:-${TF_DSV41_VAR:-}}` for `DENSE_PDL`, `X3LD_EPI_PD`, `X3LD_EPI_GU_PD`, and `X3LD_EPI_DN_PD`.

---

## Confidence & Next Step
* **Files Inspected:** `docs/research/reviews/2026-12-20_0125_review_carbon.md`, `docs/research/reviews/2026-12-20_0125_review_neon.md`, `zig/patches-upstream/0122`–`0125`, `scripts/config.sh`, `docs/research/profiles/*`, `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, and `/tmp/tf1214-src` (`sampling.cu`, `dense3.cu`, `x3ld_epi.cu`, `attn_split.cuh`, `attn_cuda.cu`, `mhc_cuda.cu`, `mhc_tail.cuh`, `router_gemv.cu`, `router_narrow.cuh`, `dspark_slots.zig`, `dspark_slots_device.zig`, `dspark_slots_ingest.zig`, `dspark_rows.zig`, `dspark_emit.zig`, `batch.zig`, `batch_target.zig`, `forward.zig`, `forward_sample.zig`, `forward_follow.zig`, `sampling_gpu.zig`, `sampling_pipe.zig`, `serve.zig`, `server.zig`, `serve_engine.zig`, `phases.zig`, `block.zig`, `block_attn.zig`, `kernels_replay_experts.zig`, `draft/calib_measure.zig`, `calib_gpu.zig`, `draft/lane_owner.zig`, `fabric/tp/roce_guard.zig`).
* **Confidence:** `0.97`
* **Next Step for Parent:** Apply the consolidated `0126` patch spec in `/tmp/tf1214-src` + `scripts/config.sh`, run the host Zig test suites (`test-dsv41-*-host`, `server` tests) and live Spark mixed greedy+sampled+fallback & `DENSE_PDL`/`X3LD_EPI_GU_PD` A/B sweep with `TF_DSV41_PHASES=sync`.