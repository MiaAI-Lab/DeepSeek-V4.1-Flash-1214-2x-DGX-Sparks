> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Carbon Adversarial Audit: All Results, Open PRs (#331/#334/#338/#339), and Unselected Local Patches (0136–0160)

Date: 2026-12-25 | Model: google.gemini-4-carbon (3 focused parallel passes: Part 1A, Part 1B, Part 2)
Raw Spark diagnostics extracted to `engine/spark_diagnostics.txt`.

---

# Part 1B: PRs #334, #338, #339 & Patches 0146, 0147, 0149

# Carbon Adversarial Review — Part 1B: `0146`–`0149` Sub-Patch Audit & Re-Validation of PRs #334, #338, #339

- **Date:** 2026-12-25
- **Repository:** `../DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (read-only audit; zero repo files, git branches, PRs, or Spark nodes modified)
- **Upstream Base:** `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` PR [#316](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/316) (`937dbe8`, image `30d4ab4b63af`)
- **Open / Audited PRs:**
  - [#334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) (`perf/topk-device-drafts`, `4f20587`, patch `0148`: `takeDevice` `top_k` retention)
  - [#338](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/338) (`perf/json-copy-lookup`, `4cf1af4`, patch `0150`: `JsonCopy` shadow lookup proposer)
  - [#339](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/339) (`perf/mid-m-lin2-multi-tile`, `5454c4d`, patch `0151`: `lin2` `M = 17..64` multi-tile)

---

## Executive Summary of Highest-Severity Findings

1. **[HIGH — PR #339 (`0151` `lin2`) False Verification Claim in PR Body]:**
   - `/tmp/dsv41-up/pr-0151.md:46` claims: *"20/20 `C4/copy` replies and 20/20 `C4/prose_greedy` replies produce identical SHA-256 hashes to `#316`"*.
   - **Factually false for `C4/prose_greedy`:** While `C4/copy` uses `self.fixed_salt = "fixed-exact-v1"` (`/tmp/dsv41-up/bench_patches.py:203,453`) and genuinely achieved `20/20` identical hashes (`14.19 tok/rd` across all legs), `C4/prose_greedy` uses `self.salt` (`/tmp/dsv41-up/bench_patches.py:202,475`), which is a **fresh random 32-bit hex string per invocation** because `/tmp/dsv41-up/run_up_campaign.sh:161` never passed `--salt`. Furthermore, `bench_patches.py:668` excludes `r.get("group")` rows from its hash-parity printout, and `C4/prose_greedy` had different `tok/rd` (`2.42`, `2.46`, `2.47`, `2.38`) and `acc` (`0.643`, `0.619`, `0.628`, `0.634`) across legs (`engine/spark_diagnostics.txt:72,80,88,96`) and only reaches `M ~ 15` rows anyway. **Must remove `and 20/20 C4/prose_greedy replies` from PR #339's description immediately.**

2. **[HIGH — PR #339 (`0151` `lin2`) `calibConfigId` Bump Is a Net Liability — REMOVE IT]:**
   - Bumping `calibConfigId` (`dsv41-calib-v13-p0070` → `dsv41-calib-v14-lin2-m64` in `engine/0151-dsv41-0151-mid-m-lin2-multi-tile.patch:325`) caused `exact.py` (`DRAFTS=1`) to diverge on **11/23** stable cases (`/tmp/dsv41-up/pr-0151.md:47`) solely because `#316` loaded a 10-day-old cached `PARALLEL=4` table (`calib-zig-a614c9208d9134e6.json`, `verify[16] = 63.075 ms`) while `+0151` measured a fresh table (`calib-zig-7c7035e32624e4ea.json`, `verify[16] = 60.858 ms` — identical to fresh unpatched `base-1-p6-d1` at `60.782 ms`, `spark_diagnostics.txt:134-146`).
   - Upstream has **not** bumped `calibConfigId` for 68 consecutive patches (`0071`–`0138`), including upstream `0123` (`lin2` `17..32`), to avoid forcing a ~40s cold calibration on upgrades.
   - At `PARALLEL=4`, `verify[48]`/`verify[64]` never affect single-stream `bestK` (`slot_rows = 16`) or DSpark (`4 * 6 = 24 <= 32`), and `C4/copy` `tokens/round` (`14.19`) was unchanged (`0.0%`). Dropping the 1-line `serve_engine.zig` hunk restores **23/23 `exact.py` (`DRAFTS=1`) parity**, avoids any `serve_engine.zig` patch proximity/conflict with PR #338 (`0150`), and preserves 100% of the kernel speedup.

3. **[MEDIUM — PR #338 (`0150` `jsoncopy`) Shared-Core `cursor_end` Ephemeral-`tail` Aliasing Hazard in `core/lanes/json_copy.zig`]:**
   - In `engine/zig/src/core/lanes/json_copy.zig:136-153,184-190`, `cursor_ctx_len` is set to `total = history.len + tail.len`.
   - For `dsv41` (`draft/lookup.zig:401`), `tail` is always `&.{}` and `history` is append-only per request, so `dsv41` is **unaffected**.
   - **However**, `json_copy.zig` lives in `zig/src/core/lanes/` and is also called by `SuffixLookup.proposeAfter(history, tail, ...)` (`proposer.zig:289`) where `tail` is an **ephemeral speculative query** (`proposer.zig:37`). If Call 1 locks the cursor with `history.len = 100, tail_A.len = 4` (`cursor_ctx_len = 104`), and `tail_A` is rejected while Call 2 arrives with `history.len = 102, tail_B.len = 3` (`total = 105 > 104`, `delta = 1`), lines 140–145 only verify index `104` (`step = 0..delta`) and **never verify that indices `100..103` still match `tail_A`**, allowing a 1-token coincidence to return a bogus `len = 64` match on diverged context. Guarding cursor lock-on/update with `tail.len == 0` fixes this in 2 lines.

4. **[SOLVED — `0146` GPU Grammar Mask Mystery & `.wall` Phase-Timer Mirage]:**
   - **Zero kernel bug:** `dsv41_grammar_mask` (`glue.cu`) is **100% bit-exact** to CPU `maskRow` (`gram_d0 == base_d0` on **15/15** requests across `GM/1_greedy`, `GM/1_sampled`, and `GM/1_tool`, `spark_diagnostics.txt:1-19`).
   - **Why `gram1 == gram2` (5/5) differed from `base1 == base2` (0/5) on `GM/1_sampled` (`DRAFTS=1`):** Campaign leg composition asymmetry! `base-1-p4-d1` and `base-2-p4-d1` ran `--workloads JC,GM,C4` (`126` rows, `spark_diagnostics.txt:45,47`), warming up process-global online draft confidence & coupled-Gumbel residual margin calibration (`Depth.cal` / `sampled_cal` `m_kept` & `group_kept` in `draft/calib.zig:25-33,96-103`, which **persist across requests** because `Depth.reset(slot)` at `draft/depth.zig:195` only resets `d.slots[slot]`) with 21 high-acceptance `JC` copy requests before `GM`. Meanwhile, `grammar-1-p4-d1` and `grammar-2-p4-d1` ran `--workloads GM` alone (`41` rows, `spark_diagnostics.txt:50-51`), starting `GM` with zeroed `d.cal`. On greedy rounds, `kept[j]`/`prob[j]` decayed by `0.97` per reached position (`calib.zig:5`), so `gram` and `base` **converged back to bit-identical hashes by `GM/1_greedy` `rep3` (`4e4e3f4d`), `rep4` (`c0301540`), and all `5/5` `GM/1_tool` reps**! On `GM/1_sampled`, `group_kept[g][b]` only decays on sampled rounds hitting that specific `(g, b)` bin, so `JC/json_sampled`'s prior never fully decayed over 5 reps. (And `gram1 != gram2` on `GM/1_greedy` `rep0` alone happened because `grammar-1` ran `gates=full` — `exact`+`validate`+`toolcheck`+`needle` — on the same server process before `bench_patches.py`, whereas `grammar-2` ran `gates=none`.)
   - **Why `30.565 ms → 0.012 ms` in `0132` was a phase-timer mirage:** `0132` used `TF_DSV41_PHASES=1` (`.wall` mode, `phases.zig:67`). Because `b.window()` launches the 61-layer GPU forward asynchronously (~0.3 ms host time), `grammar_gpu.zig`'s old `try r.stream.synchronize()` absorbed ~30.2 ms of **GPU forward execution** into `.grammar`. Removing `synchronize()` shifted that wait into `pick_done.synchronize()` / `done.synchronize()`; true 1-stream savings over NVLink-C2C is ~0.2–0.5 ms/round (~1%) + `15.5 MiB/rank` pinned host RAM.

5. **[LOW/MEDIUM — Benchmark Harness `foreign=1`/`3` Artifact & Missing PR Template Checklists]:**
   - All `foreign=1` (`grammar-1-p4-d1`, `jsoncopy-1-p4-d1`, `lin2-1-p4-d1`) and `foreign=3` (`grammar-1-p4-d0`, `jsoncopy-1-p4-d0`) counts in `spark_diagnostics.txt:49-55` are **false positives** from `t_start = int(time.time()) - 1` in `/tmp/dsv41-up/bench_patches.py:590` reaching 1–1.99s back into the just-finished `needle.py` (`gates=full`) or `exact.py` (`gates=exact`) container logs. Zero external traffic occurred during benchmarks.
   - Both `/tmp/dsv41-up/pr-0150.md` and `/tmp/dsv41-up/pr-0151.md` omit `.github/PULL_REQUEST_TEMPLATE.md`'s `## Checklist:` block, and `pr-0150.md:11` slightly overstates unconditional bit-exactness to `DRAFTS=0` (true on the 20 high-margin copy benchmark prompts, but general drafted vs undrafted decode differs on 12/23 `exact.py` cases on stock `#316`).
   - On PR #334: ekenberg's comment & duplicate issue `#335` (tracing the stale `top_k == 0` guard to patch `0131` / PR `#262`) are still unacknowledged (`continue.md:23`), and commit `4f20587` carries a `Co-Authored-By: Claude` trailer + `<redacted>` author (must be stripped if ported to `ashhart/TensorFold`).

---

## Section 1: Solving the `0146` GPU Grammar Mask Mystery & Full `0146` / `0147` / `0149` Sub-Patch Audit

### 1.1 Definitive Proof of the `0146` Grammar Hash Mystery (`spark_diagnostics.txt` Section 1)

#### Observed Evidence (`spark_diagnostics.txt:1-19, 44-54`)
| Workload | `base1` vs `base2` (`DRAFTS=1`) | `gram1` vs `gram2` (`DRAFTS=1`) | `gram1/2` vs `base1/2` (`DRAFTS=1`) | `gram_d0` vs `base_d0` (`DRAFTS=0`) |
|---|---|---|---|---|
| `GM/1_greedy` | **5/5** identical | **4/5** (`rep1..4` identical; `rep0` differs) | `rep0..2` differ; **`rep3` & `rep4` IDENTICAL!** | **5/5 IDENTICAL** |
| `GM/1_sampled` | **5/5** identical | **5/5** identical | **0/5** (`gram` deterministic, `base` deterministic) | **5/5 IDENTICAL** |
| `GM/1_tool` | **5/5** identical | **5/5** identical | **5/5 IDENTICAL** | **5/5 IDENTICAL** |

#### Step-by-Step Root Cause
1. **`dsv41_grammar_mask` (`glue.cu:14-32`) is 100% mathematically bit-exact to CPU `maskRow` (`grammar_gpu.zig:108-119`):**
   - `tok = lo + col`, `w = tok >> 5`, `ok = (w < words) && (((bm[w] >> (tok & 31u)) & 1u) != 0u)`, writing `-__int_as_float(0x7f800000u)` (`-inf`) in-place to `w.logits[row * width + col]`.
   - `cuda.copy_source.enqueue` (`engine/zig/src/cuda/copy_source.zig:504-540`) copies `h_rows` and `h_bits` into event-tracked pinned `Stage` buffers before issuing `cuMemcpyHtoDAsync_v2` on `r.stream`, and `dsv41_grammar_mask` executes in-order on the same `r.stream` before `topKeys` / `nucleusLocalPacked`. There is zero stream or host-buffer data race.
   - **Proof:** With `DRAFTS=0`, `gram_d0` matches `base_d0` on **15/15** requests (`2accaa06`, `5672377c`, `660e385e`, `73b1af96`, `d5a977e1`; `64a5f718`, `311b0162`, `ca30fc6c`, `eb123fcc`, `173c847a`; `5f966ff4`, `d6a9d581`, `35ece8f7`, `3add4640`, `a21adaf7`).

2. **Why `DRAFTS=1` diverged between `base` and `grammar` while staying deterministic within each arm:**
   - Look at `spark_diagnostics.txt:45-51`:
     - `bench-base-1-p4-d1.json` & `bench-base-2-p4-d1.json`: **`rows=126`** (`--workloads JC,GM,C4`: 21 `JC` requests ran **before** 41 `GM` requests!).
     - `bench-grammar-1-p4-d1.json` & `bench-grammar-2-p4-d1.json`: **`rows=41`** (`--workloads GM` alone: **0** `JC` requests ran before `GM`!).
   - In `engine/zig/src/families/deepseek_v41/draft/depth.zig:139-140,195-197`, `Depth.reset(slot)` only clears `d.slots.items[slot] = null`; **`d.cal` and `d.sampled_cal` (`draft/calib.zig:25-33`) are process-global online accumulators that persist across all requests for the lifetime of the server.**
   - In `base1` and `base2`, running 21 deterministic `JC` copy requests warmed `d.cal` (`kept[0..4]`, `prob[0..4]`) and `d.sampled_cal` (`m_kept[0..3]`, `group_kept[0..1][0..3]` from 5 reps of `JC/json_sampled` at `T=0.6, top_p=0.95`). When `GM` started, `bestK` (`depth.zig:257-263`) priced draft depths `k` differently in `base` vs cold-booted `grammar`, changing verify batch sizes `M` (which on stock `#316` changes FP16/BF16 1-ULP rounding).
   - **Smoking-gun convergence proof:** `bench_patches.py:385-427` interleaves `GM/1_greedy`, `GM/1_sampled`, `GM/1_tool` per `rep`. In `calib.zig:5,80-86`, `kept[j]`/`prob[j]` decay by `0.97` each round that reaches draft position `j` (`j < keep`). Deeper draft positions `j = 2..4` are only reached ~20–40 times per rep, so `0.97^(30 * 3) ≈ 0.064`: after 3 reps (`rep0..rep2`), `base`'s `JC` warmup decayed away and **`GM/1_greedy` converged to bit-identical SHA-256 hashes across all 4 runs (`base1 == base2 == gram1 == gram2`) on `rep3` (`4e4e3f4d`), `rep4` (`c0301540`), and all `5/5` `GM/1_tool` reps!**
   - Meanwhile, `group_kept[g][b]` (`calib.zig:96-103`) **only** updates on `is_sampled` rounds (`m >= 0`) and **only** for the specific `(group, margin_bin)` visited, so `JC/json_sampled`'s high-margin tail bin priors never finished decaying during 5 `GM/1_sampled` reps (`base1 == base2` 5/5, `gram1 == gram2` 5/5, `base != gram` 0/5).
   - Finally, `gram1 != gram2` on `GM/1_greedy` `rep0` alone (`aafd7af3` vs `6ff4a0a7`) occurred because `grammar-1-p4-d1` ran `gates=full` (`exact.py` + `validate.py` + `toolcheck.py` + `needle.py`, all `T=0` greedy, `run_up_campaign.sh:132-152`) on the same server before `bench_patches.py` (warming greedy `d.cal`, while leaving `sampled_cal` untouched!), whereas `grammar-2-p4-d1` ran `gates=none`.

3. **Why `0132`'s `30.565 ms → 0.012 ms` `.grammar` phase win did not translate into a large 1-stream end-to-end speedup:**
   - `docs/research/2026-12-21_opt0132_grammar_gpu_direct_rdma_and_swarm_validation.md:13,42` recorded `.grammar` phase time with `TF_DSV41_PHASES=1` (`.wall` mode, `phases.zig:67,92-96`).
   - Because `b.window()` launches the 61-layer GPU forward pass **asynchronously** (~0.3 ms CPU time), the stock CPU path's `try r.stream.synchronize()` (`grammar_gpu.zig:145` pre-patch) blocked until the entire ~30.2 ms GPU forward completed, misattributing ~30.2 ms of GPU forward compute to `.grammar`!
   - On GB10's coherent NVLink-C2C memory (~200+ GB/s), DtoH + CPU `maskRow` + HtoD for 1 stream (`4 rows × 64,640 × 4 B = 1.03 MiB/rank`) only costs **~0.2–0.5 ms/round** (~1%). At 4–6 concurrent grammar streams (`16–64 rows = 4.1–16.5 MiB/rank` each way = up to `33 MiB/rank` copied per round), the GPU kernel saves ~1–2.5 ms/round plus **`15.5–16.5 MiB/rank` permanent pinned host RAM**.
   - **Code note on `0150-gpu-grammar-mask.patch` (`grammar_gpu.zig:64-71,132-134`):** `Masks` allocates `host_rows` and `host_bits` (`1.0 MiB` `cuda.HostBuffer`) and `@memcpy`s into `h_bits` before calling `cuda.copy_source.enqueue`, which **already** copies its input slice into an internal pooled pinned `Stage` buffer (`copy_source.zig:518`). If ever revived, pass `st.bits.items[b_off..][0 .. count * words]` and a stack `[max_rows]u32` directly to `copy_source.enqueue` (saving another `1.0 MiB/rank` pinned RAM and removing a double `memcpy`), and load `dsv41_grammar_mask` with `try m_glue.function(...)` instead of `catch null` so a missing symbol fails at boot instead of mid-request.

---

### 1.2 Audit & Categorization of All Unselected Sub-Patches in `0146`, `0147`, `0149`

| Patch / Sub-Patch | Files | Origin Doc | Technical & Benchmark Audit | Category |
|---|---|---|---|---|
| **`0146` (1A): GPU `dsv41_grammar_mask`** | `glue.cu`, `grammar_gpu.zig`, `kernels_ops.zig` | `2026-12-21_opt0132*` | Bit-exact (`15/15` `DRAFTS=0`). `30.6 ms` phase drop in `0132` was a `.wall`-timer `stream.synchronize()` mirage; real 1-stream gain is ~0.3 ms (~1%), though it saves `15.5–16.5 MiB/rank` pinned RAM and up to `33 MiB/rank`/round copies at `C=4..6` grammar streams. Needs clean A/B with identical `--workloads GM` on both arms (focusing on `GM/4`) + removing redundant `host_bits`/`host_rows` double-staging. | **KEEP DEFERRED** *(re-test only on 4-stream concurrent grammar if desired)* |
| **`0146` (1B): `JsonCopy` v2** | `core/lanes/json_copy.zig`, `draft/lookup.zig` | `2026-12-21_opt0132*` | Already extracted and validated in **PR #338 (`0150`)**: `+38.1%` greedy, `+39.0%` sampled, `+22.3%` long JSON-escaped code copy. (See Section 2.2 for `tail.len == 0` cursor guard.) | *(Selected as **PR #338**)* |
| **`0146` (1C): Post-`down` `placeProjCoef` / `lateCoef`** | `block.zig:167-259` | `2026-12-21_opt0132*` | Relocates `proj_coef` after `tf_dsv41_x3ld_epi_v1.down` **only** when `x.args[28].arg.b == true` (`TF_DSV41_MOE_DIRECT_RDMA=1` from unselected local `0143`, which **does not exist** in upstream `#316`). Uses brittle hardcoded arg index `28`; `kout` `none1` (`34.4 ms`) vs `all1` (`34.3 ms`) vs `topk1` (`34.2 ms`) proved 0 end-to-end gain. | **CONFIRMED DROP** |
| **`0146` (1D): `x3ld_epi.cu` `.gpu` arrival atomic** | `x3ld_epi.cu:53-74` | `2026-12-21_opt0132*` | Downgrades `roce_state + 3` atomic from `.sys` to `.gpu` inside `MOE_DIRECT_RDMA` epilogue (absent from upstream `#316`). Zero measurable end-to-end gain in `kout`. | **CONFIRMED DROP** |
| **`0146` (1E): `C=1`-gated `l2pf` routed experts** | `l2pf.cu:41`, `block_moe.zig:271` | `2026-12-21_opt0132*` | Gates `dsv41_l2pf_experts_ptrs_bulk` (`TF_DSV41_L2PF_EXPERTS`, from unselected local `0144`, absent from upstream `#316`) to `n <= 6` and `ucount <= 16` because ungated expert prefetch thrashed L2 at `C=4/6`. Default off; `kout` `none1` (`34.4 ms`) showed 0 gain. | **CONFIRMED DROP** |
| **`0146` (1F): `draft/costs.zig` `r > 16` & `S > 4` extrapolation** | `draft/costs.zig:283-341` | `2026-12-21_opt0132*`, **`2026-12-21_opt0133_swarm*`** | **`r > 16` (`verifyMs` lines 336–339) was FALSIFIED in `0134` v1** (`2026-12-21_opt0133_swarm_ab_matrix_and_0134_falsification.md:26`): `R=18` has a real `+12.3 ms` hardware cliff (`59.77 → 72.06 ms` from `x3ld_epi` `MT=1 → MT=2`), dropping `multi.6` to `140.62 tok/s`. `S > 4` slope extrapolation in `draftMs` is dead at upstream recipe default `PARALLEL=4` (`max_draft_slots = 4`). | **CONFIRMED DROP** |
| **`0147` (2A): Row-gated (`R <= 4`) Decode PDL chain** | `pdl.cuh`, `mhc_cuda.cu`, `router_*.cu`, `x3ld_epi.cu`, `attn_split.cuh`, `roce_gather.cu`, `kernels_ops.zig`, `exl3_block_exl3.zig`, `roce_launch.zig` | `2026-12-21_opt0133*` (both docs) | Touches 12 critical CUDA/RDMA/attention files. Regressed `multi.4` `-8.3 tok/s` ungated; even gated to `R <= 4`, required `DENSE_PDL=0` to recover `multi.4` while `decode` C=1 (`58.13` vs `63.93`) and `multi.6` (`151.97` vs `154.37`) trailed `0132`. In `kout` (`spark_diagnostics.txt:22-39`), `none1` (`34.4 ms`) and `topk1` (`34.2 ms`) matched `all1` (`34.3 ms`), proving **0.0 ms** end-to-end gain on `#316`. High review/maintenance risk for zero gain. | **CONFIRMED DROP** |
| **`0147` (2B): 32-warp greedy draft chain (`dsv41_draft_chain_search_greedy`)** | `sampling.cu:190-372`, `sampling_kernels.zig`, `catalog_geometry.zig`, `dspark_dev.zig` | `2026-12-21_opt0133*` | Replaces 256-thread bitonic sort with 1024-thread argmax/top2 only when all active DSpark slots have `T=0` (`!p.sampled`) and `PARALLEL > 1` (`DRAFT_CHAIN_CUDA=0` at `PARALLEL=1`). Measured `draft W3` delta in `0133` was `3.18 → 3.17..3.27 ms` (`~0.00 ms`), invisible end-to-end (`C4/prose_greedy` `all1` vs `base1` delta came from `0136-0137` 12–16 row kernels, which change bits). | **CONFIRMED DROP** |
| **`0149`: DSpark-only full-vocab Group-32 INT4 Tensor Core head** | `dspark_int4_head.cuh`, `dspark_int4_head.zig`, `glue.cu`, `cuda_model.zig`, `dspark_emit.zig`, `kernels_ops.zig`, `kernels_replay*.zig` | `2026-12-21_opt0134_0135*`, `continue.md:90` | Saves only **`~0.15–0.21 ms`** out of a `34.3 ms` decode round (`~0.4%`, invisible in `kout`: `all1 = 34.3 ms` vs `none1 = 34.4 ms` vs `topk1 = 34.2 ms`) while costing **`177.5 MiB/rank` permanent VRAM** (`+256 MiB` packed arena delta on tight `6.4–6.8 GiB` free-RAM Sparks), **630 lines** of new CUDA/Zig code, off by default (`TF_DSV41_DSPARK_INT4_HEAD=0`), and uses a non-instance-safe module-global `var active_flag: bool` (`dspark_int4_head.zig:13`). | **CONFIRMED DROP** |

*(Note on `0147` / `0133` config-only RAM reclaim knobs `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, `ENGINE_MALLOC_TUNING=1`: already upstreamed in `v1.6.1` `scripts/config.sh:263-267`!)*

---

## Section 2: Adversarial Re-Validation of PRs #334, #338, and #339

### 2.1 PR #339 (`0151` `lin2` Multi-Tile `M = 17..64`)

- **Files inspected:** `engine/0151-dsv41-0151-mid-m-lin2-multi-tile.patch`, `engine/zig/kernels/cuda/exl3_block/lin2.cu`, `dense3.cu`, `exl3_block_dense.zig`, `exl3_block_lin2.zig`, `serve_engine.zig`, `/tmp/dsv41-up/pr-0151.md`, `engine/spark_diagnostics.txt`.

#### Kernel & Dispatch Code Correctness (`lin2.cu`, `exl3_block_lin2.zig`, `exl3_block_dense.zig`) — **PASS (100% Sound)**
1. **`base_m` loop & `npass` bounds (`lin2.cu:43-65,70-105,111`):**
   - Loops `for (int base_m = 0; base_m < M; base_m += 32)` with `npass = (M - base_m > 16) ? 2 : 1`:
     - `M = 17..32`: 1 outer iteration (`base_m = 0`, `npass = 2`) — identical instruction stream to stock `lanes2_kernel`.
     - `M = 33..48`: 2 outer iterations (`base_m = 0, npass = 2`; `base_m = 32, npass = 1`) — 2 weight passes instead of `dense3.cu`'s 3 (`-33%` DRAM weight traffic); `npass == 1` skips `load_a` and `mma16816` for tile `u = 1` and clamps `m0 = base_m` (`32 < M`) so `x0[1]`/`x1[1]` pointer formation never overflows.
     - `M = 49..64`: 2 outer iterations (`base_m = 0, npass = 2`; `base_m = 32, npass = 2`) — 2 weight passes instead of `dense3.cu`'s 4 (`-50%` DRAM weight traffic).
   - Partial tail rows (`R = min(16, M - m0)`): `r0 = m0 + (g < R ? g : R - 1)` and `r1 = m0 + (g + 8 < R ? g + 8 : R - 1)` stay strictly `< M`; `SK == 1` and `SK > 1` stores guard `r < rn` (`min(R - rlo, 8)`) and `r < R`, never writing past row `M - 1`.
2. **`pdl_wait()` & `pdl_trigger()` placement (`lin2.cu:68,188`):**
   - `if (base_m == 0) pdl_wait();` runs once after preloading the first immutable weight group (`cur`), before touching upstream activation `xh`, `Z`, or `counters`.
   - Moving `pdl_trigger()` **after** the `base_m` loop (line 188, instead of before the epilogue at old line 123) prevents dependent kernels from starting before `base_m = 32`'s weight loads, `Z` split-K reductions, `y` stores, and `counters` resets complete.
3. **Split-K `counters[pass_idx * NB + nb]` & fences (`lin2.cu:113,154-184`, `exl3_block_dense.zig:101`):**
   - `exl3_block_dense.zig:101` allocates `lay.c_total += 8 * (s.n / 128)` (`8` counter slots per `NB`, covering up to `128` rows).
   - `pass_idx = (base_m >> 4) + pass` maps the 4 16-row tiles of `M <= 64` to **strictly disjoint** counter indices `0, 1, 2, 3` (`< 8`). Because split-K CTAs (`split = 0..SK-1`) are unsynchronized across `base_m = 0` and `base_m = 32`, using disjoint `pass_idx` `0..3` eliminates any cross-pass ABA race on `counters`.
   - Matches upstream `dense3.cu:251-281` fence protocol (`__threadfence(); __syncthreads(); atomicAdd(...) == SK - 1; __syncthreads(); if (last) { __threadfence(); ... counters[...] = 0; } __syncthreads();`).
4. **Shared memory (`red`) & cluster interaction (`lin2.cu:16-18,116-128`, `exl3_block_dense.zig:312,423-442`, `exl3_block_lin2.zig:31-35`):**
   - `RH = min(M, 8)` (`8` for all `M = 17..64`); `redSmem(wk, M) = wk * 8 * 128 * 4` (`16 KiB` for `wk=4`, `32 KiB` for `wk=8`, well within `48 KiB` default dynamic SMEM without needing `allowDynamicShared`). Every `rlo` iteration fences `red` with `__syncthreads()` before write (line 116), after write (line 128), and at tile end (line 185).
   - `clusterSplits(tab, M)` (`exl3_block_lin2.zig:32`) explicitly checks `if (m < 1 or m > 32) return null;`, and `linear` (`exl3_block_dense.zig:359`) keeps `twoTile(M)`, so neither `lanesc_kernel` nor `linear2_kernel` can ever be mis-dispatched at `M = 33..64`.

#### Critical Issues Found in PR #339 (`0151`)
1. **[HIGH — Must Fix] False `20/20 C4/prose_greedy` SHA-256 parity claim in `pr-0151.md:46`:**
   - `C4/prose_greedy` used unseeded per-process random `self.salt` (`bench_patches.py:202,475`), producing completely different prompts and token counts across legs (`spark_diagnostics.txt:72,80,88,96`). Only `C4/copy` (and `C6/copy`) used `self.fixed_salt` (`14.19 tok/rd` across all legs, `M ~ 56–64` rows, `20/20` SHA-256 parity). Update `pr-0151.md:46` to cite **`20/20 C4/copy` (and `30/30 C6/copy`)** only.
2. **[HIGH — Strongly Recommended] Remove the `calibConfigId` bump (`serve_engine.zig` hunk) from `0151`:**
   - As proven in Executive Summary #2, bumping `calibConfigId` is the **sole** reason `exact.py` (`DRAFTS=1`) diverged on `11/23` cases (`cached 63.075 ms` from `12-15` vs `fresh 60.858 ms` at `R=16`, where `lanes2_kernel` doesn't even run!).
   - Removing `serve_engine.zig` from `0151` makes `exact.py` (`DRAFTS=1`) **23/23 bit-identical** to `#316`, matches upstream's `0123` policy (no forced 40s startup recalibration on upgrade), eliminates touching `serve_engine.zig` alongside PR #338 (`0150`), and keeps `C4/copy` (`-10.5% ms/round`, `+16.6% total tok/s`) and `C6/copy` (`-5.1% ms/round`) intact.
   - *(Note: also remove `R=48: 140.26 -> 138.35 ms, R=64: 172.86 -> 169.12 ms` or clarify that `140.26 / 172.86` was from the stale `12-15` cache file whereas same-day fresh unpatched `R=48/64` is `143–148 / 182–190 ms`, `continue.md:69-73`.)*
3. **[LOW] Add `.github/PULL_REQUEST_TEMPLATE.md` sections (`## Checklist:`, `## Related Issues`) to `pr-0151.md`.**

---

### 2.2 PR #338 (`0150` `JsonCopy` Shadow Lookup Proposer)

- **Files inspected:** `engine/0150-dsv41-0150-json-copy-shadow-lookup-proposer.patch`, `engine/zig/src/core/lanes/json_copy.zig`, `proposer.zig`, `lane_rounds.zig`, `lane_stream.zig`, `server/copy_codec.zig`, `server/hf_text.zig`, `core/tokenizer/tokenizer.zig`, `families/deepseek_v41/draft/lookup.zig`, `serve_engine.zig`, `/tmp/dsv41-up/pr-0150.md`, `/tmp/dsv41-up/bench_patches.py`, `engine/spark_diagnostics.txt`.

#### Edge-Case Audit Results
1. **`json_copy.zig` cursor lock-on (`json_copy.zig:136-153, 184-190`):**
   - **Within `dsv41` (`draft/lookup.zig:401`):** `tail` is always `&.{}` and `r.index.tokens` is strictly append-only per request. Duplicate prompt prefixes that match for 64 tokens and then diverge immediately fail `j.tokens[j.cursor_end + step] != ...`, reset `j.cursor_end = 0`, and fall through **in the same `match()` call** to the n-gram hash lookup (`line 154`), seamlessly relocking onto the true copy site with zero lost rounds. `silent_for > 0`, hash miss, `< min_match`, and `< max_extension` all reset `j.cursor_end = 0`.
   - **Shared-core bug when `tail.len > 0` (`SuffixLookup.proposeAfter` in `proposer.zig:289`):** **[MEDIUM]** Because `json_copy.zig` is in `core/lanes/`, non-`dsv41` families calling `SuffixLookup.proposeAfter(history, tail, ...)` pass speculative `tail` tokens that are **not** committed to `history`. Recording `j.cursor_ctx_len = total` (`history.len + tail.len`) when `tail.len > 0` allows a subsequent call with a rejected `tail_A` and longer `history + tail_B` (`total' > cursor_ctx_len`) to check only indices `>= cursor_ctx_len` without verifying that the previously speculative `tail_A` positions still match!
   - **Surgical 2-line fix in `json_copy.zig`:**
     - Line 136: `if (tail.len == 0 and j.cursor_end > 0 and j.cursor_match >= max_extension and total > j.cursor_ctx_len)` (and `else if (tail.len == 0) j.cursor_end = 0;` when `total < j.cursor_ctx_len` if history ever shrinks).
     - Line 184: `if (tail.len == 0 and best_len >= max_extension)`.
2. **`lookup.zig` `< 8` competition & silence/band interaction (`lookup.zig:394-469`):** — **PASS**
   - Raw `SuffixIndex.proposeRanked` runs first. Only when `r.out.items.len == 0 or length < 8` (weak raw match in band 0, `prior = 0.45`) does `lookup.zig` consult `JsonCopy`.
   - `r.out` is cleared **only** when `jm.len >= p.set.min_match and jm.len > length and jm.end < r.json.tokens.len and r.json.tokens[jm.end] < vbase` — strictly beating the raw match's length and guaranteeing at least 1 valid non-virtual token (`r.out.items.len > 0`) before updating `length = jm.len` and `from_json = true`.
   - `r.last_json` is set **only** when the proposal passes `bestK` + `yield_ok` pricing (`line 447`), and `r.json.observe` (`window = 4`, `silence_rounds = 16`) is called in `Planner.observe` (`line 467`), silencing `JsonCopy` for 16 rounds after 4 consecutive zero-accept proposals without silencing raw `SuffixIndex`.
3. **`vbase` (`1 << 24`) & `prediction` (`pred_sep = vbase + 1`) & multimodal safety:** — **PASS**
   - `startWithPrediction` (`lookup.zig:330-345`) sets `prompt_offset = prediction.len + 2` and `prompt_len = prompt.len`, so `checkCue` scans strictly past `p_end` (reply tokens only) and `build` decodes `hist[prompt_offset..p_end]` (`prompt` only, excluding `pred_sep`).
   - If `prompt` contains multimodal virtual image token IDs (`>= 1 << 24`), `Tokenizer.decode` (`core/tokenizer/tokenizer.zig:374`) safely skips unknown IDs (`id_to_token.get(id) orelse continue`), and `lookup.zig:402,406` guards `d < vbase` on output tokens (`encodePlain` never produces IDs `>= vbase` anyway).
4. **Memory & prompt-length bounds (`max_prompt_tokens = 65536`, `max_scan = 256`):** — **PASS**
   - Lazy build: zero CPU or RAM allocated until an actual `\\n` or `\\\"` escape sequence appears in generated reply tokens (`checkCue` uses zero-allocation `codec.piece` fast path).
   - Worst-case 64K-token prompt (~75K escaped tokens): ~3–4 ms one-time build, ~`6–7 MiB` per active JSON-copying slot (`<= 28 MiB` across all 4 slots at `PARALLEL=4`, freed on request completion in `freeLookup` → `r.json.deinit()`), verified by unchanged `6.8 / 6.4 GiB` `MemAvailable` (`pr-0150.md:45`). `max_scan = 256` caps per-round hash bucket walks to O(1).
5. **`foreign=1` on `jsoncopy-1-p4-d1` (`spark_diagnostics.txt:53`) & salt/cache effects (`bench_patches.py:300-356,590`):** — **BENIGN HARNESS TIMESTAMP ARTIFACT**
   - `foreign=1` on `bench-jsoncopy-1-p4-d1.json` (and `foreign=3` on `d0`) came from `t_start = int(time.time()) - 1` (`bench_patches.py:590`) overlapping the final second of the preceding `needle.py` / `exact.py` gate step in `run_up_campaign.sh:146-162`, **not** concurrent traffic (`jsoncopy-1` and `jsoncopy-2` A/A spread was `0.0–0.4%`, `pr-0150.md:25-32`).
   - `run_jc` uses `fixed_salt` so prompts are 100% identical across arms; `SESSION_REWIND` only triggers past `2,672` tokens so ~650–1,200-token `JC` prompts do not cross-rewind, and `tok/s` / `tokens/round` measure pure decode (`(comp - 1) / dec_s`).
6. **PR Body Wording & Template (`pr-0150.md:11`):**
   - **[LOW/MEDIUM]** Soften `pr-0150.md:11` (*"outputs remain bit-exact to `#316` and to `DRAFTS=0`"* → clarify that outputs matched `20/20` on the benchmark suite and `23/23` on `exact.py` vs `#316`, while general drafted vs plain `DRAFTS=0` retains stock `#316`'s batch-size FP rounding behavior on `12/23` `exact.py` cases), and append `.github/PULL_REQUEST_TEMPLATE.md`'s `## Checklist:` section.

---

### 2.3 PR #334 (`0148` `takeDevice` `top_k` Draft Retention)

- **Files inspected:** `/tmp/claude-1000/s/837590526961/scratchpad/wt/topk/zig/patches-upstream/0148-dsv41-0148-keep-a-device-drafted-round-with-top-k.patch`, `/tmp/claude-1000/s/837590526961/scratchpad/pr-topk.md`, `dspark_slots_device.zig`, `draft/dspark.zig`, `sampling_gpu.zig`, `spark_diagnostics.txt`, `continue.md`.

#### Code & Benchmark Audit — **PASS (Rock-Solid)**
- **Code correctness:** `drewWith(p, top_p, fp)` (`0148:37-40`) checks `p.sampled`, `p.min_p <= 0.0`, `fp.top_k >= 0`, `p.top_k == @as(u32, @intCast(fp.top_k))`, `p.seed == fp.seed` (both masked with `& ((1 << 63) - 1)` at `dspark_slots_device.zig:200` and `draft/dspark.zig:68,75`), `@bitCast(p.temperature) == @bitCast(fp.temp)` (both scaled by `draft_temp_scale`), and `@bitCast(top_p) == @bitCast(fp.top_p)`. Mixed `top_k` + `nucleus` multi-stream batches are already symmetrically disarmed in `sampling_gpu.zig:200-204`.
- **Benchmark & parity (`spark_diagnostics.txt:25-39,102-105`):** `-9.3%` `ms/round` (1 stream `top_k=20`: `37.8 → 34.3 ms`), `-8.8%` `ms/round` / `+8.7%` `total tok/s` (2 streams: `81.8 → 88.9 tok/s`), `foreign=0` across all `base1..4` and `topk1..2` legs, `28/28` seeded `top_k` replies identical, `23/23` `exact.py` (`DRAFTS=1` and `DRAFTS=0`) identical, independently reproduced by `@ekenberg` in `#335`.

#### Minor Actionable Items on PR #334
1. **[LOW — Community / Maintainer Hygiene]** Reply to `@ekenberg` on PR #334 and update `## Related Issues` in PR #334's body (`None that I found` → `Closes #335; fixes condition left stale by 0131 in #262`, per `continue.md:23`).
2. **[LOW — Upstream `ashhart/TensorFold` Portability]** Commit `4f20587` has `Author: the owner <<redacted>>` + `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>` (and `🤖 Generated with Claude Code` in PR body). When rebasing onto `main` after `#316` merges (or porting to `ashhart/TensorFold`, `upstreaming-plan.md:13`), use the GitHub `noreply` author address and strip AI trailers.

---

## Section 3: Ranked Actionable Fixes Across PRs #334, #338, #339 & `bench_patches.py`

| Rank | Severity | Target | Actionable Fix |
|---:|---|---|---|
| **1** | **HIGH** | **PR #339 (`pr-0151.md:46`)** | Delete the false `and 20/20 C4/prose_greedy replies` SHA-256 parity claim (`C4/prose_greedy` used unseeded random `self.salt` per leg). State **`20/20 C4/copy` (and `30/30 C6/copy`)** reply SHA-256 parity instead. |
| **2** | **HIGH** | **PR #339 (`0151` patch `serve_engine.zig`)** | Remove the 1-line `calibConfigId` bump (`serve_engine.zig:320-328`). Restores **23/23 `exact.py` (`DRAFTS=1`) parity** to `#316`, removes the `11/23` divergence caveat in `pr-0151.md:47`, avoids forcing a ~40s cold recalibration on upgrade (matching upstream `0123`), and eliminates touching `serve_engine.zig` near PR #338 (`0150`). |
| **3** | **MEDIUM** | **PR #338 (`0150` patch `core/lanes/json_copy.zig:136,184`)** | Guard `cursor_end` fast-path entry and lock-on update with `tail.len == 0` so non-`dsv41` callers of shared `SuffixLookup.proposeAfter(history, tail, ...)` cannot alias ephemeral speculative `tail` tokens across rounds. |
| **4** | **LOW-MED** | **PR #338 & PR #339 (`pr-0150.md`, `pr-0151.md`)** | Append `.github/PULL_REQUEST_TEMPLATE.md`'s `## Related Issues` and `## Checklist:` sections (keeping the `"drafted equals plain"` box unticked with the same explanation as PR #331/#334, and softening `pr-0150.md:11`'s blanket `DRAFTS=0` bit-exact sentence to specify `20/20` benchmark & `23/23` `exact.py` vs `#316`). |
| **5** | **LOW** | **PR #334 (GitHub PR body / future rebase)** | Link `Closes #335` (and `#262` context) in PR #334's body + reply to `@ekenberg`; strip `Co-Authored-By` trailer and use `noreply` email when rebasing after `#316` merges or porting to `ashhart/TensorFold`. |
| **6** | **LOW** | **`/tmp/dsv41-up/bench_patches.py:590` & `run_up_campaign.sh`** | For any future A/B campaign: (a) use `t_start = int(time.time()) + 1` after a `sleep 2` post-gate so `needle.py`/`exact.py` log tails never trigger false `foreign=1`/`3` warnings; (b) run identical `--workloads` lists on `base` and candidate arms (and `gates=none` on timing legs) so process-global `Depth.cal` / `sampled_cal` starts from identical state; (c) pass `--salt fixed-...` when cross-arm prompt parity is desired on prose workloads. |


---

# Part 1A: Kernel Patches 0136–0144 & 4/6-Stream Regression Analysis

# Carbon Adversarial Review — Part 1A: Kernel, Fabric & Drafter Patches `0136`–`0144`

- **Date:** 2026-12-25
- **Repository:** `../DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`
- **Upstream Target Base:** `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` PR [#316](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/316) (`937dbe8`, on `v1.6.1` `1035d44`)
- **Open Sibling PRs:** [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331) (tokenizer/prompt memo, `ca4aa02`), [#334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) (`takeDevice` `top_k` fix extracted from `0136`, `4f20587`; see also [#335](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/335))
- **Engine Reference Tree:** `/tmp/claude-1000/s/837590526961/scratchpad/eng` (`#316` base)
- **Diagnostics Archive:** `engine/spark_diagnostics.txt`
- **Mode:** Strictly read-only forensic audit (zero tracked repo files, git refs, PRs, or Spark SSH sessions touched).

---

## 0. Patch Genealogy & Renumbering Map (`opt0122`–`opt0130v2` → `0136`–`0144`)

Between the 2026-12-20/21 local campaign (built on `0001`–`0121`, commit `d6cba93`) and upstream `v1.6.1` (`1035d44`), MiaAI-Lab landed 14 upstream patches (`0122`–`0135`, including FP8 `x3gm` QMMA `0129`, prefill TC router `0130`, C1 turbo `0131`, and FP8 Engram WKV `0132`). Re-layering shifted our local series by **+14** (with initial `opt0122`/`opt0123` split across `0136`–`0138`):

| `v1.6.1` Patch File (`zig/patches-upstream/`) | Lines | Original `2026-12-20/21` ID & Commit | Original Research Doc (`docs/research/`) | Brief Shorthand vs. Actual Diff |
|---|---:|---|---|---|
| `0136-dsv41-0136-topk-device-draft-overlap-ingest-sfu.patch` | 375 | `opt0122` (`261ff8521`) | `2026-12-20_opt0122_0123_spark_deployment_findings.md` | `takeDevice` `top_k` (= PR #334, excluded here) + `preIngest` side-stream overlap + `sampling.cu` FP32 SFU + `split_at` cache + **buggy** `* x.draft_temp_scale` |
| `0137-dsv41-0137-exl3-ptx-hoist-smem-x3ld-dense3-pdl.patch` | 868 | `opt0123` (`2d4d64216` + `becbe196f`) | `2026-12-20_opt0122_0123_spark_deployment_findings.md` | EXL3 `createpolicy` hoist, `dense3` 32-bit `pair_frags` + `has_hi`, `x3ld` `DBUF` + `decode_tile_smem`, `x3gm3`/`x3gm_fp8` 32-bit `decode_a3`, `fwht128` XOR + `fwht128_pair`, `lin2` `store_or_rot`, `DENSE_PDL=true`, `gu_pd=2` |
| `0138-dsv41-0138-attn-mhc-router-topk-kv-glue-roce-polish.patch` | 767 | `opt0123` (`5ee90e52b` + `ce198b5cb`) | `2026-12-20_opt0122_0123_spark_deployment_findings.md` | **MISMATCH:** Brief calls `0138` "polish / mem-reclaim", but `0138` has **0 bytes of memory-reclaim code** (RAM reclaim was zero-rebuild env knobs already in upstream `scripts/config.sh:256-266`). Actual: `attn_split`/`mhc`/`kv_glue`/`router`/`topk`/`roce` micro-polish + 3 bugs reverted in `0139`–`0140`. |
| `0139-dsv41-0139-swarm-fixes-temp-scale-greedy-preingest-pdl-calib.patch` | 295 | `opt0124` (`72634a7f1` + `5861897bb`) | `2026-12-20_opt0124_swarm_fixes_and_validation.md` | Reverts `0136` double `draft_temp_scale`, `0138` `SWA_ROWS=6`, and `0138` poll-0 `nanosleep`; moves `dense3` `pdl_trigger()`; adds greedy `preIngest` + `pre_ingested_mask`, `GU_PD`/`DN_PD` knobs, `calibConfigId` v14. |
| `0140-dsv41-0140-preingest-drain-ptx-acqrel-phases-prompt-memo.patch` | 521 | `opt0126` (`65696c0a0`) | `2026-12-20_opt0126_adjudication_fixes_and_validation.md` | **MISMATCH:** Brief lists "x3ld + planlink" under `0140`; `PlanLink.hold` is in `0141`. Actual `0140`: `drainPreIngest` + `win_seq`, PTX `fence_acq_gpu` + `atom.acq_rel.gpu` across 6 kernels, reverts `0138` `stage_piece` divergence, `phases.zig` log fallback, **`server/prompt.zig` `messagesHaveMedia` `prompt_memo` fix**, `calibConfigId` v15. |
| `0141-dsv41-0141-planlink-hold-roce-single-hca-lin2-pdl-engram-cap.patch` | 227 | `opt0127` (`4e4b3747d`) | `2026-12-20_opt0127_tp2_fixes_and_validation.md` | `PlanLink.hold()` + `flush()` guards, lockstep `single_hca_bytes=16384`, `lin2.cu` post-epilogue `pdl_trigger()` + `acq_rel` fences, `engram_rows_linux.zig` `bulk_limit=256`, `calibConfigId` v16. |
| `0142-dsv41-0142-dense3-rh16-lin2-twotile-engram-l14-gate-shardindexall.patch` | 236 | `opt0128` (`7f1c27b04`) | `2026-12-20_opt0128_swarm_tuning_and_validation.md` | **MISMATCH:** Brief mentions `x3ld k2=2`, which is not in `0142`. Actual `0142`: `dense3` `RH=16` (64 KiB dynSMEM), `lin2` `twoTile` cluster gate + `has_hi[u]` + 48 KiB dynSMEM, post-`L14` `engram_gate` `gatedEnd()` + `shardIndexAll()`, `cli.zig` `--vision-image-cache-mib` w/ `TF_DSV41_VISION_ADDR`, `calibConfigId` v18. |
| `0143-dsv41-0143-moe-direct-rdma-x3ld-mhc-zero-bounce-kgather.patch` | 1,083 | `opt0129` v3 (`38a97c4d1`) | `2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md` | Fused `x3ld_epi.down -> mhc_cuda` direct-RDMA MoE exchange (backbone + DSpark) + zero-bounce `wo_b -> w.recv.attn[rank]` + `mailbox_ce.cuh` `kGather` self-copy skip + `round_graph.zig` `!direct_moe` guard. |
| `0144-dsv41-0144-costs-c6-greedy-l2pf-experts-dspark-zero-bounce.patch` | 468 | `opt0130v2` (`7607d5a66`) | `2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md` | `draft/costs.zig` greedy `verify_multi - 0.35` + `C5/C6` marginal slope, `l2pf.cu` `dsv41_l2pf_experts_ptrs_bulk` (`TF_DSV41_L2PF_EXPERTS=64`), DSpark `ds_zero_bounce`, `L.moe` 3D `[1,n,D]` view fix, TensorPop `SuffixIndex`/`SuffixLookup` `tryCursor` + `max_index_tail=65536` + `max_scan=256` + `loop_max_period=32`. |

---

## 1. Executive Verdict Matrix (Most Severe / Important Findings First)

| Patch / Sub-Patch | Exact Files & Lines | Category | Core Finding & Verdict |
|---|---|---|---|
| **`0140` Sub-patch A:** Upstream PTX MCM ticket race fix (`router_gemv.cu` + `x3ld_epi.cu` `MODE=1`) | `zig/kernels/cuda/deepseek_v41/router_gemv.cu:102-110, 279-283`; `zig/kernels/cuda/exl3_block/x3ld_epi.cu:270-289` (`0140:94-121, 157-212`) | **BUGFIX / RESILIENCE CANDIDATE** | **Genuine live race in untouched `#316`/`v1.6.1`:** both `router_gemv::tail` and `x3ld_epi` `down` combine omit `fence.acq_rel.gpu` before `__syncthreads()` (`bar.sync` is `.cta`-only) + `atom.release.gpu` (`.relaxed` read), and `x3ld_epi.cu:286` resets `*tk = 0` **before** `fence_acq_gpu()`. Zero arithmetic change (`23/23` exact). Extract standalone. |
| **`0140` Sub-patch B:** Re-enable 64 MiB `prompt_memo` for text requests under `VISION=1` | `zig/src/server/prompt.zig:235` (`0140:494-521`) | **BUGFIX / RESILIENCE CANDIDATE** | **Genuine upstream dead-cache bug:** `memoKey()` bails unconditionally when `srv.info.vision != null`. Since `VISION=1` is the recipe default (`scripts/config.sh:245`), `prompt_memo` is 100% dead in default upstream servers despite `memoKey` already hashing `srv.media()` flags (`prompt.zig:263-264`). Add `"file"`/`"input_file"` guard to `messagesHaveMedia` for defense-in-depth and open standalone PR. |
| **`0144` Sub-patch A:** `draft/costs.zig` greedy `verify_multi` + `C5/C6` slope | `zig/src/families/deepseek_v41/draft/costs.zig:128-169` (`0144:122-170`, extended in `0146:276-341`) | **CONFIRMED DROP** | **Root cause of the `all` 3–6% `C4/C6` prose regression:** routes `(w=4, greedy)`, `(w=6, greedy)`, and `(w=6, sampled)` into `verify_multi[3]`, hitting `calib_gpu.zig:469-470`'s `+11.83 ms` (`S=4`) / `+13.25 ms` (`S=6`) synthetic `R=12->13` bucket cliff, slashing proposed draft depth $K$ by 15–18% and `tokens/round` by 5.5–6.9%. **Do not upstream.** |
| **`0137` (full bundle):** EXL3 PTX hoist, `decode_tile_smem`, `fwht128` XOR / `fwht128_pair`, `DENSE_PDL=true`, `gu_pd=2` | `0137:1-868` (13 files) | **CONFIRMED DROP** *(as bundled)* / **KEEP DEFERRED** *(if `dense3` `RH=16` + 32-bit `pair_frags` isolated with `--fmad=false` check)* | **Root cause of 10/23 `exact.py` greedy reply drift (`DRAFTS=0` & `DRAFTS=1`):** EXL3 units compile with `-O3` (`--fmad=true`, `dsv41_units.zig:3-39`); `0137`'s `x3ld_epi.cu:624-659` (`fwht128_pair` + hoisted `su_d[j]` into `v[0] ± v[1]`) + `fwht128` XOR rewrite (`exl3_decode.cuh:825-831`) + `gu_pd=2` shift `FFMA` contraction by 1 ULP, and `0137` alone also shipped broken `DENSE_PDL=true` + missing PTX fences. Zero W1 gain beyond PR #334 (`34.1` vs `34.2 ms/rd`; `DRAFTS=0` `22.5` vs `22.4 ms/rd`). |
| **`0141` Sub-patch C + `0137` `lin2.cu:438` + `0142` `exl3_block_lin2.zig:101`:** Latent `LIN2_CLUSTER=1` crash & silent corruption fixes | `zig/kernels/cuda/exl3_block/lin2.cu:423, 437-438`; `zig/src/cuda/exl3_block_lin2.zig:81` | **BUGFIX / RESILIENCE CANDIDATE** *(low priority; `LIN2_CLUSTER=0` by default)* | In untouched `#316`, setting `TF_DSV41_LIN2_CLUSTER=1` launches `lanesc_kernel` without `allowDynamicShared(48*1024)` (fails at `wk=8` >48 KiB), calls `store4` instead of `store_or_rot` (corrupting `wo_a -> wo_b.xh`), and fires `pdl_trigger()` before reduction (`lanes2_kernel` already fixed in staged `0148`/`pr-0151.md`). |
| **`0144` Sub-patch D:** TensorPop `SuffixIndex` / `SuffixLookup` `tryCursor` + `max_index_tail=65536` + `max_scan=256` | `zig/src/families/deepseek_v41/draft/lookup.zig:180-263`; `zig/src/core/lanes/proposer.zig:36-52` (`0144:28-53, 173-264`) | **KEEP DEFERRED** *(fold into or follow `0145`/`pr-0150.md` only if long-prompt round-1 stall is benchmarked)* | Bit-exact proposer-only guard bounding first-round suffix indexing on >64K prompts (`O(N)` -> `64K` tail while preserving `pred_sep`) + O(1) cursor lock-on (`json_copy.zig` already received the cursor in `pr-0150.md`). Unproven in standalone A/B on `#316`. |
| **`0142` Sub-patches A–D:** `dense3` `RH=16`, post-`L14` `gatedEnd()`, `shardIndexAll()`, `cli.zig` `--vision-image-cache-mib` | `dense3.cu:15`, `exl3_block_dense.zig:64,76`, `engram_gate_fwd.zig:134-149`, `engram_host.zig:159-176`, `cli.zig:232` | **KEEP DEFERRED** | Clean, bit-exact engineering (`R=16` `-0.95 ms` in calibration), but `pol` (`0136`–`0142`) measured **0.0 ms W1 gain** over `p1371` (`34.3–34.5` vs `34.1 ms/rd`), and `R=13..16` only activates at 4–6 streams where `lin2` (`0148`) already covers `R=17..64`. |
| **`0143` (full patch) + `0144` Sub-patch C:** Direct-RDMA `x3ld_epi.down -> mhc_cuda` + zero-bounce `wo_b`/`kGather` + `L.moe` 3D view fix | `mhc_cuda.cu`, `x3ld_epi.cu`, `mailbox_ce.cuh`, `block*.zig`, `dspark_emit.zig` (`0143:1-1083`, `0144:70-76, 266-347`) | **CONFIRMED DROP** | 1,100+ lines of high-risk `.sys`-scope custom RDMA state-machine code (`0143` alone had a 2D vs 3D `L.moe` bug needing `0144:75` and a `lateCoef` bug needing `0146:256`). Controlled `kout` A/B (`all` vs `none`, `spark_diagnostics.txt:22-29`) measured **`34.0–34.3` vs `34.4 ms/rd` (0.0% gain, noise)** and `+0.2..+1.1 ms` `R=8..16` tax (`docs/research/README.md:60`). |
| **`0144` Sub-patch B:** Dynamic routed-expert L2 prefetch (`dsv41_l2pf_experts_ptrs_bulk`, `TF_DSV41_L2PF_EXPERTS=64`) | `l2pf.cu:12-27`, `block_moe.zig:83-108` (`0144:3-27, 83-108`, gated to `n<=6` in `0146:271`) | **CONFIRMED DROP** | Own 2026-12-21 A/B (`2026-12-21_opt0129_0130v2*.md:45-51`) proved `L2PF_EXPERTS=64` **regressed `multi.6` by `-3.33 tok/s` (`149.64 -> 146.31`)**, regressed `R=1..4` verify by `+0.07..+0.25 ms`, and **consumed `2.4 / 1.4 GiB` extra host/page-cache headroom**, yet `scripts/config.sh:532` left it defaulted to `64`! `all` vs `none` showed zero W1 gain. |
| **`0136` Remainder** (excluding PR #334 `takeDevice` `top_k`): `preIngest` overlap + `sampling.cu` FP32 SFU + `split_at` | `sampling.cu:7-77`, `batch*.zig`, `dspark_slots*.zig`, `forward.zig`, `sampling_gpu.zig` (`0136:3-240, 246-375`) | **CONFIRMED DROP** | PR #334 alone reproduces **100% of the W1 decode speedup** (`34.2–34.4 / 43.6–44.0 ms/rd` vs `34.1 / 44.1` for `0136–0137`, `spark_diagnostics.txt:30,38-39`) while keeping `23/23` exact replies. `0136` remainder introduced a double `draft_temp_scale` bug (`0136:247,257`), multi-patch `preIngest` stream-lifecycle bugs (`0139`, `0140`), and non-exact FP32 `ds_nuc64_chunk` sums (`0136:25-38`). |
| **`0138` (full patch):** Kernel/RoCE micro-polish | `attn_split.cuh`, `glue.cu`, `kv_glue.cu`, `mhc*.cu`, `router*.cu`, `topk*.cu`, `mailbox_common.cuh`, `roce*.zig`, `block_index.zig` | **CONFIRMED DROP** | Zero memory-reclaim code; zero measurable gain (`pol` `34.3–34.5 ms/rd` vs `#334` `34.2–34.4 ms/rd`); introduced 3 regressions/bugs (`stage_piece` intra-warp `cp.async` divergence, PTX MCM ticket races in `attn_split`/`mhc`, poll-0 `nanosleep(64)` + `SWA_ROWS=6`) that required `0139`–`0140` to repair. |
| **`0139` (full patch):** Swarm fixups for `0136`–`0138` | `dense3.cu`, `mailbox_common.cuh`, `roce.zig`, `block_index.zig`, `block_moe.zig`, `dspark_slots*.zig`, `forward_sample.zig`, `serve_engine.zig` | **CONFIRMED DROP** | 100% fixups for regressions introduced by `0136` (`draft_temp_scale`, `preIngest`), `0137` (`dense3` `pdl_trigger`, `GU_PD`/`DN_PD`), and `0138` (`SWA_ROWS=6`, `nanosleep(64)`, `roce.zig` abort check). Obsolete when `0136`-remainder, `0137`, and `0138` are dropped. |
| **`0141` Sub-patches A, B, D:** `PlanLink.hold()`, `single_hca_bytes=16384`, Engram `bulk_limit=256` | `batch*.zig`, `dspark_slots*.zig`, `mailbox_ce.cuh:86`, `roce_guard.zig:101`, `engram_rows_linux.zig:203` | **CONFIRMED DROP** *(or **KEEP DEFERRED** for `bulk_limit=256` only if mixed cold-prefill + warm-decode thrash is demonstrated)* | Zero measurable end-to-end gain (`pol` `34.3–34.5 / 44.6–44.9 ms/rd` vs `#334` `34.2–34.4 / 43.6–44.0 ms/rd`). `single_hca_bytes=16384` halves CX7 bandwidth on `R=1` 10 KiB layer exchanges (already tested/reverted once in `0025`→`0029`); `PlanLink.hold()` adds follower state-lag risk on un-flushed paths for 0.0 ms wall-clock gain. |

---

## 2. Specific Question 1: Origin & Claim vs. Reality (`opt0122`–`opt0130v2` → `0136`–`0144`)

### Why the December 20–21 Campaign Over-Attributed Gains by 3–10×

Tracing `docs/research/2026-12-20_opt0122*` through `2026-12-21_opt0129_0130v2*` against the controlled 2026-12-25 attribution (`continue.md:49-95`, `kernel-attribution-20261225.md:19-30`, `engine/spark_diagnostics.txt:21-149`) exposes **four compounding methodological confounders** in the original rollout claims:

1. **Confounder 1 — Unattributed `top_k=20` Bug Dominance (`0136` → PR #334):**
   The original `opt0122`+`opt0123` headline (`2026-12-20_opt0122_0123_spark_deployment_findings.md:62-70`) claimed **`+23.5%` on `C1 T=1.0 top_k=20` (`56.23 -> 69.46 tok/s`)** and **`+12.2%` on `C4 top_k=20` (`127.44 -> 143.03 tok/s`)** for the 5-commit kernel bundle (`0136`–`0138`). Yet in that very same table (`lines 64, 66, 68, 69`), workloads **without `top_k`** (`C1 top_p=0.95`: `-2.4%`, `C1 greedy`: `+1.9%`, `C4 top_p=0.95`: `+0.4%`, `C4 greedy`: **`-2.6%`**) showed **zero net gain**! Controlled isolation in `spark_diagnostics.txt:25-39` proved why: upstream `takeDevice` discarded 100% of GPU-launched drafts whenever `top_k != 0`. Fixing that **single condition** (PR #334, `topk1`/`topk2`) moves W1 `1 / 2` streams from **`37.3–37.9 / 47.8–48.9 ms/rd` to `34.2–34.4 / 43.6–44.0 ms/rd`**, matching the **entire 25-patch `all` stack (`34.0–34.3 / 43.6–44.1 ms/rd`) within `0.1 ms`** while preserving `23/23` exact replies!
2. **Confounder 2 — Co-Bundled `.env` Settings (`KV_SPLIT`, `PF_MOE_FP8`, `GRAPHS_MAX`, `NCCL_PASSTHROUGH`):**
   Starting at `opt0126`/`opt0127` (`2026-12-20_opt0127_tp2_fixes_and_validation.md:5, 43-51`), every live Spark rollout bundled code patches together with **~20 `.env` setting changes**: `KV_SPLIT=1 -> 0` (eliminating TP=2 KV-exchange collectives!), `PF_MOE_FP8=1 + PF_MOE_BF16_Y=1 + PF_ROUTER_TC=1` (lower-precision prefill changing replies to `9/23`), `PF_OVERLAP=2 + PF_OVERLAP_SITE=1 + PF_WS_SHARE=1`, `MHC_PROJ_MIN_ROWS=2 + COEF_LATE=1`, `GRAPHS_MAX=24 -> 48 -> 96` (fixing CUDA graph LRU thrashing), `SESSION_MARKS=1`, and `NCCL_PASSTHROUGH=1` (`+0.9–1.2 GiB` RAM). In `2026-12-20_opt0127*.md:43-51`, `C4 greedy 152.6 -> 160.3 tok/s` and `prefill 64K 2,972 -> 3,261 tok/s (+9.7%)` were credited to `0127` (`0141`), when in reality `k-set` (`#316` + those settings, **zero patches**) reproduced the entire `+12%` cold-read jump (`continue.md:54, 94`), and upstream `v1.6.1` already defaulted `KV_SPLIT=0` (`scripts/config.sh:121`).
3. **Confounder 3 — Single-Start Uncontrolled Comparisons & Stochastic Acceptance Noise:**
   Original A/Bs ran 1–3 reps on a single server boot (`bench_ds41.py` / `bench.py`) where single-stream `decode.tok_s` swung `58.6 -> 63.9 -> 59.3 tok/s` purely on stochastic draft acceptance (`0.52` vs `0.61`). Under multi-start ABBA with matched settings (`spark_diagnostics.txt:22-39`), `p1371` (`0136–0137`: `34.1 / 44.1 ms`), `pol` (`0136–0142`: `34.3–34.5 / 44.6–44.9 ms`), `none` (`all` with 4 switches off: `34.4 / 44.6 ms`), `all` (`34.0–34.3 / 43.6–44.1 ms`), and `#334` alone (`34.2–34.4 / 43.6–44.0 ms`) are **statistically indistinguishable** on 1–2 streams, and with `DRAFTS=0` (`stkd01 = 22.4 / 28.1 ms`, `pold01 = 22.5 / 28.5 ms`, `alld01 = 22.7 / 28.6 ms`), the entire kernel stack is **0.1–0.5 ms slower than untouched stock** at `R=1..2`!
4. **Confounder 4 — Genuine Narrow-Regime Kernel Timing vs. End-to-End Dilution:**
   Startup calibration in `spark_diagnostics.txt:108-149` and `continue.md:67-71` confirms one real low-level effect inside `0137`+`0142`: `verify[16]` (`R=16` rows) dropped from **`60.3–63.1 ms` on `base` to `58.7–59.5 ms` on `p1371`/`pol`/`all` (~4–5% faster at `R=12..16`)**, while `R=1` stayed flat (`22.52–22.93 ms` on `base` vs `22.54–22.95 ms` on `p1371`/`pol`/`all`). At 1–2 streams (`R=2..6`), `R=12..16` is never reached; at 4–6 streams, `0144`'s cost-model regression (Question 2) wiped out that `R=12..16` kernel gain!

### Per-Patch Claim vs. Reality Ledger (`0136`–`0144`)

| Patch | Original Claim (`docs/research/`) | Settings Used in Claim | Controlled Reality (`spark_diagnostics.txt` / `continue.md`) |
|---|---|---|---|
| **`0136` rem.** (`opt0122`) | Bundled into `+23.5%` `C1 top_k=20`, `+12.2%` `C4 top_k=20`; `preIngest` claimed to hide ~0.3 ms ingest behind nucleus sync | `PARALLEL=6`, `KV_SPLIT=1` | **0.0 ms gain beyond PR #334** (`topk1/2`: `34.2–34.4 / 43.6–44.0 ms` vs `p1371`: `34.1 / 44.1 ms`). Introduced double `draft_temp_scale` bug and `preIngest` side-stream hazards. |
| **`0137`** (`opt0123`) | `-3.7%` `R=1` (`22.52->21.69 ms`), `-4.1%` `R=16` (`65.37->62.72 ms`), "100% bit-exact" | `KV_SPLIT=1` (`0121` base, before upstream `0129–0132` landed) | On `v1.6.1`/`#316`: **`R=1` gain is 0.0 ms** (`22.54` vs `22.52 ms`; `DRAFTS=0`: `22.5–22.7` vs `22.4 ms`); `R=16` is ~`1.5–3.5 ms` faster (`59.3` vs `60.8–63.1 ms`); **NOT bit-exact — changes 10/23 stable greedy replies** even with `DRAFTS=0`! |
| **`0138`** (`opt0123`) | "Bit-exact attn/mhc/router/topk/kv_glue/RoCE polish" | Bundled with `0136`–`0137` | **0.0 ms measurable gain**; introduced 3 bugs/regressions (`stage_piece` divergence, `attn_split`/`mhc` PTX MCM races, poll-0 `nanosleep(64)` + `SWA_ROWS=6`). Contains **zero** memory-reclaim code. |
| **`0139`** (`opt0124`) | `multi.4 +4.9%` (`123.1 -> 129.1 tok/s`), recovered `0137`/`0138` regressions + fresh calib | `KV_SPLIT=1`, fresh calib vs `0123` stale calib | Purely repaired regressions introduced by `0136`–`0138`. `pol` (`0136`–`0142`) = `34.3–34.5 / 44.6–44.9 ms/rd` (no faster than `p1371` or `#334`). |
| **`0140`** (`opt0126`) | `decode +4.3%`, `C1 code +10.5%`, 9.9K shared-prefix `2.72×` faster, `prompt_memo` under `VISION=1` | Bundled `SESSION_MARKS=1` + `PROGRAMS_MAX=256` | Shared-prefix gain came from `SESSION_MARKS=1` (already upstream `0090`), not `0140`. Decode speed unchanged (`pol` = `34.4 ms`). **However, contains 2 genuine standalone `#316` bugfixes** (`router_gemv`/`x3ld_epi` PTX MCM race + `prompt_memo` `VISION=1` bypass). |
| **`0141`** (`opt0127`) | `C4 greedy 160.3 (+5.1%)`, `multi.4 +7.8%`, `prefill 64K +9.7%` | Bundled `KV_SPLIT=0`, `PF_MOE_FP8=1`, `LIN2_CLUSTER=1` (`0128` immediately turned `LIN2_CLUSTER=0` for `+3.2%`!) | Gains came from `KV_SPLIT=0` + `PF_MOE_FP8=1`; `LIN2_CLUSTER=1` was **net negative** (`2026-12-20_opt0128*.md:16`). On `#316` (`KV_SPLIT=0` already default), `0141` adds **0.0 ms** (`pol` `34.4 / 44.8 ms`). |
| **`0142`** (`opt0128`) | `R=16 -0.95 ms` (`60.30 -> 59.35 ms`), `multi.4 135.2`, `multi.6 145.7`, `prefill 8K/64K` records | Bundled `GRAPHS_MAX=48` + `PF_OVERLAP=2` + `PF_WS_SHARE=1` | Prefill records came from `PF_OVERLAP=2 + PF_WS_SHARE=1`; graph stability came from `GRAPHS_MAX=48`. `RH=16` saves ~`0.9 ms` at `R=13..16` only; 0.0 ms on 1–2 streams (`pol`). |
| **`0143`** (`opt0129` v3) | `draft -0.105 ms`, `slot -0.72 ms`, `multi.6 +2.37 tok/s` (`146.8 -> 149.2`) | `PARALLEL=6`, custom `.env`, single-boot 3-rep `bench.py` | Controlled `kout` `all` (`34.0–34.3 / 43.6–44.1 ms`) vs `none` (`34.4 / 44.6 ms`) + `README.md:60` (`+0.20..+1.14 ms` `R=1..16` tax): **no statistically significant gain**, high RDMA complexity/fragility. |
| **`0144`** (`opt0130v2`) | `multi.6 149.64 tok/s` record *(with `L2PF_EXPERTS=0`!)*; `L2PF_EXPERTS=64` helped `C=1` only while hurting `multi.4`/`multi.6` and eating `2.4 GiB` RAM | `.int0130` set `L2PF_EXPERTS=0`, **but `scripts/config.sh:532` shipped `L2PF_EXPERTS=64`!** | **Actively regressed `all` by 3–6% on `C4`/`C6` prose** (`spark_diagnostics.txt:63-85`) via `draft/costs.zig` `verify_multi` `R=12->13` cliff (see §3 below), and `L2PF_EXPERTS=64` wasted L2 bandwidth + RAM until `0146` gated it to `n<=6`. |

---

## 3. Specific Question 2 (CRITICAL): Why `all` (`9c2abfd6b6f2`) Regressed 3–6% on `C4/C6` Prose While Having ~9–10% Faster `ms/round`

### Verdict Up Front

**`all` did NOT suffer lower draft acceptance (`acc` actually WENT UP by +4% to +8%!), NOR did it get a 9–10% steady-state kernel speedup.** Instead, two distinct mechanisms combined:

1. **Primary Cause of the Real `-3%` to `-6%` Steady-State Throughput (`total tok/s`) Regression — `0144`'s `draft/costs.zig` Forced a 15–18% Smaller Draft Depth $K$:**
   `0144` (`zig/patches-upstream/0144-dsv41-0144-costs-c6-greedy-l2pf-experts-dspark-zero-bounce.patch:128-169`, extended at `R>16` by `0146:336-340`) newly routed **the exact three regressed `(windows, is_sampled)` cells** — `(4, false)`, `(6, false)`, and `(6, true)` — into `verify_multi[3]`. Because `calib_gpu.zig:469-470` (`bucket_verify`) places a massive **+11.83 ms (`S=4`) / +13.25 ms (`S=6`) synthetic step cliff on the single transition `R = 12 -> 13`**, `joint.allocateWindows` (`draft/joint.zig:95`) truncated proposed draft depth $K$ by **15–18%** to stay at `R <= 12`, cutting `tokens/round` by **5.5–6.9%** while steady-state multi-slot verify wall time at `R=12` vs `R=13..16` only shrank ~1.5–3% — yielding a **net 3–6% steady-state `total tok/s` loss**.
2. **Why Reported `ms/round` Looked ~9–11% Faster Despite Steady-State `total tok/s` Regressing:**
   In `bench_patches.py:554-568`, **`total tok/s` and `ms/round` do NOT measure the same time window**:
   - `total tok/s` (`rate_in_window`, `bench_patches.py:554-558`) measures **strictly inside `[t0, t1]`** (`t0 = max(at[0])`, `t1 = min(at[-1])`), where all 4 or 6 streams are simultaneously decoding at full concurrency.
   - `ms/round` (`srv["decode_s"] / rounds`, `bench_patches.py:564-567`, from `server/chat_generation.zig:523` `finished_ns - prefilled_ns`) averages over **each stream's entire post-prefill lifetime**, including **staggered low-concurrency (`S=1..3`, ~34–50 ms/round) ramp-up rounds before `t0` and drain rounds after `t1`**. Roughly half (~3.5–4.5 ms) of `all`'s apparent `ms/round` drop comes from verifying ~1.5–2.0 fewer rows/round (`R<=12` vs `R=13..19`) plus `0137`/`0142`'s `-3.6 ms` `R=12..16` kernel gain; the remaining ~4–5 ms comes from **extra solo/partial-concurrency ramp-up rounds** induced by `0153` (`core/lane_rounds.zig:35`), which bills joining peers' ~70 ms `runFinals` CED replays to `piece_s` (`fair.debt`), forcing `kv/sched.zig` `Fairness` to run fast low-`S` decode rounds between staggered 1,600-token prefills before `t0`!

### Step 1: Mathematical Proof from `spark_diagnostics.txt` Section 4 (`acc` Rose While `K` Collapsed!)

In speculative decoding (`bench_patches.py:545-547`), `tokens/round = 1 + accepted/rounds = 1 + K_avg * acc`, where `acc = accepted / drafted` and `K_avg = drafted / rounds = (tokens/round - 1) / acc` is the mean proposed draft depth per slot per round, giving mean total verify rows `R_avg = S * (1 + K_avg)`:

| Workload (`spark_diagnostics.txt:62-85`) | Arm | `ms/rd` (whole-req) | `tok/rd` | **`acc`** (`accepted/drafted`) | **Implied `K_avg = (tok/rd - 1)/acc`** | **Implied `R_avg = S(1+K_avg)`** | Pricing Changed by `0144`? |
|---|---|---:|---:|---:|---:|---:|---|
| **`C4/prose_topp`** *(Control!)* | `base-1` / `base-2` | `66.77` / `64.38` | `2.12` / **`2.01`** | `0.700` / **`0.702`** | `1.60` / **`1.44`** | `10.4` / **`9.8`** | **NO** (`w=4, sampled=true` already used `verify_multi[3]` in `base`!) |
| **`C4/prose_topp`** *(Control!)* | **`all-1`** | **`61.72`** (`-4.1..-7.6%`) | **`2.02`** (`0.0%` vs `base-2`!) | **`0.704`** (`+0.3%`) | **`1.45`** (unchanged!) | **`9.8`** (unchanged!) | **NO → ZERO `K` or `tok/rd` loss!** |
| **`C4/prose_greedy`** | `base-1` / `base-2` | `72.69` / `72.91` | `2.42` / `2.46` | `0.643` / `0.619` | **`2.21` / `2.36`** | **`12.8` / `13.4`** (`R=16` bucket) | Baseline (`rowsMs + 3*slot`) |
| **`C4/prose_greedy`** | **`all-1`** | **`66.30`** (`-8.9%`) | **`2.28`** (**`-6.6%`**) | **`0.682`** (**`+7.9%` UP!**) | **`1.88`** (**`-18%` fewer drafts!**) | **`11.5`** (**pinned `<= R=12`!**) | **YES (`0144` greedy `verify_multi - 0.35`)** |
| **`C6/prose_greedy`** | `base-1` / `base-2` | `93.45` / `95.56` | `2.38` / `2.36` | `0.641` / `0.631` | **`2.15` / `2.16`** | **`18.9` / `18.9`** (`R=24` bucket) | Baseline (`rowsMs + 5*slot`) |
| **`C6/prose_greedy`** | **`all-1`** | **`83.87`** (`-11.2%`) | **`2.25`** (**`-5.1%`**) | **`0.681`** (**`+7.1%` UP!**) | **`1.84`** (**`-15%` fewer drafts!**) | **`17.0`** (**pinned `R=12..16`!**) | **YES (`0144` C6 slope + greedy `verify_multi`)** |
| **`C6/prose_topp`** | `base-1` / `base-2` | `88.11` / `87.88` | `2.17` / `2.15` | `0.684` / `0.709` | **`1.71` / `1.62`** | **`16.3` / `15.7`** (`R=16..24`) | Baseline (`w=6 > 4` used `rowsMs + 5*slot`) |
| **`C6/prose_topp`** | **`all-1`** | **`79.92`** (`-9.2%`) | **`2.02`** (**`-6.5%`**) | **`0.724`** (**`+3.9%` UP!**) | **`1.41`** (**`-16%` fewer drafts!**) | **`14.5`** (**pinned at `R=12`!**) | **YES (`0144` C6 `verify_multi` extrapolation)** |

Look at the **4-for-4 exact diagnostic signature** in that table:
1. **Per-draft acceptance `acc` went UP on every regressed workload** (`0.631->0.682`, `0.636->0.681`, `0.697->0.724`). That **mathematically disproves** drafter degradation from `0149` (INT4 DSpark head) or `0147` (greedy draft chain): truncating $K$ from $3 \to 1..2$ drops lower-probability tail position $j=2$ (`q_2 ~ 0.48`) while keeping position $j=0$ (`q_0 ~ 0.78`), which strictly raises `accepted/drafted` while strictly lowering `tokens/round`!
2. **`lin2` (`0148`) and `topk` (`#334`) controls in `spark_diagnostics.txt:86-105` had ZERO `tok/rd` drop:** `lin2-1/2` got `2.47 / 2.38` on `C4/prose_greedy`, `2.35 / 2.37` on `C6/prose_greedy`, `2.11 / 2.13` on `C6/prose_topp`; `topk-1` got `2.39` and `2.10`.
3. **`C4/prose_topp` (`w=4, is_sampled=true`) is the smoking-gun internal control:** it was the **only** one of the four `C4`/`C6` prose cells where `#316` (`draft/costs.zig:75`) *already* used `verify_multi[3]`, and in `all` its `K_avg` (`1.45` vs `1.44`) and `tok/rd` (`2.02` vs `2.01`) did **not budge**!

### Step 2: Exact Code Mechanism in `0144` (`draft/costs.zig`) + `calib_gpu.zig:469-470`

Compare untouched `#316` (`eng/zig/src/families/deepseek_v41/draft/costs.zig:72-83`) against `0144` (`0144:131-169`):
- **In `#316` (`base`):** `verifyMs(w, r)` only consults `verify_multi` when `w <= 4 and r <= 16`, and `verifyMsFor(w, r, is_sampled)` only calls `verifyMs` when `is_sampled == true`. Therefore `(w=4, greedy)`, `(w=6, greedy)`, and `(w=6, sampled)` all price marginal verify rows using `c.rowsMs(r) + c.slot * (w - 1)`, where `(w - 1) * slot` is a **constant** per round that cancels in `joint.allocateWindows` (`eng/zig/src/families/deepseek_v41/draft/joint.zig:91-96`). Using `calib-0135-v2-int4-920feb908aa617df.json:14-19`:
  - `R = 12 -> 13` costs `55.071 - 51.763 =` **`+3.308 ms`** (1 row).
  - `R = 12 -> 16` costs `60.473 - 51.763 =` **`+8.710 ms`** across 4 rows (**`+2.18 ms/row`**).
- **In `0144` (`all`):** `verifyMsFor` routes `is_sampled == false` (`w >= 2, r <= 16`) into `verifyMs(w, r) - 0.35`, and `verifyMs` extrapolates `w > 4` (`C=6`) from `v4 + slope * (w - 4)` (`0144:143-167`). Now look at what `calib_gpu.zig:466-475` actually wrote into `verify_multi[3]` (`S=4`, `calib-0135:187-191`):
  - `measureSampledMatrices` sparsely times `S=4` at `R=12` (`62.766 ms`) and `R=16` (`75.049 ms` — timed with **4 concurrent sampled nucleus segments**, adding multi-slot nucleus overhead on top of the 16-row graph bucket).
  - Instead of linear interpolation (`+3.07 ms/row`), `calib_gpu.zig:469-470` (`bucket_verify`) fills `R = 13, 14, 15` as `y1 - 0.15 * (16 - r)` = **`74.599, 74.749, 74.899 ms`**!
  - Consequently, at **`C=4` greedy**, `R = 12 -> 13` jumps from `62.416 ms` to `74.249 ms` = **`+11.833 ms` for 1 row** (`3.6×` higher than `base`'s `+3.31 ms`!).
  - Worse, at **`C=6`** (`base_rows = 6 * (1 + 1) = 12` when `least = 1`!), **every single round starts at `R = 12`**, staring directly into `verifyMs(6, 12) = 65.374 ms` → `verifyMs(6, 13) = 78.625 ms` = **a `+13.251 ms` cliff on the very first extra draft token** (`+13.70 ms` for 4 tokens vs `+8.71 ms` in `base`, **+57% to +300% higher marginal cost**)! `joint.allocateWindows` (`joint.zig:95`, requiring `sum_q > rate * Δverify`) refuses to cross `R = 12` unless 3–4 slots simultaneously have high second-token confidence, pinning `C=6` at `K=1` (`R=12`) on most rounds.

---

## 4. Specific Question 3: Why `0136–0137` (`p1371`) Changed 10/23 Stable Greedy Replies in `exact.py` (Drafts On AND Off)

### Step 1: Definitive Exoneration of `0136` on `DRAFTS=0` Greedy (`exact.py`)

`exact.py` (`tools/exact.py:128-131`) sends single-stream requests with `temperature: 0` and `enable_thinking: False`. When `DRAFTS=0` (`p137d01`), **zero instructions modified by `0136` execute**:
- `sampling.cu:7-77` (`dsv41_sampling_nuc_top_merge_bf16` and `dsv41_ds_nuc64_chunk`): only invoked on `T > 0` nucleus paths (`sampling_gpu.zig` / DSpark `fullNuc`), never by `forward_sample.zig:greedy()` (`dsv41_topk_keys`). *(Note: for `T > 0` with `DRAFTS=1`, `0136:25-38` DOES replace FP64 `exp(((double)vals[sl] - cmax) / tt)` with FP32 `expf((vals[sl] - cmax_f) * inv_t_f)` + `-88.0f` cutoff in `dsv41_ds_nuc64_chunk`, which changes stochastic draft proposals.)*
- `dspark_slots*.zig`, `forward.zig`, `sampling_gpu.zig`: `SlotPass` is `null` when `DRAFTS=0`.
- `batch.zig:86` / `batch_graph.zig:108`: `prog.split_at` caches a host `usize` (`null` under default `ROUND_GRAPH=1`).

Therefore, **100% of the `DRAFTS=0` 10/23 greedy divergence in `p137d01` comes from `0137`**.

### Step 2: Ruling Out Integer Bit-Extraction Bugs & Transient Sync Bugs in `0137`

1. **Bit-extraction rewrites are 100% bit-exact:** Exhaustive bit-level verification across all lanes `0..31` and all instantiated widths confirms **zero mismatches** between `#316` and `0137` in:
   - `dense3.cu:63-192` (`pair_frags` 32-bit `__funnelshift_l`/`__funnelshift_r`/`__byte_perm` for `K2 ∈ {4, 6, 8, 10, 12}$; note `K2=2` would hit the `K2==8` `else` branch if ever instantiated, guarded by `static_assert` in `0139:11`),
   - `experts_grouped.cuh:382-424` (`decode_tile_smem` for `K2 = 2..16`; `m.sh[g]` is strictly in `0..31`),
   - `x3gm3.cu:451-465` and `x3gm_fp8.cu:478-492` (`decode_a3` for `K2 = 2..16`),
   - `exl3_decode.cuh:817` (`decode2` `__byte_perm(h0, h1, 0x5410)`),
   - `dense3.cu:201-208, 248` (`has_hi = (R > 8)` zeroing unused rows `8..15` `a[1], a[3]` in `mma.m16n8k16`, which only feed discarded accumulators `acc[i][h][2..3]`).
2. **Synchronization bugs in `0137` are real, but NOT the cause of the persistent 10/23 drift:**
   `0137` shipped two real hazards: (a) flipping `TF_DSV41_DENSE_PDL` default `false -> true` (`0137:843`) while `dense3.cu:158` fired `pdl_trigger()` before epilogue stores and `x3seg.cu:304` `row_rn` issued plain `uint16_t` loads (`qa -> wq_b` `seg_rot_in_kernel`), and (b) removing `__threadfence()` before `atomic_add_release_gpu` in `dense3.cu:305` and `x3ld_epi.cu:708`. **However**, `0139` moved `pdl_trigger()`, `0140` restored `fence_acq_gpu()` + `atom.acq_rel.gpu`, and **`0150:181` reverted `TF_DSV41_DENSE_PDL` back to `false` in `all`** — yet `p137d01`, `pold01`, and `alld01` **all** differ from `#316` on the **exact same 10 of 23 cases** (`continue.md:98`) and are 100% deterministic run-to-run (`2026-12-20_opt0122_0123*.md:138`).

### Step 3: Exact Root Cause — Unconstrained `-O3` (`--fmad=true`) `FFMA` Contraction Across `0137`'s Restructured EXL3 Expressions

Look at `eng/zig/build/dsv41_units.zig:3-39`:
- Precision-locked glue units (`dsv41_attn`, `dsv41_topk`, `dsv41_mhc`, `dsv41_mhc_pf`, `dsv41_pointwise`, `dsv41_glue`, `dsv41_pfglue`, `dsv41_topk_b`, `dsv41_sampling`) explicitly compile with **`"--fmad=false"`**.
- **Every EXL3 unit modified by `0137`** — `dsv41_x3ld_epi` (`line 31`), `dsv41_exl3_experts` (`line 3`), `dsv41_x3ld` (`line 4`), `dsv41_linear` (`line 7`), `dsv41_x3seg` (`line 8`), `dsv41_dense3` (`line 9`), `dsv41_pfdense_k8..16` (`lines 15-18`), and `dsv41_x3gm3` (`line 27`) — compiles with **`-O3` WITHOUT `--fmad=false`** (`--fmad=true` enabled by default!) and uses plain C++ `*`, `+`, `-` operators rather than `__fmul_rn` / `__fadd_rn`!

Under `nvcc -O3 --fmad=true`, `cicc` and `ptxas` opportunistically fuse `a * b ± c` into single-rounding `FFMA` (`fma.rn.f32`, keeping the exact 48-bit product before adding, differing by up to **0.5–1 ULP** from IEEE `FMUL` + `FADD`). `0137` altered the expression DAG, operand order, and template specialization at three hot FP32 sites executed on **every token across all 40 layers** (both prefill and `R=1` decode):

1. **Primary Site — `zig/kernels/cuda/exl3_block/x3ld_epi.cu:624-659` (`gateup_block`, 38 MoE layers × every token) + `block_moe.zig:856` (`gu_pd = 1 -> 2`):**
   - Before `0137` (`eng/.../x3ld_epi.cu:80-98`): ran sequential `fwht128(gv, lane); fwht128(uv, lane);`, then inside `#pragma unroll for (int j = 0; j < 4; ++j)` loaded scalar `__half2float(suh_d[e*N + n + j])` at the point of `v[j] = act * __half2float(...)`, followed immediately by `fwht128(v, lane)`, whose first lines (`exl3_experts.cu:82`) compute:
     `float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];`
     i.e., **`(act_0 * s_0) + (act_1 * s_1)` and `(act_0 * s_0) - (act_1 * s_1)`**!
   - Under `--fmad=true`, a symmetric two-product sum/difference `p0 ± p1` (`p0 = act_0 * s_0`, `p1 = act_1 * s_1`) can compile to `p0 = FMUL(act_0, s_0); a = FFMA(act_1, s_1, p0); b = FFMA(-act_1, s_1, p0)` **or** `p1 = FMUL(act_1, s_1); a = FFMA(act_0, s_0, p1); b = FFMA(act_0, s_0, -p1)` **or** uncontracted `FMUL`+`FMUL`+`FADD`+`FSUB`, depending strictly on SSA DAG instruction order and load-use scheduling!
   - `0137` (`0137:624-659`) replaced `fwht128(gv); fwht128(uv);` with `fwht128_pair(gv, uv, lane)`, hoisted all `sv_g[4], sv_u[4], su_d[4]` loads above the `j` loop via `uint2` `__ldg` + `__half22float2`, **and** switched `block_moe.zig:856` from `dsv41_x3ld_epi_gu_1_*` (`PD=1`) to `dsv41_x3ld_epi_gu_2_*` (`PD=2`, changing register pressure to 149–165 regs).
2. **Secondary Site — `exl3_decode.cuh:825-831`, `exl3_experts.cu:333-339`, `x3ld_epi.cu:584-591` (`fwht128` / `fwht128_pair`):**
   Replaced `(lane & m) ? o - v[j] : v[j] + o` (predicated `FADD`/`FSUB` with swapped operands `v[j] + o` vs `o - v[j]`) with integer bitcast sign-XOR `o + __uint_as_float(__float_as_uint(v[j]) ^ sgn)` across every dense and MoE Hadamard transform in prefill (`pfdense`, `x3gm3`) and decode (`x3seg`, `dense3`, `linear`, `exl3_experts`, `x3ld_epi`).
3. **Tertiary Site — `x3seg.cu:757-769` (`finish`):**
   Unrolled and hoisted `uint2` `__ldg` + `__half22float2` out of `for (int j = 0; j < 4; ++j)` (also splitting `v[j] = v[j] * HAD_SCALE * s` from `if (bias) v[j] += b`, preventing `FFMA` contraction on any biased segment).

Because BF16 activations have 7 mantissa bits (~`0.78%` step), a 1-ULP FP32 `FFMA` rounding difference flips a BF16 rounding tie roughly once every ~`2^16` values; across 40 layers × 5,120 dims, near-tied greedy argmax tokens flip in ~40% of multi-turn/summary trajectories (**10 of 23 cases** in `exact.py`, with `conv_A1 -> A2 -> A3` cascading once an early turn diverges) while the other **13 of 23** trajectories stay bit-for-bit identical!

---

## 5. Specific Question 4: Buried Bugfixes, Race Fixes & Memory-Reclaim Audit (`0138`–`0141`)

### A. Debunking the "Memory-Reclaim in `0138`" Myth
`0138` contains **zero** host or GPU memory-reclaim changes. Every memory-reclaim win cited in `docs/research/README.md:8, 16-17` (`ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, `ENGINE_MALLOC_TUNING=1`, `ENGINE_NCCL_TRIM=1`) was a **zero-rebuild environment knob already present in upstream TensorFold and already enabled by default in upstream `v1.6.1` `scripts/config.sh:256-266`**.

### B. Genuine Standalone Upstream Bugs Found Inside `0140` (and Latent `lin2` Fixes in `0137`/`0141`/`0142`)

Carefully separating **self-inflicted fixups** (repairs to bugs introduced by `0136`–`0138`) from **pre-existing bugs in untouched `#316`** yields **two high-value standalone bugfix PR candidates** plus one low-priority latent guard:

1. **[HIGH — Standalone PR Candidate] Upstream PTX Memory-Consistency-Model Ticket Race in `router_gemv.cu` and `x3ld_epi.cu` (`MODE=1`) (`0140:94-121, 157-212`):**
   - **Pre-existing bug in untouched `#316`:**
     - `eng/zig/kernels/cuda/deepseek_v41/router_gemv.cu:279-283`: Warps `0..NW-1` write router logits `a.lg` to global memory, execute `__syncthreads()` (`bar.sync`, **`.cta` scope only — does NOT make warps `1..NW-1`'s global stores visible to other CTAs!**), and `tid == 0` executes `atom.release.gpu.global.add.s32` (`router_gemv.cu:105`, which only releases **`tid == 0`'s own** prior stores and performs a **`.relaxed` read**, not `.acquire`!). The last-arriving CTA can enter `select_row` and read stale L1/L2 `a.lg` written by non-zero warps of peer CTAs!
     - `eng/zig/kernels/cuda/exl3_block/x3ld_epi.cu:270-289` (`MODE=1` `down` combine, **enabled by default via `X3LD_EPI=1`** in `scripts/config.sh:202`): Warps `0..3` store `a.y` via `st_f4_evict_last`, execute `__syncthreads()` with **no `fence.acq_rel.gpu`**, `threadIdx.x < nr` runs `atomic_add_release_gpu(tk, 1)`, and **line 286 (`if (last) *tk = 0;`) zeroes the ticket BEFORE `fence_acq_gpu()` (line 297)** and before reading `a.y`!
   - *(Contrast: `dense3.cu:252`, `x3ld_epi.cu:226` `MODE=0`, `attn_split.cuh:628,969`, and `mhc_cuda.cu:330,490` in untouched `#316` all used conservative `__threadfence()` + `atomicAdd` — `0137`/`0138` broke those, and `0140` repaired them. Only `router_gemv.cu` and `x3ld_epi.cu` `MODE=1` are genuinely buggy in untouched `#316`!)*
   - **Action:** Extract a ~35-line surgical PR fixing `router_gemv.cu` and `x3ld_epi.cu` (`MODE=1`): insert `fence_acq_gpu()` (`fence.acq_rel.gpu;`) before `__syncthreads()`, upgrade `atom.release.gpu` → `atom.acq_rel.gpu`, and move `*tk = 0` after `fence_acq_gpu()`. 100% bit-exact (`23/23`).

2. **[MEDIUM-HIGH — Standalone PR Candidate] `prompt_memo` Completely Disabled When `VISION=1` (`0140:494-521` → `zig/src/server/prompt.zig:235`):**
   - **Pre-existing bug in untouched `#316` (`eng/zig/src/server/prompt.zig:235`):**
     `if (!srv.prompt_memo.enabled or input.prefill or srv.info.vision != null or srv.info.audio != null) return null;`
     Because `VISION=1` is **on by default** (`scripts/config.sh:245`), `srv.info.vision != null` is always true in production and standard recipes — disabling the 64 MiB `prompt_memo` template/tokenization cache for **100% of text-only chat requests**, even though `memoKey` (`prompt.zig:263-264`) *already* hashes all `srv.media()` flags (`native_deepseek`, `images`, `videos`, `pdfs`, `audio`) and `prepare()` (`prompt.zig:228`) *already* guards `out.images.len == 0 and out.frames.len == 0`!
   - **Adversarial hardening note:** In `0140:503-505`, `messagesHaveMedia` checks `"image_url"`, `image_type`, and `"video_url"`. Although `server/messages.zig:132-137` expands `"file"` / `"input_file"` PDF parts into `image_type` during normalization, adding `"file"` and `"input_file"` to `messagesHaveMedia` makes the check self-contained against any future caller ordering. Also add a unit test in `prompt_memo_test.zig`.

3. **[LOW — Latent Guard Only If `TF_DSV41_LIN2_CLUSTER` Stays Supported] `lin2.cu` `lanesc_kernel` Bugs (`0137:438`, `0141:62-72`, `0142:89, 101`):**
   - In untouched `#316`, `TF_DSV41_LIN2_CLUSTER` defaults to `0` (`scripts/config.sh:209`), so `lanesc_kernel` is dead by default. However, if a user sets `TF_DSV41_LIN2_CLUSTER=1`: (a) `exl3_block_lin2.zig:81` lacks `allowDynamicShared(48 * 1024)` (launch failure at `wk=8`), (b) `lin2.cu:437` calls `store4` instead of `store_or_rot` (silently skipping `wo_a -> wo_b` Hadamard rotation!), and (c) `lin2.cu:423` triggers PDL before cluster reduction. *(Note: `lanes2_kernel`'s `pdl_trigger()` placement at `lin2.cu:101` is already fixed inside staged PR `0151` / `0148` `pr-0151.md:6`.)*

### C. Why Every Other Fix in `0138`–`0141` Is Self-Inflicted or Non-Actionable
- **`0139` `draft_temp_scale` (`0139:211,220`):** Reverts a bug introduced by `0136:247,257` (`#316` never multiplied by `x.draft_temp_scale` there).
- **`0139` + `0140` `preIngest` / `drainPreIngest` / `win_seq` / `!is_one_slot_chain`:** Repairs stream-ordering bugs in `0136`'s `preIngest`, a feature with `0.0 ms` end-to-end gain.
- **`0139` `wait_flag` `polls >= 32` + `roce.zig` `idle & 7` + `SWA_ROWS=2`:** Reverts regressions introduced by `0138`.
- **`0140` `stage_piece` `if (v16)` (`0140:12`):** Reverts intra-warp `cp.async` divergence introduced by `0138:12`.
- **`0138` `roce_verbs.zig` lazy `sock.nowNs()` + `needsReap()` (`0138:704-751`):** Micro-optimization on host Verbs post loop (not a bugfix; `0.0 ms` measurable impact).

---

## 6. Complete Patch & Sub-Patch Categorization (`0136`–`0144`)

### Category Definitions
- **RE-TEST / PR CANDIDATE:** Demonstrated or high-probability standalone performance win without accuracy/reply drift; ready for isolated A/B on `#316`. *(None of the unselected `0136`–`0144` sub-patches clear the bar for immediate perf PR ahead of `0145` JsonCopy, `0146` GPU grammar mask, and `0148` mid-M `lin2`.)*
- **BUGFIX / RESILIENCE CANDIDATE:** Fixes a verified race, silent cache disablement, or latent corruption in untouched `#316` with bit-exact outputs.
- **KEEP DEFERRED:** Sound, bit-exact idea whose effect is either sub-noise at 1–4 slots or subsumed by stronger candidates (`0145`, `0148`), worth revisiting only if targeted workloads demand it.
- **CONFIRMED DROP:** Zero or negative net gain in controlled Spark A/Bs, breaks bit-exact greedy replies, or repairs self-inflicted bugs from dropped patches.

| Patch | Sub-Patch / Component | Exact `path:line` Citations | Verdict | Rationale |
|---|---|---|---|---|
| **`0136`** | *(Excluded: `takeDevice` `top_k`)* | `dspark_slots_device.zig:341` (`0136:244`) | *(Already PR [#334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334))* | Explains **100%** of the `0136`–`0160` W1 `top_k=20` speedup (`-9.3%` `ms/rd`, `+8.7%` `tok/s`, `23/23` exact). |
| **`0136`** | `preIngest` side-stream overlap + `ingestRoundAsync` | `dspark_slots.zig:121-165`, `dspark_slots_device.zig:176-239`, `dspark_slots_ingest.zig:271-340`, `forward.zig:351`, `sampling_gpu.zig:372` | **CONFIRMED DROP** | `0.0 ms` W1 gain beyond PR #334; required two rounds of emergency race/drain fixes (`0139`, `0140`). |
| **`0136`** | `sampling.cu` FP32 SFU `ds_nuc64_chunk` + `nuc_top_merge_bf16` + `fkey` hoist | `zig/kernels/cuda/deepseek_v41/sampling.cu:10-16, 25-39, 46-76` | **CONFIRMED DROP** | `0.0 ms` measurable round gain; `ds_nuc64_chunk` switches FP64 `exp` to FP32 `expf` + `-88.0f` cutoff, altering stochastic draft nucleus sums. |
| **`0136`** | `Program.split_at` host cache | `batch.zig:86`, `batch_graph.zig:99, 108-109` | **CONFIRMED DROP** | Inactive under default `ROUND_GRAPH=1` (`b.rg.split == false`); trivial host scan only run on graph cache misses. |
| **`0136`** | `* x.draft_temp_scale` in `takeDevice`/`devLaunchRound` | `dspark_slots_device.zig:376, 447` (`0136:247, 257`) | **CONFIRMED DROP** | Confirmed double-scaling bug (reverted in `0139:211, 220`). |
| **`0137`** | `x3ld_epi` `fwht128_pair` + hoisted `half2` scales + `gu_pd=2` + `fwht128` XOR sign-flip | `x3ld_epi.cu:575-667`, `exl3_decode.cuh:825-831`, `exl3_experts.cu:333-339`, `x3seg.cu:757-769`, `block_moe.zig:855-865` | **CONFIRMED DROP** | **Causes 10/23 greedy reply drift (`DRAFTS=0` & `1`)** via `-O3 --fmad=true` `FFMA` contraction changes; `0.0 ms` `R=1` gain (`22.5` vs `22.4 ms`). |
| **`0137`** | `TF_DSV41_DENSE_PDL` default `false -> true` + `cp_async.cuh` clobber strip + ticket fence strip | `block.zig:843`, `cp_async.cuh:12-49`, `dense3.cu:305-312`, `x3ld_epi.cu:708-721` | **CONFIRMED DROP** | `DENSE_PDL=true` regressed `multi.6`/`R=48` and had already been turned back off in `0150:181` & `README.md:6`; fence strip caused PTX MCM races fixed in `0140`. |
| **`0137`** | `dense3` 32-bit `pair_frags` + `has_hi` + `x3ld` `DBUF`/`decode_tile_smem` + `x3gm3` `decode_a3` | `dense3.cu:62-208`, `experts_grouped.cuh:382-424`, `x3ld.cu:514-553`, `x3gm3.cu:451-465` | **KEEP DEFERRED** | Bit-exact integer/SMEM paths contributing to ~4% `R=12..16` speedup, **but** zero 1–2 stream gain and must be cleanly separated from `fwht128`/`x3ld_epi` float edits and verified `23/23` exact on `DRAFTS=0` before ever reconsidering. |
| **`0137`** | `lin2.cu` `lanesc_kernel` `store4 -> store_or_rot` | `zig/kernels/cuda/exl3_block/lin2.cu:438` (`0137:438`) | **BUGFIX / RESILIENCE CANDIDATE** *(low priority, with `0142:101`)* | Fixes silent missing `wo_a -> wo_b.xh` rotation when `TF_DSV41_LIN2_CLUSTER=1` (dormant by default since `LIN2_CLUSTER=0`). |
| **`0138`** | Full patch (`attn_split`, `engram_fp8`, `glue`, `kv_glue`, `mhc`, `router`, `topk`, `mailbox_common`, `roce`, `block_index`) | `0138:1-767` (14 files) | **CONFIRMED DROP** | Zero memory-reclaim code; `0.0 ms` measurable gain; introduced 3 regressions/races (`stage_piece`, PTX MCM tickets, `nanosleep(64)` + `SWA_ROWS=6`). |
| **`0139`** | Full patch (swarm fixups for `0136`–`0138`) | `0139:1-295` (10 files) | **CONFIRMED DROP** | Purely repairs bugs/regressions introduced in `0136`–`0138`; unneeded on `#316` (`dense3.cu:158` `pdl_trigger` is also dormant under `#316`'s `DENSE_PDL=false`). |
| **`0140`** | **Sub-patch A:** `router_gemv.cu` + `x3ld_epi.cu` (`MODE=1`) `fence_acq_gpu()` + `atom.acq_rel.gpu` + post-fence `*tk=0` | `router_gemv.cu:102-120`, `x3ld_epi.cu:158-210` (`0140:94-121, 157-212`) | **BUGFIX / RESILIENCE CANDIDATE** | Fixes genuine PTX MCM multi-CTA data race live in untouched `#316` (`X3LD_EPI=1` and `router_gemv` are both default-on). Bit-exact (`23/23`). |
| **`0140`** | **Sub-patch B:** `server/prompt.zig` `messagesHaveMedia` `prompt_memo` fix | `zig/src/server/prompt.zig:235` (`0140:494-521`) | **BUGFIX / RESILIENCE CANDIDATE** | Re-enables dead 64 MiB `prompt_memo` cache for all text-only requests when `VISION=1` (recipe default). Add `"file"`/`"input_file"` check + test in `prompt_memo_test.zig`. |
| **`0140`** | **Sub-patch C:** `drainPreIngest`, `win_seq`, `stage_piece` revert, `attn_split`/`mhc`/`dense3` fence fixups, `phases.zig` | `0140:3-93, 122-156, 214-493` | **CONFIRMED DROP** | Repairs self-inflicted `0136`/`0137`/`0138` bugs; `phases.zig` log fallback is diagnostic-only; `calibConfigId` missing-key hygiene is minor. |
| **`0141`** | `PlanLink.hold()` + `single_hca_bytes=16384` + `calibConfigId` v16 | `batch*.zig`, `dspark_slots*.zig`, `mailbox_ce.cuh:86`, `roce_guard.zig:101` (`0141:76-191, 208-227`) | **CONFIRMED DROP** | `0.0 ms` W1 gain (`pol` `34.4 / 44.8 ms`); `single_hca_bytes=16384` halves CX7 rails on 10 KiB `R=1` exchanges; `PlanLink.hold()` adds un-flushed state-lag risk. |
| **`0141`** | `lin2.cu` post-epilogue `pdl_trigger()` + `acq_rel` fences | `zig/kernels/cuda/exl3_block/lin2.cu:11-72` (`0141:3-75`) | **BUGFIX / RESILIENCE CANDIDATE** *(partially in `pr-0151.md`)* | `lanes2_kernel` `pdl_trigger()` move is already included in staged `0148`/`pr-0151.md`; `lanesc_kernel` fix only matters if `LIN2_CLUSTER=1` is kept. |
| **`0141`** | Engram prefill `bulk_limit = 256` (down from `16384`) | `zig/src/families/deepseek_v41/engram_rows_linux.zig:203` (`0141:192-207`) | **KEEP DEFERRED** | Prevents 2,048-row cold prefill batches from evicting hot decode Engram LRU entries (`cap = 524,288`), but unproven in an isolated mixed prefill+decode A/B on `#316`. |
| **`0142`** | `dense3` `RH=16` (64 KiB dynSMEM), post-`L14` `gatedEnd()`, `shardIndexAll()`, `cli.zig` `--vision-image-cache-mib` | `dense3.cu:15`, `exl3_block_dense.zig:64,76`, `engram_gate_fwd.zig:134-149`, `engram_host.zig:159-176`, `cli.zig:232` | **KEEP DEFERRED** | Bit-exact and clean (`R=16` `-0.95 ms`), but `0.0 ms` gain on 1–2 streams and `R=13..16` is narrow once `0148` (`lin2` `M=17..64`) handles wide batches. |
| **`0142`** | `lin2` `twoTile` cluster gate + `has_hi[u]` + `lanesc` `allowDynamicShared(48*1024)` | `lin2.cu:27-50`, `exl3_block_dense.zig:89`, `exl3_block_lin2.zig:101` | **BUGFIX / RESILIENCE CANDIDATE** *(low priority, `LIN2_CLUSTER=1` only)* | Fixes `CUDA_ERROR_INVALID_VALUE` launch failure (`>48 KiB` SMEM at `wk=8`) and `M=1..16` regression when `TF_DSV41_LIN2_CLUSTER=1`. |
| **`0143`** | Full patch: MoE direct RDMA (`x3ld_epi.down -> mhc_cuda`) + zero-bounce `wo_b`/`kGather` | `0143:1-1083` (21 files) | **CONFIRMED DROP** | `0.0%` gain in controlled `all` vs `none` A/B (`34.0–34.3` vs `34.4 ms/rd`), `+0.2..+1.1 ms` `R=8..16` tax, 1,083 lines of fragile `.sys`-scope RDMA synchronization that needed multiple follow-up bugfixes (`0144:75`, `0146:256`). |
| **`0144`** | **Sub-patch A:** `draft/costs.zig` greedy `verify_multi - 0.35` + `C5/C6` slope | `zig/src/families/deepseek_v41/draft/costs.zig:128-169` (`0144:122-170`) | **CONFIRMED DROP** | **Actively regresses `C4`/`C6` prose by 3–6%** by exposing greedy & `C=6` streams to `calib_gpu.zig`'s `+11.83..+13.25 ms` `R=12->13` cliff, cutting $K$ by 15–18%. |
| **`0144`** | **Sub-patch B:** Routed-expert L2PF (`dsv41_l2pf_experts_ptrs_bulk`, `TF_DSV41_L2PF_EXPERTS=64`) | `l2pf.cu:12-27`, `block_moe.zig:83-108`, `kernels_*.zig` (`0144:3-27, 83-120, 349-468`) | **CONFIRMED DROP** | Regressed `multi.6` by `-3.33 tok/s` and ate `2.4 / 1.4 GiB` free RAM in its own 2026-12-21 A/B; zero W1 gain in `all` vs `none`. |
| **`0144`** | **Sub-patch C:** DSpark `ds_zero_bounce` + `L.moe` 3D `[1,n,D]` view fix | `block_moe.zig:75`, `dspark_emit.zig:276-347` (`0144:70-76, 266-347`) | **CONFIRMED DROP** | Depends on / repairs `0143`; `0.0 ms` measurable gain in `all` vs `none`. |
| **`0144`** | **Sub-patch D:** TensorPop `SuffixIndex` / `SuffixLookup` `tryCursor` + `max_index_tail=65536` + `max_scan=256` + `loop_max_period=32` | `proposer.zig:36-52`, `stream.zig:62`, `draft/lookup.zig:180-263` (`0144:28-65, 173-264`) | **KEEP DEFERRED** | Safe, bit-exact algorithmic bounds (`json_copy.zig` already got cursor lock-on in `pr-0150.md`); keep in reserve if >64K cold-prompt round-1 suffix-index latency is targeted later. |


---

# Part 2: Session, Scheduler, Infra & Test Patches 0150–0160, Prior Sessions & Recipe Settings

# Carbon Adversarial Review — Part 2: Patches `0150`–`0160`, Session Store, Scheduler, Fabric & Recipe Settings

- **Date:** 2026-12-25
- **Repository:** `../DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (branch `integrate/perf-v1.6.1` @ `48d2e2d`, based on upstream `v1.6.1` `1035d44`)
- **Upstream Target Base:** `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` PR [#316](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/316) (`937dbe8`, patch `0138` `SESSION_REWIND`)
- **Open Sibling PRs:** [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331) (`0146`–`0147` = local `0155`–`0156`), [#334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) (`0148` = `top_k` device draft retention from `0136`, cross-referenced with issue/PR [#335](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/335))
- **Mode:** Strictly read-only forensic audit (zero repo files, git refs, PRs, or Spark nodes touched).

---

## 0. Critical Up-Front Correction: Actual Patch Filenames & Renumbering Genealogy (`0150`–`0160`)

Several patch titles often cited from memory do **not** match the actual patch files in `zig/patches-upstream/`. Across three rebases (`v1.5.0` → `v1.5.2` `fix/review-0136-0143` → `v1.6.1` `integrate/perf-v1.6.1` → `#316` scratchpad worktrees), patch numbers shifted four times and one patch (`study logs`) was dropped before `v1.6.1`. Every claim below is anchored to the **exact patch file** in `zig/patches-upstream/`:

| `v1.6.1` # | Actual File in `zig/patches-upstream/` | Pre-`v1.5.2` # | `v1.5.2` (`main`) # | `#316` Worktree # | Brief's Assumed Title vs Actual Mechanism |
|---|---|---|---|---|---|
| **`0150`** | `0150-tests-0150-repair-the-host-tests-and-launch-contracts-after-0122-0135.patch` | `0136` | `0138` | *(omitted)* | Matches brief. *(Note: on `v1.5.2` commit `ee569a82dd`, `0150` was `study logs` `PROMPT_LOG`/`DRAFT_LOG`, omitted from `integrate/perf-v1.6.1` per `main:decisions.md:107`.)* |
| **`0151`** | `0151-sessions-0151-a-full-disk-costs-the-cache-not-the-request.patch` | `0137` | `0139` | `wt/sess` `0148` | Matches brief (`fstatfs` 8 GiB floor + TP=2 rank-agreed `parkFailed` drop/trim). |
| **`0152`** | `0152-sessions-0152-write-saved-sessions-to-NVMe-in-the-background.patch` | `0143` | `0145` | `wt/sess` `0149`* | Brief called it `session-writes-happen-off-the-request-path`; actual file enables `TF_DSV41_SESSION_ASYNC=1` (`settleReady(4)`, `parking()`, `planSpill` in-flight accounting). *`wt/sess` `0149` adds a mandatory `#316` `findInside` fix missing from repo `0152`. |
| **`0153`** | `0153-core-0153-count-a-prompt-s-last-pass-as-prompt-time.patch` | `0144` | `0146` | *(omitted!)* | **MISMATCH:** Brief assumed `0153` was a sessions patch (`skip-a-disk-session-write...` — no such patch exists). Actual `0153` is a **`core/lane_rounds.zig` scheduler accounting fix** billing `runFinals` to `piece_s` instead of `decode_s`. |
| **`0154`** | `0154-sessions-0154-an-admission-waits-only-for-the-writes-whose-pages-it-ne.patch` | `0145` | `0147` | `wt/sess` `0150` | **MISMATCH:** Brief assumed `0154` released a store mutex across disk I/O (`sessions/store.zig` has no store mutex; `Runner` has a queue mutex only). Actual `0154` replaces `settleAll()` with `Store.settleFor(need)` in `applyAdmit`. |
| `0155` | `0155-tokenizer-0155-keep-a-chat-s-messages-between-normalized-role-tokens.patch` | `0146` | `0148` | PR #331 `0146` | In open PR [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331). |
| `0156` | `0156-server-0156-look-for-a-chat-s-reply-openers-once-not-from-every-turn.patch` | `0147` | `0149` | PR #331 `0147` | In open PR [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331). |
| **`0157`** | `0157-core-0157-let-a-prompt-s-debt-outlive-it-and-owe-nothing-for-a-read-beside.patch` | — | `0151` | `wt/fair` `0151` | **MISMATCH:** Brief called it `dsv41-0157-depth-planner-fair-share-across-concurrent-slots` (confusing it with `draft/depth.zig` `DEPTH_FAIR`). Actual `0157` modifies **`kv/sched.zig` prefill/decode `Fairness`** (`PREFILL_CARRY_S` + `PREFILL_OWE_ALONE`). |
| **`0158`** | `0158-dsv41-0158-decode-a-prompt-piece-s-Engram-rows-faster-on-helper-threads.patch` | — | `0152` | *(not staged)* | CPU Engram lookup/LUT optimizations + opt-in `TF_DSV41_ENGRAM_DECODERS` (`Crew`) + opt-in `TF_DSV41_ENGRAM_SQPOLL`. |
| **`0159`** | `0159-tp-0159-the-RoCE-region-in-2-MiB-pages-if-asked.patch` | — | `0153` | *(not staged)* | Opt-in `TF_TP_ROCE_HUGEPAGES=1` (`MADV_HUGEPAGE` + 2 MiB-aligned `Roce.region` before `ibv_reg_mr`). |
| **`0160`** | `0160-tp-0160-the-fused-MoE-exchange-in-two-column-halves-if-asked.patch` | — | `0154` | *(not staged)* | Opt-in `TF_TP_ROCE_HALVES=1` splitting **decode-only** direct-RoCE MoE `x3ld_epi.cu` → `mhc_cuda.cu` exchange into two 2,560-col halves across HCA 0 & HCA 1. |

*(Note: Pre-rebase `0143` = `count-piece-gpu-time-as-prefill` was dropped during the `v1.6.1` re-layering because upstream `v1.6.0` integrated PR #287 identically as `0120-core-0120-count-piece-gpu-time-as-prefill.patch`, `main:notes.md` "Re-layered branch integrate/perf-v1.6.1".)*

---

## 1. Summary Verdict Matrix

| Item | Target / Scope | Category | Evidence Summary & Action |
|---|---|---|---|
| **`0151`** (`sessions` full-disk floor & TP=2 `parkFailed` agreement) | Engine + `config.sh` | **BUGFIX / RESILIENCE CANDIDATE** | **Unbundle from `0152`/`0154` and open PR.** Fixes confirmed 2026-12-22 production outage where `NoSpaceLeft` fails live user requests (`store.zig:336`) and asymmetric rank disk usage desyncs TP=2 ranks. Zero `async_io`/kernel risk; `66/66` `test-sessions` pass (`park_failure_test.zig`). |
| **`0157` (Part B only: `PREFILL_OWE_ALONE=0`)** | `kv/sched.zig` | **BUGFIX / RESILIENCE CANDIDATE** *(or **RE-TEST / PR CANDIDATE**)* | **Split from `PREFILL_CARRY_S`.** Fixes unconditional `kv/sched.zig` bug where a cold prefill running alone builds phantom debt (`8+ s`) and stalls for ~200 decode rounds when a short chat joins (`W10`: `36.2 -> 32.7 s`, `-9.7%`). Already merged in `ashhart/TensorFold#11167` (`upstreaming-plan.md:10`). |
| **`0153`** (`lane_rounds.zig` bill `runFinals` to `piece_s`) | `core/lane_rounds.zig` | **BUGFIX / RESILIENCE CANDIDATE** | Fixes accounting inversion in upstream `0120` (#287) where non-joined `runFinals` (~50–80 ms CED replay) runs inside `t1..t2`, paying down `fair.debt` instead of charging `piece_s`. 105 lines, deterministic `Fake` test, zero knobs, bit-exact. Pair with `OWE_ALONE` or submit standalone. |
| **Script: `session_cache_check` (`SESSION_DISK_KEEP=2`)** | `scripts/nodes.sh` (`ed228c8`) | **BUGFIX / RESILIENCE CANDIDATE** | Upstream `v1.6.1` still lacks orphan `<compat>/rank<r>` cleanup (`SESSION_DISK_GIB` bounds one folder only; 4 folders filled `/` on 2026-12-22 and triggered untrimmed-TLC `4.5 GB/s -> 35 MB/s` collapse). |
| **Setting: `PREFILL_DECODE_ROWS` `512 -> 1024`** | `scripts/config.sh:145` | **RE-TEST / PR CANDIDATE** | Measured 6× (`2026-12-22_repo_review_and_experiment_plan.md:373`): `W2` 20K reader TTFT **`20.8 -> 17.5 s` (`-15.9%`)**, writer max pause `0.32 -> 0.51 s`. Needs a clean 2-start ABBA on `#316` at 4 slots as a documented throughput/pause trade-off. |
| **Settings: `GRAPHS_MAX=24->96`, `PROGRAMS_MAX=64->256`, + lossless half of `k-set`** | `scripts/config.sh:118-119,190-193` | **RE-TEST / PR CANDIDATE** | **Missed in `kout` review:** `k-set` gave **`+11.5%` cold 100K read (`2,849 -> 3,177 tok/s`)** (`wait-k2.txt:3,6`) and was rejected whole because `PF_MOE_FP8=1` changed replies (`9/23`). The bit-exact subset (`PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256` where serving holds 80 graphs vs cap 24) was never isolated! |
| **`0152` + `0154`** (`SESSION_ASYNC=1` + `settleFor(need)`) | `sessions/` + `sessions_gpu.zig` | **KEEP DEFERRED** | Real eviction win (`780–870 -> 304–352 ms` on 200K eviction), **but two real blockers found:** (1) repo `0152` lacks the `#316` `Store.findInside` in-flight park guard (only in `wt/sess` `0149`, tree `5891b04`); (2) `sessions/jobs.zig:82-145` uses **one FIFO queue** for `.park` and `.restore`, head-of-line blocking NVMe restores behind up to 4 background `writeFile`+`fdatasync` jobs (`9–11 s` stall on `w1` vs `1.5 s` on `s1`). |
| **`0157` (Part A: `PREFILL_CARRY_S=1`)** | `kv/sched.zig` | **KEEP DEFERRED** | Trade-off knob, not a net win at recipe defaults (`PARALLEL=4`, `PREFILL_DECODE_ROWS=512`): `f1` measured `W7` writers `41% -> 40%` while turn TTFT regressed `+16%` (`pr-campaign-316.md:10`). Only helps when `PREFILL_DECODE_ROWS >= 1024` (`18% -> 51%`). |
| **Settings: `ENGINE_NCCL_TRIM=0` (`settrim`) & `ENGRAM_CACHE=1468006` (`seteng`)** | `scripts/config.sh` | **KEEP DEFERRED** | On `#316`: `settrim1` (`37.76 / 48.06 ms`, `2,841 tok/s`) and `seteng1` (`37.43 / 48.01 ms`, `2,850 tok/s`) matched baseline (`23/23` exact, zero W1 gain). Note `settrim1` omitted `NCCL_PASSTHROUGH=1`, which may explain ~1% cold-read delta in `ab-perf-v1.6.1`, too small to prioritize. |
| **`0150`** (`repair host tests and launch contracts after 0122-0135`) | `contract/` + `deepseek_v41/*_test.zig` | **CONFIRMED DROP** *(extract 2-line `grammar_mask` contract only if `0146` ships)* | Purely repairs breakage introduced by local `0136`–`0149`. Fixes **zero** pre-existing `#316`/`v1.6.1` failures, fails to compile without `0136`–`0149`, and conflicts with PR `#317` (`ov/317.err`). |
| **`0158`** (`Engram helper threads` + `SQPOLL`) | `engram_io.zig`, `engram_rows_linux.zig` | **CONFIRMED DROP** | **Was** tested on long cold prefill (`96K` cold read: `3,246 vs 3,246 tok/s`, `0.0%` gain — CPU work was already hidden behind GPU under `PREFETCH_AHEAD=1`), AND `ENGRAM_DECODERS=4` + `ENGRAM_SQPOLL=1` regressed decode **`+29% ms/round`**. |
| **`0159`** (`RoCE region in 2 MiB pages`) | `fabric/tp/roce*.zig` | **CONFIRMED DROP** | Measured `33.63 vs 33.47 ms/round` (`+0.48%`, noise) and `0%` cold-read gain. Large prefill allreduces (`> 1 MiB` / `> ~100 rows`) exceed `TF_TP_MAILBOX_MAX_KB=1024` (`Roce.fits == false`) and use NCCL, while the `4 MiB` RoCE mailbox fits permanently in CX-7 MTT / GB10 SMMU TLBs at 4 KiB pages. |
| **`0160`** (`fused MoE exchange in two column halves`) | `mhc_cuda.cu`, `x3ld_epi.cu`, `fabric/tp/` | **CONFIRMED DROP** | Hard-depends on un-upstreamed `0143` (`moe-direct-rdma`), **never runs on prefill** (decode `x3ld_epi` → `mhc_cuda` only), measured `0%` gain, doubles RDMA WQE/doorbells (`40 -> 80`/round), and has `< 0.5%` theoretical ceiling even at `M=64`. |
| **Settings: `PF_MOE_FP8=1` + `PF_MOE_BF16_Y=1` + `PF_ROUTER_TC=1`** | `scripts/config.sh:178-180` | **CONFIRMED DROP** *(as default flip)* | Already upstream as opt-in (`0129`–`0130`); drives cold-read `+11.5%` in `k-set` (`2,849 -> 3,177 tok/s`) but changes replies (`9/23` `exact.py` parity), violating bit-exact/output-preserving default rules (`decisions-20261222.md:9`). |

---

## 2. Patch-by-Patch Forensic Audit (`0150`–`0160`)

### 2.1 Patch `0150`: `0150-tests-0150-repair-the-host-tests-and-launch-contracts-after-0122-0135.patch`
- **Category:** **CONFIRMED DROP** *(with 3-line cherry-pick into a standalone `0146` GPU Grammar Mask PR if opened)*
- **Origin:** Created 2026-12-22 (`dbff39c` as `0136`, renumbered `0138` on `v1.5.2` and `0150` on `integrate/perf-v1.6.1`) in response to `docs/research/2026-12-22_repo_review_and_experiment_plan.md:48-61` (§3.1: *"Host tests regressed between `0121` and `0135`"*).
- **Key Question — Did `0150` fix ANY pre-existing upstream `#316` / `v1.6.1` test failures, or ONLY damage from local `0136`–`0149`?**
  - **100% local `0136`–`0149` damage only.** Every hunk of `0150` maps 1-to-1 to local `0136`–`0149`:
    1. `zig/src/core/contract/dsv41_1214_records.zig:15-21` + `zig/src/families/deepseek_v41/catalog_geometry.zig:193-199` + `launch_bounds_test.zig:265` (`70 -> 77`): registers 7 kernels added exclusively by local `0146` (`dsv41_grammar_mask`, `dsv41_l2pf_experts_ptrs_bulk`), `0147` (`dsv41_draft_chain_search_greedy`), and `0149` (`dsv41_i4_had_v`, `dsv41_i4_had_k_t`, `dsv41_i4_build`, `dsv41_ds_int4_head`).
    2. `zig/src/core/contract/dsv41_pending_1.zig:33-64` & `dsv41_pending_2.zig:76-104`: updates dynamic SMEM `49152 -> 65536` (`lanes_linear_kernel`) and `40960 -> 49152` + `opt_in = true` (`lanesc_kernel`) changed by local `0141`–`0142`.
    3. `zig/src/cuda/roce_post_test.zig:116-146`: mocks `cuLaunchKernelEx` for `RoCE sumF32` PDL added by local `0147`.
    4. `zig/src/fabric/tp/collective.zig:159-167` (`Collective.without_paths`) + 11 `*_test.zig` files (`0150:204-512`): fixes null-vtable crashes when `Forward.init` calls `comm.roceDirect()`, introduced by local `0143` (`moe-direct-rdma`), plus `.split_at = null` in `program_test.zig:373` from local `0147`.
    5. `zig/src/families/deepseek_v41/block.zig:181` & `serve_engine.zig:487`: aligns `TF_DSV41_DENSE_PDL` default `true -> false` from local `0137`/`0141`.
  - **Proof against pre-existing `#316` / `v1.6.1` failures (from `/tmp/claude-1000/s/837590526961/scratchpad/`):**
    - **`test-dsv41-draft` (6 pre-existing failures on `#316`, `f-base-draft.txt:1-6`):** `calib_measure_test` (×2), `golden_test` (×2), `lanes_test` (×1), `serve_knobs_test` (`TF_DSV41_PF_DENSE=fused`, ×1). `0150` touches none of them (`2026-12-22_repo_review_and_experiment_plan.md:438`: intentional divergence from Python reference).
    - **`test-dsv41-forward` (5 pre-existing failures on `#316`, `a.txt:1-5` / `b.txt:1-5`):** `emit_pins_test` (×3) and `world3_emit_test` (×2). `0150` touches none of them.
    - **Bonus Adversarial Catch — Stock `v1.6.1` ALSO fails `test-dsv41-bounds-host` (1 failure) and `test-dsv41-cuda-host` (2 failures), and `0150` does NOT fix them either!** Comparing `host/stock.txt:2-3` (`v1.6.1` plain) with `host/branch.txt:2-3` (`v1.6.1` + `0136`–`0160` including `0150`), **both** fail `launch_bounds_test` (`error.MissingContract` at `launch_bounds_test.zig:26`) and `catalog_test` (`expected 1, found 0` at `catalog_test.zig:16`)! Why? Because when upstream `v1.6.0` (`9bb74e4`) merged community PRs `#257`/`#262` as `0129`–`0131`, upstream omitted contract records for `0129`–`0131`'s new kernels (e.g., `narrow_kernel<3,4>/<5,8>/<6,8>` in `0131-dsv41-0131-c1-decode-turbo-and-dsml-fix.patch:116-118,615` and `tf_dsv41_router_select_logits` / `gm3` in `0129`–`0130` — which had been patched locally on `v1.5.0` in commits `6884b66c` and `2dfb8d20`, `engine-build-and-rollout.md:26`, and lost when upstream's versions replaced them!).
    - Finally, `0150` conflicts directly with upstream open PR `#317` on `launch_bounds_test.zig:112` (`ov/317.err:1-2`).
  - **Action:** Drop `0150` as a standalone patch. However, if the **GPU Grammar Mask** half of `0146` is opened as a standalone PR on `#316`, carry over the single `dsv41_grammar_mask` contract entry (`0150:15`, `0150:194`, `launch_bounds_test.zig` `+1`).

---

### 2.2 Patch `0151`: `0151-sessions-0151-a-full-disk-costs-the-cache-not-the-request.patch`
- **Category:** **BUGFIX / RESILIENCE CANDIDATE (High Priority — Unbundle & Open PR)**
- **Origin:** Production outage on **2026-12-22** (`2026-12-22_repo_review_and_experiment_plan.md:250-255`, `ssd-trim-and-session-writes.md:10-16`). Four `<compat>/rank<r>` session directories (~64–80 GiB each) filled `/` to 100% on both Sparks; every prompt >= ~3,000 characters failed with `error.NoSpaceLeft` because `Store.settle` (`zig/src/sessions/store.zig:336` in stock `v1.6.1`) propagates `.park` write errors up through `Sessions.save()` / `Sessions.prompt()` / `applyAdmit()`, aborting the live HTTP request!
- **What `0151` Fixes (and Why Stock `v1.6.1` + `#316` Is Vulnerable in Two Ways):**
  1. **Request survival + 8 GiB free-space floor (`zig/src/sessions/disk.zig:146-155,163-164,247`):** Checks `fstatfs` `bavail * bsize < lay.head.total +| d.opts.floor` (`TF_DSV41_SESSION_DISK_FLOOR_GIB`, default `8 GiB`, `0` disables) before writing `.tmp`. Prevents session cache files from exhausting root disk space needed by containerd, logs, and NVMe TLC spare blocks (which caused sustained write speed to collapse from `4.5 GB/s` to `35–150 MB/s` in `ssd-trim-and-session-writes.md:10`).
  2. **TP=2 Cross-Rank Lockstep Agreement (`sessions_gpu.zig:105-109`, `store.zig:351-356,441-454`):** In `world = 2`, head and worker disks never have identical free bytes (vision sidecar, Docker layers, logs differ). On stock `v1.6.1`, if rank 1 hits `NoSpaceLeft` while rank 0 succeeds, rank 0 registers the `.tfs` file and evicts from RAM while rank 1 errors out and leaves the entry in RAM — **permanently desynchronizing the two ranks' session indexes and KV pools**. `0151` wires `graphs.Agreement` into `Store.agree`: both ranks AND their `j.err == null` verdicts; on any `diskFault` (`NoSpaceLeft`, `WriteFailed`, `OpenFailed`, `SyncFailed`, `RenameFailed`), a succeeding rank unlinks its unindexed file (`d.discard`, `disk.zig:299-304`), and **both ranks** drop the cache entry (`s.drop(j.entry)` so it does not stay in RAM to fail every future save) and trim `2 * logical_charge` from `d.used` (`trimDiskTo`, `store.zig:449-453`).
- **Verification & Independence Check:**
  - **Zero dependency on `0152` or `0154`:** `0152` depends on `0151`'s `Store.agree` (`main:decisions.md:133`: omitting `0151` broke build at `store.zig:399: no field named 'agree'`), **not** vice versa. `0151` leaves `async_io = false` untouched, changes zero kernels/drafts/prefill scheduling, and cannot cause the `w1` background-write stall.
  - **Already cleanly ported onto `#316`:** Staged in `/tmp/claude-1000/s/837590526961/scratchpad/wt/sess/zig/patches-upstream/0148-sessions-0148-a-full-disk-costs-the-cache-not-the-request.patch` (plus the `SESSION_DISK_FLOOR_GIB` half of `stage/sess-recipe.diff`).
  - **Host & Script Tests Verified:** `host/sess/test-sessions.log:6` (**66/66 passed**, including the new 161-line 2-rank multithreaded asymmetric-outage + recovery test in `zig/src/sessions/park_failure_test.zig`), `test-dsv41-env-host`, `test-dsv41-startup-env-host`, and `q316-sess.log` (`202/202` script tests passed).
  - **Why it was parked:** Purely an artifact of bundling `0148`–`0150` into `perf/background-session-writes` during a "validated speedups first" campaign (`pr-campaign-316.md:8`, `continue.md:106`). Unbundling `0151` (renumbered after open PRs) gives a high-value, zero-regression upstream resilience PR.

---

### 2.3 Patches `0152` + `0154`: Background Session Writes & Partial-Settle Admission
- **Files:**
  - `0152-sessions-0152-write-saved-sessions-to-NVMe-in-the-background.patch`
  - `0154-sessions-0154-an-admission-waits-only-for-the-writes-whose-pages-it-ne.patch`
- **Category:** **KEEP DEFERRED** *(Real tail-latency win, but blocked on two concrete architectural/porting issues identified below)*
- **Origin:**
  - `0152` (`2026-12-22`, `ssd-trim-and-session-writes.md:11-18`, `2026-12-22_repo_review_and_experiment_plan.md:258-261`): `SESSION_RAM_MIB=256` bounds host snapshot state (`~12.6–20 MB`/entry, ~13–20 entries, `opt0143_prod_workload_frontier_combined_carbon.md:35`), so evicting a 200K–400K session (`340–680 MB`/rank) stalled the evicting request synchronously in `s.store.settleAll()` (`+450–500 ms` on trimmed SSD, `2–9.4 s` on untrimmed SSD; `36%` of lone small turns `>256K` stalled `>1 s` in prod 12-15..12-22). `0152` flips `TF_DSV41_SESSION_ASYNC` default to `1`, replaces `settleAll()` after `save`/`prompt` with `settleReady(most_parks = 4)`, subtracts in-flight `parking()` bytes in `trimRam`, and counts in-flight park pages in `planSpill`.
  - `0154` (`2026-12-22`, Carbon 7-model review item `C03`, `opt0143_prod_workload_frontier_combined_carbon.md:18,97`): `0152`'s `applyAdmit` (`0152:214`) still called `settleAll()` whenever `spills.len > 0 or available() < need`, recreating a multi-park convoy stall. `0154` replaces it with `Store.settleFor(need)` (`0154:15,29-36`), settling FIFO pending parks only until `pool.available() >= need`.
- **Earlier Measurements vs `#316` Re-Test (`w1` on 2026-12-25):**
  - **2026-12-22 (`165b0e41ae61` on `v1.5.0`/`v1.5.2`, `--append-contexts 100000,200000`):** Small prompts evicting a 200K session improved from **`780–870 ms` (`SESSION_ASYNC=0`) → `304–352 ms` (`SESSION_ASYNC=1`)** (`-55% to -61%`, `2026-12-22_repo_review_and_experiment_plan.md:374`).
  - **2026-12-25 (`w1` = `b29c14332f89` vs `s1` = `30d4ab4b63af` on `#316`, `--append-contexts 100000,200000,400000`, 1 leg before `STOP`):**
    1. `W8/other` median changed by only **`-3%`** (`pr-campaign-316.md:14`).
    2. One `400K` NVMe restore took **`9–11 s`** vs **`1.5 s`** on baseline `s1` (`pr-campaign-316.md:14`, `continue.md:123`, `stall.sh:15`).
- **Root-Cause Diagnosis of Both Blockers (Verified in Source):**
  1. **BLOCKER 1 — Repo `0152` Is Unsafe on `#316` Without the `wt/sess` `0149` `findInside` Fix:**
     - `#316` (`0138-resume-edited-prompt.patch`) adds `Store.findInside` (`store.sess.zig:193-203`) and `Sessions.resumeHit` rewind (`sg.sess.zig:542-550`). When an entry is in RAM with a background park in flight (`e.ram == true` and `e.extra.job != null`), `applyAdmit` (`settleFor`) can settle that park *between* planning and `resumeHit`, flipping `e.ram` to `false`. An NVMe rewind must restore the *entire* longer entry (`e.pos`) into the slot before rewinding, which fails (`OutOfReservation` / `damaged = true`) if `pagesFor(e.pos) > pagesFor(prompt.len)`!
     - Repo `zig/patches-upstream/0152-...patch` (cut onto `v1.6.1` without `#316`) **lacks** this guard. It **was** fixed and unit-tested in `/tmp/claude-1000/s/837590526961/scratchpad/wt/sess/zig/patches-upstream/0149-...patch:199-208,246-255,487-515` (tree `5891b04059b113dfbe9f4cd930f2a487f46c7ad5`). Never use repo `0152` directly on `#316`.
  2. **BLOCKER 2 — Single FIFO Tier Thread Head-of-Line Blocks `.restore` Behind Queued `.park` Writes (`sessions/jobs.zig:78-145`) + Two `ab_bench.py` `W8` Flaws:**
     - In `zig/src/sessions/jobs.zig:82-145`, `Runner` has **one single worker thread** (`thread: ?std.Thread`) draining **one strict FIFO queue** (`queue: std.ArrayList(*Job)`) for **both** `.park` (background writes + `linux.fdatasync`, `disk.zig:277`) and `.restore` (foreground request waits!).
     - Under `SESSION_ASYNC=1`, `save()`/`prompt()` leaves up to `most_parks = 4` `.park` jobs in `Runner.queue`. When a subsequent request triggers an NVMe `beginRestore()` (`store.sess.zig:261`), `Runner.submit()` appends the `.restore` job **behind** all queued `.park` jobs, and `Store.settle()` blocks the entire engine round in `Runner.wait(j)` until every preceding `.park` finishes writing hundreds of MBs and `fdatasync`ing on both ranks!
     - In `ab2.py:250-258` (`w8`):
       - **(a) Why `W8/other` median showed only `-3%`:** `w8` sends `evictions = 24` small `1,500`-token chats (`~2.7 MB` each) per rep (`ab2.py:254-255,535`). Only **1 out of 24** (`4.2%`) evicts the `400K` (`~700 MB`) base session; the other 23 either fit in RAM or evict a tiny `2.7 MB` `W8/other` entry (`<2 ms` write). The **median** of `n=144` completely masks a `4.2%` tail event (it appears only in `p95`/`p99`/`max`, cf. `w8.sh:6`).
       - **(b) Why `W8/400K+500` stalled `9–11 s` on `w1`:** Line `256` calls `nvme_settled()` **without `self.a.peer_shell`** (unlike `w6` at line `220`), so rank 1 (`<spark1-ip>`) could still be flushing background writes; then line `257` (`W8/400K+500 evicted`) restores 400K (`~700 MB`) and immediately queues a new `400.5K` background `.park` (`~700 MB`), and **0 ms later** line `258` (`W8/400K+500 again`) branches at `400K` (`405,344 > 400,500`, so `#316` `findInside` declines and `find` hits the `400K` NVMe file again!), queuing a `700 MB` `.restore` **directly behind** the `700 MB` `.park` + `fdatasync` on `Runner`'s single FIFO thread!
- **What Would Unblock `0152`+`0154` Later:** Give `.restore` jobs priority ahead of not-yet-started `.park` jobs in `Runner.loop` (`jobs.zig:131-140`), pass `self.a.peer_shell` to `nvme_settled()` in `ab_bench.py:256`, and benchmark `SESSION_ASYNC=0` vs `1` on one image using a workload where every eviction is a 200K+ session. Until then, **KEEP DEFERRED**.

---

### 2.4 Patch `0153`: `0153-core-0153-count-a-prompt-s-last-pass-as-prompt-time.patch`
- **Category:** **BUGFIX / RESILIENCE CANDIDATE**
- **Origin:** Caught by Carbon & Neon (`2/7`) in the 2026-12-22 7-model review (`docs/research/opt0143_prod_workload_frontier_combined_carbon.md:15,37,54,98`, item `C04`; verified in `2026-12-22_repo_review_and_experiment_plan.md:293` as pre-`v1.5.2` patch `0144`).
- **Mechanism (`zig/src/core/lane_rounds.zig:11-36`):**
  - Upstream `0120` (`0120-core-0120-count-piece-gpu-time-as-prefill.patch`, PR #287) added `rd.vtable.sync` before `t1` so intermediate prefill pieces charge `piece_s = t1 - t0` instead of `decode_s = t2 - t1`.
  - However, a prompt's *final pass* (`runFinals(h)` → `finishPrompt`, which in DSV41 `.replay` mode executes the 20-layer, 127-row CED decoder replay + final logit projection, ~50–80 ms) runs **after `t1`** (`lane_rounds.zig:16,29`).
  - Without `0153`, `finals_ns` is included in `decode_s = t2 - t1`, which `Fairness.after` (`kv/sched.zig:36`) **subtracts from `f.debt`** (`f.debt -= round_s`)! Thus a finishing prompt's expensive CED replay was counted as *repaying* active decoders instead of *owing* them. `0153` measures `finals_ns` (including `rd.vtable.sync` when `join == true` and `activeCount() > 0`) and passes `(t1 - t0 + finals_ns, t2 - t1 - finals_ns)` to `rd.vtable.after`.
- **Impact & Testing Gap Note:**
  - Under stock `PREFILL_CARRY_S=0`, `Fairness.after` zeroes `f.debt` whenever `!prefilling` (`kv/sched.zig:39-42`). Hence on stock defaults `0153` only alters scheduling when **two or more prompts overlap/queue** while streams decode (e.g., `W4`/`W5`/`W9` bursts), **or** when `0157` (`PREFILL_CARRY_S > 0`) is enabled.
  - **Notable omission in `wt/fair` (`f1`):** When `wt/fair` was staged on `#316` (`2026-12-25`), `0153` was left out! Consequently, in `f1`'s `W7` test (`1,500`-token turns = 3 pieces at `512` rows), every 3rd piece's `runFinals` (~50–60 ms) drained `fair.debt` instead of adding to it.
  - **Verdict:** Clean, 105-line self-contained `core` bugfix with a deterministic `Fake` unit test (`lane_rounds_test.zig:45-85`, `pl.most_piece_s > 0.095` & `pl.most_decode_s < 0.055`), zero new env vars, bit-exact. Safe standalone bugfix PR or natural companion to the `OWE_ALONE` scheduler fix.

---

### 2.5 Sanity Check on Open PR #331 (`0155` + `0156`, renumbered `0146`–`0147`)
- **Files:** `0155-tokenizer-0155-keep-a-chat-s-messages-between-normalized-role-tokens.patch` + `0156-server-0156-look-for-a-chat-s-reply-openers-once-not-from-every-turn.patch`
- **Cross-Check Against `pr-campaign-316.md` & `ab-perf-v1.6.1/compare.json`:**
  1. **Why `ab-perf-v1.6.1/compare.json` showed "no difference" on `W3` (`520.5 vs 511.3 ms` at `100K+500`, `507.4 vs 515.6 ms` at `200K+500`) and `W6/turn` (`393.3 vs 391.8 ms`):** Because **both** arms in `ab-perf-v1.6.1` (`a` = `.int0154` `26b09c92165e`, `b` = `integrate/perf-v1.6.1` `9c2abfd6b6f2`) **already contained `0155`+`0156`**! Both arms ran `200K+500` in ~511 ms vs `#316`'s unpatched **864 ms**. `pr-campaign-316.md:11` rightly disqualified `ab-perf-v1.6.1` as PR evidence.
  2. **Clean 4-Start ABBA on `#316` (`s1, t1, t2, s2`, `pr331.txt:20-27`):** Decisive, low-noise wins across all 6 rows (`100K+500`: `718 -> 509 ms` **`-29%`**; `200K+500`: `864 -> 615 ms` **`-29%`**; `400K+500`: `1,342 -> 736 ms` **`-45%`**, CI `-47..-44%`, A/A `1%`; `400K+4000`: `3,556 -> 2,967 ms` **`-17%`**).
  3. **Three Actionable Issues Identified on PR #331:**
     - **Stale PR body on GitHub (`pr331.txt:57` vs `pr331.new.md:56`, `continue.md:24`):** Live PR #331 still states *"I have no `DRAFTS=0` run without this PR to show it"*, whereas `d0s` (`#316` `DRAFTS=0`, `wait-d0.txt:2-5`) and `stkd01` (`v1.6.1` `DRAFTS=0`, `wait-k4.txt:5-8`) were subsequently run and proved **23/23 identical greedy replies** across plain `v1.6.1`, `#316`, and `#331`. Pushing `/tmp/claude-1000/s/837590526961/scratchpad/pr331.new.md` removes reviewer doubt.
     - **Unnecessary commit coupling to `#316` (`pr331.txt:16`):** `0155` (`core/tokenizer/`) and `0156` (`server/prompt.zig`) have **zero code conflict or semantic dependency** on `#316` (`SESSION_REWIND`), yet `volfco:perf/tokenizer-chat-memo` includes `#316`'s two commits (`937dbe8`), where a reviewer requested flipping `SESSION_REWIND` default `1 -> 0` (`continue.md:18`). Rebasing `#331` when `#316` updates/merges is mandatory.
     - **Upstream `ashhart/TensorFold` `main` 600-line file cap (`upstreaming-plan.md:10`):** `0155` grows `zig/src/core/tokenizer/tokenizer.zig` to **610 lines** vs TensorFold `main`'s 600-line limit (fine for `MiaAI-Lab`, needs ~11 lines extracted into `memo.zig` for `ashhart/TensorFold`).

---

### 2.6 Patch `0157`: `0157-core-0157-let-a-prompt-s-debt-outlive-it-and-owe-nothing-for-a-read-beside.patch`
- **Category:** **SPLIT VERDICT** — Part A (`PREFILL_CARRY_S`) = **KEEP DEFERRED**; Part B (`PREFILL_OWE_ALONE=0`) = **BUGFIX / RESILIENCE CANDIDATE (or RE-TEST / PR CANDIDATE)**
- **Origin:** Written `2026-12-22` (`ee569a82dd` as `0151`, `patches-0150-0153.md:10`, `decisions-20261222.md:12`) after `2026-12-22_repo_review_and_experiment_plan.md:429` found two distinct behaviors in `zig/src/families/deepseek_v41/kv/sched.zig`:
  1. **Part A (`TF_DSV41_PREFILL_CARRY_S`, default `0.0`):** `Fairness.after` forgave all debt the instant `!prefilling`, and `TF_DSV41_BATCH_SHORT=512` let `<=512`-token prompts bypass `!allow`, starving active writers during back-to-back short turns (`W7`).
  2. **Part B (`TF_DSV41_PREFILL_OWE_ALONE`, default `true`, `0` fixes):** `Planner.after` charged `piece_s` to `fair.debt` **even when zero streams were decoding (`!p.beside`)**! Thus a 60K–200K prompt read alone for 8 seconds accumulated `8.0 s` of phantom debt and **froze completely for ~200 decode rounds (~8 s)** if a short chat arrived and began decoding (`W10`, `0157:208-231`).
- **Key Question — Was `0157` only tested at `DEPTH_FAIR=0.0`, or are there other re-testing gaps?**
  - **Clarification on `DEPTH_FAIR=0.0`:** `TF_DSV41_DEPTH_FAIR` (`draft/depth.zig:20`, `scripts/config.sh:215`) is the speculative-decoding *joint draft-tree row allocator* across concurrent decoders; it does **not** interact with `0157` (`kv/sched.zig` prefill-vs-decode round scheduler).
  - **Actual Re-Testing Gaps Between `2026-12-23` (`.int0154`) and `2026-12-25` (`f1` on `#316`):**
    | Run | Config | `W7` Writers Share Kept | `W7` Turn TTFT | `W10` 60K Reader TTFT |
    |---|---|---|---|---|
    | `2026-12-23` `.int0154` (`patches-0150-0153.md:21`, `main:todo.md`) | `SLOTS=6`, **`PREFILL_DECODE_ROWS=1024`**, **with `0153`**, `CARRY_S=1`, `OWE_ALONE=0` | **`18% -> 47%` (run 1), `51%` (run 2)** | `1.00 -> 1.65 / 1.60 s` | **`36.2 -> 33.4 s` (run 1), `32.7 s` (run 2, `-9.7%`)** |
    | `2026-12-25` `f1` vs `s1` (`pr-campaign-316.md:10`, `wait-s2.txt:14-21`) | `PARALLEL=4`, **`PREFILL_DECODE_ROWS=512`**, **without `0153`**, `CARRY_S=1`, `OWE_ALONE=0` (1 leg) | **`41% -> 40%`** | **`+16%` slower** | *(not cited when dropping!)* |
  - **Three Real Confounds Found:**
    1. **`PREFILL_DECODE_ROWS=512` vs `1024`:** At `512` rows (upstream default), a 1,500-token `W7` turn takes **3 pieces** (`512 + 512 + 476`), so writers *already* run decode rounds between pieces 1→2 and 2→3 (`41%` writer speed kept on `s1` without `CARRY_S`!). At `1024` rows (`.int0154`), a 1,500-token turn is 1 piece of `1024` + 1 short-bypass piece of `476 <= 512`, starving writers to `18%` unless `CARRY_S=1` holds them back.
    2. **`wt/fair` omitted `0153` (`runFinals` billing):** Every `W7` turn's final pass (~50–60 ms) was credited to `decode_s`, erasing ~50–60 ms of carried debt per turn.
    3. **Bundling `OWE_ALONE=0` (unconditional bugfix) with `CARRY_S=1` (trade-off):** Dropping the whole branch threw away `OWE_ALONE=0`, which has **zero** `W7` turn-TTFT penalty, fixes a genuine 8-second prefill freeze (`W10` `-9.7%`), and is **already accepted upstream in `ashhart/TensorFold#11167`** (`upstreaming-plan.md:10`).
- **Action:** Keep `PREFILL_CARRY_S` deferred (unless proposed alongside `PREFILL_DECODE_ROWS=1024` + `0153`); **extract `owe_alone = false` (or backport TensorFold `#11167`)** onto `#316` as a small, zero-downside scheduler bugfix PR.

---

### 2.7 Patch `0158`: `0158-dsv41-0158-decode-a-prompt-piece-s-Engram-rows-faster-on-helper-threads.patch`
- **Category:** **CONFIRMED DROP**
- **Origin:** Written `2026-12-22` (`ee569a82dd` as `0152`, `patches-0150-0153.md:11,17`, `main:todo.md`) after `TF_DSV41_PHASES=1` profiling on cold reads (`96K` and `393K`, `2026-12-22_repo_review_and_experiment_plan.md:413`) reported `engram.wait` = `13%` (`3.8/30.0 s` at `96K`), `9%` (`15.0/165.1 s` at `393K`), and `38/333 s` aggregate while `r.stats.wait_ns` (`io_uring` reap wait) was only `2.7 s`.
- **What `0158` Changes (`546` lines):**
  1. Always-on single-thread optimizations: `std.sort.pdq` (`engram_rows_linux.zig:324`), `RecordMap.prefetch` 12 keys ahead (`engram_io.zig:26-36`), removing 4 KiB page-per-extent padding (`engram_io.zig:147-149`), linear sorted merge walk instead of binary search (`engram_rows_linux.zig:381-392`), and 5-cacheline record prefetch + grouped LUT row slice (`engram_rows_linux.zig:410-431`).
  2. Opt-in `TF_DSV41_ENGRAM_DECODERS` (`Crew` `pthread` pool, active only when `idx.len >= 4096`, `engram_io.zig:46-133`, `engram_rows_linux.zig:395`).
  3. Opt-in `TF_DSV41_ENGRAM_SQPOLL=1` (`IORING_SETUP_SQPOLL` ring up to `32,768` entries, `sq_thread_idle = 10` ms, `dmb ish`/`mfence` barrier, `engram_io.zig:185-231`).
- **Key Question — Was `0158` only tested on short contexts instead of long prefill?**
  - **No — it WAS tested directly on long cold prefill (`96K` cold read), and showed `0.0%` improvement!**
  - Exact `2026-12-23` measurement (`main:todo.md` *"Make Engram cheaper during cold reads"*, `patches-0150-0153.md:21`):
    - **Cold `96K` prefill:** **`3,246 tok/s` with `0158` + `ENGRAM_DECODERS=4` + `ENGRAM_SQPOLL=1` vs `3,246 tok/s` without** (`0.0%` gain; note `2,048 rows × 8 n-grams = 16,384 >= Crew.least (4,096)`, so `Crew` helper threads **did** run on every prefill piece!). Why zero wall-clock gain? Because `PREFETCH_AHEAD=1` (`scripts/config.sh:182`) was already active, so the CPU Engram preparation was already overlapped behind ~600 ms/piece of async GPU execution (`main:todo.md`: *"Closed: the CPU work was hidden behind the GPU"*).
    - **Decode regression (`+29% ms/round`):** Enabling `ENGRAM_DECODERS=4` + `ENGRAM_SQPOLL=1` slowed decode by **`+29% ms/round`** (`patches-0150-0153.md:21`). Because `Crew` is bypassed on decode (`idx.len <= 512 < 4096`), the culprit is `IORING_SETUP_SQPOLL` (`sq_thread_idle = 10` ms): the unpinned kernel `iou-sqp-*` busy-poll thread stays awake for 10 ms on every L1/L14 Engram read inside a 34 ms round, contending with the busy-spinning `roce_proxy` (`ROCE_CPU=15`) and rank-0 dispatch threads on Grace cores.
    - While `ENGRAM_DECODERS=4` *without* `SQPOLL=1` was not isolated on decode, `Crew` never runs on decode (`idx.len < 4096`) and already failed to speed up `96K` cold prefill (`3,246 vs 3,246 tok/s`), so its ceiling is `0.0%`. **Confirmed Drop.**

---

### 2.8 Patch `0159`: `0159-tp-0159-the-RoCE-region-in-2-MiB-pages-if-asked.patch`
- **Category:** **CONFIRMED DROP**
- **Origin:** Proposed in `docs/research/2026-12-22_research_gap_report.md:224-238` (§5.6) after observing `roce_verbs.zig:98` sets `MADV_NOHUGEPAGE` on the device-mapped RDMA buffer; implemented `2026-12-22` (`ee569a82dd` as `0153`, `TF_TP_ROCE_HUGEPAGES=1`).
- **Key Question — Was `0159` only tested on small decode payloads instead of large prefill allreduces?**
  - **Architecturally Refuted by `tp/roce.zig` & `scripts/config.sh`:**
    1. **Large prefill allreduces NEVER use `Roce.region`!** `scripts/config.sh:549` sets `TF_TP_MAILBOX_MAX_KB=1024` (`r.slot_bytes = 1 MiB`), and `Roce.fits(n)` (`roce.zig:331`: `n <= r.slot_bytes`) rejects every collective `> 1 MiB`. At `hidden = 5,120` BF16 (`10 KiB/row`), **every prefill piece `> 102 rows`** (`512` rows = `5.0 MiB`, `1,024` rows = `10 MiB`, `2,048` rows = `20 MiB`, `4,096` rows = `40 MiB`) returns `Roce.fits == false` and executes over **NCCL (`spcx`)**, never touching `tp/roce.zig`'s registered region!
    2. **Even if `MAILBOX_MAX_KB` wasn't capped, `Roce.region` at `1 MiB` slot size is only `~4.01 MiB` total** (`send_off 8 KiB + 2 × 1 MiB send + 2 × 1 MiB recv`, `0159:61`, rounded to `6 MiB` = 3 hugepages). `4 MiB` is only `1,024` 4-KiB PTEs, which stay 100% resident in both the ConnectX-7 NIC's on-chip MTT cache and GB10's SMMU/GMMU TLBs after startup warmup — zero TLB miss pressure exists to save.
  - **Measured Numbers:**
    - `2026-12-23` A/B (`main:todo.md`): **`33.63 ms/round` (`ROCE_HUGEPAGES=1`) vs `33.47 ms/round` (`ROCE_HUGEPAGES=0`)** (`+0.48%`, noise) and no cold-read difference.
    - `2026-12-25` `kout` (`all1`/`all2` with `ROCE_HUGEPAGES=0`): `34.0–34.3 ms/round`, identical to `b1`/`b2` (`ROCE_HUGEPAGES=1`: `34.26 ms/round`). **Confirmed Drop.**

---

### 2.9 Patch `0160`: `0160-tp-0160-the-fused-MoE-exchange-in-two-column-halves-if-asked.patch`
- **Category:** **CONFIRMED DROP**
- **Origin:** Proposed in `docs/research/tp2/2026-12-20_tp2_work_dist_staggered_carbon.md` (Proposal 1) & `2026-12-22_research_gap_report.md:133`; written `2026-12-23` (`ee569a82dd` as `0154`, `TF_TP_ROCE_HALVES=1`, `651` lines).
- **Key Question — Was `0160` only tested on small decode payloads instead of large prefill allreduces (or high-`M` decode)?**
  - **Architecturally & Quantitatively Refuted:**
    1. **`0160` NEVER runs on prefill:** `0160` modifies **only** the decode fused MoE epilogue `zig/kernels/cuda/exl3_block/x3ld_epi.cu:98-130` (`epi_body` when `direct_roce` is active) and decode `zig/kernels/cuda/deepseek_v41/mhc_cuda.cu:22-77` (`boundary_kernel`). Prefill MoE runs `x3gm` (`gm_v2`/`gm_v3`) + `mhc_pf` + NCCL, never `x3ld_epi` or `mhc_cuda::boundary_kernel`.
    2. **Hard dependency on un-upstreamed `0143` (`moe-direct-rdma`):** `direct_roce` in `x3ld_epi.cu` and `a.roce_recv` in `mhc_cuda.cu` do not exist on upstream `v1.6.1` or `#316`; they come from local `0143`, which sits inside the `0136`–`0144` kernel stack where `0136`/`0137` diverges greedy outputs (`10/23` `exact.py` mismatches, `continue.md:96-98`).
    3. **Wire-time & CTA-wave math explains why `ROCE_HALVES=1` has `< 0.5%` ceiling even at `M = 64`:**
       - Above `16 KiB` (`R >= 2` rows × `10 KiB/row`), non-halves `roce_guard.stripes` **already stripes payloads across both CX-7 HCAs concurrently** (`196 Gb/s` = `24.5 GB/s` combined, `13.6 GB/s` per rail, `2026-12-22_repo_review_and_experiment_plan.md:422`).
       - The *only* saving `ROCE_HALVES=1` can achieve is overlapping HCA 0's transfer of columns `[0, 2560)` with GPU execution of columns `[2560, 5120)`.
       - At `C=1..2` (`R=3..6`, `15–30 KiB`/half): half-payload wire time is `1.1–2.2 µs`/layer (`~44–88 µs`/round total, `main:todo.md` calculated `~25 µs`/round), while doubling WQE doorbells + sys-scope acquire/release operations from `40` to **`80` posts/round** (and for `R=1`, `10 KiB <= 16 KiB` goes from 1 single-HCA post to 2 posts!).
       - Even at `M = 64` (`C=4`/`C=6` saturated copy decode, `320 KiB`/half): `320 KiB / 13.6 GB/s = 23.5 µs`/layer × 40 layers = **`0.94 ms` absolute upper bound** out of a `158–261 ms` round (`<= 0.5%`), *assuming* half 0 finishes `>=23.5 µs` before half 1 (whereas `nb_cnt = 40` column tiles launch concurrently across `48` SMs!).
  - **Measured Numbers (`2026-12-23`, `patches-0150-0153.md:21`, `main:todo.md`):** `ROCE_HALVES=1` produced **no measurable difference** (`0%`). **Confirmed Drop.**

---

## 3. Audit of Recipe Settings & Config Defaults (`k-set`, `seteng`, `settrim`, `ab-perf-v1.6.1`, `continue.md`)

### 3.1 Deconstructing `k-set`, `settrim`, `seteng`, and the `33.34 ms` vs `34.26 ms` Mystery in `ab-perf-v1.6.1/compare.json`

1. **What `docs/research/ab-perf-v1.6.1/compare.json` actually measured (`2026-12-24`):**
   - **Arm A (`a1.json`, `a2.json`):** Production `.int0154` (`26b09c92165e` = `v1.5.2` + local patches + `9000`) at `SLOTS=6`.
   - **Arm B (`b1.json`, `b2.json`):** `integrate/perf-v1.6.1` (`9c2abfd6b6f2` = `v1.6.1` + local `0136`–`0160`) at `SLOTS=6`.
   - **Observed Deltas (`compare.json`):**
     - `W1/1 ms per round`: `33.34 ms` (A) → `34.26 ms` (B), **`+2.76%` worse** (`95% CI [+0.81%, +3.86%]`, A/A `0.29%`, `compare.json:19-33`).
     - `W1/2 ms per round`: `43.43 ms` (A) → `44.96 ms` (B), **`+3.52%` worse** (`95% CI [+0.35%, +5.99%]`, A/A `1.27%`, `compare.json:67-81`).
     - `cold read tok/s, 100K`: `3,233.6` (A) → `3,196.0` (B), **`-1.16%` worse** (`95% CI [-1.57%, -0.85%]`, A/A `0.52%`, `compare.json:3-17`).
     - `W3/100K+4000 first token ms`: `1,983.7` (A) → `1,964.5` (B), **`-0.97%` better** (`compare.json:131-145`).
     - **Exact Container Env Diff (`a1.json:1` vs `b1.json:1`, `main:notes.md`):**
       - `NCCL_PROTO`: unset (A) vs `"Simple"` (B, via `ENGINE_NCCL_TRIM=1` in `scripts/config.sh:263,666-670`)
       - `NCCL_BUFFSIZE`: unset (A) vs `"2097152"` (B, via `ENGINE_NCCL_TRIM=1`)
       - `NCCL_MIN_NCHANNELS`: `"4"` (A) vs unset (B)
       - `NCCL_PASSTHROUGH`: `"1"` (shown as `"<hidden>"` in `a1.json` due to `SECRET` regex matching `PASS` in `ab2.py:56`!) vs unset (B)
       - `TF_DSV41_ENGRAM_CACHE`: `"1468006"` (A) vs `"524288"` (B)
       - `TF_DSV41_PREFILL_SAVE_ROWS`: `"131072"` (A, patch `0115`/PR #267) vs unset (B)
       - *Note:* **Both** A and B already had `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `COEF_LATE=1`, `MHC_PROJ_MIN_ROWS=2`, `L2PF_O_NO_IX=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256`!

2. **What `k-set`, `settrim`, and `seteng` Tested on `#316` (`30d4ab4b63af`, `2026-12-25` in `spark_diagnostics.txt:25-36` & `wait-k2..k4.txt`):**
   | Arm (`k-<arm>` on `#316` `30d4ab4b63af`) | Settings Added to `#316` (`kprep.sh:6-7`, `add.sh:2`) | Cold Read `100K` (tok/s) | `W1/1` (ms/rd) | `W1/2` (ms/rd) | `exact.py` Parity vs `#316` |
   |---|---|---:|---:|---:|---|
   | `base1..4` (4 starts) | Recipe defaults (`PARALLEL=4`) | `2,844–2,854` | `37.34–37.87` | `47.77–48.88` | `23/23` (ref) |
   | **`set1`** (`k-set`) | `PF_MOE_FP8=1 PF_MOE_BF16_Y=1 PF_ROUTER_TC=1 PF_WS_SHARE=1 PF_OVERLAP=2 PF_OVERLAP_SITE=1 COEF_LATE=1 MHC_PROJ_MIN_ROWS=2 L2PF_O_NO_IX=1 GRAPHS_MAX=96 PROGRAMS_MAX=256` | **`3,177` (`+11.5%`)** | `37.92` | `47.57` | **`9/23`** (diverges!) |
   | **`settrim1`** (`k-settrim`) | `ENGINE_NCCL_TRIM=0 NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` *(omitted `NCCL_PASSTHROUGH=1`!)* | `2,841` (`-0.2%`) | `37.76` | `48.06` | **`23/23`** |
   | **`seteng1`** (`k-seteng`) | `ENGRAM_CACHE=1468006` | `2,850` (`+0.0%`) | `37.43` | `48.01` | **`23/23`** |

3. **Adversarial Catches on What the Settings Review Missed:**
   - **MISSED CANDIDATE A — The Bit-Exact Half of `k-set` (`PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256`):**
     - When `set1` hit **`3,177 tok/s` (`+11.5%` cold 100K prefill)** (`wait-k2.txt:3`) and matched only `9/23` `exact.py` cases, the entire `k-set` bundle was dismissed as *"from `PF_MOE_FP8` and related settings upstream already has; they change replies"* (`continue.md:94`).
     - **Wait:** `k-set` mixed **3 lossy prefill precision flags** (`PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, which change FP8/TF32 rounding) with **8 bit-exact flags** (`PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `COEF_LATE=1`, `MHC_PROJ_MIN_ROWS=2`, `L2PF_O_NO_IX=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256`)!
     - We already know from `b1.json` vs `all1.json` (`34.26 ms` with `COEF_LATE=1 MHC_PROJ_MIN_ROWS=2 L2PF_O_NO_IX=1` vs `34.0–34.3 ms` without them) that the 3 decode flags don't speed up `W1`. **However:**
       1. `PF_OVERLAP=2` + `PF_OVERLAP_SITE=1` (overlapping prefill partial allreduces behind producer compute, already built into upstream `v1.6.1` but defaulted to `0` in `scripts/config.sh:190-191`) was **never A/B tested without `PF_MOE_FP8=1`** (`2026-12-22_unvalidated_and_dropped_ideas_index.md:163`, item `V9`)! Even if it accounts for `3–5%` of the `+11.5%` cold-read gain while preserving `23/23` exactness, that is a free zero-patch config PR!
       2. Upstream `scripts/config.sh:118-119` still defaults to **`GRAPHS_MAX=24` and `PROGRAMS_MAX=64`**, whereas production telemetry (`2026-12-22_repo_review_and_experiment_plan.md:342`) proved the server holds **80 CUDA graphs** across active row/context buckets (`24` causes mid-serving graph eviction & re-capture jitter, item `D34`/`T4`), and `#316` boots with `8.3 GiB` `MemAvailable` per Spark (`pr331.new.md:62`).
   - **MISSED CANDIDATE B — `PREFILL_DECODE_ROWS`: `512` (upstream default) → `1024` (local `scripts/config.sh:145` & prod):**
     - Validated across 6 repetitions (`2026-12-22_repo_review_and_experiment_plan.md:373`): cuts `W2` 20K prefill TTFT beside active writers from **`20.8 s → 17.5 s` (`-15.9%`)** (`17.5 s` beside both 1 and 3 writers), while writer max pause rises modestly from `0.32 s → 0.51–0.55 s`. Noted in `continue.md:106` as needing a 2-start ABBA on `#316` (`PARALLEL=4`).
   - **MISSED CANDIDATE C — `session_cache_check` (`SESSION_DISK_KEEP=2`) in `scripts/nodes.sh` (`ed228c800f`):**
     - Upstream `v1.6.1` still has **no** orphan `<compat>/rank<r>` session directory cleanup on restart (`git diff 1035d44..main -- scripts/nodes.sh`). Every image update or cache-relevant knob toggle orphans up to `64 GiB` per Spark until `/` fills and degrades SSD write speeds by `30–100×` until `fstrim` runs (`ssd-trim-and-session-writes.md:10-19`). *(Caveat noted in `ssd-trim-and-session-writes.md:19`: `SESSION_DISK_KEEP=2` prunes by mtime before knowing the new start's compat hash, so toggling between >2 configs starts cold unless `SESSION_DISK_KEEP=3` or `all`.)*
   - **What Explains `.int0154`'s `33.34 ms` vs `v1.6.1`'s `34.26 ms`?**
     - Since `b1.json` (`integrate/perf-v1.6.1` `9c2abfd6b6f2` with `.int0154`'s decode flags) ran at `34.26 ms`, `all1`/`all2` ran at `34.0–34.3 ms`, and `#316 + #334` (`topk1`/`topk2`) ran at `34.2–34.4 ms`, the `~0.9 ms` (`2.8%`) gap is **between the `v1.5.2` base and the `v1.6.1` base** (which integrated 17 upstream patches `0119`–`0135`, including `0135-prompt-window-joins-its-prefetches.patch` and slight differences in `0131`/`0132`, `upstreaming-plan.md:8`), while `NCCL_PASSTHROUGH=1` + `ENGINE_NCCL_TRIM=0` (`a1.json` only, omitted in `settrim1`) likely accounts for the `-1.16%` (`3,234 -> 3,196 tok/s`) cold-read difference over NCCL. Because upstream PRs target `v1.6.1`/`#316` (`34.3 ms` post-`#334`), this is a base-version delta, not an unshipped local patch.

---

## 4. Prioritized Action Recommendations (Post-Audit)

1. **Open Standalone Resilience PR #A — Full-Disk Session Survival (`0151` + optional `SESSION_DISK_KEEP` cleanup):**
   - Port `wt/sess/zig/patches-upstream/0148-sessions-0148-a-full-disk-costs-the-cache-not-the-request.patch` + `SESSION_DISK_FLOOR_GIB` (`stage/sess-recipe.diff` minus `SESSION_ASYNC`) onto `#316` using the next free patch number. Zero GPU benchmark needed beyond a smoke start + `MemAvailable` check + `test-sessions` (`66/66`) + `test_scripts.py`.
2. **Open Standalone Scheduler Bugfix PR #B — `PREFILL_OWE_ALONE=0` (`0157` Part B / TensorFold `#11167`) + `0153` (`runFinals` billed to `piece_s`):**
   - Extract the ~20-line `owe_alone` fix + unit test from `0157` (ideally defaulting `owe_alone = false` to match `ashhart/TensorFold#11167`) together with `0153` (`lane_rounds.zig` `runFinals` timing). Validate with a 2-start `W10` + `W2` + `W1` ABBA on `#316` (expected `W10` 60K reader `-9%` TTFT, zero `W1`/`W2` regression, `23/23` `exact.py` parity).
3. **Update Live PR #331 Description (`pr331.new.md`):**
   - Replace the stale *"no `DRAFTS=0` run without this PR"* paragraph in PR [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331) with the already-measured `d0s`/`stkd01` `23/23` parity evidence in `/tmp/claude-1000/s/837590526961/scratchpad/pr331.new.md:56`.
4. **Optional Low-Cost Config A/B Arms (If Spark Window Available):**
   - Test the **bit-exact subset** of `k-set` (`PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1 GRAPHS_MAX=96 PROGRAMS_MAX=256`) and `PREFILL_DECODE_ROWS=1024` against `#316 + #334` (`W1,W2,W3` + `100K` cold read + `exact.py`).
5. **Keep Deferred:** `0152` + `0154` (`background-session-writes` — until `sessions/jobs.zig` prioritizes `.restore` ahead of queued `.park` jobs and `wt/sess` `0149` is tested on large-session evictions) and `0157` Part A (`PREFILL_CARRY_S`).
6. **Permanently Drop:** `0150` (except carrying `dsv41_grammar_mask`'s 2 contract lines if `0146` grammar mask ships), `0158`, `0159`, `0160`, and flipping `PF_MOE_FP8` on by default.
