> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0126` Adjudicated Fixes, Phase 0/1 Caching & Validation Receipts

**Date:** 2026-12-20  
**Durable Image Deployed:** `tensorfold-dsv41:dsv41-mul1-tp2-b9363134b597` (patches `0001`–`0126` + `9000`, 100% lexical apply & byte-for-byte parity with `/tmp/tf1214-src` `65696c0a0`)  
**Recipe Directory on `<spark0-ip>`:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0126` (`SESSION_MARKS=1`, `PROGRAMS_MAX=256`, `memguard.sh` active; `.int0121` & `.int0125` intact for rollback)

---

## 1. Independent Hydrogen Adjudication of Disagreements & Solo Findings

Full verbatim adjudication reports archived at:
- **#3 Carbon vs. Neon Adjudication:** `docs/research/reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md`
- **#4 Caching Reports Adjudication:** `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`

### Key Disagreements Resolved Before Coding `0126`
1. **PTX Memory Consistency Model (`#3` Carbon `[HIGH-2]` vs. Neon `[MEDIUM]`):**
   - Producer side (`Warps 1..W-1` `st.global` -> `__syncthreads()` -> `T0` `atom.release.gpu`): **Carbon RIGHT** (`bar.sync` is `.cta`-scoped and does not drain global `STG` queues to `.gpu` scope). Restored `fence.acq_rel.gpu` before `__syncthreads()`.
   - Consumer side: **Both RIGHT** (`atom.release.gpu` has `.relaxed` read; changed to `atom.acq_rel.gpu` across `dense3.cu`, `x3ld_epi.cu`, `attn_split.cuh`, `mhc_cuda.cu`, `mhc_tail.cuh`, `router_gemv.cu`).
   - `x3ld_epi.cu:264,317` `*tk = 0` placement: **Carbon RIGHT** (moved `*tk = 0` after `fence_acq_gpu()`).
2. **`preIngest` Cleanup (`#3` Carbon vs. Neon):**
   - **Critical catch:** Carbon's proposed `b.marked = false;` in `Batch.runRows`'s `defer` would have broken `DRAFT_OVERLAP=1` completely because `b.window()` returns before `greedy()`/`chooseSegments()` invoke `preIngest()` (`batch_target.zig:38-73`). Instead kept `b.marked = false;` at `Batch.runRows` entry + added monotonic `b.win_seq`, `drainPreIngest()`, `arm()`/`followFn`/`afterPick`/`tryLaunch` drains, and `!is_one_slot_chain` guard in `forward_sample.zig:48`.
3. **Solo Findings Adjudicated (`#3`):**
   - **Fixed in `0126`:** Carbon's `attn_split.cuh:135` `stage_piece` intra-warp `cp.async` divergence (reverted to uniform `if (v16)`), Carbon's & Neon's `calibConfigId()` missing decode keys + duplicate raw/resolved hashing (`v15-p0126`), `phases.zig:117` stdout fallback when `TF_DSV41_PHASES_OUT` is unset, and `scripts/config.sh` `TF_DSV41_PHASES_OUT` + `${VAR:-${TF_DSV41_VAR:-}}` forwarding.
   - **Disproved false alarms:** Neon's tiny-temp `sampling.cu` overflow (`sampling.cu:2926` already clamps `tt >= 1e-6`), Carbon's PTX-MCM SHA-drift attribution (stale calib + per-rep salt).
4. **Caching Disagreements & Solo Findings Adjudicated (`#4`):**
   - **Landed in `0126` + `.int0126/.env`:** `SESSION_MARKS=1`, `PROGRAMS_MAX=256`, and Hydrogen's solo catch `server/prompt.zig:235` (`memoKey()` checking `messagesHaveMedia()` instead of `srv.info.vision != null`, unlocking the `64 MiB` `prompt_memo` for 100% of text-only requests under `VISION=1`).
   - **Deferred / Disproved (avoided bugs):**
     - `saveTurn` under `PREFILL_MODE=replay` (`target.zig:851`): `Batch.keep` does not populate GPU `s.ced.*` rings (`ced.zig:127`), so naive host-only `ced.extend` risks `error.StashGap` or stale layer-20 replay — deferred to a dedicated PR with GPU `s.ced.*` re-stash.
     - Grok's pre-`<think>` mark & `ds_valid = at - window`: `ced.snapshotPoint(n) = (n - 1) / 16 * 16` (`ced.zig:43`) already strictly excludes `<think>` at `n - 1`, and `ds_valid` carry-over is a no-op under `PREFILL_MODE=replay`.
     - Rank 0 `--vision-image-cache-mib`: `server/cli.zig:269` requires `--vision` on CLI (`start.sh` uses `TF_DSV41_VISION_ADDR`); kept `VISION_EMBED_CACHE_MIB=0` in Phase 0 to isolate Rank 1 headroom.

---

## 2. `0126` Patch & Build Verification
- Patch: `zig/patches-upstream/0126-dsv41-0126-preingest-drain-ptx-acqrel-phases-prompt-memo.patch`
- x86_64 host tests passed (`exit 0`): `test-dsv41-bounds-host`, `test-dsv41-cuda-host`, `test-dsv41-assets-host`, `test-dsv41-prefill-contract-host`, `test-dsv41-serve-line-host`, `test-dsv41-sm-host`, `test-prompt-memo-host`, `test-images-host`, `test-server-deepseek-chat-host`.
- Verified SHA-256 across `build-host`, `<spark0-ip>`, and `<spark1-ip>`:
  - `tensorfold-dsv41`: `4c9b680bff36f070fc4d66d7f8a66880bf08a28cdce13e810fd4e63fb6f167af`
  - `tf-dsv41`: `e8a2ace542f5d1260fe495b390741507d20b2d7ce200b4d6ccbe6ceb26b06ec8`
  - `tp_mailbox.fatbin`: `478984a573c6d1766e1333bf19eb1a8c6057278e4ca6a4fcd914ca2cb7e225a0`
- Fresh calibration (`calib-zig-6d3c95f306f274dc.json`, archived at `docs/research/profiles/calib-0126-6d3c95f306f274dc.json`): verify `1 / 16 / 64` rows `22.14 / 63.83 / 190.7 ms`, `draft` `3.34 ms`, `446` NVMe sessions reconciled.

---

## 3. `0126` Targeted Regression, Caching & Full Benchmark Receipts

### A. Targeted Regression & Caching Verification
- **TEST A (`[HIGH-1]` Mixed `T=0` greedy + `top_k=200` + `min_p=0.05` host fallback, 3 batches × 4 streams):** **12/12 ALL OK**, zero desyncs, zero errors, `8/8` draft graphs & `40/40` device draft chains exact.
- **TEST B (`SESSION_MARKS=1` 9.9K Shared-Prefix Cross-Request Reuse):**
  - Req A (`prompt=9908`, cold): `cached=0`, `dt_s=4.340 s`
  - **Req B (`prompt=9912`, different user question):** **`cached=8880` (89.6%), `dt_s=1.620 s` (2.68× faster)**
  - **Req C (`prompt=9915`, different user question):** **`cached=8880` (89.6%), `dt_s=1.594 s` (2.72× faster)**
  - `/metrics` post-workload: `prompt_tokens_cached_total = 19,488 / 32,514` (**59.9%** vs 0.55% prior); `prompt_cache_lost_tokens_total{reason="prompt_changed"}` dropped **`80,950 -> 128`**.
- **TEST C (`prompt_memo` under `VISION=1` + greedy determinism):** `sha_match = True` (`58bd4193efe7`).

### B. `bench_ds41.py` (Warmed Run 2: Stock -> `0124` -> `0126`)

| Case | Stock `agg_dec` | `0124` Run 2 | `0126` Run 2 | `0126` vs Stock | Stock TTFT | `0126` TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1 prose T=1.0 top_k=20` | 56.23 | 65.64 | **69.71** | **+24.0%** | 350 ms | **203 ms** |
| `C1 prose T=1.0 top_p=0.95` | 67.91 | 70.45 | **70.94** | **+4.5%** | 203 ms | **203 ms** |
| `C1 code  T=1.0 top_p=0.95` | 69.55 | 72.29 | **76.83** | **+10.5%** | 323 ms | **179 ms** |
| `C1 prose T=0.0 greedy` | 65.78 | 66.91 | 64.68 *(sha `b287a03b` == Run 1)* | -1.7% | 202 ms | 204 ms |
| `C4 prose T=1.0 top_k=20` | 127.44 | 142.65 | **141.39** | **+10.9%** | 1028 ms | **683 ms** |
| `C4 prose T=1.0 top_p=0.95` | 142.76 | 142.24 | 142.24 | -0.4% | 682 ms | **626 ms** |
| `C4 prose T=0.0 greedy` | 152.61 | 151.66 | **153.80** | **+0.8%** | 683 ms | **633 ms** |

### C. `tools/bench.py` (`bench-int0121.json` vs `opt0126`)

| Metric | Stock `int0121` | `0126` | `0126` vs Stock |
| --- | ---: | ---: | ---: |
| `decode.tok_s` (C=1 greedy 512) | 59.14 | **61.70** *(rep0: 62.8)* | **+4.3%** |
| `multi.1.aggregate_tok_s` | 60.37 | 59.86 | -0.8% |
| `multi.4.aggregate_tok_s` | 123.07 | **126.71** | **+3.0%** |
| `multi.4.per_stream_tok_s` | 32.09 | **33.02** | **+2.9%** |
| `needle.64000.correct` / `ttft_s` | 2/2 / 21.91 s | **2/2** / **20.93 s** | **-4.5% TTFT** |
| `prefill.8000.tok_s` / `64000.tok_s` | 2696.3 / 2971.8 | 2600.1 / 2939.1 | -3.6% *(mark snapshot cost)* / -1.1% |
| `errors` | 0 | **0** | pass |

### D. Full Correctness & Memory Headroom Gates (All Passed)
- `tools/concurrent_check.py` (default, `--tool`, `--stream`): **12/12 OK** (`rc=0`).
- `tools/anthropiccheck.py`: **all ok** (`rc=0`).
- `extra_checks.py` (`0119`+`0120`): **EXTRA CHECKS OK** (`rc=0`; 71K joiner **27.3 s** vs 35.5 s stock, **-23.1%**, gap p50 **4 ms**).
- `tools/vision_order.py`: **22/22 pass** (`repeated_first: 0`).
- Post-bench memory headroom with `SESSION_MARKS=1` + `PROGRAMS_MAX=256`: **7.0 GiB** available on Rank 0, **5.7 GiB** available on Rank 1 (`FLOOR_GIB=3.5`, `MEMGUARD_GIB=2.0`); zero panics/errors/aborts on both ranks.
