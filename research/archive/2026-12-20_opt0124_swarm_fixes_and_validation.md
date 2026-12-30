> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0124` Swarm Fixes, Deployment & Validation Receipts

**Date:** 2026-12-20  
**Follows:**
- `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`
- `docs/research/opt0122_0123_spark_combined_hydrogen.md` (`8/8` cross-family swarm synthesis)

**Commits Added on Top of `becbe196f` (in `/tmp/tf1214-src` & `build-host:/tmp/tf1214-build/src`):**
- `72634a7f1` — `dsv41: 0124 swarm fixes - draft_temp_scale, greedy preIngest + slot mask, dense3 PDL, SWA=2, spin-first wait_flag, calib v14`
- `5861897bb` — `dsv41: register TF_DSV41_X3LD_EPI_GU_PD and DN_PD in environment_dsv41_rules`
- Full combined diff (`3ad4dec7b..5861897bb`): `docs/research/opt0122_0124_combined.diff`
- Recipe repo update: `scripts/config.sh` now conditionally forwards `X3LD_EPI_PD`, `X3LD_EPI_GU_PD`, and `X3LD_EPI_DN_PD` to containers.

---

## 1. Pre-Fix `$0` CPU Audits (What Confirmed vs Falsified Swarm Hypotheses)

1. **`cuobjdump --dump-resource-usage` Register & Spill Audit (`build-host`):**
   - `dsv41_x3ld_epi.fatbin`: **0 B `STACK` / 0 B `LOCAL` spill** across every `gu` / `dn` / `dnb` variant (`gu_2_8_8`: 149 regs; `gu_2_2_10`: 161 regs; `gu_2_2_12`: 165 regs; `dn_2_2_12`: 161 regs) — confirming `0123`'s `decode_tile_smem` kept `gu_pd=2` safely under `sm_121`'s 168-reg ceiling.
   - `dsv41_dense3.fatbin`: All actually-launched `block.zig` variants (`wk=8 -> MB=1`, `wk=4 -> MB=3`) have **0 B `STACK` / 0 B `LOCAL` spill** (only unlaunched `MB=2`/`MB=4` variants spilled).
2. **`cached_tokens` Check on Same-Salt (`f0ead5d2`) JSONs:**
   - Confirmed `cached_tokens == 0` on both `stock_int0121` and `opt0123_same`, ruling out `SESSIONS=1` RAM prefix-hit KV precision as the cause of `f0ead5d2` divergence.
3. **x86_64 Zig Host Contract Suite (`/tmp/tf1214-src`):**
   - All 6 host suites passed (`exit 0`) after applying `0124`: `test-dsv41-bounds-host`, `test-dsv41-cuda-host`, `test-dsv41-assets-host`, `test-dsv41-prefill-contract-host`, `test-dsv41-serve-line-host`, `test-dsv41-sm-host`.
   - Note: First Spark boot caught `environment_dsv41_rules.zig` strict env registration requirement for `TF_DSV41_X3LD_EPI_GU_PD`/`DN_PD` (`5861897bb` registered both cleanly).

---

## 2. Exact Swarm Findings Addressed in `0124`

| Swarm Finding | File(s) Modified | Fix Applied |
| --- | --- | --- |
| **`[1/8 — astra]` Double `draft_temp_scale` bug** | `dspark_slots_device.zig:378,447` | Removed redundant `* x.draft_temp_scale` on `a.params.temperature` (already scaled via `Params.ofScaled` in `lanes.zig:554`) in both `takeDevice` and `devLaunchRound`. |
| **`[3/8 — carbon, helium, grok]` Missing `preIngest` on `T=0` greedy + `[3/8 — neon, sol, terra]` single-bool slot gap** | `dspark_slots.zig:110,354`, `forward_sample.zig:46`, `dspark_slots_device.zig:104-280` | Wired `before_sample_sync` (`preIngest`) unconditionally when `x.bat != null and x.side != null` and invoked it in `Forward.greedy` when `can_device_pick and f.after_pick != null`; added `pre_ingested_mask: u16` so `tryLaunch` ingests any eligible slot missed by `preIngest`. |
| **`[3/8 — carbon, neon, helium]` `dense3.cu:283` early `pdl_trigger()` SM/L2 contention + `[1/8 — helium]` odd-`K2` guard** | `dense3.cu:46,283,406` | Moved `if (m0 + 16 >= M) pdl_trigger();` after SMEM reduction, `store_or_rot`, and `SK > 1` split-K reduction + counter reset; added `static_assert(K2 == 4 || K2 == 6 || K2 == 8 || K2 == 10 || K2 == 12)`. |
| **`[7/8]` `ATTN_SPLIT_SWA_ROWS=6` `C=4` overhead** | `block_index.zig:64` | Reverted default from `6` back to `2` (still env-overridable via `TF_DSV41_ATTN_SPLIT_SWA_ROWS`). |
| **`[3/8 — hydrogen, neon, helium]` Decouple `X3LD_EPI_PD` (`GU` vs `DN`) + `config.sh` forwarding** | `block_moe.zig:297`, `environment_dsv41_rules.zig:13`, `scripts/config.sh:563` | Added independent `TF_DSV41_X3LD_EPI_GU_PD` and `TF_DSV41_X3LD_EPI_DN_PD` (falling back to `TF_DSV41_X3LD_EPI_PD`, default `2`), registered in strict env rules, and forwarded in `scripts/config.sh`. |
| **`[8/8]` Unconditional `__nanosleep(64)` on poll 0 + `[1/8 — astra]` 1.28 ms idle abort tail** | `mailbox_common.cuh:386,421`, `roce.zig:373` | Changed `wait_flag` / `wait_flag_shared` to tight-spin the first 32 polls (`if (polls >= 32u) __nanosleep(64);`) before backoff; tightened idle abort check cadence from every 64 to every 8 spins (~160 µs max). |
| **`[8/8]` Stale calibration cache reuse across binary/default changes** | `serve_engine.zig:240,330` | Bumped `calibConfigId()` to `"dsv41-calib-v14-p0123\x00"`, added `GU_PD`/`DN_PD` keys, and hashed resolved effective defaults (`pdl`, `swa`, `gu`, `dn`). |

---

## 3. Staged `0124` Artifacts & Fresh Calibration Telemetry

### Verified SHA-256 across `build-host`, `<spark0-ip>`, and `<spark1-ip>`
- `/tmp/tf-opt/tensorfold-dsv41`: `9bedf4bc1bdb4e74d518a5421f6569c6c346747c35c2aacc7664c5b7901c5120`
- `/tmp/tf-opt/tf-dsv41`: `5be75e01d32354840baf5e91022b67ef0f53ba40911bbf30528cd04e14985fc1`
- `/tmp/tf-opt/tp_mailbox.fatbin`: `478984a573c6d1766e1333bf19eb1a8c6057278e4ca6a4fcd914ca2cb7e225a0`

### Fresh Calibration Comparison (Stock `38b747bc5bd654fd` vs `0124` `f008a0bdd41364b3`)
- **Verify 1 row:** `22.519 ms` -> **`21.689 ms`** (**-3.7%**)
- **Verify 16 rows:** `65.367 ms` -> **`62.718 ms`** (**-4.1%**)
- **Draft pass:** `3.234 ms` -> **`3.212 ms`** (**-0.7%**)
- Boot time (including 22.4 s calibration): `374.1 s`, `444` saved NVMe sessions reconciled cleanly, `vision: ok`.
- Post-test memory headroom: **7.6 GiB** available on Rank 0 (`<spark0-ip>`), **5.7 GiB** available on Rank 1 (`<spark1-ip>`).

---

## 4. End-to-End Benchmark Progression (`Stock` -> `0123` -> `0124`)

### A. `tools/bench.py` (`prefill,decode,multi,needle` — Fresh Salt & Same-Salt `f0ead5d2`)

| Metric | Stock `int0121` | `0123` (fresh / same-salt) | `0124` (fresh / same-salt) | `0124` Fresh vs Stock |
| --- | ---: | ---: | ---: | ---: |
| `prefill.8000.tok_s` | 2696.30 | 2742.93 / — | **2725.17** / — | **+1.1%** |
| `prefill.64000.tok_s` | 2971.80 | 2965.31 / — | 2967.69 / — | -0.1% (flat) |
| `needle.64000.correct` | 2/2 | 2/2 / — | **2/2** / — | pass |
| `needle.64000.ttft_s` | 21.91 s | 20.70 s / — | **20.74 s** / — | **-5.3%** |
| `decode.tok_s` (C=1 greedy 512) | 59.14 | 60.30 / 57.19 | **59.74** / **58.20** | **+1.0%** *(same-salt +1.8% vs 0123)* |
| `multi.1.aggregate_tok_s` | 60.37 | 58.20 / 59.78 | **60.00** / 58.82 | -0.6% *(+3.1% vs 0123)* |
| `multi.4.aggregate_tok_s` | 123.07 | 126.53 / 123.64 | **129.12** / **124.04** | **+4.9%** *(rep1 hit 130.9 tok/s!)* |
| `multi.4.per_stream_tok_s` | 32.09 | 33.00 / 32.25 | **33.09** / **32.48** | **+3.1%** |
| `errors` | 0 | 0 | **0** | pass |

*Same-salt `f0ead5d2` round-count recovery:* `stock` `279/284` rounds (`281.5` avg) -> `0123` (stale calib) `292/289` rounds (`290.5` avg, `57.19 tok/s`) -> **`0124` (fresh calib) `280/281` rounds (`280.5` avg, `58.20 tok/s`)** — fresh calibration recovered full per-round token yield (`231/425`, `230/435`).

### B. `/tmp/bench_ds41.py` (256 Completion Tokens, Thinking On, Warmed Run 2)

| Case | Stock `agg_dec` | `0123` Run 2 | `0124` Run 2 | `0124` vs Stock | Stock TTFT | `0124` TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1 prose T=1.0 top_k=20` | 56.23 | 69.46 | **65.64** | **+16.7%** | 350 ms | **203 ms** |
| `C1 prose T=1.0 top_p=0.95` | 67.91 | 66.27 | **70.45** | **+3.7%** | 203 ms | **202 ms** |
| `C1 code  T=1.0 top_p=0.95` | 69.55 | 73.74 | **72.29** *(79.55 run 1)* | **+3.9%** | 323 ms | **182 ms** |
| `C1 prose T=0.0 greedy` | 65.78 | 67.05 | **66.91** | **+1.7%** | 202 ms | **201 ms** |
| `C4 prose T=1.0 top_k=20` | 127.44 | 143.03 | **142.65** | **+11.9%** | 1028 ms | **685 ms** |
| `C4 prose T=1.0 top_p=0.95` | 142.76 | 143.31 | 142.24 | -0.4% | 682 ms | **626 ms** |
| `C4 prose T=0.0 greedy` | 152.61 | 148.63 | **151.66** | **-0.6%** *(+3.0 vs 0123)* | 683 ms | 688 ms |

### C. Full Correctness & Mixed-Workload Gates (All Passed, 0 Errors)
- `tools/concurrent_check.py` (default, `--tool`, `--stream`): **12/12 ok** (`rc=0`).
- `tools/anthropiccheck.py`: **all ok** (`rc=0`).
- `extra_checks.py` (`0119`+`0120`): **EXTRA CHECKS OK** (`rc=0`; 71K joiner **27.2 s** vs **35.5 s** stock (**-23.4%**), stream gap p50 **4 ms** vs 12 ms, p99 **241 ms** vs 255 ms).
- `tools/vision_order.py`: **22/22 pass** (`single: 6/6`, `mixed: 8/8`, `similar: 8/8`, `repeated_first: 0`).
- Fresh-prompt greedy determinism (`T=0`, 2 prompts × 2 runs): **2/2 exact SHA match** (`70a3f67ec32d`, `d4767b1174fa`).
- Device draft verification logs: `draft graphs: 8 passes' device candidates equal the host's on every rank: graphs`; `draft chain on the device: 40 check drafts, 0 differ from the host chain (fp32 order)`.
- Rank 0 & Rank 1 logs: zero panics, aborts, CUDA errors, or RoCE failures.

---

## 5. Remaining Rollout Step (Production Durability)
- The `0124` binaries are currently live on both Sparks via `/tmp/tf-opt` bind-mounts (`relaunch.py --opt`). Rollback to stock `b52fd11c3d23` is `python3 /tmp/tf1214-build/relaunch.py --stock` on `build-host`.
- To make `0124` reboot- and `start.sh`-durable (including `memguard.sh` supervision), export commits `261ff8521..5861897bb` from `/tmp/tf1214-src` into `zig/patches-upstream/` as `0122`–`0124`, build the overlay Docker image delta on `build-host`, and roll it out through `start.sh` on `<spark0-ip>`.
