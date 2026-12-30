> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0127` TP=2 Optimizations, Build & Validation Receipts

**Date:** 2026-12-20  
**Durable Image Running Live:** `tensorfold-dsv41:dsv41-mul1-tp2-04a31aff438b` (patches `0001`–`0127` + `9000`, 100% lexical apply & byte-for-byte parity with `/tmp/tf1214-src` `4e4b3747d`)  
**Recipe Directory on `<spark0-ip>`:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0127` (`KV_SPLIT=0`, `SESSION_MARKS=1`, `PROGRAMS_MAX=256`, `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `MHC_PROJ_MIN_ROWS=2`, `COEF_LATE=1`, `L2PF_O_NO_IX=1`, `LIN2_CLUSTER=1`, `memguard.sh` active; GB10 clock-locks untouched)

---

## 1. Hydrogen Adjudication of Carbon vs. Neon TP=2 Findings
Full verbatim adjudication saved at `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`.
- **Resolved Disagreements:** Exact static replicated backbone bytes = `461.80 MB` (`fixtures/dense-k2.txt` `K2=8` on `L1..39` `wq_a`/`wkv`) + `~53.5 MB` DSpark; `wo_b` runs `sk=1, wk=8` (Neon right on `sk=1`, Carbon right on `K=2` halves); `router_gemv` sharding should run before decoupled `shared_expert` (Neon's ordering avoids 48-SM contention); `L20` `s.kv.ik` cannot be dropped under alternating-owner indexers because `L24`/`L32` `.reindex` read `s.kv.ik.L20`.
- **Solo Catches Evaluated:** Landed in `0127` (`PlanLink.hold()` + `op_engram_warm` + flush guards, lockstep `single_hca_bytes=16384`, `lin2.cu` PDL/PTX fixes unlocking `LIN2_CLUSTER=1`, Engram `bulk_limit=256`, `calibConfigId` v16). Queued for `0128` prototype: standalone `tf-tp-test` `K=2` direct-RDMA `x3ld_epi.down -> mhc` microbenchmark, Neon's sharded `router_gemv`, and Carbon's inline-RDMA `ctrl_off` control ring. Disproved/not worth running down: `EP=2` MoE (`+1.5..9.2 ms` regression), piggybacked `mHC proj_coef` (breaks FP32 order & hurts `mode=14` overlap), side-stream `engram_rows` (corrupts `roce.state[0]`), `K=4` chunks, asymmetric `60/40` `KV_SPLIT`, and `mlx5dv` GPU-direct UAR doorbell.

---

## 2. Patch `0127` Summary (`zig/patches-upstream/0127-dsv41-0127-planlink-hold-roce-single-hca-lin2-pdl-engram-cap.patch`)
1. **Control-Plane Coalescing ("Start Node 2 First"):** Switched `op_rows_keep` (`batch.zig:339`), `op_engram_warm` (`batch_engram.zig:34`), and `op_arm` (`dspark_slots_device.zig:87` via `SlotPass.holdOp`) to `PlanLink.hold()`, collapsing `4–15` TCP frames/round into 1 frame with `op_rows`; added explicit `flush()` guards in `saveTurn`, `beginPrefill`, and `targetWindow` `errdefer`.
2. **Lockstep `single_hca_bytes = 16384`:** Updated `roce_guard.zig:13` and `mailbox_ce.cuh:428` (`kRoceSingleHcaBytes = 16384u`) together (rebuilt `tp_mailbox.fatbin`), saving 1 PCIe UAR MMIO doorbell + CQE poll per `R=1` `10 KiB` backbone exchange while keeping dual-rail 400 GbE striping for `R>=2` (`>=20 KiB`) and prefill.
3. **`lin2.cu` PDL & PTX `fence_acq_gpu()` / `atom.acq_rel.gpu` Parity:** Ported `0125`/`0126` epilogue-after `pdl_trigger()` and strict PTX fences to `lanes2_kernel`, `linear2_kernel`, and `lanesc_kernel`, safely unlocking `LIN2_CLUSTER=1` (`R=17..32` DSMEM split-K).
4. **Engram Prefill LRU Protection & Calib v16:** Lowered `engram_rows_linux.zig:223` `bulk_limit` from `16384 -> 256` so 2,048-row prefill batches don't evict hot decode N-grams; bumped `calibConfigId()` to `dsv41-calib-v16-p0127` and added `TF_DSV41_LIN2_CLUSTER`.

---

## 3. Verified SHA-256 & Calibration (`calib-0127-50fbe62fd21c559a.json`)
- `tensorfold-dsv41`: `e0067e18df30d7db324d37adf21da5c9e86d9d56281d883c95c0d6d03c49433b`
- `tf-dsv41`: `c4a468cdd252a10b1c7a48897229a4097c5f5eb6c3c3a392f51a08cba605dee9`
- `tp_mailbox.fatbin`: `1337c063870fc0c0c60ed72770c58684eb0c7fbe17fe8262efe29f2e6f2e8b72`
- **All-time lowest calibration across the curve (`LIN2_CLUSTER=1` active):**
  - `draft (W3, S1)`: **`3.192 ms`** (`W3 = [3.19, 3.86, 4.27, 4.91]`, `W5 = [3.57, 4.62]`)
  - `verify R=1 / 6 / 8 / 16 / 32 / 48 / 64`: **`21.82 / 38.3 / 42.2 / 61.17 / 101.2 / 142.3 / 184.6 ms`** (Stock: `22.52 / — / 45.32 / 65.37 / 108.5 / 151.0 / 188.24 ms`)
  - `S1(1/4/6)`: **`22.9 / 33.2 / 38.3 ms`**; `S4(12)`: **`62.3 ms`** (Stock: `66.8 ms`)

---

## 4. `0127` Full Benchmark & Correctness Validation

### A. `bench_ds41.py` (Warmed Run 2 — Stock `int0121` vs **`0127`**)

| Case | Stock `int0121` | **`0127` Run 2** | **`0127` vs Stock** | Stock TTFT | **`0127` TTFT** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C1 prose T=1.0 top_k=20` | 56.23 | **65.09** | **+15.8%** | 350 ms | **200 ms** |
| `C1 code  T=1.0 top_p=0.95` | 69.55 | **78.58** | **+13.0%** *(record)* | 323 ms | **176 ms** |
| `C4 prose T=1.0 top_k=20` | 127.44 | **157.59** *(39.4/str)* | **+23.7%** *(record)* | 1028 ms | **793 ms** |
| `C4 prose T=1.0 top_p=0.95` | 142.76 | **149.99** *(37.5/str)* | **+5.1%** *(record)* | 682 ms | 797 ms |
| `C4 prose T=0.0 greedy` | 152.61 | **160.34** *(40.1/str)* | **+5.1%** *(record)* | 683 ms | **657 ms** |

### B. `tools/bench.py` (`int0121` Stock vs **`0127`**)
- **`multi.4.aggregate_tok_s`:** `123.07` -> **`132.71 tok/s`** (**+7.8%**, per-stream `33.79`, **+5.3%**)
- **`prefill.8000.tok_s`:** `2696.3` -> **`2875.9 tok/s`** (**+6.7%**, TTFT `2.67 s`, record even with `SESSION_MARKS=1`!)
- **`prefill.64000.tok_s`:** `2971.8` -> **`3261.0 tok/s`** (**+9.7%**, TTFT `18.80 s`)
- **`needle.64000`:** **2/2 CORRECT**, TTFT `21.91` -> **`18.85 s`** (**-13.9%**)

### C. Full Correctness, Caching & Headroom Gates (All Passed, 0 Errors)
- `tools/concurrent_check.py` (default, `--tool`, `--stream`): **12/12 OK**
- `tools/anthropiccheck.py`: **all ok**
- `extra_checks.py` (`0119`+`0120`): **EXTRA CHECKS OK** (`71K` cached joiner `1.5 s`, stream gap `p50=4 ms, p99=29 ms`)
- `tools/vision_order.py`: **22/22 pass** (`repeated_first: 0`)
- Mixed 4-stream greedy + host-fallback sampled (`top_k=200`, `min_p=0.05`): **4/4 OK** (`3.14–3.40 s`)
- 9.9K shared-prefix reuse (`SESSION_MARKS=1`): **`9,888 / 9,907` (99.8% cached), `1.04 s` vs `3.94 s` cold (`3.8×` faster)**
- Fresh greedy determinism: **match** (`7f9174042188`); `8/8` draft graphs & `40/40` device draft chains exact; post-bench RAM **5.9 GiB** free Rank 0 / **5.0 GiB** free Rank 1; zero errors/panics on both ranks.
