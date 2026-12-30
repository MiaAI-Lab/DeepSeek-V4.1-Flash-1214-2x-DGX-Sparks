> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0128` Post-Swarm Tuning, Build & Validation Receipts

**Date:** 2026-12-20  
**Durable Image Running Live:** `tensorfold-dsv41:dsv41-mul1-tp2-dda623bc3637` (patches `0001`–`0128` + `9000`, 100% lexical `git apply` parity with `/tmp/tf1214-src` `7f1c27b04`)  
**Recipe Directory on `<spark0-ip>`:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0128` (`KV_SPLIT=0`, `SESSION_MARKS=1`, `PROGRAMS_MAX=256`, `GRAPHS_MAX=48`, `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `MHC_PROJ_MIN_ROWS=2`, `COEF_LATE=1`, `L2PF_O_NO_IX=1`, `LIN2_CLUSTER=0`, `memguard.sh` active; GB10 clock-locks untouched)

---

## 1. Phase 0 & Phase 1 Findings on `0127` (`04a31aff438b`)
Guided by the 8/9 `opt0127_next_frontier` cross-family swarm (`docs/research/opt0127_next_frontier_combined_hydrogen.md`):
- **Phase 0 Blind-Spot Baselines (live `0127`, zero restart):**
  - `C=6` (`multi.6`, `PARALLEL=6`): **`143.51 tok/s`** aggregate (`25.26` per stream, `0` errors); `multi.4`: **`133.18 tok/s`**; `decode`: **`63.55 tok/s`** (`accepted/drafted = 0.57`).
  - `128K` prefill: **`3,005.0 tok/s`** (`40.81 s`); `128K` needle: **3/3 CORRECT** (`0.1 / 0.5 / 0.9`, `3,061 tok/s`, **`66.9 tok/s` decode at 128K**).
  - `256K` prefill: **`2,696.0 tok/s`** (`90.98 s`); `256K` needle: **CORRECT** at `0.1 / 0.5` (`2,694 tok/s`, **`70.2 tok/s` decode at 256K**); post-256K free RAM: **`6.1 GiB` Rank 0 / `4.7 GiB` Rank 1** (well above `FLOOR_GIB=3.5`).
- **Phase 1A `LIN2_CLUSTER=0` Isolation (confirmed swarm prediction `8/8`):**
  - Disabling `LIN2_CLUSTER` on `0127` recovered `R=16` (`61.174 -> 60.302 ms`, `-0.872 ms`), `R=4` (`33.649 -> 33.156 ms`, `-0.493 ms`), `slot` (`6.074 -> 5.756 ms`, `4+4: 48.303 -> 48.001 ms`), physical `R=32` (`107.27 -> 106.57 ms`), and physical `R=64` (`202.77 -> 201.40 ms`), jumping fixed-salt `multi.4` **`133.18 -> 137.42 tok/s` (`+3.2%`)** and `multi.6` **`143.51 -> 145.11 tok/s` (`+1.1%`)**.
- **Phase 1B/1C Zero-Rebuild Knob Sweeps:**
  - **Promoted winners:** `GRAPHS_MAX=48` (`0` CUDA graph LRU evictions: `captures == 2 * builds = 60` in `ph_p1b.json`, holding up to `96` split graphs with `5.5 / 5.0 GiB` free), `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1` (`prefill.8k: 2,865 -> 2,915 tok/s` `+1.7%`, `prefill.64k: 3,262 -> 3,296 tok/s` `+1.1%`, `0 B` steady RAM).
  - **Falsified & dropped:** `DS_L2PF_MASK=8` (regressed `draft` `3.194 -> 3.365 ms`, `+5.4%`), `ROCE_BLOCKS=8` / `ATTN_SPLIT_ROWS=4` / `DEPTH_HOST_MS=0.10` (`R=1: 21.747 -> 21.991 ms`, `multi.1: 61.88 -> 58.71 tok/s`).

---

## 2. Patch `0128` Summary (`zig/patches-upstream/0128-dsv41-0128-dense3-rh16-lin2-twotile-engram-l14-gate-shardindexall.patch`)
1. **`dense3` Single-Pass SMEM Extended to `M=13..16` (`RH=16`):** Extended `dense3.cu:217` `RH` from `M<=12` to `M<=16`, `exl3_block_dense.zig:289` `allowDynamicShared(64 * 1024)` (`64 KiB <= 101,376 B` on `sm_121`), and `lanesRedSmem` `m <= 16` — eliminating the 2-pass `rlo=0,8` reduction loop on bucket `R=16` (`-1.824 ms` vs `0127` `cl1`, `-0.952 ms` vs `0127` `cl0`).
2. **`LIN2_CLUSTER` Two-Tile (`M=17..32`) Gate + `lin2.cu` Dead `x1` Load Fix + Dynamic SMEM Opt-In:** Restricted `lanesc_kernel` dispatch (`exl3_block_dense.zig:425`) to `twoTile(M)` so `M=1..16` stays on single-pass `lanes_linear_kernel` even if `LIN2_CLUSTER=1` is toggled; passed per-tile `has_hi[u] = (R > 8)` into `load_a` in `lin2.cu:392,401` (removing 2× dead `x1` loads on `M=17..24`); added `allowDynamicShared(48 * 1024)` in `Lin2.resolve`.
3. **Post-`L14` `engram_gate` `gatedEnd()` + Vectorized Prefill `shardIndexAll()`:** Pre-allocated `f.gated_end` on gate open (`engram_gate_fwd.zig`), recorded `f.gated_end` right after the last Engram layer (`L14`) inside `gateCopy` using `recordExternal` during CUDA graph capture (`record` when eager), skipped the late `L39` overwrite in `forward_engram.zig:gatedEnd`, added `f.gated_end` handle to `batch_graph.zig` and `forward_graph.zig` fingerprints, and switched prefill `engram_host.zig:prefetch()` to single-pass `h.shardIndexAll()`.
4. **Vision Cache CLI Relaxation & Calib v18:** Allowed `--vision-image-cache-mib` when `TF_DSV41_VISION_ADDR` is set (`server/cli.zig:269`) and bumped `calibConfigId()` to `dsv41-calib-v18-p0128`.
5. **Empirically Reverted During `0128` Staging (Falsified in `0128` v1):**
   - Dropping `block.zig:503`'s `k2 != 10` filter in `denseGb10Enabled()` regressed `draft` (`+0.091 ms`) and `R=10/12` (`+0.43..+0.82 ms`) by forcing extra split-K reductions on `K2=8/12` projections — reverted.
   - Calling `g.src.vtable.issue(L14)` before `rows(L1)` in `Gate.run` (`engram_gate.zig`) caused `rows(L14)` to reap background prefill `io_uring` reads (`10–18 ms` spikes under concurrent prefill) — reverted.

---

## 3. Verified SHA-256s & Calibration (`docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json`)
- `tensorfold-dsv41`: `3ecb3141bf197d56f3427002d547b5b47b9d7ace931e2d2f783ebc92b9a9ed70`
- `tf-dsv41`: `179fdd45746cc6c4b4e56731113931af35b88386e6c502dea725ec51dded6274`
- `tp_mailbox.fatbin`: `1337c063870fc0c0c60ed72770c58684eb0c7fbe17fe8262efe29f2e6f2e8b72`

| Build | `R=1` | `R=3` | `R=4` | `R=8` | `R=12` | `R=16` | Physical `R=32` | Physical `R=64` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock (`int0121`) | `22.519` | `31.428` | `35.666` | `46.980` | `56.333` | `65.367` | `118.07` | `203.13` |
| `0126` Exp 2 (`cl0`) | `21.846` | `29.565` | `33.194` | `42.242` | `51.661` | `59.348` | `107.11` | `202.12` |
| `0127` (`cl1`) | `21.824` | `29.916` | `33.649` | `42.229` | `51.315` | `61.174` | `107.27` | `202.77` |
| `0127` (`cl0`) | `21.747` | `29.654` | `33.156` | `42.245` | `51.219` | `60.302` | `106.57` | `201.40` |
| **`0128` final** | **`21.767`** | **`29.634`** | **`33.137`** | **`42.120`** | **`51.055`** | **`59.350`** | **`106.93`** | **`201.91`** |

---

## 4. `0128` Final Benchmark & Correctness Results (`dda623bc3637`)
- **`tools/bench.py` (fixed `--salt p0base0127`, `--reps 3`, identical to Phase 0 `0127`):**
  - `multi.4`: **`135.22 tok/s`** (up to `137.1`, `35.09` per-stream; `+1.5%` vs `0127`'s `133.18`, `+9.8%` vs Stock)
  - `multi.6`: **`145.73 tok/s`** (**new all-time record**, up to `148.3`, `25.69` per-stream; `+1.5%` vs `0127`'s `143.51`)
  - `prefill.8000`: **`2,897.09 tok/s`** (`2.65 s`, **new all-time record**; `+0.7%` vs `0127`, `+7.5%` vs Stock)
  - `prefill.64000`: **`3,273.98 tok/s`** (`18.74 s`, **new all-time record**; `+0.4%` vs `0127`, `+10.1%` vs Stock)
  - `needle.64000`: **`18.80 s`** (`3,262.9 tok/s`, **CORRECT**, `62.7 tok/s` decode; **new all-time low**)
- **`tools/smoothness.py`:**
  - `steady_c4`: **`137.0 tok/s`**, P50 `23.8 ms`, P99 `64.2 ms` (`+2.8%` vs `0127`'s `133.3 tok/s`)
  - `steady_c2`: **`99.5 tok/s`**, P50 `17.0 ms`, P99 `48.6 ms`, Max `49.9 ms` (`0` spikes >100 ms)
  - `tool_stream`: **`69.1 tok/s`**, P50 `30.2 ms`, P99 **`57.7 ms`** (down from `63.0 ms` on `0127`)
- **`bench_ds41.py` (2 passes, thinking on):**
  - `C1 prose T=1.0 top_k=20`: **`66.86 tok/s`** (`+2.7%` vs `0127`'s `65.09`); `C1 prose T=1.0 top_p=0.95`: **`64.12 tok/s`** (`+1.0%` vs `0127`'s `63.51`); `C1 code`: **`76.24 tok/s`**; `C1 greedy`: **`65.20 tok/s`** (TTFT `199 ms`, deterministic SHA `4d5c80cf` across both passes); `C4 greedy`: **`152.59 tok/s`** (TTFT `675 ms`); `C4 top_k=20`: **`148.30 tok/s`**; `C4 top_p=0.95`: **`146.21 tok/s`** (TTFT **`615 ms`**, `-182 ms` vs `0127`).
- **All Correctness Gates & Headroom:**
  - `concurrent_check.py`: **4/4 OK**
  - `anthropiccheck.py`: **ALL OK**
  - `vision_order.py`: **22/22 PASS** (`repeated_first=0`)
  - `session_marks_check.py`: **PASS** (`Red/Beta 8,688/9,604`, `Green/Alpha 7,488/9,604`)
  - `prompt_reuse.py 9900`: **OK** (`98%` cached — `3.8 s` cold -> **`0.6 s`**, **`6.3×` faster**)
  - Aggregate MTP acceptance (`/metrics`): **`13,558 / 22,150 = 61.2%`**, `kv_pool` waiting = `0`
  - Post-all-gates RAM headroom: **`5.5 GiB` Rank 0 / `5.0 GiB` Rank 1 available** (`96` split row graphs held, `0` evictions, `memguard` floor `2.0 GiB`).
