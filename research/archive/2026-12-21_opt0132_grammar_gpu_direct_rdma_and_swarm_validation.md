> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `0132` Post-Swarm Benchmark & Production Validation (2× DGX Spark)

- **Date:** 2026-12-21
- **Hardware:** 2× NVIDIA DGX Spark (`<spark0-ip>` / `<spark1-ip>`, GB10 `sm_121`, 48 SMs, `101,376 B` SMEM, ~273 GB/s LPDDR5X, Grace 10P+10E CPU, dual-rail 200 GbE CX7 RoCEv2, local NVMe Engram, `128 GiB`/Spark; GPU clock-lock strictly untouched).
- **Live Production Config (`scripts/config.sh`, staged in `.int0132`):**
  - `PORT=8000`, `PARALLEL=6`, `POOL_TOKENS=1572864`, `KV_SPLIT=0`, `VISION_ON_WORKER=1`, `ROUND_GRAPH=1`, `GRAPHS_MAX=96`, `ENGRAM_CACHE=1468006`, `LIN2_CLUSTER=0`, `PF_4K=0`, `PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `NCCL_PASSTHROUGH=1`, `NCCL_MIN_NCHANNELS=4`, `NCCL_MAX_NCHANNELS=4`, `TF_DSV41_MOE_DIRECT_RDMA=1`, `TF_DSV41_L2PF_EXPERTS=64` (C=1-gated to `n <= 6` & `ucount <= 16`).
- **Patch:** `zig/patches-upstream/0132-dsv41-0132-grammar-mask-gpu-post-down-projcoef-x3ld-gpu-atomic-l2pf-c1-costs-jsoncopy-v2.patch` (`/tmp/tf1214-src` `0dfca5d2b`).
- **Calibration profile:** `docs/research/profiles/calib-0132-e1a94189cc939815.json`.

---

## 1. What `0132` Changed
1. **In-place CUDA `dsv41_grammar_mask` (`glue.cu`, `kernels_ops.zig`, `grammar_gpu.zig`):** `18` registers, `0` spills — stages only compact `u32` bitmasks asynchronously HtoD and masks `w.logits` in-place on `r.stream` with zero `cuMemcpyDtoHAsync` and zero `r.stream.synchronize()`, saving **`15.5 MiB`/rank** pinned host RAM and dropping `.grammar` phase time from **`30.565 ms/call` → `0.012 ms/call`** (`5.75 ms` across `460` calls = **`2,547×` reduction**, unblocking `DRAFT_OVERLAP=1` `preIngest` on structured outputs).
2. **Post-`down` `placeProjCoef` / `lateCoef` (`block.zig`):** Relocates `proj_coef` immediately **after** direct-RDMA `x3ld_epi_v1.down` (overlapping CX7 RDMA RTT instead of contending with MoE `down`), recovering `-0.66 ms` at `R=6` (`39.06 -> 38.4 ms`) and `-0.75 ms` at `R=16` (`60.49 -> 59.74 ms`).
3. **GPU-scope arrival atomic (`x3ld_epi.cu`):** Keeps `fence_acq_rel_sys()` to publish `st_relaxed_sys_v4(roce_send)`, downgrades GPU-only `roce_state + 3` arrival counter from `atom.acq_rel.sys` → `atom.acq_rel.gpu` (eliminating `1,600` `.sys` atomics/verify).
4. **C=1-gated routed-expert L2 prefetch (`block_moe.zig`, `l2pf.cu`):** Gates `dsv41_l2pf_experts_ptrs_bulk` (`TF_DSV41_L2PF_EXPERTS=64`) to `n <= 6` rows AND `ucount <= 16` experts — capturing the C=1 decode/tool win (`decode: 63.93 tok/s`) with zero C=4/C=6 bandwidth contention.
5. **Continuous C5/C6 pricing (`draft/costs.zig`):** Fixes the `+12.5 ms` `r=17` (`C=6 × 3 = 18` rows) cliff in `verifyMs` and extrapolates `draftMs`/`draftMsForWidth` for `S > 4` from the measured `S=3→4` slope.
6. **`JsonCopy` v2 (`core/lanes/json_copy.zig`, `dsv41/draft/lookup.zig`):** Raises `max_prompt_tokens` `16384 -> 65536`, caps scans to `max_scan = 256`, adds O(1) cursor lock-on, and allows `JsonCopy` to compete when raw suffix match is weak (`length < 8`) — boosting 512-tok JSON-escaped code copy from `173.5` → **`189.1 tok/s`** (`44` rounds = **`11.64 tok/round`**, `87.6%` acc).

---

## 2. Controlled A/B Verdicts

### Phase 1A (`ROUND_GRAPH=gate` + `ENGRAM_CACHE=1468006` vs. `ROUND_GRAPH=1` + `GRAPHS_MAX=96`)
- **`ENGRAM_CACHE=1468006` (2.8× cache, below `2^21` `RecordMap` cliff) — PROMOTED:** Cut cold Engram miss ratio **`33.2% -> 12.0%` (`-64%`)** and `engram.wait` **`2.501 -> 2.063 ms/call` (`-17.5%`)** while keeping **`7.2 / 6.2 GiB` free RAM** post-bench.
- **`ROUND_GRAPH=gate` vs. `ROUND_GRAPH=1` + `GRAPHS_MAX=96` — KEEP `ROUND_GRAPH=1` + `GRAPHS_MAX=96`:**
  - `ROUND_GRAPH=gate` cut `captures` (`130 -> 25`) and `launch_ms/win` (`0.396 -> 0.104 ms`), **but** regressed `multi.6` from `149.64 -> 144.13` (on `0131`) and `141.82` (on `0132`) because monolithic unsplit graphs eliminated `L0/L1` head-split overlap with `L14` Engram at C=6.
  - Restoring **`ROUND_GRAPH=1` + `GRAPHS_MAX=96`** (holding `48` split windows without eviction) on **`0132`** immediately vaulted **`multi.6` from `141.82 -> 154.37 tok/s` (`+12.55 tok/s`!!)** and **`decode` from `62.01 -> 63.93 tok/s`**!

---

## 3. Final Production Scorecard (`0132` vs. `0128` Final vs. Stock)
| Benchmark (`salt=p0base0127`) | Stock (`int0121`) | `0128` Final | `0130v2` | **`0132` Final (`ROUND_GRAPH=1`, `GRAPHS_MAX=96`)** |
|---|---:|---:|---:|---:|
| **`decode.tok_s` (C=1)** | `59.1` | `61.0` | `58.63` | **`63.93 tok/s`** *(reps `63.9 / 64.0 / 59.9`, **record**)* |
| **`multi.4` aggregate** | `123.1` | `135.22` | `133.18` | **`137.06 tok/s`** *(peak **`142.2`**; `0132` gate: `137.91` / peak `143.7`)* |
| **`multi.6` aggregate** | — | `145.73` | `149.64` | **`154.37 tok/s`** *(reps **`154.4 / 145.7 / 154.4`**, **all-time record**)* |
| **`steady_c2`** | — | `99.5` | `97.9` | **`101.7 tok/s`** *(P50 `17.5 ms`, `0` spikes >100 ms)* |
| **`prefill.8000` / `64000`** | `2,695` / `2,974` | `2,897.1` / `3,274.0` | `2,897.9` / `3,316.1` | **`2,893.0` / `3,305.9 tok/s`** (`2.66 s` / `18.55 s`) |
| **`needle.64000`** | — | `18.80 s` | `18.56 s` | **`18.56 s` (`3,303.3 tok/s`, CORRECT, `0.75` acc)** |
| **`json_copy` (512 tok)** | ~`60` | ~`60` | `173.5` (`0131`) | **`189.1 tok/s`** (`3.23 s`, `44` rounds, `87.6%` acc) |
| **`grammar` hook (`ph.json`)** | — | `38.95 ms/call` | `30.57 ms/call` | **`0.012 ms/call`** (`5.75 ms` / `460` calls, `3/3` schema valid) |
| **`draft` `W3[1..4]` / `W5[1..2]`** | `3.56` | `3.30/3.92/4.35/4.91` | `3.32/3.93/4.36/4.90` | **`3.18 / 3.85 / 4.28 / 4.83` & `3.55 / 4.62 ms` (all records)** |
| **`verify R=2 / 6 / 16 / 48`** | — | `27.34 / 38.22 / 59.35 / 143.83` | `27.65 / 39.06 / 60.49 / 144.55` | **`27.22 / 38.4 / 59.74 / 141.8 ms`** |
| **Correctness Gates (7/7)** | PASS | 100% PASS | 100% PASS | **100% PASS** (`4/4` conc, Anthropic OK, `22/22` vis, marks OK, `prompt_reuse 98%`, `needle 64K`, `3/3` JSON schema, `73.0%` spec acc, `0` kv_pool waits) |
| **Post-Bench Free RAM (R0/R1)** | — | `5.5 / 5.0 GiB` | `7.5 / 6.2 GiB` | **`7.2 / 6.2 GiB`** (`62 / 57 MiB` swap) |
