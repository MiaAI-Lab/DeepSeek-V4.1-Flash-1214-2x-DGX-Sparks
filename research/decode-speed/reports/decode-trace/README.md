# DeepSeek-V4.1 2x DGX Spark Decode Trace Analysis

> *Added when published.* Written by an AI agent on 28 December from `nsys` traces of both Sparks. `0325` is the research build before the changes, `900` the same with ten switches on. The traces themselves are not included. Reasons given for a time are the agent's reading, not tests. [best2.txt](best2.txt) sums up a later trace: 32.28 ms a round, 31.89 busy.
> Section 7 lists proposals. What became of them is in [FINDINGS.md](../../FINDINGS.md). `PROCESS-REVIEW` is [this report](../process-review/README.md).

*(M) = measured from nsys sqlite traces. (C) = computed from `bytes.json`, `ledger.txt`, and trace times. Pure byte time uses 240 GB/s.*

## 1. What the Trace Can and Cannot Show
- **Real GPU times (M):** `CUPTI_ACTIVITY_KIND_KERNEL` was collected via CUPTI software instrumentation (`MODE=Node`). Kernel `start`/`end` are real GPU execution timestamps, not host launch times (`cuGraphLaunch` runs ~0.95 ms on CPU while 916 graph nodes run ~29 ms on GPU).
- **Graph nodes resolved (M):** All graph-launched kernels carry `graphId` and `graphNodeId` (144,198 of 147,142 kernels in `0325.r0`).
- **Two-rank alignment (M):** `r1` starts 18 rounds (~648 ms) after `r0` (SSH start in `trace.py`). Verified row-count sequences match 100.0% at offset `k=18` (`122/122` in `0325`, `126/126` in `900`). `UTC(r1)-UTC(r0)` is constant (`+2.59 ms` in `0325`, `+3.34 ms` in `900`; stdev `0.07–0.09 ms`), allowing exact pairing of all 96 `tp_roce` barriers per round.
- **Cannot show:** Hardware PMU, SM, L2, or DRAM bandwidth counters (all byte times and GB/s are (C)). No CPU sampling (`--sample=none`), OS context switches, or NVTX; host gaps are bounded by `RUNTIME`/`SYNCHRONIZATION` calls only. Exact unique active experts per layer are not in the trace (expert bytes are (C) from `ledger.txt`). Software node tracing drops 281–743 incomplete events at `nsys stop` (excluded via complete interior rounds) and may inflate host `cuGraphLaunch` duration.

## 2. Decode Rounds and Row-Count Distribution (M)
A round starts at `entry` graph (`embed_send_kernel`, 24 nodes; `rows = gridX // 20`) -> `main` graph (`gate_copy_kernel`, 909 nodes for 1 row, 916 for 2–4 rows) -> `draft` graph (`embed_send_kernel`, 85 nodes) -> next `entry`.

| Trace | Rounds | Mean ms | Med ms | 1-row (n, ms) | 2-row (n, ms) | 3-row (n, ms) | 4-row (n, ms) |
|---|---:|---:|---:|---|---|---|---|
| `0325.r0` | 140 | 34.670 | 34.702 | 8 (5.7%) 28.37 | 39 (27.9%) 32.27 | 65 (46.4%) 35.33 | 28 (20.0%) 38.27 |
| `0325.r1` | 132 | 34.581 | 34.677 | 6 (4.5%) 28.05 | 35 (26.5%) 31.93 | 64 (48.5%) 35.27 | 27 (20.5%) 37.83 |
| `900.r0` | 144 | 33.574 | 33.544 | 9 (6.2%) 28.31 | 40 (27.8%) 30.96 | 66 (45.8%) 34.30 | 29 (20.1%) 37.16 |
| `900.r1` | 136 | 33.480 | 33.554 | 6 (4.4%) 28.10 | 37 (27.2%) 30.58 | 66 (48.5%) 34.28 | 27 (19.9%) 36.69 |

## 3. Round Time by Kernel Family (M)
Streams overlap: L2 prefetch (`paced_kernel` + `segments_kernel`, `12.17–12.44 ms` raw, `129/rd`) runs concurrently with compute (`0.06 ms` exposed). Non-prefetch compute overlaps `1.48–1.88 ms/rd` (mostly `coef_kernel`, `ix_wp`, `kv_norm_store`, and stream-24 `drafter_prep` `0.39 ms` raw). Wall-clock partition assigns every ns to one critical-path bucket and sums **exactly** to mean round time (`diff = 0.000 ms`).

| Family | `0325.r0` Wall | `0325.r1` Wall | `900.r0` Wall | `900.r1` Wall | `900.r0` Raw ms | Cnt/rd | Mean us |
|---|---:|---:|---:|---:|---:|---:|---:|
| experts (40L) | 13.769 | 14.033 | 13.639 | 13.795 | 13.639 | 120.0 | 113.7 |
| dense (`wq/wo/rot`) | 6.821 | 7.086 | 7.342 | 7.456 | 7.366 | 248.0 | 29.7 |
| drafter (graph) | 3.183 | 3.180 | 3.209 | 3.174 | 3.250 | 76.0 | 42.8 |
| exchange (`tp_roce`, main) | 2.993 | 2.026 | 2.834 | 2.028 | 2.835 | 86.0 | 33.0 |
| mHC (40L) | 1.187 | 1.326 | 1.187 | 1.294 | 1.753 | 161.0 | 10.9 |
| head (main) | 1.069 | 1.068 | 1.061 | 1.071 | 1.061 | 2.0 | 530.5 |
| indexer/search (8L) | 1.088 | 1.098 | 1.039 | 1.028 | 1.382 | 69.6 | 19.9 |
| engram (2L) | 1.704 | 1.689 | 0.992 | 1.079 | 0.992 | 12.0 | 82.7 |
| router (40L) | 0.940 | 0.926 | 0.904 | 0.922 | 0.904 | 40.0 | 22.6 |
| attention (40L) | 1.273 | 1.251 | 0.709 | 0.728 | 0.709 | 40.0 | 17.7 |
| gpu_idle (gaps) | 0.459 | 0.713 | 0.473 | 0.713 | 0.000 | — | — |
| verify/embed/carry | 0.113 | 0.118 | 0.113 | 0.120 | 0.113 | 10.0 | 11.3 |
| l2_prefetch (exposed) | 0.057 | 0.061 | 0.059 | 0.062 | (12.255) | (129.0) | (95.0) |
| kv + drafter_prep (exp.) | 0.012 | 0.009 | 0.011 | 0.011 | 0.606 | 52.0 | 11.7 |
| **SUM (exact check)** | **34.670** | **34.581** | **33.574** | **33.480** | — | — | — |

## 4. Idle GPU Gaps vs Peer/Network Waits (M)
- **GPU idle (no kernel on any stream):** `0.459` / `0.473 ms/rd` on `r0` (`0325`/`900`), `0.713` / `0.713 ms/rd` on `r1`. Memcpy/memset covers `0.022–0.032 ms`; rest is true empty GPU (`0.432–0.682 ms`).
- **Gap sizes (`900.r0` / `900.r1`):** `<1 us`: ~252/241 gaps = `0.030 ms` (intra-graph launch); `1–5 us`: `0.007/0.009 ms`; `5–20 us`: `0.060/0.049 ms` (verify chain); `20–100 us`: `0.049/0.057 ms`; `>=100 us`: `1.35/1.82` gaps = **`0.327 / 0.569 ms`**.
- **Where idle time sits (all host work):**
  - `d->e` (`0.326 ms` r0, `0.472 ms` r1): `draft_markov_nuc -> carry` (`0.114/0.164 ms`, `cuEventSynchronize` + CPU work) and `carry -> next entry` (`0.207/0.302 ms`, token emit + H2D/D2D + `cuGraphLaunch(entry)`). `r1` is `+0.146 ms` slower waiting on `r0` host sync.
  - `e->m` (`0.053 ms` r0, `0.136 ms` r1): `_site(entry) -> gate_copy(main)`. `cuGraphLaunch(main)` takes `0.95 ms` median on CPU, outlasting `r1`'s `0.80 ms` `entry` graph!
  - `m->d` (`0.061 ms` r0, `0.072 ms` r1): 4 gaps of ~15 us between verify/accept/stage kernels.
  - Intra-graph (`entry`+`main`+`draft`): only **`0.033–0.034 ms/rd`** total across ~1,025 nodes.
- **Peer/network waits live INSIDE `tp_roce`, not in GPU-idle gaps!** Across 96 aligned barriers/rd (`900`, 126 pairs):
  - Total `tp_roce`: `r0 = 2.776 ms`, `r1 = 2.151 ms` (`0325`: `2.849` / `2.149 ms`).
  - Irreducible RoCE (`sum(min)`): **`1.171 ms/rd`** (`12.2 us`/barrier; `0325`: `1.213 ms`).
  - **Rank skew (waiting on peer):** `r0` waits on `r1` **`1.605 ms/rd`**; `r1` waits on `r0` **`0.980 ms/rd`**.
  - Skew by barrier (`900`, `r0_wait / r1_wait` ms): `main_attn` (39x) `0.538 / 0.384`; `main_moe` (39x) `0.411 / 0.327` (expert imbalance); `main_engram_gate` (2x, mostly barrier #3 from `cuGraphLaunch(main)` jitter) `0.313 / 0.145`; `entry_embed` (1x, from `r1`'s `d->e` host gap) `0.156 / 0.000`; draft+verify+other `0.187 / 0.124`.

## 5. Top 10 Kernels/Gaps Above Pure Byte Time at 240 GB/s (`900.r0`)
Total `900.r0` round = `33.574 ms` (M) vs pure byte time `25.838 ms` (C, `6.20 GB` @ 240 GB/s) -> net excess **`+7.736 ms`** (C; note `wo_b` `-0.566`, `wq_a+wkv` `-0.159`, `draft_layers` `-0.219` run >240 GB/s from L2 prefetch).

| Rank | Kernel / Gap | `900.r0` Wall (M) | `900.r1` Wall (M) | Byte @ 240 (C) | `900.r0` Excess (C) | `0325.r0` Excess (C) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `tp_roce` (all 96 barriers) | 3.051 | 2.189 | 0.000 | **+3.051** | +3.165 |
| 2 | mHC (`boundary`+`coef`, 40L) | 1.187 | 1.294 | 0.328 | **+0.860** | +0.860 |
| 3 | experts (40L `guf`+`dnb`+`rot`) | 13.639 | 13.795 | 12.787* | **+0.852** | +0.952 |
| 4 | dense: `wo_a` (40L) | 2.422 | 2.455 | 1.748 | **+0.675** | +0.246 |
| 5 | indexer/search (8L) | 1.039 | 1.028 | 0.401* | **+0.638** | +0.686 |
| 6 | attention (40L `split`/`wh`) | 0.709 | 0.728 | 0.167* | **+0.542** | +1.107 |
| 7 | `gpu_idle` (host + intra-graph) | 0.473 | 0.713 | 0.000 | **+0.473** | +0.459 |
| 8 | drafter: `markov`+`nuc64` (3x) | 0.490 | 0.494 | 0.072* | **+0.418** | +0.426 |
| 9 | dense: `seg_rot_in` (80L) | 0.320 | 0.324 | 0.000 | **+0.320** | +0.308 |
| 10 | engram (2L `x8`+`gate`+`fuse`) | 0.992 | 1.079 | 0.696 | **+0.296** | +0.394 |

*\*Bytes computed from `ledger.txt` (experts ~3.07 GB), ~40 MB KV, ~25 MB index keys, and 16.56 MB FP8 Markov W2 + 0.77 MB scores (`glue.cu:502`). Router (`+0.249 ms` excess on `900.r0`) is #11.*

## 6. Baseline (`0325`) vs Ten Switches (`900`) — Does It Add Up? (M)
Raw trace delta: **`-1.096 ms`** (`r0`), **`-1.100 ms`** (`r1`). Row-count-matched delta: **`-1.070 ms`** (`r0`), **`-1.069 ms`** (`r1`) — matches the campaign's `-1.02 ms` within `0.05 ms`. Kernel-by-kernel (`r0`, row-matched):
- **`ENGRAM_X8=1` (`-0.718 ms`):** `engram_cutlass` `1.339 -> tf_dsv41_engram_x8 0.667` (`-0.672 ms`) + `gate_copy` `-0.048 ms`. **Gap found:** `rows=1` still runs BF16 `gemvx` (`683 us x 2`), so 1-row rounds only saved `-0.064 ms`!
- **`ATTN_WRITE_FEW=1` (net `-0.045 ms`!):** `attention` dropped **`-0.564 ms`**, **but `dense: wo_a` regressed `+0.428 ms` and `wo_b` `+0.063 ms` (`dense` total `+0.519 ms`)**! Why: cutting `attention` by 14 us left `segments_kernel` (L2 prefetch for `wo_a+wo_b`) unfinished when `wo_a` started (`wo_a` overlap with `segments_kernel` rose `40.0 -> 52.1 us`, 86.5%), making `wo_a` run cold and contend on the bus!
- **`X3LD_EPI_GU_FILL=4` + `PD_GU=2` + `GU_WIDE=1` (`-0.099 ms` r0, `-0.215 ms` r1):** `dnb` dropped `-0.577 ms`, offset by `guf` costing `+0.448 ms`.
- **`exchange (tp_roce)` (`-0.158 ms` r0, `+0.006 ms` r1):** `r1`'s larger expert win reduced `r0`'s peer wait.
- **`IX_WP_KERNEL=1` (`-0.047 ms` wall, `-0.409 ms` raw):** `ix_wp` dropped `0.587 -> 0.178 ms` raw, but overlaps `wq_b`.
- **`ROUTER_MATCH=1` (`-0.036 ms`), `MHC_BOUND_WAITERS=1` (`0.000` r0 / `-0.032` r1), `MARKOV_SNAKE`+`DRAFT_ATTN_SPLIT` (`+0.026` r0 / `-0.005` r1), other (`+0.007 ms`).** Sum = **`-1.070 ms`** (exact).

## 7. Ranked Exact Next Steps (Output-Preserving)
*Already measured since the reviews: `L2PF_X_MB=9` saves `0.475 ms`; `GAP=1 + FRONT_SPLIT=mhc,wkv + ROUND_PREFETCH=both + KV_KEEP=after + PACK12=router` together save `0.639 ms` (`33.61 -> 32.97 ms`).*

1. **Fix `wo_a`/`segments_kernel` L2-prefetch collision (`0.25–0.45 ms/rd`, C):** `wo_a` regressed `+0.43 ms` under `ATTN_WRITE_FEW` (86.5% overlap with `segments_kernel`). *Covered by:* **0760** (`L2PF_O_PACE_GBPS`, `BUS_PIECES`, `BUS_PREFETCH=early`) + **O-budget sweep** (`PROCESS-REVIEW` §4 #1); also launch `O` prefetch during `wq_b`.
2. **Rebalance routed expert placement across ranks (`0.30–0.50 ms/rd`, C):** `main_moe` `tp_roce` skew is `0.411` (`r0`) + `0.327` (`r1`) = `0.74 ms/rd`. *Covered by:* **PROCESS-REVIEW §4 #6** (no patch yet; replay recorded expert IDs first).
3. **Shrink `mHC` + `router` + `wkv` + `KV` (`0.25–0.45 ms/rd`, C; `0.639 ms` M in 5-switch bundle):** `mHC` excess `+0.86 ms` (66 GB/s), `router` `+0.25 ms`, `main_attn` skew `0.54/0.38 ms`. *Covered by:* **0750 (`FRONT_SPLIT=mhc,wkv`)**, **0740 (`PACK12=router`)**, **0754 (`KV_KEEP=after`)**.
4. **Cut host gaps and their `tp_roce` ripple (`0.20–0.35 ms/rd`, C):** `d->e` (`0.33/0.47 ms`) causes `0.156 ms` `entry_embed` spin; `cuGraphLaunch(main)` (`0.95 ms` host) causes `0.136 ms` `e->m` idle on `r1` and `0.31/0.15 ms` barrier #3 skew. *Covered partly by:* **0720 (`GAP=1`)**; new: merge `entry`+`main` or overlap `cuGraphLaunch(main)` + tighten `r1` host sync.
5. **Optimize drafter `nuc64` reduction (`0.15–0.22 ms/rd`, C):** `nuc64_chunk`+`fin`(`grid=1`)+`merge_v2` spend `0.314 ms` on `0.77 MB` (`+0.311 ms` excess). *Not covered by any exact patch* (fuse/parallelize exact top-k/nucleus).
6. **Tune expert bus fill (`0.15–0.30 ms/rd`, C; `L2PF_X_MB=9` already M `-0.475 ms`):** `experts` excess `+0.85 ms/rd`. *Covered by:* **0760 (`BUS_DOWN`, `BUS_UP`, `DENSE_OCC=1`)** + `L2PF_X_MB`/`F` sweep.
7. **Fuse `seg_rot_in_kernel` into `lanes_linear_kernel` (`0.15–0.25 ms/rd`, C):** 80 tiny launches/rd = `0.320 ms` wall for 0 MB weights. *Not covered by any patch.*
8. **Use `ENGRAM_X8` on `rows=1` (`0.04 ms/rd` avg, `0.65 ms` on 1-row rounds, C):** `rows=1` still calls BF16 `gemvx` (`1.37 ms`). *Not covered* (patch `ENGRAM_X8` 1-row dispatch).
9. **Avoid Layer 39 `wq_b` / stream-24 contention (`0.05–0.09 ms/rd`, C):** `L39 wq_b` takes `143 us` vs `52 us` for `L1..38` (`+0.091 ms`) due to concurrent stream-24 `drafter_prep`. *New:* schedule `drafter_prep` alongside `head`/`tp_roce` or pace it; combine with **0752 (`ROUND_PREFETCH`)** or **0770 (`memo`)**.
10. **Indexer/search optimization (`0.10–0.20 ms/rd` at 96K, C):** `+0.64 ms` excess (`_scores`/`_scores_b`/`topk`). *Covered at long context by:* **PROCESS-REVIEW §4 #5**.
