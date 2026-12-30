> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Unexplored Performance Frontier Roadmap: 2× NVIDIA DGX Spark GB10 (`DeepSeek-V4.1-Flash-1214`)

**Date:** 2026-12-25 (UTC-08:00). Live results stamped `2026-12-26` are UTC log times from the same evening.  
**Target stack:** TensorFold Zig + CUDA, `v1.6.1` + recipe PR `#316` (`937dbe8`), 2× DGX Spark GB10 (`sm_121`; a few units `sm_121a`).  
**Audience:** AI coding agents and GPU performance engineers picking up new work without repeating falsified experiments.  
**Provenance:** 7-model audit (`docs/research/2026-12-25_todo_followup_and_frontier_combined.md`); adversarial reviews by Carbon, Astra and Opus (`docs/research/reviews/2026-12-25_roadmap_review_{carbon,astra,opus}.md`); 2026-12-26 router and knob audits (`docs/research/reviews/2026-12-26_{pf_router_tc_root_cause_and_bit_exact_fix,tradeoff_knobs_fixability_audit}.md`); and the overnight Spark logs on the head node (`~/pr-v1.6.1/overnight/{phase1,phase2,exact-cmp-*}.log`, read while the Phase 2 graph ABBA was still running).

**Path convention**

| Prefix | Meaning |
|---|---|
| `F/` | `src/families/deepseek_v41/` under the TensorFold `zig/` root (local checkout `engine/zig/`) |
| `K/` | `kernels/cuda/exl3_block/` under the same root |
| `src/…`, `kernels/…`, `build/…` | Same engine root |
| `L/` | `engine/zig/` (engine with PR `#339`) |
| `scripts/…`, `tools/…`, `docs/…`, `zig/patches-upstream/…` | This recipe repository (local branch `integrate/perf-v1.6.1`) |

**Evidence labels:** **[LIVE]** measured on the Sparks; **[SOURCE]** read in code; **[CPU]** host replay; **[HYPOTHESIS]** unmeasured. Line numbers drift: re-locate by symbol before editing.

**Read before trusting a number**
- Byte-division estimates are *serialized DRAM ceilings*, not measured wall-clock savings.
- No work packet below has been validated on hardware unless it says **[LIVE]**.
- `/tmp/dsv41-up/…` artifacts are ephemeral. Copy any you depend on before a reboot.

**Contents:** §1 physics and evidence · §2 execution and verification protocol · §3 work packets `WP-01`..`WP-23` · §4 priority matrix and quick start · Appendices A–D (layouts, kernel contracts, call graphs, commands).

---

## 1. Hardware Physics & Empirical Law of 2× DGX Spark GB10

### 1.1 Hard physical limits

| Subsystem | Limit / property | Engineering consequence |
| :--- | :--- | :--- |
| **Unified LPDDR5X** | 128 GB per node, **273 GB/s** peak, shared by Grace and GPU over NVLink-C2C | Decode is largely DRAM-bound. 100 MB at peak is ~0.37 ms; at a realistic ~190–220 GB/s it is ~0.45–0.55 ms. L2 reuse, concurrent traffic and launch occupancy decide what reaches wall clock. |
| **GPU** | **48 SMs**, **101,376 B** max SMEM per CTA (static + dynamic), no MIG | Dynamic SMEM above 48 KiB needs an explicit opt-in (`allowDynamicShared()`). Kernels above the limit are refused; stock `#316` logs 7 such `GM_GU3` kernels at every boot. |
| **Occupancy** | 64K registers per SM; multi-CTA residency depends on `__launch_bounds__` and SMEM | A grid of N CTAs does not reserve exactly N SMs. Check registers, spills and CTAs/SM with `--ptxas-options=-v`. |
| **2× ConnectX-7 RoCE + NCCL** | `TF_TP_MAILBOX_MAX_KB=1024` (**1 MiB** ceiling, `scripts/config.sh:549`) | Small decode exchanges use the RoCE mailbox; messages over 1 MiB go through NCCL. Confirm the backend per operation before tuning either. Latency figures such as "~1.5 µs" are estimates until measured. |
| **`PF_OVERLAP=2` traffic** | Pieces are **BF16 all-gathers followed by DtoD copies** (`F/block_prefill.zig:81-111`, `F/forward_glue.zig:155-166`), not all-reduces | The 256-rows-per-piece minimum (`256 × 5120 × 2 B = 2.5 MiB`) applies only when overlap activates; such pieces are above the mailbox cap, so this is NCCL work. |
| **EXL3 arithmetic** | EXL3 units compile with `-O3 --fmad=true` (`build/dsv41_units.zig:3-31`) | Changing an FP32 expression tree changes FFMA pairing and can change greedy output. Keep MMA order, warp order and split order. |
| **NVMe** | DRAM-less TLC, Phison `PS5027-E27T`; **4.2–4.9 GB/s** healthy, **35–150 MB/s** on a full untrimmed disk **[LIVE]** | `SESSION_DISK_GIB=64` bounds only the active `<compat>/rank<r>` folder. Orphan folders filled `/`. Session benchmarks need free space, `fstrim` hygiene and settled writes on **both** ranks. |
| **RAM headroom** | `FLOOR_GIB=3.5`; campaign gate `MemAvailable >= 5.5 GiB` on both ranks after `needle.py` | Every new buffer, graph or weight copy is charged against roughly 7–8 GiB free. |

### 1.2 The empirical law

Changes that have moved end-to-end metrics on this pair fall into three classes:

1. **Cut ~100 MB or more per round of real LPDDR5X reads or host-copy bounces** (`#339`).
2. **Remove CPU work, a GPU→CPU sync, or a queue cliff from the critical path** (`#331`, `#334`).
3. **Get accepted tokens for free, or skip re-prefill** (`#338`).

Sub-1-MiB fabric tweaks, FP32 rewrites, decode PDL chains, extra CPU threads hidden behind GPU work, and large VRAM outlays for sub-millisecond gains have not.

### 1.3 Proven wins

Upstream PRs are open (not merged) at the time of writing; all engine PRs are based on `#316`.

| Change | Result | Verification and caveat |
| :--- | :--- | :--- |
| [`#331`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331) tokenizer chat memo + `replySpans` cache | **-29% to -45% TTFT** on 100K–400K + 500 follow-ups (`1,342 → 736 ms` at 400K) **[LIVE]** | 4-start ABBA; `23/23` at `DRAFTS=1` and `0`. |
| [`#334`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) keep GPU drafts with `top_k` 1..64 | **-9.3% ms/round** (`37.8 → 34.3`), **+8.7%** tok/s at 2 streams **[LIVE]** | Closes `#335`; `28/28` seeded parity, `23/23`. |
| [`#338`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/338) `JsonCopy` proposer | **+38.1%** greedy (`131.5 → 181.6 tok/s`), **+39.0%** sampled; plain code unchanged **[LIVE]** | `20/20` identical replies, `23/23`. |
| [`#339`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/339) multi-tile `lin2` (`cba10ee`, image `cb58e1ed195e`) | **-10.5% ms/round**, **+16.6%** tok/s on 4-stream copy; prose flat **[LIVE]** | `DRAFTS=1`: **39/39** cases identical. `DRAFTS=0`: all **23/23** non-stream cases identical, but see the open item below. |
| [`#341`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341) resilience and fixes | Full-disk floor, PTX MCM race, `prompt_memo` under `VISION=1`, `runFinals` billing | Host tests and `nvcc` only; live Spark smoke still outstanding. |
| [`#342`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/342) `session_cache_check`, `SESSION_DISK_KEEP=2` | Prunes orphan session folders (script-only) | `234/234` `scripts/test_scripts.py`. Not in the local branch (`scripts/nodes.sh` has no such function). |
| **`GRAPHS_MAX=96 PROGRAMS_MAX=256`** | Peaked at `42` row graphs, **no captures at cap**, versus **69–117** captures logged at a full cache under `24/64`; `7.6 / 7.8 GiB` free after `needle.py` (194,871 tokens, correct) **[LIVE]** | An eviction fix, **not** a measured speedup: `ga1`, `gb1`, `gb2` are flat (§1.5). `ga2` was still running. |

> **Eviction counting.** The engine logs contain no `evicted` line. The "69–117" figures count `row graphs: captured, 48 held` lines (a capture into a full cache) in `engine-{ga1,p1-ovl-rtc,p1-ovl}.log` (`69`, `107`, `117`). `p1-g96` has none; `gb1` has one such line at its 96 cap setting while passing through 48.

> **Open exactness item (`#339`, `DRAFTS=0`).** `exact-cmp-lin2v2-d0.log` reports `DIFFERENT`: `conc_5..8` and `solo_5..8` differ from reference `exact-d0s.json` (31/39 identical). The reference itself fails four `solo_i == conc_i` checks (`solo_1,2,5,6`), and both `DRAFTS=1` runs share such intra-run failures. This does not explain `conc_7/8`. Before claiming full `DRAFTS=0` parity, record a fresh stock reference with the same stream count on the same day and compare again.

### 1.4 Do-not-retry graveyard and confirmed anti-patterns

| Item | Evidence | Why |
| :--- | :--- | :--- |
| Local `0137` FP32 rewrites (`fwht128`, `x3ld_epi`, `x3seg`, `DENSE_PDL`) | `0.0 ms`; `10/23` greedy drift **[LIVE]** | FFMA re-pairing. Only the integer-only subset remains (WP-19B). |
| `0141`, `0143`, `0159`, `0160` RoCE micro-tweaks | `0.0 ms` end to end **[LIVE]** | Sub-1-MiB fabric is not the bottleneck; `0160` doubled doorbells. |
| `0144` naive `verify_multi` routing | `-3%` to `-6%` on C4/C6 prose **[LIVE]** | Pushed sampled and 6-stream windows over the `R=12→13` price step. |
| `0147` decode PDL chains | `0.0 ms`; hurt `multi.4/6` **[LIVE]** | No overlap to gain on bandwidth-bound decode. |
| `0149` `DSPARK_INT4_HEAD=1` | `177.5 MiB/rank` for `~0.15 ms` **[LIVE]** | Target verify still needs the 6-bit head; global `active_flag`. |
| `0158` Engram CPU helpers + `SQPOLL` | `0.0%` prefill; `+29%` decode time under `SQPOLL` **[LIVE]** | Work was already hidden behind the GPU. |
| `PF_MOE_FP8=1` as default | `9/23` drift **[LIVE]** | Intrinsic E4M3 3-bit mantissa on weights and activations. |
| `PF_ROUTER_TC=1` as default | Cold 100K `2,859 → 2,990 tok/s` (**+4.58%**) but **not bit-exact**: `28/39` cases differ at `DRAFTS=1`, `26/39` at `DRAFTS=0` **[LIVE]** | Tensor Core K-reduction order. Superseded by the bit-exact route in WP-23. Earlier notes say "28/39 at both"; the `DRAFTS=0` log shows 26. |
| `PF_OVERLAP=2 PF_OVERLAP_SITE=1` alone | **39/39** identical at `DRAFTS=1`; cold 100K only `2,859 → 2,878` (**+0.66%**) **[LIVE]** | Noise-floor gain. `DRAFTS=0` was not run for this arm. It did not produce `set1`'s `+11.5%`. |
| `PF_WS_SHARE=1` at `PF_4K=0` | Dead code (`F/forward_prefill.zig:179-181`) **[SOURCE]** | Gate needs `k4 and !pf_tbo`. |
| `scripts/config.sh:530-532` silent defaults (local branch) | Forces `SESSION_ASYNC=1`, `DSPARK_INT4_HEAD=1`, `L2PF_EXPERTS=64` when unset **[SOURCE]** | Contaminates any "stock" baseline launched from this tree. |
| `R=18` bucket; global `LIN2_CLUSTER=1` | `72.06` vs `59.77 ms`; `+1.83 ms` at `R=16` **[LIVE]** | Occupancy. Narrow DSMEM multicast is a different idea (WP-16). |
| **WP-03** bucket 14 | **+0.000%** in a `$0` CPU replay **[CPU]** | Allocator choices did not change. **No-go.** |
| **WP-13B** peer-rank Engram borrowing | Disjoint shards (`F/engram_tables.zig:22-38`) **[SOURCE]** | **Impossible:** a peer never holds the missing row. |
| **WP-19C** `evict_first` on routed weights | Already upstream (`K/x3ld.cu:24`, `K/linear.cu:86`) **[SOURCE]** | Nothing to do. |

### 1.5 Overnight live screening ledger

All arms use the `#316` recipe on base image `30d4ab4b63af` (except `lin2v2`), `PARALLEL=4`, scratch sessions with `SESSION_DISK_GIB=40`. Times are UTC, 2026-12-26. Memory is head/worker `MemAvailable`.

| Arm | Flags beyond recipe | Cold 100K tok/s | W1/1 ms/rd | W1/2 ms/rd | Exact vs reference | Memory GiB |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `p1-base` | `DRAFTS=1` | 2,859 | 37.31 | 47.46 | reference arm | 7.3 / 8.0 |
| `p1-ovl` | `PF_OVERLAP=2 PF_OVERLAP_SITE=1` | 2,878 | 37.36 | 48.16 | `D=1`: 39/39 cases | 7.0 / 7.0 |
| `p1-ovl-rtc` | above + `PF_ROUTER_TC=1` | 2,990 | 37.90 | 48.66 | `D=1`: 11/39 | 7.0 / 7.2 |
| `p1-ovl-rtc-d0` | same, `DRAFTS=0` | — | — | — | `D=0`: 13/39 | 11.3 / 9.5 |
| `p1-g96` | `GRAPHS_MAX=96 PROGRAMS_MAX=256` | 2,860 | 37.52 | 48.40 | not run; needle correct (prefill 74.9 s) | 7.6 / 7.8 |
| `lin2v2` | image `cb58e1ed195e`, `DRAFTS=1` | — | — | — | `D=1`: 39/39 cases | — |
| `lin2v2-d0` | image `cb58e1ed195e`, `DRAFTS=0` | — | — | — | `D=0`: 31/39 (see §1.3) | 9.4 / 9.9 |
| `ga1` | `24 / 64`, W1+W2 | 2,859 | 37.53 | 48.25 | — | 7.4 / 7.5 |
| `gb1` | `96 / 256`, W1+W2 | 2,856 | 37.42 | 48.55 | — | 7.1 / 6.8 |
| `gb2` | `96 / 256`, W1+W2 | 2,854 | 37.81 | 48.54 | — | 7.2 / 6.6 |
| `ga2` | `24 / 64`, W1+W2 | 2,850 | 37.37 | 47.87 | — | 7.4 / 7.5 |
| `p2-dstopp` | `TF_DSV41_DS_EXPERT_TOPP=0.85` | 2,860 | 38.02 | 47.59 | lossless target | 7.6 / 7.2 |
| `re0` vs `re1` ([`#343`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/343)) | `TF_DSV41_ROUTER_EXACT=0 → 1` (`d9440511e523`, 4-start ABBA) | **2,858 → 2,916 (+2.0%)** | 37.64 → 37.64 (-0.0%) | 47.89 → 48.07 (+0.4%) | **23/23 det (`D=1` & `D=0`) — 0 ULP** | 7.2 / 7.0 (`D=1`), 11.1 / 10.7 (`D=0`) |
| `sa0` vs `sa1` ([`#344`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/344)) | `TF_DSV41_SESSION_ASYNC=0 → 1` (`cde7b0707c66`, 4-start ABBA `W8`) | 2,606 → 2,609 (200K) | `W8/other`: **724.3 → 715.9 ms (-1.2%)** | eviction max: **815 → 741 ms (-9.1%)** | **23/23 det (`D=1`)** (`D=0` queued in Step 3) | 6.8–7.3 / 7.4–8.1 |

#### Exact Decomposition of PR `#343` (`+2.03%`) vs `PF_ROUTER_TC=1` (`+4.58%`) **[LIVE + SOURCE]**
Why did `p1-ovl-rtc` (`2,990 tok/s`, `-1.532 s` on 100K) beat `p1-base` (`2,859 tok/s`) by `+4.58%`, while bit-exact PR `#343` (`2,916 tok/s`, `-0.696 s`) recovered `+2.03%` (leaving a `2.55%` / `0.836 s` gap)?
1. **1.1 (`+0.66%` / `0.231 s`) was `PF_OVERLAP=2`, not the router:** `p1-ovl-rtc` stacked `PF_ROUTER_TC=1` atop `p1-ovl` (`2,878 tok/s`). Pure `PF_ROUTER_TC=1` saved **`1.302 s` (`+3.89%`)**, so the true router gap is **`0.606 s` (`1.86%`)** (`~0.83 s` in `#343` vs `~0.22 s` in cuBLASLt Tensor Core).
2. **1.2 (`~0.40–0.44 s` / `~1.2–1.3%`) is an irreducible Blackwell FP32 SIMT physics floor:** On GB10's 48 SMs, 40 MoE layers × `[100000, 5120] × [384, 5120]^T` = `15.729 TFLOPs` → `~0.58–0.61 s` pure FP32 FMA floor (`~25–27 TFLOP/s` SIMT) vs `~0.11 s` on BF16 Tensor Cores (`~150–250 TFLOP/s`). Because `HMMA.16816.F32.BF16` accumulates 8–16 K-products internally before rounding, **no Tensor Core kernel can match** `gemv_kernel`'s 160 strided `__fmaf_rn` roundings (`0` ULP).
3. **1.3 (`~0.17–0.20 s` / `~0.5–0.6%`) is micro-architectural overhead inside `#343`:** (a) 32 INT32 shift/mask ops per 128 `FFMA`s on unified FP32/INT32 pipes (`~0.15 s`); (b) `65,536 B` SMEM (> half of `101,376 B`) pins residency to 1 CTA/SM (`25%` occupancy) across 20 synchronous `__syncthreads()` barriers without `cp.async`; and (c) separate `tf_dsv41_router_select_logits` round-trips `12.28 GB` of FP32 `a.lg` through DRAM (`~35–45 ms`). At most **`~0.08–0.12 s` (`~+0.3%`)** is bit-exactly recoverable — **ruled out as low-ROI** compared to `WP-01`, `WP-23D`, and `WP-02`.

#### Explicit Rule-Outs ("Do Not Waste Time On Next" — 2026-12-26)
1. **Re-testing `PF_OVERLAP=2`, `PF_WS_SHARE=1`, or `GRAPHS_MAX=96` for speed:** Closed by live 2026-12-26 receipts (`PF_WS_SHARE=1` dead at `PF_4K=0`; `PF_OVERLAP=2` `+0.66%` noise; `GRAPHS_MAX=96` `0/15` ABBA metrics better and `-0.3..-0.9 GiB` RAM).
2. **`WP-03` (`R=14` verify bucket) & `TF_DSV41_DS_EXPERT_TOPP` sweeps:** `$0` CPU replay (`+0.000%` under `DS_COMPACT=1`) and live `DS_EXPERT_TOPP=0.85` regressed `W1/1` (`38.02 vs 37.31 ms/rd`).
3. **Config-only `PREFILL_DECODE_ROWS=768 / 1024` tuning:** Live ABBA proved `1024` spikes writer max pause `+72.2%` (`535 ms`) and cuts `W7` writer tok/s `-39.5%`, while `768 + PREFILL_SHARE=0.35` ballooned `W2/1` TTFT to `25.57 s`. Leave `512` default unless paired with Green Contexts (`WP-15`).
4. **`WP-13` Engram NVLink-C2C / helper threads (`0158`):** `0158` measured `0.0%` on 96K prefill and `+29%` decode regression with `SQPOLL`; do not touch unless `PHASES=1` first proves non-trivial `engram.wait` stalls.
5. **ConnectX-7 rail-splitting (`WP-14`), global `LIN2_CLUSTER=1`, or chasing `#343`'s final `~1.8%` router gap:** Sub-1-MiB RoCE mailbox already fits in TLB/L2 (`0.0 ms` across `0141`/`0143`/`0159`/`0160`), global `LIN2_CLUSTER=1` regressed `R=16` `+1.83 ms`, and `#343`'s remaining gap is `>70%` Blackwell FP32 SIMT physics.

#### True Verification Gaps Added to Every Tier-1/Tier-2 Test Plan
- **Step 0 (`#339` baseline gap):** Boot `#339` (`cb58e1ed195e`) with empty `/cache/calib` to measure fresh post-`#339` `verify_multi` `R=24..64` costs + record a same-day matched `DRAFTS=0` stock reference closing the older `exact-d0s.json` `conc_5..8` note.
- **`WP-01` & `WP-02`:** Require on-device `memcmp == 0` (`SK=1,2`, `M ∈ {33,48,49,64}`), `nvcc --ptxas-options=-v` `0` spills (`MINB=2` on `WP-02`), and **fresh calibration** on the combined `#339 + WP-01 + WP-02` image (`~1.1–1.8 GB/rank/rd` saved) so `Depth` unlocks deeper `K`.
- **`WP-23D` (`PF_MOE_FP16_Y`):** Log `max|y| < 65,504` across `exact.py` before trusting FP16 output; gate on `exact.py` (`D=0`/`D=1`) + `2× 100K` cold read.
- **`WP-04` (`SlotCal`):** Require `$0` Zig host test `run(JC → W1) == run(W1)` (`0` cross-slot leakage) + mixed `1 greedy + 1 sampled` Spark probe.
- **`#344` + `WP-08` + `WP-06`:** Fix `tools/ab_bench.py:244` `nvme_settled(self.a.peer_shell)`, run `#344` `DRAFTS=0` `exact.py`, add an **unsettled restore-under-park contention probe** (don't pre-settle NVMe before `W8/200K+500 evicted`), test `WP-08` `bytes_read <= 42%` in `test-sessions` + `W6/edit` (`400K→150K`), and verify `WP-06` idle `MemAvailable >= 7.0 GiB`.
- **`WP-05` (`CED saveTurn`):** Gate against **uninterrupted 256-tok decode** (`0` ULP vs uninterrupted decode, NOT cold re-prefill).
- **`WP-07B/22` (`uint16_t` `topk_cuda` + `>350K` tiling):** Profile `index_k` DRAM bytes at `200K` + `ms/rd` step at `340K` vs `360K` (`> 40 MB/rd` excess or `>= 5 ms/rd` cliff Go).

Reading the table:

- **Overlap alone** moves cold prefill by 19 tok/s. **Router TC** adds 112 tok/s on top of overlap (`34.75 s → 33.45 s`, ~1.30 s).
- **Graph caps** change neither prefill nor decode on these legs, and the `96/256` legs end with **0.2–0.9 GiB less** free memory than `ga1`. Adopt them to stop eviction only while both ranks stay `>= 5.5 GiB`.
- A case count such as "39/39" means every case line matched. The comparison tool still prints `DIFFERENT (8 problem(s))` for `p1-ovl` and `lin2v2` `D=1`, all eight being `solo == conc` intra-run checks that fail in reference and candidate alike.

---

## 2. Standard Agent Execution & Verification Protocol

### 2.1 Patch namespaces

Local and upstream numbers **collide**. Always cite filename or commit, never a bare number.

| Upstream (PR) | Local origin in `zig/patches-upstream/0136..0160` | Content |
| :--- | :--- | :--- |
| `0146`–`0147` (`#331`) | `0155`–`0156` | Tokenizer memo |
| `0148` (`#334`) | `0136` (`takeDevice` part) | Top-k device drafts |
| `0150` (`#338`) | `0145` + `0146` (`JsonCopy` part) | JSON copy proposer |
| `0151` (`#339`) | `0148` | Multi-tile `lin2` |
| `0152` (`#341`) | `0151` | Full-disk sessions |
| `0153`, `0154` (`#341`) | parts of `0140` | MCM fence, prompt memo |
| `0155` (`#341`) | `0153` + `0157` Part B | Prefill billing |
| **next free: `0156`** | — | See collision warning below |

> **Collision warning.** Two unpublished candidates already use `0156`: `engine/0156-…-bit-exact-tiled-router-gemm.patch` (WP-23) and `engine/0156-…-write-saved-sessions-to-NVMe-in-the-background.patch` (with its `0157`). Renumber whichever publishes second.

### 2.2 Mandatory baseline hygiene

1. **Use the clean `#316` recipe** (`~/pr-v1.6.1/k-base`) for every A/B arm. The local branch and `#316` differ:

   | Setting | Local `integrate/perf-v1.6.1` | `#316` recipe worktree |
   | :--- | :--- | :--- |
   | `SESSION_ASYNC`, `DSPARK_INT4_HEAD`, `L2PF_EXPERTS` | Forced on when unset (`scripts/config.sh:530-532`) | Not forced |
   | `PREFILL_DECODE_ROWS` | `1024` (`:145`) | `512` |
   | `SESSION_REWIND` | Not set by the recipe (engine default off) | **`1`** |
   | `GRAPHS_MAX` | `24` | `24` |

2. Log the effective container env on **both** ranks (`docker inspect`), plus `calibConfigId`.
3. Run `session_cache_check` (`#342`) or prune `<compat>/rank*` by hand before session benchmarks.
4. Graph-cap arithmetic: split graphs double capacity (`F/batch_graph.zig:175`), so `GRAPHS_MAX=24` holds 48 split graphs, 24 `(rows, ctx)` pairs.
5. `tools/ab_bench.py:243-244` calls `nvme_settled()` without `peer_shell`. Fix before any session-eviction (`W8`) measurement.
6. `sessions/jobs.zig` must stay **one worker thread** with restore-before-queued-park priority; `DevicePool.stage()` / `p.io` are unsynchronized (`F/kv/device.zig:186-228`). Pair it with the `findInside` pending-job guard.
7. `exact.py --drafts` only labels the record. `DRAFTS` is a boot flag: restart the cluster.
8. Follow engine `AGENTS.md`: ATC claim check, `--local` claims unless a human approves public check-ins, and the pre-PR check.

### 2.3 Four-stage execution gate

| Stage | What | Proves | Does **not** prove |
| :--- | :--- | :--- | :--- |
| **0. Compile** | Recipe image builds with `-Dsm=121` (`zig/Dockerfile:103-113`); only `arch_specific` units become `sm_121a` (`-arch=sm_121a`). Audit with `--ptxas-options=-v`: 0 spills, SMEM `<= 101,376 B`; `134/134` AOT on both ranks. | It builds and fits | Numerics |
| **1. Host tests** | `zig build test-exl3-cuda-host test-sessions test-dsv41-kv test-kv-pool test-dsv41-env-host test-server-cpu`; `python3 -I scripts/test_scripts.py`; `DRY_RUN=1 ./start.sh` | Layouts, launch plans, host state | **No CUDA execution**: `test-exl3-cuda-host` is host-only (`build/cuda.zig:379`) |
| **2. On-device differential** | Old vs new kernel on identical buffers, `memcmp == 0`, across every shape, `SK`, bucket and padding case | Kernel bit parity | Serving behaviour |
| **3. Single-boot screen** | `exact.py` + the targeted workload, one boot per flag set | Go / no-go | Effect size; anything needing a different image or boot flag |
| **4. Matched ABBA** | 4 starts, `k-base` recipe, `a1 b1 b2 a2`, same workload order in all arms; exactness in **two** boots (`DRAFTS=0` and `1`) | Publishable result | — |

**Stage-0 refusal rule.** Stock `#316` already logs **7 expected** refused `GM_GU3` kernels (`K2 ∈ {3,4,5,6,7,8,10}`). Gate on "no *new* refusals", not "zero refusals".

**Recording.** Cross-reference `docs/research/BENCHMARK_REGISTRY.md`: comparability rules (§1.1), hardware capture on both ranks, and one append-only ledger row per run (§4), including negative results.

### 2.4 Known errata in the appendices

The appendices are appended verbatim. Where they differ from this body:

| Appendix item | Correct statement |
| :--- | :--- |
| C.1: session restore uses "io_uring / AIO / thread pread" | Pool restores use four `Lanes` `preadAll` threads (`src/sessions/disk.zig:380`); `disk_uring` serves `readIds` (`:60`). |
| C.3: `PREFILL_DECODE_ROWS` recipe `512` | True for `#316`; the local branch is `1024`. |
| C.3: `SESSION_REWIND` "Unset (`0`)" | True locally; the `#316` recipe sets `1`. |
| C.3: split-graph doubling at `forward_graph.zig:176` | `F/batch_graph.zig:175`. |
| D.4: URL port `8888` | The overnight Spark campaign used `http://127.0.0.1:8000`. Use the live port. |

---

## 3. Tiered Work Packets

Each packet gives status, mechanism, sites, contracts (including every review correction) and a go/no-go gate. Expected gains are **[HYPOTHESIS]** unless labelled.

### Prerequisites (`PRE-*`)

| ID | Task | State | Gate |
| :--- | :--- | :--- | :--- |
| `PRE-0` | Make `scripts/config.sh:530-532` opt-in (unset by default) | Open | `DRY_RUN=1 ./start.sh` shows none of the three |
| `PRE-1A` | `session_cache_check` | PR `#342` open | Merge or cherry-pick; `234/234` |
| `PRE-1B` | Close `#341` live smoke (`exact.py`, `needle.py`, `W10` with `PREFILL_OWE_ALONE=0`, `VISION=1` memo hits) and the `#339` `DRAFTS=0` item | Open. `kv/sched.zig:176` still defaults `owe_alone=true` | Matched reference |
| `PRE-1C` | Restore-priority queue in `sessions/jobs.zig` + `#316` `findInside` guard (`e.extra.job != null`) | Candidate patches in `patches-sessasync/`; build queued | 100+ randomized interleavings, then 200K/400K `W8` ABBA |
| `PRE-2` | Graph caps `96/256` | Screened **[LIVE]**, ABBA running | No throughput regression; `>= 5.5 GiB` |
| `PRE-3` | Prefill scheduler: `512` / `1024` / `768` + `BATCH_SHORT=256` + `PREFILL_SHARE=0.35` ± `PREFILL_CARRY_S` | Open (WP-23 §C) | Writer pause `<= 0.40 s` |

---

### Tier 1

### WP-01 — `linear2_kernel` multi-tile for `lm_head`, `M=33..64`

- **Status:** Open. **[SOURCE]** gap: `#339` upgraded `lanes2_kernel`, but `Ops.linear` (the `head` path) still gates on two tiles (`L/src/cuda/exl3_block_dense.zig:358-361`).
- **Payoff ceiling:** `head` is `248,217,600 B` per pass per rank; `248–496 MB` of re-reads at `M=48..64`.
- **Sites:** `L/kernels/cuda/exl3_block/lin2.cu` (`linear2_kernel`, ~`:193-345`), `L/src/cuda/exl3_block_dense.zig:312-361`.
- **Contracts:**
  - Counter index is `pass_idx = (base_m >> 4) + pass`, giving **`4 * (N/128)`** counters for `M=64` (as `lanes2_kernel`, `lin2.cu:113,157`). `base_m >> 5` with `2 * (N/128)` races when `SK > 1`.
  - `Z` is `[SK, M, N]` with the **full-M stride**. Use the absolute row (`base_m + 16*pass`); never offset the `Z` pointer per pass.
  - `redSmem` uses **`RH = 8`** (`wk * min(m, 8) * 128 * 4`, `<= 32 KiB`), not 32 rows.
  - Inactive second tile (`u`) needs **valid input pointers** before unconditional loads; suppressing writes is not enough.
  - Production `head` always has **`SK == 1`** and passes no `Z` (`F/block.zig:589-599`), so the split-K path needs its own device test.
- **Gate:** Device `memcmp` for `M ∈ {33,40,48,49,64}` and `SK > 1`; `exact.py` both draft modes; C4/C6 copy + burst verify ABBA, target `>= +3%`.

### WP-02 — `x3ld_epi` two-row-tile (`MT=2`) pass for shared and hot routed experts

- **Status:** Open **[HYPOTHESIS]**. Highest byte ceiling on the list.
- **Bytes (corrected):** shared experts are **`K2=10` (`L0..3`) and `K2=12` (`L4..39`)**, not ~6. Summing `F/fixtures/dense-k2.txt` gives **`522.0 MB` per rank per pass**. Ceiling: ~522 MB saved at `M=17..48`, ~1,044 MB at `M=49..64`, assuming no L2 reuse between row tiles (measure it). Recompute from runtime metadata (`F/partition.zig:14-30`).
- **Geometry:** `hidden=5120`, `shared_experts=1`, `expert_width=2304` at `F/config.zig:57,68,70`; TP2 shard `I=1152` (`F/block_moe.zig:186`). The op is `tf_dsv41_x3ld_epi_v1.gateup` (`F/block_moe.zig:293-309`), not `.gate_up`.
- **Contracts:**
  - `cnt` counts **unique experts, not members**; `MT` is the total number of 16-row tiles.
  - Read members as **`members[u*maxm + offset]`**, keep the **negative sentinel**, and expand **`last_sh`** along with `rows_sh`.
  - Remove the early return of non-last CTAs where another tile remains.
  - Gate/up tickets count `mats × SK`; down tickets count **live slots** (`K/x3ld_epi.cu:125-158,225-239,272-301`). The ticket index, `arrivals = gridDim.y / MT` and the host ticket size (`L/src/families/deepseek_v41/block_moe.zig:295-296`) change together.
  - `MODE == 0` (`gateup`) still uses plain **`__threadfence()`** + `atomicAdd` (`x3ld_epi.cu:226-237`); only `MODE == 1` has acquire/release. Fix it in the same patch.
  - `ld_tiles` (`K/x3ld.cu:88-99`) **aliases `red`** (32 KiB for `W=4`) as weight staging. Two tiles must not overlap a live reduction.
  - `__launch_bounds__(128, 3)` allows ~168 registers; `acc[2][8][2][4]` alone is 128. Instantiate a separate **`MINB=2`** variant, check registers and spills, and measure the occupancy loss.
- **Gate:** 0 spills; device parity; DRAM-bytes counter drops; then shared-only first, routed second.

### WP-03 — `rowtab` bucket 14 for the `R=12→13` price step — **[FALSIFIED BY `$0` CPU REPLAY — NO-GO (+0.000%)]**

Do not implement. Kept so nobody re-derives it.

- **Replay:** `/tmp/dsv41-up/replay_r12_cliff.py` re-implements `verifyMsFor`, `allocateWindows` and the 16-round rate ring for 4 sampled streams. Stock, linearly interpolated and physical-bucket-14 tables give **identical depth choices** (**+0.000%**).
- **Why:** with `DS_COMPACT=1`, sampled width 3 at `S>=3` compacts to 2, so **`R_max=12`**. Even with `DS_COMPACT=0` or depth uncapped, the allocator stays at or below the same buckets on the modelled survival curves.
- **The step itself (`S=3`):** `61.462 → 72.586 ms` (`docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json:169-170`) and `62.177 → 72.197 ms` (`calib-0134-v2.json:169-170`). Stock calibration shows `65.410 → 76.508` (`calib-stock-38b747bc5bd654fd.json`).
- **Do not repeat the invalid probe:** `GRAPHS=0` still pads with `bucketRows` (`F/batch.zig:220`), so `R=13/14` execute at 16 rows. `DRAFTS=0` cannot produce four speculative windows either. A real hardware measurement needs an exact-row driver or a throwaway bucket with direct `V[4,13..16]` calibration.
- **If revisited:** back-fill is conditional and clamped (`F/calib_gpu.zig:466-475`); with 12/14/16 the honest curve is about `62.77, 68.76, 68.91, 74.90, 75.05`, not a straight line. `rowtab.zig:5` buckets already feed `calibConfigId` (`F/serve_engine.zig:242-246`), so any bucket change forces recalibration. `costs.zig:93-106` does not serialize `verify_multi`.
- **Replay curves (`verify_multi[3]`, ms, from the script's output):**

  | Table | R=12 | R=13 | R=14 | R=15 | R=16 |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | Stock | 62.766 | 74.599 | 74.749 | 74.899 | 75.049 |
  | Linear (optimistic bound) | 62.766 | 65.837 | 68.907 | 71.978 | 75.049 |
  | Physical bucket 14 | 62.766 | 68.757 | 68.907 | 74.899 | 75.049 |

- **Scope of the falsification:** C=4 sampled, modelled curves. Greedy or `S<3` regimes that reach `R>12` were not the target.

### WP-04 — Isolate global drafter state

- **Status:** Open **[SOURCE]**. A correctness-of-policy defect: earlier traffic (JSON/copy at ~0.97 acceptance) changes depth and replies for later prose.
- **All state that must be scoped** (per `Depth` instance today, surviving `Depth.reset(slot)`):

  | State | Site |
  | :--- | :--- |
  | `d.cal`, `d.sampled_cal` (split is optional in the engine, enabled by the recipe) | `F/draft/depth.zig:139-173`, `scripts/config.sh:217,493` |
  | `d.agg` rolling aggregate | `depth.zig:144` |
  | `SibCal` | `F/draft/calib.zig:106` |
  | Adaptive bypass state | `depth.zig:149-155` |
  | Batch-wide sampled OR in width selection (`chooseDraftWidth`) | `depth.zig:364-394` |
  | Batch-wide sampled OR in joint allocation | `depth.zig:649-677` |

- **Contracts:** `close()` (`depth.zig:450-473`) only records round economics; fixing it alone is insufficient. `Calibration` owns heap slices (`calib.zig:35-47`), so a per-slot container needs explicit `init` / `reset` / `deinit` (blueprint: Appendix C.2). Instrument proposer provenance (`depth.zig:746-781`) before attributing contamination to copy. A shared prior cannot give full history independence.
- **Gate:** host test where workload A then B equals B alone (depth choices identical); then `JC → GM` vs `GM` order test on Sparks.

### WP-23 — Bit-exact tiled router GEMM + trade-off knob fixability

*(Numbered last, ranked Tier 1.)*

#### A. `tf_dsv41_router_gemm_exact`

- **Status:** Candidate patch written (`engine/0156-…patch`, 160 kernel lines). The authoring session reports a compile at **128 registers, 0 spills, 65,536 B dynamic SMEM**; that `ptxas` log was not found on disk. **No on-device parity or timing run exists.**
- **Root cause of `PF_ROUTER_TC=1` drift [SOURCE]:** it already uses `CUBLAS_COMPUTE_32F` (`src/cuda/cublaslt.zig:24,259`), not TF32, on native BF16 `X` and `W`, with the same selection code. The difference is K-reduction order: Tensor Core multi-term MMA versus `gemv_kernel<16,8,2>`'s strided per-lane `__fmaf_rn` chain plus a 5-stage XOR butterfly (`router_gemv.cu:354-382`). A few ULPs flip borderline top-6 experts. No Tensor Core kernel can match it.
- **Why the baseline is slow:** grid `(24,128,1)` = 3,072 CTAs per 2,048-row chunk; `W` is streamed with `ldg_stream` (`L2::evict_first`, `router_gemv.cu:319`), a decode hint that evicts the `3.75 MiB` router matrix during prefill. Modelled traffic for `W` plus reloaded `X` is ~1.97 TB over L2/DRAM per 100K prefill **[HYPOTHESIS]**.
- **Design:** `BM=32, BN=32, BK=256`; 512 threads (16 warps, 4×4); `8×8` accumulators per lane; grid `(E/32, R/32)` = `(12,64)` = **768 CTAs**; `xsh` + `wsh` double buffers = **65,536 B**; `W` loaded `L2::evict_last`. Same `j=0..19`, `i=0..7` order and butterfly, then the existing `tf_dsv41_router_select_logits`.
- **Gating in the patch:** `!pf_router_tc && router_exact && R >= 64 && group == 0 && xs >= D`; **`TF_DSV41_ROUTER_EXACT` defaults to `1`**. Consider shipping default-off until Stage 2 passes. The `R >= 64` gate also catches 64-row wide decode windows; test them.
- **Expected:** ~0.67–0.84 s of the ~1.30 s recovered on 100K (`~2,935–2,955 tok/s`) **[HYPOTHESIS]**; FP32 SIMT cannot reach Tensor Core speed.
- **Falsifier first:** replace `ldg_stream` with `__ldg` at `router_gemv.cu:319` to separate eviction cost from arithmetic cost.
- **Gate:** device `memcmp == 0` against `gemv_kernel` (ragged `R`, `E=384`); `exact.py` 39/39 case agreement against a same-day stock reference at `DRAFTS=0` and `1`; cold 100K `>= +2%`.

#### B. `DS_EXPERT_TOPP=0.85..0.90` (`MODE=1`)

Env-only, prunes DSpark draft experts only (`F/block_moe.zig:218-231`), so the target distribution is untouched; only acceptance can drop. Expected `-0.3..-0.6 ms/round`. A `p2-dstopp` screen at `0.85` is queued in the overnight script; no result yet. Gate: net tok/s `>= +1%` on W1 **and** C4.

#### C. Scheduler `768 / 256 / 0.35`

`PREFILL_DECODE_ROWS=768`, `TF_DSV41_BATCH_SHORT=256`, `PREFILL_SHARE=0.35`, optionally `PREFILL_CARRY_S=0.5` (local `0157` Part A on `#341`). At `1024`, a 1,500-token turn splits `1024+476`, the tail skips fairness (`BATCH_SHORT=512`, `kv/sched.zig:532`) and debt is zeroed, so writer share fell to 18% **[LIVE]**. Target: ~-10% W2 TTFT, pause `<= 0.40 s`, writer share `>= 60%`. Host simulation in `kv/sched_test.zig` first.

#### D. Decoupled `PF_MOE_BF16_Y` / `FP16_Y`

Today hard-coupled to lossy FP8 (`F/serve_knobs_apply.zig:87-93`, `F/kernels_replay_experts.zig:407`). Add an output-type template to `K/x3gm3.cu`, move `combine_add_{bf16,f16}` into `K/exl3_experts.cu`, drop the FP8 requirement. Saves ~10.07 GB of DRAM traffic per 2K segment; `+3–5%` cold prefill ceiling. Narrowing `y` changes rounding, so it may drift; try FP16 (10 mantissa bits) first, after confirming `max|y| < 65504`. Gate: `>= +2.5%` and exact, else opt-in only.

#### E. `L2PF_O_NO_IX` one-line fix

`F/block_prefetch.zig:187` skips `prefetchO` even when `SHORT_IDX_SKIP` means no indexer runs:

```zig
if (e.o.l2pf_o_no_ix and (e.cfg.mode(L) == .full or e.cfg.mode(L) == .reindex) and !(skipIxEnabled() and skipIndexFor(e, L))) return;
```

Gate: no W1/1 change at short context; `>= 0.3 ms/round` at 100K.

#### F. Not fixable — stop

`PF_MOE_FP8=1`, `ENGRAM_WKV_FP8=1` (both intrinsic E4M3; `WKV` usable only as an evaluated opt-in for `-157.2 MiB/rank`), `0137` FP32 rewrites, `0149`, `L2PF_EXPERTS=64`.

---

### Tier 2

### WP-05 — Turn-end CED save (`saveTurn`) under `PREFILL_MODE=replay`

- **Status:** Open **[HYPOTHESIS]**. Goal: stop re-prefilling assistant output on the next turn.
- **Boundary (corrected):** `decoderStart = 20`. The encoder stops **inside `L20`**, after `L20.hc_attn` and the KV compressor (`encoderEnd(20)`, `F/block_prefill.zig:338-347`), not at `L19`.
- **State:** **five stash roles** `s.ced.{x,out,pre,post,comb}` = **`6.262 MiB/slot`**, **`51,304 B`** per serialized row, **127** saved rows in a **128**-row ring. Backbone is `L0..39`; MTP is **`L40..42`**.
- **Contracts:**
  - A reply shorter than 127 tokens leaves the next tail reaching into the prompt: both prompt-tail verify and decode `Batch.keep` must extend the stash.
  - The guard to change is exactly `!(own_prefill && prompt_tail == .verify)` (`F/target.zig:852-860`), not "is replay".
  - `keep` commits the anchor **plus** accepted drafts (`F/batch.zig:352-358`). Handle tree paths, the pending anchor, page alignment, and clients that re-send a different token prefix.
  - Replay owns one stash, saves encoder-side rings and regenerates decoder and drafter state (`F/sessions_gpu.zig:155-190`).
- **Gate:** compare against **uninterrupted decode** first (bit-equal). Report drift against cold re-prefill separately; decode and prefill use different kernels and may never match (`F/ced.zig:14-17` keeps their tags apart).

### WP-06 — Zero-bounce, event-tracked session staging

- **Status:** Open. **Saves ~8 MiB, not 128 MiB.**
- **Facts:** `p.staging` is one grow-to-largest buffer (~8 MiB per rank; `F/kv/device.zig:186-227`). The `16 × 8 MiB` pool is `d.staging`, which **stays**; it is lazily allocated (`src/sessions/lanes.zig:52`) and unmapped when idle (`lanes.zig:70-76`).
- **Trap:** registering all of `d.staging` at `Disk.init` makes ~128 MiB permanently resident. Register lazily while active (or shrink to `4 × 8 MiB`).
- **Design:** non-blocking **pending-event retirement queue**; wait only when reusing a busy buffer. Waiting before every return destroys overlap. Drain on corruption, cancellation and teardown (blueprint: Appendix C.2).
- **Other stalls:** `drain()` chunks at 512 pages (`disk.zig:418-428`), causing 88+ `p.io.synchronize()` calls on long restores.
- **Gate:** restore latency at 200K/400K improves `>= 25%`; idle `MemAvailable` does not fall (do **not** require `+128 MiB`); fault-injection tests pass.

### WP-07 — Sparse indexer: cooperative ranks, bigger native top-k, shared scoring

- **Layer map (`F/config.zig:76`):** dense scoring at `L2, L8, L14` (ratio 2) and `L20`; **reindex** at `L24, 28, 32, 36`, capped at **`<= 16,384`** candidates.
- **Traffic (corrected):** at 200K, `L20` keys are 26.4 MB, `L2/8/14` 13.2 MB each, reindex 2.16 MB each: **74.6 MB** unique, not 208 MB. The grid puts rows on x (`F/block_index.zig:118`), so CTAs may already share keys through L2; **measure DRAM bytes** first.
- **7A — split key ranges across ranks** (`index_k` is replicated). `L20` also emits candidate blocks, so an exchange is `(512 + 2048) × 8 B = ` **`20 KiB/row`** = **`1.25 MiB` at `R=64`** (over the mailbox cap). `topk_cuda.cu:98` forces block `(nvis-1)/8` to `+INF`; rank 0 must not apply that to its half. **Preserve scan-order output and counts**, not just the sorted set; test ties, twins and padding.
- **7B — `uint16_t` radix filter.** `topkPlan` forces an odd entry count, so use **`MAXEPT=91`** → **`372,736` keys** in **`96,416 B`** (90 admits only 89 = 364,544).
- **7C — multi-row `_scores_rM`.** Rows may belong to different slots; group by **physical page identity**.
- **Gate:** bit-identical selections (order and counts) on fixtures; `ms/round` at 100K and 300K.

### WP-08 — Prefix-limited restore for edited long sessions

- **Premise (corrected):** an oversized NVMe entry is **rejected** by `src/sessions/store.zig:201`, not restored and cut. The cost is re-prefill from a shorter entry or from zero.
- **Existing machinery:** `SESSION_REWIND` is **default off in the engine** (`src/platform/environment_dsv41_rules.zig:103`; `F/sessions_gpu.zig:45,498-511`) although the `#316` recipe sets `1`. Rewind replays **`2,672` rows** without `SESSION_MARKS` and discards blobs (`want_blobs=false`). Per-chunk digests already exist (`src/sessions/disk.zig:282,380`).
- **Work:** allow oversized entries when rewind is on; read only page extents below the split; verify their digests; replay.
- **Edge cases:** corrupt chunk, image spans (excluded today), delta-file chains, rank verdict disagreement, `400K → 100K` edit.
- **Gate:** same replies as a full restore-and-rewind; bytes read proportional to the retained prefix.

### WP-09 — `JsonCopy` beyond the 64K tail

- Keep the 65,536-token index budget; add compact block fingerprints so escape evidence can pull up to two earlier windows on 128K–400K prompts.
- Sites: `eng-jsoncopy` `src/core/lanes/json_copy.zig:98-104,137-185`, `F/draft/lookup.zig`.
- Contracts: fingerprint the **same escaped, tokenized representation**; never match across window boundaries; **invalidate the cursor on window swap**. The `tail.len == 0` hazard is already fixed (`7da0cf0`).
- Gate: acceptance rises on long copy; zero change on plain code; identical target replies.

### WP-10 — Graph cache keyed for long context

- **Topology:** **40 backbone + 3 MTP layers** (not "61").
- **Problem:** context buckets, including the **512** and **1,024** sub-buckets for `SHORT_IDX_SKIP` (`F/graphs.zig:89-96`), multiply captures.
- **Constraint:** all **8** index layers depend on `ctx`, which cuts the backbone into 9 sub-graphs, above the **6** limit. For `ctx > 1024`, patch node parameters with **`cuGraphExecKernelNodeSetParams`** instead of splitting.
- **Admission:** probationary **SLRU**, weighting rebuild cost per byte. Indexing interleaves attention, so ship SLRU first and keep it separable.
- **Gate:** capture count and pause time down at 100K→400K; no decode regression; memory gate.

### WP-11 — Cold prefill and admission knobs

- **A. `GM_GU2`** runs only for segments of **`>= 4096`** rows (`F/gm2pf.zig:21-26`). A default 2,048-row screen is a no-op; it needs `PF_4K=1` (memory-gated).
- **B. Engram LRU admission:** `bulk_limit = min(cap/4, 16384)` unique misses (`F/engram_rows_linux.zig:248`). TP2 has 12 columns per rank, so 2,048 rows issue up to **24,576** lookups, while 512/1,024-row pieces (6,144/12,288) can flush hot decode rows. A flat `256` also stops caching wide decode (`M=32..64` issues 384–768). Pass an explicit **`is_prefill`** flag, or cap at **768**.
- **C. `D3` / `S6`:** context-aware verify pricing (add context length to `draft/costs.zig`) and replay of context-class admission.
- **Gate:** W2 writer `ms/round` and Engram hit rate, one knob at a time.

---

### Tier 3 and composites

### WP-12 — Pre-launch the next draft pass

- Taps cover **`L37..39`** (`F/config.zig:99`, `F/block_moe.zig:51-57`) and finish before `L39`'s MoE and `lm_head`.
- **Logical limit:** a rejected draft is replaced by a token that is by construction not the drafted one, and after full acceptance there is no `K+1`-th drafted token. Conditioning on the draft alone therefore wastes rejected rounds and lacks an anchor on accepted ones.
- **Viable forms:** (a) pre-launch only **KV ingest** unconditionally (`F/dspark_emit.zig:114-129`); or (b) draft **`K+1`** while verifying `K` to supply the anchor.
- Shadow execution must isolate scratch and the accepted path.
- Gate: replay the draft traces first; then `>= +3%` W1 with exact replies.

### WP-13 — Engram path: C2C gather, packed unpack, merging, tail suppression

- **13A** Register the LRU arena or packed-extent ring and gather on the GPU over NVLink-C2C (`F/engram_rows_linux.zig`, `F/forward_engram.zig:20-53`), with packed-extent unpack.
- **13B — deleted: impossible.** Ranks hold disjoint row ranges.
- **13C** Dynamic extent merging by urgency and queue depth (`F/engram_io.zig:646-670`).
- **13D** Suppress optional draft-tail warms when outstanding read time exceeds recent accepted depth (`F/engram_gate.zig:395-465`).
- Gate: `PHASES=1` `engram.wait` per rank must be material **before** building anything.

### WP-14 — ConnectX-7 rail split

Pin NCCL (> 1 MiB) to one HCA and the RoCE mailbox to the other (`scripts/config.sh:549,666-667`). First **measure simultaneous rail traffic** and contention; without it there is nothing to separate. Gate: decode p95 round time during overlapped prefill.

### WP-15 — CUDA Green Contexts (prefill / decode partition)

Unequal splits (e.g. 16/32 SMs) need **`cuDevSmResourceSplit`**; `cuDevSmResourceSplitByCount` makes **equal** groups ([NVIDIA driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html)). PyTorch's wrapper needs driver 13.1+ (irrelevant to the Zig path, but a version signal). Partitioning is not scheduling: independent streams and submission are also required. Probe 16/32 support first. Gate: writer pause down without aggregate loss.

### WP-16 — `sm_121` distributed shared memory in `x3ld_epi`

When an expert has `MT >= 2`, one CTA loads the K-tile and multicasts to its cluster sibling (`map_shared_rank`, `L/kernels/cuda/exl3_block/lin2.cu:469,471`). Participation must be **uniform and valid across the cluster** even when an expert slot is inactive. Related: cluster-shared MLA/SWA tiles across adjacent verify rows. Gate: beats WP-02 alone; no `LIN2_CLUSTER`-style `R=16` regression.

### WP-17 — Grammar as drafter + lean `0146`

- Emit automaton-forced JSON/tool tokens as drafts for target verification (`F/draft/twin.zig:134-186`).
- Lean GPU mask: keep the glue and `grammar_gpu` parts of `0146`, delete the duplicate `host_rows`/`host_bits` staging (`copy_source.enqueue` already stages). The candidate already avoids a stream sync (`eng-grammar` `F/grammar_gpu.zig:232-258`), so measure the staging saving on its own.
- Earlier evidence: `15/15` exact at `DRAFTS=0`; the `DRAFTS=1` difference is *plausibly* calibration history, not proven. Use identical workload order in both arms.
- Gate: C4 structured output `>= +1%` with parity.

### WP-18 — Chunk-preemptible park

Make `.park` yield between bounded staging batches with reserved restore credits (`src/sessions/disk.zig:264-295`). Preserve hash order and buffer ownership, **drain in-flight writes before yielding**, and keep the temp file unpublished until `fdatasync` + rename. Needs `PRE-1C`. Gate: bounded restore wait under 4 queued parks; crash-injection leaves no published partial file.

### WP-19 — Kernel refits and pacing

- **19A — `GM_GU3` refit.** The refused template argument `{3,4,5,6,7,8,10}` is **`K2`**, not member count `M`. These are 128-row 4K-prefill tiles needing `107,520..129,024 B`. Lower **`NSA` 3 → 2** (`K/x3gm.cu:56-68,311-322`), keeping ascending-`k` MMA order. Gate: the 7 refusals disappear and 4K prefill parity holds.
- **19B — integer-only `0137`:** `pair_frags`, `decode_tile_smem`, `DBUF`, 32-bit `decode_a3`, `__byte_perm`. No FP32 hunks. `0–2%` at best; microbenchmark must show `>= 3%` on a kernel first.
- **19C — already upstream.** (`a.y` stores and discards are not weight loads.)
- **19D — indexer pacing:** delay the indexer fork (`F/block_attn.zig:194-202`) when weight reads saturate DRAM, using a deterministic, rank-coherent rule.

### WP-20 — Mid-M (`M=17..64`) mHC defer and fused router grouping

Above `wide.cuda_rows = 16`, decode falls to `wide.decode` and loses the deferred `proj_coef_kernel`; `rc[2] != 0` also disables in-router grouping, adding ~40 `group_rot_in`/`group` launches (`F/block_moe.zig:29,68,197-199,262-274`). Extend `mhc_cuda` and the narrow-style fused grouping to `M=64`: about 80 fewer launches per round. Do this after `#339`/WP-01/WP-02 expose it. Gate: `WIN_PROF` shows launch time falling; exact replies.

### WP-21 — Unified multi-turn resume

Combine **WP-05** (turn-end save, zero rewind for append-only turns), **WP-08** (markless partial restore + `2,672`-row rewind for edited or thinking-dropped turns) and **WP-12(b)** (`K+1` anchor-ahead) behind one resume decision. Build the parts first; this packet is integration plus the state-transition tests.

### WP-22 — Remove the `64 MiB` `blocked()` cliff above 350K

When `n * nvis * 12` exceeds `index_budget` (64 MiB), the emitter takes `blocked()` (`F/block_index.zig:105,147`): ungraphed `_keys` + Triton `topk` + `_block_keys`, bypassing WP-07's fast path. At `R=16` this begins near 350K. Tile 4 rows at a time through the existing `L.scores` scratch with WP-07B/C, with no `i64` key allocation, to keep graphed native top-k to 1M. Gate: identical selections at 350K–1M; step in `ms/round` gone.

### Composites worth planning

| Composite | Packets | Idea |
| :--- | :--- | :--- |
| Unified 32-row weight pipeline | `#339` + 01 + 02 | Finish every consumer, then recalibrate `R=24,32,48,64` **once**, or the scheduler keeps pricing old kernels |
| Dynamic verify-cost replay | 04 + 11C | Replay observed bucket, slot and context transitions before any allocator change (WP-03 shows why) |
| Credit-controlled page pump | 06 + 08 + 18 | One pump that prioritizes verified prefix extents |
| Long-context indexer | 07 + 10 + 22 | Per-slot score grouping and separately admitted context-index subgraphs |

---

## 4. Master Priority Matrix, Dependency Graph & Quick-Start Sequence

### 4.1 Priority matrix

"Exact" means designed to be bit-identical; it still needs the Stage 2–4 gates.

| Rank | ID | Title | Tier | Status | Upside | Effort / risk | Exact | Depends on |
| ---: | :--- | :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | PRE-0 | Remove forced defaults | pre | Open | Valid baselines | XS / low | yes | — |
| 2 | PRE-1A | Session folder pruning | pre | `#342` open | Avoids NVMe cliff | XS / low | yes | — |
| 3 | PRE-1B | Close PR verification gaps | pre | Open | Mergeability | S / low | n/a | — |
| 4 | PRE-2 | Graph caps 96/256 | pre | ABBA running | No evictions | XS / RAM | yes | — |
| 5 | WP-23A | Exact router GEMM | 1 | Patch, untested | up to ~+3% cold prefill | M / med | design | — |
| 6 | WP-23B/E | `DS_EXPERT_TOPP`, `NO_IX` fix | 1 | Open | +1–2% decode | XS–S / low | target-lossless / yes | — |
| 7 | WP-01 | `head` multi-tile | 1 | Open | 248–496 MB at `M=48..64` | M / med | yes | `#339` |
| 8 | WP-02 | `x3ld_epi` `MT=2` | 1 | Open | 522–1,044 MB | L / high | yes | — |
| 9 | WP-04 | Drafter state isolation | 1 | Open | Stable policy | M / med | changes drafts | — |
| 10 | PRE-1C | Restore-priority jobs | pre | Patch queued | unlocks -55..-61% eviction stalls | M / med | yes | PRE-1A |
| 11 | PRE-3 / WP-23C | Prefill scheduler | 1 | Open | -10% W2 TTFT | S / low | yes | PRE-1B |
| 12 | WP-23D | BF16/FP16 `y` | 1 | Open | +3–5% cold prefill | M / med | must screen | — |
| 13 | WP-08 | Partial restore | 2 | Open | Skips long re-prefill | M / med | yes | PRE-1C |
| 14 | WP-05 | Turn-end CED save | 2 | Open | Follow-up TTFT | L / high | vs decode | — |
| 15 | WP-22 | `blocked()` cliff | 2 | Open | >350K decode | M / med | yes | 07B/C |
| 16 | WP-07 | Indexer | 2 | Open | Long-context decode | L / high | yes | measure first |
| 17 | WP-10 | Graph keys / SLRU | 2 | Open | Capture pauses | M / med | yes | PRE-2 |
| 18 | WP-06 | Zero-bounce staging | 2 | Open | Restore latency; ~8 MiB | M / med | yes | — |
| 19 | WP-20 | Mid-M mHC + grouping | 3 | Open | ~80 launches/round | L / med | yes | 01, 02 |
| 20 | WP-09 | `JsonCopy` > 64K | 2 | Open | Long-copy acceptance | M / low | target yes | `#338` |
| 21 | WP-11 | Admission knobs | 2 | Open | Small, workload-specific | S / low | verify | — |
| 22 | WP-18 | Preemptible park | 3 | Open | Restore tail latency | M / med | yes | PRE-1C |
| 23 | WP-17 | Grammar drafter | 3 | Open | Structured output | M / med | target yes | WP-04 |
| 24 | WP-19A/B/D | Refits, pacing | 3 | Open | 4K prefill; small | M / med | yes | — |
| 25 | WP-12 | Draft pre-launch | 3 | Open | 2–3 ms if hit | XL / high | verify | 04 |
| 26 | WP-16 | DSMEM multicast | 3 | Open | Unknown | L / high | yes | WP-02 |
| 27 | WP-13A/C/D | Engram path | 3 | Open | If `engram.wait` is material | L / high | yes | measure first |
| 28 | WP-21 | Unified resume | 3 | Open | Integration | XL / high | per parts | 05, 08, 12 |
| 29 | WP-14 | Rail split | 3 | Open | Unknown | S / med | yes | measure first |
| 30 | WP-15 | Green Contexts | 3 | Open | Unknown | L / high | yes | probe first |
| — | WP-03 | Bucket 14 | — | **Falsified** | 0 | — | — | — |
| — | WP-13B, WP-19C | — | — | **Impossible / already upstream** | 0 | — | — | — |

### 4.2 Review-correction ledger

Where each correction from the Carbon (C), Astra (A) and Opus (O) reviews is applied.

| Correction | Source | Applied in |
| :--- | :--- | :--- |
| Serialized DRAM estimates are not wall-clock savings; CTA count is not SM count; latency and residency claims need evidence | A | §1.1 |
| Overlap is BF16 all-gather + DtoD; the 256-row floor applies only when active | A | §1.1 |
| Refused kernels are keyed by `K2`; "zero refusals" false-fails stock | C, A | §2.3, WP-19A |
| Host tests run no CUDA; a single boot cannot change kernels or boot flags; `-Dsm=121` vs `sm_121a` | A, O | §2.3 |
| Split-graph doubling at `batch_graph.zig:175`; ATC and `--local` rule | A, O | §2.2 |
| Head counter index, `4*(N/128)`, full-M `Z`, `RH=8`, inactive-tile pointers, `SK==1` | C, A, O | WP-01 |
| `522.0 MB/rank/pass`, `K2` 10/12, config lines, `.gateup`, unique-expert `cnt`, sentinel, `last_sh`, fences, aliasing, `MINB=2`, ticket size | C, A, O | WP-02 |
| Invalid `GRAPHS=0` probe, wrong linear curve, stale `S=3` figures, calibration ID | C, A, O | WP-03 |
| Full drafter-state list; `close()` is not the switch | C, A, O | WP-04 |
| `L20` boundary, five roles, `L40..42`, short turns, release guard, uninterrupted-decode gate | C, A, O | WP-05 |
| ~8 MiB not 128; retirement queue; pinning raises or lowers idle RAM depending on policy; `preadAll` path | C, A, O | WP-06, §2.4 |
| 74.6 MB keys, 20 KiB/row, `MAXEPT=91`, scan order, DRAM measurement | C, A, O | WP-07 |
| Oversized entries are rejected; rewind exists; digests exist | C, A, O | WP-08 |
| Representation, window boundary and cursor invalidation | A | WP-09 |
| 40+3 layers, sub-buckets, node-parameter patching instead of >6 splits | C, A, O | WP-10 |
| `GM_GU2 >= 4096`; 24,576 lookups; `is_prefill` or 768 | C, A, O | WP-11 |
| Rejected-token and full-accept limits; `L37..39`; isolation | C, A | WP-12 |
| Peer borrowing impossible; rail and partition measurements; cluster participation; no existing stream sync; drain before yield | C, A, O | WP-13..18 |
| `evict_first` already upstream; `NSA` is the stage knob | C, A, O | WP-19 |
| New packets and composites | C, A, O | WP-20..22, §3 composites |
| Registry telemetry and comparability fields | C, A, O | `docs/research/BENCHMARK_REGISTRY.md`, §2.3 |

### 4.3 Dependency graph

```text
PRE-0 ──► every benchmark
PRE-1A ─► PRE-1C ─┬─► WP-18 ─┐
                  └─► WP-08 ─┼─► page pump (06+08+18)
                    WP-06 ───┘
WP-05 ─┐
WP-08 ─┼─► WP-21
WP-04 ──► WP-12 ─┘
   └────► WP-17
#339 ──► WP-01 ─┐
         WP-02 ─┼─► recalibrate once ─► WP-20
           └────┴─► WP-16
WP-07B/C ──► WP-22 ;  PRE-2 ──► WP-10
independent: WP-09, WP-11, WP-14, WP-15, WP-19, WP-23
dead ends:   WP-03, WP-13B, WP-19C
```

### 4.4 Quick-start sequence

1. **Zero GPU time:** `PRE-0`; take `#342`; fix `tools/ab_bench.py:243-244`.
2. **Finish what is running:** read the graph ABBA and `p2-dstopp` results from `~/pr-v1.6.1/overnight/`; append registry rows.
3. **Settle exactness:** same-day stock `DRAFTS=0` reference, then re-compare `#339` (`cb58e1ed195e`).
4. **WP-23A:** run the one-line `__ldg` falsifier; then device `memcmp`; then `exact.py` in both draft modes; then ABBA.
5. **Cheap screens:** scheduler `768/256/0.35` (W2 + W7); `L2PF_O_NO_IX` fix.
6. **First new byte cut:** WP-01, then WP-02 (shared expert only), then one recalibration.
7. **Policy and sessions:** WP-04, `PRE-1C`, WP-08, WP-05.
8. **Before any Tier 3 work:** measure the thing it claims to remove (`engram.wait`, DRAM bytes, rail contention, launch time). If it is not material, record a no-go.

**Stop rules:** any parity difference against a matched reference; a new refused kernel; `MemAvailable < 5.5 GiB` on either rank; gain within the A/A floor (~0.5%) after ABBA; or a required change to FP32 evaluation order.

---

---

## Appendix A — Master DeepSeek-V4.1-Flash Model & Memory-Layout Reference Table

All constants and contracts below are verified against `zig/src/families/deepseek_v41/{config.zig,kv/layout.zig,kv/sess.zig,kv_state.zig,ced.zig,forward_types.zig,block_prefill.zig,block_prefill_attn.zig,sessions_gpu.zig,engram_rows.zig,engram_tables.zig,rowtab.zig}` (PR `#316` / `v1.6.1` + `#339`/`#341` trees).

### A.1 Release Model Geometry (`config.zig:53–110`)

| Parameter | Field (`Config`) | Release Value | TP2 Per-Rank / Notes |
|---|---|---|---|
| Vocabulary | `vocab` | `129,280` | `bos=0`, `eos=1`, `user=128803`, `assistant=128804`, `think_open=128821` |
| Hidden dimension (`D`) | `hidden` | `5,120` | Replicated residual streams; `4 * D = 20,480` (`hc_mult = 4`) |
| Backbone / MTP layers | `layers` / `mtp_layers` | `40` / `3` | `L0..39` backbone (`40` layers) + `L40..42` DSpark MTP (`dspark_targets = {37, 38, 39}`) |
| Attention heads & dims | `heads`, `head_dim`, `rope_dim` | `64`, `512`, `64` | `32` heads/rank at TP2; `q_lora = 1280`, `o_lora = 1024`, `o_groups = 8` |
| Sliding window (`W`) | `window` | `128` | Physical SWA ring rows = `2 * window = 256` (`block_prefill_attn.zig:53`) |
| MoE routed / shared | `experts`, `shared_experts`, `topk` | `384`, `1`, `6` | `expert_width = 2,304` → TP2 shard `I = 1,152` (`block_moe.zig:186`); `routed_scale = 1.5`, `swiglu_limit = 10.0` |
| Shared-expert EXL3 `K2` | `fixtures/dense-k2.txt:10–495` | `K2=10` (`L0..3`), `K2=12` (`L4..39`) | `5.0 bpw` (`11.06 MB/layer/rank`) & `6.0 bpw` (`13.27 MB/layer/rank`); **1 full pass = `522.0 MB/rank`** |
| Sparse indexer (CSA2) | `index_heads`, `index_dim`, `index_topk` | `32`, `128`, `512` | `candidate_source = 20`, `candidate_blocks = 2048`, `candidate_block_size = 8` (`16,384` candidate keys) |
| Hyper-Connections (mHC) | `hc_mult`, `hc_sinkhorn_iters`, `hc_eps`, `hc_post_alpha` | `4`, `20`, `1e-6`, `2.0` | `mHC` stream tensor `[M, 4, D]` BF16 |
| Engram tables | `engram_layers`, `engram_rows`, `engram_max_ngram`, `engram_heads`, `engram_head_dim` | `{1, 14}`, `{384,006,168; 384,016,682}`, `4`, `8`, `256` | `3` n-gram orders (`2,3,4`) × `8` heads = `24` hash columns; `12` disjoint columns/rank at TP2 |
| DSpark drafter | `dspark_block`, `dspark_noise_token`, `dspark_experts`, `dspark_topk`, `dspark_markov_rank` | `5`, `128799`, `128`, `3`, `256` | Layers `L40..42`, `compress_ratios = 0` (SWA-only) |
| RoPE (YaRN) | `rope.*` | `theta=10000`, `compress_theta=160000`, `factor=16`, `orig=65536`, `max=1048576` | `beta_fast = 32.0`, `beta_slow = 1.0`, `yarn = true` |

### A.2 Full 43-Layer Topology (`L0..L42`)

| Layer Range | Count | Role / Stage | Attention Mode (`config.Mode`) | Compress Ratio | KV Source | Index Source / Candidate Source | Engram | Notes |
|---|---|---|---|---|---|---|---|---|
| `L0` | 1 | Backbone (CED Encoder) | `.swa` | `0` | — | — | No | Local sliding window (`W=128`) only |
| `L1` | 1 | Backbone (CED Encoder) | `.swa` | `0` | — | — | **Yes** (`384,006,168` rows) | First Engram lookup + SWA |
| `L2` | 1 | Backbone (CED Encoder) | `.full` | `2` | **Self (`L2`)** | **Self (`L2`)** | No | Owns `comp.2`, `index_k.2`, `s.L2.carry` |
| `L3..7` | 5 | Backbone (CED Encoder) | `.reuse` | `2` | `L2` | `L2` | No | Reuses `L2` KV + index selection |
| `L8` | 1 | Backbone (CED Encoder) | `.full` | `2` | **Self (`L8`)** | **Self (`L8`)** | No | Owns `comp.8`, `index_k.8`, `s.L8.carry` |
| `L9..13` | 5 | Backbone (CED Encoder) | `.reuse` | `2` | `L8` | `L8` | No | Reuses `L8` KV + index selection |
| `L14` | 1 | Backbone (CED Encoder) | `.full` | `2` | **Self (`L14`)** | **Self (`L14`)** | **Yes** (`384,016,682` rows) | Second Engram lookup; owns `comp.14`, `index_k.14`, `s.L14.carry` |
| `L15..19` | 5 | Backbone (CED Encoder) | `.reuse` | `2` | `L14` | `L14` | No | Reuses `L14` KV + index selection |
| `L20` | 1 | **CED Boundary** (`decoderStart = 20`) | `.full` | `1` | **Self (`L20`)** | **Self (`L20`) + Candidate Source** | No | Encoder pass stops **inside `L20`** after `L20.hc_attn` + `L20` KV compressor (`encoderEnd(20)`, `block_prefill.zig:345`); owns `comp.20`, `index_k.20` |
| `L21..23` | 3 | Backbone (CED Decoder) | `.reuse` | `1` | `L20` | `L20` | No | Reuses `L20` KV + index selection |
| `L24, 28, 32, 36` | 4 | Backbone (CED Decoder) | `.reindex` | `1` | `L20` | **Own indexer** over `L20` `16,384` candidates | No | Re-indexes `L20`'s `2048 × 8` candidate blocks (`block_index.zig:93–108`) |
| `L25..27, 29..31, 33..35, 37..39` | 12 | Backbone (CED Decoder) | `.reuse` | `1` | `L20` | Preceding `.reindex` (`L24/28/32/36`) | No | `L37, L38, L39` supply DSpark tap hidden states (`dspark_targets`) |
| `L40..42` | 3 | DSpark MTP Drafter | `.swa` | `0` | — | — | No | `s.L{40..42}.ring.{v,s}`; targets `L37..39` taps; `dspark_block = 5` |

> **CED Replay Geometry (`ced.zig:138–150`, `forward_types.zig:6–10`):** `decoderStart = 20`, `replay_rows = 128`, `keep = 127` saved prefilled tail rows, `ring = 128` physical rows (`p % 128`), `grid = 16`, `session_min = 64`, `rewindRows = 2,672` (`128 + 20 * 127 = 2,668`, rounded up to 16-row grid).

### A.3 Exact Memory-Layout, Ownership, Commit & Rollback Contracts

| State / Buffer | Role / Family Name | Shape & Dtype | Exact Byte Contract | Owner | Commit Point | Rollback / Invalid Rule |
|---|---|---|---|---|---|---|
| **Compressed KV pages** (`kv/layout.zig:10–15,59`) | `comp.{2,8,14,20}` | `[page/ratio, row_bytes]` u8 (packed values + scales), `page = 256` | **FP8 (default):** `584 B/row` (`ratio=2`: `128 rows/pg = 74,752 B/pg`; `ratio=1`: `256 rows/pg = 149,504 B/pg`). **FP4:** `384 B/row`. | `kv.DevicePool` (`sessions.Pool` page leases; split across TP ranks by logical page when `KV_SPLIT=1`) | `Batch.keep` advances `slot.pos += accepted + 1`; full pages become immutable & shareable in `sessions.Store` | Unaccepted suffix rows beyond `pos + accepted` are overwritten on next round; uncommitted pages released via `Pool` lease drop |
| **Indexer key pages** (`kv/layout.zig:17–22,60`) | `index_k.{2,8,14,20}` | `[page/ratio, row_bytes]` u8, `page = 256` | **FP8 (default):** `132 B/row` (`ratio=2`: `16,896 B/pg`; `ratio=1`: `33,792 B/pg`). **BF16:** `256 B/row`. Always replicated across TP ranks. | `kv.DevicePool` (`sessions.Pool`) | Same as `comp.L` (per-slot page table synced via `DevicePool.syncTables()` before launch) | Same as `comp.L`; pool bytes/token totals below |
| **Total KV pool bytes/token** (`kv/layout.zig:116–128`) | All 8 families (`4 comp + 4 index_k`) | `3× ratio=2` (`L2,8,14`) + `1× ratio=1` (`L20`) → `2.5` effective rows/tok | **Replicated FP8 (`KV_SPLIT=0`):** `2.5 × (584 + 132) =` **`1,790 B/tok/rank`**. **`KV_SPLIT=1` (TP2):** `2.5 × (584/2 + 132) =` **`1,060 B/tok/rank`**. **FP4 + `KV_SPLIT=1` (TP2):** **`810 B/tok/rank`**. **BF16 index replicated:** **`2,100 B/tok/rank`**. | `sessions.Pool` + `kv.DevicePool` | Page-table publish (`DevicePool.publish` / `syncTables`) | Per-slot lease reclamation on request release or restore abort |
| **SWA rings** (`block_prefill_attn.zig:53–54`, `sessions_gpu.zig:144`) | `s.L{0..39}.swa.v`, `s.L{0..39}.swa.s` | `.v`: `[256, 576]` u8; `.s`: `[256, 8]` u8 (`256 = 2 * window`; stacked `[S, 256, ...]` in row mode) | `584 B/row` (`576 + 8`); **`149,504 B/layer/slot`** (`147,456 + 2,048`). Snapshot saves `@min(pos, 128)` rows (`kv/sess.zig:68`): `<= 74,752 B/layer` (`L0..19` in replay, `L0..39` in full). | `SlotSet` (`slots.zig`), transacted by `kv_state.State` (`kind = .ring`) | `kv_state.State.begin(n)` backs up next `n` physical slots `(pos + i) % 256`; `keep(count)` leaves `[0..count)` live and restores `[count..n)` from backup (`kv_state.zig:43–59`) | `rollback()` = `keep(0)`: restores all `n` overwritten physical ring rows from backup; `pending` cleared |
| **Ratio-2 KV carries** (`block_attn.zig:268`, `block_prefill_attn.zig:92`, `batch.zig:343`) | `s.L{2,8,14}.carry` | `[1, 1024]` FP32 (`2 * head_dim`, stacked `[S, 1, 1024]` in row mode) | **`4,096 B/source/slot`** (`12,288 B/slot` across `L2, L8, L14`) | `SlotSet`, transacted by `kv_state.State` (`kind = .carry`) | `begin()` copies live→backup; `Batch.keep(slot, accepted)` copies accepted projection row into live carry *before* `kv_state.keep` (`batch.zig:343–350`) | `kv_state.keep(0)` (`rollback`) copies backup→live (`kv_state.zig:53–55`); partial accept (`count > 0`) keeps newly selected carry |
| **CED 5-role stash ring** (`ced.zig:133–134`, `block_prefill.zig:395–400`, `kv/sess.zig:60–71`) | `s.ced.x`, `s.ced.out`, `s.ced.pre`, `s.ced.post`, `s.ced.comb` | `x`: `[128, 4D]` BF16 (`5,242,880 B`); `out`: `[128, D]` BF16 (`1,310,720 B`); `pre`: `[128, 4]` FP32 (`2,048 B`); `post`: `[128, 4]` FP32 (`2,048 B`); `comb`: `[128, 16]` FP32 (`8,192 B`) | **GPU device ring (128 rows):** **`6,565,888 B/slot`** (`6.262 MiB`, `51,296 B/row`). **Serialized snapshot (`Measure.stashRow`):** `51,296 + 8 B (i64 id) =` **`51,304 B/row`** × `keep = 127` saved rows + `8 B` `ced_lo` = **`6,515,616 B`** (`6.214 MiB`). | Planned in `replay` mode (`sessions_gpu.zig:155–160`); host tracking in `ced.Stash` (`from`, `hi`, `ids[128]`) | Written at `L20.hc_attn` (`encoderEnd(20)`); `Stash.extend(start, ids)` advances `hi` (a gap resets `from = start`, `forward_types.zig:21–24`) | If `!Stash.covers(r0, end)` (gap or eviction), slot cannot replay decoder tail directly and must run `ced.rewindRows` (`2,672`-row encoder rewind) |
| **DSpark drafter rings** (`sessions_gpu.zig:162–175`, `kv/sess.zig:75–81`) | `s.L{40..42}.ring.v`, `s.L{40..42}.ring.s` | `[rr, 576]` u8 + `[rr, 8]` u8 (`rr = dspark_emit.ringRows(cfg)`) | `584 B/row`; snapshot saves `dsRows = pos - max(pos - 128, valid)` rows **only in `full` mode** (`!replay and ds_blocks > 0`) | DSpark runtime (`dspark_dev.zig`); `sessions_gpu.ds_valid[slot]` | Advanced on drafter ingest/handoff; snapshot omits in `replay` mode because decoder replay rewrites drafter state | On reset `valid = 0`; on restore `valid = pos - n`; handoff (`ced.handoff`) ingests last `min(rows, 128)` tap rows |
| **Engram NVMe shards** (`engram_rows.zig:5–29`, `engram_tables.zig:22–47`) | `<dir>/engram-l<1\|14>-r<r>of<w>.bin` | Header: `4,096 B` (`6× u64`: magic `DSV41EN1`, `layer`, `lo`, `hi`, `total`, `row_bytes`); Payload: `[hi-lo, 264]` u8 | **`264 B/row`** = `256` `F8_E4M3` values + `8` `UE8M0` scales (1 per 32 values); `sector = 512 B`, `merge_gap = 4,096 B`. At TP2: **`12` disjoint hash columns/rank** (`~192M rows/rank/layer`, `~50.7 GB/layer/rank`). | Read-only local NVMe shard per rank (`engram_rows_linux.zig` io_uring/AIO/threads + host LRU) | Read-only; host-staged to BF16 via 64 KiB LUT (`fillTable`, `[scale<<8\|byte] → bf16`) in `Batch.stageEngram` | Immutable; LRU eviction is transparent (re-read from NVMe on miss) |
| **Row-mode metadata table** (`rowtab.zig:5–116`) | `RowTable` device buffer (`rowtab.Col`) | `6` `int64[R]` columns (`ids, pos, rslot, wslot, prev, src`) + `1` `int32[R]` (`rslot32`) | `tableBytes(rmax) = 48*rmax + 4*rmax = 52*rmax` B (`3,328 B` at `rmax = 64`). `buckets = {1,2,3,4,5,6,7,8,9,10,12,16,24,32,48,64}`; `seg_max = 16`. | `Batch.tab` (`batch.zig:242`) | Staged async onto `r.stream` before every decode window launch (`b.tab.stage(...)`) | Padding rows `n..R` clone last real row with **`wslot = -1`** (suppressing all mutable state writes); `prev = slot` for `k==0` else `slots + r - 1` |

---

## Appendix B — EXL3 Kernel, Grid/Block/SMEM/Register & Multi-CTA Synchronization Reference

All parameters verified against `eng-lin2/zig/kernels/cuda/exl3_block/{lin2.cu,linear.cu,dense3.cu}`, `eng-lin2/zig/src/cuda/exl3_block_dense.zig`, `eng-fixes4/zig/kernels/cuda/exl3_block/{x3ld.cu,x3ld_epi.cu,x3gm.cu,x3gm2.cuh}`, and `eng-fixes4/zig/build/dsv41_units.zig`.

### B.1 EXL3 Trellis Tile & Weight Layouts

| Concept | Exact Formula / Layout | Source Reference |
|---|---|---|
| **Trellis bit-rate** | `bits/weight = K2 / 2` (`K2 ∈ {2..16}`, e.g. `K2=6 → 3.0 bpw`, `K2=10 → 5.0 bpw`, `K2=12 → 6.0 bpw`) | `linear.cu`, `x3gm.cu` |
| **16×16 weight tile (`TW`)** | `TW = 4 * K2` `uint32` words (`16 * K2` bytes = `256` weights × `K2/2` bits) | `x3gm.cu:58`, `lin2.cu` |
| **16×128 column block (`8` tiles)** | `32 * K2` `uint32` words (`128 * K2` bytes) | `lin2.cu`, `x3ld.cu` |
| **Dense `strips` layout** | `[N/128, K/16, 8, 4 * K2]` `int32` (`stride_nb`, `stride_k` passed in words) | `exl3_block_dense.zig:458` |
| **Dense `lanes` (`dense3`) layout** | Warp-lane-interleaved relayout via `dsv41_dense3_relayout_cuda` (`group_steps(K2)` tiles per vector group `GW = gwords<K2>()`, 128-bit `load_group` per lane) | `dense3.cu`, `lin2.cu:15,40`, `exl3_block_dense.zig:454` |
| **Expert `x3ld` / `x3gm` layout** | Stacked `[E, K/16, N/16, 4 * K2]` `uint32`, or ragged pointer table `tp0[e]` / `tp1[e]` (`int64_t[E]`) + per-expert `k2e[e]` | `x3gm.cu:75–81`, `x3ld_epi.cu:150–151` |

### B.2 Kernel Launch Geometry, SMEM, Register & Synchronization Matrix

| Kernel Unit | Grid | Block (`threads`) | Dynamic / Static SMEM | Registers & Launch Bounds | Split-K / Multi-CTA Sync & Ticket Contract |
|---|---|---|---|---|---|
| **`linear2_kernel`** (`lin2.cu:215–345`, `exl3_block_dense.zig:312–344`) | `{N/128, SK, 1}` | `WK * 32` (`WK ∈ {4, 8}`, `128` or `256` threads) | DynSMEM `redSmem(WK, M) = WK * min(M, 8) * 512 B` (`RH = min(M, 8)`, `<= 32 KiB`); static `__shared__ int last` | `acc[2][8][2][4]` = **`128` FP32 acc/thread**; two 16-row tiles per weight pass | **`Z`:** FP32 `[SK, M, N]` (row offset `m0 = base_m + 16*pass`, **never** pointer-offset `Z` per pass). **`counters`:** `int32[ceil(M/16), N/128]` zeroed between launches by last arriver (`counters[pass_idx * NB + nb] = 0`). **WP-01 invariant for `M=33..64`:** index `pass_idx = (base_m >> 4) + pass` (`4 * (N/128)` slots, matching `lanes2_kernel`), **not** `base_m >> 5`, or `u=0` and `u=1` race when `SK > 1`. |
| **`lanes2_kernel`** (`lin2.cu:13–210`, `exl3_block_dense.zig:437–450`) | `{programs, 1, 1}` (segmented `LinTable`, `q = blockIdx.x - s.p0`, `nb = q % NB`, `split = q / NB`) | `WK * 32` (`WK ∈ {4, 8}`) | DynSMEM `redSmem(WK, M) = WK * min(M, 8) * 512 B` (vs `lanesRedSmem` for single-tile); optional PDL (`pdl_wait()` on `base_m == 0` only) | `__launch_bounds__(WK * 32, MINB)`; `128` FP32 acc/thread; loops `base_m = 0; base_m < M; base_m += 32` (`M=17..64`: 1 pass `17..32`, 2 passes `33..64`) | `pass_idx = (base_m >> 4) + pass`; `counters[pass_idx * NB + nb]` reset to `0` by last split arriver; `Z` `[SK, M, N]` read via `__ldcg`. |
| **`x3ld_epi` — `MODE == 0` (`gateup`)** (`x3ld_epi.cu:120–248`) | `x = nb` (`N/128`), `y = mats * SK * MT`, `z = u` (active expert index `0..ucount-1`) | `W * 32 = 128` (`W = 4` warps, `NT = 8`) | **Static `32,768 B`:** `red[4][16][128]` FP32 **aliases** per-warp weight staging `stage = reinterpret_cast<uint32_t*>(&red[warp][0][0])` during `ld_tiles` (`x3ld_epi.cu:158`, `x3ld.cu:88–99`) + `rows_sh[16]`, `last_sh[16]`, `nrows_sh` (`132 B`) | `__launch_bounds__(128, 3)` → **`<= 168` regs/thread ceiling** on GB10 (`65,536` regs/SM ÷ `384` threads); **WP-02 note:** `MT=2` doubles `acc` from `64`→`128` FP32/thread, requiring `MINB = 2` (`<= 255` regs/thread) to avoid spilling | **`ticket`:** `int32` indexed by `((u * MT) + mtile) * gridDim.x + blockIdx.x`; `arrivals = gridDim.y / MT = mats * SK`; last arriver zeroes `*tk = 0` and runs `gateup_block` + `discard.global.L2` on `Z`. **Audit gap (`x3ld_epi.cu:226–237`):** `MODE == 0` still uses plain `__threadfence()` + `atomicAdd` (upgrade to `fence_acq_gpu` + `atomic_add_acq_rel_gpu` when touching `x3ld_epi`!). |
| **`x3ld_epi` — `MODE == 1` (`down`)** (`x3ld_epi.cu:125–131,249–325`) | **Swapped `x/z`:** `x = u` (expert), `y = 1 * 1 * MT`, `z = nb` (`N/128`) — keeps all experts for a column block hot in L2 (`~10×` smaller `a.y` footprint) | `W * 32 = 128` (`W = 4` warps, `NT = 8`, `SK = 1`, `mats = 1`) | Same static `32,768 B` `red` aliasing `ld_tiles` + `132 B` | `__launch_bounds__(128, 3)` (`<= 168` regs/thread); writes per-slot `a.y` via `st_f4_evict_last` (SM90+ `L2::evict_last`) | **`ticket`:** `int32[rows, nb_cnt]` indexed by `r * nb_cnt + nb`; counts **`live` slots** (`0 <= pick[r*slots+q] < E`) for row `r` (not `mats * SK`). Uses PTX MCM **`fence_acq_gpu()` (`fence.acq_rel.gpu`) + `atomic_add_acq_rel_gpu` (`atom.acq_rel.gpu.global.add.s32`)** (`:273–298`, PR `#341`/`0153`), zeroes `ticket` on last live slot, runs weighted `fmaf` combine, then `discard.global.L2` on `a.y`. |
| **`x3gm` / `x3gm2`** (`x3gm.cu:56–105,305–330`, `x3gm2.cuh:63`) | Persistent or tile grid over sorted `(expert, pass, nb)` items | `THREADS = MATS * (8 / MTL) * 32` | `STAGE = A_BYTES + W_BYTES`, `RING = NSA * STAGE`, `EPI = MATS * (NGR*8) * 132 * 4`, **`SMEM = max(NSA * STAGE, EPI)`** (epilogue aliases stage ring after K-loop); requires `allowDynamicShared()` above `48 KiB` (`exl3_block_dense.zig:289`) | `MINB = 2` iff `2*(SMEM + 1536) <= 102400 && THREADS <= 256 && MTL*NG <= 16`, else `1` | **`GM_GU3` (`1, 16, 4, 3, 4`) refusal root cause:** `BM = 128`, `KS = 4`, `NSA = 3`, `XM = 2` → `STAGE = 32,768 + 1,024*K2`, `RING = 98,304 + 3,072*K2` B dynSMEM + `528 B` static = **`107,520..129,024 B`** for `K2 ∈ {3,4,5,6,7,8,10}` > GB10 `101,376 B` max opt-in SMEM → 7 refused symbols logged at boot (`rank0.log:33–39`). Never dispatched on 2K prefill; only 4K prefill tile (`WP-19A` fixes via `NSA = 2`). |

### B.3 Bit-Exact Accumulation Law (Zero-ULP Invariant)

Every dense and expert EXL3 kernel must preserve the exact IEEE-754 evaluation order below to pass `tools/exact.py` (`23/23` greedy + sampled bit-identity):

1. **Weight decode:** `decode_lane<K2, CB>` (strips) or `pair_frags<K2, CB>` (`dense3` lanes) produces identical FP16 B fragments per 16×16 tile.
2. **Ascending-`k` MMA chain:** Within each warp `w`, tiles execute strictly in ascending `kt = kt0, kt0 + 1, ..., kt0 + per_warp - 1` using `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`acc` initialized to `0.f`). Never reorder `kt` or fuse across different warp `kt` partitions without proving identical partition boundaries (`per_warp = (K/16) / SK / WK`).
3. **Warp reduction in fixed order:** Store each warp's `acc` into `red[w][r][col]` (`FP32`), `__syncthreads()`, then sum strictly in warp index order `w = 0, 1, ..., WK - 1` (`v = red[0]; for (w = 1..WK-1) v += red[w]`).
4. **Split-K reduction in fixed order (when `SK > 1`):** Store each split's warp-summed `FP32` tile into `Z[split, row, col]`, synchronize CTAs via acquire/release fence + atomic counter/ticket, and on the last arriving CTA sum strictly in split order `s = 0, 1, ..., SK - 1` via `__ldcg`.
5. **Hadamard & scale epilogue (`finish` / `gateup_block` / `down`):** Apply `fwht128(v, lane)` in FP32, multiply by `HAD_SCALE` (`1/sqrt(128)`) and `__half2float(svh[col])` (+ `bias` if present; in `gateup_block` `act_mode == 0`, preserve intermediate `bf16r(...)` round-trips for SwiGLU clamp `limit = 10.0` before `suh_d` and second `fwht128`).
6. **Output rounding & store (`store4` / `store_out`):** Convert to target dtype (`bf16` / `fp16` / `fp32`) matching `f32_kit` rounding (`block.zig:580`); keep `--fmad=false` on all precision-sensitive non-EXL3 units (`dsv41_attn`, `dsv41_topk`, `dsv41_topk_b`, `dsv41_mhc`, `dsv41_mhc_pf`, `dsv41_pointwise`, `dsv41_glue`, `dsv41_pfglue`, `dsv41_sampling`, `dsv41_rel*` — `zig/build/dsv41_units.zig:10–44`).
7. **Dynamic SMEM opt-in rule:** Any kernel requesting `dynSMEM > 48 KiB` (`49,152 B`) **must** call `cuda.Function.allowDynamicShared()` (`cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ...)`, `exl3_block_dense.zig:289`) before launch, and total `static + dynamic SMEM` must stay `<= 101,376 B` on GB10 (`sm_121`).

---

## Appendix C — Core Runtime Call Graphs, Proposed Zig Struct Blueprints & Environment Interaction Matrix

### C.1 Core Runtime Call Graphs

#### 1. Decode Window Execution (`Batch.runRows` → `keep`)
```text
Serve/Target step
 └─► Batch.runRows(mix, ids, more)                      [batch.zig:219]
      ├─► rowtab.bucketRows(n, b.cap)                   [rowtab.zig:21]  (pads n → R ∈ buckets)
      ├─► b.send(mix, ids, more)                        [batch.zig:224]  (TP leader broadcasts mix to rank 1)
      ├─► forward_prefill.reservePages(f, needs)        [batch.zig:233]  (allocates KV pages for [start, start+rows))
      ├─► kv.DevicePool.syncTables()                    [kv/device.zig:134] (uploads dirty page-table rows)
      ├─► batch_graph.program(key, s)                   [batch.zig:238]  (key = {rows: R, ctx: bucketOf(lastPos)})
      ├─► RowTable.stage(r.stream, mix, ids, R, S)      [batch.zig:242]  (uploads 6×i64 + i32 rslot32; padding wslot=-1)
      ├─► Batch.stageEngram(mix, ids, R)                [batch.zig:244]  (NVMe/LRU lookup → BF16 LUT → device staging)
      ├─► for each m in mix: f.transaction.begin(f, m.rows) [batch.zig:251] (backs up SWA ring rows + ratio-2 carries)
      ├─► Launch path:                                  [batch.zig:291–321]
      │    ├─ if b.g != null (CUDA Graphs on):
      │    │    ├─ round_graph.splitAt(cs, b.rg.head)   (if ROUND_GRAPH=split → 2 parts: head [0..at), tail [at..len))
      │    │    └─ GraphCache.run(pk, stream, fp, body) (capture on miss, replay on hit, eager on floor-hold)
      │    └─ else: Runner.timedWindow(cs)              (eager kernel dispatch)
      ├─► f.gatedEnd()                                  [batch.zig:318]
      └─► (after sampling/verify) Batch.keep(slot, accepted) [batch.zig:329]
           ├─► Sessions.reserveAt(slot, ids[0..accepted+1])
           ├─► carry kernel → s.L{2,8,14}.carry         [batch.zig:343–350] (selects accepted projection carry)
           └─► kv_state.State.keep(accepted + 1)        [kv_state.zig:43]   (restores rejected SWA ring rows)
```

#### 2. Session Prefix Lookup & NVMe Restore (`Sessions.find` → `publish`)
```text
Request admission (Serve/Target)
 └─► Sessions.find / Sessions.findInside                [sessions_gpu.zig]
      ├─► Store.find(tag, prompt)                       [sessions/store.zig:181]
      │    └─ or Store.findInside(tag, prompt, end, least) [sessions/store.zig:193] (TF_DSV41_SESSION_REWIND=1)
      ├─► kv/sess.admit(store, hit, prompt, max_new, ...) [kv/sess.zig:16]  (computes need/want pages & spill list)
      ├─► Store.beginRestore(id, slot)                  [sessions/store.zig:261]
      │    └─► jobs.Runner enqueues restore job         [sessions/jobs.zig]  (PRE-1C: prioritize restore over park)
      │         └─► Disk.readFile(ext, sink, want_blobs) [sessions/disk.zig:324]
      │              ├─► Disk.readHead(fd)              [sessions/disk.zig:312] (validates header & per-chunk digests)
      │              ├─► io_uring / AIO / thread pread  [sessions/disk_uring.zig] (into 16 × 8 MiB Disk.Staging)
      │              ├─► Disk.drain()                   (completes pending extents & verifies digests)
      │              └─► PageStore sink → DevicePool.write(fam, pages, src) [kv/device.zig:210]
      │                   ├─► DevicePool.stage(src.len) (currently blocks on io.synchronize(); WP-06 removes)
      │                   ├─► runs(pages, i)            (coalesces consecutive page IDs into contiguous DMA runs)
      │                   └─► Buffer.copyTo(..., p.io)  (H2D async copy on dedicated io stream)
      ├─► Store.settle(job)                             [sessions/store.zig:365] (commits RAM pages + bounded blobs)
      ├─► DevicePool.publish / syncTables()             [kv/device.zig:134,178] (exposes restored pages to compute stream)
      └─► (if rewind hit) sessions_gpu.rewindOn         (runs 2,672-row CED encoder rewind without rewriting shared pool pages)
```

#### 3. Speculative Drafting & Joint Depth Allocation (`chooseRows` → `verifyMsFor`)
```text
Round scheduler (Target / ServeEngine)
 └─► chooseRows(active_slots)                           [serve_engine.zig / target.zig]
      ├─► calibConfigId(...)                            [serve_engine.zig:242] (hashes rowtab.buckets + knobs → calib JSON)
      ├─► Depth.chooseDraftWidth(S, slots, ...)         [draft/depth.zig:364]
      │    ├─► per-slot qmat[s][0..4] from Calibration.qWithMargin + SibCal.q [draft/calib.zig:51–71,106]
      │    ├─► evalWidthUtility(S, qmat, cand_w, any_sampled) [draft/depth.zig:405]
      │    │    ├─► eff_j compaction: ds_compact && is_sampled && width==3 && S>=3 → 2
      │    │    ├─► Costs.draftMsForWidth(S, cand_w)    [draft/costs.zig]
      │    │    └─► Costs.verifyMsFor(S, total_r, is_sampled) [draft/costs.zig:75–82] (uses calib_gpu.v_spec table)
      │    └─► selects best_w with step_up_thresh hysteresis
      ├─► (if DSpark width > 0) DSpark forward (L40..42) / Lookup / JsonCopy proposer
      ├─► joint.allocateWindows(S, qmat, costs, cap)    [draft/joint.zig] (assigns per-slot verify window lengths r_s)
      ├─► Batch.runRows(mix, ids, more)                 (target verify forward over sum(r_s) padded to rowtab bucket)
      └─► Depth.close()                                 [draft/depth.zig:454] (updates agg rate + Calibration.recordWithMargin)
```

### C.2 Proposed Zig Struct Blueprints (**New Code — Not Existing Engine Structs**)

> **Note:** The two structs below are **proposed blueprints** for `WP-04` (per-slot/proposer calibration isolation) and `WP-06` (zero-copy/event-tracked non-blocking `DevicePool` staging), derived from the live contracts of `draft/calib.zig:25–125` and `kv/device.zig:186–227`.

#### 1. `SlotCal` (`WP-04` — Per-Slot / Per-Proposer Calibration Container)

Because `Calibration` (`draft/calib.zig:25–47`) owns heap-allocated `kept: []f64` and `prob: []f64` slices (and tracks residual Gumbel margin bins `m_kept`, `m_pred`, `group_kept`, `group_pred`), `SlotCal` **must** implement explicit `init`, `reset` (on slot release/reuse without reallocating), and `deinit`:

```zig
const std = @import("std");
const Allocator = std.mem.Allocator;
const calib = @import("calib.zig");
const Calibration = calib.Calibration;
const SibCal = calib.SibCal;

/// Proposed per-slot calibration state isolating copy-proposer and DSpark evidence across requests.
pub const SlotCal = struct {
    copy: Calibration,
    dspark: Calibration,
    sib: SibCal = .{},
    rounds: u32 = 0,
    is_sampled: bool = false,

    pub fn init(gpa: Allocator, positions: usize) !SlotCal {
        var copy = try Calibration.init(gpa, positions);
        errdefer copy.deinit(gpa);
        const dspark = try Calibration.init(gpa, positions);
        return .{ .copy = copy, .dspark = dspark };
    }

    /// Zeroes all accumulated per-request evidence while retaining owned slices (called on Depth.reset(slot)).
    pub fn reset(sc: *SlotCal, sampled: bool) void {
        inline for (.{ &sc.copy, &sc.dspark }) |c| {
            @memset(c.kept, 0.0);
            @memset(c.prob, 0.0);
            c.m_kept = @splat(0.0);
            c.m_pred = @splat(0.0);
            c.group_kept = @splat(@splat(0.0));
            c.group_pred = @splat(@splat(0.0));
        }
        sc.sib = .{};
        sc.rounds = 0;
        sc.is_sampled = sampled;
    }

    pub fn deinit(sc: *SlotCal, gpa: Allocator) void {
        sc.copy.deinit(gpa);
        sc.dspark.deinit(gpa);
        sc.* = undefined;
    }
};
```

#### 2. `StagingSlot` & `StagingRing` (`WP-06` — Event-Tracked Non-Blocking Retirement Queue)

Replaces `DevicePool.stage`'s single synchronous buffer (`kv/device.zig:186–195`) with a bounded ring of `4096`-byte aligned (page-aligned for `O_DIRECT` + `cuMemHostRegister`) pinned slots tracked by per-slot `cuda.Event` handles, so NVMe reads overlap with H2D DMA while draining cleanly on error, cancellation, or teardown:

```zig
const std = @import("std");
const cuda = @import("cuda");

/// Proposed single pinned/registered staging buffer retired asynchronously by a CUDA event on DevicePool.io.
pub const StagingSlot = struct {
    bytes: []align(4096) u8,
    ev: cuda.Event,
    in_flight: bool = false,

    /// Waits only if this slot still has an in-flight DMA on `io`, then marks it reusable.
    pub fn waitIfBusy(s: *StagingSlot) !void {
        if (!s.in_flight) return;
        try s.ev.synchronize();
        s.in_flight = false;
    }

    /// Records completion on `io` after submitting H2D/D2H async copies; caller must not touch `bytes` until `waitIfBusy`.
    pub fn arm(s: *StagingSlot, io: cuda.Stream) !void {
        try s.ev.record(io);
        s.in_flight = true;
    }
};

/// Proposed bounded retirement ring; guarantees drain on corruption, cancellation, and DevicePool.deinit.
pub const StagingRing = struct {
    slots: []StagingSlot,
    cursor: usize = 0,

    pub fn acquire(r: *StagingRing) !*StagingSlot {
        const s = &r.slots[r.cursor];
        r.cursor = (r.cursor + 1) % r.slots.len;
        try s.waitIfBusy();
        return s;
    }

    /// Mandatory barrier on restore abort, digest mismatch, or shutdown before freeing or unmapping buffers.
    pub fn drainAll(r: *StagingRing) !void {
        var first_err: ?anyerror = null;
        for (r.slots) |*s| {
            s.waitIfBusy() catch |e| {
                if (first_err == null) first_err = e;
            };
        }
        if (first_err) |e| return e;
    }
};
```

### C.3 Environment Interaction Matrix & Recipe Traps

| Env Variable(s) | Engine Default | Recipe (`scripts/config.sh`) | Interactions, Guards & Traps |
|---|---|---|---|
| `TF_DSV41_PF_4K` ↔ `TF_DSV41_PF_WS_SHARE` | `0` / `0` | `0` / `0` (or `1` in `k-set`) | `PF_4K=1` is **refused** without `TF_DSV41_PF_4K_MEMORY_OK=1` (`serve_knobs.zig:38–41`). **`PF_WS_SHARE=1` is a complete no-op unless `PF_4K=1 && !PF_TBO`** (`forward_prefill.zig:181`: `state(f).k4 and !f.opts.pf_tbo`). Setting `PF_WS_SHARE=1` on 2K prefill does nothing. |
| `TF_DSV41_PF_TBO` ↔ `TF_DSV41_PF_OVERLAP` | `0` / `0` | `0` / `0` (or `2` + `PF_OVERLAP_SITE=1`) | `PF_TBO=1` **requires** `TF_DSV41_BRANCHES=1` and `TF_DSV41_PREFILL=replay` (`serve_knobs_apply.zig:125–127`), doubles round rows (`sched_host.zig:54`), and **disables `PF_OVERLAP`** (`serve_knobs_apply.zig:157`). `PF_TBO_GM_SMS` caps `x3gm` SMs (`0` or `8..48`). |
| `TF_DSV41_ROUND_GRAPH` ↔ `TF_DSV41_GRAPHS_MAX` / `PROGRAMS_MAX` | `0` / `48` / `max(128, 2*GRAPHS_MAX)` | `1` (or `split`/`gate`) / `GRAPHS_MAX` | Under `ROUND_GRAPH=split` (or `1`), each decode `(rows, ctx)` key captures **2** graphs (`part=1` head + `part=2` tail), and `forward_graph.zig:176` doubles cache capacity to **`2 * GRAPHS_MAX`**. Upstream `GRAPHS_MAX=24` / `PROGRAMS_MAX=64` thrashes at `C=4..6` (`96`/`256` holds `~80` live graphs). `ROUND_GRAPH=gate` cuts captures (`130→25`) but regresses `multi.6` (`149.6→144.1 tok/s`) by losing `L0/L1` head overlap with `L14` Engram. |
| `TF_DSV41_PREFILL_DECODE_ROWS` ↔ `TF_DSV41_BATCH_SHORT` ↔ `TF_DSV41_PREFILL_CARRY_S` | `512` / `512` / `0.0` (patch `0157`) | `512` (candidate `1024`) / `512` / optional passthrough | `PREFILL_DECODE_ROWS` caps prefill rows/round beside active writers (`kv/sched.zig:172`); raising `512→1024` cuts 20K `W2` TTFT `-15.9%` (`20.8→17.5 s`) at the cost of writer max pause `0.32→0.55 s`. Prompts with `<= BATCH_SHORT` (`512`) tokens left bypass throttling and run every round (`kv/sched.zig:174`). `PREFILL_CARRY_S` (local patch `0157`, `0..60 s`) carries unpaid fairness debt across back-to-back short prompts so bursts cannot starve decoders. |
| `TF_DSV41_PREFILL_OWE_ALONE` | **`true` (`1`)** (`kv/sched.zig:176`) | Optional passthrough (`config.sh:522`) | **Default mismatch trap:** Zig defaults to `true` (a prompt read while no decoders exist still accrues "phantom debt" repaid when a writer later joins). PR `#341` (`0155`, local `0157`B) fixes `runFinals` billing and supports `PREFILL_OWE_ALONE=0` to eliminate phantom debt. Always log its explicit value in A/B runs. |
| `TF_DSV41_DS_COMPACT` ↔ `R_max = 12` | **`true` (`1`)** (`draft/calib_env.zig:249`) | Default `1` | When `is_sampled && width == 3 && S >= 3`, compacts effective draft depth `W=3 → J=2` (`draft/depth.zig:34,409`). At `S=4`, `4 × (1 + 2) = 12` rows stays at/below the `rowtab` **`R=12 → 13` bucket cliff** (`12 → 16`, `+10–13 ms/rd`), preventing catastrophic verify slowdown. Disabling `DS_COMPACT` without `WP-03` (bucket `14`) pushes `S=4` sampled rounds into the `R=16` bucket. |
| `TF_DSV41_SESSION_REWIND` | **`0` (off)** (`environment_dsv41_rules.zig:103`) | Unset (`0`) | When `1` (requires `PREFILL=replay`), resumes edited prompts inside a longer cached entry via `Store.findInside` at the divergence page boundary, then runs `ced.rewindRows` (`2,672`-row encoder rewind, `sessions_gpu.zig:498–511`). Excludes multimodal/image prompts. |
| **`scripts/config.sh:530–532` Silent Injection Trap** | Engine defaults vary | **Silently injects when unset:**<br>`:530` `TF_DSV41_SESSION_ASYNC=1`<br>`:531` `TF_DSV41_DSPARK_INT4_HEAD=1`<br>`:532` `TF_DSV41_L2PF_EXPERTS=64` | **Critical A/B hygiene trap (`BENCHMARK_REGISTRY.md:38–39,490`):** Launching a "stock `#316`" baseline via this repo's `scripts/config.sh` silently injects all three vars unless explicitly overridden to `0` (or launched from clean `~/pr-v1.6.1/k-base`). Always audit `docker inspect --format '{{json .Config.Env}}' dsv41-1017-exl3-tf` on **both** ranks before every benchmark. |

---

## Appendix D — Copy-Pasteable Build, Test, AOT, Parity & Benchmark Commands + Failure-Mode Playbook

### D.0 Pre-Flight Coordination (`AGENTS.md` ATC Rule)

Before modifying files in an upstream engine worktree, always check ownership and claim locally (never publish public ATC check-ins without explicit human approval):

```bash
atc who zig/kernels/cuda/exl3_block/lin2.cu --json
atc claim --local zig/kernels/cuda/exl3_block/lin2.cu
```

### D.1 Engine-Root Host Tests & Kernel Compilation Audit

Run all `zig build` commands from the **engine root** (where `build.zig` lives, e.g. `/tmp/dsv41-up/eng-fixes4` or `/tmp/dsv41-up/eng-lin2`), **never** from inside `zig/`:

```bash
cd /tmp/dsv41-up/eng-lin2   # or /tmp/dsv41-up/eng-fixes4

# Core host test suite (no GPU required)
zig build test-exl3-cuda-host    # EXL3 loader & CUDA host regressions WITHOUT a GPU (zig/build/cuda.zig:379)
zig build test-sessions          # Session pool, prefix trie, RAM tier, Linux NVMe tier
zig build test-dsv41-kv          # KV layout, sched, carry/ring transactions
zig build test-kv-pool           # Page pool leases, injected failures, paged store
zig build test-dsv41-env-host    # Strict TF_DSV41_* env parser & rules
zig build test-server-cpu        # Full CPU server & lane regressions (~2,800 tests)
zig build test-dsv41-draft       # Runs draft/draft.zig:46 -> cost_table_test.zig, keyed sampling & DSpark host tests
```

> **Important (`test-exl3-cuda-host` limitation):** `test-exl3-cuda-host` validates layouts, launch plans, and bindings **without executing CUDA kernels** (`zig/build/cuda.zig:379`). Kernel edits (`WP-01`, `WP-02`, `WP-07`, `WP-16`, `WP-19`) **must** also pass an on-device parity test (`tools/exact.py` `DRAFTS=0` & `DRAFTS=1` or targeted GPU harness) on the Sparks.

#### Standalone `nvcc` Register / Spill / SMEM Audit (`sm_121` vs `sm_121a`)

Per `zig/Dockerfile:103–113`, `zig/build/dsv41_units.zig`, and `zig/build/cuda_kernels.zig:161–162,371`:
- **`-Dsm=121` (plain `sm_121`):** All EXL3 units (`dsv41_linear`, `dsv41_lin2`, `dsv41_x3ld`, `dsv41_x3ld_epi`, `dsv41_x3gm`, `dsv41_dense3`, `dsv41_attn`, `dsv41_topk`, `tp_mailbox.fatbin`).
- **`sm_121a` (`arch_specific = true`):** Only block-scaled / arch-accelerated FP8/NVFP4/MXFP4 units: `dsv41_rel`, `dsv41_rel_ex`, `dsv41_rel_glue` (`dsv41_units.zig:41–44`), plus `ck_lane` and `ck_experts` (`cuda_kernels.zig:161–162`). The Zig build automatically promotes `121 → 121a` for `arch_specific` units when invoked with `-Dsm=121`.

```bash
# Audit register count, 0 spill bytes, and static+dynamic SMEM <= 101,376 B on GB10:
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_121 --ptxas-options=-v -c \
  zig/kernels/cuda/exl3_block/lin2.cu -o /tmp/lin2.o

nvcc -O3 -std=c++17 -arch=sm_121 --ptxas-options=-v -c \
  zig/kernels/cuda/exl3_block/x3ld_epi.cu -o /tmp/x3ld_epi.o

# For release_fp8 / MXFP4 / block-scaled MMA units only:
nvcc -O3 -std=c++17 --fmad=false --ftz=false -arch=sm_121a --ptxas-options=-v -c \
  zig/kernels/cuda/deepseek_v41/release_experts.cu -o /tmp/release_experts.o
```

Verify in `--ptxas-options=-v` output: **`0 bytes spill stores, 0 bytes spill loads`**, register count fits `__launch_bounds__` (`<= 168` for `(128, 3)`, `<= 255` for `(128, 2)`), and **`static + dynamic SMEM <= 101,376 B`**.

### D.2 Recipe-Root Verification

From `../DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`:

```bash
python3 -I scripts/test_scripts.py
DRY_RUN=1 ./start.sh
```

### D.3 Build, 134/134 AOT Verification & Delta Ship (`build-host`)

On `build-host` (`~/dsv41-pr3/`, per `/tmp/dsv41-up/ai_build_queue.sh`):

```bash
cd ~/dsv41-pr3

# 1. Build candidate container image (emits hash $H and "BUILT")
NAME=lin2v2
bash ./build1.sh "$NAME" | tee "$NAME.out"
H=$(awk '{print $2; exit}' "$NAME.out")
T="tensorfold-dsv41:dsv41-mul1-tp2-$H"

# 2. Verify 134/134 AOT kernel coverage (both lines must report "missing 0 ")
bash ./needs3.sh "$NAME" "$T"
cat "aot/cover-$NAME.txt"
test "$(grep -c 'missing 0 ' "aot/cover-$NAME.txt")" -eq 2

# 3. Create delta tarball against stock v1.6.1 and ship to both DGX Sparks
( cd ~/dsv41-stock-v1.6.1 && docker save "$T" | python3 -I delta.py ) > "$NAME.tar" 2> "$NAME.delta.log"
for t in <spark0-ip> <spark1-ip>; do
  scp -q -l 200000 "$NAME.tar" "$t:/tmp/$NAME.tar"
done
ssh <spark0-ip> "echo $H > ~/pr-v1.6.1/img-$NAME.tag"
```

### D.4 On-Spark Parity, Correctness & ABBA Benchmark Commands

Cross-reference **`docs/research/BENCHMARK_REGISTRY.md`** (§1.1 non-comparability rules, §2.2 `collect_hw_profile.sh`, §2.3 canonical gates & ABBA runs). Always capture pre/post hardware telemetry on **both** Sparks (`<spark0-ip>` head, `<spark1-ip>` worker) and wait `sleep 2` between gate checks and timed benchmark legs so trailing requests never trigger `foreign > 0`.

```bash
# 0. Capture pre-run hardware & software provenance on BOTH Sparks (BENCHMARK_REGISTRY.md §2.2)
bash collect_hw_profile.sh --phase pre --out /tmp/bench-run --hw-id HW-2026-12-25-SPARK01

# 1. Bit-exactness gate — DRAFTS=0 (note: --drafts labels only; restart cluster with DRAFTS=0 ./start.sh)
python3 -I tools/exact.py record  --out /tmp/exact-base-d0.json --label base-d0 --drafts off --url http://127.0.0.1:8888
python3 -I tools/exact.py record  --out /tmp/exact-cand-d0.json --label cand-d0 --drafts off --like /tmp/exact-base-d0.json --url http://127.0.0.1:8888
python3 -I tools/exact.py compare /tmp/exact-base-d0.json /tmp/exact-cand-d0.json

# 2. Bit-exactness gate — DRAFTS=1 (restart cluster with DRAFTS=1 ./start.sh; confirm identical calibConfigId!)
python3 -I tools/exact.py record  --out /tmp/exact-base-d1.json --label base-d1 --drafts on --url http://127.0.0.1:8888
python3 -I tools/exact.py record  --out /tmp/exact-cand-d1.json --label cand-d1 --drafts on --like /tmp/exact-base-d1.json --url http://127.0.0.1:8888
python3 -I tools/exact.py compare /tmp/exact-base-d1.json /tmp/exact-cand-d1.json

# 3. End-to-end multimodal / concurrency / greedy parity gate
python3 -I tools/validate.py http://127.0.0.1:8888 --save /tmp/validate-d0.json
python3 -I tools/validate.py http://127.0.0.1:8888 --compare /tmp/validate-d0.json

# 4. Typed JSON-array tool-call schema check
python3 -I tools/toolcheck.py

# 5. ~195K needle-in-a-haystack + mandatory MemAvailable >= 5.5 GiB check on BOTH ranks
python3 -I tools/needle.py post-gate 248000
grep -E 'MemAvailable' /proc/meminfo
ssh <spark1-ip> "grep -E 'MemAvailable' /proc/meminfo"

# 6. Interleaved 4-start ABBA benchmark (a1 -> b1 -> b2 -> a2; always pass --container and --peer-shell)
sleep 2
python3 -I tools/ab_bench.py run \
  --url http://127.0.0.1:8888 \
  --label a1 \
  --container dsv41-1017-exl3-tf \
  --peer-shell "ssh <spark1-ip>" \
  --workloads W1,W2,W3,W6,W8 \
  --out /tmp/ab-run/a1.json

python3 -I tools/ab_bench.py compare \
  --a /tmp/ab-run/a1.json /tmp/ab-run/a2.json \
  --b /tmp/ab-run/b1.json /tmp/ab-run/b2.json \
  --json /tmp/ab-run/compare.json

# 7. Phase & per-window profiling (diagnostics only — never leave on for headline ABBA!)
TF_DSV41_PHASES=1 TF_DSV41_WIN_PROF=1 ./start.sh

# 8. Capture post-run hardware telemetry
bash collect_hw_profile.sh --phase post --out /tmp/bench-run --hw-id HW-2026-12-25-SPARK01
```

### D.5 Symptom → First-Checks Failure-Mode Playbook

| Symptom | Likely Root Causes | Immediate First Checks |
|---|---|---|
| **Kernel refused at boot or `CUDA_ERROR_INVALID_VALUE` at launch** | `static + dynamic SMEM > 101,376 B` on GB10 (`sm_121`); missing `allowDynamicShared()` opt-in above `48 KiB` (`exl3_block_dense.zig:289`); wrong SM arch (`sm_121` vs `sm_121a`) | 1. Distinguish stock `#316`'s **7 known `GM_GU3` boot refusals** (`K2 ∈ {3,4,5,6,7,8,10}`, `107.5–129.0 KiB`, `rank0.log:33–39`) from any **new** refused symbol.<br>2. Run `nvcc --ptxas-options=-v` to check static SMEM + add runtime `dynSMEM`.<br>3. Confirm `allowDynamicShared()` is called when `dynSMEM > 49,152 B` and `dsv41_units.zig` sets `.arch_specific = true` only for `sm_121a` units. |
| **Parity drift (`exact.py` `< 23/23`)** | **If `DRAFTS=0` drifts:** broken ascending-`k` MMA order, warp/split reduction order, `--fmad=true` on a `--fmad=false` unit, stale/raced `counters` or `ticket`, missing PTX `fence.acq_rel.gpu` (`x3ld_epi.cu:226` `MODE=0`!), or `PF_MOE_FP8=1`.<br>**If `DRAFTS=1`-only drifts:** cross-request `Depth.cal` leakage, mismatched `calibConfigId`, or `drafts` window/tree commit bug. | 1. Run `DRAFTS=0` first to isolate target math from drafter state.<br>2. Enable per-layer hash trace (`test-dsv41-layer-hash-host` / `layer_hash`) to locate the **first differing layer**.<br>3. Check `counters` sizing (`4 * (N/128)` for `M <= 64`, `pass_idx = (base_m >> 4) + pass`) and `ticket` zeroing + acquire/release fences.<br>4. For `DRAFTS=1`-only drift, compare `/cache/calib/calib-*.json` `meta.shape.id` (`calibConfigId`) and isolate single-workload runs (`WP-04`). |
| **Restore hang or session timeout** | Leaked `StagingSlot` (`in_flight` never cleared), unrecorded/unwaited `cuda.Event`, TP rank verdict mismatch (rank 0 vs rank 1 disagree on hit/rewind/corrupt), or `jobs.Runner` blocked behind a multi-GB `.park` write | 1. Check both `rank0.log` and `rank1.log` for divergent restore/rewind verdicts or `Sessions.findInside` hits.<br>2. Audit `StagingSlot.arm` / `waitIfBusy` / `drainAll` on early-return error paths (`disk.zig`, `kv/device.zig`).<br>3. Check `jobs.Runner` queue depth and whether a `.park` job is holding the I/O worker (`PRE-1C` / `WP-18`). |
| **Slower despite fewer DRAM bytes read** | Register spilling (`> 0 bytes spill`), CTAs/SM occupancy drop (`__launch_bounds__(128, 3)` vs `MINB=2`), L2 thrashing (missing `st_f4_evict_last` / `discard.global.L2` or wrong `x/z` grid swizzle), CUDA graph eviction (`GRAPHS_MAX` too low), or `rowtab` bucket jump (`R=12→13`) | 1. Check `nvcc --ptxas-options=-v` for `spill stores/loads` and registers/thread.<br>2. Run with `TF_DSV41_PHASES=1 TF_DSV41_WIN_PROF=1` to separate `prep`/`stage`/`launch`/`keep` and check `b.stats.captures` / `eager` counts.<br>3. Verify `docker inspect` env on both ranks for silent `scripts/config.sh:530–532` overrides (`L2PF_EXPERTS`, `DSPARK_INT4_HEAD`, `SESSION_ASYNC`). |
| **Asymmetric single-rank slowdown** | ConnectX-7 port down/degraded or RoCE PFC/ECN/OOB drops; asymmetric NVMe free space/TRIM state; thermal/power throttling on one Spark; skewed Engram NVMe miss wait | 1. Run `ibstat` and `ethtool -S <ifname> \| grep -E 'rx_out_of_buffer\|pause\|pfc\|cnp\|retrans'` on both ranks (note `HW-2026-12-25-SPARK01` uses R0 Port 1 + R1 Port 2 at `200 GbE`).<br>2. Compare `nvidia-smi` clocks/temps/throttle reasons and `df -BG / "$SESSIONS_DIR"` across both Sparks.<br>3. Check `PHASES=1` `engram.wait` per rank (`rank0.log` vs `rank1.log`). |
| **TLC NVMe write cliff (`4.5 GB/s → 35–150 MB/s`)** | Orphaned `<compat>/rank*` session directories filled `/` near `100%`, exhausting Phison `PS5027-E27T` SLC cache and all trimmed blocks (`HW-2026-12-22-SPARK01-SSD-FULL`) | 1. Run `df -BG / "$SESSIONS_DIR"` and `du -sh "$SESSIONS_DIR"/*` on **both** ranks immediately.<br>2. Prune stale `<compat>/rank*` dirs (keep `<= 2`, `SESSION_DISK_KEEP=2` / `session_cache_check`), then run **`sudo fstrim -v /`** on both Sparks.<br>3. Set `TF_DSV41_SESSION_DISK_FLOOR_GIB` (PR `#341` `0152`) and verify `fstrim.timer` is enabled (`BENCHMARK_REGISTRY.md §3.3`). |
