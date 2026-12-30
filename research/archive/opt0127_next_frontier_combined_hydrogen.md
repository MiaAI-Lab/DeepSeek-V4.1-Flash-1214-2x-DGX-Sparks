> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `opt0127_next_frontier` Cross-Family Synthesis & Adjudication (`0127` / `04a31aff438b`)

**Adjudicator:** `google.gemini-4-hydrogen` | **Swarm Coverage:** 8 / 9 models completed (`gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-helium`, `grok-4.7`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra`; `bedrock.amazon-ergo-1.0` unavailable) | **Target System:** 2× NVIDIA DGX Spark (`DeepSeek-V4.1-Flash-1214`, live image `tensorfold-dsv41:dsv41-mul1-tp2-04a31aff438b`, GB10 clocks **LOCKED/untouched**)

Every claim below was cross-checked directly against `/tmp/tf1214-src/zig/`, `scripts/config.sh`, `scripts/local.sh.c1-example`, `scripts/prepare.sh`, `scripts/generate_assets.sh`, `start.sh`, `tools/bench.py`, `tools/smoothness.py`, and the archived profile JSONs/logs.

---

## 1. Consensus High-ROI Actions & Verified Findings Across Models

### 1A. Critical Corrections to `0127` Understanding

1. **`LIN2_CLUSTER=1` Runs on `M=1..16` (Not Just `R=17..32`) and Caused the `R=16` / `slot` / Multi-Slot Regressions (`8/8` Consensus)**
   - `docs/research/2026-12-20_opt0127_tp2_fixes_and_validation.md:20,28-30` characterizes `LIN2_CLUSTER=1` as an `R=17..32` DSMEM split-K optimization and claims the *"All-time lowest calibration across the curve."*
   - **Source truth:** `clusterSplits()` (`/tmp/tf1214-src/zig/src/cuda/exl3_block_lin2.zig:32-38`) returns `SK ∈ [2, 8]` for **`1 <= m <= 32`**, and `lanesLinearRaw()` (`/tmp/tf1214-src/zig/src/cuda/exl3_block_dense.zig:422-434`) dispatches `lanesc_kernel` whenever `!two or (l2.mode.lanes and width_ok)` (`twoTile(M)` is `17..32` at `exl3_block_lin2.zig:57-59`). Thus **all `M=1..16` aligned split-K launches** (notably `xGroup` `wq_a+wkv` with `SK=2, WK=8` at `block.zig:508-515`) route into `lanesc_kernel<..., T=1>`, losing `dense3.cu`'s single-pass `lanesRedSmem` epilogue (`exl3_block_dense.zig:318-321`) and adding two `cl.sync()` barriers before `pdl_trigger()` (`lin2.cu:455,466-467`).
   - **Calibration reconstruction (`calib-0126-exp2-a74c9da701dde3c1.json` → `calib-0127-50fbe62fd21c559a.json`):** `calib_measure.zig:392-403` sets `slot = max(0, T(4+4) - V[8])` and subtracts `slot * (ceil(b/16) - 1)` from `b ∈ {24, 32, 48, 64}`. Undoing that subtraction reverses `0127`'s apparent wide-bucket wins:

| Calibration Bucket | Exp 2 Reported | `0127` Reported | Raw Multi-Slot Mult | Exp 2 Physical | **`0127` Physical** | **Physical Δ (`0127` vs Exp 2)** |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `verify[0]` (`R=1`) | 21.846 ms | 21.824 ms | 0 | 21.846 ms | 21.824 ms | **-0.022 ms** |
| `verify[2..3]` (`R=3 / 4`) | 29.565 / 33.194 | 29.916 / 33.649 | 0 | 29.565 / 33.194 | 29.916 / 33.649 | **+0.351 / +0.455 ms** |
| `verify[15]` (`R=16`) | 59.348 ms | 61.174 ms | 0 | 59.348 ms | 61.174 ms | **+1.826 ms (+3.08%)** |
| `verify_multi[1][10]` (`S2 R=11`) | 59.887 ms | 61.127 ms | — | 59.887 ms | 61.127 ms | **+1.240 ms** |
| `slot` (`4+4 - V[8]`) | 5.572 ms | 6.074 ms | — | `4+4 = 47.814` | `4+4 = 48.303` | **+0.502 ms (`+0.489` raw)** |
| `verify[23]` (`R=24`) | 82.191 ms | 82.255 ms | +1×slot | 87.763 ms | 88.329 ms | **+0.566 ms** |
| `verify[31]` (`R=32`) | 101.541 ms | 101.199 ms | +1×slot | 107.113 ms | 107.273 ms | **+0.160 ms** |
| `verify[47]` (`R=48`) | 143.242 ms | 142.261 ms | +2×slot | 154.386 ms | 154.409 ms | **+0.023 ms** |
| `verify[63]` (`R=64`) | 185.403 ms | 184.550 ms | +3×slot | 202.119 ms | 202.772 ms | **+0.653 ms** |

   *(Minor receipt correction noted by Helium: `opt0127:30` quotes Stock `R=32/48` as `108.5/151.0 ms`, whereas `calib-stock-38b747bc5bd654fd.json:34,50` records `113.103 / 149.922 ms`.)*

2. **`engram.wait` (`1.402 ms/call`) Is ~81.7% Host-GPU Sync & Prefill Staging, Not NVMe I/O (`8/8` Consensus)**
   - In `docs/research/profiles/2026-12-20_phases_exp1.json:1` (captured on **Exp 1**, pre-`KV_SPLIT=0` and pre-`bulk_limit=256`), `engram.wait` totals `6,281.93 ms` (`4,482` calls), but actual `io_uring` read wait (`engram.wait_ms`, `engram_rows_linux.zig:284-291`) is only **`1,151.25 ms` (`0.257 ms/call`)**. The remaining **`5,130.68 ms` (`81.7%`)** comes from `forward_engram.zig:64,98-100` timing both ungated prefill `fillEngramRows` and `Gate.arm` (`engram_gate.zig:259-276`), where `syncGatedEnd` (`engram_gate_fwd.zig:70-73`) executes `4,352` synchronous `f.gated_end.synchronize()` waits on the prior target window's end (`batch.zig:320`, `forward.zig:342,367`), plus `g.wait(prev)` and CPU LUT expansion (`engram_rows_linux.zig:300-304`).

3. **Serving vs. Exp 2 Is Mixed & `single_hca_bytes=16384` Is Unisolated (`7/8` Consensus)**
   - Versus Stock (`int0121`), `0127` is a large win (`C4 top_k=20` `+23.7%`, `multi.4` `+7.8%`, `prefill.64k` `+9.7%`). Versus **Exp 2** (`docs/research/2026-12-20_exp1_exp2_tuning_and_tp2_research.md:55-64`), `0127` improved warmed sampled `C4 top_k=20` (`144.51 -> 157.59 tok/s`) and `C4 top_p` (`146.75 -> 149.99`), while dipping on `multi.4` (`134.55 -> 132.71`), `prefill.64k` (`3284.5 -> 3261.0`), `C1 top_k=20` (`67.36 -> 65.09`), and `C4` TTFT (`617/614 -> 793/797 ms`). `single_hca_bytes=16384` (`roce_guard.zig:13`, `mailbox_ce.cuh:428`) only touches `<=16 KiB` (`R=1` `~10 KiB`, `-0.022 ms`) and leaves `R>=2` (`>=20 KiB`) dual-rail; Carbon also notes `R=2` `engram_rows` (`12,288 B`) drops from dual-rail to single-rail.

---

### 1B. Zero-Rebuild Config & OS Tests on Live `.int0127`

*(Starting headroom: `5.9 GiB` Rank 0 / `5.0 GiB` Rank 1 post-benchmark free; guardrail `>= 3.5 GiB` free on Rank 1 per `FLOOR_GIB=3.5` at `scripts/config.sh:257`.)*

| Rank | Knobs / OS Action | RAM Cost (vs `5.9 / 5.0 GiB`) | Expected Gain | Model Support |
| :-: | --- | --- | --- | --- |
| **1** | `LIN2_CLUSTER=0` (paired ABBA + `CALIB=measure`, `scripts/config.sh:198,463`) | `0 B` | `-1.0..1.83 ms` at `R=16`, `-0.35..0.50 ms` `slot`, `+1.5..3%` `multi.4`/`C1` | **8/8** |
| **2** | Grace IRQ & P-core isolation (`nvme0q20`, `mlx5_comp19` off CPUs `15, 19`; pin `EngramGate.loop` to P-core `17`/`18`) | `0 B` | Eliminates `20–50 µs` C2C proxy preemption & p99 tail jitter | **7/8** *(all except Terra)* |
| **3** | `DSPARK_NARROW=0` (+ `DSPARK_FORCE_W=5` for `C=1`, `scripts/config.sh:161,602`) & separately `LOOKUP_MIN=3` (`:230`) | `0 B` | `+3–6%` `C=1` code/thinking (`W=5` costs only `+0.381 ms` vs `W=3` at `calib-0127:71,77`) | **6/8** *(Carbon, Hydrogen, Neon, Helium, Grok, Terra)* |
| **4** | `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1` (`scripts/config.sh:179-182,450-451,526`) vs `TF_DSV41_PF_TBO=1 TF_DSV41_PF_TBO_GM_SMS=24` (`:559`) | `~40 MiB` (`PF_OVERLAP=2`); `PF_WS_SHARE=1` neutral | `+4–12%` prefill tok/s (`3.26k -> 3.40–3.65k`), lower 64K TTFT | **4/8** *(Carbon, Hydrogen, Neon, Helium)* |
| **5** | `GRAPHS_MAX=48` (`-> 96`) (`scripts/config.sh:111`, overriding engine default `48` at `graphs.zig:30`) | `~0.12–0.75 GiB/rank` (auto-sheds at `GRAPH_FLOOR_GIB=3.5`) | Eliminates graph LRU evictions (`captures=76` vs `builds=36` in `phases_exp1.json:1`) | **3/8** *(Carbon, Neon, Helium)* |
| **6** | Decode/RoCE/L2PF sweep: `ATTN_SPLIT_ROWS=4` (`block_index.zig:58`), `ROCE_BLOCKS=8` (`config.sh:619`), `DEPTH_HOST_MS=0.10` (`:203`), `DS_L2PF_MASK=8` / `L2PF=0` (`:144,604`), `TF_CUDA_SCHED=spin` (`dev_arena.zig:12`) | `0 B` (`L2PF=0` frees small table buffers) | `-0.4..1.4 ms/round` (`+1–5%` `C=1..4` decode) | **3/8** *(Hydrogen, Neon, Helium)* |
| **7** | Mixed-load scheduler: `PREFILL_DECODE_ROWS=256` & `PREFILL_OLDEST_PCT=25` (`scripts/config.sh:132,134`; `kv/sched.zig:172-191,527-546`) | `0 B` | `>=20%` lower decode p99 token gap under concurrent cold prefill | **2/8** *(Sol, Astra)* |
| **8** | `DSPARK_W1=1` / `DSPARK_W2=1` (`scripts/config.sh:600-601`, `dspark_slots.zig:730-769`) | `<100 MiB` | `+2–4%` `C=4..6` | **2/8** *(Hydrogen, Neon)* |
| **9** | `VISION_EMBED_CACHE_MIB=64..128` (`scripts/config.sh:243`, `start.sh:131,156`) *(VLM workloads only)* | `64–128 MiB` on sidecar rank (Rank 0 by default) | `>=20%` lower repeat-image TTFT | **2/8** *(Terra, Sol)* |

---

### 1C. Unmeasured Benchmark Regimes / Coverage Gaps

Every model (`8/8`) flagged that `0127` validation covers only `<=64K`, `<=4` streams, `thinking=False`, `temperature=0` (`tools/bench.py:16,360-366`), and text-only runs:
1. **`128K / 256K` (and `512K`) Long-Context Prefill, Decode & Needle under `KV_SPLIT=0` (`8/8`):** Dynamic `index_k` scans (`30–121 MB/round`), `nk > 184,320` Triton `dtopk` fallback (`block_index.zig:11-12`), and `256 MiB` `stream_topk` scratch (`longpf.zig:11,26`) are untested against Rank 1's `5.0 GiB` margin (`FLOOR_GIB=3.5`).
2. **Sustained `C=6` (`7/8`):** `calib-0127:197` logged `shape.slots = 6`, yet `verify_multi` caps at `S=4` (`costs.zig:7`) and `S=5..6` prices with inflated `slot = 6.074 ms`; no `multi.6` throughput or RAM receipt exists.
3. **Mixed Prefill + Decode Smoothness (`4/8`) & Concurrent Vision + `C4` (`7/8`):** `tools/smoothness.py:7-10` (`interrupted_c2`/`c3`) and concurrent ViT (`tools/vision/vision_encoder.py:147`, `--gpus all --memory=6g` on Rank 0) + `C4` decode remain unmeasured.
4. **Multi-Turn `--thinking` + `saveTurn` & Fixed-Salt Paired ABBA (`8/8`):** `bench.py:16` forces `--thinking` off while `bench_ds41.py` runs single-rep random-salt sampling (`±5–9%` stochastic noise). Paired `--salt` multi-rep ABBA runs + explicit `/metrics` `mtp_accepted_total / mtp_drafted_total` deltas are required.

---

### 1D. Highest-ROI `0128`+ Engine / Kernel Builds

**Tier 1 — Small Surgical Fixes (Low Risk, High Determinism):**
1. **Fix `LIN2_CLUSTER` `M`-Gate & `dense3` `M=13..16` Cliff (`5/8`: Carbon, Hydrogen, Neon, Helium, Astra + Sol diagnostics):** Gate `clusterSplits` (`exl3_block_lin2.zig:33-38`) or `lanesLinearRaw` (`exl3_block_dense.zig:423`) to `twoTile(M)` (`M=17..32`) or winning `(M, SK)` cells; pass `has_hi = (R > 8)` in `lin2.cu:392,401` (`dense3.cu:171`); add `allowDynamicShared(48 * 1024)` to `Lin2.resolve` (`exl3_block_lin2.zig:79-82`); extend `dense3.cu:217` / `exl3_block_dense.zig:289,318` single-pass SMEM to `RH=16` (`64 KiB <= 101,376 B` on `sm_121`); add bucket `14` (`rowtab.zig:5`) and measure `V[S, 13..15]` + greedy `S2..6` directly (`calib_gpu.zig:293,469`). *Expected:* `-1.83 ms` at `R=16`, `-2..5 ms` at `R=13..15`, `+4–8%` `C=4..6`.
2. **Eliminate `Gate.arm` Target-Window Stall + Vectorize/Parallelize Engram (`7/8`: Carbon, Hydrogen, Neon, Helium, Grok, Terra, Astra):** Move `gatedEnd()` (`batch.zig:320`, `forward.zig:342,367`) from window end (`L39`+head) to immediately after `L14`'s `gateCopy` (and index `ctl_want` by `seq & 1` at `engram_gate.cu:29` if overlapping round `N-2`); issue `L1` and `L14` NVMe reads concurrently in `Gate.run` (`engram_gate.zig:447-460`) before `rows()`; switch prefill `engram_host.zig:152-159` to `shardIndexAll()`. *Expected:* `-0.8..1.2 ms/round` decode + faster prefill read-ahead (`0 B` RAM).3. **Safe Turn-End `saveTurn` under `PREFILL_MODE=replay` (`3/8`: Carbon, Hydrogen, Helium) + `denseGb10Enabled()` `k2` Fix & `STAGES=2` `x3gm` Refit (`2/8`: Carbon, Hydrogen):** Run `encoderLayers(0..19) + glue.ced_stash` once at turn finish (`batch.zig:423-429`, `target.zig:851`); drop `block.zig:503`'s `k2 != 10` filter so `K2 ∈ {4,6,12}` use GB10 `48`-SM `dense.plan`; refit `STAGES=2` for the 7 refused `x3gm` kernels (`107.5–129 KiB > 101,376 B` at `rank0.log:33-39`); relax `server/cli.zig:269` for `TF_DSV41_VISION_ADDR` so Rank-0 `--vision-image-cache-mib` works cleanly.
4. **Single-Pass Prompt Render/Tokenization (`3/8`: Neon, Terra, Sol):** Collapse 4–5 full `renderDeepseek` + BPE passes (`server/prompt.zig:295-311`) into one provenance-preserving pass (`>=2×` prompt-prep CPU speedup).

**Tier 2 — Heavier TP=2 Prototypes (Gated by Standalone `tf-tp-test`):**
5. **`K=2` Direct-RDMA `x3ld_epi.down -> Half-Polling mhc_cuda` (`6/8`) + 2-Wave `sk=2` `wo_b` (`2/8`) + `192/192` Sharded `router_gemv` Before `shared_expert` (`3/8`):** Deletes up to `86` `tp_roce` launches & `160+` LPDDR5X staging copies (`-1.2..2.2 ms/round`, Go gate `>=0.70 ms` at `R=3..4` in `tf-tp-test`, `0`-bit greedy diff) plus `-0.45..0.85 ms/round` from sharding `[384, 5120]` BF16 `router_gemv` (`157.29 MB/round`, `block_moe.zig:201-212`) overlapped behind `shared_expert`.

---

## 2. Unique Single-Model Gems Worth Preserving

All gems below were verified directly in source:

1. **`GRAPHS_MAX=24` Halving Engine Default `48` → Live CUDA Graph Evictions (`Carbon, Neon`):** `scripts/config.sh:111` overrides `graphs.zig:30` / `environment_deepseek.zig:45` (`48`) down to `24`. Under `ROUND_GRAPH=1`, the split head/tail cache holds `2 * 24 = 48` graphs (`forward_graph.zig:176`), yet `phases_exp1.json:1` built `builds=36` programs (`72` split graphs needed) and hit `captures=76` (eviction + 2-rank `Agreement` + `cuGraphInstantiate` stalls). Raising `GRAPHS_MAX=48..96` (`~12–16 MiB` per split pair at `rank0.log:150-173`) eliminates churn.
2. **`lin2.cu:392,401` Hardcoding `has_hi = true` + Missing `allowDynamicShared` (`Carbon`, `Neon`):** `dense3.cu:169-179` defines a 5-arg `load_a` wrapper that forces `has_hi=true`; `lin2.cu:392,401` calls that 5-arg wrapper, firing **2× dead `x1` `ld_evict_last32` loads on `R<=8`**. Separately, `Lin2.resolve` (`exl3_block_lin2.zig:79-82`) omits `allowDynamicShared(48 * 1024)` on `lanesc` (unlike `dense3` at `exl3_block_dense.zig:278`).
3. **`engram_gate.cu:29` Single Scalar `ctl[0]` Trap (`Carbon`):** `engram_gate.cu:29` reads `ld_acquire_sys(ctl)` (`ctl[0]` = `ctl_want`). While `staging` is parity-2 (`engram_gate.zig:70,199-201`), moving `gatedEnd()` post-`L14` and relaxing `syncGatedEnd` to round `N-2` (`Neon`) would let `arm(N+1)` overwrite `ctl[0]` before `N`'s `gateCopy` executes unless `ctl_want` is parity-indexed `(seq & 1)` (or `syncGatedEnd` still syncs `N-1`'s `L14`, which already finishes ~25 layers early).
4. **`DEPTH_HOST_MS=0.5` Over-Pricing by 19× & `DS_L2PF_MASK=15` Override (`Neon`):** `scripts/config.sh:203,532` adds `0.5 ms` (`draft/depth.zig:311`) vs `0.026 ms` measured (`phases_exp1.json:1`), biasing depth selection. Meanwhile `scripts/config.sh:604` forces `DS_L2PF_MASK=15` over engine default `8` (`HEAD` only, `block.zig:87`).
5. **Greedy `S4/R8` (`60.451 ms`) vs Sampled `S4/R8` (`49.520 ms`) Pricing Skew (`Astra`):** `draft/costs.zig:6-14,74-89` prices greedy via `verify[7] + 3*slot = 42.229 + 3*6.074 = 60.451 ms` vs measured sampled `verify_multi[3][7] = 49.520 ms` (`calib-0127:10,69,183`), distorting greedy multi-stream depth choices.
6. **`ATTN_SPLIT_ROWS=4`, `TF_CUDA_SCHED=spin`, & `240` Unnecessary `kGather` DRAM Copies (`Hydrogen`):** Raising `ATTN_SPLIT_ROWS` from `2` (`block_index.zig:58`) to `4` enables `ATTN_SPLIT=4` on modal `R=3, 4` (`56.8%` of rounds at `rank0.log:154`). `TF_CUDA_SCHED=spin` (`dev_arena.zig:12-26`) cuts host wait latency on `greedy`/`gatedEnd`. On GB10's unified LPDDR5X, `kGather` (`mailbox_ce.cuh:397,423,465`) runs `3` `copy_any` passes × `80` layers (`240` copies/round), avoidable via direct-MR registration + `kExchange`/direct `mhc_cuda` reads.
7. **Aligned-Extent `O_DIRECT` Victim Cache (`Sol`) & Zero-Copy GPU-Decompressed Engram (`Carbon`):** `engram_io.zig:573-604` merges aligned sector extents into page-aligned `buf` (`O_DIRECT`) then frees `buf` after copying only requested records; a `64 MiB/rank` extent victim cache (`Sol`) or `cuMemHostRegister(DEVICEMAP)` of `t.recs` (`276.8 MB/rank`) with `sm_121` E4M3→BF16 decompression (`Carbon`) removes host staging/LUT copies.

---

## 3. Unresolved Contradictions & Disagreements Adjudicated

1. **`PF_4K=1` + `GM_GU2=1` Zero-Rebuild vs. `./scripts/prepare.sh` AOT Cubins:**
   - *Conflict:* Carbon/Hydrogen/Neon grouped `PF_4K=1` (+ `GM_GU2=1`) with zero-rebuild tests; Helium/Terra flagged it requires `./scripts/prepare.sh`.
   - *Adjudication:* `PF_4K=1` needs **no Docker rebuild** (`image_hash()` unchanged), **but** changes `prepared_state()` (`prefill_rows=4096`, `scripts/config.sh:671-673`) and requires `./scripts/prepare.sh` / `generate_assets.sh:87` to compile 4K Triton AOT cubins (`scripts/local.sh.c1-example:5,68`). Moreover, `gm2pf.zig:21-26` (`gu2_rows = 4096`) proves **`GM_GU2=1` is a no-op unless `PF_4K=1` is active**! Conversely, `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1` is 100% zero-prepare. *(Note: Neon's `PF_OVERLAP=1 PF_OVERLAP_SITE=1` is rejected with `BadKnob` by `serve_knobs_apply.zig:113`, which requires `PF_OVERLAP=2..8`.)*
2. **`KV_SKIP_CLEAN_SYNC=1` & `L2PF_PACE_GBPS` Knob Validity:**
   - *Adjudication:* Hydrogen listed `KV_SKIP_CLEAN_SYNC=1` as untested, but **`scripts/config.sh:189,457` already sets `KV_SKIP_CLEAN_SYNC=1` by default** on `.int0127`. Meanwhile, `L2PF_PACE_GBPS=220` **is** valid (`serve_knobs_apply.zig:67-68` propagates it before `l2pf.zig:37` checks it).
3. **`ENGRAM_CACHE` Expansion (`786K/1048K`) vs. `WIN_PROF=1` + Sync Fix First:**
   - *Adjudication:* Helium/Sol propose raising `ENGRAM_CACHE` (`+0.2–0.4 GiB/rank`), while Grok/Terra/Astra/Carbon/Neon/Hydrogen note `81.7%` of Exp 1's `engram.wait` was `Gate.arm` sync/staging and `0127` already landed `bulk_limit=256`. **Measure `0127` with `PHASES=1 WIN_PROF=1` first** before spending Rank 1 RAM.
4. **Global `LIN2_CLUSTER=0` vs. Shape-Gated `twoTile(M)` / `(M, SK)`:**
   - *Adjudication:* Grok/Astra/Sol note `R=10` (`49.15 -> 47.94 ms`) and `R=12` (`51.66 -> 51.32 ms`) improved in `0127`. Use `LIN2_CLUSTER=0` ABBA as a zero-rebuild diagnostic; in `0128`, restrict `lanesc` to `twoTile(M)` (`M=17..32`) or winning `(M, SK)` shapes rather than keeping `M=1..16` unconditionally in `lanesc`.
5. **`VISION_EMBED_CACHE_MIB` Rank Placement:**
   - *Adjudication:* Terra assumed Rank 1 RAM; `scripts/config.sh:235` (`VISION_ON_WORKER=0`) and `start.sh:120-165` prove the sidecar runs on **Rank 0** by default.
6. **`512K` Context vs. `MAX_TOKENS=262144` & `C=6` vs. `PARALLEL=4`:**
   - *Adjudication:* `MAX_TOKENS=262144` (`scripts/config.sh:100`) caps default reply length, not `CONTEXT=1048576` (`bench.py:247` sends `max_tokens=64` for needles), so `512K` prompts *are* dispatchable if `POOL_TOKENS=1572864` (`KV_SPLIT=0`) clears `FLOOR_GIB=3.5`. For `C=6`, `calib-0127:197` shows `slots = 6`, whereas `scripts/config.sh:99` defaults `PARALLEL=4`; confirm `slots == 6` in `/health` before running `--streams 6`.
7. **`0.52` Acceptance Claim:**
   - *Adjudication:* Unverified (`0126_metrics.txt:64-67` had `0.690`, `bench.py:107-110` grabs first matching key). Gate on `/metrics` `mtp_accepted_total / mtp_drafted_total` deltas.
8. **`gatedEnd()` Layer `39` vs. `42` & Grace E-Core vs. P-Core IRQ Placement:**
   - *Adjudication:* Backbone is `L0..L39` + head (`fixtures/config.json:41`, `forward.zig:206`), not `L42` (`40` backbone + `3` DSpark = `43` MoE layers). Keep `ROCE_CPU=15` and `PlanLink=19` clean on X925 P-cores; move `nvme0q20` / `mlx5_comp19` IRQs onto A725 E-cores (`0–4, 10–14`) or unused P-cores (`5–9`) and pin `EngramGate.loop` to P-core `17`/`18`.

---

## 4. Prioritized Execution Sequence (Ranked Plan & Go/No-Go Gates)

All steps run from `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0127` with **GB10 clocks untouched** and a hard Rank-1 floor **`MemAvailable >= 3.5 GiB` (`FLOOR_GIB`)** under load.

### Phase 0: Zero-Restart Blind-Spot Baseline on Live `0127` (~15 min)
1. **Verify `slots` (`4` vs `6`) via `curl -s http://127.0.0.1:8888/health`**, then run fixed-salt baselines + long-context + smoothness + thinking + vision:
   ```bash
   python3 -I tools/bench.py --suite decode,multi --streams 1,4,6 --reps 5 --decode-tokens 512 --salt base0127 --health --metrics --out /tmp/b0_dec.json
   python3 -I tools/bench.py --suite prefill,needle --prefill-sizes 8k,64k,128k --needle-sizes 128k,256k --depths 0.1,0.5,0.9 --reps 2 --salt long0127a --health --metrics --out /tmp/b0_long.json
   python3 tools/smoothness.py --suite all --json /tmp/b0_smooth.json
   ```
   *(If `256k` passes with Rank 1 `>= 3.5 GiB`, escalate to `--needle-sizes 512k --salt long0127b`; run 2-turn `--thinking` check + concurrent `tools/vision_order.py` alongside `C4` decode.)*
- **Go/No-Go Gate:** `0` errors, `100%` needle pass at `128k/256k`, Rank 1 `MemAvailable >= 3.5 GiB`, `0` `memguard` triggers. If `< 3.5 GiB` at `256k`, test `TF_DSV41_STREAM_LAZY=1` (`-256 MiB/rank`, `longpf.zig:26`) before Phase 2.

### Phase 1: Zero-Rebuild `LIN2_CLUSTER` ABBA + `WIN_PROF=1` + Config/OS Sweeps (~35 min)
1. **Step 1A — Same-Image `LIN2_CLUSTER` ABBA (`0, 1, 1, 0`) + Attribution:**
   ```bash
   LIN2_CLUSTER=0 CALIB=measure TF_DSV41_PHASES=1 TF_DSV41_WIN_PROF=1 TF_DSV41_PHASES_OUT=/tmp/ph_cl0.json ./start.sh restart
   python3 -I tools/bench.py --suite decode,multi --streams 1,4 --reps 5 --decode-tokens 512 --salt abba1 --metrics --out /tmp/b_cl0.json
   # Archive /cache/calib/calib-*.json + raw 4+4/wide logs; repeat with LIN2_CLUSTER=1,1,0
   ```
   - **Go (`LIN2_CLUSTER=0` on `0127`):** `verify[15]` (`R=16`) drops `>= 1.0 ms` (`<= 60.1 ms`), `slot <= 5.72 ms`, `multi.4 >= 134.0 tok/s`, `0` greedy SHA diff (`7f9174042188`).
   - **Attribution Gate for `0128`:** Confirm `WIN_PROF=1` `sync_ns / (sync_ns + wait_ns) >= 50%` (`>= 0.7 ms/call`) to green-light post-`L14` `gatedEnd()`.
2. **Step 1B — Decode / Speculation / OS IRQ Bundle (on 1A winner):**
   - Pin `nvme0q20` + `mlx5_comp19` off CPUs `15, 19` on both Sparks (`0 B` RAM).
   - Test `GRAPHS_MAX=48` (check `rowgraphs.captures == 2 * builds`), then `DSPARK_NARROW=0` (`DSPARK_FORCE_W=5` for `C=1`), `LOOKUP_MIN=3`, and `ATTN_SPLIT_ROWS=4 ROCE_BLOCKS=8 DEPTH_HOST_MS=0.10 DS_L2PF_MASK=8 TF_CUDA_SCHED=spin`.
   - **Go Gate:** Promote each only if paired fixed-salt `multi.4` or `C1` improves `>= +1.5%`, `acceptance` (`mtp_accepted_total / mtp_drafted_total`) does not regress, and Rank 1 `MemAvailable >= 4.2 GiB`.
3. **Step 1C — Prefill Overlap & Mixed-Load Smoothness:**   - Test zero-prepare `PF_OVERLAP=2 PF_OVERLAP_SITE=1 PF_WS_SHARE=1` (and separately `TF_DSV41_PF_TBO=1 TF_DSV41_PF_TBO_GM_SMS=24`) + `PREFILL_DECODE_ROWS=256 PREFILL_OLDEST_PCT=25`.
   - **Go Gate:** `prefill.64k >= 3,420 tok/s` (`>= +5%`) or `smoothness.py` `interrupted_c3` P99 gap `-20%` (`<=5%` throughput loss), Rank 1 `MemAvailable >= 3.5 GiB`. Only if headroom holds, run one-time `./scripts/prepare.sh` to gate `PF_4K=1 GM_GU2=1 PF_WS_SHARE=1` (`>= 3,600 tok/s`, `0` `ws_fallbacks`).

### Phase 2: `0128A` Surgical Quick-Wins Patch
- Ship together once Phase 1 confirms:
  1. `twoTile(M)` (`M=17..32`) / `(M, SK)`-gated `LIN2_CLUSTER` + `lin2.cu:392,401` `has_hi=(R>8)` + `Lin2.resolve` `allowDynamicShared(48*1024)` + `dense3` `RH=16` (`M=13..16`) + bucket `14` + real `V[S, 13..15]` & greedy `S2..6` timing.
  2. Post-`L14` `gatedEnd()` (with parity-2 `ctl_want[seq & 1]` if `N-2` overlap) + parallel `L1`/`L14` `Gate.run` + `engram_host.zig:152` `shardIndexAll()`.
  3. Safe turn-end `encoderLayers(0..19) + ced_stash` `saveTurn` under `PREFILL_MODE=replay` + `denseGb10Enabled()` `k2` filter removal + `STAGES=2` `x3gm` refit + `cli.zig:269` `--vision-image-cache-mib` fix.
- **Go Gate:** `R=16 <= 59.5 ms`, `R=13..15` cliff eliminated (`-2..5 ms`), Turn-2+ multi-turn TTFT `>= 2×` faster, `0`-bit greedy diff, `concurrent_check`/`anthropiccheck`/`vision_order` `100%` pass, Rank 1 post-bench `>= 4.5 GiB`.

### Phase 3: `0128B` Heavy TP=2 Prototypes (Gated by `tf-tp-test`)
1. Standalone `tf-tp-test` `K=2` direct-RDMA `x3ld_epi.down -> half-polling mhc_cuda` (**Go Gate:** `>= 0.70 ms/round` at `R=3..4`, `0`-bit diff across `spark0 <-> spark1`), followed by 2-wave `sk=2` `wo_b` (`dense3.cu` transpose).
2. Sharded `192/192` `router_gemv` before decoupled `shared_expert` overlapped with `<=924 B` inline RDMA (**Go Gate:** `>= 0.40 ms/round` net win, `0`-bit diff).

---

**Files Inspected:** All 8 raw swarm transcripts (`docs/research/raw/opt0127_next_frontier_*.md`), `docs/research/{2026-12-20_opt0127_tp2_fixes_and_validation,2026-12-20_exp1_exp2_tuning_and_tp2_research}.md`, `docs/research/tp2/2026-12-20_tp2_adjudication_hydrogen.md`, `docs/research/caching/2026-12-20_0125_adjudication_caching_hydrogen.md`, `docs/research/profiles/{calib-0127-50fbe62fd21c559a.json,calib-0126-exp2-a74c9da701dde3c1.json,calib-stock-38b747bc5bd654fd.json,2026-12-20_phases_exp1.json,2026-12-20_0126_metrics.txt,2026-12-20_profile_0125_rank0.log}`, `scripts/{config.sh,local.sh.c1-example,prepare.sh,generate_assets.sh}`, `start.sh`, `tools/{bench.py,smoothness.py,vision/vision_encoder.py}`, and `/tmp/tf1214-src/zig/` (`exl3_block_lin2.zig`, `exl3_block_dense.zig`, `lin2.cu`, `dense3.cu`, `mailbox_ce.cuh`, `engram_gate.cu`, `engram_gate.zig`, `engram_gate_fwd.zig`, `engram_host.zig`, `engram_io.zig`, `engram_rows_linux.zig`, `forward.zig`, `forward_engram.zig`, `forward_graph.zig`, `batch.zig`, `batch_graph.zig`, `block.zig`, `block_index.zig`, `graphs.zig`, `rowtab.zig`, `calib_gpu.zig`, `cuda_kv.zig`, `dev_arena.zig`, `longpf.zig`, `l2pf.zig`, `gm2pf.zig`, `serve_knobs_apply.zig`, `kv/sched.zig`, `draft/{calib_measure.zig,costs.zig,depth.zig}`, `fixtures/config.json`, `platform/environment_deepseek.zig`).

**Confidence:** `0.96` (all regressions, knob interactions, and arithmetic reconstructions directly verified in source and profile receipts; live Phase 0/1 measurements remain to be executed on the Sparks).

**One Next Step for Parent:** Save this synthesis to `docs/research/opt0127_next_frontier_combined_hydrogen.md` and execute **Phase 0** followed by **Phase 1 Step 1A (`LIN2_CLUSTER` ABBA + `WIN_PROF=1` / `PHASES=1`)** on `<spark0-ip>`.