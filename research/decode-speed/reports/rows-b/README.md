> **Cost of verifying 2 and 4 rows, version B.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. This version's patch is not published: with the switch set on one rank only, the ranks can hang.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# DeepSeek-V4.1 TP2 Decode Row-Scaling Analysis & Patch 0710

Every number below is labeled `[measured]` (existing GPU logs/tables or `nvcc` output), `[computed]` (real host planner or bandwidth math), or `[guessed]` (unmeasured GPU estimate). No GPU was available here.

## 1. Calibration (`verify` vs `verify_multi[0]`) and Live 90K+ W1 Behavior

- **Calibration methodology (`calib_gpu.zig`):** Both `verify` and `verify_multi[0]` run row-mode `Batch.runRows` on slot 0 at 220 prompt tokens (`short_idx_skip=1` bypasses all 8 indexers via `iota_vis`). `verify` uses greedy `min(sweep, recheck=8)` (warm L2); `verify_multi[0]` runs full-vocab Gumbel-Max (`temp=1, top_k=0`) interleaved after DSpark proposals (cold L2 at R=1) across 3-5 passes. Live W1 (sampled `temp=1, top_k=20`, 96K context) prices with `verify_multi[0]` (`Costs.verifyMsFor(..., is_sampled=true)`).
- **18-file calibration medians (`calib-*.json`, `[measured]`):**
  - `verify` step deltas (1->2..5->6): `+5.16, +2.68, +3.52, +3.05, +2.40 ms`.
  - `verify_multi[0]` step deltas: `+4.07, +2.64, +4.00, +2.51, +2.78 ms`.
  - Median `verify_multi[0] - verify` at R=1..6: `+1.18, +0.26, +0.11, +0.59, +0.05, +0.44 ms`. The `+1.18 ms` slower R=1 in `verify_multi[0]` (cold L2 after interleaved draft) explains why `verify`'s 1->2 jump is ~1.1 ms larger than `verify_multi[0]`'s. `fixed-p6.json`'s `+2.96 ms` 3->4 step in `verify_multi[0]` is a single-run outlier (`fixed-p4.json` is `+4.14 ms`; 18-file median is `+4.00 ms`).
- **Live 90K+ solo W1 (`accept-20261222.jsonl`, 1,854 drafted commits, `[measured]`):**
  - Medians: R=2 `28.43 ms`, R=3 `31.81 ms` (`+3.38 ms`), R=4 `35.40 ms` (`+3.59 ms`).
  - Same-slot adjacent consecutive diffs: 2->3 median `+3.61 ms` (n=418), 3->4 median `+3.35 ms` (n=354).
  - **Key finding:** Part of calibration's reproducible 2->3 dip (`+2.64 ms`) and 3->4 jump (`+4.00 ms`) comes from fixed deterministic `conts[0][0..5]` MoE expert overlap on the single 220-token calibration text (plus 3 of 5 KV chunks empty at 220 tokens vs all 5 full at 96K).

## 2. Real Planner Launch Table (R=1..5, Both Ranks, `[computed]`)

Dumped via real `block.emit` + `rowmode.transform` (`out/dump_planner_test.zig`, `planner-launches.json`, `analyze_launches.py`) under `baseline-env.rank0/1`: **0 diffs between rank 0 and rank 1** across all R=1..5; `888` calls/round at `calib_220`, `928` calls/round at `w1_96k` (+40 calls from 8 active indexers: `ix_wp`, `ix_wq_b`, `rope`, `scores`, `topk`).

| Site (count/round) | R=1 | R=2 | R=3 | R=4 | R=5 | Regime Jump |
|---|---|---|---|---|---|---|
| `attn_cuda` comp (38x) | `P=4`, 40 CTAs | `P=2`, 40 CTAs | `P=1`, 30 CTAs | `P=1`, 40 CTAs | `P=1`, 50 CTAs | 1->2 `P=4->2`; 2->3 `P=2->1` (18 SMs idle); 4->5 spills 2nd wave (>48 SMs) |
| `attn_cuda` SWA (2x) | `P=4`, 40 CTAs | `P=4`, 80 CTAs | `P=1`, 30 CTAs | `P=1`, 40 CTAs | `P=1`, 50 CTAs | 1->2 stays `P=4` (80 CTAs, 2 waves); 2->3 `P=4->1` |
| `router_gemv` (40x) | `narrow<1,4>` 96 CTAs `SHX=0` | `narrow<2,4>` 96 CTAs `SHX=0` | `narrow<3,4>` 96 CTAs `SHX=0` | `narrow<4,8>` 48 CTAs `SHX=1` | `narrow<5,8>` 48 CTAs `SHX=1` | **3->4 ONLY kernel-regime switch in entire plan**: 2->1 CTA/SM, `+10 __syncthreads()`, 4 idle tail warps |
| `x3ld_epi` GU/DN (80x) | `nexp=7` | `nexp=14` | `nexp=21` | `nexp=28` | `nexp=35` | Linear grid (`GRID_CAP=0`); max live experts at R=4 is 25 (3 wasted planes); at R=5 shared epilogue loops twice (`nr=5 > W=4`) |
| `plain_bf16.gemm` | m=1 GEMV (13x @220; 21x @96K) | m=2 MMA tile | m=3 MMA tile | m=4 MMA tile | m=5 MMA tile | **1->2 cuBLASLt GEMV->MMA** on 2x `engram.wkv` (315 MB), 4x `comp_wkv` (21 MB), 3x `comp_wgate` (16 MB), 4x `ix_wk`, 8x `ix_wp` (@96K) |
| `mhc_cuda` (80x) | `NS=1` | `NS=1` | `NS=1` | `NS=1` | `NS=2` | 4->5 `NS=ceil(R*26/128)` jumps 1->2 |
| `dense3` linear | 1 CTA/SM | 1 CTA/SM | 1 CTA/SM | 1 CTA/SM | 1 CTA/SM | No regime change (`nvcc sm_121`: 216-224 regs, 0 spills `[measured]`) |

## 3. Existing Off-in-Baseline Bit-Exact Switches Already in Tree

Before adding new kernels, `baseline-env.rank0/1` leaves these existing bit-exact decode switches **off** (worth sweeping immediately on GPU):
- `TF_DSV41_ENGRAM_X8=1`: covers 1->2 cuBLASLt jump on 2x `engram.wkv` (`-0.87 ms` at R>=2 `[measured]` in repo docs).
- `TF_DSV41_IX_WP_KERNEL=1`: covers 1->2 cuBLASLt jump on 8x `ix_wp` at 96K (`-0.16 ms` `[measured]` in repo docs).
- `TF_DSV41_ATTN_WRITE_FEW=1` / `TF_DSV41_ATTN_WRITE=1`: clustered `attn_wh` (R=1..4) / `attn_wr` (R=3..8), bit-exact to `split_kernel`.
- `TF_DSV41_X3LD_GRID_CAP=1`, `TF_DSV41_X3LD_EPI_GU_WIDE=1`, `TF_DSV41_X3LD_EPI_PD_GU=2`, `TF_DSV41_ROUTER_MATCH=1` (warp-match grouping for `R*slots <= 32`, i.e., R=1..4).

## 4. Patch `0710-rows-router-r4-and-profile.patch`

Two surgical, off-by-default additions (zero CUDA edits, zero new fatbin symbols, zero spills):

1. **`TF_DSV41_ROUTER_R4_NW` (`0` default / `2` / `4` / `8`):** Overrides `routerCfgFor(4, nw)` (`block_wide.zig`, `block_moe.zig`, `serve_knobs.zig`, `serve_engine.zig` rank-agreement hash) to dispatch the **already-compiled, already-resolved** `narrow_kernel<4, 2>` (192 CTAs, 4/SM, 96 regs, 5376 B smem, 0 spills `[measured]`, `USE_SHX=false`, 0 loop barriers) or `narrow_kernel<4, 4>` (96 CTAs, 2/SM, 80 regs, 8320 B smem, 0 spills `[measured]`, 1-pass `select_row`).
   - **Bit-exactness proof:** In `router_narrow.cuh` and `router_gemv.cu`, every `(e, r, lane)` executes identical `j=0..19, i=0..7` `__fmaf_rn` chains, identical `__shfl_xor_sync` butterfly, identical `softplus`, independent per-row `select_row`/`prune_pass`, and pure-integer `group_rows` regardless of `NW`.
   - **Expected gain:** `40 * 3.93 MB = 157.3 MB` total gate weights (`0.58 ms` DRAM floor at 273 GB/s `[computed]`, largely L2-warm via Site F); eliminating the 1-CTA/SM barrier stall at R=4 yields `[guessed] 0.05-0.15 ms` (small alone, directly tests the sole 3->4 planner regime change).
2. **`TF_DSV41_ROW_PROFILE=<path>` (unset default):** Solves the missing decode profile (`profile-139/188a` had `windows: 0` because `Batch.runRows` skipped `timedWindow` whenever `TF_DSV41_GRAPHS=1`, and `Runner.timedWindow` recorded side/defer/l2pf events on `r.stream`).
   - Bypasses CUDA graph replay for only the first `3` windows per row count `R=1..16` (`profile_row_table.zig`, `profile.zig`, `batch.zig`), then lets graphs capture/replay normally.
   - Fixes `Runner.timedWindow` (`run.zig`) to wrap `issueOn` on each call's actual stream (`main`, `side`, `defer`, `l2pf`).
   - Writes a JSON table (`rows`, consecutive `step_totals_ms`, and `sites` sorted by largest `|delta_ms|`) in one short 96K W1 run to settle the exact ms split across R=1..5 on GPU.

## 5. Verification & Risks

- **Checks (`[measured]` on host):** `zig fmt --check` clean; `lean_check.py` / `lean_new.py` = `639` base, `639` head, **`0 new`**; `git apply --check` passed on clean `base` (`ce801c33`); all host suites (`compile-dsv41-server`, `test-dsv41-{bounds,cuda,serve,env}-host`, `test-dsv41-{state,kv}`, `test-environment-host`, `test-environment-report-host`, `test-env-defaults-host`) passed; full 9-step baseline run had `11/11` pre-existing failures (`0 new`).
- **Biggest open risk:** Without a GPU decode profile, we cannot verify how much of the remaining `~3.4 ms/row` at 96K is irreducible MoE expert weight bandwidth (`x3ld_epi`) vs tunable launch/tiling overhead; running `TF_DSV41_ROW_PROFILE` once on GB10 settles that immediately.
