> **Cost of verifying 2 and 4 rows, version A.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. The final patch builds on this version, with parts of version B: see ../rows-final/README.md.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# 0710: the cost of verifying 2 and 4 rows

**Answer: close this area.** No avoidable cost is left at 2 or 4 rows, so it cannot give the 3.6 ms. A decode window issues the
same 936 launches at 1 to 5 rows on both ranks. The two launches most likely to hide a jump were timed by row count on both Sparks
on 26 December: the router takes the same time at 3 and 4 rows, and the expert launches cost their bytes plus 0.1 to 0.2 ms a row.
That leaves the experts its one text picks as the cause of the jumps in the calibration tables. W1's own rounds cost an even 3.6
to 3.8 ms a row.

The patch, off by default, adds the measurement that would confirm this on W1's text, and one untried router shape that can save
at most about 0.1 ms on a 4-row round. I would not spend a test window on that shape alone.

Labels: (M) measured, with the place; (C) computed from files here; (G) guess. I measured nothing on a GPU myself.

## Launches by rows (C: real planner, Runner and wrappers over a recording driver, last position 96,000)

`zig build emit-dsv41-rows-plan`, then `rows_table.py`; every launch is in `launch_table.txt`. Bold: changed from the left.

| Launches a window | 1 row | 2 rows | 3 rows | 4 rows | 5 rows |
|---|---|---|---|---|---|
| All, on each rank | 936 | 936 | 936 | 936 | 936 |
| Router x40, `narrow_kernel<rows, warps>` | <1,4> 96 blocks | <2,4> 96 | <3,4> 96 | **<4,8> 48** | <5,8> 48 |
| Attention x38, CTAs a chunk | 4, clustered | **2, clustered** | **1** | 1 | 1 |
| Attention x2 (window-only layers) | 4, clustered | 4, clustered | **1** | 1 | 1 |
| RoCE exchange x81, blocks (KB a rank) | 1 (10) | **2** (20) | 2 (30) | **4** (40) | 4 (50) |
| Engram: row exchange x2, key gather x2, blocks | 1, 2 | 1, **4** | **2, 8** | 2, 8 | 2, 8 |
| Engram projection x2 with X8 on (read in `plain_blas.zig:170`) | cuBLASLt | **8-bit kernel** | same | same | same |
| Expert gate/up x40, down x40: slots in the grid | 7 | 14 | 21 | 28 | 35 |
| The rest: 547 grow in blocks or shared memory, 144 never change | same kernel | same | same | same | same |

- The expert grid is the only padding: 7 slots a row, used or not. The next table shows what unused slots cost.
- After the window, sampling and commit handle all rows in one set of launches (read in `sampling_gpu.zig:378`, not recorded).
- The calibration's 220-token windows have 896: 8 short stand-ins replace 48 index launches that W1 runs (`TF_DSV41_SHORT_IDX_SKIP`).

## What a row costs those launches (M: both Sparks, 26 December, mean of the two)

| us a layer | 1 row | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Expert launches, every row the same 6 experts | 201.5 | 204.0 | 206.0 | 209.5 | 214.0 | 216.5 |
| Expert launches, 6 new experts a row | 203.0 | 416.0 | 606.5 | 804.0 | 1004.5 | 1199.5 |
| Rate of the added bytes, GB/s (C) | | 235 | 240 | 231 | 235 | 242 |
| Router launch, weights already in the L2 | 12.31 | 14.24 | 14.34 | 14.35 | | |

- First line: more rows, the same bytes, and at 4 rows 7 experts in a grid of 28 slots. Over 40 layers a step costs 0.10, 0.08,
  0.14 and 0.18 ms. That is all the expert launches charge for a row, unused slots included, and nothing stands out at 2 or 4.
- Second line: every step reads at 231 to 242 GB/s, so an expert costs its bytes at any row count: 1.04 ms a window for one more
  in every layer (C). Fewer or smaller experts are the lever on a row's cost, not launch shapes.
- Leaving R - 1 unused slots out (`TF_DSV41_X3LD_GRID_CAP=1`) moved a layer by -3 to +4 us, without a trend.
- Today's kernels and settings, one layer at a time with nothing beside it. `expert_bench.py` prints all of this from
  `docs/research/micro26/overnight/expert.tgz` (receipt `065-expertcheck`) and `probes.tgz` (`router.log`).

## The two jumps, site by site

| Step | Site | Kind | Size |
|---|---|---|---|
| 1 to 2 | experts, 3.3 more distinct ones a layer (`block_moe.zig:327`, `:335`) | real | 814 MB: 3.4 ms at 236 GB/s (C) |
| | Engram keys past one row | avoidable, done | -0.87 ms with `ENGRAM_X8=1` (M, your brief); not redone |
| | expert launches, one row more | real | 0.10 ms (M) |
| | router, one row more | real | 0.08 ms (M) |
| | attention 4 to 2 CTAs a chunk (`block_index.zig:61`) | recut | under 0.1 ms: 1.34 ms at 1 row, 1.35 at 4 (M, G9) |
| | exchange 1 to 2 blocks (`mailbox_layout.zig:25`) | recut | 0.01 ms of transfer (M, G9) |
| | the table's 1-row cell | not in W1 | 1.1 ms below the other table's (C, 18 tables) |
| 3 to 4 | experts, 2.6 more distinct ones a layer | real | 631 MB: 2.7 ms at 236 GB/s (C) |
| | expert launches, one row more | real | 0.14 ms (M) |
| | router 96 to 48 blocks (`block_wide.zig:161`) | recut | 0.00 ms with weights in the L2 (M), at most 0.1 ms cold (C) |
| | exchange 2 to 4 blocks | recut | 0.01 ms of transfer (M, G9) |
| | the calibration text's own expert picks | not in W1 | 4 rows cost 33.7, 36.6 or 36.9 ms with rows from 1, 2 or 4 chats |

- Distinct experts: 4.94, 8.24, 11.30, 13.86 a layer at 1 to 4 rows (M, G15b, another text). One expert in each of 40 layers is
  246.6 MB a rank (C, `fixtures/widths-exl3-2p8.txt`).
- With G9's dense linears (+0.29, +0.26, +0.15 ms) and X8 off the pieces add up to 4.8, 3.6 and 3.0 ms (C); W1's steps are below.
  So W1's fourth row probably brings more new experts than G15b's (G). In G9's trace the expert launches grew by 3.9 ms there (M).
- G9 and G15b are a third party's GPU traces of an older build: `jayleaton/deepseek-v41-tensorfold-spark/docs/campaign/`.

## Why the two tables differ, and what W1 follows

- Both time one window of the same program on the same 220 tokens. `verify` (`calib_gpu.zig:115`) is a greedy sweep over 1 to 8
  rows in turn. `verify_multi[0]` (`calib_gpu.zig:289`) samples at temperature 1 and times its 1-row cell right after draft passes.
- Over all 18 tables only the 1-row cell differs steadily (`verify_multi[0]` 1.14 ms higher, sd 0.20). The smaller 3 to 4 step you
  saw is that one file: -1.14 ms there, +0.22 on average, sd 0.50 (C, `calib_steps.py`). One text gives all 18 the same jumps.
- W1 is priced from `verify_multi[0]` (`draft/depth.zig:262`) but follows neither table. Live solo rounds past 90,000 tokens step
  +3.79 +- 0.12, +3.61 +- 0.08, +3.65 +- 0.08 ms for 2, 3 and 4 rows (C, `live_fit.py`, 1,987 rounds of the archived log: older
  build, X8 off). With X8 on the first step would be about 2.9 ms (C).
- Pricing with the live steps instead is worth 0.0 to +0.1% (C, `price_sim.py`, 1,854 logged rounds). Not worth a patch.

## What the patch changes

1. `TF_DSV41_PROFILE_ROWS` = n (default 0, at most 1024; needs `TF_DSV41_PROFILE` and two or more slots). Every n-th decode window
   runs without its graph, with each call timed on its own stream. The profile's file lists each such window: rows, writers,
   position, distinct experts a layer, ms a site.
2. `TF_DSV41_DEPTH=shuffled`, a third word of an existing setting. A lone writer's rounds verify 0 to 5 drafts equally often, so one
   short run holds every row count on W1's own text. Several writers decode as with `cost`, and the log says so once. Only the
   leading rank picks depths; it sends each window's rows to the other (`batch.zig:441`).
3. `TF_DSV41_ROUTER_R4_WARPS` = 8 (default), 4 or 2. At 4 rows the router runs `narrow_kernel<4,4>` (96 blocks, the shape 1 to 3
   rows use) or `<4,2>` (192). Both are already in the image and in the launch records. No CUDA source changes.
4. `zig build emit-dsv41-rows-plan` and its tests: the launch recorder behind the first table.

Both new settings must match on both ranks (packed in the existing boot frame, `session_protocol.zig:15`) and are refused when
malformed. One change needs no switch: with the existing `TF_DSV41_PROFILE` set, a side-stream call in an ungraphed decode window is
now timed on its own stream. Before, it was timed on the main stream, which measured something else.

## Expected gain

None that a benchmark would show. With cold weights a router launch took 24.1 us at 3 rows and 26.5 at 6 (M, npushkarev's README),
so another block at 4 rows can save about 0.1 ms on that round, 0.03 ms a W1 round (C, 26% have 4 rows). The profile saves nothing.

## Risks

- **Biggest:** the timed windows have never run on a GPU. They use the engine's existing ungraphed path, but on both ranks together.
- `shuffled` changes window shapes, so replies can differ from the default's: cuBLASLt adds one row's sums in another order
  (`ix_wp.zig:12`), and W1/2 already shows one seed giving several replies when its windows differ (`requests.csv`).
- Timed windows are slower and lose the overlap between dependent launches. Compare sites and steps, not totals.

## Tested here

| Check | Result |
|---|---|
| Launch plan of `base` against this patch, switches unset: 21,984 launches with arguments, 2 ranks, 1 to 6 rows, 2 positions | identical files |
| The baseline's nine host steps, fresh cache: `run_tests.sh nine` | 1,472 pass, 7 skipped, the base's 11 failures by name, no other |
| 22 more steps (13 `test-*`, 9 `compile-*`), fresh cache: `run_tests.sh more ...` | all succeed: 861 pass, 2 skipped, 0 fail; all succeed again on the final commit |
| One fault for each new behaviour, in a scratch copy: `faults.py` | 9 of 9 make the test written for it fail |
| `nvcc` 13.3.73, `sm_121`, `router_gemv.cu` | `<4,8>`, `<4,4>`, `<4,2>`: 0 bytes of spill; 80, 80 and 96 registers |
| The three kernels' machine code: `router_chains.py` | each has 4 chains of 160 fused multiply-adds, one a row |
| `zig fmt --check` on touched files; `lean_new.py`; `env_names.py` | clean; 0 new; the base's 103 problems and no other |
| `rows_fit.py --selftest` | recovers a made-up 0.55 ms step and 200 GB/s |

Not proven here: Triton and cuBLASLt pick their own kernels, so those calls are compared by name and arguments; sampling and the
draft pass are outside the recorded window; the boot check, `runRows`' choice of window and the file itself need the engine.

## Only a GPU can tell

How many new experts each row brings on W1's text, and whether whole windows cost what the launches cost alone.

## Test plan for the Sparks (optional: it confirms, it does not speed up)

Today's environment plus `TF_DSV41_ENGRAM_X8=1`, W1/1, both ranks alike. Its fixed cost table (`TF_DSV41_CALIB_FILE`) keeps depths
independent of timing. Files go under `/cache`, the writable mount, with new names in each run (the accept log appends). Stop the
engine with SIGTERM: the profile is written at close. Files below are rank 0's; read rank 1's as well.

| Run | Added settings | Pass | Fail |
|---|---|---|---|
| A | `TF_DSV41_ACCEPT_LOG=/cache/a.jsonl` | sha256 `11ee23e5`, `55af92df`, `58bc1a07`; 83, 79, 92 rounds | fix the setup first |
| B | A's, `TF_DSV41_PROFILE=/cache/b.json`, `TF_DSV41_PROFILE_ROWS=2` | A's three replies, byte for byte | timed windows are wrong: drop the profile |
| C | B's, `TF_DSV41_DEPTH=shuffled`, `TF_DSV41_DSPARK_FORCE_W=5` | 15 or more timed windows at each of 1 to 6 rows | run W1/1 twice |

1. `rows_fit.py c.json`, "ms at equal bytes": the benchmark predicts steps of 0.1 to 0.2 ms. All under 0.3 ms: **the area is
   closed**. One of 0.3 ms or more at 2 or 4 rows: the expert launches' shape at that row count is the next patch.
2. `rows_fit.py --log c.jsonl`: live ms by rows from the same run. Expect even steps; a 3 to 4 step more than 0.5 ms above the 2 to
   3 step would contradict this report.
3. Only if the router's line jumps by 0.05 ms or more at 4 rows: C again with `TF_DSV41_ROUTER_R4_WARPS=4`, then `2`. Pass: C's
   replies byte for byte, and `rows_fit.py d.json --against c.json` shows that line lower by two standard errors.
