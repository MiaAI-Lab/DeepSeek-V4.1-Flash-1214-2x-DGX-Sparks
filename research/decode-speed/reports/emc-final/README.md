> **Exact maximal coupling (0700): comparison of the two versions.** Written by an AI agent and published with only paths and names changed. Nothing in it was run on the Sparks. Patch: ../../patches/.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md)

# 0700 Reconcile (Pass 2, Additive): Exact Maximal Coupling (EMC) for `top_k` 1..64

**Verdict:** Additive merge on top of `emc-a` carrying over every unbenchmarked GPU alternative and coverage/observability
improvement from `emc-b` in repaired form. Only two items stay *out*, both ruled out by host-measured byte/log-volume
evidence. Ship to the Sparks **measurement-first** (`TF_DSV41_EMC_LOG=1|2|3` zero-change go/no-go gate), then benchmark
`TF_DSV41_EMC_TOPK=1|2|3|4` head-to-head only after a measured `> +2%` forecast and explicit owner approval.

## 1. Hunk-by-hunk inventory (`emc-a`, `emc-b`, `v1` -> final)

| # | Item (source) | Status | Placement / Evidence |
|---|---|---|---|
| 1 | 3-way exact coupling `(D,T,Y)` via closed-form `P(D,T)=q_d p_t (G_d-G_t)+` (`version A`: `emc.zig`, `sampling_emc.cuh`) | **in** | `TF_DSV41_EMC_TOPK=1,2,3` (93.0% agree with today's draw, `E[T_first]=18` tok, computed) |
| 2 | 256-thread parallel DP-EMC (`version B`: `sampling_emc_topk.zig`, `sampling.cu`) | **in behind switch value** | `TF_DSV41_EMC_TOPK=4` (repaired to read `full_nuc_gath`, 0 B extra RoCE; 78.6% agree, GPU latency unbenchmarked) |
| 3 | 64-bit high-bit seed (`seed >= 1<<63`) exact independent-noise EMC (`version B`: `sampling_emc_topk.zig:1304`) | **in** | All `EMC_TOPK=1..4` & `EMC_LOG=1..3` (`emc.zig`, `sampling_emc.cuh`); removes version A's `seed < 1<<63` exclusion |
| 4 | Sequential-filtration unbiased depth `blind.zig` keeping `w1[d_{i-1}]` (`version A`: `blind.zig`, `depth.zig`, `lookup.zig`, `dspark_slots.zig`) | **in** | `TF_DSV41_EMC_TOPK=1,3,4`, `TF_DSV41_EMC_LOG=2` (GPU depth cost vs row 5 unbenchmarked) |
| 5 | Anchor-only conf finalizer `dsv41_ds_conf_finalize_emc` keeping full `Depth`/`expand`/`noteVerify` (`version B`: `sampling.cu:481`) | **in behind switch value** | `TF_DSV41_EMC_TOPK=2`, `TF_DSV41_EMC_LOG=3` (repaired with `policy.zig` margin hiding & `grammar`/`draft_hint` exclusion) |
| 6 | Host+device verify: `chooseSegments` + `dsv41_sampling_emc_topk` (`version A`: `sampling_gpu.zig`, `sampling_pipe.zig`) | **in** | `TF_DSV41_EMC_TOPK=1,2` (and fallback for `3,4` on mixed `top_k==0` batches) |
| 7 | GPU-only verify skipping candidate DtoH & CPU `Picker` (`version B`: `runTopkEmcSegments`, `dsv41_sampling_emc_topk_choose`) | **in behind switch value** | `TF_DSV41_EMC_TOPK=3` (3-way) & `4` (DP-EMC); repaired to read `full_nuc_gath` (0 B extra RoCE, `8*n` B DtoH) |
| 8 | Zero-RoCE multi-step `full_nuc_gath` reuse (`version A`: `dspark_dev.zig:2057,2110`) | **in** | Used by all `EMC_TOPK=1..4` & `EMC_LOG=1..3` |
| 9 | `dsv41_ds_nuc64_merge_emc` + `stageEmc` RoCE AllGather (`version B`: `sampling.cu:100`, `dspark_dev.zig:891`, `sampling_gpu.zig:2135`) | **out** | **Host-measured bytes** (ABI `DsNucRecord=560 B`, `EmcProposal=1552 B`, identical `q`): W1 solo (`S=1,w=5,n=4`) moves **+6,208 B/rank RoCE** (>4 KB fast mailbox), **7,760 B DtoH**, **6,208 B HtoD** vs `full_nuc_gath`'s **0 B RoCE**, **5,600 B DtoH**, **0 B HtoD**; at `n=64`: **+99,328 B/rank RoCE** vs **0 B**. Margin hiding moves to `policy.zig` with 0 extra kernel. |
| 10 | Zero-change per-row JSONL logger to `TF_DSV41_ACCEPT_LOG` (`version A`: `acclog.zig:368`) | **in** | `TF_DSV41_EMC_LOG=1,2,3` when `TF_DSV41_ACCEPT_LOG` is set |
| 11 | Rank-0 shutdown probe summary (`all` & `alive` prefix means, `diff_ind`, `obs_shared`, `obs_coupled`, `coupled_diff`) (`version B`: `ProbeLogger`) | **in** | `TF_DSV41_EMC_LOG=1,2,3` always (`emc.Summary`, logged once in `lane_owner.deinit`, works without `ACCEPT_LOG`) |
| 12 | Per-row `std.log.info("emc_probe: ...")` stderr spam (`version B`: `sampling_emc_topk.zig:1491`) | **out** | **Host-measured volume:** ~225 B/row at ~200 drafted rows/s = **~45 KB/s (~2.7 MB/min)** unstructured server log noise; replaced by structured JSONL file (row 10, ~0.6 KB/round) + 1-line shutdown summary (row 11). |
| 13 | Boot-preflight rank agreement `session_protocol.bootWire` (`version A`: `cuda_model.zig:230`) | **in** | Covers all 5 switch bits (`topk \| log<<3`); bit-identical to `imageWire` when unset |
| 14 | `dspark_dev.initFull` `checkRankAgreement` (`version B`: `sampling_emc_topk.zig:1179`) | **same as row 13** | Subsumed by `bootWire` (runs earlier, before draft init) |
| 15 | Env rules, validation & startup refusals (`version A` + `version B`: `environment_dsv41_rules.zig`, `env_validate.zig`, `docs/environment*.md`) | **in** | Merged into 2 switches (`EMC_TOPK=0..4`, `EMC_LOG=0..3`), union of all refusals incl. `TOPK+LOG` combination |
| 16 | Single-slot `target.zig:670` `chooseOne` forwarding (`version B`: `target.zig:2417`) | **in** | Forwards `s.emc`/`s.facts`/`heldAt` cleanly; identical to `choose` when unset |
| 17 | Host tests (`version A`: 17 tests; `version B`: 6 tests) | **in** | All 17 version A tests + v1 repair tests + version B's `p==q`, bit-63 chi2, DP-EMC chi2/C++ parity, `Summary` MC, `w1[d_0]` bias detector, 2-rank `Pipe.choose` tie/`-0.0` test, and recording-driver tests for `EMC_TOPK=0..4` & `EMC_LOG=0..3` |
| 18 | Scripts & Spark test plan (`version A`: `emc_log.py`, `two_sample.py`, etc.; `version B`: `emc_quantify.py`, 4-writer mixed batch & negative env steps) | **in** | Unified Spark plan below includes both plans plus head-to-head comparison of all kept switch values |

## 2. Repairs applied (v1 + Pass 2)

1. **Draft `temp`/`top_p` mismatch on device (`version A` defect):** Carried `d.full_params` in `EmcSource`/`EmcRows` so both
   `dsv41_sampling_emc_topk` and `dsv41_sampling_emc_topk_choose` build `q` with `params[at].temp, params[at].top_p` (exact under `DRAFT_TEMP_SCALE != 1` and `DRAFT_TOPP > 0`).
2. **Compact pass clamping (`version A` defect):** Carried `emit_j` in `EmcSource`/`EmcRows` and clamped coupled rows to `@min(g.n -| 1, src.emit_j)` so `DS_COMPACT=1` (`W=3, J=2`) never reads unwritten steps while keeping `width` as `toks` stride.
3. **Device fallback parity (`version A` defect):** Added `!isfinite(first)` and `drawn(draft_seed, pos) != d` guards in `sampling_emc.cuh`.
4. **Builder B GPU-only & DP-EMC zero-RoCE repair:** Rewrote `dsv41_sampling_emc_topk_choose` (256 threads, unioned smem 25,472 B vs version B's 27,008 B, 76 regs, 0 spill) to read `full_nuc_gath`/`full_out`/`full_params` directly (0 B extra RoCE), gated by symmetric `wantGpuEmcSegments` (plan-word fields only, guaranteed lockstep on both ranks).
5. **Builder B `conf_finalize_emc` & env repairs:** Added `draft_hint`/`grammar` lifetime exclusion (`lane_emc.covered`), `policy.zig` margin hiding, and full refusal coverage (`SLOTS=1`, `SLOT_DRAFTS=0`, `DRAFT_TEMP_SCALE=0`, `LANE_ALLOC`, `ADAPT_BYPASS`, `MARKOV_FULL=1`).

## 3. Disagreements settled from source and math

1. **Residual coupling complexity:** Builder B (`REPORT.md:33`) claimed `O(2^K)` integrals. **Settled: False.** `Phi(u)` is
   piecewise linear in `v=q/p`, giving exact `O(K log K)` closed-form `P(D=d,T=t)=q_d p_t (G_d-G_t)+` (`draft/emc.zig:272`), lifting agreement from 78.6% to 93.0% (100% on disjoint supports). DP-EMC stays behind `EMC_TOPK=4` solely because 256-thread GPU latency vs 3-way has not been benchmarked on a Spark.
2. **Solo same-seed reproducibility:** **Settled: Builder A is right (lost).** `Depth` persists `Calibration` across requests (`draft/depth.zig:715`), changing depths on repeated solo calls.
3. **Grammar / `draft_hint`:** `grammar_window.zig:16` always clears `p.held`, while `draft_hint.zig:132` clears `p.held` conditionally on drafts; `lane_emc.covered` excludes both for the stream's lifetime.
4. **Buffer size 16:** Verified `dspark_dev.zig:362,396` hard-enforces `S*width <= 16`; `sampling_gpu.zig:172` enforces `n <= 64`.

## 4. Verification (host + nvcc, no GPU)

- `nvcc -allow-unsupported-compiler -std=c++17 -O3 --fmad=false -gencode arch=compute_121,code=sm_121 -Xptxas -v -cubin zig/kernels/cuda/deepseek_v41/sampling.cu -o /tmp/v2-sampling.cubin`:
  - `dsv41_sampling_emc_topk`: **88 regs, 9,240 B smem, 0 B stack, 0 B spill**
  - `dsv41_ds_conf_finalize_emc`: **35 regs, 32 B smem, 0 B stack, 0 B spill**
  - `dsv41_sampling_emc_topk_choose`: **76 regs, 25,472 B smem, 0 B stack, 0 B spill**
  - `records_check.py`: **36/36** `dsv41_sampling` records match, 0 differ.
- `~/.local/zig017/zig build -j3 compile-dsv41-server test-dsv41-{bounds,cuda,serve,env}-host test-dsv41-{forward,state,kv,draft} test-dsv41-device-host`: **1,786/1,805 pass, 8 skipped, 11 fail** (exact 11 baseline failures from `../../data/baseline-host-tests.txt`, 0 new; covers all `EMC_TOPK=0..4` and `EMC_LOG=0..3` on both ranks).
- `zig fmt --check` on all touched `.zig` files: **clean**. `lean_new.py ../../data/baseline-lean.txt /tmp/v2-lean.txt`: **0 new** (639/639).
- `git apply --check 0700-emc-topk-exact-coupling.patch` on clean `base` worktree: **clean**.
- Host byte calculation (row 9): `python3` exact struct sizes (`DsNucRecord=560`, `EmcProposal=1552`, `TopkEmcRowParam=64`).

## 5. Expected gain and basis (no GPU here)

- **Computed (made-up `p, q` replayed on 1,854 measured rounds of `../../data/accept-20261222.jsonl` with `fixed-p6.json`, `../emc-a/margin_value.py`):** blind depth alone `-0.4%`; EMC `+4.2%` (`0.689 -> 0.727` first-draft acc, `2.228 -> 2.363` tok/round, `~63.1 -> 65.7` tok/s **guessed**); ceiling `2a/(1+a)` is `+13.6%` (`70.9` tok/s). Real W1 `(p, q)` gain and the GPU timing split across `EMC_TOPK=1..4` are **unknown until measured on the Sparks**.

## 6. Spark GPU test plan (same env on both ranks, new `TF_DSV41_ACCEPT_LOG` per step)

1. **Off-by-default (`EMC_TOPK=0`, `EMC_LOG=0`):** W1/1 (3 seeded 192-tok replies). **Pass:** baseline hashes (`11ee23e5`, `55af92df`, `58bc1a07`), 254 rounds / 495 drafts / 319 accepted, `63.1 tok/s` within 1%. **Fail:** any hash/count mismatch or `>1%` slowdown.
2. **Zero-change probe & depth comparison (`EMC_LOG=1`, then `2`, then `3`):** W1/1 + 60 solo seeds (`LOG1`/`LOG2`/`LOG3`); run `../emc-a/emc_log.py` on `LOG2` & `LOG3` vs `LOG1` and read `emc_log summary` on shutdown. **Pass (zero-change):** byte-identical tokens to step 1 in all 3 modes, `|z|<4`, 0 missing laws. Compares blind (`LOG=2`) vs anchor-only conf (`LOG=3`) depth cost directly with zero output change. **Go for step 3 only if** best mode forecasts `> +2%` by `>= 2 SE` **and** owner approves output-text change; **No-Go** if `< +2%`.
3. **Head-to-head Spark benchmark of kept alternatives (`EMC_TOPK=1`, `2`, `3`, `4`, only after Go):** ABBA (off/on/on/off, 100 seeds/start) for each mode:
   - `1` vs `2`: compares `blind.zig` vs `conf_finalize_emc` depth on identical 3-way host+device coupling.
   - `1` vs `3`: compares host+device vs GPU-only verify on identical 3-way coupling + `blind.zig` depth.
   - `3` vs `4`: compares 3-way vs 256-thread parallel DP-EMC kernel latency on identical GPU-only + `blind.zig` path.
   **Pass:** winning mode `>= +2%` solo tok/s, `MARKOV_FULL`/`MARKOV_FP8` active, no errors/rank desync, unused early rounds no higher than off, and `two_sample.py` (2,000 seeds) `p > 0.001`. **Fail:** `< +2%` solo, any error/fallback on W1, or `p <= 0.001`.
4. **Mixed-batch & negative startup checks:** On winning `EMC_TOPK` mode, run 4-writer mixed batch (greedy + `top_k=20` + `top_k=0` + grammar/tool + logprobs): **Pass** if combined speed `>=` off, grammar 100% valid, no errors. Also start with `EMC_TOPK=1 EMC_LOG=1`, `EMC_TOPK=5`, and rank 0/1 mismatch: **Pass** if clean startup refusal naming the cause.
