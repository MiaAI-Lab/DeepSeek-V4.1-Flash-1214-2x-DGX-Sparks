> **Exact maximal coupling, version B.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. Its rule and its GPU-only path are in the final patch as TF_DSV41_EMC_TOPK=4 and 3. Its claim that a better rule is intractable is wrong: see ../emc-final/README.md.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# 0700 EMC for `top_k` 1..64 (`TF_DSV41_EMC_TOPK`) and Zero-Change Probe (`TF_DSV41_EMC_PROBE`)

## 1. What limits the area today
- **Legacy EMC excludes W1 (`top_k=20`):** `want_emc` (`zig/kernels/cuda/deepseek_v41/sampling.cu:3218`) and
  `wantEmcSegments` (`zig/src/families/deepseek_v41/sampling_gpu.zig:164`) require `top_k == 0`.
- **Legacy EMC disables fast draft paths:** `TF_DSV41_EMC=1` turns off `MARKOV_FULL` and the Markov tail
  (`zig/src/families/deepseek_v41/dspark_dev.zig:210`), contributing to an earlier measured -9% prose regression.
- **Shared Gumbel-Max ceiling:** Today accepts `a_shared = sum_i 1 / sum_j max(p_j/p_i, q_j/q_i)`, strictly below
  EMC's maximal `a_emc = 1 - TV(p, q) = sum_i min(p_i, q_i) <= 2a/(1+a)`.

## 2. Quantification of output change (computed / simulated in `emc_quantify.py`)
- **Exact target marginal (`p`):** `dsv41_sampling_emc_topk_choose` (`sampling.cu:4081`) converts `f32` logits to `f64`
  softmax weights with pairwise sums, merges both ranks' top-`k` (`W*k <= 2048`) with deterministic `gb_logit_key`
  tie-breaking (value desc, id asc), and fits `top_k <= 64` inside the 128-entry `EmcProposal` with **zero truncation
  error** (`top_p` cut matched identically in `f64`). Using 53-bit uniforms `(h >> 11) * 2^-53`, worst-case `f64`
  rounding TV error from exact `p` is bounded by **`<= 5.40e-13`** (computed). Verified on host via chi-square over
  100k keys for accept, residual, disjoint supports, `top_p < 1.0`, and bit-63 masked draft seeds.
- **Coupling comparison (`K=20` synthetic pairs matched to W1's 4 measured bands, mean `a_shared=0.688 -> a_emc=0.7254`,
  `+3.88` pp; W1/1 baseline: 254 rounds, 495 drafts, 319 accepted, 576 emitted tokens -> 72.3% drafted emitted rows):**

| Coupling | Acceptance | Per-draft-row diff | Per-emitted-tok diff | `E[T_first]` (med) | `P(diff in 192 tok)` |
|---|---:|---:|---:|---:|---:|
| Shared Gumbel-Max (today) | 0.6866 | 0.00% | 0.00% | inf | 0.00% |
| Independent-seed EMC (legacy style) | 0.7254 | 55.19% | 39.89% | 2.51 (1.4) | 100.00% |
| Shared-seed Standard EMC (`min(1, p/q)`) | 0.7254 | 31.90% | 23.05% | 4.34 (2.6) | 100.00% |
| **DP-EMC (shipped `TF_DSV41_EMC_TOPK=1`)** | **0.7254** | **21.45%** | **15.50%** | **6.45 (4.1)** | **100.00%** |
| Hard floor (accept event `a_emc - a_shared`) | 0.7254 | >=3.88% | >=2.80% | <=35.7 | >=99.6% |

- **Why DP-EMC:** Whenever `d == y_shared` (`p_d > 0`), DP-EMC accepts with probability 1; when `p_d < q_d` and
  `d != y_shared`, it accepts with exact conditional probability `alpha = (p_d S_d) / ((q_d - p_d) + q_d S_d)` where
  `S_d = sum_j max(0, (p_d/q_d) q_j - p_j)` (`O(K)` on GPU). This achieves the exact maximal acceptance `1 - TV(p,q)`
  and exact marginal `p` while cutting disagreements vs Standard EMC by **32.8%** (and vs independent-seed EMC by
  **61.1%**). Coupling the residual draw to `Y_shared` too would require `O(2^K)` exponential order-statistic integrals
  and is intractable on GPU. Even with DP-EMC, a 192-token reply diverges from today's text within ~6 tokens (~100%).
- **Behavioral properties (Today vs `TF_DSV41_EMC_TOPK=1` vs `TF_DSV41_EMC_PROBE=1`):**
  - Greedy (`temp=0`): unchanged (falls back to argmax).
  - Same seed repeated solo (fixed depth/weights): reproducible under `EMC_TOPK`, but text differs from today.
  - Solo vs concurrent / batch mix / draft depth / drafts on vs off: **invariant today; LOST under `EMC_TOPK`** (output
    depends on draft `q` and which rows were drafted); **preserved 100% under `EMC_PROBE`**.
  - Logprobs: exact target logprobs preserved for emitted token (`batch_target.zig:76`).
  - Grammar: 100% grammar-valid (`g.apply` masks logits before `top`/`emcTopkChoose`, so disallowed tokens have `p=0`).

## 3. What the patch changes and switches (both default `0`, off by default)
- **`TF_DSV41_EMC_PROBE=0|1`** (go/no-go zero-change probe): runs `dsv41_ds_nuc64_merge_emc` (`emc_mode=1`,
  `hide_margin=false`) and unchanged `dsv41_ds_conf_finalize` in `dspark_dev.zig`, copies `EmcProposal` (`2304 B`/slot)
  DtoH on rank 0, keeps target sampling (`p.choose`) and all emitted tokens bit-identical, and logs exact per-row &
  summary `a_shared`, `a_emc`, `gain`, `diff_dp` on rank 0 from already-downloaded candidates (`~2 us/row` host CPU).
- **`TF_DSV41_EMC_TOPK=0|1`** (top-k 1..64 DP-EMC): runs `dsv41_ds_nuc64_merge_emc` (`emc_mode=2`, `hide_margin=true`),
  `dsv41_ds_conf_finalize_emc` (omits `d_{i-1}` for `i > 0` on `top_k 1..64` slots so the depth policy stays unbiased),
  and `dsv41_sampling_emc_topk_choose` on target verify while keeping `MARKOV_FULL` and `MARKOV_FP8` enabled.
  Multi-writer batches fall back per-row to shared Gumbel-Max for `temp==0`, `top_k` outside `1..64`, or `min_p>0`
  (logged once). Also fixed `target.zig:670` single-slot `chooseEmc` propagation.
- **Refused combinations (validated on both ranks + symmetric rank-agreement barrier):** `EMC_TOPK`+`EMC_PROBE`,
  `EMC_TOPK`+`EMC`, `EMC_PROBE`+`EMC`, malformed bools, rank mismatch, or missing `MARKOV_FULL`/`DS_DRAFT_NUC=1`.
- **CUDA symbols (sm_121, 0 B spill/stack):** `dsv41_sampling_emc_topk_choose` (64 regs, 27008 B smem),
  `dsv41_ds_nuc64_merge_emc` (44 regs, 2304 B smem), `dsv41_ds_conf_finalize_emc` (35 regs, 32 B smem); registered in
  `dsv41_1214_records.zig` (100->103) and `catalog_geometry.zig`. Env rules registered in `environment_dsv41_rules.zig`
  (153->155), `env_validate.zig`, `docs/environment.md`, `docs/environment-names.md`.

## 4. Expected gain and risks
- **Expected gain (simulated / guessed — no GPU here):** `../../data/emc_estimate.py` synthetic simulation guesses
  `+3.8` pp first-draft acceptance -> `+0.095` tok/round (`+2.7` tok/s, ~38% of the `0.252` tok/round needed for 70;
  theoretical ceiling `2a/(1+a)` is `+0.22` tok/round). Real `p, q` gain is **unknown** until `TF_DSV41_EMC_PROBE=1`
  runs on the Sparks.
- **Risks:** (1) Hiding margin and `d_{i-1}` conf term to keep depth unbiased may reduce depth-policy efficiency (the
  exact trade-off that contributed to the legacy -9% result); (2) Extra `stageEmc` AllGather (`1.5 KB`/row) + `27 KB`
  smem kernel adds small latency (~50-100 us guessed) that could eat into a small acceptance gain; (3) Real W1 `(p, q)`
  may already sit close to `a_emc`, leaving `< 2` pp headroom (probe settles this safely with zero output change).

## 5. Verification (host + nvcc, no GPU)
- `nvcc -allow-unsupported-compiler -arch=sm_121 -O3 --fmad=false -Xptxas=-v -cubin sampling.cu`: **0 errors, 0 B
  stack/spill** for all 3 new kernels.
- `~/.local/zig017/zig build -j3 compile-dsv41-server test-dsv41-bounds-host test-dsv41-cuda-host test-dsv41-serve-host
  test-dsv41-env-host test-dsv41-state test-dsv41-kv test-dsv41-device-host`: **all pass** (includes 6 new test blocks in
  `sampling_emc_topk_test.zig`: off-by-default invariants, DP-EMC chi-square exactness across accept/residual/disjoint/
  top_p/ties/bit-63 seeds, probe zero-change + analytical vs MC match, depth bias detector catching biased rule and
  proving shipped rule unbiased, env rejection & rank agreement; plus updated counts in `env_validate_test.zig` and
  `launch_bounds_test.zig`).
- `test-dsv41-forward` + `test-dsv41-draft`: exact **11 baseline failures** matching `../../data/baseline-host-tests.txt`,
  **0 new failures**.
- `zig fmt --check`: clean. `tools/zig/lean_new.py ../../data/baseline-lean.txt head-lean.txt`: **0 new findings**.
- **Not provable without GPU:** live CUDA graph capture/replay, RoCE AllGather timing, real W1 `(p, q)` acceptance
  gain, and end-to-end tok/s impact of hiding margin/`d_{i-1}` conf.

## 6. Spark GPU test plan (pass / fail criteria)
1. **Off-by-default regression (both switches unset):** Run W1/1 (3 seeded 192-tok replies). **Pass:** byte-identical
   tokens vs baseline, within noise of 63.1 tok/s (`>= 62.5`). **Fail:** any token mismatch or `> 1%` slowdown.
2. **Go/no-go probe (`TF_DSV41_EMC_PROBE=1` on both ranks):** Run W1/1. **Pass (zero-change):** byte-identical tokens vs
   baseline and `emc_probe summary` logged on rank 0; **Go for EMC_TOPK** only if measured `alive` mean `gain >= +0.025`
   (`>= +2.5` pp). **Fail:** any token differs from baseline, or `gain < +0.015` (honest negative -> do not ship on).
3. **Top-k EMC (`TF_DSV41_EMC_TOPK=1` on both ranks):** Run W1/1 solo + 4-writer mixed batch (greedy + `top_k=20` +
   `top_k=0` + grammar + logprobs). **Pass:** `MARKOV_FULL`/`MARKOV_FP8` stay active in logs, no rank desync or CUDA
   error, grammar 100% valid, solo accepted/round increases by `>= +0.05` and tok/s `>= 64.5` (`+1.4` tok/s). **Fail:**
   net tok/s regression (`< 63.1`), graph capture failure, or any refusal/fallback on W1 `top_k=20`.
4. **Negative env checks:** Start with `TF_DSV41_EMC_TOPK=1 TF_DSV41_EMC_PROBE=1` and with rank 0/1 mismatch.
   **Pass:** clean startup refusal with clear error message.
