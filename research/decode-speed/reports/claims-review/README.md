> **Review of the first round of conclusions.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. The reviewed claims are in claims.md in this folder. Where the two disagree, this review is right.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# Independent Review of `claims.md`

Verified against raw data (`W/evidence`, `W/compress`), engine source (`.`), `R` git/research receipts, and `Q/eng-341`/`Q/eng-344`. Reproducible checks: `verify_numbers.py`, `verify_code_and_prs.py`.

## 1. Wrong or Misleading Items (Most Important First)

1. **E7 — Smaller drafter word list ("best new patch", up to 0.7 ms): WRONG.**
   - *Said:* Shrink the drafter vocabulary to save up to 0.7 ms/round, less lost coverage; judged the best new patch.
   - *True:* `../compression/measure.py:97` cheated by ranking top-2K/4K/8K tokens on the *same* text it measured. To break even on 0.70 ms (+2.0% at 35.19 ms), unseen coverage must be **≥97.56%** (`≤2.44%` miss, `verify_numbers.py`). On 50/50 held-out notes (`V=8192`), coverage is 95.6% (**−1.09 tok/s net loss**); cross-domain (`notes↔Zig`) coverage drops to 77–86% (**−5.8 to −9.9 tok/s**). Meanwhile, `R/docs/research/2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head.md:23,52-60` already proved shortlist misses crush throughput (`−28%` tok/s) and already built full-vocab INT4 head `0135 v2` (`−0.21..−0.25 ms`, 0% coverage loss). Also ignores that `head.trellis` (`dspark_emit.zig:445`) is shared with target verification, so trimming either costs extra VRAM or requires row permutation across TP2.
   - *Do instead:* Drop static shortlists. If targeting the 1.07 ms drafter head, test full-vocab quantized head (`0135 v2` INT4 / INT3) or a dynamic hot+prompt (`+ctx`) shortlist only after offline replay shows >98% held-out coverage.

2. **B3 / B4 / B5 — EMC fast-path disablement, −9% dismissal, and 67 tok/s projection: WRONG / MISLEADING.**
   - *Said:* EMC only lacks `top_k` support (B3); someone's −9% prose loss switched off fast draft paths (B4); X8 (0.87 ms) + simulated EMC gives ~67 tok/s (B5).
   - *True:* In *this* engine, `TF_DSV41_EMC=1` **hard-disables** `MARKOV_FULL=2` (`zig/src/families/deepseek_v41/dspark_dev.zig:133`, `zig/src/families/deepseek_v41/dspark_dev.zig:205`, `zig/src/families/deepseek_v41/dspark_dev.zig:363`), `MARKOV_TAIL` (`dspark_dev.zig:126`), and `draftChainSearch` (`dspark_dev.zig:869`). Adding `top_k` to `sampling_gpu.zig:111` still forfeits the full-vocab GPU drafter. No local receipt has `−9%` (`TensorWeightless/RESULTS.md:102,106,121` lost 13–18% prose in a 5-flag bundle). B5 also mixes workloads: X8's −0.87 ms came from `eng100.log` (`34.46→33.59 ms`, `1.995 tok/rnd`, `57.87→59.39 tok/s`, where +0.095 gives 62.2 tok/s), while on W1/1's consistent pooled baseline `(2.248+0.095)/(35.19−0.87)` is 68.3 tok/s—assuming zero EMC latency/depth penalty. And `emc_estimate.py:69` rescales `mix` to `sum=1.0088≠1`, uses the wrong `0.252` target, and yields `0.978→0.977` in bin 4.
   - *Do instead:* Do not toggle `TF_DSV41_EMC=1` or add `top_k` alone. Decide first if changing same-seed text is acceptable; if yes, EMC must emit `EmcProposal` inside `MARKOV_FULL` before benchmarking.

3. **C2 — "3 ms between commit and depth choice; up to 1.5 ms could be hidden": WRONG.**
   - *Said:* ~3 ms/round sit between `commit` and next `choose`, and up to 1.5 ms could be hidden.
   - *True:* The 3.047 ms median `commit→choose` gap (`../../data/accept-20261222.jsonl`, `verify_numbers.py`) is **the GPU executing the 3.28 ms DSpark drafter pass**, not idle host time: `sampling_gpu.zig:359` + `dspark_slots_device.zig:163` launch the next draft pass asynchronously right before `commit`, and `draft/lanes.zig:543` (`settle()`) waits for it before `policy.choose()`. `R/docs/research/profiles/2026-12-20_phases_exp1.json` confirms `draft.pass=3.509 ms`, `draft.wait=3.507 ms`, while `commit+spec+host = 0.081 ms` total. The "1.5 ms" comes from `git show main:plans/sm-partition.md` guessing 100% draft acceptance (51% of rounds) to launch early—which that doc rejected because the drafter needs verify's final layer taps and contends for the saturated memory bus.
   - *Do instead:* Stop chasing a phantom host gap; shrink the drafter's GPU pass directly instead.

4. **C1 — "4.1 ms jump at 4 rows in all 18 calibration tables; ~1 ms avoidable": WRONG.**
   - *Said:* Verifying 2 and 4 rows jumps by +4.7 and +4.1 ms (vs ~2.5 ms neighbors) across all 18 tables; ~1 ms might be avoidable.
   - *True:* **There is no 4-row jump in real decode.** On real traffic (`../../data/accept-20261222.jsonl`, `verify_numbers.py`), adjacent-round `choose→commit` cost is **3.59 ms for R=2→3** (n=414) vs **3.36 ms for R=3→4** (n=352)—R=4 is *cheaper* than R=3. Even `fixed-p6.json`'s own `verify_multi[0]` has R=2→3 = 2.94 ms and R=3→4 = 2.96 ms. All 18 calibration tables repeat the *same* fixed 220-token prompt and greedy continuation (`calib_gpu.zig:85-115`), creating a prompt-specific expert-overlap dip at R=3; moreover, 4.10 ms is a `fixed-p6` outlier (14/18 tables are 3.33–3.73 ms; same-day `fixed-p4.json` has 3→4 = 3.49 vs 4→5 = 3.37 ms). R=1→2 (4.69–5.68 ms) never runs on drafted rounds (`R≥2`) and reflects maximum new-expert coupon-collector growth + `M=1` paths.
   - *Do instead:* Remove row-cost hunting from top priorities unless a live decode GPU profile shows a real R=2..4 kernel cliff.

5. **A1 — Baseline arithmetic mixes median tok/s with pooled mean ms/round & tok/round: WRONG.**
   - *Said:* 63.1 tok/s, 35.2 ms and 2.25 tok/round; 70 takes −3.6 ms or +0.25 tok/round.
   - *True:* `2.25 / 0.0352 = 63.92 tok/s`, not 63.1 (`../../data/requests.csv`, `batches.csv`, `verify_numbers.py`). Across all 8 legs, **63.09 tok/s** is the *median* prompt (`rep=0`, which ran at 36.36 ms/rnd, 2.301 deltas/rnd), while `35.19 ms` and `2.248 deltas/rnd` (`2.256 (rnd+acc)/rnd`) are the 3-prompt *pooled* averages (**63.88 tok/s** pooled, 64.04 mean). Reaching 70 on the pooled mean takes **−3.08 ms** (to 32.11 ms) or **+0.215 tok/rnd**—A1 overstated the gap by ~17%.
   - *Do instead:* Pick one consistent metric (pooled `63.88 tok/s` / `35.19 ms` / `2.248` or `eng100.log`'s 384-tok `57.87 tok/s`) and never mix median tok/s with mean round stats.

6. **E3 / E5 / F4 — Overstated 12-bit savings, Engram cache sizing mismatch, and misnamed `trimResident`: PARTLY RIGHT.**
   - *E3:* Ideal 4/16 = 59 MB (0.26 ms) ignores 1-byte/128-block max-exponent headers + exception encoding (and `layers.0.hc_attn_fn` has 33.3% dirty blocks). Realistic GPU-aligned block fallback saves **18.5% (~43 MB, ~0.19 ms at 231 GB/s, 0.16 ms at 273 GB/s)**; in-band 14-code escape saves **~23% (~54 MB, ~0.23 ms)** (`verify_numbers.py`). Still costs ~185–193 MB extra VRAM because prefill reads BF16 (`block_prefill_moe.zig:74`, `block_prefill_mhc.zig:64`).
   - *E5:* Whole-row 4-gram caching (10K × 51.2 KB/rank across L1+L14 = 512 MB BF16, bit-exact) matches 19% prose / 30% code → 0.13–0.20 ms, **but** `measure.py:84-94` simulated *three* 10K caches (1.54 GB BF16, or 3.07 GB FP32 because splitting K into 3 BF16 partial sums breaks bit-exactness) on repetitive notes/Zig source, and conditional skip doubles CUDA graphs (`GRAPHS_MAX=24`).
   - *F4:* No `trimResident` exists in `#344` (`Q/eng-344/zig/src/sessions/store.zig`); the function is **`enforce`** (`store.zig:621`). Its leaf path needs no extra guard (`idleLeaf` line 617, `evict` line 553), **but** its `members` loop (`store.zig:652`) *does* need and have an explicit `extra.job != null` guard because `drop()` (`store.zig:532`) does not check `job`.

## 2. Full Audit Table (A1 to F7)

| ID | Verdict | One-line evidence |
|---|---|---|
| A1 | wrong | Mixes median 63.09 tok/s (`rep=0`) with pooled 35.19 ms & 2.248 deltas/rnd (63.88 tok/s); 70 needs −3.08 ms / +0.215 (`verify_numbers.py`). |
| A2 | confirmed | 3 prompts span 60.6–68.4 tok/s (`SD=3.95`, CV 6.2%); 80% power for +2–3% needs ~33–75 paired prompts (`verify_numbers.py`). |
| A3 | confirmed | `R/docs/research/micro26/four/pr/0173..0176*.patch` touch only prefill (`ced.zig`, `pfdense`, `mhc_pf.cu`, `x3gm3.cu`). |
| B1 | confirmed | `../../data/accept-20261222.jsonl`: 873/1,377 (63.4%) wasted drafts on 1,836 solo >90K rounds came from `keep==1` (`verify_numbers.py`). |
| B2 | partly right | `../../data/emc_estimate.py` outputs +0.095/+0.264, but `sum(mix)=1.0088`, wrong `0.252` target, bin4 `0.978→0.977`, fixed depth/cost. |
| B3 | partly right | Off (`baseline-env.rank0:55`), skips `top_k>0`/`min_p>0` (`sampling_gpu.zig:111`), **omits** that it also disables `MARKOV_FULL=2` (`dspark_dev.zig:205`). |
| B4 | wrong | No local `−9%` receipt (`TensorWeightless` lost 13–18% in a bundle); *our* `TF_DSV41_EMC=1` itself disables fast draft paths (`dspark_dev.zig:126-363`). |
| B5 | wrong | X8 −0.87 ms was on `eng100.log` (57.87→59.39 tok/s, +EMC→62.2); on pooled W1/1 gives 68.3, ignoring `MARKOV_FULL` loss & higher depth. |
| B6 | partly right | Depth ≤0.3% (`main:todo.md:33`) & trees slower (`TensorWeightless:107-126`) confirmed; isolated sampled proposal temp unmeasured (`GITHUB_RECIPES.md:55`). |
| B7 | confirmed | All 5 wired on `MARKOV_FULL=2` at `top_k=20` (`dspark_dev.zig:433-434`, `dspark_slots_device.zig:31`), unmeasured; non-full paths ignore `_TAIL`. |
| C1 | wrong | Real decode (`accept-20261222.jsonl`) has R2→3 = 3.59 ms > R3→4 = 3.36 ms; `calib_gpu.zig:85-115` fixed prompt artifact; 4.10 ms is `fixed-p6` outlier. |
| C2 | wrong | 3.047 ms `commit→choose` is GPU drafter (`fixed-p6` draft 3.279 ms, `phases_exp1` `draft.wait=3.507`, `commit+spec+host=0.081 ms`), not host gap. |
| C3 | confirmed | `main:plans/sm-partition.md` 35.0 vs 33.5 ms (32/48 SMs); `headers.json` 1-row weights 3.78–4.55 GB = 16.4–19.7 ms at 230.9 GB/s. |
| C4 | confirmed | `R/docs/research/micro26/overnight/RESULTS.md:55-61`: variants 34.37–34.83 ms vs controls 34.57–34.65 ms; X8 33.82 ms. |
| C5 | confirmed | `profile-139-prof.json` & `profile-188a-pm.json` have `windows: 0`; `2026-12-20_phases_exp1.json` is host phase timers only. |
| D1 | confirmed | `R/todo.md:86` (`0143` MoE direct RDMA: 0.0 ms, 34.3 vs 34.4 ms); `continue.md:46` (`0147` decode PDL: 0.0 ms, dropped). |
| D2 | confirmed | `2026-12-25_unselected_patches_audit.md:634-646`: `0160` `ROCE_HALVES` tested 23 Dec, 0% gain (<0.1 ms wire ceiling at C=1). |
| D3 | confirmed | `unselected_patches_audit.md:621-630` (`0159` hugepages: 33.63 vs 33.47 ms); FP8/BF16/FP16 main-model changes alter 9–19/23 outputs. |
| D4 | partly right | 2,400 MHz cap & 84°C confirmed (`main:todo.md:19`, `repo_review:421`); the specific "0.6 ms at best" ceiling has no receipt here. |
| D5 | partly right | SM split hurts 1 writer (`main:plans/sm-partition.md`); the synthetic "131 to 23 ms" pause reduction has no receipt in `R` or `W/evidence`. |
| D6 | confirmed | No scattered-vs-contiguous expert read probe exists in `R` or `W/evidence` (nor a receipt for `measure.py:13`'s 230.9 GB/s probe). |
| E1 | confirmed | `measure.txt:2-8` entropy ≥7.9988 b/B (`xz 100%`); `headers.json` EXL3 share is 89–93% of 3-row round weights (`verify_numbers.py`). |
| E2 | partly right | Conclusion holds, but Engram also runs token-only at **layer 14** (`engram_hash.zig:32`), not only layer 1. |
| E3 | partly right | Router 157.3 + mHC `fn16` 78.6 = 235.9 MB/rank; with block exponent + exceptions, real saving is 18.5–23% (**43–54 MB, 0.16–0.23 ms**), not 59 MB / 0.26 ms. |
| E4 | confirmed | Correctly withdrawn: prefill reads BF16 (`block_prefill_moe.zig:74`, `block_prefill_mhc.zig:64`), so keeping 12-bit adds ~182–193 MB/rank. |
| E5 | partly right | 4-gram whole-row 10K cache = 512 MB BF16 → 19%/30% = 0.13–0.20 ms; `measure.py` used 3×10K (1.54 GB BF16 / 3.07 GB FP32) on non-reply text. |
| E6 | confirmed | `markov_w2` FP8 = 16.55 MB/rank × 3 = 49.65 MB (0.215 ms total at 231 GB/s); 0.5–1 GB holds ~4K–15K `prev` rows → ~0.1 ms max. |
| E7 | wrong | Break-even for 0.7 ms needs **≥97.56%** coverage; held-out notes 95.6% (−1.09 tok/s), cross-domain 77–86% (−5.8..−9.9 tok/s); ignores `0135 v2`. |
| E8 | confirmed | `headers.json`: routed expert trellises = 98.52 GB/rank / 384 = **256.57 MB/rank** (1.11 ms at 231 GB/s, 0.94 ms at 273 GB/s) > E3+E5+E6. |
| F1 | confirmed | `R` `c01e1bd` diff proves old `ec5806e` returned `!diskFault` pre-vote; `Q/eng-344/.../store_ram.zig:43-62` `errdefer` rolls back locally only. |
| F2 | confirmed | `Q/eng-344/.../store.zig:382-387` votes all park errors; `sessions_gpu.zig:213` + `graphs.zig:240-315` run `Agreement` on CUDA stream (CPU OOM still logs & drops). |
| F3 | confirmed | `R` `0c1ecec` merges `c01e1bd` (#341) with `0157-0158`; `Q/eng-344/.../store.zig:382` uses the same vote for async parks. |
| F4 | partly right | No `trimResident`; it is `enforce` (`store.zig:621`). Leaf checks `idleLeaf`/`evict`, **but** `members` loop (`store.zig:652`) explicitly guards `extra.job != null` before `drop()`. |
| F5 | confirmed | `R/scripts/config.sh:331` defaults `WORKER_SESSIONS_DIR` to `\$HOME/...`, mounted unquoted in `R/start.sh:764-765`; quoting breaks both `$HOME` & `~`. |
| F6 | confirmed | `#347` `tf_exl3_combine_add_f16` omits `if (w != 0.f)`; `prefill_glue.cu:213` `__float2half` can zero tiny `w` while FP16 `y` overflows >65,504 to `inf` → `NaN`. |
| F7 | confirmed | `#344` (`0c1ecec`) stacks on `#341` (`c01e1bd`) and relies on `0152`'s vote fix for safe multi-rank async park failures. |

## 3. What Was Missed

- **Baseline parity blocker:** `followup/RESULTS.md:26-28` shows **11/20** sequential greedy inputs already diverge between `DRAFTS=1` and `DRAFTS=0` (plus concurrent replay drift). Any change altering verify row counts can shift cuBLASLt rounding (`#357`).
- **Tight VRAM budget:** Worker `MemAvailable` already dipped to **4.64–5.03 GiB** (`followup/RESULTS.md:29`) vs the 3.5 GiB graph floor / 5.5 GiB gate. Adding X8 (+150 MiB), 12-bit (+185 MB), Engram cache (+0.5–1.5 GB), or Markov cache (+0.5–1.0 GB) without a shared memory budget risks graph eviction or OOM.
- **Proven win still OFF in baseline:** `TF_DSV41_ENGRAM_X8=0` (`baseline-env.rank0:63`) despite being built, bit-exact, and measured at **−0.87 ms** (~+1.6 tok/s).
- **Unmeasured `U` (distinct routed experts/layer):** E8 proved 1 expert/layer = 1.11 ms, yet actual `U` at R=2..4 is never logged. Measuring `U` bounds how much of 35.2 ms is irreducible weight traffic vs recoverable overhead.
- **Unexplored bit-exact decode ideas:** Full-vocab quantized drafter head (`0135 v2` INT4: −0.23 ms, 0% coverage loss; INT3/FP4 could double that), tighter `x3ld` shared-expert grid `min(6R,384)+1` and warp-local narrow router rank (`2026-12-26_independent_micro_sweep.md:29-45`), and 96K context-scaling overhead (~1.6 ms vs 24K).
- **Definition of "unchanged output":** EMC changes same-seed tokens (same distribution, different draw); `DRAFT_ALPHA/BETA/TOPP` and kernel wins are bit-exact.

## 4. Revised Work Order & Is 70 Tokens/s Reachable?

The old order puts two dead ends (**row cost**, **gap between checks**) and a likely regression (**static drafter word list**) ahead of the only diagnostic that explains where 35.2 ms goes (**decode profile**). Enable already-proven **`TF_DSV41_ENGRAM_X8=1`** first (**−0.87 ms**, +1.6 tok/s; 63.88→65.5 tok/s pooled), then run the seven items in this order:

1. **Decode profile** — *0 ms direct; unlocks the 6–9 ms non-weight gap + measures actual `U` and drafter breakdown.* Basis: `C5`, `headroom_review.md:120` (1 short run on both Sparks).
2. **Drafter weights (`DRAFT_ALPHA/BETA/_TAIL/TOPP`)** — *0 to +1.5 tok/s (unmeasured).* Basis: config-only, 0 B VRAM, bit-exact, active on `MARKOV_FULL=2` at `top_k=20` (`dspark_dev.zig:433`); sweep 50 matched prompts/setting (`A2`).
3. **EMC (only if distribution-preserving, not same-seed-exact, is allowed)** — *+1.5 to +2.5 tok/s (+0.05..+0.10 tok/rnd net).* Basis: `emc_estimate.py` ceiling + real implementation must wire `EmcProposal` into `MARKOV_FULL=2` (`dspark_dev.zig:205`) and `top_k` (`sampling_gpu.zig:111`), or it regresses. *Skip if strict same-seed output is required.*
4. **12-bit packing (router + mHC)** — *+0.3 to +0.4 tok/s (−0.16..−0.23 ms).* Basis: `verify_numbers.py` real overhead (43–54 MB/rank), costs +185 MB/rank VRAM (`E4`); only do if profile shows router/mHC exposed and RAM allows.
5. **Drafter word list** — *Do NOT ship static shortlist (−1 to −10 tok/s expected).* Basis: ≥97.56% break-even vs 77–95.6% held-out coverage (`verify_numbers.py`). Replace with full-vocab quantized drafter head (`0135 v2` INT4: proven −0.21..−0.25 ms, +0.4 tok/s) or `+ctx` dynamic shortlist if offline replay hits >98%.
6. **Row cost** — *~0 ms at R=4.* Basis: real decode R=3→4 (3.36 ms) < R=2→3 (3.59 ms) in `accept-20261222.jsonl`; revisit only if item 1 exposes a real R=2..4 kernel cliff.
7. **Gap between checks** — *~0–0.2 ms (drop).* Basis: 3.05 ms is the 3.28 ms GPU drafter (`phases_exp1`: host/commit/spec = 0.08 ms), not hideable host work.

**Is 70 tokens/s reachable without changing the output?**
- **Strict unchanged output (same seed, bit-exact):** **Unlikely (~66–68 tok/s realistic ceiling on 96K W1/1).** From pooled `63.88 tok/s` (`35.19 ms`), 70 needs **−3.08 ms** (or +0.215 tok/rnd). X8 (−0.87 ms) + full-vocab INT4 drafter head (−0.23 ms) + plausible decode-profile kernel/overhead wins (~0.5–1.0 ms) + any drafter-weight tuning (~0–1 tok/s) still fall ~1–2 ms short because ~89–93% of weights are incompressible EXL3 (`E1`) on a saturated memory bus (`C3`).
- **Same distribution (allowing EMC inside `MARKOV_FULL` + `top_k`):** **Borderline / stretch on the 3-prompt W1/1 benchmark (~68–70 tok/s)** if X8 (−0.87 ms) + net EMC (+0.07..+0.10 tok/rnd) + drafter weights + ~0.5–1.0 ms from the decode profile all land—and **not reachable** on harder workloads like `eng100.log` (57.9→59.4 tok/s, 1.995 tok/rnd).
