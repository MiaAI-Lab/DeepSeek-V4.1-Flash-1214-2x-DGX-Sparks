> **Gap between two verifications (0720): comparison of the two versions.** Written by an AI agent and published with only paths and names changed. Nothing in it was run on the Sparks. Patch: ../../patches/.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md)

# 0720 Gap Reconcile (v2 Additive Merge): `gap-a` + `gap-b`

**Hand-in:** `0720-gap-host-work-behind-the-draft.patch` (`git diff base..HEAD`, `ce801c33..3873a83f`, off by default), `gap_ab.py`, `log_gap.py`, `host_cost.py`, `analyze_gap.py`.
**Verdict:** Additive union of **every** feature, counter, wiring site, test, and script from `gap-a` and `gap-b` under one switch `TF_DSV41_GAP`, with all defects repaired. **Should go to the Sparks for A/B measurement** (off by default, bit-exact, compares both warm alternatives on hardware).

## 1. Hunk-by-Hunk Inventory (`gap-a`, `gap-b`, v1 -> v2)

| # | Item (source) | Status in v2 | Notes / switch value / evidence |
|---|---|---|---|
| 1 | Switch `TF_DSV41_GAP` word-set + strict rules + docs (`version A`) | **in** | Extended to 5 words: `count`, `collect`, `head`, `shared_keep`, `spec_warm`; `0` off, `1` all (`31`) |
| 2 | Switch `TF_DSV41_GAP_OVERLAP` 0/1 flag (`version B`) | **same as #1** | Merged into `TF_DSV41_GAP` (one switch for one setting; no duplicate env names) |
| 3 | Boot rank agreement `bootWire` packed into `imageWire` (`version A`) | **in** | Widened to `u5`; `bootWire(x, y, 0) == imageWire(x, y)` (0 wire bytes changed when unset) |
| 4 | Separate second boot frame `gapWire` (`version B`) | **out** | Evidence: `cuda_model.zig:231` sends an extra `protocol.agree` frame when unset, violating off-by-default wire parity (`session_protocol.zig:135` verifies `bootWire` has 0-byte unset diff and refuses every mismatch) |
| 5 | Deferred lone draft wait via `draft_begun` + `Engine.settle()` flush (`version A`) | **in behind `collect`** | Flushes on `open`/`pieces`/`detach`/`discard`/`release`; guards `!timed`, `!finished`, `!structured`, `depth>0`, `!wideRound`, `sp.covers` |
| 6 | Deferred lone sampled draft + `flushJoin` (`version B`) | **same as #5 (repaired)** | Repaired: `Engine.settle()` fixes `version B`'s unsettled-pass bug on `detach` (proved by host probe: `x.spec.?.begun == true` after `detach` on `version B`), plus `timed`/`covers`/`finished` guards |
| 7 | Lone whole-window `keep` beside DSpark (`version A`: when moved; `version B`: `keep_full_lone=true`) | **in behind `collect` (repaired)** | Runs in `lane_gap.begun` whenever `!finished and st.unkept and sp.matchesIngest` (even when `collect` stays). Repaired `version B`'s unconditional `keep_full_lone=true`: with `SPEC_DRAFT=0`, `Batch.keep` clears `b.pend[slot]=null` (`batch.zig:359`) before `tapsOf` (`batch.zig:194`), causing `dspark_rows.locate` (`dspark_rows.zig:238`) to return `src=-1` and wipe DSpark ring context (`dspark_slots_ingest.zig:141`) |
| 8 | Post-`conclude` exact `row0` Engram warm beside DSpark (`version A`: lone; v1: +shared) | **in behind `collect`** | Zero extra warms on EOS/budget-cut; runs in `begun` (lone) and `drafting` (shared/stayed when `matchesIngest`); exact `base` call tape |
| 9 | Speculative `row0` Engram warm right after `sp.run` (`version B`: `warmSpeculated`, `consumeWarmed`, `forget`) | **in behind `spec_warm`** | Added in v2 as hardware-selectable alternative (and composable with `collect` / `1`); `forget` wired in `prefill`/`begin`/`retire` and finished-stream `drafting`; `issued == used + missed` |
| 10 | Shared-round early `keep` before `draft` (`version B`: `shared_round.zig`, `keep_before_draft`, `matchesIngest`) | **in behind `shared_keep`** | Added in v2; fires on `S>=2` only when `sp.begun` and `sp.matchesIngest` holds for every window, else logs once and falls back (`shared_keep_fallback`) |
| 11 | Both-rank split head graph launch before Engram arm/backups/bookkeeping (`version A`: `batch.zig`, `batch_graph.zig`) | **in behind `head`** | Repaired in v1: `Program.of` requires `taps_at == null or taps_at.? >= split` so synthetic heads writing `w.taps` cannot skip `taps_mark`; `b.tab.stage` billed to `stage_ns` |
| 12 | Rank-0 round histograms (`choice`/`wait`/`turn`), `Why` stays, live guess ceiling (`version A`: `gap.zig`) | **in** | Active for `count` or any word; 0 clock reads when unset; `Span` extended with `max_ns`/`maxUs` (carrying over `version B`'s `commit_to_choice_max_ns`) |
| 13 | Always-on `clock_gettime` in `policy.zig` when switch unset (`version B`) | **out** | Evidence: violates off-by-default ("no new clock reads when unset"); `gap.Rounds` (`#12`) measures the same span with outlier filtering, p50/p95/mean/max behind `TF_DSV41_GAP=count` |
| 14 | `early_flushed` (`flushed_join`), `shared_kept`/`fallback`, `spec_warm` counters (`version B`) | **in** | Added in v2 via `DraftRequest.early_flush` + `Rounds` fields, printed in `dsv41 gap:` |
| 15 | Both-rank `Batch` window histograms (`first`/`rest`, `early`, `Late`) (`version A`) | **in** | Logged at `Batch.deinit` as `gap (rank N):`; guarded `Launches.done` with `if (g.out != 0)` |
| 16 | Serving & CLI wiring (`version A`: `serve_engine.zig`; `version B`: +`serve_lanes.zig`, `draft/drive.zig`) | **in** | Added `serve_lanes.zig` and `draft/drive.zig` wiring in v2 (all 3 call `reportSpec()` -> `g.report()`) |
| 17 | Two-rank production `Batch` driver-tape golden tests & 11x5x2 emitter check (`version A`: `batch_gap_test.zig`) | **in** | Extended in v2 to verify unset/`count`/`collect`/`shared_keep`/`spec_warm` match `base` tape and `head`/`1` match moved tape, plus `w.taps` synthetic head guard |
| 18 | 150-seed multi-writer/cancel/handover/budget/timed tests + `SPEC_DRAFT=0` / `detach` / combo tests (`version A` + `version B`) | **in** | Extended in v2 (`draft/gap_test.zig`): every word alone, 5 combos (`10,18,24,14,31`), `SPEC_DRAFT=0` 1&N writers, `spec_warm` budget-cut & EOS, `detach`+`adopt`+join+cancel settling `!x.spec.?.begun` |
| 19 | Analysis & A/B scripts (`version A`: `gap_ab.py`, `log_gap.py`, `host_cost.py`; `version B`: `analyze_gap.py`) | **in** | All 4 copied under `out/` |

## 2. Repairs Made Across v1 + v2

1. **`detach` unsettled GPU pass (`version B` defect, fixed via `version A`'s `Engine.settle()`):** `engine.zig:578` flushes `e.late.begun` via `flushEarly` before `stage_rounds.drain`, so `handover.detach`, `discard`, `open`, and `pieces` all settle `x.spec.begun` (`draft/gap_test.zig:413` proves `!x.spec.?.begun` and `early_flushed == 1`).
2. **Unconditional `keep_full_lone=true` DSpark ring wipe (`version B` defect):** Replaced with `sp.matchesIngest`-gated eager keep in `lane_gap.begun` (so `Batch.keep` never clears `b.pend` before `tapsOf` when `SPEC_DRAFT=0` or on an ingest miss; verified in `draft/gap_test.zig:367`).
3. **`e.cfg.timed` & budget-cut deferral (`version B` defects):** `lane_gap.blocked` refuses deferral on `timed`, `finished`, `structured`, `depth == 0`, `wideRound()`, or `!sp.covers(...)`.
4. **Boot wire & unset clock reads (`version B` defects):** All 5 bits packed into `bootWire` (0 bytes changed when unset) and all timers gated on `x.gap != null` / `b.gaps != null`.
5. **Minor `version A` repairs:** `batch_graph.zig:33` checks `taps_at == null or taps_at.? >= split`; `lane_gap.zig:28` runs `try target.keep` (updating `st.len`) before `warm`/`st.warmed`; `batch.zig:251` laps `b.tab.stage` to `stage_ns` under `head`; `gap.zig:254` guards `if (g.out != 0)` in `Launches.done`.

## 3. Settled Disagreements

- **Expected W1 gain (`version A` 0.07–0.12 ms/rd vs `version B` 0.25–0.55 ms/rd):** Settled via `python3 host_cost.py` on `2026-12-20_phases_exp1.json` (`[M]`, Sparks, 4,353 windows): `keep` is **0.0226 ms** (`0.0103 ms/rd` on 45.7% full-accept rounds, not `version B`'s guessed 0.08–0.15 ms/rd), and **all timed host work combined is 0.236 ms/rd** (`prep 0.0526`, `stage 0.0290`, `launch 0.0744`, `keep 0.0226`, `spec 0.0428`, `commit 0.0125`, `pass_host 0.0016`). `version A`'s 0.07–0.12 ms/rd matches the measured ceiling.
- **3.05 ms gap & early-guess DSpark falsification:** Verified via `python3 log_gap.py` and `python3 analyze_gap.py` (`[C]` from `[M]` `../../data/accept-20261222.jsonl`): `commit -> choose` median **3.052 ms** (`n=1,828`, invariant to rows 2/3/4 and keep 1..4; **3.600 ms** on 5-draft passes; **0.66–0.94 ms** during `check_passes=8` syncs) = GPU `d.wait()` (`3.507/3.509 ms` `[M]` Dec 20). Early-guess DSpark hits only **8.7–8.8%** (`45.4–45.7%` all-acc, `31.0–31.3%` with held draft, mean `q=0.280`) and cannot pay.
- **Post-`conclude` exact `row0` warm (`collect`) vs post-`sp.run` speculative warm (`spec_warm`):** Unbenchmarked on Sparks (`spec_warm` starts ~5–20 us earlier `[G]` at the cost of 1 extra warm on EOS/budget-cut); **both kept** behind `TF_DSV41_GAP` for Spark A/B.

## 4. Verification on Host (x86, no GPU; no CUDA `.cu` changes)

- **Clean `base` apply:** `git apply --check 0720-gap-host-work-behind-the-draft.patch` -> exit 0.
- **Baseline 9 steps on clean `base` + patch:**
  `~/.local/zig017/zig build -j3 --summary failures compile-dsv41-server test-dsv41-{bounds,cuda,serve,env}-host test-dsv41-{forward,state,kv,draft}` -> **1,420/1,438 passed, 7 skipped, 11 failed** (exact 11 pre-existing failures from `../../data/baseline-host-tests.txt`; **+21 new passing tests** over base's 1,399).
- **Extra 9 lane/device/serve steps:**
  `~/.local/zig017/zig build -j3 --summary failures test-lanes-host test-dsv41-device-host test-dsv41-startup-env-host test-lane-{invariance,slot-reuse,strand,interrupted}-host test-lanes-stage-host test-dsv41-serve-line-host` -> **exit 0, 0 failures**.
- **Style & static checks:** `zig fmt --check` exit 0; `python3 tools/zig/lean_check.py` + `lean_new.py` vs `../../data/baseline-lean.txt` -> **639/639, 0 new**; `env_names.py` -> 0 issues for `TF_DSV41_GAP`.

## 5. Expected Gain & Spark Test Plan

- **Expected gain `[C]`:** W1 solo **0.07–0.12 ms/rd** (`+0.13 to +0.22 tok/s` at 63.1): `head` 0.03–0.055 ms (`[M]` Dec 20 `stage 0.029 + launch 0.074` minus rowtab/launches `[G]`), `collect` host/SSE/planner 0.02–0.05 ms `[G]`, early full `keep` 0.010 ms (`[C]` `0.0226*0.457`), early `row0` warm ~0.01 ms `[G]`; W2–W6 shared adds `shared_keep` (~0.045–0.09 ms/rd `[C]` `S*0.0226` for S=2..4). Does not close the 3.6 ms to 70 tok/s alone.
- **Sparks A/B plan (production env `evidence/baseline-env.rank0/1` + `TF_DSV41_CALIB_FILE=/cache/fixed-p6.json` + `TF_DSV41_ACCEPT_LOG=/cache/gap-<arm><n>.jsonl` on rank 0; identical `TF_DSV41_GAP` on both ranks):**
  1. **W1 primary (exact-warm vs spec-warm vs count):** 96K cached, fixed seed, 3 prompts x 1,500 tokens (~2,000 rounds/run), restarts between runs, order `count`, `collect,head,shared_keep`, `1`, `1`, `collect,head,shared_keep`, `count`. Run `python3 gap_ab.py` on `(count vs collect,head,shared_keep)`, `(count vs 1)`, and `(collect,head,shared_keep vs 1)` to settle `collect` exact warm vs `spec_warm` on real Engram I/O.
  2. **Single-word isolation (if needed):** Run `collect` alone (moves `commit -> choose`) and `head` alone (moves `choose -> commit`) against `count` to isolate any cold-Engram stall in layer 1.
  3. **W2–W6 multi-writer & lifecycle:** Run `count`, `shared_keep`, `collect,head,shared_keep`, and `1` on W2–W6 with mid-reply cancel and session save/resume. Inspect `dsv41 gap:` and `gap (rank N):` on SIGTERM.
  4. **Pass:** Byte-identical replies; `gap_ab.py` reports identical rounds and PASS (trimmed mean <= `-0.05 ms`, 95% CI < `0`); >= 95% W1 rounds moved, 100% windows `head` first on both ranks, W2–W6 `shared_kept > 0` and round time <= `count` (+0.5% noise band).
  5. **Fail:** Any token/draft/depth mismatch (abort immediately, leave unset); if `1` trails `collect,head,shared_keep` or `head` regresses `choose -> commit` (cold Engram row stalls layer 1), drop that word and keep only the winning subset.
