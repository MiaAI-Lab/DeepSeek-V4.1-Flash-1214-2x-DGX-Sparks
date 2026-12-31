> **The gap between two verifications, version B.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. This version's patch is not published. Its expected gain is larger than all timed host work of a round.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# DeepSeek-V4.1 TP2 Verify-to-Verify Gap Analysis & Patch 0720

**Patch:** `0720-gap-overlap.patch` (`base..HEAD`, `ce801c33..a57d7523`, off by default)
**Switch:** `TF_DSV41_GAP_OVERLAP=1` (0/1 flag, default `0`, rank-agreed via `session_protocol.gapWire`)
**Analysis script:** `python3 analyze_gap.py`

---

## 1. Evidence Summary & What the 3.05 ms Gap Actually Is

From `../../data/requests.csv` (W1/1: 24 solo ~96K-context requests, 2,032 rounds) and `../../data/accept-20261222.jsonl` (9,181 events, 3,826 rounds):

- **Baseline W1/1 `[measured]`:** 35.192 ms/round, 1.949 drafted/round (mean 2.949 rows), 2.256 decode tokens/round (`2552 + 2032 = 4584` over 2,032 rounds; 63.1 tok/s served, 64.1 tok/s pure decode).
- **`fixed-p6.json` `[measured]`:** `verify[0..5] = [22.802, 27.527, 30.030, 34.126, 36.744, 39.129]` ms; `draft_narrow = [3.279, 3.872, 4.284, 5.202]` ms; `draft_wide = [3.611, 4.732]` ms.
- **`acclog.commit -> next acclog.choose` gap `[measured]`:** median **3.052 ms** (mean 3.073 ms) across `n = 1,828` consecutive long solo drafted rounds (`start >= 90K`).
  - Invariant to verified rows (`rows=2`: 3.056 ms, `3`: 3.042 ms, `4`: 3.055 ms), kept rows (`keep=1..4`: 3.059 / 3.040 / 3.046 / 3.058 ms), and full vs partial accept (`all_acc=True`: 3.052 ms, `False`: 3.052 ms).
  - **Proof it is the in-flight GPU DSpark pass (`d.wait()`), not host overhead:**
    1. During the first `check_passes = 8` passes (when `dspark_slots_device.zig:457` syncs before `acclog.commit`), the gap is **0.663–0.943 ms** (`r=2->3`: 0.943, `3->4`: 0.663, `5->6`: 0.920 ms); once `check_passes` completes at `r=6->7`, the gap jumps to **3.101 ms**.
    2. When DSpark width switches from `W=3` (`most_next=3`) to `W=5` (`most_next=5`), the gap jumps by `+0.53..+0.58 ms` (`3.056 -> 3.587 ms` at 96K; `3.033 -> 3.614 ms` at 393K), matching `draft_wide[0] - draft_narrow[0] = 0.332 ms` plus W=5 chain overhead.
    3. Multi-writer gaps track `draft_narrow[S-1]` (`1->1`: 3.023, `2->2`: 3.245, `3->3`: 3.851, `4->4`: 4.500 ms), and stream-exit transitions double (`2->1`: 6.603, `3->2`: 8.021, `4->3`: 8.188 ms) because `spec.take` misses with `.slots` and launches a second DSpark pass.

---

## 2. Exact Solo Round Timeline Across Both Ranks (Baseline `base`)

| Phase | Rank 0 (Host + GPU `runner.stream` / `side.stream`) | Rank 1 (`forward_follow.zig`) | Exposed? |
|---|---|---|---|
| 1. Target verify L0..L39 | `Batch.window`: `b.settle()` (if prev full-accept -> RDMA `op_rows_keep` + 3 `carry` kernels), `op_rows`, `stageEngram` (`armEngram`), replay row graph (~31–32 ms `[measured]`) | Receives `op_rows_keep` (if any), `op_rows`, `armEngram`, replays same row graph + TP2 collectives (`f.comm`) | Critical path |
| 2. L39 `taps_mark` -> DSpark ingest | `side.stream` waits `taps_mark`, runs `dspark_slots_ingest.zig:19` behind L39 attn + MoE + LM head + sampling | Same `side.stream` ingest behind L39 tail | **Already hidden** |
| 3. Sampling -> DSpark launch | `sampling_gpu.zig:657` records `x.done` **before** `afterSample -> tryLaunch`; queues graphed FULL3/FULL5 DSpark (~3.28 ms `[measured]`) on `runner.stream`, returns to host | Same `afterSample -> tryLaunch` inside `op_rows`; returns to `follow()` wait loop | GPU runs DSpark |
| 4. Host commit (during DSpark) | `Lanes.speculate -> takeDevice` (`d.mark()`), `conclude()`, `acclog.commit`, partial `keep` only (`path < rows`, 54.6%) | Receives partial `op_rows_keep`, enqueues 3 `carry` behind DSpark | **Hidden behind DSpark** |
| 5. **`d.wait()` stall** | `Lanes.draft -> x.settle -> devFinishRound -> d.wait()` sleeps **~3.05 ms `[measured]`** | Waiting in `follow()` loop | GPU busy (~3.05 ms) |
| 6. **Post-`d.wait()` GPU-idle bubble** | (a) `warm(row0)` at `lanes.zig:559` (after `settle`!) + `warm(ws)` at `:605`; (b) `deliverReady()` (SSE), `SchedHost.after()`, `status.noteLive()`, `admitted()`/`plan()`; (c) deferred full-accept `b.settle()` on next `Batch.window` (45.4% of rounds) | Receives `op_engram_warm` (x2) + deferred `op_rows_keep` while **GPU is idle** | **EXPOSED (~0.3–0.6 ms `[estimated]`)** |

---

## 3. Why Early-Guess DSpark Before LM Head Cannot Pay on TP2 GB10

We falsified starting DSpark speculatively before target LM head + sampling on an "all-accepted" guess:

1. **Hit rate is only 8.8% `[computed]`:** DSpark row 0 requires `anchor = c[acc]` (the bonus token produced by target LM head + sampling). On the 1,828 long solo rounds in `accept-20261222.jsonl`, all drafts accept on 45.4% of rounds, only 31.3% also hold an unverified draft `held[k]` (`k < most`) to guess `anchor`, and its calibrated acceptance `mean q[k] = 0.280` -> **`0.313 * 0.280 = 8.8%` overall hit rate** (88%+ misses on attempted rounds).
2. **Collective & bandwidth contention `[computed]`:** DSpark runs 10 `comm.allGather` calls on the shared `f.comm` communicator used by L39 attn/MoE and target sampling (risking collective ordering hazard/serialization). On GB10 (273 GB/s unified memory bandwidth), target LM head (248.2 MB/rank) + DSpark are both memory-bandwidth bound, so concurrent execution cannot hide DSpark latency while each 88% miss wastes ~3.28 ms.

---

## 4. What Patch `0720` (`TF_DSV41_GAP_OVERLAP=1`) Does

Targets the **genuinely exposed post-`d.wait()` GPU-idle bubble** with zero speculation risk and bit-exact output:

1. **Early `row0` Engram warm (`draft/gap_overlap.zig`, `draft/lanes.zig`):** Issues read-only `x.target.warm(row0)` right after `sp.run()` in `Lanes.speculate()` (1 and N writers), overlapping NVMe/SSD Engram reads on both ranks with the entire 3.05–4.50 ms DSpark pass; skips redundant post-`settle` `row0` warm on hit and re-warms pre-`settle` on mismatch/fallback.
2. **Eager full-accept lone `keep` (`keep_full_lone = true`):** Executes `Batch.keep(0, rows-1)` during the in-flight DSpark window on the 45.4% full-accept solo rounds instead of deferring `op_rows_keep` + 3 `carry` kernels + `sess`/`tailAfter` to the next `Batch.window`'s `b.settle()`.
3. **Shared-round early `keep` (`shared_round.zig`, `keep_before_draft`):** On `S >= 2` rounds where every window's committed path matches an in-flight begun speculation (`sp.matchesIngest`), overlaps `e.backend.keep(windows, paths)` before `ask(e, requests)` / `d.wait()`, falling back cleanly otherwise.
4. **Deferred lone speculative draft (`late_draft.zig`, `engine.zig`, `pieces.zig`, `open.zig`):** Defers `Lanes.draft()` (`d.wait()`) past `familyRound`/`step` return **only** when `sp.isBegunFor(slot)` is true, so `deliverReady()` (SSE), `SchedHost.after()`, `status.noteLive()`, `admitted()`, and `plan()` run in parallel with GPU DSpark. Any 2nd writer (`beginStream`/`addStream`/`piece`/`finishStream`) flushes `e.late` cleanly before touching the backend; cancel/detach/EOS drops it cleanly with zero trace.
5. **Counters & rank agreement:** `gap_overlap.State` tracks `early_warm_issued/used/missed`, `eager_full_keep`, `shared_early_keep`, `deferred_drafts/flushed/cancelled`, per-reason misses (`not_begun`, `stream_ended`, `preempted_by_join`, `warm_mismatch`, `shared_keep_fallback`), and `Policy.commit -> Policy.choose` timing (`commit_to_choice_count/ns/max_ns`). `cuda_model.zig` checks `session_protocol.gapWire` on both ranks at boot.

---

## 5. Expected Gain (Honest Accounting)

- **Overlap gain from `0720` alone `[estimated]`:** **+0.25 to +0.55 ms/round** (`+0.5 to +1.0 tok/s` on W1/1, `63.1 -> ~63.6–64.1 tok/s`), derived from eliminating exposed post-`d.wait()` host/SSE/planner work (~0.15–0.30 ms `[estimated]`), deferred full-accept `op_rows_keep` + 3 `carry` on 45.4% of rounds (~0.08–0.15 ms `[estimated]`), and moving `row0` Engram warm 3.05 ms earlier (~0.05–0.15 ms `[estimated]`).
- **Remaining gap to 70 tok/s `[computed]`:** Reaching 70 tok/s at 2.256 tok/rd requires `32.2 ms/round` (`-3.0 ms/round` below 35.19 ms). Because the 3.05 ms gap is the GPU-bound DSpark pass itself, closing the remaining ~2.5 ms requires reducing **DSpark execution time** (e.g., narrower W=2/compact kernels, lower-bit DSpark weights) or **target verify time** (32.1 ms), not host-side scheduling alone.

---

## 6. Verification & Open Risks

- **Host tests run (no GPU available here):**
  - `test-dsv41-draft` + `test-dsv41-env-host` + `test-dsv41-diagnostic-integration-host` + `test-dsv41-startup-env-host` + full baseline suite (`compile-dsv41-server`, `test-dsv41-bounds-host`, `test-dsv41-cuda-host`, `test-dsv41-serve-host`, `test-dsv41-state`, `test-dsv41-kv`, `test-dsv41-forward`): **1,371 passed, 7 skipped, 11 failed** (exact 11 pre-existing failures from `../../data/baseline-host-tests.txt`, 0 new).
  - Direct `core/lanes` suite (`zig test` on `lanes.zig`, incl. `late_draft_test.zig`): **669 passed, 1 skipped, 0 failed**.
  - New tests in `draft/gap_overlap_test.zig` (5 tests) + `session_protocol.zig` (`gapWire` real TCP socket test): **all pass**, proving off-by-default launch/arg/output parity, bit-exact tokens/drafts/depths for 1 and N writers, `SPEC_DRAFT=0` fallback, thinking-budget cut invalidation, cancellation, 2nd-writer join mid-deferred step, and clean session release.
  - `zig fmt --check`: **clean**; `lean_check.py` + `lean_new.py` vs `../../data/baseline-lean.txt`: **639/639, 0 new**.
- **Biggest open risk:** Unmeasured on real TP2 GB10 hardware — specifically (1) exact wall-clock reduction of the exposed post-`d.wait()` bubble vs `Batch.keep`'s 3 `carry` kernels queuing behind DSpark on `runner.stream`, and (2) `TF_DSV41_PREFILL_PIECES=1` round-time attribution (`decode_s` in `lane_rounds.zig:228`) shifting `d.wait()` from the end of round `R` to the start of round `R+1` (steady-state `decode_s` per round is unchanged, but round 1 after prefill measures shorter and the round before finish measures `d.wait()` inside `release`).
