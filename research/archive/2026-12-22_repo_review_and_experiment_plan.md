> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Repo review and experiment plan (2026-12-22)

> **Patch numbers here are from before the rebase onto `v1.5.2` (2026-12-22).** In the repo, `0114`–`0118` are now `0119`–`0123` and `0122`–`0147` are `0124`–`0149`; the image in production still carries the old numbers.

Scope: `main` at `96b4311` (engine patches `0001`–`0135` and `9000` on TensorFold `83b5b7f1`), the research in `docs/research/`, and production telemetry from 12-15 to 12-22. The review itself (sections 1–6) ran nothing on the Sparks and changed no code. Section 7 records the fixes and experiments made later the same day.

Each claim is marked by where it comes from:

- **[M]** measured or run during this review
- **[R]** stated in a receipt in `docs/research/`, not re-checked
- **[U]** reported in a pull request on the recipe's upstream repo, `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`. All PR numbers below refer to that repo.

## 1. Bottom line

1. **The kernel work is real but small where it matters.** In calibration, verify rounds got about 1% faster at 1 row and 7–9% faster at 16–64 rows, but part of that came from the `KV_SPLIT` setting (about 3.2 of the 4.9 ms at 16 rows). Like-for-like production requests with a single stream are 3–8% faster per round. [M]
2. **Most promotion decisions since `0122` can't be confirmed from what was kept.** Raw A/B data survives for one round only. In it, only the rejection of the SVD draft head is statistically clear. The INT4 head, promoted as the winner, shows no measurable end-to-end gain. [M]
3. **The benchmarks don't resemble the traffic.** They use 37-token prompts with thinking off, at temperature 0. In production, 62% of decode time is at contexts of 128K or more, and about 95% of requests use thinking. [M]
4. **The current stack fails host tests that passed at `0121`.** There are 5 new Zig failures in the two kernel suites (3 of them crashes), 12 hidden in a device suite that no longer compiled, and 9 new Python failures. No GPU bug was found behind them, but the safety net is off. [M]
5. **The largest untested opportunity is scheduling, not kernels.** The prefill/decode fair share isn't enforced, because prefill GPU time is counted as decode time. Prefill interference is about 22% of decode time on normal days. [M]

## 2. What is solid

- All 135 patches plus `9000` apply cleanly and reproduce the engine tree at `498f3ac87` exactly. [M]
- `block.Options` is identical at `0121` and `0135`, so the "session-safe" claim holds for that struct. [M]
- Gains in the calibration tables at 16 rows and above repeat across arms. [M]

  | Rows | Stock `int0121` | `0135` | Change |
  |---|---|---|---|
  | 1 | 22.52 ms | 22.31 ms | −1% |
  | 16 | 65.4 ms | 60.5 ms | −7.5% (about 3.2 ms of this is `KV_SPLIT` 1→0) |
  | 48 | 149.9 ms | 135.9 ms | −9% (includes an unmeasured `KV_SPLIT` share) |
  | 64 | 188.2 ms | 170.8 ms | −9% (same) |

- Matched production requests (one stream, thinking on, under 5% prefill overlap), in median ms per round [M]:

  | Context | `0100`–`0121` | `0122` onward |
  |---|---|---|
  | 0–4K | 34.6 (n=42) | 32.6 (n=156) |
  | 4–32K | 39.4 (n=144) | 36.4 (n=89) |
  | 32–128K | 39.2 (n=878) | 37.9 (n=84) |
  | 128–512K | 40.3 | n=1, no evidence |

  This is confounded by the `KV_SPLIT` change and by fewer drafts per round, so it is not proof for any one patch.
- The GPU-side RDMA wait has a timeout and an abort flag, and the host's existing failure check reads the same record. [M, by reading the code]

## 3. Issues and gaps

### 3.1 Host tests regressed between `0121` and `0135` [M]

| Suite | `0121` | `0135` |
|---|---|---|
| Zig `test-dsv41-bounds-host` | 9 of 9 pass | 1 failure |
| Zig `test-dsv41-cuda-host` | all 15 build steps succeed | 2 failures, 3 crashes in 124 tests |
| Zig `test-dsv41-device-host` | 332 of 333 pass, 1 skipped | doesn't compile since `0134`; 12 failures once it does |
| Python, the 6 affected files | 5 failures | 14 failures |

- **Stale launch contracts (from `0128`).** Twenty kernels in `dsv41_dense3` and `dsv41_lin2` launch with different shared-memory settings from their contract records. Examples: 65,536 bytes against 49,152, and 49,152 with opt-in against 40,960 without. The code always asks for at least as much as the record, so this isn't an under-allocation. The contract check can no longer catch one, though.
- **Test crashes (from `0129`).** `Forward.init` now calls `comm.roceDirect()` (`forward.zig:146`), and three tests pass an undefined communicator (the third is `RoCE sumF32`). Production always passes a real one.
- **Python.** The 9 new failures are stale expectations: `GRAPHS_MAX` is now 96 where a test expects 24, and the vision tests search for `MALLOC_ARENA_MAX=2`, which the engine now sets too. The `0135` receipt mentions only the first. The other 5 also occur on `origin/main`: they test the old 1017 recipe, and upstream has since deleted those files.
- **No new tests.** `0122`–`0135` changed 82 files and added no test or contract file. Seven new kernels have neither a contract nor a catalog entry: `dsv41_draft_chain_search_greedy`, `dsv41_grammar_mask`, `dsv41_ds_int4_head`, `dsv41_i4_had_v`, `dsv41_i4_had_k_t`, `dsv41_i4_build` and `dsv41_l2pf_experts_ptrs_bulk`.
- **No CI.** There is no workflow directory, so none of this is reported automatically.

### 3.2 The benchmark can't resolve the differences it decides on [M]

Smallest effect the receipts' repetition counts can detect (80% power, two-sided 5%; optimistic for such small samples):

| Metric | Noise (SD) | Reps used | Smallest detectable effect | Reps per arm to detect 2% |
|---|---|---|---|---|
| 1-stream tok/s | 5.1% | 3 | about 12% | 103 |
| 4-stream aggregate | 3.5% | 3 | about 8% | 49 |
| 6-stream aggregate | 3.3% | 6 | about 5% | 44 |
| **1-stream ms per round** | **0.6%** | 3 | about 1.4% | **2** |

- **Single-stream tok/s mostly measures draft luck.** Its variance is about 40 times that of ms per round.
- **The 6-stream aggregate mostly measures admission timing.** It correlates −0.88 with the spread in time to first token, and only 0.18 with acceptance. The 158.7 tok/s "all-time peak" was the run with the smallest spread.
- **The baseline moves too.** Re-running the promoted configuration gave −2.4 tok/s [−5.3, +0.5]. That is larger than most claimed wins.
- **One verdict used a contaminated run.** Arm A (`x3ld_epi2`) overlapped three real requests, one with a 10,178-token prompt. That probably explains its 113.9 tok/s outlier.
- **Prefill and needle results are single runs.**
- **"Exact" and "0-ULP" claims have no systematic check.** No `0122`–`0135` receipt includes a `tools/exact.py` comparison. The nearest is one matching hash for one prompt in the `0126` receipt. Greedy outputs do differ between arms. Row-bucket changes can cause that, so it needs a controlled check.
- **Some larger early gains may well be real.** The receipts report +16–24% for one stream at temperature 1 with `top_k=20`, and first-token time falling from 350 to 200 ms. [R] Those are bigger than the noise above, but without raw data they can't be re-checked.

### 3.3 Verdicts, re-graded

Raw data survives only for the `0135` round. "Undetermined" means not shown either way, not wrong.

| Decision | Grade | Why |
|---|---|---|
| `0135` SVD head rejected | **Supported** | −23 to −27 tok/s, far outside noise |
| `0134` mid-M `lin2` | **Supported in calibration** | Faster at 48 and 64 rows, but 5+ streams is only 7% of decode time |
| `0135` INT4 head promoted | **Undetermined** | 4 streams +5.1 [−2.8, +12.7]; 6 streams −0.8 [−6.7, +4.7]. Draft pass gain is about 0.1 ms, close to the 0.09 ms repeat noise. Costs 177.5 MiB per rank |
| `x3ld_epi2` rejected | **Undetermined** | −8.6 [−20.2, +0.4], with a contaminated run |
| `KV_SPLIT=0` | **Supported for short prompts only** | Never tested at long context or with a full pool. Uses 2.62 GiB per rank against 1.55 |
| `DENSE_PDL=0`, `GRAPHS_MAX=96`, `L2PF_EXPERTS=64` | **Undetermined** | No raw data kept |

### 3.4 The benchmarks measure the wrong workload [M]

Production from 12-16 to 12-20, leaving out the 12-19 incident (9,117 requests):

| | Production | Benchmarks |
|---|---|---|
| Context | 62% of decode time at 128K or more | 37 tokens |
| Live streams | 72% of decode time at 1–2, 7% at 5 or more | Headline is 6 |
| Prefill | About 79% of prefill time is under 16K new tokens on a cached prompt | Cold 2K–64K prompts (cold is about 7% of prefill time) |
| Thinking | About 95% on | Off |
| Prefill during decode | 45% of decode time has over 30% overlap | None |

Where decode time goes: 61% single-stream cost, 18% sharing with other streams, 22% prefill interference. With 12-19 included, interference is 42%.

Sampled decoding (temperature 1) was benchmarked only up to `0128`. The later draft changes, including the INT4 head, were tested only at temperature 0.

### 3.5 The prefill/decode fair share isn't enforced

- The planner is meant to give decoding streams half the time while a prompt is read (`kv/sched.zig:23-36`). Each piece's time is measured in `lane_rounds.zig`, but the piece returns before its GPU work finishes. The wait then lands in the decode step. [M, by reading the code]
- The early return applies to normal pieces. Pieces of 128 rows or fewer, and pieces that save a session snapshot, do wait for the GPU. [M, by reading the code]
- So a prefill piece can run after every decode round, and `TF_DSV41_PREFILL_SHARE` should have almost no effect on the current build.
- PR #287 adds the missing wait. While a 19.6K prompt was being read, one writer went from 6.1 to 27.8 tok/s and three went from 20.0 to 54.4 in total. The prompt's first token went from 11.4 to 20.1 s. A second tester confirmed the effect on similar hardware. [U]
- That tester also saw 21–22K prompts wait 118 s and 347 s behind shorter ones, and suggested pairing the change with `PREFILL_OLDEST_PCT=25`. [U]

### 3.6 Correctness fixes that were planned but not adopted

The PR audit recommended #308 as `0133` and #307 as `0134`, but those numbers went to performance patches. All of these were still open upstream today.

| PR | Fixes | Applies to this tree? [M] |
|---|---|---|
| #308 | Tool markup leaking when `tool_choice` is `none` (the audit calls it a regression from `0120`) | Cleanly |
| #307 | Forced-tool grammar: `$defs`, patterns, property order | Cleanly, also on top of #308 |
| #292 | Damaged sessions and slot growth | Conflicts in `sessions/store.zig` |
| #287 | Fair share (3.5) | Needs a small manual port |
| #285 | Cancelling whole-prompt prefill (only with `PREFILL_PIECES=0`) | Conflicts in `target.zig` |

### 3.7 Reproducibility and durability [M]

- **The research isn't in git.** `docs/` is gitignored, and I found no other copy of its 2.1 MB. That includes this report. The disk is 97% full.
- **The 15 newest commits are on no remote.** The engine source tree with per-patch history is in `/tmp`, though the patches can rebuild it.
- **A clone can't reproduce the live server.** Live settings differ from repo defaults: `SESSION_MARKS` on, `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_OVERLAP=2`, `PREFILL_SAVE_ROWS=131072`, `MHC_PROJ_MIN_ROWS=2` and 6 slots. They live in an untracked `.env` on the head node, and this checkout's `.env` is stale.
- **`SESSION_MARKS` is off by default**, although it is the mitigation for the 12-19 incident. That day accounts for 89% of all queue time in the window.
- **`TF_DSV41_DENSE_PDL` has two defaults:** on in the engine, off in `config.sh`. A launch outside `config.sh` behaves differently.
- **README drift:** it says patches `0001-0133` at lines 84 and 215 but `0001`–`0135` at line 17. It lists `VISION_EMBED_CACHE_MIB` as `0` (now 256), and Troubleshooting still gives 24 for `GRAPHS_MAX`. The headline speeds come from other machines.
- **Production is also the test bench.** It restarted about 37 times between 12-20 21:06 and 12-22 07:29 UTC.

### 3.8 Draft pricing at 5–6 streams

Calibration measures up to 4 streams while production serves 6. The `0133` synthesis says 6 streams at width 3 are drafted as two 3-stream passes. [R] From the calibration table that costs 2 × 4.12 = 8.24 ms, but `draft/costs.zig` extrapolates a single pass to 5.83 ms. [M] The pricing code hasn't changed since. The gap is about 2% of a round, so it is low priority.

## 4. Do first (no benchmarking needed)

1. Back up `docs/research/`, and push or bundle the 15 commits.
2. Commit the live settings as a named profile, without secrets.
3. Update the 20 contract records, add records for the 7 new kernels, and fix the 3 crashing tests and 14 Python failures. Then run these suites before every promotion.
4. Adopt #308 and #307, which apply as they are. Then port #292 by hand.
5. Correct the README, and make the two `DENSE_PDL` defaults agree.

## 5. Experiments

### Experiment 0: a benchmark that can decide

Everything below depends on this.

- **Arms:** alternate A-B-B-A, and always include an A/A pair. Ship nothing smaller than the A/A difference.
- **Metrics:** report ms per round, tokens per round and time to first token separately. For multi-stream runs, count only the window when all streams are decoding.
- **Reps:** at least 7 per arm for 1% on ms per round, and about 45 for 2% on the multi-stream aggregate as it is computed now. Recalculate once the new window reduces the noise.
- **Clean runs:** discard any run that overlaps real traffic, using the server's done lines.
- **Records:** keep raw JSON, the full environment and the image ID for every arm.
- **Workloads:**

  | ID | Shape |
  |---|---|
  | W1 | 1 and 2 streams, 100K and 300K cached context, thinking on, sampled |
  | W2 | 1–3 streams decoding while a 20K prompt arrives |
  | W3 | 500-token and 4K appends to 100K, 200K and 500K cached prompts |
  | W4 | 8 requests sharing a 30K prefix (`tools/prefix_fanout.py`) |
  | W5 | 6 streams, 100K–400K each, enough to fill the KV pool |

- **Guardrails for every experiment:** the host suites pass, `tools/exact.py` differs from a reference by no more than two unchanged runs differ from each other (its own pass/fail verdict fails here even with no change, because the server isn't batch-invariant), and free memory stays above the floors.
- **Cache state:** changing `KV_SPLIT` or the pool can change the session identity, which orphans the on-disk sessions (this caused part of the 12-18 slowdown). Those arms start cold, so warm every arm the same way before measuring. Check disk space and leftover session directories between arms.
- **Thresholds** below are proposals. Agree on them before running.

### Ranked experiments

"Could affect" is the total production time in that category, excluding 12-19. It is a ceiling, not a forecast.

| # | Experiment | Could affect | Change needed |
|---|---|---|---|
| 1 | Enforce the fair share, then use larger pieces | 22% of decode time (about 32,000 s) and prefill time | Port #287 |
| 2 | Faster appends to long cached prompts | 63% of prefill time | Profile first |
| 3 | `KV_SPLIT=1` with a larger pool | Part of 14,600 s of queueing | Settings |
| 4 | `SESSION_MARKS` as the default | 12-19-type incidents | Settings |
| 5 | Decode cost at long context | 62% of decode time | Profile first |
| 6 | Batch short prefills | Small; removes a benchmark artefact | Patch |
| 7 | Calibrate 5–6 streams | 7% of decode time | Patch |
| 8 | Re-test the undetermined defaults | Under 1% each | Settings |

**1. Enforce the fair share, then use larger pieces.**
- *Idea:* #287 alone moves time from the reader to the writers; it doesn't save any. The efficiency gain comes next. Pieces are held to 512 rows to protect writers, and small pieces are slower per token: PR #287's figures give about 1,900 tok/s in 512-row pieces against 2,900 tok/s for the same prompt read alone. Once the share is enforced, larger pieces could recover up to about a third of that prefill time.
- *Cost:* longer pauses for writers. Each 512-row piece pauses them for about 0.3 s, and 2,048 rows would take about 0.7 s.
- *Arms:* today; #287; #287 with `PREFILL_DECODE_ROWS` at 1024 and 2048; then `PREFILL_SHARE` at 0.65 and 0.75 on the best size, with `PREFILL_OLDEST_PCT=25`.
- *Workload:* W2, with W1 as a control.
- *Ship if:* writers get at least twice the tok/s during prefill, the 20K prompt's first token is at most 1.5× slower, the longest pause is acceptable, and W1 doesn't change. #287 alone measured 1.76× slower, so it would fail this limit without larger pieces or a higher share.
- *Quick look first:* `PREFILL_DECODE_ROWS` works on the current build, so 256, 512, 1024 and 2048 can be compared before porting anything.

**2. Faster appends to long cached prompts.**
- *Idea:* above 128K of context, the same small append costs about 0.8–1.0 s more (1–2K new tokens: 2.08 s against 1.12 s). The cause is unknown. Candidates are session restore, index scanning and decoder replay.
- *Method:* W3 plus a sweep over append sizes to split the fixed cost from the cost per row (`TF_DSV41_PROMPT_PROF` only works in the Metal engine, and `TF_DSV41_PHASES` times a prompt as one phase), then one targeted change.
- *Ship if:* median time to first token on 500-token appends at 200K falls by at least 25%.
- *Scale:* removing 0.9 s from each of the 3,245 appends under 2K would save about 2,900 s.

**3. `KV_SPLIT=1` with a larger pool.**
- *Idea:* splitting uses 1,060 bytes per token against 1,790, so the same memory holds about 1.7× the tokens. Some requests queued with only 1–2 streams active because the pool was full (about 7,700 s including 12-19).
- *Arms:* `KV_SPLIT=0` with a 1.5M pool; `KV_SPLIT=1` with 1.5M; `KV_SPLIT=1` with about 2.5M.
- *Workloads:* W5 for queueing, W1 for the decode penalty.
- *Ship if:* W5 p95 queue time halves and W1 ms per round rises by less than 3%.

**4. `SESSION_MARKS` as the default.**
- *Arms:* 0 and 1 on W4, cold.
- *Ship if:* the shared prefix is computed once per level, and W1 and W3 don't regress. Also record the snapshot memory and disk use.

**5. Decode cost at long context.**
- *Idea:* a single stream's round goes from 34.1 ms under 2K to 39.4 ms at 64–256K and 47.5 ms above 512K.
- *Method:* use phase timing at 2K, 128K and 512K to split the extra 5–13 ms between attention, index lookup and memory stalls. Only then choose between KV prefetch and index pruning.
- *Ship if:* ms per round at 128–512K falls by at least 3%.

**6. Batch short prefills.** Six simultaneous 37-token prompts are read one at a time at about 0.21 s each, so the last waits 1.29 s. Reading them together would help bursts and remove most of the noise in the 6-stream benchmark. *Ship if* the spread in first-token time at 6 streams falls below 0.4 s.

**7. Calibrate 5–6 streams.** Measure these directly and price the 3+3 split. *Ship if* 6-stream ms per round or tokens per round improves by more than the A/A difference.

**8. Re-test the undetermined defaults.** Compare the INT4 head on and off (including sampled runs), `x3ld_epi2`, `DENSE_PDL` and `GRAPHS_MAX`, using ms per round and W1. If the INT4 head shows no gain, turning it off returns 177.5 MiB per rank.

### Order

1. Section 4, then Experiment 0.
2. The settings-only runs: the `PREFILL_DECODE_ROWS` quick look, 3 and 4.
3. Port #287 and finish Experiment 1.
4. Profile for 2 and 5 in one session, since they use the same tooling.
5. 6, 7 and 8 as time allows.

Every arm needs a restart, and that interrupts real users. Use a quiet window or a separate pair of machines.

## 6. What this review did not check

- Nothing was run on GPU hardware, so no kernel's output was verified.
- `scripts/test_ablit_stock_dtypes.py` and `tools/vision/test_image_processor.py` need `torch`, which isn't installed here.
- The code-review-graph tools named in `CLAUDE.md` weren't available, so code was read directly. The review concentrated on scheduling, pricing, RDMA waits and the INT4 head. It wasn't line by line across all 82 changed files.
- Production has no contended or long-context data yet for `0122`–`0135`.
- Everything in 3.2 and 3.3 comes from one A/B round, because earlier raw data wasn't kept.

## 7. Fixes and experiments, 2026-12-22

All of this section is measured on the production pair unless it says otherwise.

### 7.1 The `NoSpaceLeft` outage

- **What happened:** both Sparks' disks were full. Prompts of about 3,000 characters or more are saved to the NVMe session cache, and a failed save failed the request. Shorter prompts are not saved, so they worked.
- **Why the disks were full:** `SESSION_DISK_GIB` limits one identity folder. Every new image or cache-relevant setting starts another folder, and nothing deleted the old ones.
- **Fixed:** patch `0137` gives up the cache entry instead of the request, on both ranks alike, and stops writing at 8 GiB free. `start.sh` keeps the two newest folders per Spark and deletes older ones while the server is stopped.

### 7.2 Small prompts that took 2–10 s

Between 12-15 and 12-22, 5–7% of lone small turns took over 1 s longer than their size explains. Above 256K of context it was 36%. Two causes:

1. **The SSDs had no trimmed blocks left** after being completely full. Sustained writes of random data had fallen from 4.5 GB/s to 35–150 MB/s. `sudo fstrim -v /` on both nodes (under a minute) restored 4.2–4.9 GB/s, and the worst probe went from 9,406 to 868 ms.
2. **A request waited while an older session was written to NVMe.** Even on a healthy drive, evicting a 200K-token session added about 450–500 ms. Patch `0143` writes in the background.

### 7.3 An outage caused by this work

The first image built for these patches took production down from 17:20 to 17:37 UTC (a planned 6-minute restart became 17). My build script reused `tp_mailbox.fatbin` from an older base image. That kernel waits for both network rails above 4 KB, while the engine since `0127` sends up to 16 KB over one rail, so the first 10 KB exchange hung until the 120 s timeout. The old image was restored. Patch `0142` makes the engine refuse such a kernel at start, and the benchmark runner now rolls back by itself when a start fails.

## 8. The seven-model review (`opt0143_prod_workload_frontier_combined_carbon.md`)

Every claim below was checked in the engine clone with patches `0001`–`0143` applied, or against raw benchmark rows. The document cites `/tmp/tf1214-src`, which is an older tree, so some of its line numbers and defaults are out of date.

### 8.1 Its verdict on the benchmark (C01)

It says no A/B result counts until `tools/ab_bench.py` is repaired. The recorded rows don't support that; the repairs were still worth making.

| Claim | Check | Result |
|---|---|---|
| Requests of different restarts are pooled as if independent | `compare()` | **Right.** Restarts are now drawn first, then requests. A verdict from one leg per arm carries a `?` |
| Drift of arm B is ignored | `compare()` | **Right.** A/A is now the largest gap in either arm |
| Groups with a failed stream still count | `samples()` | **Right, no effect so far:** 0 failed requests in every leg. Such groups are now left out whole and reported |
| Pauses that cross the window's edge are dropped | recomputed on 4 legs | **Right, no effect:** no leg's longest pause changes. Fixed |
| Only one Spark's writes are read, after 1 s | `nvme_written()` | **Right.** Waits until writing stops; `--peer-shell` reads the other Spark |
| The literal "OK" reply breaks the cached prefix | cached tokens in W1, W3, W6 | **No effect:** only the appended tokens are computed |
| Stream events are not tokens | 21 full replies a leg | **No effect:** 0.99 events per token |
| Two streams share a seed | `chat()` | **Harmless:** their prompts differ |
| No shapes past 184,320 keys | defaults | **Right.** Measured separately (8.3) |

New workloads: **W7** (short turns back to back beside two writers) and **W8** (a long chat resumed from NVMe against RAM).

### 8.2 Engine and scheduler claims

| Item | Verdict | Action |
|---|---|---|
| C04: `runFinals` is billed as decode | **Right, smaller than claimed.** All debt is forgiven as soon as no prompt is being read, so it matters only while a second prompt waits | Patch `0144`, with a test that fails without it |
| C04: `rounds` goes 0→1 in the same round | **Not a bug.** The decode step runs after the piece, which is the round the rule asks for | None |
| C04: pieces of up to 512 tokens skip the debt check | **By design** (`TF_DSV41_BATCH_SHORT`): short prompts go every round, and their time is still billed | W7 measures the cost |
| C04: `Rounds.sync` stalls the CPU | **Right, negligible:** it hides a few ms of launch work in a piece of 250 ms or more | None |
| C04: size pieces by a pause limit | Open. A fixed 1,024 rows is the best of three measured sizes | Later |
| C03: admission settles every write | **Right, small:** the spill plan already picks the fewest entries, so usually all are needed | Patch `0145`, with a test |
| C05: `SKIP_COVERED=1` | **Fails the document's own gate** (edit-back at most 15% slower): 0.48 s became 12 s | Stays off |
| C05: `SESSION_DELTA=1` | Exists, was not exposed, doesn't change the cache folder | Setting added; arm `x1` |
| C05: trimming host RAM drops GPU pages | **Right** (`leaveRam`). Whether it matters depends on what a restore costs | W8 measures it |
| C08: `INDEX_BUDGET_MIB=64` | **Right** that it is a quarter of the engine's default and splits Layer 20's work into more chunks. It has been so since the first commit, and it also sets the memory price of a prompt | Arm `x1` |
| C10: `PIECE_RUNS` exists | **Right:** experiment 6 needs no patch | Kernel coverage check |
| C10: marks switch it off | **Wrong here:** the planner already ends pieces at marks | None |
| C13: `DENSE_PDL` has two defaults | **Already fixed** by `0136` | None |
| C13: more start-up exchange sizes | Reasonable. `0142` already refuses the one known bad image | Later |
| C02, C06, C09: long-context selection kernels | The 184,320-key limit and Layer 20's exclusion are in the source. Worth a kernel only if the step shows | 8.3 |
| C07, C11, C12, C14 | Not checked beyond the source. C12 changes the cache folder; the document itself ranks C14 last | Not started |

## 9. The gap report, the 29-item list and the idea index (2026-12-22, evening)

Crossed-off entries carry their result in `todo.md` and in `2026-12-22_research_gap_report.md`. This section holds what the later two lists added.

### 9.1 What production data decided

From a week of requests (17,548 done lines, 11,525 joined with where their cached chat came from):

| Question | Answer |
|---|---|
| How often does a resumed chat come from NVMe? | 6.5%. A bigger RAM tier is not worth its memory |
| How long are resumed chats? | 27% are over 256K tokens |
| Where does a follow-up resume? | At the end of the last prompt (10,678 times), almost never at the end of the last reply (46). The reply is read again: up to 7.8M of 26.3M rows, about 3,700 s a week |
| What does preparing the prompt on the CPU cost? | Median 0.53 s at 128–256K, 1.38 s above 256K. For appends under 1.5K tokens it is 29% of the first-token wait at 256–512K and 42% above 512K |

### 9.2 Leads that hold up, in order

1. **Prompt preparation (list item 16, index P9).** `prepareFull` (`server/prompt.zig:303-335`) renders and tokenizes the whole chat three times a turn, four after a tool result. Being timed offline with the real tokenizer.
2. **`INDEX_BUDGET_MIB=256`** and **`SESSION_DELTA=1`**: arm `x1`.
3. **`PF_TBO=1`** (index P13): built, never measured, replaces `PF_OVERLAP`. The coverage tool has no branch for it. Needs its own arm, with memory watched.
4. **`TF_DSV41_L2PF_EXPERTS=0`** (index D24): is the live expert prefetch worth anything at 100K+? Shares the `PF_TBO` arm. It is part of the calibration id, so that arm recalibrates.
5. **Draft pricing replay** (index D2, D3, D15): `TF_DSV41_ACCEPT_LOG` is recorded in the profiling arm; the rest is CPU work.
6. **Saving a turn at the end of its reply** (list item 18, index P10/P15): a large patch, worth at most about 3% of the first-token wait.
7. **14-row bucket** (list item 3, index D10): the step is real (63.2 to 74.2 ms from 12 to 13 rows) but only with three or more streams.

### 9.3 List items that are already done or wrong

| Item | State |
|---|---|
| 14, JsonCopy limits | Live since `0132`: 65,536 tokens, cursor and raw-match rule |
| 15, prompt memo guard | Fixed since `0126`. The memo only serves exact repeats, so it doesn't help a growing chat |
| 17, grammar cache | xgrammar already caches compiled grammars by their text |
| 20, `GRAPHS_MAX` | 80 graphs held, limit 96: nothing is evicted |
| 20, `PREFILL_DECODE_ROWS=256` | Not worth it: 512 rows already slows the reader 1.75× |
| 25, `SESSION_MARKS` receipt | The marks check passes on the new image |
| 27, idea ledger | This section and the crossed-off lists serve as one |
| 28, calibration id | Covers about 70 settings, but no kernel digest. Small patch, later |

Items 1, 2, 4–13 and 21–24 are kernel or fabric projects. They wait for the long-context runs and the time breakdown.

## 10. Results on the server, 2026-12-22

Images: old `b9114f11f309` (0001–0135), `aa92cecf80df` (0001–0143), new `165b0e41ae61` (0001–0147). Raw rows are in rank 0's `fix-20261222/runs/`. Requests that overlapped other users are left out together with their group.

### 10.1 Prompt preparation (`0146`, `0147`)

| Median | Old and `aa92` | New |
|---|---|---|
| Time before reading starts, 100K / 200K / 400K chat | 166 / 319 / 596 ms | 8 / 9 / 15 ms |
| First token, 500 new tokens on 200K | 811 ms | 504 ms (−38%) |
| First token, 500 new tokens on 400K | 1,342 ms | 753 ms (−44%) |
| First token, a turn of a 40K chat | 461 ms | 392 ms (−15%) |

The tokens are the same: checked against the uncached path at 15 points of a 300K-token chat with adversarial text.

### 10.2 Decoding

One stream at 100K: 33.44 ms per round on the old image, 33.84 on the two new ones (+1.2%, 95% interval −0.1 to +2.8). Two streams: +0.7% (−2.0 to +3.6). No difference shown. Tokens per round are the same.

### 10.3 Settings

| Setting | Result | Decision |
|---|---|---|
| `PREFILL_DECODE_ROWS` 512 / 1,024 / 2,048 | 20K prompt beside one writer: first token 20.8 / 17.6 / 16.0 s (11.9 s before `0141`), longest pause 0.32 / 0.51 / 0.92 s. Repeated six times at 1,024 on the final image: 17.5 s (1.48× the old image) and 0.51 s; beside three writers 17.5 s and 0.55 s | 1,024 |
| `SESSION_ASYNC=1` | Small prompts that evict a session: 304–352 ms, against 780–870 ms | On (default) |
| `SESSION_SKIP_COVERED=1` | Writes 78 to 5 MB a turn; editing three turns back 0.48 to 12.1 s | Off |
| `SESSION_DELTA=1` | Writes 78 to 65 MB a turn, edits unchanged | Off |
| `INDEX_BUDGET_MIB=256` | Reading 500 new tokens: 488 against 494 ms at 200K, 746 against 738 at 400K. It also started a new cache folder's worth of sessions | Stays 64 |
| `PIECE_RUNS=1` | Six short prompts at once, last first token 1,735 against 1,863 ms (−7%) | Off |
| `SESSION_MARKS` 0 / 1 | Eight requests sharing a new 30K prefix: last first token 73.4 / 58.4 s, 233K / 177K prompt tokens computed (the last two of eight reuse the prefix). 4,000 new tokens on 100K: 1.80 / 2.00 s, on 200K: 2.10 / 2.22 s. 500 new tokens, edits and decoding: the same | Fails the rule set for the default (the prefix computed once, no W3 regression), so the recipe keeps `0`. Production keeps `1` |
| `PF_TBO=1` | Cold reads 2,619 against about 3,190 tok/s at 96K (−18%), 2,466 against 2,889 at 192K (−15%) | Rejected |
| `L2PF_EXPERTS=0` | 33.2 against 33.7 ms per round, but 2.07 against 2.13 tokens per round: they cancel out. The setting is part of the calibration id, so the draft policy moved too | Undecided, stays 64 |
| `KV_SPLIT=1` | One run, overlapped by other users: +1.2% ms per round, not significant | Shelved |

A 383K-token chat that has to come back from NVMe takes about 140 ms longer than one in RAM (six restores from each tier by the server's own log lines: about 740 against 600 ms to read 500 new tokens), so more session RAM is not worth it.

### 10.4 Long context

One stream, seven runs each, new image:

| Prompt tokens | 95,819 | 167,698 | 196,356 | 349,649 | 392,751 |
|---|---|---|---|---|---|
| ms per round | 33.7 | 34.3 | 34.5 | 36.0 | 36.6 |

The growth is smooth, about 1 ms per 100K tokens. The steps from 168K to 196K (+0.16 ms) and from 350K to 393K (+0.58 ms) are what that slope predicts to within 0.2 ms, so the 184,320-key and 368,640-key limits cost next to nothing. The seven-model review asked for at least 0.35–1.0 ms before writing a kernel for them (C02, C09, C12).

### 10.5 Cache cleanup in a real start

With three old folders in place on each Spark, `start.sh` deleted the oldest and kept the two newest on both, then started normally. The engine's own cap held during the runs (82 GiB for a cap of 80; files are charged about 4 MiB too little each).

### 10.6 Correctness

Smoke, tool call, Anthropic, session marks and leak checks pass. `tools/exact.py` on an empty cache gives the same reply as the first old-image record in all 39 cases (its 4 "problems" are inside each run: a request alone against the same one in a batch). The two old-image records differ from each other in 6 replies, all in the concurrent cases and their solo repeats. An earlier run differed in `conv_C1`: it had resumed 4,944 cached rows, where the old image had read the prompt from the start.

### 10.7 Where the time goes (`TF_DSV41_PHASES=1`, one stream)

| Per round | 96K | 393K |
|---|---|---|
| Verify window | 30.3 ms | 33.3 ms |
| Draft pass | 3.0 ms | 3.0 ms |
| Engram wait | 0.02 ms | 0.01 ms |
| Host and the rest | 0.3 ms | 0.3 ms |

A cold read waits for Engram rows from NVMe 3.8 of 30.0 s at 96K (13%) and 15.0 of 165.1 s at 393K (9%). The prompts are random prose, which probably misses the row cache more than real text does. Cold prompts of 2K tokens and more cost about 64,300 s of first-token wait a week, so reading the next piece's rows ahead is the best lead left. Check the share on real prompts first.

### 10.8 Draft length

1,854 one-stream rounds at 90K+ from `TF_DSV41_ACCEPT_LOG`, replayed with the measured cost of a row (3.35 ms) and the acceptance seen at each confidence: the engine's choices give 63.0 tok/s at 96K and 57.9 at 393K, the best possible ones 63.1 and 58.1 (+0.2% and +0.3%). Context-aware verify pricing (C07, D2, D3, D15) has nothing to win for one stream.

### 10.9 Hardware

- GPU clocks over 2.6 hours of tests, while busy: median 2,372 MHz on rank 0 and 2,366 on rank 1, never under 2,359 (cap 2,400 on both). Hottest: 84 and 75 °C.
- Both network links: 109 Gb/s each alone, 196 Gb/s together.
- `clock64()` is right under CUDA 13.3 on both Sparks, so the bounded spin waits in `mhc_tail.cuh` and `mhc_cuda.cu` end when they should.

### 10.10 Still open

- **Read Engram rows ahead during cold reads** (9–13% of their time here). Check the share on real prompts first.
- **Save a chat at the end of a reply**, so the next turn doesn't read it again: at most about 3% of the first-token wait, a large patch.
- **Short turns back to back:** a chat that sends short turns back to back leaves two writers only 18–29% of their speed (W7). The fair share forgives its debt as soon as no prompt is being read, so short turns never pay. Carrying the debt over would protect the writers and slow such a chat down: a trade-off to decide, not a bug.

### 10.11 Not run, or not finished

- **`KV_SPLIT=1`** (experiment 3): one leg on `aa92cecf80df`, overlapped by 74 requests of another client, and no arm with a larger pool. Shelved on production data, not on a result: queueing for KV pages has nearly vanished since 12-19 22:17.
- **`PREFILL_SHARE` 0.65 / 0.75** with `PREFILL_OLDEST_PCT=25` (second half of experiment 1): not run.
- **Arms `a3` and `a4`** (background writes crossed with piece size): dropped once `SKIP_COVERED` had failed.
- **`DRAFT_DEPTH=4`, `DSPARK_NARROW=0`, `REPLAY_RUNS`, `TAIL_JOIN`**: not run. The draft replay (10.8) leaves little for the first two.
- **`0145` with `KV_SPLIT=1`**: not run on a server. Both ranks hold the whole page book, so both see the same free pages and stop at the same write (`Pool.available`, `sessions/pool.zig:371`).
- **`test-dsv41-draft`**: six tests fail as they did at `0121`; they compare the draft controller with upstream's Python reference, which this recipe changes on purpose.
