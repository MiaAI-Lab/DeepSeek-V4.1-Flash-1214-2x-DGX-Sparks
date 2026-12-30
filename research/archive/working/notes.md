> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Notes — research-gap review (`docs/research/`)

Task: find research, tests, ideas, experiments, and approaches in `docs/research/` that were
never tested, covered, tried, or identified. Goal: novel and out-of-the-box ways to raise
performance on the 2x DGX Spark pair.

Scope agreed with the user (2026-12-22):
- Read depth: all synthesis docs + the newest swarm (`opt0143_prod_workload_frontier`).
- Targets: decode tok/s, prefill/TTFT, tail latency/p99, memory headroom (all four).
- External web research: yes.
- Deliverable: report doc in `docs/research/` + `todo.md` items. No code changes made.

## Verified facts (from repo, read directly)

- Model: DeepSeek-V4.1-Flash-1214, EXL3 `mul1`, `2.92 bpw`. Checkpoint `198 GiB`, each rank
  loads `~99 GiB`. Spark = GB10 `sm_121`, `128 GB` unified memory each, dual-rail 200 GbE
  ConnectX-7 RoCEv2, TP=2 (one rank per Spark). (`README.md:15-20`, `README.md:56-58`)
- Consequence: a full-model replica on one Spark is impossible (`198 GiB > 128 GB`), so
  "2 x TP=1 replicas" is not an option.
- KV pool: `1.5M` tokens shared FP8 MLA pool, `1,790 B/token`, replicated (`KV_SPLIT=0`).
  `KV_SPLIT=1` is `1,060 B/token`. (`README.md:19`, `2026-12-22_repo_review_and_experiment_plan.md:3.3`)
- Production telemetry (9,117 requests): 62% of decode time at `>=128K` context, 72% of decode
  time at 1-2 live streams, 95% thinking on, 79% of prefill time is `<16K` appends on a cached
  prompt, prefill interference 22% of decode time (42% including 12-19).
  (`2026-12-22_repo_review_and_experiment_plan.md:3.4`)
- Long-context decode tax: one stream's round is `34.1 ms` under 2K, `39.4 ms` at 64-256K,
  `47.5 ms` above 512K. (`2026-12-22_repo_review_and_experiment_plan.md:5`, experiment 5)
- Largest untested opportunity named by the review itself is scheduling, not kernels
  (fair share not enforced). (`2026-12-22_repo_review_and_experiment_plan.md:1.5`)

## Keyword scan of `docs/research/*.md` (documents matching, out of ~29 synthesis docs)

| Term | Hits | Reading |
|---|---|---|
| green context | 0 | never raised |
| pipeline parallel | 0 | never raised |
| TP=1 | 0 | never raised (and impossible: see above) |
| megakernel | 0 | never raised |
| lookahead decoding | 0 | never raised |
| n-gram draft | 15 | This row is wrong as first written. A raw-token n-gram copy proposer already exists (`draft/lookup.zig`, `COPY_FIRST=1`, JsonCopy). Grammar-as-drafter and Engram-seeded drafts are absent. |
| prompt lookup | 0 | never raised |
| Medusa / EAGLE | 0 | never raised |
| layer skip | 0 | never raised |
| early exit | 2 | check context |
| KV quant / fp8 kv | 0 | KV is already FP8; other formats never raised |
| IVF / centroid | 0 | no coarse index tier proposed |

This scan covers the synthesis documents only. The `opt0143` raw transcripts were then mined by a
subagent; none of these terms appear there either. The older raw transcripts were not read.

## Result of the review

- About 150 distinct ideas in the corpus were never run. See
  `docs/research/2026-12-22_research_gap_report.md`.

## Independent fact check (reviewer subagent, 2026-12-22)

The reviewer found 14 issues. All are applied to the report. The ones that changed the conclusions:

1. **The RoCE region is already device-mapped.** `roce.zig:249-252` runs `cuMemHostRegister(PORTABLE |
   DEVICEMAP)` and `cuMemHostGetDevicePointer_v2` on the live path. Only the hugepage form of that idea is
   open. Verified in the source tree.
2. **Three "never run" ideas were measured:** the `K2==10` filter drop (`0128`, regressed, reverted),
   `placeProjCoef` after the direct-RDMA `down` (`0132`, shipped, `-0.66` and `-0.75 ms`), and `.gpu`
   atomics on `roce_state + 3` (`0132`, shipped).
3. **The `R=18` bucket was tested and rejected** in `0134` v1 (`72.06 ms` against `59.77 ms` at R=16).
4. **The working tree is ahead of the documents.** `tools/ab_bench.py` has uncommitted fixes, and patches
   `0144` and `0145` exist, untracked, with test files. No receipt exists for them.
5. The 62-item count could not be reconciled with the 31 solo and rare rows in the carbon synthesis.
- The newest swarm (`opt0143`) produced 62 solo ideas and ran none of them.
- New ideas that no document contains are in section 5 of the report.

## Verified externally (web, fetched this session)

- Green contexts: supported on compute capability 12.x, minimum partition 8 SMs on 9.0+, no kernel
  change needed. MIG is not in the supported list for GB10.
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html
- GB10: 48 SMs, 24 MiB L2, 101,376 B shared memory, 20 ARM cores (10 Cortex-X925 plus 10 Cortex-A725),
  273 GB/s nominal bandwidth, 140 W. https://docs.nvidia.com/dgx/dgx-spark/hardware.html
- Measured GB10 bandwidth: 161 to 166 GB/s read idle, about 90 GB/s under inference load, 229 GB/s copy
  with large buffers, CPU read 7.6 GB/s and CPU write 58 to 66 GB/s.
  https://forums.developer.nvidia.com/t/gb10-hardware-baseline-first-direct-measurements-and-findings/367851
  https://forums.developer.nvidia.com/t/the-ddr-bandwidth-is-significantly-lower-than-the-claimed-273gb-s/363238
- CUDA 13.1 and 13.2 break `%clock64` on SM 12.1; CUDA 13.0 is correct. Same thread as above.
- GPUDirect RDMA and GPUDirect Storage are not supported on GB10 (NVIDIA forum, staff answers).
  The engine's RoCE path registers host memory, which fits that.
- A two-Spark TP=2 run used about 0.3% of the link during decode.

## Open questions

## Open questions

- Does the engine build with CUDA 13.0 or 13.1+? This decides whether the `clock64()` spin bounds in
  `mhc_tail.cuh` are sound. Not checkable without the container image.
- Can `nvidia_peermem` be made to load on these two boxes with the open driver and MLNX_OFED in the
  right install order? One forum post says the load failure is not specific to the Spark.
- What is the true per-round composition at 128K and above? No hardware profile exists.

## 2026-12-22 — docs/research full-coverage audit (second pass)

Task: verify and extend `2026-12-22_research_gap_report.md`; read ALL of `docs/research/` including the older raw transcripts; docs only (no web); deliverable is a chat summary (no new report file).

- My own grep confirms the report's "zero hits" claim for green context / pipeline parallel / megakernel / Medusa / EAGLE / layer skip / prompt lookup (hits only inside the report itself). "lookahead" has 4 hits, none are lookahead *decoding* (they are bounded-prefetch notes). "IVF" and "centroid" hits are the report itself. The report's keyword scan holds up on re-check.
- Working tree: patches 0144 (count a prompt's last pass as prompt time) and 0145 (admission settles only the writes it needs) are untracked, no receipts — as the report says. `tools/ab_bench.py` has uncommitted fixes (~179 lines), `scripts/config.sh` gained SESSION_DELTA plumbing. Disk 94% full; `docs/` is gitignored (no durability copy).
- Five scouts mining raw/opt0122-0127, raw/opt0129-0133, caching/ + tp2/ + reviews/, all syntheses, and the receipts (2026-12-20/21 docs) for proposed-but-never-run ideas; results pending.

### Outcome 2026-12-22 (second pass)

Verified and extended the gap report. Headline results (full detail in chat log):
- Report mostly stands; receipt spot-checks: K2==10 revert, placeProjCoef and .gpu atomics shipped, R=18 rejected — all RIGHT. `mhc_tail.cuh` uses `clock64()` (CUDA 13.1+ risk real).
- Report errors found: (1) M2 says read `engram.wait` with `TF_DSV41_WIN_PROF=1` — wrong knob; `engram.wait` is a `TF_DSV41_PHASES` phase (`phases.zig`), WIN_PROF prints the gate arm's parts (engram_gate.zig:110). (2) §1 "62 solo ideas" unverifiable; carbon synthesis has ~30 rows — caveat fair. (3) §5 "scanned every Markdown incl. raw" was not true at the time (older raw unread); my grep now covers raw — keyword claim holds.
- Receipts never contain the repo review's §3.1 regression counts (5 Zig / 12 device / 9 Python) — unverifiable; 0126 and 0134/0135 receipts show host suites green.
- Stale-resurrection problem: many "NEW" mining hits were shipped after the transcripts (grammar GPU mask 0132: 30.57→0.012 ms; PF_MOE_FP8/BF16_Y/ROUTER_TC, MHC_PROJ_MIN_ROWS=2, COEF_LATE=1, L2PF_O_NO_IX=1, KV_SPLIT=0 promoted in Exp 1/2 to .int0126/.env and live; SESSION_MARKS and PROGRAMS_MAX=256 live since 0126; unweighted Rank-256 INT8 SVD draft head falsified in 0135: acceptance 0.54→0.27; DS_EXPERT_TOPP=0.85 in Exp 1, dropped from Exp 2).
- Genuinely absent/never-tried ideas confirmed (see chat): TP=2 page-parity index_k sharding (184K→368K keys, bit-exact), uint16 MSB radix filter in topk_cuda (bit-exact), CUDA-graph row bucket 14 (R=13..15 +11–13 ms cliff), `x3ld_epi` MT=2/lin4 mid-M MoE reuse, Cauchy-Schwarz hot-vocab head short-circuit, true zero-copy MR of w.recv/L.part (+SGE-direct L.moe), `prompt_memo` vision-guard fix (one-line, unlocks existing 64 MiB memo for text), single-pass prompt render, DSpark prelaunch, frontier-confidence width cap, MARKOV_CACHE FP8, PREFILL_DECODE_ROWS=256 A/B, GRAPHS_MAX 96→192/256, `x3gm` STAGES=2 refit.
- Biggest gap is measurement, not ideas: no production-like >128K receipt; bench cannot detect <5% differences; 62% of decode time is at ≥128K.

### Index document created 2026-12-22 (user request)

`docs/research/2026-12-22_unvalidated_and_dropped_ideas_index.md` — file:line index of (§1) proposed-but-never-run ideas (35 decode/prefill/tail/memory/structural rows), (§2) silently dropped/falsified/contradicted items with no decision receipt (26 rows), (§3) shipped-but-never-validated-production-like (9 rows), (§4) open doc contradictions (10 rows), (§5) working-tree items without receipts (9 rows).

Key findings recorded there:
- The gap report's inline status edits (2026-12-22: M1 queued, M3 running, M4 done, M5 refuted "all 153 cubins are sm_121a", short=512 refuted, settleReady refuted, 0129 v2 refuted, fair share "Done: 0141, 1,024-row pieces") carry NO receipts in the documents.
- Stale-resurrection is the dominant failure mode (SVD head falsified 0135 v1, re-proposed; GPU grammar mask shipped 0132, PF_MOE suite live, SESSION_MARKS live).
- 0141/0142 are committed in dbff39c but unreceipted; 0144/0145 untracked; docs/ gitignored; no backup.

## Merge of `fix/review-0136-0143` into local `main` (2026-12-26)

- Done: merge commit `0d557d3` on local `main`. The merged tree is identical to the branch tree.
- Removed 22 main-side patch files `0114`-`0135`; each was a duplicate of a branch file `0119`-`0137`
  under the old number (checked by normalizing the numbers). One exception: old `0116` was the
  `v1.5.0` copy of `0121` and differs only in hashes and DSML parser context.
- Local `main` is now 46 commits ahead of and 4 commits behind `origin/main`. Not pushed.
- Open: `README.md` tree line says `0001-0149` while `scripts/prepare.sh` line says `0001-0154`.

## Re-layered branch `integrate/perf-v1.6.1` (2026-12-26)

- Base: `origin/main` `1035d44` (v1.6.1, patches `0001`-`0135`).
- New patches `0136`-`0159`: 24 files. Old `0124`-`0138` -> `0136`-`0150`; old `0145`-`0149` -> `0151`-`0155`;
  old `0151`-`0154` -> `0156`-`0159`.
- Old `0143` = upstream `0120` (same change) and is not repeated.
- Conflicts while replaying on `v1.6.1`: `kernels_ops.zig`, `kernels_replay_ops.zig`, `environment_dsv41_rules.zig`
  (env counts now `138, 79, 46, 55`), `sessions_gpu.zig`, `kv/sched.zig`, `engram_io.zig`, `engram_rows_linux.zig`,
  and two engine docs.
- Open: code comments still carry old patch numbers. `0150` file name still says `after-0122-0135` (old numbers).
  No `zig` host test run here. `9000` (LoRA) is not in `v1.6.1` and not in the branch.

## Soak on spark0 (2026-12-24)

- Hosts: `spark0` is `<spark0-ip>` (rank 0), `spark1` is `<spark1-ip>` (rank 1). From this machine use
- Branch `integrate/perf-v1.6.1` at `8e9b86d`: 25 patches `0136`-`0160`, `tools/ab_bench.py`, `scripts/soak-bench.sh`.
- Patch 0151 (`a full disk costs the cache`) was added after the first build failed: `store.zig:399: no field named 'agree'`.
- Recipe on spark0: `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.perf-v1.6.1`, `.env` copied from `.int0154` (no `IMAGE=`).
- Old image `26b09c92165e` and the `.int0154` dir stay for rollback.
- `./scripts/prepare.sh --rebuild` built image `dsv41-mul1-tp2-9c2abfd6b6f2`, copied it to spark1, generated assets,
  wrote the prepared marker. It stopped the old engine first (memory went from 2 GiB to 108 GiB available).
- `./start.sh restart` up in 145 s; `docker inspect` shows the new image; `/v1/models` 200.
- Soak loop: `LOG_DIR=~/.cache/dsv41-tensorfold/logs/soak-perf-v1.6.1 setsid nohup ./scripts/soak-bench.sh 0`
  (cycles until the STOP file). One cycle = `./start.sh restart` + `ab_bench` W1-W10 to `cycle-N.json`.
- Cycle 1 started 08:38 UTC; engine ready 08:41; W1 168 s, W2 180 s.

## A/B/B/A campaign on spark0 (2026-12-24)

- Results on spark0 in `~/.cache/dsv41-tensorfold/logs/ab-perf-v1.6.1/` (copied to local `docs/research/ab-perf-v1.6.1/`):
  `a1.json`, `b1.json`, `b2.json`, `a2.json`, `compare.json`, `campaign.log`.
- Legs: a1 18:24, b1 18:47, b2 19:10, a2 19:36 UTC; 321 requests each, 0 errors, 0 foreign.
- A = `26b09c92165e` (`.int0154`), B = `9c2abfd6b6f2` (`.perf-v1.6.1`).
- Verdict: colder read -1.2% (100K), W1/1 ms/round +2.8%, W1/2 ms/round +3.5%, W1/2 total tok/s -2.2%,
  W3/100K+4000 first token -1.0% (better), W4/W5/W7/W10 TTFT +1.3..+4.3% (worse); rest no difference.
- Env confound (printed by compare): NCCL_PROTO None->Simple, NCCL_BUFFSIZE None->2097152,
  NCCL_PASSTHROUGH 1->None, NCCL_MIN_NCHANNELS 4->None, ENGRAM_CACHE 1468006->524288,
  PREFILL_SAVE_ROWS 131072->None, DENSE_PDL 0->None, SESSION_ASYNC None->1.
- So the delta is not a clean patch delta until both arms get the same env.
