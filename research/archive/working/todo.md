> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Follow-Up Investigation & Re-Test Roadmap (2026-12-25)

Tracks remaining re-test candidates, deferred patches, and confirmed-drop items from the 2026-12-25 Carbon adversarial audit (`docs/research/reviews/2026-12-25_unselected_patches_audit_carbon.md`).

Opened upstream PRs (based on `#316`, `937dbe8`): `#331` (`0146`–`0147`), `#334` (`0148`), `#338` (`0150`), `#339` (`0151`), `#341` (`0152`–`0155`), **`#342`** (`session_cache_check` / `SESSION_DISK_KEEP=2`), **`#343`** (`0156` bit-exact tiled router GEMM), and **`#344`** (`0156`–`0157` single-thread restore-priority `SESSION_ASYNC` — renumber whichever of `#343`/`#344` merges second).

---

## Pending live tests

Keep #344 at `0c1ecec` with #341 first. The decode test queue adds two checks under the existing build hold.

1. Tune the five drafter proposal settings at `top_k=20`, 50 matched prompts per setting.
2. Profile a warmed single-writer decode round on both Sparks in one short run.

## 1. Completed Overnight Campaign (2026-12-26)

- [x] **Bit-exact subset of `k-set` (`PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_ROUTER_TC=1`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=256`) — CLOSED**
  - `PF_WS_SHARE=1` verified dead code at default `PF_4K=0` (`forward_prefill.zig:179`).
  - `PF_OVERLAP=2 PF_OVERLAP_SITE=1` alone (`PF_MOE_FP8=0`): `39/39` bit-exact (`DRAFTS=1`), cold 100K `2,859 → 2,878 tok/s` (`+0.66%`, noise floor) → **NO-GO**.
  - `PF_ROUTER_TC=1`: cold 100K `2,859 → 2,990 tok/s` (`+4.58%`), **NOT bit-exact** (`28/39` drift at `DRAFTS=1`, `26/39` at `DRAFTS=0`). Root-caused (`router_gemv.cu:319` `L2::evict_first` weight thrash + Blackwell `HMMA` rounding order) and fixed via **PR `#343`** (`tf_dsv41_router_gemm_exact`: **+2.0% cold 100K** `2,858 → 2,916 tok/s`, 95% CI `[+1.7%, +2.6%]`, `A/A=0.1%`, **`23/23` 0-ULP bit-exact** at both `DRAFTS=1` & `0`, `128` regs / `0` spills / `0 B` VRAM).
  - `GRAPHS_MAX=96 PROGRAMS_MAX=256` 4-start ABBA (`ga1/gb1/gb2/ga2`, `W1,W2`): `0/15` metrics improved (`+0.1%` cold, `+0.6%` W1/1, `+1.0%` W1/2), costs `0.3–0.9 GiB` RAM → **NO-GO for default**.

- [x] **`PREFILL_DECODE_ROWS`: `512 → 1024` — CLOSED (Keep `512` Default, `1024` Opt-In Only)**
  - 4-start ABBA on `#316 + #341` (`e34b9956c24e`, `PARALLEL=4`, `W2,W7`): `1024` cuts `W2/1 TTFT -13.9%` (`20.18→17.38 s`), `W2/3 TTFT -15.8%` (`21.06→17.73 s`), `W7/turn TTFT -28.7%` (`1,643→1,172 ms`), but worsens `W2/1 max pause +72.2%` (`310.8→535.2 ms`), `W7 writer tok/s -39.5%` (`19.36→11.71`), and `W7 share -34.4%` (`39.5%→25.9%`).

- [x] **Companion Script PR: `session_cache_check` / `SESSION_DISK_KEEP=2` — OPENED PR `#342`**
  - Extracted cleanly from `ed228c800f` onto `#316` (`234/234` `scripts/test_scripts.py` pass, zero `SESSION_ASYNC` leakage): https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/342

- [x] **Open PR Live Spark Verification (`#339` & `#341`) — CLOSED**
  - **PR `#339` (`cba10ee` / `cb58e1ed195e`):** Verified live on both Sparks (`39/39` `DRAFTS=1` + `23/23` deterministic `DRAFTS=0` bit-exact SHA-256 match, `134/134` AOT) and posted comment on `#339`.
  - **PR `#341` (`ec5806e` / `e34b9956c24e`):** Verified live on both Sparks (`23/23` det `exact.py` `DRAFTS=1` & `0`, `validate.py`, `toolcheck.py`, `needle.py` `194,871 tok` `CORRECT` `MemAvailable=7.2/6.2 GiB`, `W10` with explicit `PREFILL_OWE_ALONE=0` `41.13 s` vs `43.11 s`, `VISION=1` text multi-turn `cached_tokens=2016`) and posted comment on `#341`.
  - **PR `#331`:** Already contains complete `DRAFTS=0` & `DRAFTS=1` parity receipts; `tokenizer.zig` 610-line split only needed when porting to `ashhart/TensorFold` `main`.

- [x] **Unblocked `0152` + `0154` (`SESSION_ASYNC=1` + `Store.settleFor(need)`) — OPENED PR `#344`**
  - Single-thread restore-priority dequeue (`sessions/jobs.zig`), `#316` `findInside`/`resumeHit` guards, `66/66` `test-sessions`, `134/134` AOT, 4-start ABBA on `W8` (`cde7b0707c66`, `--peer-shell`): **`W8/other -1.2%` (`724.3 → 715.9 ms`, 95% CI `[-2.0%, -0.8%]`, `A/A=0.2%`, `better`)**, eviction tail max **`-74 ms` (`815→741 ms`)**, **0 HOL restore stalls**, `23/23` `DRAFTS=1` bit-exact: https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/344

- [x] **#2 Extensive Technical Reference & Hardware-Variation Benchmark Registry**
  - Authored `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md` (982 lines, reviewed & expanded via independent Carbon, Astra, and Opus adversarial audits, `WP-01`..`WP-23`, Appendices A–D) and `docs/research/BENCHMARK_REGISTRY.md` (updated with all 2026-12-26 runs).
  - `$0` CPU replay of `WP-03` (`R=12→13` bucket 14): **NO-GO (`+0.000%`)**; single-leg `TF_DSV41_DS_EXPERT_TOPP=0.85`: **NO-GO** (`W1/1 38.02 vs 37.31 ms`).
  - **Next highest-leverage unexplored packets:** `WP-01` (`lin2.cu` `linear2_kernel` `M=33..64` for `head`), `WP-02` (`x3ld_epi` `MT=2` shared/hot experts, `522 MB/rank/pass`), `WP-04` (per-slot `Depth.cal` isolation), `WP-05` (`L20` CED `saveTurn`), `WP-06` (zero-bounce `Disk.Staging`).

---

## 2. Keep Deferred — Recorded for Follow-Up Investigation

Items with real value or unresolved architectural blockers that should be revisited only when their specific prerequisite/blocker is addressed:

- [ ] **`0152` + `0154` (`SESSION_ASYNC=1` + `Store.settleFor(need)`)**
  - **Measured upside:** `-55%` to `-61%` eviction latency (`780–870 → 304–352 ms`) on 200K session eviction.
  - **Blockers to solve first:**
    1. `zig/src/sessions/jobs.zig:82-145` (`Runner`) uses **one strict FIFO queue/thread** for both `.park` and `.restore`, head-of-line blocking foreground NVMe restores behind up to `most_parks = 4` background `writeFile + fdatasync` jobs (`9–11 s` stall on `w1` vs `1.5 s` on `s1`). Split into separate priority/restore vs background-park queues (or two worker threads).
    2. Repo copy of `0152` lacks the `#316` `Store.findInside` + `resumeHit` guard for `e.extra.job != null` (already fixed in `/tmp/claude-1000/s/837590526961/scratchpad/wt/sess/zig/patches-upstream/0149-...patch`).
    3. Fix `ab2.py:254-258` (`w8`) calling `nvme_settled()` without `peer_shell` (ignoring rank-1 flushes) and diluting `W8/other` medians with tiny 1,500-token sessions.

- [ ] **`0146` (1A) GPU `dsv41_grammar_mask` (`glue.cu`, `grammar_gpu.zig`, `kernels_ops.zig`)**
  - **Status:** Confirmed **100% bit-exact** (`15/15` `DRAFTS=0` vs `#316` across `GM/1_greedy`, `GM/1_sampled`, `GM/1_tool`) and saves `15.5–16.5 MiB/rank` pinned host RAM.
  - **Why deferred:** Earlier `30.57 → 0.012 ms` drop was a `TF_DSV41_PHASES=1` (`.wall`) timer mirage (`r.stream.synchronize()` absorbed async 61-layer GPU forward pass); end-to-end 1/2/4-stream gain on GB10 NVLink-C2C was `-0.6%` to `-1.2%` (within noise).
  - **Follow-up investigation:** Only revisit if targeting `C=4..6` concurrent heavy-grammar serving; remove redundant `host_rows`/`host_bits` double-staging (`copy_source.enqueue` already stages into pinned spares), include the 2 `dsv41_grammar_mask` contract lines from `0150:15,194`, and benchmark with isolated `--workloads GM` on both arms (so `Depth.cal` state is identical).

- [ ] **`0157` Part A (`PREFILL_CARRY_S=1`)**
  - **Why deferred:** At recipe default `PREFILL_DECODE_ROWS=512`, 1,500-token `W7` turns already split into 3 pieces (`512+512+476`), so baseline writers already retain `41%` speed (`f1`: `41% → 40%` while turn TTFT regressed `+16%`).
  - **Follow-up investigation:** Revisit **only if** `PREFILL_DECODE_ROWS` is raised to `1024` (where writers dropped to `18%` and `CARRY_S=1` lifted them to `51%`).

- [ ] **`0137` Integer-Only Bit-Extraction Rewrites (`pair_frags`, `decode_tile_smem`, `decode_a3`, `__byte_perm`)**
  - **Why deferred:** Verified 100% bit-exact in isolation, unlike `0137`'s FP32 `fwht128`/`x3ld_epi`/`x3seg` rewrites (which caused 10/23 greedy drift). However, the full `0137` bundle showed no measurable W1 decode gain over `#334` (`34.1` vs `34.2 ms`), so integer-only isolation is low priority unless paired with a targeted compute-bound microbenchmark.

- [ ] **Low-Priority Deferred Engine Sub-Patches & Settings**
  - `0141:203` Engram `bulk_limit=256` (small prefill host-prep tweak; untested isolated).
  - `0142` (`dense3` `RH=16`, post-`L14` `gatedEnd()`, `shardIndexAll()`, `cli.zig:232` — untested isolated; zero visible lift in `pol`/`all`).
  - `0144` TensorPop `SuffixIndex` / `SuffixLookup` `tryCursor` + `max_index_tail=65536` (only affects very long copy prompts; superseded for JSON copies by `#338`).
  - `LIN2_CLUSTER=1` fixes (`0137:438` `lanesc` `store_or_rot`, `0141:71` `pdl_trigger`, `0142:101` `allowDynamicShared(48*1024)`) — only relevant when `LIN2_CLUSTER=1` (off by default; note open PR `#319`).
  - `NCCL_PASSTHROUGH=1` (`settrim1` omitted `NCCL_PASSTHROUGH=1` vs `ab-perf-v1.6.1/a1.json`, which may explain the `-1.16%` cold-read delta; worth checking if revisiting prefill tuning).

- [ ] **Three ideas that change replies** (Carbon's review of `0761`–`0768`, 2026-12-28; all gains are its estimates, none was run)
  - **Why deferred:** the current campaign keeps replies identical. Do not mix these into its arms or its best set.
  1. **Same drafting from the first round on.** `dspark_dev.zig:888` (`check_rounds = 8`) drafts without the wide-search tail for the first 8 draft rounds after a start, while it compares the GPU with the host. Put that check behind a setting that is off by default.
     - Estimate `-0.10 ms/round`, in those rounds only. Changes the first replies after a restart; starts then agree better.
     - Test: the same 50 replies after a fresh start and after a short warm-up. It will probably not fix all of the difference: the 17 of 50 replies that differed on 2026-12-28 were spread over nearly the whole run.
  2. **More aggressive drafting:** `DSPARK_NARROW=0 DSPARK_FORCE_W=5 LOOKUP_MIN=3`.
     - Estimate `-0.65 ms/round`. Other draft depths change the rows in a window, which can flip near-ties.
     - Test tokens/s and J a token, not ms a round, on prose and code. Drop below `+0.5%` tokens/s or if J a token rises.
  3. **Larger prompt blocks:** `PF_4K=1 PF_WS_SHARE=1 GM_GU2=1`. Needs `./scripts/prepare.sh` first.
     - Sums run in another order, so the cached context can differ in the last bit.
     - Test: cold prompts in the order A B B A, and the 103K needle check. Drop below `+2%` tokens/s or if free memory falls below the guard. See `PF_WS_SHARE` in section 3: it does nothing without `PF_4K=1`.

---

## 3. Confirmed Drop — Institutional Record for Follow-Up Reference

Recorded with exact falsification evidence so future sessions do not re-implement or re-benchmark these without changing the underlying hardware/algorithmic constraint:

| Patch / Sub-Patch | Original Claim & Origin | Falsification / Root Cause |
|---|---|---|
| **`0136` remainder** (`preIngest`, FP32 `sampling.cu`, `draft_temp_scale`) | `opt0122`–`opt0123` decode overlap | `takeDevice` (`#334`) accounted for 100% of W1 decode gain (`37.8 → 34.3 ms`); remainder added no gain, altered FP64→FP32 nucleus math, and had `draft_temp_scale` issues. |
| **`0137` bundle** (FP32 `fwht128_pair` / sign-XOR `fwht128` / `x3ld_epi` `gu_pd=2` / `x3seg` hoist / `DENSE_PDL=true`) | `opt0123` EXL3 PTX speedup | EXL3 `.cu` units compile with `-O3` (`--fmad=true`); FP32 expression tree rewrites altered `FFMA` operand pairing and deterministically changed **10/23 stable greedy replies** (`DRAFTS=0` & `DRAFTS=1`) with no end-to-end W1 gain beyond `#334` (`34.1` vs `34.2 ms`). |
| **`0138`**, **`0139`**, **`0140` self-fixups** | `opt0124`–`opt0126` polish/swarm/mem-reclaim | `0138` had **0 lines of memory-reclaim** (already upstream in `scripts/config.sh:256-266`) and introduced 3 bugs fixed in `0139`–`0140`. Only the 2 genuine `#316` bugfixes from `0140` were extracted into `#341` (`0153` PTX MCM + `0154` `prompt_memo`). |
| **`0141` `PlanLink.hold()` + `single_hca_bytes=16384`** | `opt0127` TP2 RoCE tuning | Zero end-to-end gain on `#316` (`pol1` vs `topk1` flat). |
| **`0143` MoE direct RDMA + zero-bounce** | `opt0129`–`opt0130v2` RoCE direct MoE | Earlier records were confounded by `.env` knobs (`KV_SPLIT=0`, `PF_MOE_FP8=1`, `PF_OVERLAP=2`, `GRAPHS_MAX=48/96`). Isolated on `#316` (`k-all` vs `k-none` vs `k-topk`): **0.0 ms** end-to-end gain (`34.3` vs `34.4` vs `34.2 ms`). |
| **`0144` `draft/costs.zig` + `L2PF_EXPERTS=64` + DSpark `zero_bounce`** | `opt0130v2` C6 costs & expert prefetch | **`draft/costs.zig` actively caused the `-3%` to `-6%` `C4`/`C6` prose regression in `all`**: routing `(w=4, greedy)` & `w=6` through `verify_multi[3]` created a **`+11.83 / +13.25 ms` cliff at `R=12→13`**, pinning `K` 15–18% lower. `L2PF_EXPERTS=64` hurt multi-stream + RAM; `zero_bounce` had 0 gain. |
| **`0146` `projcoef` / `x3ld` `.gpu` atomic / `L2PF C1` / `costs`** | `opt0132` bundle | Depend on dropped `0143`/`0144`; `r > 16` costs falsified in `0134` v1 (`R=18` cliff regressed `multi.6`); `0.0 ms` gain in `kout`. |
| **`0147` decode PDL chain + 32-warp greedy draft chain** | `opt0133` row-gated PDL | 12-file high-risk surface for **0.0 ms** net gain (`none1=34.4` vs `all1=34.3 ms`); hurt `multi.4`/`multi.6` unless `DENSE_PDL=0`; greedy draft chain showed `0.00 ms` `W3` delta. |
| **`0149` DSpark Group-32 INT4 head** | `opt0135` draft head quantization | Saves ~`0.15 ms` (`0.4%`, invisible in `kout`) at the cost of **`177.5 MiB/rank` permanent VRAM** (`+256 MiB` arena delta), 630 LOC, off by default, and non-instance-safe global `active_flag`. |
| **`0150` local host-test/contract repairs** | Post-`0122`–`0135` test repair | Repairs only tests broken by dropped `0136`–`0149`; fixes **0** pre-existing `#316` failures; fails to compile without `0136`–`0149`; conflicts with `#317`. |
| **`0158` Engram helper threads** | `patches-0150-0153.md` | Tested on 96K cold prefill: **`3,246 vs 3,246 tok/s` (`0.0%`)** because CPU Engram prep is already hidden behind async GPU work under `PREFETCH_AHEAD=1`; `ENGRAM_DECODERS=4` + `SQPOLL=1` regressed decode **`+29% ms/round`**. |
| **`0159` RoCE 2 MiB hugepages** | `patches-0150-0153.md` | `33.63 vs 33.47 ms/round` (`+0.48%`, noise). Prefill allreduces `> 1 MiB` (`> 102` rows) exceed `TF_TP_MAILBOX_MAX_KB=1024` and use NCCL; the entire ~4 MiB RoCE mailbox (~1,024 4-KiB PTEs) fits permanently in CX-7 MTT & GB10 SMMU TLBs. |
| **`0160` RoCE column-halves** | `patches-0150-0153.md` | Hard-depends on dropped `0143`, decode-only (never runs on prefill), `0%` gain, doubles RDMA WQE/doorbells (`40 → 80`/round), `< 0.94 ms` theoretical ceiling even at `M=64`. |
| **`PF_MOE_FP8=1` + `PF_MOE_BF16_Y=1` + `PF_ROUTER_TC=1` as default** | `k-set` prefill speedup | Already upstream opt-in (`0129`–`0130`); changes replies (`9/23` `exact.py`; `PF_ROUTER_TC=1` drifted `28/39` `D=1`, `26/39` `D=0` — superseded by 0-ULP PR `#343`). |
| **`PF_OVERLAP=2` / `PF_WS_SHARE=1` / `GRAPHS_MAX=96` as default** | 2026-12-26 Phase 1–2 ABBA | `PF_WS_SHARE=1` dead at `PF_4K=0`; `PF_OVERLAP=2` `+0.66%` noise; `GRAPHS_MAX=96` `0/15` ABBA metrics better and `-0.3..-0.9 GiB` RAM. |
| **`WP-03` (`R=14` bucket) & `DS_EXPERT_TOPP=0.85`** | 2026-12-26 CPU replay + Spark probe | `$0` CPU replay `+0.000%` under `DS_COMPACT=1`; live `DS_EXPERT_TOPP=0.85` regressed `W1/1` (`38.02 vs 37.31 ms/rd`). |
| **Config-only `PREFILL_DECODE_ROWS=768 / 1024` as default** | 2026-12-26 Phase 3 ABBA | `1024` spikes writer max pause `+72.2%` (`535 ms`) & cuts `W7` writer tok/s `-39.5%`; `768+SHARE=0.35` balloons `W2/1` TTFT to `25.57 s`. Keep `512` default unless paired with Green Contexts (`WP-15`). |
| **Chasing `#343`'s remaining `~1.8%` router gap / `WP-13` Engram C2C / `WP-14` CX-7 rail split** | 2026-12-26 Carbon audit (`1.1`–`1.3` & `#4`) | `#343`'s gap to `PF_ROUTER_TC=1` is `+0.66%` `PF_OVERLAP=2` + `~1.2–1.3%` irreducible Blackwell FP32 SIMT floor (only `~+0.3%` micro-arch headroom); `WP-13` hidden behind `PREFETCH_AHEAD=1`; sub-1-MiB RoCE mailbox already TLB-resident. |

---

# Older list (2026-12-22 to 24)

> **Patch numbers here are from before the rebase onto `v1.5.2` (2026-12-22).** In the repo, `0114`–`0118` are now `0119`–`0123` and `0122`–`0147` are `0124`–`0149`; the image in production still carries the old numbers.

Short items only. Each one links to a section of the report.

## Measure first (cheap)

- [x] ~~**M1** Take a CUPTI activity profile of one production round at 128K and 512K, R=1 and R=6. Decides every kernel idea. (`2026-12-22_research_gap_report.md` §2)~~
      **Phase timing answers it for one stream: the verify window is 30.3 of 33.7 ms a round at 96K and carries all of the growth to 393K (+3.0 ms). No CUPTI run needed for that.**
- [x] ~~**M2** Read the `engram.wait` split with `TF_DSV41_WIN_PROF=1`. The counter exists and nobody reads it.~~
      **Decoding: 0.02 ms a round, nothing to win. Cold reads: 13% of the time at 96K, 9% at 393K. New lead: read the next piece's rows ahead.**
- [x] ~~**M5** `cuobjdump` the Triton AOT cubins. The >184,320-key fallback is Triton and may not be SM 12.1 code.~~
      **All 153 cubins are `sm_121a`. No JIT, so this does not explain the long-context step.**
- [x] ~~**M6** Record the real SM clock on both Sparks under a 2-hour load.~~
      **2.6 hours of tests: median 2,372 and 2,366 MHz while busy, never under 2,359. Matched.**
- [x] ~~**M7** Benchmark both ConnectX-7 logical interfaces concurrently, on both nodes.~~
      **109 Gb/s each alone, 98 + 98 = 196 Gb/s together (`ib_write_bw`, 1 MiB, 4 s). Healthy.**
- [x] ~~**M8** Check the CUDA minor version in the image against the `clock64()` spin bounds in `mhc_tail.cuh`.~~
      **CUDA 13.3 reads `clock64()` correctly on both Sparks: 2,382-2,392 MHz, never backwards or stuck, and a 2,048-cycle bound ends after about 1 microsecond.**

## Offline, no GPU

- [ ] On 200 production turns, count grammar-valid and raw n-gram continuations that match the emitted
      token. Decides §5.2. The raw n-gram proposer already exists; grammar drafts do not.
      **Decided 2026-12-22: opt-in logging. `PROMPT_LOG=1` and `DRAFT_LOG=1` exist (patch `0150`), off by default. Still
      needs an image with `0150` and a restart to collect the turns.**
- [ ] Count turns whose reasoning repeats the previous turn's prefix. Decides §5.3.
      **Waits for the same recording.**
- [x] ~~Join session resume lines (RAM versus NVMe) against TTFT for appends above 128K.~~
      **11,525 resumes in a week: 6.5% came from NVMe. At 256K+ an append under 1K takes 2.8 s from RAM, 5.8 s from NVMe (median, partly on the untrimmed SSDs). 27% of all resumes are at 256K+.**
- [x] ~~Replay the verify pricing bugs (`r>=17`, 3+3, context term) on logged traces.~~
      **For one stream the engine's draft lengths are within 0.3% of the best possible (1,854 rounds replayed). The 5-6 stream cases are 7% of decode time and were not replayed.**
- [x] ~~Fix the `tools/ab_bench.py` defects listed in the `opt0143` swarm.~~
      **Fixed and tested. Recomputing the recorded legs changed no conclusion.**

## One restart, config only

- [x] ~~`INDEX_BUDGET_MIB` 64 to 192-256.~~
      **No gain: reading 500 new tokens takes 488 against 494 ms at 200K and 746 against 738 at 400K. Stays 64.**
- [x] ~~`SESSION_RAM_MIB` 256 to 2048, with the `leaveRam` decoupling.~~
      **Dropped: only 6.5% of resumes miss RAM. The cost of one miss is still being measured (W8).**
- [x] ~~`TF_DSV41_SESSION_DELTA=1` and `SESSION_SKIP_COVERED=1`.~~
      **Both tested. `SKIP_COVERED=1` is rejected: editing three turns back takes 12 s instead of 0.5 s. `SESSION_DELTA=1` is safe but only writes 16% less (65 instead of 78 MB a turn), so it stays off.**
- [x] ~~`TF_DSV41_PIECE_RUNS=1`, `REPLAY_RUNS=1`, `TAIL_JOIN=1`.~~
      **`PIECE_RUNS` tested: six short prompts at once finish 7% sooner. Too little for how rare that is; the other two only build on it.**
- [x] ~~`TF_DSV41_KV_SPLIT=1` with its companions set the way `config.sh` sets them.~~
      **Shelved: since the reply limit changed on 12-19, production hardly waits for KV pages any more. The one run overlapped other users.**
- [ ] `TF_DSV41_DRAFT_DEPTH=4`, `DSPARK_NARROW=0`, `PF_OVERLAP=2`.
      **`PF_OVERLAP=2` is done: measured in `0128` (+1.7% at 8K, +1.1% at 64K) and live. The other two are open.**

## Code, small

- [x] ~~Write receipts for the uncommitted patches `0144` (last pass counts as prompt time) and `0145` (admission waits only for the pages it needs).~~
      **Live since 20:56 UTC in image `165b0e41ae61`: 0 failures in 322 requests, decoding unchanged.**
- [x] ~~Fix the `short=512` bypass and the `0 -> 1` round reset in `kv/sched.zig`.~~
      **Neither is a bug. The decode step runs after the piece, so 0 to 1 is right; short prompts go every round by design (`TF_DSV41_BATCH_SHORT`) and are still billed. W7 measures the cost.**
- [x] ~~Fix the `settleReady` head-of-line block on `pending[0]`.~~
      **Not a problem: each rank has one first-in-first-out write thread, so nothing behind `pending[0]` can finish before it.**
- [x] ~~Port PR #287 (fair share) and PR #308 and #307 (correctness).~~
      **Done: patches `0141`, `0139`, `0140`, live since 18:31 UTC.**
- [ ] Add the missing 30 s deadline to `engram_io.zig` `reap()`.
      **Low priority: the kernel already fails a stuck NVMe read after 30 s on both Sparks.**
- [ ] Enable the 8 idle SMs for overlapped `coef_kernel` / `engramGate` / `L2PF` work.
      **Waits for `tools/probes/sm_split.cu`: no code before it shows that kernels on separate SMs gain anything here.**

## Gates that were never run

- [ ] Run the standalone `tf-tp-test` K=2 gate. It unblocks the largest claimed per-round win.
      **Mostly overtaken. The 1.2-2.4 ms were for removing up to 86 exchange launches, and `0131` (now `0133`) removed the
      MoE half. What two halves could still save is the wire time of half a payload, about 0.6 us of a 30 KB exchange, or
      some 25 us a round (calculated, not measured): the second half still pays the full latency. The staged build makes
      `tf-tp-test`, so the exchange latency can be measured.**
      **2026-12-23: written after all (`0154`, `ROCE_HALVES=1`) and run once: no difference. Stopped there.**
- [x] ~~Run `MOE_DIRECT_RDMA=0/1` to isolate the `mhc_cuda.cu:540` HCA-0 flag bug before promoting `0129` v2.~~
      **Not needed: the shipped `0129` waits for every active HCA flag before it reads.**
- [ ] Decide whether the `R=18` bucket deserves a second test. It was measured once in `0134` v1 and
      rejected at `72.06 ms`; the blocker named at the time has since shipped.
      **No case for it now: windows that large need 5-6 streams, 7% of decode time.**

## Structural bets (choose after the measurements)

- [ ] Green-context SM partitioning for prefill alongside decode (§5.1).
      **Probe written: `tools/probes/sm_split.cu`, compiled for sm_121, not run. It needs one Spark with the server stopped,
      about a minute. Build it into the engine only if "split" beats "turns" on pause and on total bandwidth.
      2026-12-23: it does, with synthetic kernels. 32 + 16 SMs: longest pause 23 ms instead of 131, 215 GiB/s in all against 212.
      The real engine runs on a part once it is split with
      `MAX_POTENTIAL_CLUSTER_SIZE`: 35.0 ms a round on 32 SMs, 1,498 tok/s cold read on 16. Plan with gates:
      `plans/sm-partition.md`. Next: gate G1 (`tools/probes/sm_gates.sh joint`), staged, not run.**
- [x] ~~Per-expert mixed precision for the cold tail (§5.4).~~
      **Decided 2026-12-22: allowed only if the output does not change. Fewer bits in the model's experts always change it,
      so this is closed. Fewer bits in the drafter stay allowed: the model checks every draft.**
- [ ] Hugepage regions for the RoCE and NVMe paths (§5.6). The RoCE region is already device-mapped.
      **RoCE: patch `0153`, `ROCE_HUGEPAGES=1`: no difference (33.63 against 33.47 ms a round); on in production by choice. NVMe: nothing written.**
- [x] ~~One indexer kernel above 184,320 keys, chosen by M1.~~
      **Not worth writing. Decoding slows smoothly, about 1 ms a round per 100K tokens (33.7 ms at 96K, 36.6 at 393K); crossing 184K or 368K costs at most 0.2 ms.**

## Added after the tests of 2026-12-22

- [x] ~~`SESSION_MARKS` 0 against 1.~~
      **A trade-off: a burst of 8 requests sharing 30K tokens finishes starting after 58 s instead of 73, but 4,000-token follow-ups start 6-11% later. The recipe keeps 0, production keeps 1.**
- [ ] Make Engram cheaper during cold reads: it took 13% of a 96K read and 9% of a 393K one.
      **Read-ahead was already on (`PREFETCH_AHEAD=1`), and only 2.7 of the 38 s were waits for the SSD: the rest is decoding on
      one CPU thread. Patch `0152` cuts that; `ENGRAM_DECODERS=4` and `ENGRAM_SQPOLL=1` go further. Measure with "cold read tok/s".**
      **2026-12-23: no gain (3,246 tok/s either way at 96K), and decoding 29% slower with both settings. Closed: the CPU work was hidden behind the GPU.**
- [ ] Save a chat at the end of a reply. 10,678 of 11,019 follow-ups resume at the end of the last prompt and read the
      reply again: at most about 3% of the first-token wait. Large patch.
      **Not worth it as a re-read in the background, which the engine could do (warm turns): follow-ups come 0.19 s after the
      reply (median), so only 29% would find it done, about 1% of the first-token wait. Keeping the decoder's inputs while a
      reply is written would reach the rest (about 5%), but changes the decode graph: only with a Spark to test on.**
- [ ] Short turns sent back to back should owe the streams that are writing. Two writers keep 18-29% of their speed
      meanwhile, because the fair share forgives its debt when no prompt is being read.
      **Decided 2026-12-22: written, off by default. Patch `0151`, `PREFILL_CARRY_S=1`. Test with W7, W2 and W3.**
      **2026-12-23, one run: writers keep 47% instead of 18%, turns start after 1.65 s instead of 1.00.
      Repeated without the Engram settings: 51%, 1.60 s, decoding unchanged. Live in production since 16:29 UTC.**
- [ ] A long prompt stands still when a short chat joins it: time read while nobody wrote counts as debt. Found
      2026-12-22 by reading the planner. **Patch `0151`, `PREFILL_OWE_ALONE=0`, off by default. Test with W10.**
      **2026-12-23, one run: a 60K read finishes in 33.4 s instead of 36.2. Repeated without the Engram settings: 32.7 s. Live in production.**
