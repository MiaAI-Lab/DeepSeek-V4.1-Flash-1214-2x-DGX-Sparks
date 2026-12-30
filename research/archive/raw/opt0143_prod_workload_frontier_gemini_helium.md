> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0143_prod_workload_frontier | Date: 2026-12-22 -->

### 1. Net-New / Expanded Ideas and Operational Modes

1. **Eliminate the Layer-20 `184,320`-Key & `64 MiB` `INDEX_BUDGET_MIB` Long-Context Decode Cliffs.**
   Production telemetry puts 62% of decode time at `>=128K` context, with round latency jumping `39.4 ms (64–256K) → 47.5 ms (>512K)` (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:99,216`) and small-append stalls surging to 36% above `256K` (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:256`). Two independent hard cliffs in `/tmp/tf1214-src` sit right inside that band:
   - Layer 20 is the sole `ratio=1` candidate source (`fixtures/config.json:119-140`, `kv/layout.zig:105-107`). `topk_cuda.cu:19` caps cluster-DSMEM radix top-K at `8 * 512 * 45 = 184,320` keys; at `pos = 184,321` tokens, `block_index.zig:12,213-227` drops layer 20 from `tf_dsv41_attn_cuda_v1.topk` onto Triton `_dtopk` for every decode round.
   - `scripts/config.sh:198` hardcodes `INDEX_BUDGET_MIB=64` (down from the engine's `256 << 20` default at `block.zig:147`). Because `block_index.zig:105` checks `n * nvis * 12 > e.o.index_budget`, decode batches fall off into multi-pass `e.blocked(...)` (`block_index.zig:147-189`, launching Triton `i64` `_keys` + `glue("topk")` + `_block_keys` per block) at **`nvis = 174,762` (`R=32`), `116,508` (`R=48`), and `87,381` (`R=64`)**.
   Raising `INDEX_BUDGET_MIB` alone fixes the second cliff—better yet, **split `decode_index_budget` from `prefill_index_budget`** so decode stays unblocked up to `350K–700K` without inflating `kv/sched.zig:94`'s prefill memory price (`index_gib * budget_mib / 256.0`).

2. **Context-Length-Conditioned DSpark Verify Pricing (Online EWMA) + Chunked `5–6`-Stream Draft Costing.**
   `draft/costs.zig:15-23,96-132` models `verify[r-1]` and `verify_multi[s-1][r-1]` as flat across context length, calibrated at short context. Real decode rounds swing `+39%` from `34.1 ms (<2K)` to `47.5 ms (>512K)` (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:216`). Consequently, `draft/depth.zig:52-63,406-447` feeds a stale short-context cost table into both `bestK` and `evalWidthUtility`, distorting the fixed-cost vs. marginal-row trade-off at 128K–512K (where `_scores` scales linearly with `rows * nk`). Add a deterministic rank-0 online EWMA residual bucketed by `log2(max_pos)` inside `depth.zig:close()`—zero `block.Options` change, zero calibration bloat—and replace `draftMsForWidth`'s linear slope `v4 + (v4 - v3) * (w - 4)` (`draft/costs.zig:46-51`) with an explicit two-pass model for `S = 5..6` (the review doc notes a `5.83 ms` vs. `8.24 ms` gap at `docs/research/2026-12-22_repo_review_and_experiment_plan.md:141`).

3. **Turn On Existing Zero-Kernel Multi-Segment Batching (`PIECE_RUNS` / `REPLAY_RUNS` / `TAIL_JOIN`) and Make `PIECE_RUNS` Mark-Aware.**
   The review plan labels "Batch short prefills" as requiring a new patch (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:187,220`). In fact, `/tmp/tf1214-src` already implements all three behind env flags (`draft/lanes.zig:148,151-159`, `target.zig:558-594,612-629`): `TF_DSV41_PIECE_RUNS=1`, `TF_DSV41_REPLAY_RUNS=1`, and `TF_DSV41_TAIL_JOIN=1`—none are set in `scripts/config.sh`. One interaction to fix before enabling: `target.zig:563-565` disables `piece_runs` whenever *any* piece crosses or reads a mark under `TF_DSV41_SESSION_MARKS=1`. Partition the round's pieces into mark-free runs vs. singletons instead of bailing out on the entire batch.

4. **GPU-Event Fair-Share Accounting + Adaptive `PREFILL_DECODE_ROWS` (Instead of Host `stream.synchronize()`).**
   `kv/sched.zig:527` caps prefill chunks flat at `PREFILL_DECODE_ROWS=512` regardless of whether active decoders are at 2K (`34.1 ms`) or 512K (`47.5 ms`), and regardless of `PREFILL_SHARE`. Replace `0141`'s blocking `Rounds.sync` (`zig/patches-upstream/0141-core-0141-count-a-prefill-piece-s-GPU-time-as-prefill-time.patch:41`) with a CUDA event pair bracketing each piece (non-blocking poll on the next round) and scale piece size against the active decoders' measured round latency so large `1024–2048`-row pieces recover prefill efficiency (`1,900 → ~2,900 tok/s`, per `docs/research/2026-12-22_repo_review_and_experiment_plan.md:192`) without stalling rank 0's dispatch loop or rank 1's RoCE plan launch.

5. **Close the `KV_SPLIT` + `0143` Staging/Admission Feedback Loop.**
   Under `0143`, `sessions_gpu.zig:126` sizes disk staging to `staging = @max(2, o.staging_mib / 8)` (`16 × 8 MiB = 128 MiB` at default `staging_mib=128`), while a single 200K-token session file is `~340 MB` (`170 MB / 100K`, `zig/patches-upstream/0143-sessions-0143-write-saved-sessions-to-NVMe-in-the-background.patch:6`). Allow up to 4 in-flight parks only when staging exceeds one park, or stream directly via `O_DIRECT` from pinned chunks, and couple `kv/sched.zig` to `SESSION_SKIP_COVERED=1` (`scripts/config.sh:139`) so superseded turns of the same long chat do not saturate NVMe write queues and re-trigger SSD trim collapse (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:258`).

---

### 2. Where I Disagree With Current Repo Consensus

1. **`0141`'s `Rounds.sync` is the wrong primitive, and `short <= 512` still punches a hole through fair share.**
   `0141` waits on the GPU stream synchronously after pieces before `t1` (`0141-...patch:41-43`). That guarantees accurate `piece_s`, but it introduces a full host-GPU drain bubble on every mixed round—delaying decode launch, draft setup, and TP=2 plan handoff. Worse, `kv/sched.zig:556` exempts every prompt with `left <= p.s.short` (`512` tokens) from `!allow` fairness debt. Because **79% of production prefill time is `<16K` cached appends** (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:101`), bursts of small appends still run unthrottled ahead of decoding writers even after `0141`.

2. **`0143`'s `kv/sess.zig:77` silently turns pool pressure worse under async eviction, and `settleReady` head-of-line blocks across ranks.**
   In `0143`, `kv/sess.zig:77` sets `shared = 0` whenever a RAM hit has an in-flight NVMe park (`store.entry(h.id).extra.job != null`). While safe against a race, it forces admission to double-reserve **100% of prompt KV pages** for a continuation hitting a session still sitting in RAM—triggering spurious pool waits or cascading evictions right when the pool is tightest. Meanwhile `store.zig:409-421` (`settleReady(most)`) polls only `s.pending.items[0]` with a synchronous rank vote `a.all(...)`, so a slow write on rank 1 (SSD variance) stalls settlement of faster parks behind it while `128 MiB` staging contention caps real concurrency below the advertised `4` in flight.

3. **`0135` (`dspark_int4_head`) shouldn't be treated as a settled win—it's DRAM-bound, occupancy-starved, and has a dual-default drift.**
   The review doc rightly re-grades `0135` as **Undetermined** (`docs/research/2026-12-22_repo_review_and_experiment_plan.md:88`), yet `scripts/config.sh:600` still defaults `DSPARK_INT4_HEAD=1` while the engine defaults `false` (`dspark_int4_head.zig:20`)—repeating the exact `DENSE_PDL` split default `0136` just cleaned up. Kernel-wise, `dspark_int4_head.cuh:29-37,154-242` launches `64` threads/CTA (`2 warps`) with `34,816 B` SMEM (2 CTAs/SM = **4 warps/SM**, leaving 32 KiB SMEM idle on GB10's `101,376 B`) while executing scalar `int→float→mul→__floats2bfloat162_rn` inside the K-loop and turning off `dsPrefetchHead` (`dspark_emit.zig:457-459`). Worse, at `0.82 ms` for `177.5 MiB` (`216 GB/s` of GB10's `~273 GB/s`), any further speedup needs fewer bytes (e.g., larger groups or skipping the pass), not micro-tuning.

4. **`tools/ab_bench.py` still misses the production cliffs and mis-measures async NVMe traffic.**
   Defaults at `tools/ab_bench.py:398-401` (`--context 100_000`, `--append-contexts 100_000,200_000`, `--pool-context 100_000`, `--chat-context 40_000`) never cross `topk_cuda`'s `184,320`-key cliff (`block_index.zig:12,213`), the `256K` stall knee, or `>512K`. And `W6` (`tools/ab_bench.py:181,189-195`) sleeps a blind `1 s` after the last turn and reads only rank 0's `/proc/diskstats`—missing delayed `0143` background flushes and staying completely blind to rank 1 writes.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Shard `index_k` Across TP=2 + Single-HCA Top-512 Merge (Exploiting `0142`'s `16 KiB` RoCE Limit).**
   Today `kv/layout.zig:61-62` splits only `comp` (`584 B/row`, `1,460 → 730 B/tok`), leaving `index_k` (`132 B/row`, `330 B/tok`) **replicated on both ranks**—31% of the entire `KV_SPLIT=1` pool (`330 / 1,060 B/tok`). Because top-K over a disjoint page partition is associative, each rank can store and score only its owned `index_k` pages (`165 B/tok` saved → **`895 B/tok` total, +18.4% pool capacity** on top of `KV_SPLIT=1`), select its local top-512 `(score_image, global_pos)` pairs, and exchange `512 × 8 B = 4,096 B/row`. At `R=1..4`, that payload is `4–16 KiB`, **fitting inside `0142`'s single-HCA `16,384 B` RoCE fast path** (`roce_guard.zig:68`). Bonus: `_scores` HBM traffic halves, and layer 20's cluster-DSMEM `topk_cuda` reach doubles from `184K → 368K` tokens before touching Triton `_dtopk`.

2. **Two-Byte (`uint16_t`) MSB Radix Filtering in `topk_cuda.cu` (2× Cluster Capacity in Identical `92 KiB` SMEM).**
   `topk_cuda.cu:19,74` allocates `extern __shared__ uint32_t img[]` (`512 * 45 * 4 = 92,160 B`), limiting an 8-CTA cluster to `184,320` keys. Storing only the upper 16 bits (`uint16_t img_hi[]`) in the same `92,160 B` doubles capacity to **`368,640` keys** (`737K` combined with Wildcard #1). Passes 0 and 1 run entirely in SMEM to narrow to the K-th 16-bit bucket; only elements matching that bucket re-read their low 16 bits from `srow[]` in L2/HBM for exact passes 2–3 and tie-breaking by lower position—preserving **bit-exact parity** with current `topk_kernel`.

---

### 4. Top 2 Cheapest Decisive Falsification Tests

1. **Offline/Single-Restart `INDEX_BUDGET_MIB` & `184K`-Key Cliff Isolation (1 restart, zero kernel edits).**
   Run `tools/ab_bench.py` (`W1` + `W3` only, 7 reps, A-B-B-A) with `--context` pinned at **`160K`, `200K`, and `300K`**, comparing `INDEX_BUDGET_MIB=64` vs. `256` at `1–2` and `4` streams (checking `TF_DSV41_PHASES` and `ms per round` separately from `tok/round`). Also run a CPU/host check confirming `index_scratch.zig:29-39` stays inside the boot VRAM floor at `256 MiB`.
   - **Go:** `>=5%` drop in `ms per round` or `>=200 ms` drop in `W3` TTFT at `200K–300K` (and A/A delta `<1.5%`), proving the indexer budget / `_dtopk` transition accounts for a major share of the `64–256K → >512K` penalty.
   - **No-Go:** `<1.5%` delta across `160K → 300K` with `INDEX_BUDGET_MIB=256`, falsifying the `blocked()`/`_dtopk` hypothesis and directing effort to KV-gather / attention `attn_split.cuh` profiling instead.

2. **CPU/Host-First + Zero-Build `PIECE_RUNS` / `0141` Replay Check on Recorded Mixed-Load Trace.**
   First, run a pure host test extending `0141`'s `lane_rounds_test.zig` harness with a simulated `10 ms` CPU dispatch overlap and bursty `<=512`-token appends to measure (a) the bubble added by `Rounds.sync` and (b) writer starvation from `short=512` bypassing debt (`kv/sched.zig:556`). Second, on a single quiet window with `TF_DSV41_PIECE_RUNS=1 TF_DSV41_REPLAY_RUNS=1 TF_DSV41_TAIL_JOIN=1` (with `SESSION_MARKS=0` first to isolate `target.zig:563`), run `ab_bench.py` `W2` + `W4` (`--reps-w2 4`, `--reps-w4 2`, checking `foreign == []`).
   - **Go:** `W4` last-TTFT drops `>=40%` (spread `<0.4 s`), and `W2` writers retain `>=2×` tok/s with reader TTFT `<=1.5×` baseline.
   - **No-Go:** `W4` spread stays `>=0.8 s` or `W2` writer p99 pause exceeds `800 ms`—in which case replace `0141`'s synchronous wait with event-based timing and gate `short` appends behind fair-share debt before shipping larger `PREFILL_DECODE_ROWS`.

---

**Files inspected:** `docs/research/2026-12-22_repo_review_and_experiment_plan.md`, `docs/research/2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head.md`, `scripts/config.sh`, `start.sh`, `tools/ab_bench.py`, `zig/patches-upstream/{0136,0137,0138,0139,0140,0141,0142,0143}-*.patch`, and `/tmp/tf1214-src/zig/{src/families/deepseek_v41/{kv/{sched,split,layout,marks,sess}.zig,draft/{costs,depth,lanes,calib_measure}.zig,sched_host.zig,block_index.zig,block_attn.zig,block_prefill.zig,block_prefill_select.zig,block_prefill_attn.zig,dspark_int4_head.zig,dspark_emit.zig,index_scratch.zig,l2pf.zig,target.zig,rowmode.zig,fixtures/config.json},kernels/cuda/deepseek_v41/{dspark_int4_head.cuh,topk_cuda.cu,topk_keys.cu,attn_split.cuh,kvsplit.cu}}`.

**Confidence:** `0.90` (all claims grounded directly in inspected repo files, uncommitted patches `0136`–`0143`, and `/tmp/tf1214-src` at `0135`; no GPU kernels were executed during this audit).

**One next step for the parent:** Run Falsification Test 1 (`ab_bench.py` swept across `160K`/`200K`/`300K` comparing `INDEX_BUDGET_MIB=64` vs. `256` with `TF_DSV41_PHASES`) alongside a standalone host test of `0141` + `short=512` starvation before authorizing any further kernel or scheduler patches.
