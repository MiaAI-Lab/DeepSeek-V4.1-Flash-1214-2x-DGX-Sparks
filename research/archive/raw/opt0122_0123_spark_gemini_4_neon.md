> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-neon | Swarm: opt0122_0123_spark | Date: 2026-12-20 -->

### 1. Net-New / Expanded Ideas & Operational Modes

1. **Decouple `x3ld_epi` Prefetch Depth (`gu_pd` vs `dn_pd`) to Eliminate Register-Cliff Spills**
   `block_moe.zig:297-306` ties both `gateup` and `down` to a single env knob (`TF_DSV41_X3LD_EPI_PD`, default `2`), newly flipping `gateup` from hardcoded `1` to `gu_pd=2` (for `D=5120`, `(5120/16) % 32 == 0`). Unlike `down` (`mats=1, SK=1`), `gateup` runs `mats=2, SK=4` across `I_rank/128 = 9` blocks (`config.zig:69`), launching **432 CTAs at C=1** and **~1,728 CTAs at C=4** on GB10’s 48 SMs (9–36 CTA waves — already heavily latency-hidden). Under `__launch_bounds__(128, 3)` (`x3ld_epi.cu:369`), GB10 imposes a hard **168-register/thread ceiling** (`65536 / 384`). Pushing `gu_pd=2` adds `ring[2][3]` (+12 regs for `K2=10/12`) + `a_ring[2][4]` (+4 regs) atop `acc[8][2][4]` (64 regs) and the by-value `Epi a` struct (~22 regs), eating the register headroom freed by `decode_tile_smem` and risking local-memory spills directly onto 273 GB/s LPDDR5X. Split this into `TF_DSV41_X3LD_EPI_GU_PD` (default `1`) and `TF_DSV41_X3LD_EPI_DN_PD` (default `2`).

2. **Fix `calibConfigId()` Key Blindness & Introduce Binary-Stamped Calibration Invalidation**
   `serve_engine.zig:238-315` hashes `"dsv41-calib-v13-p0070\x00"`, `dir`, `buckets`, and raw `env.Process.get` strings—**not** resolved default values and **no** engine/fatbin build digest. Because `.env` leaves `TF_DSV41_DENSE_PDL`, `TF_DSV41_ATTN_SPLIT_SWA_ROWS`, and `TF_DSV41_X3LD_EPI_PD` unset, flipping all three defaults produced the exact same filename `calib-zig-38b747bc5bd654fd.json` (`docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:131`). DSpark width/depth selection is therefore pricing against stale pre-`0122`/`0123` verify/pass timings (`22.519 / 65.367 / 3.234 ms`). Hash the **resolved** effective knob struct plus a compile-time kernel/fatbin SHA-256 (or bump the salt per patch series) and add a `--recalib` startup mode.

3. **Site-Selective `DENSE_PDL` Coexistence Mode With `L2PF=1`**
   Production runs `L2PF=1` (`L2PF_PACE_GBPS=150`, `L2PF_O_MB=16, L2PF_F_MB=11, L2PF_X_MB=16`, `scripts/config.sh:144-156`) to stream next-site EXL3 weights into GB10’s L2 during RoCE all-reduces. Flipping `TF_DSV41_DENSE_PDL` globally `false -> true` (`block.zig:462`) causes `dense3("o")` (`block_attn.zig:394`) to fire `pdl_trigger()` at `dense3.cu:283` *before* its split-K `Z` reduction, FWHT-128, and `store_or_rot` (`dense3.cu:329-404`). `dense3("wo_b")` immediately occupies idle SM slots, issues `load_group` (`evict_first`) weight loads (`dense3.cu:256`), and parks at `pdl_wait()` (`dense3.cu:257`)—contending for SMs and LPDDR5X/L2 bandwidth with `dense3("o")`’s tail (4× larger `Z` at C=4!) and `L2PF`. Make PDL site-selective: **disable** on `o -> wo_b` and `L2PF`-prefetched sites, and enable only on cold, short-producer sites (`rot_in -> q_a/kv_a`).

4. **Close the `0122` `preIngest` Uncertified-Fallback & Mixed-Batch Audit Gap**
   In `sampling_gpu.zig:452`, `before_sample_sync` (`dspark_slots_device.zig:112-128`) launches `ingestRoundAsync` on `x.side.stream` *before* `x.done.synchronize()`, Tier-2 exact nucleus certification (`sampling_gpu.zig:456-487`), and the `all_cert` gate (`sampling_gpu.zig:490-500`). If Tier-2 fails to Tier-3 `wholeRow` (`!all_cert`) or `tryLaunch` declines capture (`dspark_slots_device.zig:245-252`), `preIngest` has already written uncertified window taps into slot rings (synchronizing via `r.stream.wait(sd.done)` at `dspark_slots_device.zig:106,147,248`, which prevents data races only if no earlier error bypasses `dropDevice`/`afterSample`). Additionally, in multi-segment sampled batches where `runNucleusSegments` runs multiple times per forward, `if (x.pre_ingested) return` (`dspark_slots_device.zig:115`) skips later segments’ overlap. Add an explicit host contract test covering Tier-2 failure + mixed greedy/sampled batches and guard `pre_ingested` with `errdefer` stream sync.

5. **Production Rollout Safety: Eliminate Ephemeral Bind-Mount Drift**
   Current `--opt` deployment bind-mounts `/tmp/tf-opt/{tensorfold-dsv41,tf-dsv41,tp_mailbox.fatbin}` via `relaunch.py` (`findings.md:41-49,142`), bypassing `image_hash()` (`scripts/config.sh:81-89`), `start.sh` (`start.sh:103-164`), and `memguard.sh` lifecycle hooks. Cut a proper recipe patch set (`0122+`) and verify `aot-needs`, `tf-dsv41-assets`, and `tf-dsv41-engram-pack` ABI parity before promoting.

---

### 2. Where We Disagree With Current Repo Consensus

1. **Disagreement #1 — The 7 Refused `dsv41_x3gm::gm_kernel` Specializations Are *Not* a `0123` Regression (`findings.md:135-138`)**
   The findings doc flags the 7 startup refusals (`528 + 107520..129024 B shared > 101376`) as a possible `0123` SMEM regression in `x3gm3.cu`/`x3gm_fp8.cu`. Direct source inspection disproves this:
   - The refused symbols are **v1** `dsv41_x3gm::gm_kernel<2, 2, K2, 1, 16, 4, 3, 4>`, corresponding to `gu_tiles[3] = .{1, 16, 4, 3, 4}` across all 7 entries of `gm_k2s = .{3, 4, 5, 6, 7, 8, 10}` (`exl3_block_x3gm.zig:14-15`).
   - `GmShape.of(2, 2, k2, .{1, 16, 4, 3, 4})` (`exl3_block_x3gm.zig:30-39`) yields `ring = 3 * (32768 + 1024 * k2) = 107,520..129,024 B` — matching the log to the exact byte against GB10’s `gm_smem_max = 101,376 B` (`exl3_block_x3gm.zig:18`, `exl3_block_exl3.zig:218`).
   - `0123` never modified `x3gm.cu` or `exl3_block_x3gm.zig` (only register ALU in `x3gm3.cu:38-52` and `x3gm_fp8.cu:36-50`). With `GM_V2=1, GM_V3=1, GM_GU2=0` (`scripts/config.sh:177-183`), v1 `gm_kernel` isn't even dispatched on prefill. This is harmless pre-existing `sm_121` vs Hopper 228 KB SMEM noise.

2. **Disagreement #2 — `ATTN_SPLIT_SWA_ROWS=6` Is Nearly Inert and Likely Net-Negative, *Not* a Broad Win or Bit-Exactness Culprit**
   Raising `TF_DSV41_ATTN_SPLIT_SWA_ROWS` from `2 -> 6` (`block_index.zig:64`) sounds impactful, but `config.zig:72` shows only **2 of 40** main layers (`L0, L1`) have `compress_ratios == 0` (SWA-only) with `window = 128` (`config.zig:66`, just 2 KV tiles of 64 tokens), while DSpark’s 3 SWA layers (`40..42`) still read `TF_DSV41_DRAFT_ATTN_SPLIT_ROWS` (default `2`, `block_index.zig:71`). Moreover, `split=4` in `attn_split.cuh:935-962` (`kernels_ops.zig:606`) splits the 512-dim head output into `4×128` column slices (`merge_direct_swa` at `attn_split.cuh:208-237` is **bit-exact** with `P=1`!), meaning each of the 4 CTAs **re-reads K and recomputes QK^T/softmax 4×** across a tiny 128-token window.

3. **Disagreement #3 — Greedy Divergence & Flat `ms/round` Are Explained by Un-Gated Defaults + `0122` Scope, Not Broken EXL3 Math**
   - **Why `top_k=20` jumped +23.5% while greedy stayed flat (`30.76 ms/r`):** `0122`’s `preIngest` overlap (`sampling_gpu.zig:452`) runs *only* inside `runNucleusSegments` (sampled mode); greedy (`T=0`, `afterPick`) gets **0% of `0122`**, exposing the net regression from `gu_pd=2`, `DENSE_PDL=1`, and unconditional `__nanosleep(64)` in `wait_flag` (`mailbox_common.cuh:386,421`).
   - **Bit-exactness audit:** Exhaustive verification of `decode_tile_smem` (`experts_grouped.cuh:104-149`, all `K2=2..16`), `dense3::pair_frags` (`dense3.cu:46-135`, `K2=4,6,8,10,12`), `fwht128`/`fwht128_pair` sign-XOR (`x3ld_epi.cu:56-68`, IEEE-754 RNE identical), `kv_glue.cu:219-290`, and `topk_cuda.cu:196-205` confirms **zero bit errors on greedy (`T=0`) math**. (By contrast, `0122` *did* break FP64 bit-exactness for **sampled** DSpark drafts in `sampling.cu:2994-3005`, replacing FP64 `exp()` with FP32 `expf()` + `-88.0f` clamp.) For same-salt greedy `bench.py` (`f0ead5d2`) diverging at chars 255/329 while opt-vs-opt matched 2/2 (`findings.md:105-115`), the prime suspects are either (a) subtle counter/coherence hazards from replacing `atomicExch` with plain stores (`*tk = 0` / `a.cnt[0..2] = 0` in `attn_split.cuh:108,131`, `mhc_cuda.cu:337-339,360`, `mhc_tail.cuh:434-436`, `x3ld_epi.cu:275,314`) + dropping `: "memory"` clobbers (`cp_async.cuh:46`) under `DENSE_PDL=1`, or (b) live KV-pool/session state drift between the 23h-warmed stock server and freshly booted `--opt` (`findings.md:68`).
   - **Why `0119` 71K joiner sped up 24% (`35.5s -> 27.1s`, decode gap p50 `12ms -> 4ms`) while 64K standalone prefill was flat (`2971 -> 2965 tok/s`):** Standalone 64K prefill is LPDDR5X-bound in `x3gm3`/`pfdense`. `0119` interleaves `PREFILL_PIECES=1` (`512` rows) with live decode—hitting `ce198b5cb`’s RoCE proxy CPU relief (`roce.zig:371-399`, `roce_verbs.zig:606-635,725-733`, cutting `nowNs()` calls and 15/16 `ibv_poll_cq` polls on pinned `ROCE_CPU=15`) plus `5ee90e52b`’s `topk_cuda.cu`/`topk_b.cu` Pass-2 elimination across 8 long-context indexer layers per decode round (and fresh-vs-23h-warmed allocator fragmentation as a confounder to verify).

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Two-Phase Adaptive RoCE Flag Poller (`spin-hot -> backoff`) + Per-Stripe `x3ld_epi` Early Doorbell on Dual-Rail CX7**
   On GB10 unified coherent memory (Grace CPU + `sm_121` + dual-rail 200 GbE CX7), a single-row decode all-reduce moves only `5120 × 2 B = 10 KB` (~0.5 µs wire time, ~2–4 µs HCA RTT). Inserting unconditional `__nanosleep(64)` at the top of `wait_flag` / `wait_flag_shared` (`mailbox_common.cuh:386,421`) penalizes ~80–90 barriers/round with hardware sleep-floor jitter right at the arrival edge and distorts `TF_TP_ROCE_FAST` poller stagger (`mailbox_ce.cuh:438-441`, `roce_device.cuh:188-193`). Replace it with a **two-phase poller**: tight `ld_acquire_sys` for the first `~4 µs` (`globaltimer() - t0 < 4000`, zero jitter on balanced decode), then stepping to `__nanosleep(64 -> 256)` only under genuine rank skew (e.g., `0119` prefill/decode overlap or Engram NVMe cache misses on `HEAD_ENGRAM_DIR`/`WORKER_ENGRAM_DIR`, `.env:18-19`). Pair this with a **split-stripe RoCE trigger** in `x3ld_epi` `down` (`x3ld_epi.cu:321-334`) so completed 128-col chunks (`nb`) stream onto Rail 0/Rail 1 while remaining SMs finish combining, overlapping CX7 wire latency with the MoE tail.

2. **Cluster-DSMEM K-Broadcast SWA Kernel (`P=2/4` Without 4× K Redundancy) for `L0/L1` & DSpark**
   `sm_121` natively supports Thread Block Clusters + DSMEM (already used by `topk_cuda.cu` and `split_kernel<P=2,4>`, `kernels_ops.zig:605-606`). Rather than raising `ATTN_SPLIT_SWA_ROWS=6` (which duplicates K loads and QK^T compute 4× on `window=128`), have CTA rank 0 of a 2-CTA or 4-CTA cluster stage the 128-token FP8/BF16 SWA KV ring (`256 × 576 B ≈ 147 KB` tiled into 64-token chunks) and broadcast `P = softmax(QK^T)` (`16 × 64` FP16 = 2 KB) via DSMEM to peer CTAs handling disjoint `D=512` V-column slices (`128` or `256` cols each). This cuts SWA K-cache LPDDR5X traffic by **4×** while preserving full SM occupancy across `n = 1..6` rows for both `L0/L1` and all 3 DSpark layers (`config.zig:72`).

---

### 4. Top 2 Cheapest Decisive Falsification Tests

1. **Test 1 — Zero-Rebuild 4-Point Env-Var Ablation + Same-Salt SHA Check (~8 min GPU, no recompile)**
   On the staged `--opt` binary (using `relaunch.py --opt` with env overrides), run `tools/bench.py --suite decode --salt f0ead5d2 --reps 2` plus `bench_ds41.py` C4 greedy under four settings:
   - **(A)** `TF_DSV41_DENSE_PDL=0`
   - **(B)** `TF_DSV41_X3LD_EPI_PD=1`
   - **(C)** `TF_DSV41_ATTN_SPLIT_SWA_ROWS=2`
   - **(D)** All three reverted (`DENSE_PDL=0 X3LD_EPI_PD=1 ATTN_SPLIT_SWA_ROWS=2`) + fresh calibration (`TF_DSV41_CALIB=measure`).
   - **Go/No-Go Gates:**
     - **Latency gate:** Any single toggle that cuts C=1 greedy `ms/round` by `>= 0.5 ms/r` (`<= 30.25 ms/r`) or restores C=4 greedy `agg_dec >= 152.6 tok/s` (`+4.0 tok/s`) is a **Hard NO-GO** for that new default—revert it in code immediately. If **(D)** still underperforms stock on C=4 greedy, **`__nanosleep(64)` in `mailbox_common.cuh:386,421`** is isolated as the sole un-gated culprit (rebuild `tp_mailbox.fatbin` alone to confirm).
     - **Bit-exactness gate:** If **(D)** restores stock SHAs (`1f02aa4d9e89` / `020ebaacd81c`) on `--salt f0ead5d2`, one of the 3 defaults (most likely `DENSE_PDL=1` + counter/clobber interaction) caused the drift. If **(D)** still diverges, run `tools/exact.py` with `SESSIONS=0` back-to-back on `--stock` vs `--opt` to isolate KV-state drift vs a remaining kernel delta.

2. **Test 2 — CPU-Only Host Contract Suite + `x3ld_epi` Register/Spill Audit (~2 min, zero GPU downtime)**
   On `build-host` (`/tmp/tf1214-build/src`), execute:
   1. `zig build test-dsv41-bounds-host test-dsv41-cuda-host test-dsv41-prefill-contract-host test-dsv41-serve-line-host test-dsv41-sm-host test-dsv41-assets-host` (`zig/build/dsv41_cuda.zig:63-77`, `zig/build/dsv41_assets.zig:17`).
   2. `cuobjdump --dump-resource-usage` on `/tmp/tf-opt/tensorfold-dsv41` vs stock for `dsv41_x3ld_epi_gu_{1,2}_{8_8,2_10,2_12}` and `lanes_linear_kernel`.
   - **Go/No-Go Gates:** **Hard NO-GO** on image promotion if any host test fails, OR if `dsv41_x3ld_epi_gu_2_2_10` / `2_2_12` reports `> 0 B` local-memory spill (`lmem`/`stack frame`) while `gu_1_*` has `0 B` spill. **GO** only when all 6 host test suites exit `0`, `gu` spill is `0 B`, and `calibConfigId()` includes resolved defaults + binary digest.

---

### Files Inspected
- `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `docs/research/opt0122_0123_combined.diff`
- `.env`, `scripts/config.sh`, `start.sh`, `tools/bench.py`, `tools/prefill_yield_check.py`, `zig/patches-upstream/0119-core-0119-deliver-decode-before-finals.patch`
- `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/{attn_split.cuh,kv_glue.cu,mhc_cuda.cu,mhc_tail.cuh,router_narrow.cuh,sampling.cu,topk_b.cu,topk_cuda.cu}`
- `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/{dense3.cu,experts_grouped.cuh,x3gm3.cu,x3ld.cu,x3ld_epi.cu}`
- `/tmp/tf1214-src/zig/src/cuda/{exl3_block_exl3.zig,exl3_block_x3gm.zig}`
- `/tmp/tf1214-src/zig/src/fabric/tp/{mailbox_common.cuh,roce.zig,roce_verbs.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_attn.zig,block_index.zig,block_moe.zig,block_prefetch.zig,calib_gpu.zig,config.zig,dspark_emit.zig,dspark_slots_device.zig,kernels_ops.zig,kernels_replay_ops.zig,sampling_gpu.zig,serve_engine.zig}`
- `/tmp/tf1214-src/zig/build/{dsv41_assets.zig,dsv41_cuda.zig}`

**Confidence:** 0.92 (every code path, SMEM formula, EXL3 bit-extractor, and config default was directly read and mathematically verified; only hardware-measured spill counts and per-knob runtime deltas await Tests 1 & 2).

**Next step for parent:** Run **Test 2** (CPU-only host tests + `cuobjdump --dump-resource-usage` on `dsv41_x3ld_epi_gu_2_*`) immediately while queuing **Test 1**’s 4-point zero-rebuild env-var ablation (`DENSE_PDL=0`, `X3LD_EPI_PD=1`, `ATTN_SPLIT_SWA_ROWS=2`, all-3 + `CALIB=measure`) on the Sparks before cutting any overlay image.