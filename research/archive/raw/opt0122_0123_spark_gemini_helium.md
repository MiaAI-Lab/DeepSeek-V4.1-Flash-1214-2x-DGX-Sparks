> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0122_0123_spark | Date: 2026-12-20 -->

### Findings & Expansion Analysis — `0122`/`0123` + Kernel/RoCE Polish (`sm_121` 2× DGX Spark)

All claims below are verified against the archived diff, deployment notes, benchmark harness, and `/tmp/tf1214-src` (including exact BigInt bit-level JS checks of `dense3.cu::pair_frags`, `experts_grouped.cuh::decode_tile_smem`, and `x3gm3.cu`/`x3gm_fp8.cu::decode_a3`).

---

## 1. Net-New / Expanded Ideas & Operational Modes

1. **Resolve-Time Calibration Fingerprinting + Split-Default Versioning (`serve_engine.zig:238-335`, `calib_env.zig:161-170`)**
   - `calibConfigId()` hashes the literal `"dsv41-calib-v13-p0070"` plus raw `env.Process.get(.{}, k)` strings for `TF_DSV41_X3LD_EPI_PD` (`serve_engine.zig:253`), `TF_DSV41_ATTN_SPLIT_SWA_ROWS` (`serve_engine.zig:266`), and `TF_DSV41_DENSE_PDL` (`serve_engine.zig:288`). It misses two invalidation events simultaneously: (a) **code-level default flips** when env vars are unset in `.env`, and (b) **binary/kernel/ABI changes** across rebuilds.
   - **Expanded mode:** Hash the **resolved** runtime struct values (not raw env strings), plus a build-time SHA-256 of the CUDA fatbin / `zig` engine git rev, into `calibConfigId()`. Add a lightweight startup warning when a loaded `calib-zig-*.json` is older than the binary's build timestamp, and gate automatic re-measurement on a `TF_DSV41_CALIB=auto` mode so operators do not accidentally benchmark new kernels against stale `22.519 / 65.367 / 3.234 ms` DSpark depth-pricing curves (`docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:131`).

2. **Per-Path `preIngest` Overlap for Greedy & `afterPick` (`sampling_gpu.zig:451-453`, `dspark_slots_device.zig:112-164`)**
   - `0122` wires `before_sample_sync` (`preIngest`) exclusively inside `sampling_gpu.zig:452` right before `x.done.?.synchronize()` on the **sampled** nucleus path (`top_p`/`top_k`). On greedy `T=0`, `afterPick()` (`dspark_slots_device.zig:131-141`) never triggers `preIngest()`, so `tryLaunch()` waits synchronously after `cuMemcpyDtoDAsync_v2` for `ingestRound` on the side stream.
   - **Expanded mode:** Wire `preIngest` immediately after the layer-39 `taps_mark` record or before the greedy `pick_done` host sync (independent of `chosen`), so greedy `C=1..C=4` gets the same taps-ingest overlap with the LM head and `pick_last` copy-back.

3. **Separate `gu_pd` and `dn_pd` Knobs + Register-Spill Guard for `x3ld_epi` (`block_moe.zig:297-311`, `x3ld.cu:54,222`)**
   - `0123` reuses a single `TF_DSV41_X3LD_EPI_PD` (default `2`) for both `gateup` (`gu_pd`, previously hardcoded `1`) and `down` (`dn_pd`). In `x3ld.cu:54,222`, `ld_kernel` has `__launch_bounds__(W * 32, NT == 8 ? 3 : 4)` — capping registers at `65536 / (128 * 3) = 170 regs/thread` for `NT=8`. `acc[8][2][4]` alone consumes 64 regs; doubling `PD` from `1 -> 2` doubles `ring[PD][S::NV]` + `a_ring[PD][4]`, adding **+12 regs** at `K2=6,8` (`NV=2`) and **+16 regs** at `K2=10` (`NV=3`).
   - **Operational mode:** Split into `TF_DSV41_X3LD_EPI_GU_PD` and `TF_DSV41_X3LD_EPI_DN_PD` (since `gateup` reads two inputs `xg, xu` and two trellis matrices `tp_g, tp_u`, creating different L2/register pressure than single-matrix `down`), and add a build-time `ptxas -v` / `nvcc --resource-usage` CI gate asserting **0 bytes local memory spill** for every instantiated `K2` in `x3ld_epi.cu` and `dense3.cu`.

4. **Compile-Time Guardrails & Static-SMEM Trim for Refused `GM_GU3` and Odd-`K2` `dense3` (`x3gm.cu:56-72,314`, `dense3.cu:47-92`)**
   - `dense3.cu:64-87` uses `if (K2 == 4) ... else if (K2 == 6) ... else /* K2 == 8 */`. Today only even widths `4,6,8,10,12` are instantiated (`dense3.cu:526,558,565-594`), so this is latent rather than live—and our JS BigInt check confirms `pair_frags` is **bit-exact** for `K2 ∈ {4,6,8,10,12}`. Adding `static_assert(K2 == 4 || K2 == 6 || K2 == 8 || K2 == 10 || K2 == 12)` prevents silent corruption if an odd width (`5, 7`) is ever added.
   - Similarly, add an `sm_121` build/packaging filter or `SMEM <= 101376` guard to omit the 7 permanently-refused `GM_GU3` (`x3gm.cu:314`, `107520..129024 B`) specializations from Spark fatbins to eliminate startup refusal noise and reduce binary size/load time.

---

## 2. Where I Disagree With Current Repo Consensus

1. **Disagreement #1 — Stock `int0121` Did *Not* Exhibit Non-Determinism Between `rep 0` and `rep 1`**
   - *Repo consensus (`docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:108`):* attributes stock `rep 0` vs `rep 1` SHA differences to *"per-rep salt variations / non-batch-invariant KV state."*
   - *Evidence:* `tools/bench.py:199` sends `DECODE_PROMPT + f"{c.salt}-{rep}"` (and `multi` sends `f"{c.salt}-m{n}-{rep}-{i}"` at `tools/bench.py:214`). `rep 0` and `rep 1` are simply **different prompts**, which is why their SHAs differ. By contrast, same-salt **same-rep** comparisons (`rep 0` vs `rep 0`, `rep 1` vs `rep 1`) diverged between stock and `--opt` at chars 329 and 255 (`findings.md:106-107`), whereas same-binary fresh-prompt `T=0` matched 2/2 exact SHAs (`findings.md:115`).
   - *Consequence:* Do **not** wave away the char-255/329 drift as KV noise. Since `0122`'s `ds_nuc64_chunk` FP32 SFU rewrite (`sampling.cu:2993-3005`, where `inv_t_f = (float)(1.0 / tt)`, `expf(arg)`, and `arg >= -88.0f` indeed change rounding vs FP64) and `nuc_top_merge_bf16` (`sampling.cu:878-880`, omitting `+ 0.0f` normalization on `row[col]`) only run on **sampled** paths, and since we verified `decode_tile_smem` (`experts_grouped.cuh:121-160`), `decode_a3` (`x3gm3.cu:27-58`, `x3gm_fp8.cu:25-56`), and `dense3.cu::pair_frags` (`dense3.cu:43-156`) are all bit-exact (and `x3ld.cu:84-121` double-buffering is race-free because step `s+1`'s `__syncwarp()` at `x3ld.cu:99` completes step `s`'s reads before step `s+2` writes `stage + 0`), the prime remaining suspects for greedy drift are **kernel-ordering / scheduling / `ld_evict_last32` compiler reordering** (the diff removed `: "memory"` clobbers on `cp_async.cuh:46`, `glue.cu:163,177,195`, `exl3_experts.cu:1011`, `router_glue.cu:452`, and `x3seg.cu:1440,1454`), `DENSE_PDL=1` (`block.zig:462`), or minor `fma`/numerical differences in stock vs opt build flags.

2. **Disagreement #2 — `dsv41_x3gm::gm_kernel` Refusals Are *Not* `0123` Regressions (They Are `GM_GU3`, Untouched by This Diff)**
   - *Repo consensus (`findings.md:135-138`):* asks whether `0123` increased SMEM in `x3gm3.cu`/`x3gm_fp8.cu` and caused the 7 refused kernels.
   - *Evidence:* The refused symbol is `gm_kernel<2, 2, 3..10, 1, 16, 4, 3, 4>` (`findings.md:137`), which matches `GM_GU3` (`x3gm.cu:314`), **not** `gm3_kernel` (`x3gm3.cu:356-369`) or `x3gm_fp8.cu`. Exact `Cfg` math (`x3gm.cu:58-64`) yields `A_BYTES = 2 * 128 * 64 * 2 = 32768`, `W_BYTES = 1024 * K2`, `RING = 3 * (32768 + 1024 * K2) = 107520 B` (`K2=3`) through `129024 B` (`K2=10`) plus `528 B` static shared (`rows_sh[128]` + `item_sh`). Neither `x3gm.cu` nor `GM_GU3` appears in `docs/research/opt0122_0123_combined.diff`. These 7 specializations are Hopper/DC-sized configs that always exceed GB10 `sm_121`'s `101376 B` per-CTA limit.

3. **Disagreement #3 — The `0119` 71K Joiner `-23.7%` Speedup Is Unlikely to Come From `0122` `preIngest` Overlap**
   - *Repo consensus (`findings.md:139-140`):* lists `0122` overlapped ingest as a leading hypothesis for `35.5s -> 27.1s`.
   - *Evidence:* `extra_checks.py`'s `0119` test interleaves a 71K-token prefill joiner with decode rounds while `bench.py`'s `prefill.64000` (`2971.8 -> 2965.3 tok/s`) is standalone. `0122`'s `preIngest` (`sampling_gpu.zig:452`) only overlaps a few hundred µs of DSpark taps ingest against `x.done.?.synchronize()`, which cannot shave **8.4 seconds** off a 35.5s prefill (~24%) unless it eliminated a multi-ms stall—far more plausibly explained by **`ce198b5cb` (`mailbox_common.cuh:386,421` `__nanosleep(64)` + `roce.zig:375,402` sparse abort/reap)** freeing CPU/PCIe/SM contention on the decode/RoCE threads, **or** `ATTN_SPLIT_SWA_ROWS=6` / `DENSE_PDL=1` changing interleaved decode-round SM preemption, **or** `0122` keeping the concurrent decode stream on the fast device path instead of falling off to host sync.

---

## 3. Two Architecture-Specific Wildcard Mechanisms

1. **GB10 `sm_121` Asymmetric `__nanosleep` Backoff & Dual-Rail CX7 `wait_flag` Coalescing (`mailbox_common.cuh:386,421`, `roce_device.cuh:193-212`, `roce_verbs.zig:729-733`)**
   - On GB10 `sm_121`, `ce198b5cb` inserted an **unconditional** `__nanosleep(64)` before the very first retry `ld_acquire_sys(flag)` in both `wait_flag` and `wait_flag_shared`. On Blackwell, `nanosleep.u32` is a lower bound; scheduler quantum/latency can stretch a 64 ns hint into hundreds of nanoseconds to ~1–2 µs per barrier miss. Across ~160–240 TP collectives per decode round (especially at `C=4` where `roce` payload crosses stripe thresholds and peer arrival jitter is higher), even 1–2 µs extra sleep per collective adds **0.2–0.5 ms/round** (or more if a poller misses the flag by nanoseconds and sleeps while the warp stalls) — easily masking `0123`'s EXL3 gains and matching the `-2.6%` `C=4` greedy dip (`152.61 -> 148.63 tok/s`, `findings.md:78`).
   - **Wildcard fix:** Replace unconditional `__nanosleep(64)` with a **2-tier spin** (e.g., 4–16 tight `ld_acquire_sys` polls or `nanosleep(0)` yield before sleeping, or sleep only after `polls > 8`), and expose `TF_TP_ROCE_WAIT_SPIN` so GB10 can trade power/PCIe traffic against barrier tail latency without rebuilding. Also pair this with tracking `roce_verbs.zig:729` `needsReap()` behavior under `ring_len = 64` (`roce_verbs.zig:22`) so `postStripe` never stalls in `reapWait()` at `C=4`.

2. **EXL3 `mul1` Row-Adaptive `DENSE_PDL` & `ATTN_SPLIT_SWA_ROWS` Gating on GB10's 48 SMs (`block.zig:462,520`, `block_index.zig:61-68`, `block_attn.zig:377`)**
   - Three new defaults flipped simultaneously with zero individual ablation:
     - `TF_DSV41_DENSE_PDL` (`false -> true`, `block.zig:462`): overlaps `lanes_linear_kernel` weight loads with the preceding `seg_rot_in_kernel` producer. On a 48-SM unified-memory GB10 (`~273 GB/s` LPDDR5x), launching weight-streaming CTAs early during a tiny producer kernel can **steal L2 capacity and memory-bus bandwidth** from `seg_rot_in_kernel`'s activation writes (or trigger unnecessary secondary-wave preemption), cancelling out `dense3`'s 32-bit shift/has_hi wins.
     - `TF_DSV41_ATTN_SPLIT_SWA_ROWS` (`2 -> 6`, `block_index.zig:64`): switches SWA attention from `split=1` to `split=4` for **3–6 rows**. At `C=4` greedy (`n >= 4`), `split=4` quadruples CTA count and adds cross-CTA `atom.release.gpu` ticket barriers (`attn_split.cuh:630,972`) + `merge_cols` overhead on short sliding-window keys that may already saturate GB10's memory subsystem without splitting!
   - **Wildcard opportunity:** Rather than static global defaults, gate `DENSE_PDL` on producer work size (only enable when producer grid < SM count) and tune `ATTN_SPLIT_SWA_ROWS` separately from `KV_SPLIT` context length (only split SWA when `seq_len` fills the window or `n <= 2`).

---

## 4. Top 2 Cheapest Decisive Falsification Tests

### Test 1 — Zero-Rebuild Env-Var Ablation Matrix for Flat Greedy `ms/round` & `C=4` Dip
All three kernel/scheduling default flips are already runtime env vars (`serve_engine.zig:253,266,288`) — zero rebuild required:
1. Run `bench.py --suite decode,multi --streams 4 --reps 3 --salt f0ead5d2` (fixed salt, comparing **exact per-round `ms/round`** from server `done` logs, not just `tok/s` which mixes acceptance jitter) across 4 single-knob toggles on the `--opt` binary:
   - **Arm A (baseline `--opt`):** all defaults (`DENSE_PDL=1`, `X3LD_EPI_PD=2`, `ATTN_SPLIT_SWA_ROWS=6`)
   - **Arm B:** `TF_DSV41_DENSE_PDL=0`
   - **Arm C:** `TF_DSV41_X3LD_EPI_PD=1`
   - **Arm D:** `TF_DSV41_ATTN_SPLIT_SWA_ROWS=2`
   - **Arm E:** all three reverted (`DENSE_PDL=0`, `X3LD_EPI_PD=1`, `ATTN_SPLIT_SWA_ROWS=2`) — isolates pure `0123`/`5ee90e52b`/`ce198b5cb` codegen + RoCE `__nanosleep(64)`.
- **Decisive Go/No-Go gate:**
  - If any single Arm (B/C/D) drops `C=1` greedy `ms/round` by **>= 0.5 ms (>= 1.6%)** or raises `C=4` greedy throughput by **>= 3.0%** (`>= 153 tok/s`) across >= 3 reps, that default is a net regression and must revert immediately.
  - If **Arm E** is still `>= 30.5 ms/r` on `C=1` and `< 152 tok/s` on `C=4`, then the bottleneck lies in the non-toggleable edits — specifically `ce198b5cb`'s `__nanosleep(64)` in `wait_flag` (`mailbox_common.cuh:386`) or `x3ld.cu` `decode_tile_smem` SMEM round-trip latency vs register-shuffle decode.

### Test 2 — Host/Minimal-GPU Root-Cause Check for Same-Salt Greedy Drift (Char 255/329) & `ptxas` Spill Check
1. **Before running any GPU job:** Run `nvcc --ptxas-options=-v` (or inspect `cuobjdump --dump-resource-usage`) on `x3ld_epi.cu` (`PD=1` vs `PD=2`, `K2=6,8,10`) and `dense3.cu` (`K2=4,6,8,10,12`) to verify `lmem` spills and achieved CTAs/SM.
2. **Minimal GPU check:** On the `--opt` binary, run **Arm E** above on `bench.py --suite decode --reps 2 --salt f0ead5d2` and diff exact char output against stock `bench-int0121.json` (`rep 0` vs `rep 0`, `rep 1` vs `rep 1`). If Arm E still diverges at char 255/329, bisect in 2 runs: disable `ce198b5cb` fatbin (`tp_mailbox.fatbin` from stock — pure bind-mount swap!) and compare `C=1`/`C=4` `ms/round` **and** output SHA simultaneously. (Bonus: swapping stock `tp_mailbox.fatbin` alone isolates `ce198b5cb`'s `__nanosleep(64)` with zero rebuild!)
- **Decisive Go/No-Go gate:**
  - If `lmem > 0 B` for any `K2 ∈ {4,6,8,10}` in `x3ld_epi.cu` at `PD=2`, revert `gu_pd` to `1` immediately.
  - If **Arm E** matches stock `int0121`'s exact SHAs (`1f02aa4d9e89`, `020ebaacd81c`), one of the three toggled defaults (`DENSE_PDL=1`, `X3LD_EPI_PD=2`, `ATTN_SPLIT_SWA_ROWS=6`) is non-bit-exact on `sm_121`.
  - If swapping stock `tp_mailbox.fatbin` drops `C=4` greedy round time by **>= 1.0 ms/r (>= 2%)**, rewrite `wait_flag` to spin-first before `__nanosleep`.

---

### Files Inspected
- `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md` (lines 1–144)
- `docs/research/opt0122_0123_combined.diff` (full 1,995/2,004-line index & hunks)
- `.env` (lines 1–54), `scripts/config.sh` (lines 1–218), `tools/bench.py` (lines 1–398), `start.sh` (lines 1–181)
- `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/{x3ld.cu,x3ld_epi.cu,dense3.cu,experts_grouped.cuh,x3gm.cu,x3gm3.cu,x3gm_fp8.cu,x3seg.cu}`
- `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/{attn_split.cuh,topk_cuda.cu,topk_b.cu,sampling.cu}`
- `/tmp/tf1214-src/zig/kernels/cuda/common/qmm_frag.cuh`
- `/tmp/tf1214-src/zig/src/fabric/tp/{mailbox_common.cuh,roce_device.cuh,roce.zig,roce_verbs.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_attn.zig,block_index.zig,block_moe.zig,dspark_slots_device.zig,sampling_gpu.zig,serve_engine.zig,draft/calib_env.zig}`

**Confidence:** `0.90` (high confidence on all code/math/diff findings; runtime impact of `__nanosleep(64)`, `DENSE_PDL=1`, `gu_pd=2`, and `ATTN_SPLIT_SWA_ROWS=6` must be separated on-hardware via Test 1 & stock `tp_mailbox.fatbin` bind-mount swap).

**One Next Step for Parent:** Execute **Test 1** (Arms A–E zero-rebuild env ablation on fixed salt `f0ead5d2`) plus a stock-`tp_mailbox.fatbin` bind-mount swap on the live pair, recording exact `done`-log `ms/round`, `accepted/drafted`, and same-rep SHAs before cutting the permanent `0122`+ recipe patch set and Docker overlay.