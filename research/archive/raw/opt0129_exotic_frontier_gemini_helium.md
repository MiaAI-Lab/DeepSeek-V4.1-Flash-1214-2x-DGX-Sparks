> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0129_exotic_frontier | Date: 2026-12-21 -->

## 1. Net-New / Expanded Ideas & Operational Modes (Mined From Sibling Research Lanes)

All five ideas below are **verified absent** from `/tmp/tf1214-src/zig/src/families/deepseek_v41/` (via targeted greps) and do **not** touch the GB10 GPU clock-lock.

1. **`1017` `0281` `MARKOV_CACHE` + `0282` `DRAFT_PREFETCH` (Zero-Bit-Change DSpark Speedup):**
   Grep across `/tmp/tf1214-src/zig/src/families/deepseek_v41/` confirms zero references to `markov_cache` or `draft_prefetch`. On `1017` (`DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/runs/k280/main/REPORT.md:20-35`, `best-runtime.md:5`), `TF_DS_MARKOV_CACHE=4096` cut drafter `pass_ms` by **`-0.20/-0.22 ms` (`-5.0%`)** by dropping Markov bias cache miss rate from `52.2% -> 24.2%` (`+473 MiB/rank`), and `TF_DS_DRAFT_PREFETCH=1` cut **`-0.18/-0.17 ms` (`-4.2%`)** with identical drafts (19/19). Because 1214 runs with `5.5/5.0 GiB` free (`docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md:69`) and already enables `MARKOV_FP8=1` (`scripts/config.sh:226`), start with an FP8-packed `mc2048` (~120–236 MiB/rank) + paced `DRAFT_PREFETCH` to push `0129`'s `3.196 ms` draft record below `~2.9 ms`.

2. **`draft-hints` `0720-glm-frontier-hint.patch` (Frontier-Confidence Adaptive Draft Gate):**
   Zero matches in 1214. On GLM-5.3 (`glm53-tensorfold-spark-draft-hints/patches/0720-glm-frontier-hint.patch:1-20`), the sampler appends one `logsumexp` float per rank onto the existing candidate all-gather (zero extra sync, zero extra readback) to recover the target's exact top-1 probability `p1` at the accepted frontier (`row keep - 1`). In GLM-5.3's 949k-row sample, 9% of rows had `p1 < 0.5`. Capping doomed low-confidence rounds to width 1 (or plain `R=1`) is **100% lossless** (drafts only propose) and on 1214 `multi.4`/`multi.6` can shrink the shared batch bucket `R` for *all* co-scheduled streams. Adapt by riding one `f32` onto `forward_sample.zig:59`'s existing `.f64` all-gather (note `forward_sample.zig:41-59` handles `TF_DSV41_GREEDY_GPU`; extend to sampled verify too).

3. **`0129` Follow-On + `GLM-5.3` `0100-glm-draft-prelaunch.patch` (DSpark Zero-Bounce + Sampled Draft Prelaunch):**
   - `zeroBounceAttn` only runs on the **backbone** (`block.zig:543-551,796`, `block_attn.zig:408-412`). In `dspark_emit.zig:338,425-428`, DSpark's `wo_b` still writes `L.part` and copies locally inside `tp_roce` `kGather` (`mailbox_ce.cuh:474-480`) on every draft block. Extending `zeroBounceAttn` to `dspark_emit.zig` removes extra memory traffic from the `3.196 ms` draft path.
   - `GLM-5.3` `patches/0100-glm-draft-prelaunch.patch:1-20` launches the next draft block pass immediately at round end while rank 0 emits/schedules. 1214 already exposes `after_pick` for greedy `pick_last` (`forward_sample.zig:71-76`), so extending prelaunch overlap to `sampled` + multi-slot rounds targets `draft_wide` (`3.58–4.67 ms` in `calib-0129-v2-a0c8c0f39b58af10.json:76-78`).

4. **`1017` `0001-c7-indexer-split.patch` + `0010-rdma-idle-nap.patch` (Verified Unbuilt in `transfer-review-1214`):**
   Both are listed `UNBUILT` in `transfer-review-1214/unbuilt-patches.tsv:2,6`.
   - `0001` splits prefill indexer across both ranks above 131K tokens (`+4.25%` at 256K, `+7.46%` at 400K, bit-exact), directly targeting 1214's 256K prefill drop (`2,696` vs `3,274 tok/s` at 64K, `docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md:14,54`).
   - `0010` naps the idle RoCE proxy instead of burning a Grace core per rank. Today `roce.zig:33,382` executes `idle_spins: u64 = 20_000_000` tight polls before sleeping `20 µs` (`roce_multi.zig:34,374` does the same). Cutting idle spin lowers thermal/power load and LPDDR5X/fabric contention during quiet/decode gaps with zero clock-lock changes.

5. **`GLM-5.3` `0630-glm-batch-idle-doorbell.patch` (Thermal Headroom Without Touching Clock-Locks):**
   `glm53-tensorfold-spark-draft-hints/docs/BATCH-IDLE.md:1-30` parks worker rank 1 on the existing TCPStore when all batch slots are empty (0% idle GPU utilization, zero numerical change). Because the GB10 clock-lock is frozen, eliminating idle spinning collectives prevents heat soaking ahead of bursty `multi.6` / 256K requests.

---

## 2. Where I Disagree With Current Repo Consensus (Including `0129` v2 Root Causes)

### Disagreement 1 — `0129` v2 Puzzle 1 (`thinking=True` divergence) is a textbook dual-HCA PTX memory-model race, not a random flake
In `mhc_cuda.cu:18`, `D = 5120`, so `padded = (R * 5120 * 2 + 15) & ~15 = R * 10240` (`mhc_cuda.cu:489`). Therefore:
- At `R == 1`, `padded = 10240 <= 16384` -> `wait_hca = 1`.
- At **every `R >= 2`**, `padded >= 20480 > 16384` -> **`wait_hca = 2`** (`mhc_cuda.cu:490`, matching `roce_guard.zig:13-17`).

Now trace the synchronization:
- `mhc_cuda.cu:491-526`: **Only** CTA `(0,0)` calls `mhc_ld_acquire_sys_u32(fp)` on both HCA 0 (`t==0`) and HCA 1 (`t==1`), then publishes `mhc_st_release_gpu_u32(a.roce_state + 3, roce_seq)`.
- `mhc_cuda.cu:527-542`: The other **159 CTAs** (39 when `ALL4=true` under `use_proj_defer`, `block_moe.zig:67,83`) spin on `mhc_ld_acquire_gpu_u32(a.roce_state + 3)` and then execute **only**:
  `(void)mhc_ld_acquire_sys_u32(a.roce_flags + (roce_slot * 2u) * 32u);` (`mhc_cuda.cu:540`).
  **They never acquire HCA 1's flag (`roce_slot * 2u + 1u`).**
- `mhc_cuda.cu:562`: All CTAs then read `roce_recv` with `mhc_ld_relaxed_sys_v4` (relaxed, not acquire). Because `st.release.gpu -> ld.acquire.gpu` orders only at **GPU scope** (not **system scope**), non-`(0,0)` CTAs reading the second half of `roce_recv` written by HCA 1's DMA have **no system-scope happens-before edge** against HCA 1's flag write. Stock `tp_roce` (`mailbox_ce.cuh:435-460`) avoided this completely because **every** CTA acquires all `wait_hca` flags before reading `recv_slots`. Longer `thinking=True` runs execute far more `R >= 2` dual-HCA `POST` boundaries and eventually hit a reordered/stale `uint4` read (~char 156).

**Secondary `0129` hazard (`roce_state + 3` overloading & scope mismatch):** `roce_state + 3` is overloaded across three roles: `x3ld_epi.cu:400-401` (`atom_add_acq_rel_sys_u32` producer doorbell counter), `mhc_cuda.cu:525,530` (consumer GPU broadcast word), and `mhc_cuda.cu:677` / `mhc_tail.cuh:120` (reset to `0u` via `st_release_gpu`, **not** `sys`), plus `tp_roce` (`mailbox_ce.cuh:402-405`). Any single-CTA mismatch or `direct_roce` row edge case leaves `roce_state + 3` poisoned.

### Disagreement 2 — `0129` v2 Puzzle 2 (Slower `calib` vs Faster Live `multi.4`/`multi.6`) is partly baseline mismatch + depth-controller confounding, not just "weird `calib`"
First, reading the actual JSON files shows the `0128` baseline cited in the brief (`R=24/32/48/64 = 81.07/100.28/141.61/184.42`) does **not** match `docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json` (`82.706 / 100.697 / 143.827 / 183.225`). Exact diff `calib-0128-final -> calib-0129-v2`:
- `verify`: `R=1: +0.178`, `R=2: +0.105`, `R=3: +0.518`, `R=4: +0.407`, `R=8: +1.046`, `R=12: +1.245`, `R=16: +1.556`, `R=24: +0.609`, `R=32: +1.928`, `R=48: +0.722`, `R=64: +1.128 ms` (note non-monotonic `R=24..64`, where `direct_moe` is **off** per `block.zig:805`, leaving only `zeroBounceAttn` + run-to-run variance).
- **`draft`: `3.297 -> 3.196 ms` (`-0.101 ms`)**; **`slot`: `6.228 -> 5.387 ms` (`-0.841 ms`, `-13.5%`)**.

Two mechanisms explain the live jump despite worse `verify`:
1. **`0129` writes scalar 16-bit stores directly to 4 KiB-paged pinned host memory** (`exl3_experts.cu:296`, `x3ld_epi.cu:395`, `roce_verbs.zig:54` `MADV.NOHUGEPAGE`), hurting isolated `calib` latency (`calib_gpu.zig:115-142`, synthetic 220-token prompt), while live `multi.4`/`multi.6` gains from eliminating 40 `tp_roce` kernel launches, saving `-0.841 ms` per `slot` and `-0.101 ms` per `draft`, and overlapping earlier per-layer doorbells with `prefetchXDecode`.
2. **Confounder:** `0129` bumped `calibConfigId()` to `dsv41-calib-v19-p0129` (`serve_engine.zig:240`), forcing a fresh table whose `+1.0..+1.6 ms` higher `verify[8..16]` curve can silently make the depth controller pull back from marginally unprofitable wide drafts! You cannot credit the entire `+3.95 tok/s` win to `direct_moe` until `0129` is measured with a frozen `0128` calib table.

### Disagreement 3 — Treating All GB10 Unified-Memory Allocations as Bandwidth-Equivalent
`vllm-memory-layout/docs/spark-bandwidth-2026-10-06.md:1-40` measured a **35% GB10 read-bandwidth cliff**: ordinary `cudaMalloc` reached **234–241 GB/s**, whereas equal 64 MiB sets inside any single 16 GiB physical-address interval dropped to **155–156 GB/s**. Current repo consensus never audits whether `NOHUGEPAGE` pinned `roce_send`, `engram` caches, or hot weight buffers land poorly interleaved.

---

## 3. Two Architecture-Specific Wildcard Mechanisms

1. **Coalesced 128-bit `st.relaxed.sys.v4.u32` Epilogue + GB10 Physical-Interval Audit (`x3ld_epi.cu:395`, `roce_verbs.zig:54`, `vllm-memory-layout`):**
   Right now `x3ld_epi.cu:395` calls scalar `store_out` (`*o = __float2bfloat16_rn(v)`, `exl3_experts.cu:296`) straight across C2C/PCIe into `MADV.NOHUGEPAGE` 4 KiB-paged `roce_send` (`roce_verbs.zig:54`). Staging each CTA's 128 bf16 columns (256 B) in SMEM, packing 8 bf16 into `uint4`, and issuing **one 128-bit `st.relaxed.sys.global.v4.u32` per thread** (`t < 16`) cuts pinned-host write transactions by **8×** and lets the doorbell release immediately afterward. Pair with a 1-shot physical-address interval dispersion check (per `vllm-memory-layout/docs/spark-bandwidth-2026-10-06.md`) on `roce_send` and hot MoE buffers to verify we aren't stuck on the 155 GB/s GB10 cliff.

2. **Two-Tier Trimmed-Vocabulary DSpark Head (`draft-hints` `0420` + `0720` + `mindreader` R4):**
   `dspark_emit.zig:455` executes a full `D=5120 -> V/2` dense `head` GEMV in `f32` on **every** draft pass solely to propose tokens that target verification independently checks. Per `glm53-tensorfold-spark-draft-hints/docs/DRAFT-VOCAB.md:10-20`, a 16K–32K hot-token slice covers `78.8–87.1%` (public) up to `90.4–95.6%` (in-domain coding/agent) of replies. Cutting DSpark's `head` weight read by **4×–8×** via a hot-32K row slice (falling back to full `V/2` only when `frontier p1 < tau`) is **100% lossless** and directly compresses the `3.196 ms` draft bottleneck on GB10's 273 GB/s LPDDR5X link.

---

## 4. Top 2 Cheapest Decisive Falsification Tests

1. **`0129` Dual-HCA Acquire Fix + Frozen-Calib Isolation (~15–20 min GPU, zero redesign):**
   - **(a) Puzzle 1 gate:** Patch only `mhc_cuda.cu:540` to acquire all active HCA flags (`for (uint32_t h = 0; h < wait_hca; ++h) (void)mhc_ld_acquire_sys_u32(a.roce_flags + (roce_slot * 2u + h) * 32u);`), matching `tp_roce` (`mailbox_ce.cuh:435-460`). Run `thinking=True, T=0.0, max_tokens=256` × 10 reps. **Go:** 10/10 exact SHA (`4d5c80cf`). **No-Go:** split `roce_state + 3` into a dedicated `roce_state + 4` doorbell counter (`x3ld_epi`) vs consumer broadcast word (`mhc_cuda`) and toggle `TF_DSV41_MOE_DIRECT_RDMA=0` to isolate `zeroBounceAttn` vs `direct_moe`.   - **(b) Puzzle 2 gate:** On live `0129` v2, run `multi.4`/`multi.6` with `0129`'s `v19` calib JSON vs forcing `0128`'s `verify[0..63]` curve. **Go:** delta stays `>= +3.0 tok/s` with frozen `0128` calib (proving genuine kernel/overlap win). **No-Go:** delta collapses to `<= +1.0 tok/s` (proving depth-controller retuning explains the gain, obtainable on `0128` directly).

2. **CPU-Only Trace Replay for `MARKOV_CACHE` + `DRAFT_VOCAB` + `FRONTIER_CONF` (0 GPU, <10 min):**
   Replay a captured 1214 round/token trace on CPU to measure (a) Markov bias cache miss rate at `2048`/`4096` rows, (b) top-32K hot-token coverage of `dspark.head` (`dspark_emit.zig:455`), and (c) share of verify rounds with frontier `p1 < 0.5`. **Go thresholds:** Markov miss `>= 35%` -> port FP8 `0281`/`0282`; 32K coverage `>= 88%` -> build hot-slice DSpark `head`; `p1 < 0.5` share `>= 8%` -> port `0720` `FRONTIER_CONF`. Any metric below threshold falsifies that lane before writing CUDA.

---

**Files inspected:** `scripts/config.sh`, `zig/patches-upstream/0129-dsv41-0129-moe-direct-rdma-x3ld-mhc-zero-bounce-kgather.patch`, `docs/research/2026-12-20_opt0128_swarm_tuning_and_validation.md`, `docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json`, `docs/research/profiles/calib-0129-v2-a0c8c0f39b58af10.json`, `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/{mhc_cuda.cu,mhc_tail.cuh}`, `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/{x3ld_epi.cu,exl3_experts.cu}`, `/tmp/tf1214-src/zig/src/fabric/tp/{mailbox_ce.cuh,mailbox_common.cuh,roce.zig,roce_verbs.zig,roce_guard.zig}`, `/tmp/tf1214-src/zig/src/families/deepseek_v41/{block.zig,block_moe.zig,block_wide.zig,dspark_emit.zig,kernels_replay_ops.zig,rowtab.zig,calib_gpu.zig,forward_sample.zig,engram_gate.zig,engram_host.zig}`, plus sibling repos `transfer-review-1214/{unbuilt-patches.tsv,facts-1214.md}`, `inkling-to-deepseek-transfer-review.md`, `DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/{best-runtime.md,continue.md,runs/k280/main/REPORT.md,docs/gb10-hardware-performance-guide.md}`, `GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/{continue.md,patches/0090*,patches/0100*}`, `glm53-tensorfold-spark-draft-hints/{README.md,docs/{BATCH-IDLE,DEEP-VERIFY,PARADIGMS,DECODE-KERNELS-2,DRAFT-VOCAB,DRAFTER-SEARCH}.md,patches/{0720,0770}*}`, `Inkling-2-Small-DGX-Sparks/continue.md`, `mindreader/{RESEARCH,FURTHER_RESEARCH,PIPELINE_RESEARCH}.md`, `k2-horizon-stuff/PROJECT_PLAN.md`, and `vllm-memory-layout/{README.md,docs/spark-bandwidth-2026-10-06.md}`.  
**Confidence:** `0.90` (dual-HCA `mhc_cuda.cu:540` PTX acquire gap, scalar `store_out` to `MADV_NOHUGEPAGE` `roce_send`, `calib` JSON diffs, and absence of `MARKOV_CACHE`/`DRAFT_PREFETCH`/`FRONTIER_CONF`/`DRAFT_VOCAB` in 1214 are all directly verified; exact share of `thinking=True` divergence and `multi.4`/`multi.6` win attributable to each mechanism awaits Test 1).  
**One next step for parent:** Run Test 1(a) (the 2-line `wait_hca` flag-acquire fix at `mhc_cuda.cu:540`) plus Test 1(b) (frozen-`0128`-calib `multi.4`/`multi.6` check) before promoting `0129` or starting new kernel work.