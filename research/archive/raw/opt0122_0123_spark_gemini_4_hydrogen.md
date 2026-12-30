> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-4-hydrogen | Swarm: opt0122_0123_spark | Date: 2026-12-20 -->

### 1. Net-New & Expanded Ideas / Operational Modes

1. **Fix `dense3` PDL Trigger Placement (Zero-Cost Correctness + Overlap Mode)**
   - **Evidence:** `zig/src/families/deepseek_v41/block.zig:460-465` flipped `TF_DSV41_DENSE_PDL` from `false` to `true`, launching both `x3seg_v3.rot_in` (`block.zig:534-535`) and `dense3_v1.linear` (`block.zig:560-572`) with `cudaLaunchAttributeProgrammaticStreamSerialization` (`zig/kernels/cuda/exl3_block/dense3.cu:484-487`). However, `lanes_linear_kernel` calls `pdl_trigger()` at `dense3.cu:283` **before** its SMEM reduction, `fwht128`, `store_or_rot`, and `SK > 1` split-K reduction (`dense3.cu:312-405`).
   - **Operational impact:** On `wo_a -> wo_b` (`block_attn.zig:404-408`) and on SWA-only layers (`!indexer`, where `swaStore` forks to the side stream at `block_attn.zig:258-262`) `xGroup -> qGroup` (`block_attn.zig:236, 312`), the downstream `pdl=true` kernel (`wo_b` or `seg_rot_in_kernel` at `x3seg.cu:343-355`, which has *zero* weight prefetch before `load4_act`) reads `L.wo_b.xh` / `L.qa` while `dense3` is still in its epilogue.
   - **Action:** Move `pdl_trigger()` in `dense3.cu` (and `x3seg.cu:466`) to *after* the epilogue stores `y` (or launch `seg_rot_in_kernel` without `pdl` when preceded by `dense3`), and re-enable `DENSE_PDL=1` only after fixing the trigger point.

2. **Binary-Digest-Keyed & Default-Aware Calibration Cache (`calibConfigId` v14)**
   - **Evidence:** `serve_engine.zig:238-335` hashes `"dsv41-calib-v13-p0070\x00"` plus raw `env.Process.get` strings into `want.id`, which `calib_env.zig:161-170` maps to `calib-zig-38b747bc5bd654fd.json`. When binary kernels change or defaults flip in code (`DENSE_PDL`, `ATTN_SPLIT_SWA_ROWS`, `X3LD_EPI_PD`) while `.env` leaves them unset, `Process.get` returns `null` and the old table is silently reused (`docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:130-132`). Moreover, `0122` shifted `top_k=20` into device-side `fullAlg = 2` (`dspark_slots_device.zig:36-45`) and overlapped `preIngest` (`dspark_slots_device.zig:112-128`), altering pass/verify ratios.
   - **Action:** Mix the ELF build-ID / fatbin SHA-256 and *resolved* boolean/numeric defaults into `calibConfigId`, and add a `CALIB_REFRESH=1` flag in `relaunch.py` / `start.sh` so swapped binaries force one-time re-measurement.

3. **Decode-vs-Prefill Adaptive `X3LD_EPI` & Split-K Policy (`C=1..2` vs `C>=4`)**
   - **Evidence:** `block_moe.zig:297-305` forces `gu_pd = 2` on `tf_dsv41_x3ld_epi_v1.gateup` for all decode row counts (`1..64`), while `dsv41_x3ld_epi_gu_2_2_10` and `gu_2_2_12` (`__launch_bounds__(128, 3)`, 168 reg/thread ceiling on `sm_121`) already sat at 163–168 registers pre-`0123` (`nvcc_133_records.zig:112-113`, `deepseek_a_132.zig:320-321`). Adding `fwht128_pair` + `PD=2` `ring`/`a_ring` arrays (`x3ld_epi.cu:47-65`, `x3ld.cu:54, 70`) pushes `C=4` (`P=36` rows, multi-`mtile` occupancy-sensitive) onto the register/spill cliff.
   - **Action:** Key `gu_pd` (and `denseGb10Enabled` `sk` cap at `block.zig:508-515`) on `n`: keep `gu_pd=2` for latency-bound `n <= 8` (`C=1..2` draft/step) and drop to `gu_pd=1` for `n > 8` (`C=4` verify/multi-stream).

4. **Mixed-Workload (`0119`) Telemetry & `prepare.sh` Overlay Packaging**
   - **Evidence:** `0119` 71K joiner improved **-23.7%** (`35.5s -> 27.1s`, chunk gap `p50` `12 ms -> 4 ms`) while standalone 64K prefill was flat (`2971 -> 2965 tok/s`) (`findings.md:93, 112`). Under `PREFILL_DECODE_ROWS=512` (`scripts/config.sh:132, 436`), a 71K prompt yields ~140 times to decode rounds; `ce198b5cb` (`roce.zig:399`, `roce_verbs.zig:606`, `mailbox_common.cuh:377`), `5ee90e52b` (`topk_cuda.cu:196-202` O(1) `sel`, `mhc_tail.cuh:93` bounded tail spin, `attn_split.cuh:638` `.gpu` atomics), and `0122` (`preIngest`) cut transition overhead and `ROCE_CPU=15` contention.
   - **Action:** Promote `tools/prefill_yield_check.py` + `extra_checks.py` into the primary CI gate alongside `tools/bench.py`, and rebuild `tensorfold-dsv41` as a proper recipe patch `0122+` (`image_hash()` in `scripts/config.sh:81-87`) with `tf-dsv41 aot-needs` verification (`aot_needs.zig:1`) and `memguard.sh` lifecycle supervision (`start.sh:351`).

---

### 2. Where I Disagree With Current Repo Consensus

1. **Consensus (`findings.md:134` & commit `5ee90e52b`):** *"Same-salt greedy divergence at char 255/329 is likely cross-run KV/prefill noise or `bench.py` rep salt; `0123`/`5ee90e52b` are bit-exact."*
   - **Disagreement:** Look at `tools/bench.py:199`: `rep 0` (`salt-0`) and `rep 1` (`salt-1`) are distinct prompts, which is why `int0121` `rep 0` and `rep 1` differed from *each other* (`1f02aa4d9e89` vs `020ebaacd81c`, `findings.md:103`). However, **Stock `int0121` `rep 0` vs Opt `rep 0`** ran the *exact same prompt* (`f0ead5d2-0`) at `T=0` greedy and diverged at char 329 (`"outlive their authors"` vs `"outrun the authorities"`), while `rep 1` (`f0ead5d2-1`) diverged at char 255 (`findings.md:105-107`). While `decode_tile_smem` (`experts_grouped.cuh:121-160`), `pair_frags` for even `K2` (`dense3.cu:43-156`), and `topk_cuda.cu:196-202` are bit-exact, **`DENSE_PDL=1` + `dense3.cu:283`'s premature `pdl_trigger()` creates an actual RAW race on `L.qa` and `L.wo_b.xh`**, providing a direct non-bit-exact mechanism on greedy `C=1` decode. (Additionally, `sampling.cu:2993-3005` in `0122` changed `dsv41_ds_nuc64_chunk` from FP64 `exp()` to FP32 `expf()` with `arg >= -88.0f`, which is *not* bit-exact for sampled `top_p`/`top_k` requests.)

2. **Consensus (`findings.md:135-138`):** *"Need to verify whether `0123` increased shared memory in `x3gm3.cu`/`x3gm_fp8.cu` causing the 7 refused `dsv41_x3gm::gm_kernel` specializations (`>101376 B`)."*
   - **Disagreement:** The 7 refused kernels (`_ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3..10ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE`) are **100% pre-existing** `GM_GU3` instantiations from `x3gm.cu:314, 330, 341-449`, unrelated to `0123` or `x3gm3.cu`. By `x3gm.cu:57-66` (`exl3_block_x3gm.zig:29-39`), `MATS=2, XM=2, MTL=1, NG=16, KS=4, NSA=3` yields `A_BYTES = 32,768`, `W_BYTES = 1024*K2`, and `RING = 98,304 + 3,072*K2` = **107,520..129,024 B** for `K2 ∈ {3,4,5,6,7,8,10}` (+ `528 B` static), which has always exceeded `sm_121`'s `101,376 B` opt-in cap (`exl3_block_x3gm.zig:18`). Furthermore, with `GM_V2=1` / `GM_V3=1` (`scripts/config.sh:177-178`, `kernels_replay_experts.zig:359-364`), `gm_kernel` is never dispatched—`gm2_kernel` / `gm3_kernel` are used instead.

3. **Consensus (`findings.md:129`):** *"Combined `0123` + `5ee90e52b` + `ce198b5cb` yielded ~0% net speedup on C=1 greedy."*
   - **Disagreement:** `ce198b5cb`'s unconditional `__nanosleep(64)` inside `wait_flag`/`wait_flag_shared` (`mailbox_common.cuh:386, 421`) and `5ee90e52b`'s `ATTN_SPLIT_SWA_ROWS=6` (`block_index.zig:64`) are actively *negative* for short-window TP=2 decode (`C=1..4`). With `TP=2` dual-rail CX7 RoCE, hundreds of `wait_flag` syncs per round (`block.zig:768, 778`; `block_attn.zig:113`; `block_moe.zig:370`) miss on `v0` and incur hardware nanosleep scheduler quanta, while `P=4` clusters on 128-token SWA layers (`config.zig:66, 74`; `attn_split.cuh:820-850, 898-906`) add DSMEM `st_peer` + `cl_arrive`/`cl_wait` overhead for `n=3..6` rows—masking genuine wins from `x3ld` `decode_tile_smem`/`DBUF` and `topk_cuda` `O(1) sel`.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **DSPark-Draft-Aware `l2_cache_hint` & `discard.global.L2` Exclusion Across `x3ld_epi` / `attn_split`**
   - **Hardware/Code Primitive:** `x3ld_epi.cu:139-142, 345-349`, `dense3.cu:397-400`, and `attn_split.cuh:315-320` aggressively issue `discard.global.L2 [%0], 128;` (`sm_80+`) on scratch buffers (`Z`, `a.y`, `a.po`), while `x3ld.cu:25-32` uses `L2::evict_first` on expert trellises and `L2::evict_last` on `X`. On GB10 `sm_121` (unified 128 GB LPDDR5x with shared L2 across CPU+GPU and modest HBM-equivalent bandwidth), **consecutive DSpark target-verify (`P <= 30`) + up to 5 draft passes (`dspark_slots.zig`) reuse hot routed/shared experts and `w.taps`**.
   - **Wildcard Mechanism:** Because `roce_device.cuh` + `ce198b5cb` share the unified memory bus with `ROCE_CPU=15`, `discard.global.L2` on `Z`/`a.y` is helpful, *except* `x3ld.cu:25` tags **all** expert trellises `evict_first`—including the 3–6 high-frequency experts hit on every draft step `j=0..4` of a DSpark pass (`dspark_emit.zig`). Replacing `evict_first` with normal/streaming hint (`ld.global.nc.u32`) selectively on `dspark` MTP layers (`layers 40..42`, `config.zig:74`) or hot `uids[0..2]` keeps the small 128-expert MTP tables (`config.zig:101`) warm in GB10 L2 across the 5-step draft chain.

2. **Two-Phase `pdl_trigger()` Split for `dense3` (`SK == 1` vs `SK > 1`) + Asymmetric RoCE `wait_flag` Backoff**
   - **Hardware/Code Primitive:** On `sm_121` (`>= sm_90` PDL), `dense3` with `SK == 1` (`block.zig:507-516`) finishes `store_or_rot` in ~15 instructions after `pdl_trigger()`, whereas `SK > 1` (`dense_gb10`, `sk=2..4`) requires an inter-CTA `atom.release.gpu` + `fence.acq_rel.gpu` + `__ldcg` loop (`dense3.cu:376-405`). Meanwhile, `mailbox_common.cuh:377-392` jumps straight from 1st-check miss to `__nanosleep(64)` on every poll.
   - **Wildcard Mechanism:**
     - Emit `pdl_trigger()` in `dense3.cu` *after* `store_or_rot` (and inside `if (SK > 1)` only after the last CTA's `store_or_rot` + `counters = 0`), eliminating the RAW race while retaining overlap of the next kernel's prologue/weight-load with CTA teardown.
     - In `wait_flag` / `wait_flag_shared` (`mailbox_common.cuh:384-391`), perform **16–32 tight `ld_acquire_sys` spins** (covering the ~1–2 µs dual-rail CX7 inline-flag RTT for 16 B–4 KiB TP=2 collectives) before entering `__nanosleep(64)`, capturing zero-wakeup latency on fast exchanges while still yielding scheduler slots on long stalls.

---

### 4. Top 2 Cheapest Decisive Falsification Tests

1. **Zero-Rebuild Env-Var Ablation Matrix on Live `--opt` Container (`tools/bench.py --salt f0ead5d2 --suite decode,multi`)**
   - Toggle one variable per 60-second run against `opt0123` baseline (`30.76 ms/r` C1 greedy, `148.63 tok/s` C4 greedy, `sha=d3496a739069`/`e736c7456c63`):
     - **Run A (`TF_DSV41_DENSE_PDL=0`):** Tests the `dense3.cu:283` PDL RAW race hypothesis.
       - **Go/No-Go Gate:** **Pass/Confirmed** if `rep 0` / `rep 1` SHAs revert to stock `int0121` (`1f02aa4d9e89`, `020ebaacd81c`) and `accepted/drafted` recovers from `0.54` to `>= 0.58`; if SHAs stay `d3496a739069`, rule out `DENSE_PDL` as the divergence source and inspect `x3ld_epi`/`x3ld` SASS.
     - **Run B (`TF_DSV41_ATTN_SPLIT_SWA_ROWS=2`):** Tests `5ee90e52b`'s SWA cluster-4 overhead at `C=4`.
       - **Go/No-Go Gate:** Keep `=2` if `multi.4.aggregate_tok_s` / `C4 greedy` improves by **`>= +2.0%`** (`>= 151.6 tok/s` on `bench_ds41.py` / `>= 126.1 tok/s` on `bench.py`).
     - **Run C (`TF_DSV41_X3LD_EPI_PD=1`):** Tests `0123` `gu_pd=2` register pressure (`168` reg cliff).
       - **Go/No-Go Gate:** Keep `=1` for `C=4` (or gate `gu_pd=2` to `n <= 8`) if `C=4` greedy improves by **`>= +2.0%`** without regressing `C=1` `ms/round` by `> 0.3 ms/r`.

2. **CPU-First / Single-Binary Host Verification + `wait_flag` / `ds_nuc64` Micro-Falsification**
   - **Step 2a (CPU-only, zero GPU needed):** On `build-host` (`x86_64`), run `zig build test-dsv41-bounds-host test-dsv41-cuda-host` and `tf-dsv41 aot-needs` against `/tmp/tf1214-src` (`launch_bounds_test.zig`, `aot_needs.zig`), plus inspect `cuobjdump -res-usage` / PTX register & local-spill counts for `dsv41_x3ld_epi_gu_{1,2}_2_{10,12}` vs `contract/nvcc_133_records.zig:112-113`.
     - **Go/No-Go Gate:** **No-Go for production image** if any host test fails, any new Triton variant is missing from AOT cubins, or `lmem > 0` (register spill) appears in `x3ld_epi_gu_2_*`.
   - **Step 2b (Minimal fatbin swap of `tp_mailbox.fatbin` only):** Rebuild *only* `tp_mailbox.fatbin` with `__nanosleep(64)` removed (or gated after 32 polls) in `mailbox_common.cuh:386, 421`, bind-mount over `/opt/tensorfold/share/tp_mailbox.fatbin` (`scripts/config.sh:510`), and re-run `C=1` & `C=4` greedy.
     - **Go/No-Go Gate:** Revert `__nanosleep(64)` on poll 0 if `C=1` `ms/round` drops by **`>= 0.5 ms/r`** (`<= 30.25 ms/r`) or `C=4` greedy gains **`>= +2.5%`**.

---

### Verification Summary
- **Files Inspected:** `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `docs/research/opt0122_0123_combined.diff`, `.env`, `scripts/config.sh`, `start.sh`, `tools/bench.py`, `tools/prefill_yield_check.py`, and `/tmp/tf1214-src` (`zig/kernels/cuda/exl3_block/{dense3.cu,x3seg.cu,x3ld.cu,x3ld_epi.cu,x3gm.cu,x3gm3.cu,x3gm_fp8.cu,experts_grouped.cuh,lin2.cu}`, `zig/kernels/cuda/exl3_decode.cuh`, `zig/kernels/cuda/common/qmm_frag.cuh`, `zig/kernels/cuda/deepseek_v41/{attn_split.cuh,sampling.cu,topk_cuda.cu}`, `zig/src/fabric/tp/{mailbox_common.cuh,roce_device.cuh,roce_verbs.zig}`, `zig/src/cuda/{exl3_block_exl3.zig,exl3_block_x3gm.zig}`, `zig/src/core/contract/{nvcc_133_records.zig,measurements/deepseek_a_132.zig}`, `zig/src/families/deepseek_v41/{block.zig,block_attn.zig,block_index.zig,block_moe.zig,block_prefill_moe.zig,branches.zig,calib_lanes.zig,config.zig,dspark_dev.zig,dspark_emit.zig,dspark_slots_device.zig,dspark_slots_ingest.zig,forward.zig,forward_sample.zig,gm2pf.zig,kernels_ops.zig,kernels_replay_experts.zig,kernels_replay_ops.zig,launch_bounds_test.zig,aot_needs.zig,round_graph.zig,sampling_gpu.zig,serve_engine.zig,draft/calib_env.zig,draft/dspark.zig}`).
- **Confidence:** **0.94** (all kernel mechanisms, SMEM math, PDL launch attributes, and cache-key logic verified directly from source; runtime magnitudes require executing the 2 ablation tests above).
- **Recommended Next Step for Parent:** Run **Test 1 (Runs A/B/C via env-var toggles)** immediately against the live `--opt` server with `--salt f0ead5d2` to isolate whether `DENSE_PDL=1` caused the greedy SHA divergence and which of `DENSE_PDL` / `ATTN_SPLIT_SWA_ROWS=6` / `gu_pd=2` / `wait_flag` `__nanosleep(64)` is suppressing `C=1` and `C=4` greedy throughput.