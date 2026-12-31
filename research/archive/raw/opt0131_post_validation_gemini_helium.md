> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: google.gemini-helium | Swarm: opt0131_post_validation | Date: 2026-12-21 -->

### 1. Net-New / Remaining High-Leverage Improvements

1. **GPU-side grammar bitmask kernel — eliminate `grammar_gpu.zig` D2H → sync → CPU → H2D round-trip**
   - `ph_0130.json` reports `grammar = 38.948 ms/call` (`169` calls, `6,582 ms` total). That timer does **not** measure xgrammar CPU FSM time — it wraps `Masks.apply` in `/tmp/tf1214-src/zig/src/families/deepseek_v41/grammar_gpu.zig:209-232`.
   - On every grammar-constrained pick, `apply()` issues `cuMemcpyDtoHAsync_v2` on the full FP32 `w.logits` row (`grammar_gpu.zig:222-225`), executes a full `r.stream.synchronize()` (`grammar_gpu.zig:226`), runs scalar CPU `maskRow()` (`grammar_gpu.zig:227-230`), and re-uploads the entire FP32 row H2D (`grammar_gpu.zig:231`).
   - *Important nuance:* because `r.stream.synchronize()` drains the queued forward window inside the `tg` span (`grammar_gpu.zig:215-226`), most of the `38.95 ms` is exposed GPU window latency, not pure CPU masking. Still, it destroys host/GPU pipelining and moves ~`260 KiB/row` twice instead of uploading only the tiny packed `u32` bitmask (~`8 KiB/rank/row`) and masking in-place on GPU in ~`1–3 µs`.

2. **Fix `0129` v3 direct-RDMA hot path to recover `R=1..16` (`+0.20..+1.14 ms` vs `0128`)**
   - **Wrong atomic scope on GPU-local state:** `mailbox.zig:91` allocates `state` as GPU device memory (`cuda.DeviceBuffer.alloc(d, 32)`). Yet `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3ld_epi.cu:452-454` executes `fence_acq_rel_sys()` **and** `atom_add_acq_rel_sys_u32(a.roce_state + 3, done_rows)` on every CTA that combines ≥1 row (`40` CTAs × `40` layers = `1,600` sys-scope atomics/verify!). Keep `fence_acq_rel_sys()` to publish `st_relaxed_sys_v4(dst_out)` (`x3ld_epi.cu:423`) before the last CTA rings `roce_ctrl[0]`, and downgrade `roce_state + 3` to `atom.acq_rel.gpu`.
   - **Per-row barrier + half-warp C2C stores:** `x3ld_epi.cu:415-434` places `__syncthreads()` inside `for (int i = 0; i < nr; ++i)` (twice per row when L2 discard is compiled) and uses only `threadIdx.x < 16` (`x3ld_epi.cu:420`) to issue `st_relaxed_sys_v4` into host-mapped `roce_send`. That scales poorly with `nr`, matching why `R=16` regressed most (`59.350 -> 60.491 ms`, `+1.141 ms`).
   - **Un-unrolled `roce_recv` reads + redundant C2C flag acquires:** `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/mhc_cuda.cu:582` performs a single un-pipelined `mhc_ld_relaxed_sys_v4` per loop iteration (unlike `mailbox_ce.cuh`'s 4× unrolled path). Worse, `mhc_cuda.cu:556-560` makes **every follower CTA** execute `ld.acquire.sys` on every active HCA flag. When `ALL4=false` (`scripts/config.sh:616-617` sets `TF_DSV41_MHC_PROJ_DEFER=14`, `MIN_ROWS=6`; `/tmp/tf1214-src/zig/src/families/deepseek_v41/kernels_shapes.zig:196-203` makes `ALL4=true` only for `POST=true, MIX=false`), **all backbone `R <= 5` and all DSpark layers** launch `NB * 4 = 160` CTAs → up to **320 C2C sys-acquire reads + 4× redundant reads of `roce_recv` per layer**.

3. **Resize `ENGRAM_CACHE` into the newly freed unified RAM + pool `O_DIRECT` DMA buffers**
   - Exact slot size from `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_rows.zig:8` and `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_io.zig:531-544`: `264 B` (`recs`) + `8 B` (`ids`) + `4 B` (`prev`) + `4 B` (`next`) = `280 B/slot`, plus `RecordMap` (`16 B/slot`, power-of-2 at `<=70%` load → `2^20` slots = `16 MiB` at `cap=524288`).
   - At `ENGRAM_CACHE=524288` (`scripts/config.sh:143`), **both Engram layers combined occupy only `~325 MiB` per Spark!** Meanwhile `ph_0130.json` shows `hits=622,100`, `waited=2,804,616`, `misses=1,700,946` (`26.8%` hit-vs-miss, `12.1%` of all lookups), `bytes=4.53 GB` (`~771 B/read` = **2.9× read amplification** vs `264 B`), and `engram.wait=2.501 ms/call` (`12.84 s` total).
   - With `6.9–7.5 GiB` R0 / `6.1–6.2 GiB` R1 free, `ENGRAM_CACHE=1468006` (`2.8×`, stays under the `2^21` `RecordMap` cliff) costs only **`~+555 MiB`**; `2097152` (`4×`) costs **`~+923 MiB`** (still half of `metal/boot.zig:269`'s `4194304` default).
   - Also replace per-miss `gpa.alignedAlloc`/`free` of `O_DIRECT` buffers (`engram_io.zig:597-604`, `engram_rows_linux.zig:242-244`) and per-call `miss` `ArrayList` (`engram_rows_linux.zig:261-262`) with a small reusable ring/slab.

4. **Move Engram `e4m3 + UE8M0 → bf16` dequant off Grace CPU into `engramGate`**
   - `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_rows_linux.zig:300-304` binary-searches `u` **for every token (including duplicates)** and dequantizes through a `65536 × u16` (`128 KiB`) LUT that thrashes Grace L1D before staging `2×` wider `bf16` over C2C. Staging raw `264 B` records halves C2C write traffic and lets the `engramGate` CUDA kernel dequantize in registers.

5. **Fix `0131` `JsonCopy` limits & add `tryCursor` (`json_copy.zig:7,16`, `lookup.zig:435-445`)**
   - `/tmp/tf1214-src/zig/src/core/lanes/json_copy.zig:7` hard-caps `max_prompt_tokens = 16384`, silently disabling JSON-escaped copy drafting on >16K agentic contexts (unlike `0130v2`'s `max_index_tail = 65536`).
   - `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/lookup.zig:435` suppresses `JsonCopy` whenever plain `proposeRanked` returns ≥1 token (`r.out.items.len == 0`), even a weak short match inside an escaped string.
   - `JsonCopy` lacks `0130v2`'s O(1) `SuffixIndex.tryCursor` lock-on (`lookup.zig:263` in patch `0130`).

---

### 2. Where I Disagree With Current Repo Consensus / Decisions

1. **The `draft 3.196 → 3.320 ms` "bounce" is NOT a `0130v2` regression — it is a pre-existing bimodal regime on `draft_narrow[0]` (`W=3, k=1`).**
   Primary-file comparison across all 8 calibration JSONs in `docs/research/profiles/`:
   | Profile | `draft` (`dn[0]`) | `dn[1..3]` | `dw[0..1]` | `slot` | `R=16` |
   |---|---:|---|---|---:|---:|
   | `0126` | `3.342` | `3.893 / 4.319 / 4.881` | `3.737 / 4.838` | `5.332` | — |
   | `0126-exp2` | `3.214` | `3.878 / 4.314 / 5.194` | `3.614 / 4.645` | `5.572` | — |
   | `0127-lin2cl0` | **`3.194`** | `3.864 / 4.446 / 4.945` | `3.555 / 4.621` | `5.756` | `60.302` |
   | `0128-c823e8` | `3.285` | `3.848 / 4.274 / 4.990` | `3.549 / 4.618` | `6.263` | — |
   | `0128-final` | `3.297` | `3.859 / 4.269 / 4.804` | `3.550 / 4.680` | `6.228` | **`59.350`** |
   | `0129-v2` | **`3.196`** | `3.877 / 4.295 / 4.903` | `3.585 / 4.667` | **`5.387`** | `60.906` |
   | `0130v2` (`l2exp=64`) | `3.309` | `3.896 / 4.277 / 4.847` | `3.595 / 4.662` | `5.842` | `60.286` |
   | `0130v2-l2exp0` | `3.320` | `3.888 / 4.361 / 4.896` | `3.573 / 4.661` | `5.601` | `60.491` |

   `draft` (`dn[0]`) has oscillated `±0.11 ms` between `3.19–3.21` and `3.29–3.34` since `0126`, while `dn[1..3]` and `dw[0..1]` are flat within noise. Attributing `3.196 → 3.320` to `0130v2` is chasing calibration variance.

2. **`0129` v3's `MOE_DIRECT_RDMA=1` was never A/B'd against `=0` after v3, and `R=16` is still `+1.14 ms` slower than `0128-final`.**
   - `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md:37-41` tested `MOE_DIRECT_RDMA=0 vs 1` on **`0129` v2**, not v3. Meanwhile `0130v2-l2exp0` is slower than `0128-final` at **every** sweep point (`R=1: +0.20`, `R=2: +0.31`, `R=4: +0.26`, `R=6: +0.84`, `R=8: +0.50`, `R=16: +1.14 ms`), and both `multi.4` (`133.18` vs `135.22`) and `decode C=1` (`58.63` vs `61.0`) trail `0128`.
   - Separately, in `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/costs.zig:86-91, 104-107`, `verify_multi` rows `13..16` for `S=3,4` are synthetic `+0.150 ms/row` linear extrapolations from `R=12` (visible directly in `calib-0130v2-l2exp0-e4822010bfd1e6c6.json:169-192`), so `v4 - v3` at `R=13..16` just repeats `R=12`'s slope (which hit the `0.5 ms` clamp in `0130v2`: `62.469 - 61.978 = 0.491`). Subtracting a flat `0.35 ms` for greedy also assumes sampling overhead is independent of slot count `S`.

3. **`engram.wait` (`2.501 ms/call`) conflates two distinct waits, masking whether L14 `gated_end` worked.**
   - `/tmp/tf1214-src/zig/src/families/deepseek_v41/forward_engram.zig:98-100` times all of `gh.arm()`, which executes **both** `syncGatedEnd` (waiting for the previous window's GPU L14 event) and `g.wait(prev)` (waiting for NVMe `io_uring`) inside `/tmp/tf1214-src/zig/src/families/deepseek_v41/engram_gate.zig:263-270`. Until `g.stats.prof` (`sync_ns` / `wait_ns` / `push_ns`, `engram_gate.zig:176-179`) is exposed in `ph_0130.json`, we cannot tell whether the `2.501 ms` is NVMe latency or GPU L14 backpressure.

---

### 3. Two Architecture-Specific Wildcard Mechanisms

1. **Coherent Unified-RAM `e4m3 + UE8M0` Engram Tier (Direct GPU Read, Zero `bf16` Staging):**
   With `6.1–7.5 GiB` free unified LPDDR5X on GB10, allocate a `~2–3 GiB` persistent cache slab holding raw `264 B` (`e4m3` + `UE8M0`) records per Spark (`~3.8M–5.7M` records/layer across `L1`+`L14`, ~`7–11×` current cache!). `io_uring` populates misses once; the `engramGate` kernel reads raw `264 B` rows directly over NVLink-C2C via `ld.nc` and dequantizes on-the-fly in registers — deleting the CPU LUT loop, the per-batch `bf16` staging buffer, and `2×` C2C write traffic.

2. **Single-Wave (`NB=40 <= 48 SMs`) Direct-RDMA `ALL4` Boundary for C=1 & DSpark:**
   GB10 has **48 SMs**. `mhc_cuda.cu` `NB=40` with `ALL4=true` launches **40 CTAs = 1 full wave**, leaving 8 SMs free for overlapped `coef_kernel` / `engramGate` / `L2PF` instead of 160 CTAs (4 waves) contending 4× on `roce_flags` and `roce_recv`. Extending `ALL4` (and `MOE_DIRECT_RDMA`'s `roce_wait`) to DSpark and `R <= 5` removes 3/4 of direct-RDMA C2C traffic on the exact paths (`decode C=1` and `draft`) that currently lag `0128`.

---

### 4. Top 2 Cheapest Decisive Falsification Tests

1. **Zero-rebuild env A/B on the live `0131` binary (~5 min, no compile):**
   - Run `TF_DSV41_ENGRAM_CACHE=1468006` and `2097152` (vs `524288`) with Engram gate profiling enabled, **plus** `TF_DSV41_MOE_DIRECT_RDMA=0` vs `1` on the **same `0131` binary** across `calib`, `decode`, `multi.4`, and `multi.6`.
   - **Go/No-Go:**
     - Keep larger `ENGRAM_CACHE` if `engram.wait` drops `≥0.4 ms/call` (or `wait_ns` drops `≥40%`) while post-suite free RAM stays `≥4.5 GiB` on Rank 1 and swap `<200 MiB`.
     - If `MOE_DIRECT_RDMA=0` beats `=1` on `R=16` by `≥0.8 ms` **and** ties/beats `multi.6` (`≥149 tok/s`), default to `0` until `x3ld_epi.cu` + `mhc_cuda.cu` are fixed.

2. **Minimal surgical kernel test (`x3ld_epi.cu:454` + `mhc_cuda.cu:582` + `grammar_gpu.zig`):**
   - Change `atom_add_acq_rel_sys_u32(a.roce_state + 3, ...)` → `atom.acq_rel.gpu` (keeping `fence_acq_rel_sys()`), unroll `mhc_ld_relaxed_sys_v4` 4× in `mhc_cuda.cu:582`, and measure `calib` `R=1..16` + `multi.4`/`multi.6` + `decode`. Separately, replace `grammar_gpu.zig:222-231` with bitmask upload + in-place GPU mask kernel and time a 128-token JSON-schema generation.
   - **Go/No-Go:**
     - Direct-RDMA fix passes if `R=16 <= 59.6 ms`, `R=1 <= 21.85 ms` (closing `≥75%` of the gap to `0128`), and 100% correctness gates pass.     - GPU grammar mask passes if `grammar` phase drops from `38.9 ms/call` to `<1.0 ms/call` with bit-identical schema outputs.

---

### Files Inspected
- `scripts/config.sh`
- `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md`
- `docs/research/profiles/calib-{stock-38b747bc5bd654fd,0126-6d3c95f306f274dc,0126-exp2-a74c9da701dde3c1,0127-lin2cl0-6d3edc63b926c6ce,0128-c823e8e45c8dbb25,0128-final-4e7c31dd733b69b3,0129-v2-a0c8c0f39b58af10,0130v2-238f1d9098ca2005,0130v2-l2exp0-e4822010bfd1e6c6}.json`
- `zig/patches-upstream/{0128,0129,0130,0131}*.patch`
- `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/{mhc_cuda.cu,mhc_tail.cuh}`
- `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3ld_epi.cu`
- `/tmp/tf1214-src/zig/src/fabric/tp/mailbox.zig`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/{batch.zig,block_moe.zig,dspark_emit.zig,engram_gate.zig,engram_gate_fwd.zig,engram_io.zig,engram_rows.zig,engram_rows_linux.zig,forward_engram.zig,grammar_gpu.zig,kernels_ops.zig,kernels_replay_experts.zig,kernels_replay_ops.zig,kernels_shapes.zig,round_graph.zig}`
- `/tmp/tf1214-src/zig/src/families/deepseek_v41/draft/{calib_measure.zig,costs.zig,lookup.zig}`
- `/tmp/tf1214-src/zig/src/core/{grammar_head_subset.zig,lanes/grammar.zig,lanes/grammar_time.zig,lanes/grammar_window.zig,lanes/json_copy.zig}`

**Confidence:** `0.90` (all code defects, memory math, and calibration regressions are verified directly from primary source and JSON profiles; exact `ms` savings from `x3ld_epi.cu` atomic scope, `ENGRAM_CACHE` hit-rate curve, and `grammar_gpu.zig` exposed sync vs CPU cost require the two falsification tests above).

**One next step for the parent:** Run Test #1 (zero-rebuild `ENGRAM_CACHE` sweep + `MOE_DIRECT_RDMA=0 vs 1` on `0131` with gate `sync_ns`/`wait_ns` logging) before authoring any `0132` kernel patch.