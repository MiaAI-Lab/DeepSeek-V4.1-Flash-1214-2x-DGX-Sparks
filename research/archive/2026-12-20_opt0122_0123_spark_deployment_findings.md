> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0122`/`0123` + Kernel/RoCE Polish Deployment Findings & Research Notes

**Date:** 2026-12-20  
**Cluster:** 2× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory each, dual-rail 200 GbE ConnectX-7 RoCEv2)  
- **Rank 0 (Head):** `spark0` (`<spark0-ip>`, CX7 `<ip>` / `<ip>`)  
- **Rank 1 (Worker):** `spark1` (`<spark1-ip>`, CX7 `<ip>` / `<ip>`, also hosts `dsv41-vision` sidecar at `<ip>:18950`)  

**Model & Serving Profile (`.env`):**
- Model: `DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw` (`mul1` EXL3, `DERISKED=1`)
- Base Docker image: `tensorfold-dsv41:dsv41-mul1-tp2-b52fd11c3d23` (TensorFold `83b5b7f1` + recipe patches `0001`–`0121` + `9000`, commit `d6cba93`)
- Key serving knobs: `TP=2`, `PARALLEL=6`, `CONTEXT=1048576`, `POOL_TOKENS=1572864`, `KV_SPLIT=1` (`1060 B/tok`, `1.55 GiB/rank`), `EXPERT_TOPP=0.85`, `PREFILL_PIECES=1`, `PREFILL_SAVE_ROWS=131072`, `SESSIONS=1`, `SESSION_SLOTS=1`, `SESSION_DISK_GIB=80`, `ROCE_CPU=15`, `NCCL_MAX_CTAS=4`, `VISION_ON_WORKER=1`, `VISION_MALLOC_TUNING=1`, `TENSORFOLD_TOOL_GRAMMAR=0`, `STALL_DIAGNOSTICS=1`.

---

## 1. Tested Change Set (5 Commits on Top of `83b5b7f1` + `0001`–`0121` + `9000`)

Source tree: `/tmp/tf1214-src` (local) and `build-host:/tmp/tf1214-build/src`  
Full unified diff archived in this workspace: `docs/research/opt0122_0123_combined.diff` (2,004 lines)

| Commit | Subject | Files Changed |
| --- | --- | --- |
| `261ff8521` | `dsv41: 0122 fix top_k device-draft drop, overlap nucleus ingest, FP32 SFU ds_nuc64 & merge_bf16` | 8 files (`sampling.cu`, `batch.zig`, `batch_graph.zig`, `dspark_slots.zig`, `dspark_slots_device.zig`, `dspark_slots_ingest.zig`, `forward.zig`, `sampling_gpu.zig`) |
| `2d4d64216` | `dsv41: 0123 EXL3 inner-loop PTX hoist, direct-SMEM x3ld/x3ld_epi PD=2, 32-bit dense3 & x3gm3, default DENSE_PDL` | 13 files (`cp_async.cuh`, `dense3.cu`, `exl3_experts.cu`, `experts_grouped.cuh`, `lin2.cu`, `x3gm3.cu`, `x3gm_fp8.cu`, `x3ld.cu`, `x3ld_epi.cu`, `x3seg.cu`, `exl3_decode.cuh`, `block.zig`, `block_moe.zig`) |
| `5ee90e52b` | `dsv41: bit-exact attn/mhc/router/topk/kv_glue kernel polish` | 11 files (`attn_split.cuh`, `engram_fp8.cuh`, `glue.cu`, `kv_glue.cu`, `mhc_cuda.cu`, `mhc_tail.cuh`, `router_glue.cu`, `router_narrow.cuh`, `topk_b.cu`, `topk_cuda.cu`, `block_index.zig`) |
| `ce198b5cb` | `tp/roce: lazy nowNs, sparse abort/reap in proxyLoop, nanosleep in wait_flag` | 3 files (`mailbox_common.cuh`, `roce.zig`, `roce_verbs.zig`) |
| `becbe196f` | `fixup! exl3: non-constexpr unrolled loop vars & load_a overload for lin2` | 4 files (`dense3.cu`, `experts_grouped.cuh`, `x3gm3.cu`, `x3gm_fp8.cu`) |

### Notable Default Behavioral Changes Introduced
- `block.zig`: `TF_DSV41_DENSE_PDL` default flipped `false -> true`.
- `block_index.zig`: `TF_DSV41_ATTN_SPLIT_SWA_ROWS` default raised `2 -> 6`.
- `block_moe.zig`: `x3ld_epi` gateup now uses `gu_pd` (default `2`, previously hardcoded `1`) in addition to `down` `dn_pd`.
- `mailbox_common.cuh`: `wait_flag` / `wait_flag_shared` now do a fast initial `ld_acquire_sys` check before `globaltimer()` and insert `__nanosleep(64)` on every poll iteration.
- `roce.zig` / `roce_verbs.zig`: `proxyLoop` checks abort every 64 idle spins instead of every spin, only reaps post-send when `needsReap()` is true, and `postStripe` lazily reads `sock.nowNs()` only when spinning on retries.
- `0122`: fixes `top_k` sampling dropping out of device-side DSpark draft chains (`sampling.cu`, `dspark_slots_device.zig`), adds `before_sample_sync` hook to overlap DSpark taps ingest with target head/nucleus sync, and switches `ds_nuc64`/`merge_bf16` to FP32 SFU ops.

---

## 2. Deployment & Runtime Artifacts

### Staged Binaries (Verified SHA-256 across `build-host`, `<spark0-ip>`, `<spark1-ip>`)
- `/tmp/tf-opt/tensorfold-dsv41` (`140,765,568 B`, `035fc64fead89415a7c98f27ba077f89fbc22f75c55d476bdca8056bb86905c3`)
- `/tmp/tf-opt/tf-dsv41` (`84,037,224 B`, `5ce2e1d27458b975a56f04e4aa2764d77784e4a2122c69527263ff76f04f05b8`)
- `/tmp/tf-opt/tp_mailbox.fatbin` (`595,712 B`, `b969ac2a87ec3a66763c058b28e331aa483f68a3e43c71ca342b889f5b2a5544`)

### Relaunch Script Fixes (`build-host:/tmp/tf1214-build/relaunch.py`)
1. Fixed Python `<3.12` `SyntaxError` caused by escaped quotes (`\"`) inside f-strings.
2. Added `--init` when `HostConfig.Init` is true and added `"TENSORFOLD_"` to the preserved env-var prefix list so `TENSORFOLD_TOOL_GRAMMAR=0` is kept (matching `orig_r0.json` / `orig_r1.json`).
3. Deployed via `python3 /tmp/tf1214-build/relaunch.py --opt --timeout 360` (bind-mounting the 3 opt artifacts read-only over `/opt/tensorfold/...`). Rollback is `python3 /tmp/tf1214-build/relaunch.py --stock`.

### Startup & Health Telemetry (`--opt`)
- Loaded in **353.3 s** (`status: ok`, `vision: ok`, `warming: false`).
- **Session compatibility preserved:** `info(dsv41): sessions: reconciled 438 saved conversations from NVMe` (zero cold spill; `block.Options` unchanged).
- **Device draft & sampling verification logs:**
  - `draft graphs: 8 passes' device candidates equal the host's on every rank: graphs`
  - `draft chain on the device: 40 check drafts, 0 differ from the host chain (fp32 order)`
  - `slot drafts: 6 slots, DSpark passes of up to 6 slots (15 rows); chain on the device, ingests overlapped, main_proj on`
  - `sampling: first keyed call (one call a segment): top_k candidates, 28 candidates a rank (top_k 20, top_p 0.95, T 1), device choice on`
- **Memory headroom:**
  - Rank 0 (`<spark0-ip>`): `8.6 GiB` available immediately post-boot -> `7.6 GiB` available post-benchmark (predicted worst serving point `6.84 GiB`).
  - Rank 1 (`<spark1-ip>`): `6.7 GiB` available immediately post-boot -> `5.3 GiB` available post-benchmark (predicted worst serving point `4.81 GiB`, with `dsv41-vision` active).

---

## 3. Quantitative Benchmarks

### A. `/tmp/bench_ds41.py` (256 Completion Tokens, Thinking On, Stock vs `--opt`)
Stock was measured on the live 23h-warmed `b52fd11c3d23` server immediately before swap. Opt Run 1 warmed CUDA graphs; Opt Run 2 is warmed-vs-warmed.

| Case | Stock `agg_dec` | Opt Run 1 `agg_dec` | Opt Run 2 `agg_dec` | Run 2 vs Stock | Stock TTFT | Opt Run 2 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1 prose T=1.0 top_k=20` | 56.23 | 63.08 | **69.46** | **+23.5%** | 350 ms | **202 ms** |
| `C1 prose T=1.0 top_p=0.95` | 67.91 | 70.66 | 66.27 | -2.4% *(Run 1: +4.0%)* | 203 ms | 204 ms |
| `C1 code  T=1.0 top_p=0.95` | 69.55 | 71.78 | **73.74** | **+6.0%** | 323 ms | **178 ms** |
| `C1 prose T=0.0 greedy` | 65.78 | 64.40 | **67.05** | **+1.9%** | 202 ms | 203 ms |
| `C4 prose T=1.0 top_k=20` | 127.44 | 141.43 | **143.03** | **+12.2%** | 1028 ms | **686 ms** |
| `C4 prose T=1.0 top_p=0.95` | 142.76 | 140.29 | **143.31** | **+0.4%** | 682 ms | **632 ms** |
| `C4 prose T=0.0 greedy` | 152.61 | 150.75 | 148.63 | -2.6% *(Run 1: -1.2%)* | 683 ms | 678 ms |

Per-round timings from Opt Run 2 `done` logs (`decode / rounds`):
- `C1 prose T=1.0 top_k=20`: `113 rounds`, `3.671s` -> **32.49 ms/round** (`accepted=142/223`)
- `C1 prose T=1.0 top_p=0.95`: `123 rounds`, `3.848s` -> **31.28 ms/round** (`accepted=132/207`; Run 1 was `109 rounds`, `3.609s` = `33.11 ms/r`, confirming Run 2 vs Run 1 variance was stochastic draft acceptance, not slower kernels)
- `C1 code T=1.0 top_p=0.95`: `103 rounds`, `3.458s` -> **33.57 ms/round** (`accepted=152/238`)
- `C1 prose T=0.0 greedy`: `122 rounds`, `3.803s` -> **31.17 ms/round** (`accepted=133/206`)
- `C4 prose T=0.0 greedy`: `123–133 rounds`, `6.57–7.53s` -> **53.4–56.6 ms/round** across 4 streams

### B. `tools/bench.py` (`bench-int0121.json` vs `bench-opt0123.json` & Same-Salt `f0ead5d2`)

| Metric | Stock `int0121` (`f0ead5d2`) | Opt fresh (`bd2d9a80`) | Fresh vs Stock | Opt same-salt (`f0ead5d2`) | Same-salt vs Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill.8000.tok_s` | 2696.30 | **2742.93** | **+1.7%** | — | — |
| `prefill.8000.ttft_s` | 2.85 | **2.80** | **-1.7%** | — | — |
| `prefill.64000.tok_s` | 2971.80 | 2965.31 | -0.2% | — | — |
| `needle.64000.correct` | 2/2 | **2/2** | pass | — | — |
| `needle.64000.ttft_s` | 21.91 | **20.70** | **-5.5%** | — | — |
| `decode.tok_s` (C=1 greedy 512) | 59.14 | **60.30** | **+1.9%** | 57.19 | -3.3% |
| `decode.accepted_over_drafted` | 0.58 | 0.59 | +1.6% | 0.54 | -6.8% |
| `multi.1.aggregate_tok_s` | 60.37 | 58.20 | -3.6% | 59.78 | -1.0% |
| `multi.4.aggregate_tok_s` | 123.07 | **126.53** | **+2.8%** | **123.64** | **+0.5%** |
| `errors` | 0 | **0** | — | **0** | — |

Per-round breakdown on `tools/bench.py` C=1 greedy `decode` (512 tokens, `salt=f0ead5d2`):
- **Stock `int0121`:** rep0 `279 rounds`, **30.87 ms/r**, `acc=232/398 (0.583)`, `sha=1f02aa4d9e89`; rep1 `284 rounds`, **30.52 ms/r**, `acc=227/394 (0.576)`, `sha=020ebaacd81c`
- **Opt same-salt:** rep0 `292 rounds`, **30.76 ms/r**, `acc=219/412 (0.532)`, `sha=d3496a739069`; rep1 `289 rounds`, **30.76 ms/r**, `acc=222/405 (0.548)`, `sha=e736c7456c63`
- **Text divergence check (same-salt greedy `decode`):**
  - `rep 0`: identical for first 329 chars (~65 tokens), then `"outlive their authors"` (stock) vs `"outrun the authorities"` (opt).
  - `rep 1`: identical for first 255 chars (~55 tokens), then `"the legs of a courier"` (stock) vs `"the slow transit of manuscripts"` (opt).
  - *(Note: even on stock `int0121`, `rep 0` and `rep 1` already produced different SHAs on the same prompt template because `bench.py` uses per-rep salt variations / non-batch-invariant KV state.)*

### C. `extra_checks.py` (`0119` Streaming Decode-Before-Finals & `0120` `tool_choice=none`)
- `0120`: `tool_choice=auto` (`prompt_tokens=304, tool_calls=1`), `tool_choice=none` (`prompt_tokens=304, tool_calls=0`), no tools (`prompt_tokens=46`) — **PASS**.
- `0119`: 71,048-token joiner completed in **27.1 s** (vs **35.5 s** on stock `int0121`, **-23.7%**); concurrent decode stream emitted 523 chunks with gap **p50 = 4 ms** (vs 12 ms), **p99 = 239 ms** (vs 255 ms), max 278 ms — **PASS**.

### D. Full Correctness Suite (All Passed, 0 Errors)
- Fresh-prompt greedy repeatability (`T=0`, 2 fresh prompts × 2 runs): **2/2 exact SHA match** (`b53c54a84f0f`, `a60163bdf859`).
- `tools/concurrent_check.py`: **4/4 ok** (`rc=0`).
- `tools/concurrent_check.py --tool`: **4/4 ok** (`rc=0`).
- `tools/concurrent_check.py --stream`: **4/4 ok** (`rc=0`).
- `tools/anthropiccheck.py`: **all ok** (`rc=0` — messages, `count_tokens`, streaming `tool_use`, `tool_result`, `stop_sequences`, 400 error shape, chunked body).
- `tools/vision_order.py`: **22/22 pass** (`single: 6/6`, `mixed: 8/8`, `similar: 8/8`, `repeated_first: 0`).
- Rank 0 & Rank 1 logs: zero panics, aborts, CUDA errors, or RoCE errors.

---

## 4. Open Puzzles, Anomalies & Items Requiring Investigation

1. **Flat Greedy C=1 `ms/round` (`30.52–30.87 ms/r` Stock vs `30.76 ms/r` Opt) & Slight C=4 Greedy Dip (`152.61 -> 148.63 tok/s`)**
   - While `0122` delivered a massive **+23.5% C1 / +12.2% C4** win on `top_k=20`, the combined `0123` (EXL3 PTX hoist, `x3ld`/`x3ld_epi` `PD=2`, `dense3`/`x3gm3` 32-bit, default `DENSE_PDL=1`), `5ee90e52b` (attn/mhc/router/topk/kv_glue polish, `ATTN_SPLIT_SWA_ROWS=6`), and `ce198b5cb` (RoCE `proxyLoop` + `__nanosleep(64)` in `wait_flag`) yielded **~0% net speedup on C=1 greedy `ms/round`** and a slight dip on C=4 greedy (`152.61 -> 148.63`).
   - **Critical question:** Is one of the new defaults (`DENSE_PDL=1`, `X3LD_EPI_PD=2` on gateup, `ATTN_SPLIT_SWA_ROWS=6`, or `__nanosleep(64)` in `wait_flag`) **regressing** and cancelling out genuine wins from the other changes? We have not yet ablated these individually via env vars!
2. **Stale Calibration Cache Reused Across Binary Changes**
   - Startup log shows: `info: dsv41 draft costs: cached /cache/calib/calib-zig-38b747bc5bd654fd.json, verify 1 / 16 rows 22.519 / 65.367 ms, pass 3.234 ms`.
   - The cache key did not invalidate when `tensorfold-dsv41`/`tf-dsv41` changed, so DSpark depth/width pricing is still using pre-`0122`/`0123` cost curves.
3. **Greedy Bit-Exactness Question (`sha` Drift at Char 255/329)**
   - Commit `5ee90e52b` claims "bit-exact attn/mhc/router/topk/kv_glue kernel polish", and `0123` modifies EXL3 reduction/epilogue paths (`x3ld_epi` gateup `PD=2`, `dense3`, `x3gm3`). Same-salt greedy `bench.py` diverged at char 255–329 (60–70 tokens in) with `accepted/drafted` shifting `0.58 -> 0.54`. Need to verify whether any kernel in `0123` or `5ee90e52b` silently changed FP arithmetic order (e.g., `ds_nuc64`/`merge_bf16`, `mhc_tail.cuh`, `attn_split.cuh`, `x3ld_epi.cu` `gu_pd=2`, or `topk_cuda.cu`), or if the divergence is purely due to cross-run KV/prefill noise or `bench.py` rep salt.
4. **Seven `dsv41_x3gm::gm_kernel` Specializations Refused at Startup on `sm_121`**
   - Startup logs on both ranks print 7 refused kernels:
     `dsv41 kernel refused on this GPU (528 + 107520..129024 B shared > 101376): _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3..10ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE`
   - Need to verify whether `0123` increased shared memory in `x3gm3.cu`/`x3gm_fp8.cu` causing previously-valid specializations to fall back to slower kernels, or if these were already refused on stock `b52fd11c3d23`.
5. **Why `0119` 71K Joiner Sped Up 24% (`35.5s -> 27.1s`) While Standalone 64K Prefill Was Flat (`2971 -> 2965 tok/s`)**
   - Possibly `0122` overlapped ingest / `ce198b5cb` RoCE proxy / `0123` `DENSE_PDL` reducing decode-interleaved prefill contention, OR session/cache/scheduler variance — worth understanding because mixed prefill+decode tail latency is critical in production.
6. **Production Packaging & Verification Gaps**
   - Currently deployed via ephemeral `/tmp/tf-opt` bind-mounts via `relaunch.py` (will not survive reboot or `./start.sh restart` from `.int0121`, and `memguard.sh` from `.int0121` was not restarted with the new container lifecycle).
   - Host unit tests (`test-dsv41-bounds-host`, `test-dsv41-cuda-host`, launch contract checks) on x86_64 have not been verified against `261ff8521..becbe196f`.
   - `tf-dsv41-assets` / `tf-dsv41-engram-pack` and AOT kernel needs (`aot-needs`) have not been checked for the new binaries, nor has a proper overlay Docker image delta + recipe patch set (`0122`+) been cut.
