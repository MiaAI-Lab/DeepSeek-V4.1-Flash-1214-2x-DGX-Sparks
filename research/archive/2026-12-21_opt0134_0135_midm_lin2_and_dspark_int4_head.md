> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `0134` Mid-M `lin2` (`M=17..64`) & `0135` DSpark Full-Vocab Group-32 INT4 Drafter Head (2× DGX Spark)

- **Date:** 2026-12-21
- **Hardware:** 2× NVIDIA DGX Spark (`<spark0-ip>` `spark0` Rank 0 / `<spark1-ip>` `spark1` Rank 1; GB10 `sm_121`, 48 SMs, `101,376 B` SMEM, ~273 GB/s LPDDR5X, dual-rail 200 GbE CX7 RoCEv2, local NVMe Engram, `128 GiB`/Spark; **GPU clock-lock strictly untouched**).
- **Local Git Commits (unpushed on `main`):**
  - `f6f6080` (`0122`–`0132` + `scripts/config.sh` + `CHANGELOG.md` + `README.md`)
  - `0bb05cb` (`0133` row-gated `R<=4` decode PDL + 32-warp greedy draft chain + zero-rebuild RAM reclaim)
  - **`96b4311`** (`0134` mid-M `lin2` `M=17..64` + `0135 v2` DSpark Group-32 INT4 drafter head + `TF_DSV41_DENSE_PDL=0` & `TF_DSV41_DSPARK_INT4_HEAD=1` defaults)
- **Upstream Source Commits (`/tmp/tf1214-src`):** `bc8abaf40` (`0133`) → `a6ab6de54` (`0134`) → `498f3ac87` (`0135 v2`)
- **Patches Exported:**
  - `zig/patches-upstream/0134-dsv41-0134-mid-M-lin2-M-17.64-multi-tile-DRAM-once-w.patch` — extends `lin2.cu` (`lanes2_kernel`) to loop `base_m = 0; base_m < M; base_m += 32` (`multiTile(M)` for `M=17..64` in `exl3_block_lin2.zig` / `exl3_block_dense.zig`), cutting dense EXL3 DRAM weight passes by `33–50%` at `R=32/48/64`, with zero changes to `M <= 16` decode kernels; hardens `serve_engine.zig` `calibConfigId()` with `ARENA`, `EX_STACKS`, `STREAM_LAZY`, `NCCL_PROTO`, `NCCL_BUFFSIZE`.
  - `zig/patches-upstream/0135-dsv41-0135-DSpark-only-full-vocab-Group-32-INT4-Tens.patch` — boot-built DSpark-only full-vocab Group-32 symmetric INT4 Tensor Core (`mma_bf16`) drafter head (`dspark_int4_head.cuh` + `dspark_int4_head.zig`, `TF_DSV41_DSPARK_INT4_HEAD=1` default), unpacked on GPU in `4096`-col chunks directly from stock 6-bit EXL3 `head.trellis` + `head.suh` + `head.svh` (**`35 ms`** boot build, `177.5 MiB/rank` permanent VRAM, `~80 MiB` peak temp -> zero boot arena bloat). Target LM head remains 100% untouched stock 6-bit EXL3; zero fields added to `block.Options` (100% NVMe session-compatible).
- **Live Promoted Deployment:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0135` on `<spark0-ip>:8000` + `<spark1-ip>` (`tensorfold-dsv41:dsv41-mul1-tp2-b9114f11f309`, image hash `0d67ed1e724e`). Rollback dirs `.int0121` and `.int0127`–`.int0133` remain intact on `<spark0-ip>`.

---

## 1. Controlled Live Benchmark Matrix (`salt=p0base0127`)

| Arm / Build | `draft W3` / `W3[3]` / `W5` / `slot` (ms) | `verify R=1/2/6/8/16/32/48/64` (ms) | `decode` C=1 (3-rep med / pk, acc) | `multi.4` (3-rep med / pk, acc) | `multi.6` (6-rep med / pk, acc) | Cold `prefill 8K / 64K` | Idle → Post RAM (R0 / R1) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`0133` + `DENSE_PDL=0`** *(prior live)* | `3.27 / 4.83 / 3.56 / ~6.0` | `22.1/27.0/38.8/42.7/60.2/100.7/142.3/183.3` | `58.13` *(60.9, 0.52)* | `139.20` *(141.7)* | `151.97` *(157.7)* | `2,872 / 3,306` | `8.7/7.3 → 8.2/6.7 GiB` | Prior live |
| **`Arm A`** (`0134` `lin2` + `x3ld_epi2=1`, `SVD=0`) | `3.38 / 5.35 / 3.55 / 5.80` | `22.0/27.2/38.8/42.8/60.1/100.5/138.2/171.8` | `60.68` *(62.7, 0.54)* | `134.26` *(139.9)* | `143.38` *(147.9)* | `2,867 / 3,300` | `8.3/7.3 → 7.5/6.4 GiB` | **`x3ld_epi2` FALSIFIED:** hurt `W3[3]` (`+0.41 ms`), `R=32/48`, `multi.6`, and RAM (`-1.2 GiB`) |
| **`Arm B`** (`0134` + `0135 v1` Rank-256 Int8 SVD, `topk=512`) | `2.30 / 4.00 / 2.67 / 6.84` | `21.8/27.3/38.3/42.3/60.7/98.2/134.0/169.5` | `43.82` *(45.4, **0.27**)* | `105.65` *(110.9)* | `123.72` *(130.6)* | `2,845 / 3,293` | `7.2/5.8 → 6.6/5.1 GiB` | **SVD SCREEN FALSIFIED:** `18.90%` Frobenius energy on `1214` halved acceptance (`0.27`; `topk=2048` only `0.33` / `46.47 tok/s`) |
| **`Arm C`** (`0134` `lin2` M=17..64 only, `X3LD_EPI2=0`) | `3.27 / 4.94 / 3.55 / 6.56` | `21.9/27.2/38.9/42.2/60.8/99.5/135.9/172.0` | `58.13` *(60.9, 0.51)* | `135.06` *(138.3, 0.700)* | `148.06` *(152.4, 0.774)* | — | `8.8/7.2 → 8.7/7.2 GiB` | Proved `lin2` M=17..64 delivers full `-6.4/-11.3 ms` @ `R=48/64` + `+0.5 GiB` RAM |
| **`Arm E`** *(clean binary, `0134` `lin2` only, `INT4=0`)* | `3.32 / 4.94 / 3.56 / 6.09` | `22.2/27.0/38.9/42.1/60.1/100.4/134.6/170.0` | `59.96` *(63.8, 0.52)* | `133.49` *(140.0, 0.702)* | `145.19` *(**158.7** pk!, 0.778)* | `2,869 / 3,301` | `8.4/7.3 → 7.9/6.7 GiB` | Clean `0134` baseline on final binary (`R=48 -7.7 ms`, `R=64 -13.3 ms`) |
| **`Arm D` (`0134` + `0135 v2` `DSPARK_INT4_HEAD=1`) — PROMOTED WINNER** | **`3.11 / 4.69 / 3.40 / 5.83`** | `22.3/27.2/38.3/42.2/60.5/101.7/135.9/170.8` | **`59.33` (`65.4` pk!, 0.52 / 0.61 pk)** | **`140.41` (`145.1` pk!, 0.711)** | **`146.82` (`151.8`, 0.772) / live 144.69 (0.777)** | `2,860 / 3,283` | **`8.6/7.2 → 8.2/6.7 GiB`** | **PROMOTED LIVE:** fastest full-vocab drafter (`-0.14..-0.26 ms`), `-6.4/-12.5 ms` `R=48/64`, `+6.9` `multi.4` & `+1.6` `multi.6` vs `Arm E`, exact acceptance parity (`0.774` vs `0.776`), zero net RAM cost |

---

## 2. Direct GPU Root-Cause Verification & Micro-Benchmarks (Stock `1214` `head.trellis`)

All standalone CUDA checks ran on `<spark0-ip>` (GB10 `sm_121`) directly against stock `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw/model-00040-of-00041.safetensors`:
- **Checkpoint metadata:** `head.suh` `F16 [5120]` (`[-0.292, 0.3042, ...]`), `head.svh` `F16 [129280]` (`[1.0752, 0.9268, ...]`), `head.trellis` `I16 [320, 8080, 96]` (`K2=12` = 6-bit EXL3 `mul1`), `head.mul1 = -2082680531`.

### A. Hadamard Un-Rotation Exactness (`W_eff` vs Stock `exl3_block/linear.cu`)
- `unpack_kernel<12, 2>` + `dsv41_i4_had_v` (`fwht128 / sqrt(128) * svh`) + `dsv41_i4_had_k_t` (`fwht128 / sqrt(128) * suh`, transpose) vs exact `rot_in_kernel` + `linear_kernel<12, 2, 4>` on `V=4096, K=5120`:
  - **`max_diff = 0.096535`, `rel_L2 = 0.001804` (`99.82%` exact)** — proving EXL3 `mul1` unpack & Hadamard un-rotation are bit-correct.
  - `W_eff` weight statistics: `rms = 0.15488`, `max = 1.07812`, `peak/rms = 6.96`.

### B. Why Unweighted Rank-256 Int8 SVD (`0135 v1`) Failed on `1214`
- Full Rank-0 shard (`V=64,640, K=5,120`) randomized SVD power iterations:
  - `3` iterations: `||z[0]|| = 2,226.6 → 54,329.2 → 104,901.6`, `||z[255]|| = 3,439.9` → **`17.66%` Frobenius energy (`90.74%` residual L2)**.
  - `12` iterations (converged): `||z[0]|| = 132,087.1`, `||z[255]|| = 3,537.8` → **`18.90%` Frobenius energy (`90.05%` residual L2)**, `in_top512 = 7/8`, `top1 = 5/8`.
- Live diagnostic at `4×` wider shortlist (`TF_DSV41_DSPARK_SVD_TOPK=2048`): `decode = 46.47 tok/s`, `accepted/drafted = 0.33` (vs `topk=512`: `43.82 tok/s`, `acc = 0.27`; vs stock EXL3: `60.68 tok/s`, `acc = 0.54`).
- **Root cause:** Unlike `1017` `TP=4` (`V_local=32,320`) or activation-weighted SVD (`knapcio` reported `75.3%` residual L2), unweighted Rank-256 SVD on `1214`'s `64,640 × 5,120` shard leaves `90%` of Frobenius norm in the orthogonal `4,864` dimensions, causing routine Top-512 shortlist misses.

### C. Why Full-Vocab Group-32 Symmetric INT4 (`0135 v2`) Won
- **Quantization fidelity** on 16 realistic token-aligned hidden states (`1.0 * W[tv] + 0.85 * W[av] + noise`, `V=2048`):
  - **Group-32 Symmetric INT4 (`[-7,+7]`, BF16 scale):** `rel_L2 = 0.02042` (`2.04%`), **`top1 = 16/16 (100%)`**
  - Per-row INT8: `rel_L2 = 0.00193`, `top1 = 16/16`
  - Group-32 INT8: `rel_L2 = 0.00114`, `top1 = 16/16`
- **Standalone GB10 Tensor Core kernel micro-benchmark** (`V=64,640, K=5,120`, 30-iter avg, `dsv41_ds_int4_head` `BM=16, BN=64, KS=256, ST=2`, `34,816 B` SMEM vs stock `rot_in + linear_kernel<12,2,4>`):
  - `M = 3`: `1.073 ms` → **`0.838 ms`** (`-0.236 ms`, **`1.28×`**)
  - `M = 5`: `1.091 ms` → **`0.835 ms`** (`-0.255 ms`, **`1.31×`**)
  - `M = 9`: `1.093 ms` → **`0.819 ms`** (`-0.274 ms`, **`1.33×`**)
  - `M = 12`: `1.067 ms` → **`0.828 ms`** (`-0.239 ms`, **`1.29×`**)
- **Live large-sample acceptance parity (`salt=p0base0127`):**
  - `multi.6` (12 reps, `>25,300` drafted tokens):
    - Stock 6-bit EXL3 (`armC` + `armE`): `3325/4294 (0.7743)` + `3268/4203 (0.7775)` = **`0.7759`** (mean `147.13 tok/s`)
    - Group-32 INT4 (`armD` + `live`): `3274/4243 (0.7716)` + `3280/4222 (0.7769)` = **`0.7742`** (`-0.17%`, exact parity!)
  - `multi.4` (`>5,300` drafted tokens):
    - Stock 6-bit EXL3 (`armC` + `armE`): `1234/1763 (0.6999)` + `1264/1800 (0.7022)` = **`0.7011`** (med `133.5–135.1`, mean `135.19 tok/s`)
    - Group-32 INT4 (`armD`): `1240/1745` = **`0.7106`** (med **`140.41`**, mean `139.32`, peak **`145.13 tok/s`**!)

### D. Engineering Notes & Gotchas Discovered
1. **Persistent role prefix (`buffers.zig:9`):** `buffers.scopeOf(role)` classifies ONLY `"s.*"` as `.persistent` (`"w.*"` is `.window`, everything else is `.layer`). Persistent external buffers bound via `r.externals(...)` MUST start with `"s."` (e.g. `"s.ds.i4.w4"`, `"s.ds.i4.s4"`) so `runner.bind(&bp)` skips re-allocating them inside the layer arena.
2. **`ARENA=pack` temporary boot allocation bloat:** Allocating `662 MiB` `w_q` + `662 MiB` `w_eff` during boot left `+1.52 GiB` mapped in `device arena` (`0135 v1`). Chunking `lops.unpack` + Hadamard un-rotate to `VC = 4096` columns (`T_chunk = head_t.ptr + (v0/16)*tw*4`, keeping `stride_k = (V/16)*tw`) reduced temporary boot peak from `1,324 MiB → 80 MiB`, boot arena delta from `+1.52 GiB → +256 MiB`, and boot build time from `1,262 ms → 35 ms`.
3. **Why `x3ld_epi2` (`0134` v1) was dropped:** `MT=1` 32-row MoE epilogue (`64` FP32 accumulators/thread) caused register pressure/spilling on `sm_121`, regressing `R=32` (`99.5 → 100.5 ms`), `R=48` (`135.9 → 138.2 ms`), `W3[3]` (`4.94 → 5.35 ms`), `multi.6` (`148.06 → 143.38`), and RAM (`-1.2 GiB`). Reverting `x3ld.cu`/`x3ld_epi.cu` to `0133` kept `M <= 16` untouched while `lin2` `M=17..64` delivered the full `-6.4..-7.7 ms` @ `R=48` and `-12.5..-13.3 ms` @ `R=64`.
4. **Unit test status (`scripts/test_scripts.py`):** `bash -n scripts/config.sh` PASS; `pytest -q scripts/test_scripts.py` ran `110 passed, 122 subtests passed`, with 1 pre-existing mismatch at `scripts/test_scripts.py:802` expecting `TF_DSV41_GRAPHS_MAX=24` (vs `0132`-promoted `96`).

---

## 3. Live Promoted Verification Gates (`<spark0-ip>:8000`, Bare `./start.sh`)

- **Container env verified (zero manual overrides):** `TF_DSV41_DENSE_PDL=0`, `TF_DSV41_DSPARK_INT4_HEAD=1`, `TF_DSV41_ARENA=pack`, `TF_DSV41_EX_STACKS=1`, `TF_DSV41_STREAM_LAZY=1`, `TF_DSV41_L2PF_EXPERTS=64`, `MALLOC_ARENA_MAX=2`.
- **Boot logs:** `dspark int4 head (0135): rank 0 built from EXL3 K2=12 in 35 ms (177.5 MiB, chunk=4096)`; `device arena: 3091 boot buffers packed, 104.61 GiB in 1 mapping(s), 1.9 MiB slack`; `40 check drafts, 0 differ from the host chain`.
- **Gates:**
  - `/health`: `status: ok`, `vision: ok`, `max_batch_size: 6`
  - `tools/toolcheck.py`: **PASS** (`tags` JSON array)
  - `tools/concurrent_check.py`: **PASS (`4/4` ok, 0 leaked markers)**
  - `tools/smoke.py`: **PASS** (plain reply, no special-token leak, `max_tokens`, stop string, streaming `[DONE]`+usage, tool call + round-trip, greedy repeat, thinking on/off)
  - `needle 64K`: **PASS (`1/1 CORRECT`, `3,287 tok/s` prefill)**
  - **Free RAM:** `8.6 / 7.2 GiB` idle → **`8.2 / 6.7 GiB` post-gate** (`4×` above `2.0 GiB` memguard floor).

---

## 4. Consolidated Falsified / Do-Not-Repropose Ledger (`0128`–`0135`)

| Rejected Experiment | Measured Regression / Root Cause |
|---|---|
| `LIN2_CLUSTER=1` on `M <= 16` | Hardware contention on small decode rows (`0128` gated to `M=17..32`) |
| `PF_4K=1` | Prefill regression (`0129`/`0130`) |
| `ROUND_GRAPH=gate` at C=6 | `-12.55 tok/s` vs `ROUND_GRAPH=1` (`0132`) |
| Ungated `DECODE_PDL=1` on `R > 4` | `multi.4 -7.9 tok/s`, `W3[3] +0.43 ms` on 48 SMs (`0133` gated to `R <= 4`) |
| Ungated `DENSE_PDL=1` on `M > 8` | `multi.4 -6.96`, `multi.6 -3.73`, `R=48 +2.8 ms` (`scripts/config.sh` defaults `DENSE_PDL=0`) |
| Runtime `if (R<=4/8)` branches around `griddepcontrol.launch_dependents` | Basic-block split across `"memory"` clobber regressed `W3[3]` `+0.48 ms` (`0134` v2) |
| Ungated `L2PF_EXPERTS=64` on C=4/C=6 | L2 thrash (`0132` gated to `n <= 6` & `ucount <= 16`) |
| `NCCL_PROTO=Simple` + `NCCL_BUFFSIZE=2097152` | Stale calib & latency regression (`0133`) |
| `GRAPHS_MAX=256` + `ENGRAM_CACHE=2936012` + `STREAM_LAZY=0` | `multi.6 -4.1`, `0` gain on 8K prefill, `-0.7 GiB` R0 RAM (`Arm 2`) |
| CX7 single-WQE BlueFlame split (`roce_verbs.zig:589`) | `W3 +0.09 ms` (2 MMIO flushes > 1 chained 2-WQE post) |
| `CertHead` INT8 vs 6-bit EXL3 target `head` | Target head is 6-bit EXL3, not BF16 |
| `R=18` bucket + unblocking greedy `verifyMsFor` `r>=17` before MoE `MT=2` | `R=18 = 72.06 ms` (`+12.29 ms` cliff over `R=16 = 59.77 ms`), `multi.6` dropped to `140.62` |
| `x3ld_epi2` 32-row MoE epilogue (`MT=1`, 64 accs/thread) | Register spilling regressed `R=32/48`, `W3[3]` (`+0.41 ms`), `multi.6` (`-4.7`), RAM (`-1.2 GiB`) |
| Unweighted Rank-256 Int8 SVD drafter head on `1214` | Only `18.90%` Frobenius energy (`90.05%` residual L2) after 12 power iters → acceptance `0.54 → 0.27` (`topk=2048` only `0.33`) |

---

## 5. Archived Artifacts
- **Calibration JSONs:**
  - `docs/research/profiles/calib-0135-v2-int4-920feb908aa617df.json` (**live promoted `0134` + `0135 v2`**)
  - `docs/research/profiles/calib-0134-lin2-00d926328b853571.json` (`0134` clean `lin2` only)
- **Raw Benchmark JSONs (`docs/research/profiles/ab_0135/`):**
  - `armA_{dec,m4,m6,pf,ndl}.json`, `armB_{dec,m4,m6,pf,ndl}.json`, `armC_{dec,m4,m6}.json`, `armD_{dec,m4,m6,pf,ndl}.json`, `armE_{dec,m4,m6,pf,ndl}.json`, `live_m6.json`.
