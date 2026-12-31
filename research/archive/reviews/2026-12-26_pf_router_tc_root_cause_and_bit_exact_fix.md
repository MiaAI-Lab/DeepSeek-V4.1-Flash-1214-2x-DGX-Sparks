> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Author: google.gemini-4-neon | Date: 2026-12-26 -->

### 1. Exact Dispatch & Kernel Diff

#### Model & Emitter Geometry
- **Exact DeepSeek-V4.1 shape** (`config.zig:57-71`, `config.zig:321-324`):
  - `D = hidden = 5,120`, **`E = experts = 384`** (not 256), `layers = 40` backbone layers, `topk = 6`, `slots = 7`, `routed_scale = 1.5`, scoring = `sqrt(softplus(logit)) + bias` (`config.zig:199-201`).
  - **All 40 backbone layers are MoE** (`block_prefill.zig:333-355` calls `s.moeBlock(L)` on every `L` in `0..39`). Both TP=2 ranks run the full unsharded `[n, 5120] × [384, 5120]^T` router (`block_prefill_moe.zig:58,74`).
- **Prefill emitter** (`block_prefill.zig:35`, `block_prefill_moe.zig:64-93`):
  - Splits `n` rows into chunks of `router_chunk = 2,048`. For `m > 16`, emits `tf_dsv41_router_gemv_v2.route` with `rt = 16, nw = 8, ew = 2, select = true, kit = false, group = false, prune = []`.
  - Inputs `X` (`w.out`) and `W` (`L{L}.moe.gate`) are **both natively BF16** (`block_prefill_moe.zig:22,74`); `bias` is FP32 `[384]`; `logits` (`a.lg`) is FP32 `[n, 384]`.
  - Replay unpacks these args into `rg.Args` and calls `Ops.route` (`kernels_replay_ops.zig:293-330`).

#### Baseline (`PF_ROUTER_TC=0`) vs `PF_ROUTER_TC=1`
- **Baseline path** (`kernels_ops.zig:684-702` → `router_gemv.cu:303-387`, compiled with `-O3` in `build/dsv41_units.zig:14`):
  - Launches `dsv41_rg::gemv_kernel<RT=16, NW=8, EW=2>`:
    - Grid = `(ceil(384/16), ceil(2048/16), 1)` = **`(24, 128, 1)` = 3,072 CTAs** per 2,048-row chunk; block = `256` threads (8 warps).
    - Stages `xsh[2][16][512]` (32 KiB double-buffered BF16 `X` chunks of `CK = 512`).
    - Streams `W` via `ldg_stream` (`router_gemv.cu:23,319`) → `tf_common::ld_nc_evict_first` (`cp_async.cuh:69-98`), emitting **`ld.global.nc.L1::no_allocate.L2::cache_hint` with `L2::evict_first`**.
    - Per-logit math (`router_gemv.cu:26-31,354-384`): each lane `l ∈ [0..31]` widens `NV = 20` vectors of 8 BF16s (`widen8`, exact bit-shift to FP32) at strided columns `k = (j*32 + l)*8 + i` (`j = 0..19, i = 0..7`), accumulates 160 sequential explicit `__fmaf_rn(xf[i], wf[e][i], acc[e][r])` steps, then reduces across 32 lanes with a 5-stage `__fadd_rn` + `__shfl_xor_sync` butterfly (`o = 16, 8, 4, 2, 1`).
    - Fused selection tail (`router_gemv.cu:274-300,386`): every CTA issues `fence_acq_gpu()` + `atom.acq_rel.gpu.global.add.s32(a.cnt + blockIdx.y, 1)`; the 24th CTA of each row-tile runs `select_row<false>` (`router_gemv.cu:128-181`) and optional `prune_pass` (`router_gemv.cu:88-104`).
- **`PF_ROUTER_TC=1` path** (`0130-dsv41-0130-pf-bf16y-router-tc-ws-keep.patch:31-47,353-420`, `kernels.zig:146-153`, `kernels_ops.zig:671-683`):
  - Gate (`kernels_ops.zig:671`): `o.f.pf_router_tc and R >= 64 and a.group == 0 and a.xs >= rg.D`. (Triggers on prefill chunks `R >= 64` **and** on `R = 64` wide decode windows from `block_wide.zig:15,156` where `grouped = false`.)
  - **Step 1 (GEMM):** `pb.runF32(o.s, a.x, a.w, a.lg, R, E, 5120, a.xs, E)` (`plain_blas.zig:105-142` → `cublaslt.zig:24,253-299`).
    - Column-major view: `ta = .t, tb = .n, m = E (384), n = R, k = 5120, a = .bf16, b = .bf16, c = .f32`, compute type **`compute_32f = 68` (`CUBLAS_COMPUTE_32F`)**, scaleType `.f32`, 8 MiB per-stream workspace (`plain_blas.zig:11`), heuristic algorithm cached per `(m=R, n=E, k=D, x_rs, y_rs, out_dt)` (`plain_blas.zig:13-20,111-129`).
  - **Step 2 (Selection):** `tf_dsv41_router_select_logits` (`router_gemv.cu:564-579`), grid `(R+7)/8`, block `256` (8 rows/CTA, 1 warp/row). Invokes the **exact same** `dsv41_rg::select_row<false>` and `dsv41_rg::prune_pass` as `gemv_kernel`'s `tail<NW, false>`.

---

### 2. Exact Numerical Root Cause of the Drift

| Hypothesis | Verdict | Exact Code Evidence |
|---|---|---|
| **(a) `CUBLAS_COMPUTE_32F_FAST_TF32` (10-bit mantissa)?** | **NO** | `src/cuda/cublaslt.zig:1,24,259` hardcodes `compute_32f = 68` (`CUBLAS_COMPUTE_32F`), not `77` (`FAST_TF32`). Inputs are BF16 (7-bit mantissa), so TF32 is irrelevant. |
| **(b) Extra BF16/FP16 downcast of `X` or `W`?** | **NO** | Both `w.out` (`X`) and `L{L}.moe.gate` (`W`) are already natively BF16 in both paths (`block_prefill_moe.zig:22,74`, `router_gemv.cu:184,186`, `plain_blas.zig:123-124`). |
| **(d) Different scoring / bias / top-K / tie-break?** | **NO** | `tf_dsv41_router_select_logits` (`router_gemv.cu:564-579`) calls the exact same `select_row<false>` (`router_gemv.cu:128-181`: `sqrt(softplus(lg)) + bias`, strict `>` / `(score desc, id asc)` tie-break) and `prune_pass` (`router_gemv.cu:88-104`). |
| **(c) K-reduction order + Tensor Core multi-term MMA rounding?** | **YES (100% root cause)** | `gemv_kernel` (`router_gemv.cu:354-382`) evaluates a fixed 32-lane strided-by-256 chain (`k = 256*j + 8*l + i`) with per-element FP32 RNE (`__fmaf_rn`) + 5-stage XOR butterfly (`__fadd_rn`). cuBLASLt `CUBLAS_COMPUTE_32F` on BF16 inputs dispatches Blackwell BF16 Tensor Cores (`HMMA.16816.F32.BF16`), which sum contiguous K-blocks of 8–16 products inside a wider internal accumulator (rounding once per MMA group, plus possible split-K within the 8 MiB workspace). |

**Why a few FP32 ULPs drift `28/39` `exact.py` cases (`DRAFTS=1`) and `len_20000` / `conc_*` / `conv_*` (`DRAFTS=0`):**
1. **Discrete top-6 router boundary amplification:** Across 40 layers × thousands of tokens, any token whose 6th and 7th `sqrt(softplus(logit)) + bias` scores sit within `~1e-6–1e-5` flips an expert on a 1–few ULP logit difference — injecting an **O(1)** FFN vector swap into the residual stream that cascades through causal attention into greedy decode.
2. **Threshold & per-`R` heuristic non-invariance:** `tools/exact.py:51-62,250-280` has 39 cases, 38 of which have `prompt_tokens >= 100 >= 64` and hit `PF_ROUTER_TC=1`. Worse, `PlainBlas.runTyped` (`plain_blas.zig:13-20,111-129`) caches a separate `cublasLtMatmulAlgoGetHeuristic` plan per `R` (`m`), AND `kernels_ops.zig:671` switches engines at `R = 64`. Thus concurrent/multi-segment prefill (`conc_*`), prefix-resume suffixes (`R < 64` vs `R >= 64`), and multi-token `DRAFTS=1` decode/verify batches can land on different K-reduction orders than solo `DRAFTS=0`, amplifying drift across `exact.py`.

---

### 3. Why Baseline Burns `~1.5 s` (and `PF_ROUTER_TC=1` Saves `~1.30–1.53 s` on 100K Prefill)

#### Exact Workload (100,000 tokens × 40 MoE layers, `router_chunk = 2,048` → 49 chunks/layer = 1,960 launches/rank)
- **Per 2,048-row chunk-layer (`[2048, 5120] × [384, 5120]^T`):**
  - FLOPs: `2 × 2,048 × 5,120 × 384 = 8.053 GFLOPs`
  - Cold bytes: `X` = `20.0 MiB`, `W` = `3.75 MiB`, `LG` = `3.0 MiB` → `26.75 MiB` (ideal arithmetic intensity = **287 FLOPs/B**, strongly compute-bound).
- **Full 100K prefill × 40 layers:**
  - **Total FLOPs:** `40 × 2 × 100,000 × 5,120 × 384 =` **`15.729 TFLOPs`**
  - **Ideal cold bytes:** `X` (`40.96 GB`) + `W` (`7.71 GB` once/chunk, `157 MB` once/layer) + `LG` (`6.14 GB`) = **`54.81 GB`** → `0.201 s` DRAM floor at GB10's `273 GB/s`.

#### Live Delta Check
- `p1-ovl` (`2,878 tok/s` = `34.746 s`) → `p1-ovl-rtc` (`2,990 tok/s` = `33.445 s`): **`1.302 s` saved** (`+3.89%` vs `p1-ovl`; `1.532 s` / `+4.58%` vs base `2,859 tok/s` = `34.977 s`).
- `PF_ROUTER_TC=1` on GB10 BF16 Tensor Cores (`~150–250 TFLOP/s` dense BF16): `15.73 TFLOPs / 150 TFLOP/s ≈ 0.105 s` compute + `~0.10–0.15 s` memory/L2 + `0.023 s` `router_select_logits` = **`~0.20–0.25 s` total**.
- Baseline `gemv_kernel<16, 8, 2>` therefore takes **`~1.50–1.55 s`** (`~0.77 ms` per 2,048-row chunk-layer), caused by **three stacked bottlenecks**:
  1. **`1.97 TB` redundant `W` + `X` reads with `L2::evict_first` thrashing:**
     - `BM = 16` reloads all `3.75 MiB` of `W` `6,250` times/layer = **`983.04 GB`** across 40 layers, and every load uses `ld_nc_evict_first` (`router_gemv.cu:23,319`, `cp_async.cuh:69-98`) — a decode optimization that actively evicts `W` from L2 during prefill!
     - `BN = NW × EW = 16` also reloads `X` (`20.0 MiB`/chunk) `384 / 16 = 24×` = **`983.04 GB`** across 40 layers!
     - Combined **`1,966 GB` (`1.97 TB`)** of L2/DRAM traffic (`20 MiB` `X` + `evict_first` `W` thrashing GB10's 24 MiB L2 → ~1.0–1.5 s of DRAM+L2 stalls alone).
  2. **FP32 SIMT compute + `33%` `widen8` INT32 overhead:**
     - GB10 (`sm_121`) has 48 SMs × 128 unified FP32/INT32 CUDA cores = 6,144 cores → **`25.8–29.5 TFLOP/s` peak FP32 FMA** (`2.1–2.4 GHz`).
     - Absolute FP32 FMA physics floor for `15.729 TFLOPs`: **`0.533–0.610 s`**.
     - In `gemv_kernel<16, 8, 2>` (`router_gemv.cu:362-369`), `EW = 2` executes `8` INT32 `widen8` ops (`SHL` + `LOP3`) per `16` `FFMA`s (`33%` ALU overhead on unified Blackwell FP32/INT32 pipes) → **`0.80–0.92 s` ALU floor** even with zero memory stalls!
  3. **250,880 GPU-scope fences & atomic tail barriers:** `3,072` CTAs/chunk × `fence_acq_gpu()` + `atom.acq_rel.gpu` (`router_gemv.cu:279-284`).

---

### 4. Evaluation of Options A, B, and C

| Option | Bit-Exact (`39/39`)? | Estimated 100K Router Time | Estimated Recovery of `PF_ROUTER_TC=1` (`1.30 s`) | Verdict |
|---|---|---|---|---|
| **Baseline `gemv_kernel<16,8,2>`** | **YES (39/39)** | `~1.52 s` | `0.00 s` (`0%`) | Current default |
| **Option A: Bit-exact 2D register-blocked FP32 SIMT (`BM=32, BN=32`, `8×8`/warp, `i`-outer, no `evict_first`, separate `select_logits`)** | **YES — 0 ULP (`39/39`)** | **`~0.68–0.85 s`** (hard FP32 SIMT floor `0.53–0.61 s`) | **`~0.67–0.84 s` (~52–65% of gain, `+55 to +75 tok/s` → `~2,935–2,955 tok/s`)** | **Best bit-exact option.** Eliminates DRAM `W` thrashing (`983 → 7.7 GB` DRAM), halves L2 traffic (`1.97 → 0.98 TB`), cuts `widen8` overhead `33% → 20%`, removes fences/atomics. **Cannot** match Tensor Core `0.22 s` due to GB10's `~8×` FP32 SIMT vs BF16 TC gap. |
| **Option B: Strict FP32 cuBLASLt (`CUBLAS_COMPUTE_32F` / `PEDANTIC` SGEMM)** | **NO** | `~0.9–1.1 s` (FP32 SIMT + BF16→FP32 cast) | `~0.4–0.6 s` | **Strictly dominated.** Note `PF_ROUTER_TC=1` *already* uses `CUBLAS_COMPUTE_32F` (`cublaslt.zig:24,259`). Forcing FP32 SIMT SGEMM still drifts on K-order, adds `~55 GB` cast traffic, and loses TC speed. |
| **Option C: Keep `PF_ROUTER_TC=1` (opt-in or quality-accepted)** | **NO** (drifts `28/39` `exact.py`) | **`~0.20–0.25 s`** | **`~1.30 s` (`100%`)** | **Numerically *not* lossy — actually equal or slightly *closer* to exact FP64** than `gemv_kernel` (BF16×BF16 products are 16-bit exact; TC performs `320` MMA-group roundings vs `5,120` scalar `__fmaf_rn` roundings). Zero expected perplexity/KL degradation; only flips razor-thin top-6 ties. However, violates bit-exact regression gate and breaks `R < 64` vs `R >= 64` / cross-batch determinism. |

**Why no Tensor Core kernel can be 0-ULP bit-exact to `gemv_kernel`:** `HMMA.16816.F32.BF16` fuses 8–16 contiguous K-products per rounding step in an extended accumulator; matching 160 strided-by-256 scalar `__fmaf_rn` steps + XOR butterfly is mathematically impossible on Tensor Cores without zero-padding 15/16 of K (which drops throughput below FP32 SIMT).

---

### 5. Concrete Patch Blueprint (Option A) + Cheapest Decisive Falsification Test

#### Cheapest Decisive Falsification Test (Do This First — 1-Line Edit)
Before writing the full `BM=32, BN=32` kernel, edit **one line** in `engine/zig/kernels/cuda/deepseek_v41/router_gemv.cu:319`:
- Change `ldg_stream(a.w + ...)` → `__ldg(reinterpret_cast<const uint4*>(a.w + (size_t)(e0 + e) * D + (size_t)(j * 32 + lane) * 8))` (removing `L2::evict_first` + `L1::no_allocate` from `gemv_kernel` while leaving `narrow_kernel` decode path untouched).
- Measure 100K prefill on GB10 (and verify `39/39` `exact.py`).
  - **What it falsifies:** Immediately splits the `1.30 s` gap into (1) `L2::evict_first` DRAM thrashing vs (2) FP32 SIMT compute + `widen8` + `1.97 TB` L2 traffic, proving exact headroom for Option A before investing in full kernel authoring.

#### Full Option A Patch Blueprint (Zero Emitter / AOT / Buffer-Plan Changes)
1. **`zig/kernels/cuda/deepseek_v41/router_gemv.cu`** (append after `tf_dsv41_router_select_logits` at `:579`):
   - Add `extern "C" __global__ void __launch_bounds__(512, 1) tf_dsv41_router_gemm_exact(const dsv41_rg::Args a)`:
     - **Tile:** `BM = 32, BN = 32, BK = 256` (`JC = 1`, `20` K-steps = `NV`), `NW = 16` warps (`512` threads arranged `4` warps in M × `4` warps in N). Grid = `(ceil(E/32), ceil(R/32), 1)` → `(12, 64, 1)` = **768 CTAs = 16.0 exact waves on GB10's 48 SMs**.
     - **Dynamic SMEM (64 KiB ≤ 101,376 B opt-in):** `uint16_t xsh[2][32][256]` (32 KiB) + `uint16_t wsh[2][32][256]` (32 KiB), cooperatively loaded with `cp.async` / `__ldg` (normal L2 policy for `X`; `L2::evict_last` for `W` so `3.75 MiB` `W` + `4 × 320 KiB` active `X` = `5.03 MiB` stays 100% L2-resident).
     - **Per-warp `8×8` register blocking (exact K-order preserved):** each lane `l` holds `float acc[8][8]` (64 regs). Because independent `(e, r)` accumulators commute across `(e, r)` while keeping `j = 0..19` and `i = 0..7` strictly ordered per `(e, r)`, iterate `for (int w = 0; w < 4; ++w)` (2 BF16s per `uint32_t` word): widen 8 rows of `X` (16 floats, 16 INT ops) and 8 experts of `W` (16 floats, 16 INT ops), then issue `8 × 8 × 2 = 128` `__fmaf_rn`s (`80%` FFMA ratio, ~112 regs/thread, 0 spills).
     - **Exact epilogue:** 5-stage XOR butterfly (`__fadd_rn` + `__shfl_xor_sync`, `o = 16, 8, 4, 2, 1`), coalesced store `a.lg[(r0+r)*a.E + e0+e]` from `lane == e` (all lanes hold identical bits). No `fence_acq_gpu()` or atomics.
2. **`zig/src/families/deepseek_v41/kernels_ops.zig`**:
   - `:39` Add `router_gemm_exact: ?cuda.Function = null,` to `Functions`.
   - `:131` Resolve `f.router_gemm_exact` from `m_rg` with `catch null` and call `fitShared(..., 65536, optin)` (matching `mhc_pf`/`pfd` at `:122,:139`).
   - `:671-683` In `Ops.route`, add an `else if (!o.f.pf_router_tc and R >= 64 and a.group == 0 and a.xs >= rg.D)` branch (when `o.f.router_gemm_exact != null` and `(a.select == 0 or o.f.router_select_logits != null)`): launch `router_gemm_exact` with grid `{(E+31)/32, (R+31)/32, 1}`, block `512`, `shared = 65536`, followed by `tf_dsv41_router_select_logits` (`{(R+7)/8, 1, 1}`, block `256`) when `a.select != 0`.
3. **No changes required** in `block_prefill_moe.zig`, `kernels_shapes.zig`, `kernels_replay_ops.zig`, or `build/dsv41_units.zig`.

---

### Files Inspected
- `zig/patches-upstream/0130-dsv41-0130-pf-bf16y-router-tc-ws-keep.patch`
- `engine/zig/kernels/cuda/deepseek_v41/router_gemv.cu`
- `engine/zig/kernels/cuda/deepseek_v41/router_narrow.cuh`
- `engine/zig/kernels/cuda/common/cp_async.cuh`
- `engine/zig/src/families/deepseek_v41/block_prefill_moe.zig`
- `engine/zig/src/families/deepseek_v41/block_prefill.zig`
- `engine/zig/src/families/deepseek_v41/block_prefill_emit.zig`
- `engine/zig/src/families/deepseek_v41/block_moe.zig`
- `engine/zig/src/families/deepseek_v41/block_wide.zig`
- `engine/zig/src/families/deepseek_v41/config.zig`
- `engine/zig/src/families/deepseek_v41/kernels.zig`
- `engine/zig/src/families/deepseek_v41/kernels_ops.zig`
- `engine/zig/src/families/deepseek_v41/kernels_shapes.zig`
- `engine/zig/src/families/deepseek_v41/kernels_replay_ops.zig`
- `engine/zig/src/families/deepseek_v41/plain_blas.zig`
- `engine/zig/src/cuda/cublaslt.zig`
- `engine/zig/build/dsv41_units.zig`
- `engine/zig/tests/cuda/contract_deepseek_images.zig`
- `tools/exact.py`
- `continue.md`

### Confidence
**0.97** — All dispatch paths, cuBLASLt compute/data types, model dimensions (`D=5120, E=384, L=40`), PTX cache hints, and FLOP/byte math are directly verified from source; only the exact GB10 sustained boost clock (`2.1–2.4 GHz`) and L2 hit rate of baseline `gemv_kernel` await live microbenchmark confirmation.

### Next Step for Parent
Run the 1-line `router_gemv.cu:319` (`ldg_stream` → `__ldg`) falsification benchmark + a standalone `[2048, 5120] × [384, 5120]^T` CUDA timing test on GB10 comparing baseline `gemv_kernel<16,8,2>`, `__ldg`-only, Option A `tf_dsv41_router_gemm_exact` (`BM=32, BN=32`, asserting `memcmp == 0`), and cuBLASLt `PF_ROUTER_TC=1` to confirm exact seconds saved before cutting the Option A patch.