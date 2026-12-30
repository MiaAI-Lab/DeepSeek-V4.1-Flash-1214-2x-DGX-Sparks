> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# External PR (#307–#309) & 10-Repo Community Audit vs. `0122`–`0132`

- **Date:** 2026-12-21
- **Baseline:** 2× NVIDIA DGX Spark (GB10 `sm_121`, clock-lock untouched), `DeepSeek-V4.1-Flash-1214` EXL3 `mul1` (`2.92 bpw`), TensorFold `83b5b7f1` + `0001`–`0132` (`f6f6080`: `decode` `63.93`, `steady_c2` `101.7`, `multi.4` `137.06`/peak `142.2`, `multi.6` `154.37`, `prefill 8K/64K` `2,893/3,306`, `json_copy` `189.1`, `grammar` `0.012 ms`, `draft W3` `3.178 ms`, `7.2/6.2 GiB` free RAM).

---

## 1. Prioritized Actionable Performance & Memory Wins (NOT Yet in `0132`)

### Tier 0 — Zero-Rebuild Runtime Knobs (Immediate A/B)
1. **Engine-side memory reclaim already compiled into our binary (`cuda_model.zig:205,426,430,510`):**
   - `TF_DSV41_ARENA=pack` (`dev_arena.zig:29`, currently off — packs boot allocations into large chunks)
   - `TF_DSV41_EX_STACKS=1` (`ex_stacks.zig:9`, EXL3-only — expert `suh`/`svh` stacks read in-place without a second copy)
   - `TF_DSV41_STREAM_LAZY=1` (`longpf.zig:30`, currently off — releases `256 MiB` stream top-k scratch when idle)
   - **Engine glibc malloc tuning + NCCL buffer trim** (`mordor-forge` `rc2.4/rc2.5`, `0rand` `v1.5.2`, `jeff-defuser` `V1.54`): `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` on the **engine** containers (currently only set on vision sidecar `scripts/config.sh:242`) + `NCCL_BUFFSIZE=2097152` + `NCCL_PROTO=Simple`.
   - **Expected impact:** `+3` to `+6 GiB` free cluster RAM per Spark (`<0.7%` prefill / `~0%` decode delta) — unlocking much higher `ENGRAM_CACHE` (e.g. `2M`–`4M`), larger KV pools, or resident DSpark drafter head copies.
2. **Vision sidecar quick win (`0rand` / `jeff-defuser`):** Raise `VISION_EMBED_CACHE_MIB` default from `0` (`scripts/config.sh:243`) to `256`–`512` (zero decode cost; huge speedup on multi-turn image chats).

### Tier 1 — Highest-ROI Kernel & Engine Patches (`0133`+ Candidates)
1. **Wire `sm_121a` PDL (`griddepcontrol`) across `zig/kernels/cuda/deepseek_v41/` + `roce_gather.cu`** *(Sources: `PlusTen-AI` `docs/ladder.md:33-35,133-135,147`, `knapcio/ds41-fast` `kn_tuning.md:44,125-127`)*
   - **Gap:** Currently `griddepcontrol` has **0 matches** in `zig/kernels/cuda/deepseek_v41/` (we only have it in `exl3_block/{dense3,lin2,x3ld,x3seg}.cu`).
   - **Targets:** `mhc_cuda.cu`, `glue.cu`, `router_glue.cu`, `attn` / `engram_gate`, `lm_head`, and `roce_gather.cu` (`pdl_enter()`). Respect GB10 dual-in-edge graph replay gotcha (`pt_ladder.md:167-168`: insert non-kernel node before a PDL join with two programmatic in-edges).
   - **Expected gain:** `+3–8%` decode (`C=1`, `multi.4`, `multi.6`) with `0-ULP` exact parity.
2. **Compressed DSpark Drafter-Only Head (`SVD-Int8` or `Group-32 Int4`)** *(Sources: `knapcio/ds41-fast` `kn_bench.md:72-73`, `PlusTen-AI` `pt_ladder.md:153-154`, `jeff-defuser` `jd_0101`)*
   - **Important checkpoint fact verified on our tree:** Our EXL3 `mul1` `head` is **already 6-bit EXL3 (`K2=12`, ~248 MiB/rank)** — NOT 16-bit BF16! Therefore `jeff-defuser`/`knapcio` **INT8 `CertHead` (`~316 MiB/rank`) is NOT a win for our target `head`** (it's wider than 6-bit EXL3!).
   - **What DOES win:** For the **DSpark drafter head** (`dspark_emit.zig:471`, lossless to target distribution because target verifies), a **Rank-256 Int8 SVD + top-512 rescore** (`~32 MiB/rank`, `knapcio`: `0.063–0.083 ms`, `64/64` Top-1, `99.06%` Top-5, full DSpark `2.20 -> 0.84 ms`) or **`DSPARK_INT4_HEAD`** (`jd_0101`, `~177 MiB/rank`) slashes our `3.178 ms` draft W3 toward `~2.0–2.5 ms` (`+4–8%` C=1 decode).
3. **`PlusTen-AI` Dual-Rail TP=2 RDMA Polish (`rdma_ar.cu`)** *(Source: `PlusTen-AI/Deepseek-V4.1-1214-TP2` `pt_rdma_ar.cu`)*
   - Host-side `seq` (eliminates end-of-kernel grid atomic barrier `finish()`), BlueFlame single-WQE split (`ar_bf_post`), PDL inside `roce_gather.cu`, fused single-kernel AR up to `2 MiB`, and copy-engine/stream-memop + zero-copy receive path for large prefill exchanges (`×2` under load).
   - **Expected gain:** `+2–5%` decode (`~1–3 µs × 80` calls/verify) + faster prefill exchange overlap.
4. **Fused `mHC + post-AR RMSNorm` (`R <= 8`) & `cp.async` mHC Stack Savings + Lossless 12-bit BF16 Mixer Copy** *(Sources: `PlusTen-AI` `pt_ladder.md:40-41,133-135`, `bonellisystems` Wave 5 `w5g_fused_ring.cuh`)*
   - Extend `0129` Direct-RDMA `mhc_cuda` epilogue into downstream `RMSNorm` for `R <= 8` (`-58%` on tiny AR→norm→mixer chain); check whether `mhc` bulk copy inflates CUDA stack limit (`PlusTen-AI` saved `1.2 GiB/node` switching to `cp.async`); lossless 12-bit exponent-window copy for BF16 mHC/mixer weights (`-29%` bytes).
5. **Fast Greedy Draft Chain (`dsv41_draft_chain_search_greedy`) + C=1 Adaptive Depth (`5 -> 7` Instant Promote, Cooldown `2`)** *(Sources: `jeff-defuser` `jd_0102`, `knapcio/ds41-fast` `v0.11.0`/`v0.11.1`)*
   - 32-warp greedy draft chain (`jd_0102`, skips 55-barrier bitonic sort at `T=0`, `-78%` kernel latency, `0-ULP` exact, `0 B` VRAM, emits `margin`/`p1`); pair with `knapcio`-style fast `K=5 -> 7` promotion on full accept + shorter cooldown (`2` steps) + Shared-Gumbel `T>0` PLD bypass.
6. **EXL3 Mid-Regime (`M=17..128`) & Decode Load-Shape Audit** *(Source: `PlusTen-AI` `pt_ladder.md:36-39,47-55`)*
   - Audit our `multi.4`/`multi.6` verify shapes (`R=18..48`) in `exl3_midm.zig`/`dense3.cu`/`x3ld.cu` for DRAM-once weight sharing across row tiles, widest pair/quad loads (448 B warp requests ~230 GB/s vs 224 B ~202 GB/s), 1–2 warp CTAs on tiny grids, and same-input pair fusion (`q/kv`, `gate+up`).
7. **Long-Context (`>=16K–1M`) Prefill & Decode Wins** *(Sources: `bonellisystems` Wave 5 `l2pf.cu`, `PlusTen-AI` `p4612`/`p4619`, `knapcio` `v0.11.1`)*
   - `k+1` sparse KV-page `prefetch.global.L2` ring (`kv_len >= 16384`, `4.06 MiB`, `0-bit diff`);
   - Exact strided-sample / Higham-certified CSA2 prefill indexer pruning (`-33%` to `-65%` at `128K–1M`) + rank-sharded top-k selection (`-48%` staged);
   - Exact 128-row tile alignment on asymmetric prefill splits + boundary-only SWA KV AllGather.

### Tier 2 — Correctness & Production Reliability Ports
- **PR #308** (renumber to `0133`): Strips leaked DSML/tool envelopes under `tool_choice: "none"` (fixes regression from our `0120`).
- **PR #307** (renumber to `0134`): Fixes `tool_grammar.zig:90` `probed()` silent `.deepseek -> .json` fallback + `$defs` hoisting + unanchored regex/property ordering (#303–#305).
- **`PlusTen-AI` 1.0.8 Engram `io_uring` safeguard** (~30 lines in `engram_io.zig`): Resubmit partial SQE submissions on `EAGAIN`/`EBUSY` and bound `drain()` with a 30 s timeout instead of hanging indefinitely.
- **`jeff-defuser` `0108` graph-cache resilience:** Per-key `failed_keys` isolation + `prepareCapture` side-stream drain.
- **PR #309:** Optional `VISION_ADAPTIVE_TOKENS=1` (`--adaptive-tokens`, zero patch conflict).

---

## 2. Per-Source Verdict Table (All 13 Links)
| Source | Lineage / Hardware | Verdict | Key Takeaway |
|---|---|---|---|
| **PR #307** | Upstream MiaAI | **Optional correctness (`0134`)** | Fixes `tool_grammar.zig` `probed()` `.json` fallback + `$defs` + regex (#303–#305); 0 decode perf; collides at `0119`. |
| **PR #308** | Upstream MiaAI | **Adopt correctness (`0133`)** | Fixes DSML leak under `tool_choice: "none"` from our `0120`; 0 decode perf; collides at `0119`. |
| **PR #309** | Upstream MiaAI | **Optional UX** | Opt-in `VISION_ADAPTIVE_TOKENS=1` (`max_rows` resize); 0 decode perf; no conflict. |
| **`jeff-defuser` V1.55** | TensorFold 2× Spark (mixed MXFP4/MUL1) | **High value (selective)** | **Zero-rebuild:** `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1` already in our binary! Port `jd_0102` greedy draft chain, optional `jd_0101` INT4 drafter head & `0108` graph resilience. Skip `CertHead` (`0100/0105/0106`) since our EXL3 `head` is already 6-bit (`K2=12`), and skip `147_0003`/`147_0004`/`x3ld L2` (already in our `0117`/`0117b`). |
| **`PlusTen-AI` TP2** | Clean-room C++/CUDA EXL3 2× Spark | **Top kernel goldmine** | Best 2× Spark EXL3 reference: full `deepseek_v41/` PDL, `rdma_ar.cu` BlueFlame/host-seq/copy-engine, EXL3 mid-regime + 448 B quad loads, 12-bit lossless mixer copy, `cp.async` mHC `-1.2 GiB`, strided-sample prefill indexer pruning, `io_uring` resubmit/30 s timeout. |
| **`knapcio/ds41-fast`** | Clean-room C++/CUDA MXFP4/FP8 4× Spark | **Top algo/DSpark goldmine** | Rank-256 Int8 SVD drafter head (`2.61×` DSpark), C=1 `5->7` instant depth + cooldown `2` + Shared-Gumbel PLD, Higham-certified CSA2 pruning, 128-row tile-aligned prefill split & boundary SWA AG, PDL LMHead/MoE. Skip FP8/MXFP4/TP4-ring kernels. |
| **`mordor-forge`** | TensorFold fork (`Gdetrane` TFQ3 2.56 bpw) | **Zero-rebuild RAM win** | Engine `MALLOC_ARENA_MAX=2` / `MMAP/TRIM=131072` + `NCCL_BUFFSIZE=2097152` + `NCCL_PROTO=Simple` (`+3.25–4.39 GiB` cluster RAM). Note: `overlay/exl3_mul1_k5.cu` is an **offline Viterbi K=5 quantizer**, NOT an inference kernel (we already have `K2=10` `pfdense_k10.cu`/`dense3.cu`). |
| **`0rand`** | TensorFold 2× Spark (`micachi` 2.80 bpw) | **Config/ops confirms** | Independently confirms engine malloc/NCCL trim, `VISION_EMBED_CACHE_MIB=256–512`, `SESSION_DISK=0` option; patches `0114–0118` already in our tree. |
| **`bonellisystems` Wave 5** | Clean-room C++/CUDA Pico v2 4× Spark | **Selective (2 ideas)** | `k+1` sparse KV-page `prefetch.global.L2` ring (`>=16K`, `0-bit diff`), fused `AR+mHC+RMSNorm` (`R<=8`), and `evolve_kernels_gb10.py` cold-L2 + `cuobjdump` zero-spill autotuner pattern. Heed their explicit dead-end bans (`L2_PIN`, `FP8X`, `PF_ATTN_HAD`, `FUSED_AR_MHC_WIDE`). |
| **`joseyarashio`** | `bertholomus/TensorFold` 1017/1214 fork | **Ops/testing only** | Different fork/pack layout; transferable pieces are `vm.swappiness=1`, ABBA verdict/mem-sampler scripts, and NVMe session recall-clobber repro tests. |
| **`trinadin`** | vLLM 0.35 TP=3 (3× Spark) | **Skip** | Thin vLLM config + Python/OS RAM workarounds; zero CUDA kernels. |
| **`ofan`** | Older Pico v2 Docker recipe (4× Spark) | **Skip** | Older snapshot of `bonellisystems` (`b7c3eb5`); `1214` bench is startup-only, throughput is clock-capped `1017`. |
| **`bespokeontology`** | Synthetic C++/CUDA (`WHT128-HLUT4`) | **Skip** | `be_kernels.cu` is naive scalar FP32/FP64 with no Tensor Cores/TMA/SMEM tiling and single-block vocab scan; heavy buzzword framing. |
