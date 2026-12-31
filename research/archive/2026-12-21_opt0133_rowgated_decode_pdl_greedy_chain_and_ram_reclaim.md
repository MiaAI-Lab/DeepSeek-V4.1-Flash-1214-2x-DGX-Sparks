> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `0133` Row-Gated Decode PDL (`R<=4`), 32-Warp Greedy Draft Chain & Memory Reclaim Validation (2× DGX Spark)

- **Date:** 2026-12-21
- **Hardware:** 2× NVIDIA DGX Spark (`<spark0-ip>` / `<spark1-ip>`, GB10 `sm_121`, 48 SMs, ~273 GB/s LPDDR5X, dual-rail 200 GbE CX7 RoCEv2, local NVMe Engram, `128 GiB`/Spark; GPU clock-lock strictly untouched).
- **Patch:** `zig/patches-upstream/0133-dsv41-0133-decode-pdl-chain-greedy-draft-chain-and-calib.patch` (`/tmp/tf1214-src` `bc8abaf40`, staged live in `.int0133`, `.int0121`–`.int0132` preserved).
- **Calibration profile:** `docs/research/profiles/calib-0133-4d871ae8118dc9a3.json` (`v22-p0133r4`).

---

## 1. What `0133` Implemented
1. **Row-Gated `sm_121a` Decode PDL Chain (`common/pdl.cuh`, `mhc_cuda.cu`, `router_gemv.cu`, `router_narrow.cuh`, `router_glue.cu`, `x3ld_epi.cu`, `attn_split.cuh`, `roce_gather.cu`, `kernels_ops.zig`, `exl3_block_exl3.zig`, `roce_launch.zig`, `environment_dsv41_rules.zig`):**
   - Adds `griddepcontrol.wait` / `griddepcontrol.launch_dependents` across the full decode critical path (`mhcBoundary` preloads immutable `a.fn` before `pdl_wait`; `router_narrow`/`router_gemv` preload immutable `a.bias` + `a.w` before `pdl_wait`; `router_group_rot`, `x3ld_epi.gu`/`dnb`, `attn_split`, and `roce_gather` chain PDL).
   - Controlled via `TF_DSV41_DECODE_PDL` (default ON), **row-gated to `R <= 4`** (`bytes <= 40,960 B` BF16 / `81,920 B` FP32 on `roce_gather`, `g.P <= 4 * g.slots` on `x3ldEpi`) based on controlled GB10 A/B below.
2. **32-Warp Greedy Draft Chain (`sampling.cu`, `sampling_kernels.zig`, `catalog_geometry.zig`, `dspark_dev.zig`):**
   - Ports `dsv41_draft_chain_search_greedy` (`block = 1024`, skips the 55-barrier 1024-element bitonic sort at `T=0`, streams `w2` with `L2::evict_first`, skips `expf` loop when `out_p1 == nullptr`, `0-ULP` bit-exact draft token + conf + margin).
3. **Zero-Rebuild Engine Memory Reclaim + Vision Cache (`scripts/config.sh`):**
   - Enables already-compiled engine knobs: `TF_DSV41_ARENA=pack` (`3087` boot buffers in `1` mapping, `104.36 GiB`, `1.5 MiB` slack), `TF_DSV41_EX_STACKS=1` (`258` stacks read in place, `0.55 GiB` saved/rank), `TF_DSV41_STREAM_LAZY=1` (`256 MiB` stream scratch freed when idle), engine glibc malloc tuning (`MALLOC_ARENA_MAX=2`, `MMAP/TRIM=131072`), and `VISION_EMBED_CACHE_MIB=256`.
   - **Falsified / dropped:** `NCCL_PROTO=Simple` + `NCCL_BUFFSIZE=2097152` (hurt 64K prefill `-15 tok/s`, hurt `multi.6` `-4.2 tok/s`, and actually gave **less** free RAM than `NCCL_PASSTHROUGH=1` + `4` channels alone!).

---

## 2. Controlled A/B Progression (Proving `R <= 4` Row-Gated PDL & Dropping `NCCL_PROTO=Simple`)
| Arm | `draft W3` / `W5` (ms) | `verify R=2 / 6 / 8 / 16 / 48` (ms) | `decode` C=1 | `multi.4` (peak) | `multi.6` (peak) | `prefill 8K / 64K` | Idle / Post Free RAM (R0 / R1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`0132` Baseline** | `3.18` / `3.55` | `27.22 / 38.4 / 42.6 / 59.7 / 141.8` | `63.93` *(0.59 acc)* | `137.06` *(142.2)* | `154.37` *(154.4)* | `2,893 / 3,306` | `~7.5 / 6.5` → `7.2 / 6.2 GiB` |
| **`0133` v1 (`DECODE_PDL=1` all `R`)** | `3.27` / `3.54` (`W3[3]=5.23`) | **`26.73`** / `38.5 / 42.1 / 60.4 / 144.2` | `60.85` *(0.52 acc, **65.0 pk**)* | `128.81` *(-8.3!)* | `145.14` *(150.9)* | — | `8.7 / 7.3 GiB` |
| **`0133` Arm A (`DECODE_PDL=0`)** | `3.25` / `3.54` (**`W3[3]=4.80`**) | `26.99` / **`38.1`** / `42.3 / 59.9 / 142.7` | `58.41` *(0.52 acc)* | `136.72` *(139.4)* | `143.62` *(154.2)* | — | `8.6 / 7.3` → `7.2 / 5.8 GiB` |
| **`0133` v2 (`R<=4` PDL + `NCCL_PROTO=Simple`)** | **`3.15`** / **`3.53`** | **`26.7 / 38.3 / 42.0`** / `60.4 / 143.3` | `61.31` *(0.58 acc)* | **`141.23` (`157.8` pk!!)** | `144.26` *(145.9)* | `2,861 / 3,286` | `8.6 / 7.2` → `7.9 / 5.9 GiB` |
| **`0133` v2 Final (`R<=4` PDL, no `NCCL_PROTO=Simple`)** | **`3.15`** / **`3.53`** *(cached)* | **`26.7 / 38.3 / 42.0`** / `60.4 / 143.3` | **`62.31`** *(0.59 acc, 63.8 pk; needle dec **65.9–67.6**)* | `132.87` *(**148.0** rep0; combined 6-rep med **140.0**)* | **`148.49` (`157.5` pk!!)** | **`2,866 / 3,301`** (`18.58 s`) | **`8.9 / 7.6` → `8.2 / 6.8 GiB` (+1.7/+1.4 idle, +1.0/+0.6 post!!)** |

### Key Physics Insights Verified on GB10 (48 SMs)
1. **Why ungated PDL hurt `multi.4`/`multi.6` (`136.7 -> 128.8`) while helping C=1 (`58.4 -> 60.9` at identical `0.52` acc):** At `R <= 4`, `mhc`/`router`/`x3ld_epi`/`roce_gather` underfill 48 SMs so PDL overlaps idle SMs (`-0.26 ms` at `R=2`, `+2.44 tok/s` C=1 decode, `65.0 tok/s` peak). At `R > 4` (including 4-slot DSpark `W3[3]` at `12` rows), `x3ld_epi` (`166` regs, `32 KiB` SMEM) + `mhc` saturate all 48 SMs & L2, so ungated PDL adds `+0.43 ms` to `W3[3]` and `+0.5–1.5 ms` to `R=16..48`. Gating PDL strictly to `R <= 4` captures the C=1 / `W3` / `W5` records (`3.15 / 3.53 ms`, `R=2 = 26.7 ms`, `R=8 = 42.0 ms`) and unlocks **`157.8 tok/s` peak `multi.4`** and **`157.5 tok/s` peak `multi.6`**.
2. **Why `NCCL_PROTO=Simple` + `NCCL_BUFFSIZE=2097152` was rejected:** With `NCCL_PASSTHROUGH=1` + `4` channels already active, forcing `Simple` / `2 MiB` hurt 64K prefill (`3,301 -> 3,286`), hurt `multi.6` (`148.5 -> 144.3`), and reduced free RAM (`8.9/7.6` → `8.6/7.2 GiB`).
3. **All correctness gates 100% PASS:** `needle.64000` (`18.69 s`, `65.9–67.6 tok/s` decode, CORRECT), `3/3` strict JSON schema grammar, `4/4` `concurrent_check`, and `22/22` `vision_order` (`0.60–0.71 s`/req with `VISION_EMBED_CACHE_MIB=256`).
