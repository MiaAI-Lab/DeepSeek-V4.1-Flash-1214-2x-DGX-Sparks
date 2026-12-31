> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `0129` (v1–v3) + `0130v2` Direct-RDMA, Post-Swarm & TensorPop Validation (2× DGX Spark)

- **Date:** 2026-12-21
- **Hardware:** 2× NVIDIA DGX Spark (`<spark0-ip>` / `<spark1-ip>`, GB10 `sm_121`, 48 SMs, `101,376 B` SMEM, ~273 GB/s LPDDR5X, Grace 10P+10E CPU, dual-rail 200 GbE CX7 RoCEv2, local NVMe Engram, `128 GiB`/Spark; GPU clock-lock strictly untouched).
- **Serving Shape:** `PORT=8000`, `PARALLEL=6`, `POOL_TOKENS=1572864`, `KV_SPLIT=0`, `VISION_ON_WORKER=1`, `GRAPHS_MAX=48`, `LIN2_CLUSTER=0`, `PF_OVERLAP=2`, `PF_OVERLAP_SITE=1`, `PF_WS_SHARE=1`, `NCCL_PASSTHROUGH=1`, `NCCL_MIN_NCHANNELS=4`, `NCCL_MAX_NCHANNELS=4`.
- **Staged Dir / Rollback:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0130` (preserving `.int0121`, `.int0127`, `.int0128`, `.int0129` intact).
- **Patches:**
  - `zig/patches-upstream/0129-dsv41-0129-moe-direct-rdma-x3ld-mhc-zero-bounce-kgather.patch` (`0129` v3, `/tmp/tf1214-src` `38a97c4d1`)
  - `zig/patches-upstream/0130-dsv41-0130-costs-c6-greedy-l2pf-experts-dspark-zero-bounce.patch` (`0130v2`, `/tmp/tf1214-src` `7607d5a66`)
  - `zig/patches-upstream/0131-dsv41-0131-json-copy-shadow-lookup-proposer.patch` (`0131`, `/tmp/tf1214-src` `c75b3b4c6`)

---

## 1. What Shipped in `0129` v3 & `0130v2`

### `0129` v3 — Direct-RDMA `x3ld_epi.down → mhc_cuda` + Zero-Bounce `kGather`
- **Direct-RDMA MoE boundary (`TF_DSV41_MOE_DIRECT_RDMA`, default `1`, session-compatible via env atomic rather than `block.Options`):**
  - `x3ld_epi.cu` reuses dead `red` SMEM (`256 B`) for coalesced 16-B `uint4` stores into both GPU-L2 `a.out` (`L.moe`) and host-mapped `roce_send[slot]` (`st.relaxed.sys.global.v4.u32`), hoists arrival counting outside `for (i)` with a single `fence.acq_rel.sys` + `atom.acq_rel.sys` per CTA, and rings `roce_ctrl[4+slot] = padded` / `roce_ctrl[0] = seq`.
  - `mhc_cuda.cu` + `mhc_tail.cuh`: CTA `(0,0)` polls active `roce_flags` (`0..wait_hca-1`) and wakes follower CTAs via local GPU L2 `roce_state[3]` (with bounded follower timeout/abort handling); every follower CTA then acquires **all** `0..wait_hca-1` HCA flags via `ld.acquire.sys`, reads `v_mine` from GPU-L2 `a.g` (`L.moe`, 3D `[1, n, D]` view, zero C2C self-reads) via `ld_plain` and `v_peer` from `roce_recv` via coherent `ld.relaxed.sys.global.v4.u32` (fixing `0129` v1's non-coherent `ld.global.nc` bug), sums Rank 0 + Rank 1 in exact FP32 order, and retires `roce_state[3]=0`, `roce_state[0]=seq`, `roce_ctrl[8]=seq` on the last CTA.
  - Restored `block.zig:placeProjCoef` / `lateCoef` matchers for `tf_dsv41_x3ld_epi_v1.down` (`direct_rdma=true`) and added `!direct_moe` split-graph guard in `round_graph.zig`.
- **Zero-bounce `kGather`:** `mailbox_ce.cuh` skips local copy when `dst_mine == a.in + off`; `block_attn.zig` + `block.zig` write backbone `wo_b` directly into `w.recv.attn[rank]` when `world == 2 and r1 and format != .release_fp8 and lora == null`.

### `0130v2` — Post-Swarm Winners & `TensorPop-1017` Transfers
- **Greedy `verify_multi` + C5/C6 slot slope (`draft/costs.zig`):** Routes `is_sampled == false` (`windows >= 2, rows <= 16`) through measured `verify_multi - 0.35 ms` and extrapolates `S > 4` (`C=5, 6`) from the measured `S=3→4` marginal slot slope rather than reverting to linear `(S-1)*slot`.
- **Non-compact DSpark `zeroBounceAttn` (`dspark_emit.zig`):** Extends zero-bounce `wo_b -> w.recv.attn[rank]` to non-compact BF16 DSpark attention blocks.
- **Dynamic routed-expert L2 prefetch (`l2pf.cu` `dsv41_l2pf_experts_ptrs_bulk`, `TF_DSV41_L2PF_EXPERTS`):** Compiled & wired over `uids`/`ucount` + `tp_g`/`tp_u`; A/B tested `64 KiB` vs `0` (see §3 — defaulted to `0` in `scripts/config.sh` for optimal C=4/C=6 bandwidth & RAM headroom, opt-in `=64` for C=1 decode/tool workloads).
- **Transfers from `https://github.com/unpopulist/TensorPop-2xDGX-Sparks-DS4.1-Flash-1017.git` (`7cb8670`):**
  - `SuffixIndex` (`dsv41/draft/lookup.zig`) + `SuffixLookup` (`core/lanes/proposer.zig`): O(1) saturated verbatim-copy cursor lock-on (`tryCursor`) + `max_index_tail = 65536` (preserving `pred_sep` prediction prefix) + `max_scan = 256`.
  - `core/lanes/stream.zig`: raised `loop_max_period` `8 -> 32` for broader phrase-loop detection when `LOOP_GUARD=1`.
  - Verified already present/surpassed in `1214`: `io_uring` Engram + raw FP8 record cache + dedup/sort, tokenizer `memo.zig`, 4× unrolled `ld_relaxed_sys_v4` + `OWN_EARLY` in `mailbox_common.cuh`/`mailbox_ce.cuh`, and `L2PF` + PDL.
- **Zero-rebuild NCCL optimization (`scripts/config.sh`):** Promoted `NCCL_PASSTHROUGH=1`, `NCCL_MIN_NCHANNELS=4`, `NCCL_MAX_NCHANNELS=4` (freed **`+0.9–1.2 GiB` RAM on Rank 1** with record 64K prefill/needle speed).

---

## 2. Diagnostic A/B & Falsification Receipts

### Phase A — `MOE_DIRECT_RDMA=0` vs. `1` + `NCCL_PASSTHROUGH=1` (Same `0129` v2 Binary)
- **`NCCL_PASSTHROUGH=1 + 4ch`:** Post-bench Rank 1 free RAM rose **`4.6 -> 5.5 GiB` (`+0.9 GiB`)**; `needle.64000` held `18.60 s` (`3,299.1 tok/s`, CORRECT).
- **`MOE_DIRECT_RDMA=0` vs. `1`:**
  - `draft`: `3.301 -> 3.196 ms` (`-0.105 ms`), `slot`: `6.11 -> 5.39 ms` (`-0.72 ms`), `multi.6`: `146.80 -> 149.17 tok/s` (`+2.37 tok/s`), `decode`: `56.31 -> 60.76 tok/s`.
  - `MOE_DIRECT_RDMA=0` restored `R=8/16 = 42.1/59.45 ms`, confirming `0129` v2's `R=8..16` calib tax came from per-row `.sys` atomics & broken `placeProjCoef` (repaired in `0129` v3).
  - **Greedy `thinking=True` SHA check:** Running 10 consecutive reps with `MOE_DIRECT_RDMA=0` STILL cycled among 3 exact repeating SHAs (`fcba2c5e20b1` ×5, `138f6dc447e6` ×2, `823d2e1cd81f` ×2) matching exact `drafted` counts (`221` vs `218`) as global `q_ema` shifted draft width `W` (1-ULP tie at char 156 across `R` buckets), proving no RDMA corruption race.

### `TF_DSV41_L2PF_EXPERTS=64` vs. `0` A/B (Same `0130v2` Binary)
| Metric | `0130v2` (`L2PF_EXPERTS=64`) | **`0130v2` (`L2PF_EXPERTS=0`, default)** | Verdict |
|---|---:|---:|---|
| `verify R=1 / 3 / 4 / 16` | `22.04 / 30.08 / 33.64 / 60.29 ms` | **`21.97 / 29.90 / 33.39`** / `60.49 ms` | `0` faster on `R=1..4` |
| `multi.6` median (peak) | `146.31` (`150.5`) tok/s | **`149.64` (`151.7` ALL-TIME RECORD!)** | **`0` wins (`+3.33 tok/s`)** |
| `multi.4` median (peak) | `132.00` (`140.2`) tok/s | **`133.18` (`141.1`)** tok/s | **`0` wins (`+1.18 tok/s`)** |
| `decode.tok_s` / `tool_stream` | **`62.03`** / **`71.3` tok/s** | `58.63` / `68.6` tok/s | `64` helps C=1 only |
| Post-bench free RAM (R0 / R1) | `5.1 / 4.8 GiB` | **`7.5 / 6.2 GiB`** | **`0` wins (`+2.4/+1.4 GiB`)** |

---

## 3. Final End-to-End Scorecard (`0130v2` vs. `0128` Final vs. Stock)
| Benchmark (`salt=p0base0127`) | Stock (`int0121`) | `0128` Final (`dda623bc3637`) | **`0130v2` (`L2PF_EXPERTS=0` / `64`)** |
|---|---:|---:|---:|
| **`multi.6` aggregate** | — | `145.73` (peak `148.3`) | **`149.64 tok/s` (peak `151.7` — ALL-TIME RECORD)** |
| **`multi.4` aggregate** | `123.1` | `135.22` (peak `137.1`) | `133.18` (peak `141.1`; `0129v2`: `139.17`) |
| **`decode.tok_s` (C=1)** | `59.1` | `61.0` | `58.63` (`62.03` w/ `L2PF_EXPERTS=64`) |
| **`prefill.8000`** | `2,695` | `2,897.1 tok/s` (`2.65 s`) | **`2,897.9 tok/s` (`2.65 s` — ALL-TIME RECORD)** |
| **`prefill.64000`** | `2,974` | `3,274.0 tok/s` (`18.74 s`) | **`3,316.1 tok/s` (`18.50 s` — `+42 tok/s`)** |
| **`needle.64000`** | — | `18.80 s` (`3,262.9`, CORRECT) | **`18.56 s` (`3,307.1`, CORRECT, `0.75` acc — RECORD)** |
| **`tool_stream`** | — | `69.1 tok/s` | **`71.3 tok/s`** (`68.6` w/ `L2PF_EXPERTS=0`) |
| **`prompt_reuse 9900`** | — | `98%` (`3.8 s -> 0.6 s`, `6.3×`) | **`98%` (`4.3 s -> 0.6 s`, `7.2×`)** |
| **Correctness Gates** | PASS | `4/4` conc, Anthropic OK, `22/22` vis, marks OK | **100% PASS** (`4/4` conc, Anthropic OK, `22/22` vis, `Red/Beta 8,688/9,605`, `Green/Alpha 7,488/9,605`, `spec` acc `72.2%`, `kv_pool` waiting `0`) |
| **Post-Bench Free RAM (R0/R1)** | — | `5.5 / 5.0 GiB` | **`7.5 / 6.2 GiB` (`+2.0 / +1.2 GiB` headroom!)** |

- **Saved profiles:** `docs/research/profiles/calib-0130v2-238f1d9098ca2005.json` (`L2PF_EXPERTS=64`), `docs/research/profiles/calib-0130v2-l2exp0-e4822010bfd1e6c6.json` (`L2PF_EXPERTS=0`).

---

## 4. `0131` (`JsonCopy` Wired into `dsv41/draft/lookup.zig`) & `PF_4K=1` Falsification

### `0131` — Lazy JSON-Escaped Shadow Copy Index (`0 B` VRAM)
- Wired `core/lanes/json_copy.zig` (`JsonCopy`) through `Proposers.set_codec` (`lane_rounds.zig`, `lane_stream.zig`, `serve_engine.zig`) into `dsv41/draft/lookup.zig` (preserving `pred_sep` prediction offset, activating lazily on `\n`/`\"` cues, priced via `bestK`, silence-tracked via `json.observe`).
- **Live JSON-escaped code-copy benchmark (512 tokens, `T=0.0`, `enable_thinking=False`):** **`165.2 tok/s`** (`3.63 s` wall, `55` rounds = **`9.3 tokens/round`**, `456 / 538 = 84.8%` acceptance, `has_escaped_nl=True`) — **`2.7×` normal single-stream decode speed**!
- All 7 correctness gates remained 100% green (`concurrent_check 4/4`, `anthropiccheck OK`, `vision_order 22/22`, `session_marks_check OK`, `prompt_reuse 9900` `98%` `3.8s -> 0.6s`, `needle.64000` CORRECT, `/metrics` `72.3%` spec acceptance).

### `PF_4K=1` (`PREFILL_ROWS=4096`) — Cleanly Falsified & Dropped
- Compiled all 143 `PF_4K=1` Triton AOT cubins (`+9` variants including `_kv_store RING=8192`) and tested end-to-end on both Sparks:
  - `prefill.64000`: `3,269.4 tok/s` (`18.75 s`) vs. `PF_4K=0`'s **`3,316.1 tok/s` (`18.50 s`, `+47 tok/s` faster at 2K)**
  - `needle.64000`: `18.63 s` (`3,295.4`) vs. `PF_4K=0`'s **`18.56 s` (`3,307.1`)**
  - `multi.6`: `146.83 tok/s` vs. `PF_4K=0`'s **`149.64 tok/s` (peak `151.7`)**
  - Post-suite RAM: `5.2 / 4.6 GiB` (`845 MiB` swap on R1!) vs. `PF_4K=0`'s **`7.5 / 6.2 GiB` (`54 MiB` swap)**
- **Decision:** Keep `PF_4K=0` (`2048`-row prefill pieces); `PF_OVERLAP=2 + PF_OVERLAP_SITE=1 + PF_WS_SHARE=1` already saturates GB10 at 2K without the `+2 GiB` scratchpad tax.
