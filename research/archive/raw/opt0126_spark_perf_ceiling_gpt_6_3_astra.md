> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Swarm: opt0126_spark_perf_ceiling | Date: 2026-12-20 -->

## 1. Expanded performance opportunities and missing reviews

**The most important finding is that the archived calibration is a scheduling cost model, not a physical roofline measurement.** Some entries are interpolated, others have slot costs subtracted, and the live histogram is from 0125, not 0126. I would prioritize measuring actual data movement and critical-path latency before another kernel rewrite.

Citation prefixes below: `D=docs/research/`, `P=docs/research/profiles/`, `S=/tmp/tf1214-src/zig/src/families/deepseek_v41/`, `K=/tmp/tf1214-src/zig/kernels/cuda/`, `T=/tmp/tf1214-src/zig/src/fabric/tp/`.

### 1.1 Build a per-rank, per-round byte ledger — highest priority

The actual model has 40 layers, hidden width 5120, six routed experts plus one shared, expert width 2304, 384 available experts, 512 selected compressed keys, and two Engram layers (`S/config.zig:56-92`). EXL3 partitions expert width in 128-column units, giving exactly 1152 columns/rank (`S/partition.zig:11-30`).

At the supplied aggregate 2.92 bpw, one full gate/up/down expert shard is nominally `3 × 5120 × 1152 × 2.92/8 = 6.459 MB`. One such expert per layer costs 258.34 MB/rank across the backbone. Seven experts therefore represent **1.808 GB/rank or 6.62 ms** of ideal streaming at R=1, before attention, router, head, metadata, intermediates and KV. This is an estimate, not an exact packing inventory: EXL3 bit widths vary, top-p pruning is enabled, and multiple rows can reuse one expert (`S/block_moe.zig:179-187,242-257`; `K/exl3_block/x3ld_epi.cu:157-175`; `scripts/config.sh:120`).

| R | 0126 verify price | DRAM budget at 273 GB/s | Core TP payload/rank | Ideal 50 GB/s wire time |
|---:|---:|---:|---:|---:|
| 1 | 22.140 ms | 6.044 GB | 0.819 MB | 0.016 ms |
| 3 | 29.484 ms | 8.049 GB | 2.458 MB | 0.049 ms |
| 16 | 63.828 ms | 17.425 GB | 13.107 MB | 0.262 ms |
| 64 | 190.694 ms | 52.059 GB | 52.429 MB | 1.049 ms |

The core exchange calculation is `40 × 2 × 5120 × 2 × R` bytes sent, with equivalent receive, from BF16 partials (`S/block.zig:764-780`). It excludes embedding, Engram, split-KV transfers, protocol overhead and synchronization. Core exchange payload alone consumes approximately 0.074%, 0.167%, 0.411%, 0.550% of aggregate theoretical unidirectional bandwidth averaged over these prices. **This does not establish NIC underperformance.** Eighty dependent exchanges can be latency-bound.

Likewise the R=1 nominal seven-expert stream represents ~81.7 GB/s, 29.9% of theoretical DRAM bandwidth, **not measured total utilization**. Collect per-layer unique expert counts, packed tensor sizes, DRAM read/write sectors, L2 hits, and KV transfer lengths. Each 100 MB of redundant DRAM traffic eliminated is worth 0.366 ms at peak. Target **0.5–1.5 ms/round**, conditional on finding 137–410 MB of avoidable traffic.

### 1.2 Measure X3LD occupancy and prefetch contention together

Four warps per CTA, `NT=8`, and `red[4][16][128]` consume 32,768 bytes plus 132 bytes of auxiliary shared state. Three nominal CTAs consume 98,700 bytes before allocation rounding, close to the supplied 101,376-byte ceiling (`K/exl3_block/x3ld.cu:23`; `K/exl3_block/x3ld_epi.cu:154-176,365-372`). Prior binaries use 149–165 registers/thread without spills, meaning three 128-thread CTAs require 57,216–63,360 raw registers (`D/2026-12-20_opt0124_swarm_fixes_and_validation.md:18-20`). No spills does not mean high occupancy; measure actual residency and eligible warps.

Rank 0 has 136 prefetch tables totaling 1,808.8 MiB of configured windows, paced at 150 GB/s on two CTAs, active through R=16 (`P/2026-12-20_profile_0125_rank0.log:70`). This is not proof all bytes hit DRAM. Sweep `L2PF=0`, baseline 150, 100 and 200 GB/s, then O/F/X masks and `L2PF_O_NO_IX`. Cross only winners against `X3LD_EPI_GU_PD=1/2` and `DN_PD=1/2` (`scripts/config.sh:144-156,547-555,561-568`). Target **0.3–0.8 ms at R=2–4** without reducing larger-window throughput.

### 1.3 Reprice physical buckets and DSpark waste

0125’s histogram has **184/250 rounds at R=2–4**, 21 at R=12, eight at R≥13 (`P/2026-12-20_profile_0125_rank0.log:153`). Optimize frequency-weighted cost, not just R=64. Physical buckets jump from 12 to 16 (`S/rowtab.zig:5`; `S/batch.zig:222,281-282`). Add a measured R=13/14 bucket experimentally, or price additional proposals only when they amortize padding.

0126’s measured draft W3 prices are 3.342/3.893/4.319/4.881 ms for S=1–4, W5 only 3.737/4.838 for S=1–2 (`P/calib-0126-6d3c95f306f274dc.json:101-118`). At S=1, W5 costs only 0.395 ms extra; examine acceptance conditional on width, margin, sampling regime and previous entropy rather than blindly narrowing. Global archived acceptance is 11,433/16,583 = 68.94% (`P/2026-12-20_0126_metrics.txt:62-67`).

Maximum illustrative zero-depth savings, if every event were an independently avoidable 3.342-ms pass, is **0.401 ms/round**; actual savings are smaller with shared passes. A 5-ms improvement across all eight large rounds adds only 0.16 ms averaged over this trace.

### 1.4 Audit KV replication, RoCE proxy, and Engram tail latency

Replicated versus split KV is explicitly 1790 versus 1060 B/token (`S/kv/layout.zig:110-119`). At 1,572,864 tokens, replication adds **1.069 GiB/rank** before secondary allocations. Rank 1’s 0125 worst serving estimate was 5.44 GiB, with 32 graph parts already retained later (`P/2026-12-20_profile_0125_rank1.log:64,115-118`). First compare equal smaller pools, then full capacity under memguard. Instrument actual compact/dedup lengths and dense fallback (`S/kv/split.zig:434-460`).

`ROCE_CPU=15` is configured, not proof of isolation (`.env:31`; `T/roce.zig:368,544-548`). Identify actual CPU capacities, NUMA locality, IRQ placement and server/Engram worker competition. Saving 3–8 µs per exposed exchange yields **0.24–0.64 ms/round**.

Engram already uses `O_DIRECT`, io_uring and 524,288 records/layer; ring setup requests 512 entries then 256 (`P/2026-12-20_profile_0125_rank0.log:102-105`; `S/engram_rows_linux.zig:73-82`). A row is 264 B, not 4 KiB (`S/engram_rows.zig:6-11`). Measure actual merged extents, queue residency, LRU misses and GPU gate waiting—not generic page-cache tuning. Prefill read-ahead remains live under gating (`D/caching/2026-12-20_0125_adjudication_caching_hydrogen.md:45-52`).

### 1.5 Prefill: reduce routed-intermediate traffic first

0126’s 8K/64K prefill regressed 3.6%/1.1% versus stock (`D/2026-12-20_opt0126_adjudication_fixes_and_validation.md:77`). `PF_MOE_BF16_Y=1` halves the routed output tensor element size under explicit eligibility conditions (`S/block_prefill_moe.zig:54-60,104-112`). At 2048 rows × six experts × 5120 columns, a write-plus-read saves nominally **251.7 MB/layer**, up to 10.07 GB across 40 layers if all eligible and DRAM-resident. That is 36.9 ms peak-bandwidth equivalent per 2048-row segment, not a guaranteed saving. Test FP8, router TC, persistent workspace and 4K separately, with logit/needle and RAM gates (`scripts/config.sh:167-181,385-389,523-525,576-578`).

## 2. Where I disagree with current interpretations

- **R=64 is not a raw 190.694-ms measurement.** Wide calibration subtracts slot overhead; reconstruct four-slot timing as `verify[63]+3×slot`: stock **203.134**, 0125 **208.322**, 0126 **206.690 ms**. Thus 0126 recovered 1.632 ms versus 0125 but remains 3.556 ms behind stock. Actual 4+4 timing is 51.945→49.222→49.378 ms. Stock slot is **4.965**, not 4.66 (`P/calib-stock-38b747bc5bd654fd.json:10,66-69`; `P/calib-0125-f008a0bdd41364b3.json:10,66-69`; `P/calib-0126-6d3c95f306f274dc.json:10,66-69`; `S/draft/calib_measure.zig:323-328,397-403`).
- **The 12→13 cliff is partly synthetic.** 0126 greedy is +4.287 ms; sampled S=4 is +13.356 ms, but only R=12 and 16 are timed there; 13–15 are backfilled at 0.15 ms/row (`S/calib_gpu.zig:287-300,453-481`; `P/calib-0126-6d3c95f306f274dc.json:14-18,187-191`).
- **`z0=30` is not necessarily 30 zero-depth rounds.** It increments per eligible ask, while the histogram counts closed rounds (`S/draft/depth.zig:265,473-478,681-698`). Likewise 33,896/31,675 are completed posts, not bytes, reported after peer shutdown (`P/2026-12-20_profile_0125_rank1.log:119-120`).
- **Do not blame the fence or cp8 yet.** Alignment selects cp8; the producer/consumer fences are correctness repairs (`K/deepseek_v41/attn_split.cuh:131-140,446-459`; `D/2026-12-20_opt0126_adjudication_fixes_and_validation.md:16-24`). R=3 increased just 0.050 ms while R=13 improved 1.187 ms. No matched clocks or isolated ablation prove causality.

## 3. Two architecture-specific wildcards

1. **GB10 small-member X3LD specialization:** exploit the existing per-expert member count and 16-row tiles to test smaller scratch reductions for sparsely populated experts. Preserve reduction order and fences; require demonstrated residency/eligible-warp improvement, not presumed occupancy.
2. **Unified-memory-aware KV policy:** retain replicated KV for latency-critical short pools and split KV for long-capacity service, choosing at boot based on measured memory pressure and exchange time. Avoid dynamic migration until the static A/B demonstrates benefit.

## 4. Cheapest decisive tests

1. **Matched thermal/clock and host timing:** run five alternating identical-salt warmed trials with `TF_DSV41_PHASES=1 TF_DSV41_WIN_PROF=1`; separately `TF_DSV41_PHASES=sync`. Record `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -l 1`, CPU capacity and `/proc/interrupts`. Check supported clock controls before considering `-lgc`. Go only for ≥0.3 ms weighted improvement or ≥2% throughput with stable acceptance and p95 (`scripts/config.sh:543-545`; `S/batch_prof.zig:6-12,48-56`; `S/phases.zig:103-123`).
2. **Short matched Nsight capture:** `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none` around warmed replay; then isolated `ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --kernel-name regex:dsv41_x3ld_epi.* --launch-count 10` on a safe replay harness, not a stalled live TP peer. Go if exposed waits exceed 0.5 ms/round, or a dominant kernel shows measured bandwidth/issue headroom and an A/B recovers ≥0.3 ms. Verify profiler support on GB10 first.

**Files inspected:** both validation reports, both adjudications, all three calibration tables, both rank logs, metrics, `.env`, `scripts/config.sh`, and the cited Zig/CUDA sources. Read-only; no SSH or changes. **Confidence: 0.94** on cost-model corrections and geometry; **0.65** on potential savings pending counters. **Next step:** measure real R=12–16 sampled cells and per-rank DRAM/collective bytes in one matched-clock trace before deciding the next patch.
