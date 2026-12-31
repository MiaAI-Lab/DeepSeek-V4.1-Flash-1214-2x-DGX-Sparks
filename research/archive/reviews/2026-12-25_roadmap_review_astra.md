> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Reviewer: openai.gpt-6.3-astra | Target: docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md | Date: 2026-12-25 -->

## Review verdict

**Request changes before publishing as an implementation reference.** The roadmap is a useful hypothesis inventory, but several Tier 1/2 blueprints would produce incorrect code or invalid experiments. I read all 526 lines and checked the four engine trees, recipe, ledger, and calibration artifacts. No files changed.

Below, `R` means `docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md`; engine paths are relative to `engine/zig/` unless noted. `F` = `src/families/deepseek_v41/`, `K` = `kernels/cuda/exl3_block/`.

## 1. Technical accuracy and error audit

### Hardware, baseline and verification (§§1–2)

- **R:18–22,41:** Distinguish theoretical, measured, and speculative claims. Bandwidth division estimates serialized *DRAM* time, not guaranteed wall-clock savings; cache reuse, concurrent traffic and launch occupancy matter. A 16-CTA launch does not necessarily reserve exactly 16 SMs. Permanent CX-7 TLB residency, 1.5 µs cooperative exchange and universally silent SMEM refusal need evidence. Crucially, overlap pieces are **BF16 all-gathers followed by DtoD copies**, not allreduces (`F/block_prefill.zig:81–111`, `F/forward_glue.zig:155–166`). The 256-row minimum applies only when overlap activates. Identify actual backend dispatch per operation before claiming NCCL exclusivity.
- **R:65–92:** Namespace and config traps confirmed (`todo.md:5`, `scripts/config.sh:530–532`); split-cache assignment is `F/batch_graph.zig:175`, not 176. `tools/ab_bench.py:208,244` confirms inconsistent peer settlement. `build/cuda.zig:379` explicitly defines **host-only** tests: they cannot establish CUDA bit parity. `todo.md:27` says rebuilt `#339` DRAFTS=1 parity remains outstanding, contradicting R:120. Separate compile, host-reference, device differential and serving gates. A single boot cannot change driver-loaded kernels or boot flags, including DRAFTS. Reconcile mandatory zero-refusal with WP-19's seven existing refusals.

### Tier 1

- **WP-01 (R:108–125):** Head payload is correctly 248,217,600 bytes per pass. **Counter indexing is wrong**: each 16-row subtile needs `(base_m >> 4)+pass`, i.e. four NB groups at M=64, not two. Z remains `[SK,M,N]`; use absolute row, not independent base allocation. RH is **8**, not 32. Inactive `u` must use valid input pointers before unconditional loads, not merely suppress writes (`eng-lin2/zig/K/lin2.cu:60–68,112–116,203–209,229–252,277–342`). Actual head rejects SK≠1 and supplies no Z (`F/block.zig:589–599`), so exercise generic split-K separately.
- **WP-02 (R:135–148):** Shared K2≈6 is unsupported: summing all 120 shared widths in `F/fixtures/dense-k2.txt:10–495` yields **521,994,240 bytes/rank/pass**, assuming fixture matches loaded kit (`F/partition.zig:14–30`). Recompute from runtime metadata. `cnt` is number of unique experts, **not members**; MT already means total 16-row tiles. Inspect `members[u*maxm+offset]`, preserve negative sentinel, expand `last_sh` too, and remove premature non-last CTA return when processing another tile. Gate/up tickets count mats×SK versus down's live slots (`K/x3ld_epi.cu:125–158,225–239,272–301`). Wrapper is `.gateup`, not `.gate_up` (`F/block_moe.zig:293–309`). Red is 32 KiB for W=4 (`K/x3ld.cu:22`), but aliases weight staging; 2-CTA residency requires register evidence.
- **WP-03 (R:160–179): Fatal falsifier flaw.** `GRAPHS=0` still pads eagerly (`F/batch.zig:1–3,220,236`); DRAFTS=0 cannot generate arbitrary four-window speculative verifies. Add an explicit exact-row driver or temporary buckets. `docs/research/profiles/calib-stock-38b747bc5bd654fd.json:169–173,187–191` shows S3 65.410→76.508 and S4 65.294→78.067; cited S4 belongs to `calib-0135-v2-int4-920feb908aa617df.json:187–191`. `calib-0134-v2.json:169–170` instead has S3 62.177→72.197. Verify interpolation is conditional and clamped (`F/calib_gpu.zig:466–470`); sampled table lookup also falls back (`F/draft/costs.zig:75–82`).
- **WP-04 (R:188–200):** Calibration is per Depth instance, sampled split optional but recipe-enabled (`F/draft/depth.zig:139–173`, `scripts/config.sh:217,493`). `close()` updates aggregate history; actual joint allocation independently ORs sampled at `depth.zig:649–677`. Instrument provenance at `:746–781` before attributing copy contamination. A shared prior cannot guarantee complete history independence.

### Tier 2

- **WP-05:** Missing normalized BF16 output and IDs: 51,304 B/stash row, 127 saved rows, 128 physical ring (~6.26 MiB), not 5 MiB (`F/kv/sess.zig:42,60–71`, `F/forward_types.zig:6–10`). Replay currently owns **one** stash, saves encoder-side rings and regenerates decoder/drafter state (`F/sessions_gpu.zig:155–190`). Keep commits anchor **plus** accepted drafts (`F/batch.zig:352–358`); handle tree paths, pending anchor, alignment and client-retained exact token prefixes. Guard is `own_prefill && prompt_tail == .verify`, not simply replay (`F/target.zig:852–860`).
- **WP-06:** **No 128 MiB saving.** Disk owns 16×8 MiB; DevicePool owns a single grow-to-largest-transfer buffer (~8 MiB typical), synchronizing before and after transfer (`src/sessions/disk.zig:52–54,226–238`, `F/kv/device.zig:186–227`). Waiting immediately before every staging return destroys overlap. Maintain pending-event retirement queue; drain on corruption, cancellation and teardown.
- **WP-07:** Odd EPT rounding makes 90 become 91; unchanged planner supports only 89×4096=364,544 keys (`F/block_index.zig:15–19`). Reindex caps at 16,384 candidates, not full context (`:93–108`). R rows can belong to different slots; group by physical page identity. L20 exchange costs **(512+2048)×8=20 KiB/row**, 1.25 MiB at R64. Preserve scan-order output/counts, not merely sorted set membership (`kernels/cuda/deepseek_v41/topk_cuda.cu:163–227`); test bounded twins, padding and all-prefix ties.
- **WP-08:** 400K→100K short prompt currently **fails eligibility**, not full restore (`src/sessions/store.zig:193–202`). Existing rewind is default-off and reconstructs through `ced.rewindRows`, with image exclusions (`F/sessions_gpu.zig:498–511,617–635`). Per-chunk digests already exist (`src/sessions/disk.zig:282,380`). Marks are not the sole admissible design.
- **WP-09/10:** Fingerprint identical escaped/tokenized representation, prevent cross-window matches and invalidate cursor on swaps (`eng-jsoncopy/zig/src/core/lanes/json_copy.zig:98–104,137–185`). **40, not 61 layers**; eight index sources, four KV sources (`F/config.zig:58,74–82`). Indexing interleaves attention; isolate SLRU first.
- **WP-11:** GU2 requires ≥4096 rows (`F/gm2pf.zig:21–26`), contrary to default 2048 screen. Router TC actually gates at `F/kernels_ops.zig:671`. TP2 has 12 Engram columns/rank, up to 24,576 requests per 2048 rows; admission evaluates unique misses (`F/engram_host.zig:38–39,98–117`, `F/engram_rows_linux.zig:215–227,248–249`).

### Tier 3

**WP-12–19:** Taps span L37–39 (`F/config.zig:99`, `F/block_moe.zig:51–55`); shadow execution must isolate scratch and accepted path, not only token equality. **13B is infeasible with disjoint head shards** (`F/engram_host.zig:98–130`). WP-14 needs measured simultaneous rail traffic; WP-15 requires independent scheduling, not merely SM partitioning. WP-16 needs cluster-valid uniform participation despite inactive experts. WP-17 already advertises no stream synchronization (`eng-grammar/zig/F/grammar_gpu.zig:232–258`); measure staging savings separately. WP-18 must preserve hash/ownership and drain writes before yielding. WP-19 stage parameter is **NSA**, SMEM=`max(NSA×STAGE,EPI)` (`K/x3gm.cu:56–68,311–322`); identify actual refused specializations. `a.y` stores/discards are not weight loads.

## 2. Reference expansions and composite packets

Add executable tables covering: dense grid `(N/128,SK,1)`, block `32WK`, `128WK×min(M,8)×4` reduction bytes, 128 FP32 accumulators/thread, K2 word strides and decode_lane→MMA→finish/store4 order; grouped ticket lifecycle; rowtab six columns (`F/rowtab.zig:5–16`); FP8 comp/index 584/132 B, 1790 B/token replicated versus 1060 split (`F/kv/layout.zig:10–21,116–119`); session ownership transitions and graph capture dependencies. Include runnable commands:

```bash
(cd engine/zig && zig build test-exl3-cuda-host test-sessions test-dsv41-kv test-server-cpu)
python3 -I scripts/test_scripts.py
DRY_RUN=1 ./start.sh
python3 tools/exact.py record --out A.json --streams 8 --drafts on
python3 tools/exact.py record --like A.json --out B.json --streams 8 --drafts on
python3 tools/exact.py compare A.json B.json
python3 tools/ab_bench.py run --label A --out A-bench.json --workloads W1,W2 --peer-shell 'ssh <spark1-ip>'
```

`--drafts` labels only (`tools/exact.py:388–407`). Add exact AOT build/container commands from pinned build manifest; I did not verify an AOT entrypoint.

Composite proposals: **(1)** WP03+04+11C dynamic marginal verify-cost replay using observed bucket/slot/context transitions; **(2)** WP06+08+18 single credit-controlled page pump prioritizing verified prefix extents; **(3)** WP07+10 per-slot score grouping and independently admitted context-index subgraphs.

## 3. Benchmark registry

Require per-rank UTC/run ID, commits, image digest, model/calibration hashes, warmup/order, clock/power/temperature timeseries, driver/toolkit/NCCL, firmware, memory pressure, filesystem/free space, SMART deltas, HCA/GID/MTU/NUMA and retransmit deltas. Capture before/after on both nodes:

```bash
date -u; uname -a; cat /etc/os-release; lscpu; getconf PAGESIZE
free -b; cat /proc/pressure/{cpu,memory,io}; df -B1 /; findmnt /
nvidia-smi -q; nvidia-smi topo -m; nvcc --version; zig version
ibstat; ibv_devinfo -v; rdma link; rdma statistic show; ip -br link
nvme list -o json; nvme id-ctrl /dev/nvme0 -o json
nvme smart-log /dev/nvme0 -o json; iostat -xz 1 10
docker version; docker image inspect --format '{{.Image}} {{.HostConfig.ShmSize}}' "$CONTAINER"
```

Resolve actual NVMe device/interface first; add `ethtool -i/-S`, CUDA device-attribute probe, and allowlisted effective environment only.

**Files inspected:** roadmap, `todo.md`, recipe and benchmark scripts, three calibration JSONs, and cited Zig/CUDA files across fixes4, lin2, jsoncopy and grammar. **Confidence: 0.94** on source contradictions; hardware gains unverified. **Next step:** correct WP01–08 blockers and replace WP03's invalid probe before assigning implementation agents.
