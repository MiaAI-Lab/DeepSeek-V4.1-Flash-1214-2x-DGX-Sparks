> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Reviewer: anthropic.claude-opus-5-6 | Target: docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md | Date: 2026-12-25 -->

# Adversarial review: `2026-12-25_unexplored_performance_frontier_roadmap.md`

**Verdict: do not merge as a reference yet.** WP-03 Part B, WP-08 and WP-13B rest on wrong mechanisms. WP-02, 05, 06, 07 and 11B need changed maths or gates. This was a static review: I ran no builds, tests or GPU probes.

Path shorthand:
- `R:` is the roadmap.
- `F/` is `engine/zig/`, and `F/D/` is `F/src/families/deepseek_v41/`.
- `L/` is `engine/zig/`.

## 1. Technical accuracy and errors

### Blockers

1. **WP-03 Part B cannot test its hypothesis (`R:176`).**
   - `F/D/batch.zig:220` pads rows with `bucketRows` before graph lookup, so `GRAPHS=0` still runs R=13 and R=14 at 16 rows. The likely result is a false NO-GO.
   - `DRAFTS=0` with C=4 should also give about 4 rows, not 12–16 (inference: one row per stream).
   - Fix: add the bucket in a throwaway build, then calibrate `V[4,13..16]` directly.

2. **WP-03 Part A uses the wrong curve (`R:175`).**
   - `62.77, 65.84, 68.91, 71.98, 75.05` is a straight line, not a bucket-14 curve.
   - With buckets 12/14/16 and the existing 0.15 ms back-fill (`F/D/calib_gpu.zig:466-475`), it should be about `62.77, 68.76, 68.91, 74.90, 75.05`.
   - The proposed curve flatters R=13 by about 2.9 ms and R=15 by about 2.9 ms.

3. **WP-08's premise is false (`R:299`).**
   - `F/src/sessions/store.zig:201` rejects an NVMe entry that has more pages than the prompt. A 400K file with a 100K prompt is therefore refused by this path, not restored and cut.
   - The real cost is re-prefilling from whatever shorter entry exists, or from zero.
   - The path also needs `TF_DSV41_SESSION_REWIND`, which defaults off (`F/D/sessions_gpu.zig:45,501`). `scripts/config.sh` never sets it.
   - Rewind already replays 2,672 rows (`F/D/ced.zig:139-140`), so a checkpoint mark is not the only valid design.
   - Per-chunk digests already exist (`F/src/sessions/disk.zig:380`), which answers the open question at `R:307`.

4. **WP-13B cannot hit (`R:399`).**
   - Ranks own disjoint hash-column row ranges (`F/D/engram_tables.zig:22-38`), and rows outside a rank's range are errors (`F/D/engram_rows_linux.zig:201`).
   - A peer's LRU therefore never holds the missing row. Delete it, or redesign it around duplicated shards.

### Major corrections

5. **WP-02 understates shared-expert bytes by about half (`R:135`).**
   - Shared experts are mostly K2=12, with some at 10 (`F/D/fixtures/dense-k2.txt:152-154,166-168,390-392`), not about 6. Bits per weight are `K2/2`.
   - One K2=12 layer is `3×5120×2304×6/8/2 = 13.27 MB/rank`, or about 0.5 GB per pass over 40 layers.
   - The ceiling is therefore about 0.5 GB saved at M=32 or 48, and about 1 GB at M=64. That assumes no L2 reuse between row tiles, which must be measured.

6. **WP-02 will probably spill as specified.**
   - The kernels use `__launch_bounds__(128, 3)` (`L/kernels/cuda/exl3_block/x3ld_epi.cu:333-340`). That allows about 170 registers per thread, assuming 64K registers per SM.
   - `acc[2][8][2][4]` alone takes 128, before load rings, addresses and decode state.
   - Specify a separate MINB=2 instance and measure the occupancy loss.
   - The ticket index, `arrivals = gridDim.y / MT` and the host ticket size (`L/src/families/deepseek_v41/block_moe.zig:295-296`) must all change together.

7. **WP-01's counter contract is wrong (`R:117`).**
   - Counters are indexed per 16-row tile, so M=64 needs `4 × N/128`, not `2 × N/128`.
   - Copy `pass_idx = (base_m >> 4) + pass` from `L/kernels/cuda/exl3_block/lin2.cu:113,157`.
   - Z needs no per-pass offset if it keeps the full-M stride (`lin2.cu:150`).
   - Production decode requires SK=1 (`F/D/block.zig:595`), so only SK>1 tests would expose this bug.
   - The head byte arithmetic (248.2 MB) is correct.

8. **WP-06's RAM saving is wrong (`R:234`).**
   - `p.staging` is sized to one call (`F/D/kv/device.zig:186-194`). On the NVMe path that is at most one 8 MiB chunk (`F/src/sessions/disk.zig:54,389-395`).
   - The 128 MiB pool is `d.staging`, which the plan keeps and pins. Expect about 8 MiB saved, not 128.
   - Buffers are allocated lazily (`F/src/sessions/lanes.zig:52`), so registering at init makes the full pool resident immediately.
   - The `MemAvailable +128 MiB` gate at `R:247` would reject a working patch.

9. **WP-07's traffic model is overstated.**
   - Eight layers have indexers, but only L2, L8, L14 and L20 score densely. Later ones reindex at most 16,384 candidates (`F/D/config.zig:75-82`, `F/D/block_index.zig:91-97`).
   - At 200K context, L20 is about 26 MB per row and L2/8/14 are about 13 MB each.
   - The launch grid puts rows on x (`block_index.zig:118`), so neighbouring CTAs may share key tiles through L2. "16× redundant LPDDR reads" is unproven; measure DRAM bytes before crediting 7C.

10. **WP-07B's limit is off.**
    - `topkPlan` forces an odd entry count (`block_index.zig:18`), so MAXEPT=90 admits only 89, or 364,544 keys. A 368,640-key request becomes 91 and falls back.
    - MAXEPT=91 fits: `512×91×2 + 3,232 = 96,416 B`, covering 372,736 keys.

11. **WP-11B's row maths is wrong (`R:365`).**
    - There are `(4−1)×8 = 24` columns per token (`F/D/engram_host.zig:39`), about 12 per rank. A 2,048-row batch has up to 24,576 references per layer, not 16K.
    - A limit of 256 would also stop caching decode batches above about 21 fully unique rows.
    - Gate on request class (prefill or decode), not size.

12. **WP-04 targets the wrong line.** `close()` (`F/D/draft/depth.zig:450-473`) records round economics. The batch-wide sampled switch that sets draft depth is `depth.zig:649-677`, and width selection has another at `:364-394`. All three need the change.

13. **WP-05's exactness gate may be unattainable.**
    - It demands bit equality with cold re-prefill, but decode and prefill use different kernels and row shapes. The session tags already keep exact-path turn entries apart (`F/D/ced.zig:14-17`).
    - Compare with uninterrupted decode first, and report cold-prefill drift separately.
    - All five stash roles must be saved, not just the streams (`ced.zig:133-134`).

14. **WP-19C is largely implemented.** `x3ld` weight loads already use `evict_first` (`L/kernels/cuda/exl3_block/x3ld.cu:24,59`), as do the dense loads in `F/kernels/cuda/exl3_block/linear.cu:86`.

### Minor corrections

- "61-layer body" (`R:343`) should be 40 backbone layers (`F/D/config.zig:58`) plus three DSpark layers. `todo.md:46` repeats the error.
- `config.zig:84-86` for expert shape should be `:57,68,70`. `config.zig:90` for index layers should be `:76`.
- `lin2.cu:338,460-462` for `map_shared_rank` should be `:469,471`.
- WP-10 omits the 512 and 1,024 context sub-buckets (`F/D/graphs.zig:89-96`).
- WP-15 should state that explicit unequal splits use `cuDevSmResourceSplit`, while `cuDevSmResourceSplitByCount` makes equal groups ([NVIDIA driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html)). PyTorch's wrapper requires driver 13.1+ ([PyTorch](http://docs.pytorch.org/docs/main/generated/torch.cuda.green_contexts.SMPartition.html)). Probe the 16/32 split before planning around it.

**Confirmed:** the `config.sh:530-532` forced defaults, the 1 MiB mailbox setting (`:549`), the `PF_WS_SHARE` no-op (`F/D/forward_prefill.zig:179-181`), and the missing `peer_shell` at `tools/ab_bench.py:244`.

## 2. Expansions needed

**EXL3 and kernel contract table**

| Item | Contract to document |
|---|---|
| Tile | 16×16 weights, `4×K2` uint32 words, `K2/2` bits per weight |
| Strips layout | `[N/128, K/16, 8, 4×K2]` int32 (`L/src/cuda/exl3_block_dense.zig:458`) |
| `linear2` | grid `{N/128, SK, 1}`, block `WK×32`, SMEM `WK×min(M,8)×512 B` |
| Split-K | Z `[SK, M, N]`; counters `[ceil(M/16), N/128]`, zero between launches |
| `x3ld_epi` | 4 warps, 32,768 B `red`; gate/up grid x=column block, z=expert; down swaps them (`x3ld_epi.cu:125-131`) |
| Ordering | ascending-k MMA, then warp sum in order, split sum, Hadamard/scale, store |

**State layout table.** Give shape, dtype, owner, commit point and rollback rule for:
- KV pages, SWA rings and compression carries.
- `s.ced.x [128, 4D]` and `s.ced.out [128, D]`, both BF16.
- `s.ced.pre` and `s.ced.post [128, 4]`, and `s.ced.comb [128, 16]`, all FP32 (`F/D/block_prefill.zig:397-399`).
- Engram rows: 256 E4M3 bytes plus 8 scales (`F/D/engram_rows.zig:8`).

**Call graphs to add**
- Decode: `Batch.runRows → bucketRows → program → stageEngram → launch → keep`.
- Restore: `Sessions.find → Store.findInside → Disk.readFile → drain → DevicePool.write → publish`.
- Drafting: `chooseRows → Depth joint allocation → allocateWindows → verifyMsFor`.

**Proposed structs (new, not existing code)**

```zig
const SlotCal = struct { copy: Calibration, dspark: Calibration, rounds: u32 };
const StagingSlot = struct { bytes: []align(4096) u8, ev: cuda.Event, in_flight: bool };
```

`Calibration` owns heap slices (`F/D/draft/calib.zig:35-47`), so `SlotCal` needs explicit init, reset and deinit.

**Commands.** Run these from the engine root, where `build.zig` lives, not from `zig/`:

```bash
cd /tmp/dsv41-up/eng-lin2
zig build test-exl3-cuda-host
zig build test-sessions
zig build test-dsv41-kv
zig build test-kv-pool
zig build test-dsv41-env-host
zig build test-server-cpu
```

- `test-exl3-cuda-host` is described as "without a GPU" (`F/build/cuda.zig:379` minus the `zig/` prefix, i.e. `eng-fixes4/zig/build/cuda.zig:379`). It cannot prove 0 ULP kernel output, so WP-01 and WP-02 need a named on-device parity test.
- The recipe image builds with `-Dsm=121` (`zig/Dockerfile:103-113`), while the roadmap says `sm_121a`. State which units need the `a` target.
- List the exact step that runs `cost_table_test.zig`. I found its import (`F/D/draft/draft.zig:46`), but not its build step.
- Engine `AGENTS.md` requires an ATC claim check, `--local` unless the human agrees to public check-ins, and a pre-PR check. Add this to §2.3.

**Failure playbooks**

| Symptom | First checks |
|---|---|
| Kernel refused | static plus dynamic SMEM, then opt-in size |
| Parity drift | first differing layer, MMA order, FMA pairing, stale counters |
| Hang after restore | leaked staging slot, unrecorded event, rank verdict mismatch |
| Slower despite fewer bytes | registers, CTAs per SM, L2 hits |
| Only one rank slow | link state, NVMe free space, clocks, Engram wait |

## 3. Missing packets and synergies

1. **Unified 32-row weight-pass pipeline (WP-01 + WP-02).** Dense lanes already reuse weights to M=64 (`L/src/cuda/exl3_block_dense.zig:438`). Finish the head and shared experts, then recalibrate R=24, 32, 48 and 64 once. Gate on measured DRAM bytes as well as latency. Otherwise the scheduler keeps pricing the old kernels.

2. **Rewind-aware partial restore (corrected WP-08 + WP-06).** Allow oversized NVMe entries, read only pages below the split, and reuse the 2,672-row replay. Batch those reads through event-tracked staging. Test corrupt chunks, image spans, delta-file chains and rank disagreement. This removes re-prefill work, a larger prize than trimming a full restore.

3. **Bucket-aware joint allocator (WP-03 + WP-04).** Price the physical bucket and compare depth choices at its edges, with sampled and greedy windows priced separately. First replay whether avoiding R=13 captures most of the gain without adding a graph bucket.

## 4. `BENCHMARK_REGISTRY.md`

The file is not referenced in `docs/` yet. Existing calibration metadata records shape, time and method, but no driver, firmware or thermal state (`calib-0135-v2-int4-920feb908aa617df.json:195-213`).

**Required fields, per rank**
- **Identity:** run ID, UTC time, arm and order, host alias, rank, engine SHA, patch-set hash, image digest, model and Engram revisions.
- **Platform:** product, BIOS, OS build, kernel, driver, CUDA, `nvcc`, container runtime.
- **GPU:** VBIOS, clocks, power, temperature and throttle reasons, before, during and after.
- **Memory:** `MemAvailable`, swap, hugepages, display carveout.
- **NVMe:** model, firmware, temperature, wear, free space, filesystem, last trim, bytes written.
- **Fabric:** HCA, firmware, port state, rate, MTU, GID, error-counter deltas, NCCL and RoCE settings.
- **Workload:** full environment, calibration hash, warmup order, salt, context, concurrency, sampling, drafts, repetitions, raw output path.

**Capture on both Sparks**

```bash
date -u +%FT%TZ; uname -a; cat /etc/os-release
sudo dmidecode -t system -t bios
nvidia-smi -q
nvidia-smi --query-gpu=timestamp,name,driver_version,vbios_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv
free -b; grep -E 'MemAvailable|Swap|Huge' /proc/meminfo
lsblk -o NAME,MODEL,REV,SIZE,FSTYPE,MOUNTPOINTS; df -B1 /
sudo nvme list -o json; sudo nvme smart-log /dev/nvme0 -o json
systemctl status fstrim.timer --no-pager; cat /proc/diskstats
ibstat; ibv_devinfo -v; rdma link show; ip -d link
for d in /sys/class/infiniband/*; do echo "$d"; grep -H . "$d"/ports/*/{counters,hw_counters}/* 2>/dev/null; done
docker version; docker image inspect "$IMAGE"
docker exec "$CONTAINER_NAME" env | grep -E '^(TF_|NCCL_|MALLOC_)' | sort
docker exec "$CONTAINER_NAME" /usr/local/cuda/bin/nvcc --version
```

Confirm the NVMe device name and that the serving image includes `nvcc`. Redact serials, GUIDs, MAC addresses and credentials. GB10 may report some `nvidia-smi` fields as `N/A`; store that literally.

**Comparability rules**
- Mark runs non-comparable if firmware, driver, image, calibration or link rate differs, unless that is the variable under test.
- Reject runs with throttling, new link errors, foreign requests or unsettled NVMe writes on either rank.
- Run a fixed control workload weekly, and compare changes against that week's control.

## Handoff

**Files inspected:** the full roadmap; relevant sections of `todo.md`, `scripts/config.sh`, `scripts/nodes.sh`, `tools/ab_bench.py`, `zig/Dockerfile` and one calibration profile; and the cited engine files. `eng-jsoncopy` and `eng-grammar` got spot checks only. I did not independently verify historical benchmark results, PR status or hardware bandwidth figures.

**Confidence:** 0.9 on the source-level blockers; 0.65 on register, L2 and performance predictions.

**Next step for the parent:** correct WP-03, WP-08 and WP-13B first, then fix the WP-01, WP-02 and WP-06 contracts before any agent starts them.