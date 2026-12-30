> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: xai.grok-4.7 | Swarm: opt0131_post_validation | Date: 2026-12-21 -->

The 0129 direct-RDMA path is a real multi-slot win, but the producer still pays a per-row system-scope store that 0130’s greedy cost model then over-drafts. C=1 and `multi.4` are not “noise.”

## 1. Net-new improvements

**1. Replace the fused per-row `st.relaxed.sys.v4` with a graphed bulk copy plus one flag.** This is the leftover R=1..16 tax. Saved profiles, not the brief’s rounded R=2:

| | R=1 | R=2 | R=4 | R=8 | R=16 | draft | slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0128-final` | 21.767 | 27.337 | 33.137 | 42.120 | 59.350 | 3.297 | 6.228 |
| `0129v2` | 21.945 | 27.442 | 33.544 | 43.166 | 60.906 | 3.196 | 5.387 |
| `0130v2-l2exp0` | 21.970 | 27.647 | 33.394 | 42.620 | 60.491 | 3.320 | 5.601 |

The brief’s `0128` R=2 of 26.25 is not in `calib-0128-final-4e7c31dd733b69b3.json:3-18`. The real R=16 gap vs `0128` is +1.141 ms, of which only +0.203 ms is fixed at R=1. The other 0.938 ms over 15 rows is 62.5 µs/row. At `hidden=5120`, `layers=40` (`config.zig:57-58`) a MoE row is 10,240 B, about 37 ns at 273 GB/s. The tax is latency, not bandwidth: about 1.6 µs per MoE layer per extra row.

`0129` v3 hoisted the fence out of the row loop (`x3ld_epi.cu:448-452`) but left the system store inside it (`x3ld_epi.cu:414-424`): every finishing CTA `__syncthreads`, then 16 threads `st.relaxed.sys.global.v4.u32` into host-mapped `roce_send`, on top of the L2 store. `mhc` then `ld.relaxed.sys` of the peer (`mhc_cuda.cu:579-586`). `MOE_DIRECT_RDMA=0` already restored R=8/16 to 42.1/59.45 (`2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md:41`). v3 recovered only 0.42 ms of the 1.56 ms `0129v2` R=16 tax (60.906 → 60.491). Do not revert direct RDMA: slot fell 6.228 → 5.601 and that is the `multi.6` win. On a CUDA graph, a CE/bulk copy of `L.moe` into the registered send buffer plus one `st.release.sys` flag is cheaper than sys-scope epilogue stores. At R≤16 the payload is tiny; the fence-per-CTA path is what shows up in calib.

Small payloads also drop a rail: `wait_hca` is forced to 1 when `padded <= 16384` (`mhc_cuda.cu:490`). R=1 is 10,240 B, so C=1 MoE exchange is single-rail by design. Dual-rail will not fix C=1.

**2. Stop pricing greedy `multi.4` with sampled `V[S,R] − 0.35` under a cap of 15.** `0130` kernels at S=4 got faster, and throughput fell. `verify_multi[3][7]` (S=4, R=8) is 51.146 in `0129v2` and 49.716 in `0130v2`, yet `multi.4` went 139.17 → 133.18 while `0128` was 135.22. `verifyMsFor` (`costs.zig:98-108`) feeds greedy windows the sampled table minus a hardcoded 0.35 ms. That table is far below the old linear formula: S=4 R=8 is 49.7 ms versus `rowsMs(8)+3*slot` ≈ 42.62+16.80 = 59.4 ms. With `TF_DSV41_DRAFT_DEPTH` unset, cost mode raises the cap to `min(block, 15)` (`calib_env.zig:257-260`). Deep drafts look cheap. The phase file’s 21,410 tokens / 11,809 rounds = 1.81 tok/round says most of that width is not accepted. `multi.6` still wins because the old `(S-1)*slot` double-count was worse at S=6 (`costs.zig:74-91`) and five slot-deltas hide a bad depth. `multi.4` does not.

**3. The draft bounce is S=1 device time, not host lookup.** `draft.pass` 4.060 ms versus `draft.wait` 4.057 ms means the Markov chain is about 3 µs (`phases.zig:22-25`, `dspark_gpu_device.zig:131-133`). `draft_narrow` S=1 is +0.124 ms (3.196 → 3.320) while S=4 is flat (4.903 → 4.896). A clock shift would have scaled S=4 too. The only `0130` change on the draft GPU path is non-compact DSpark zero-bounce, hardcoded, no env (`dspark_emit.zig:414-415`, stores into `w.recv.attn` at `325-329`). SuffixIndex cannot move a GPU calib number. Revert that DSpark-only bounce; keep target `kGather` skip. Expect S=1 draft back near 3.20 ms and part of the C=1 gap back.

**4. `engram.wait` 2.501 ms is a host join, and the cache is not hot.** 5,135 calls × 2.501 ms ≈ 12.8 s. Stats in the same report: hits 622,100, waited 2,804,616, misses 1,700,946, reads 5,876,406, 4.53 GB, `gate_failed=0`. Ready-hit rate is 12%. `waited` is the in-flight arm (`engram_rows_linux.zig:271-291`): warm submitted, demand `rows()` blocks, and `arm()` pthread-waits that job before launch (`engram_gate.zig:259-286`). `stage_ms` 377.65 / 4,918 windows = 0.077 ms, so the 2.5 ms is not row-table staging (`batch.zig:243-248`). Warm only covers anchor+2 drafts (`engram_gate.zig:403`) and is a single worker holding `g.lock` across hash plus io_uring (`371-374`, `446-462`). Double-buffer staging so `arm()` never joins the previous settle, issue the full proposed window when the draft tokens are known (before the 37 ms verify, not at draft-end), and pin the decode working set in the new 6.9/6.1 GiB. Do not spend that RAM on `PF_4K` scratch; that already lost 47 tok/s and 2 GiB.

**5. Grammar is a 39 ms host logit round-trip, not a bandwidth problem.** 169 calls, 6,582 ms, 38.948 ms/call. `apply` copies the full rank partition, `stream.synchronize()`, then scalar `maskRow` (`grammar_gpu.zig:208-231`, `108-118`). Vocab is 129,280 (`config.zig:56`), so each rank is about 64,640 f32s, about 258 KB/row. The 39 ms is the verify drain plus a host mask, inside `candidates` (`forward_sample.zig:17-18, 40`). `candidates` 36.936 ms / 2,415 calls is that same greedy sync (`forward_sample.zig:76-77`), not a second algorithm. A device bitmask (the tree already has `grammar_mask.cu`, unused here) removes the full-logit DtoH. It will not move `multi.6`; it will move tool/JSON turns, where `tool_stream` is already the weak cell (68.6 at `L2PF=0` vs 71.3 at 64).

`rowgraphs` `launch_ms` 1,947 / 4,918 = 0.396 ms/window is two graph launches when the program splits (`batch.zig:297-305`). About 1% of a 42 ms window. Leave it until the items above are done. Prefill is not the leftover: 3,316 tok/s at 64k is the record, and `PF_4K=1` was correctly dropped.

C=1 `58.63` vs `0128` `61.0` vs `L2PF=64` `62.03` is three stacked effects, not one regression. R=1 verify is only +0.20 ms. `0129v2` direct-RDMA decode was 60.76, matching `0128`. The `0130` drop tracks S=1 draft +0.12 ms and `L2PF_EXPERTS=0` on an idle bus. Always-on 64 at C=4/6 stays falsified. A slot-count arm is not that experiment.

## 2. Disagreements

**v3 did not repair the R=8/16 tax.** The validation note says the `0129v2` tax was per-row `.sys` atomics and a broken `placeProjCoef` (`validation.md:41`). `placeProjCoef` is back (`block.zig:287-297`), and the fence is outside the loop, but `x3ld_epi.cu:423` is still a per-row sys store. R=16 moved 60.906 → 60.491, not back to 59.35. Treating `0130v2` as “RDMA with the tax fixed” over-claims the patch. The consumer path (no C2C self-read, slot 5.60 ms) is the part to keep.

**`multi.6` 149.64 is not evidence that `multi.4` / C=1 are measurement noise.** The same binary’s S=4 table got faster and `multi.4` lost 6 tok/s against `0129v2`. That is the new greedy pricer (`costs.zig:100-106`) plus cap 15, not run variance. The `0131` verification number in the brief (146.26, peak 149.2) is already 3.4 tok/s under the claimed median, so 151.7 is a peak, not a plateau. `JsonCopy` did not move the aggregate: 173.5 tok/s on a 512-token escaped copy (`lookup.zig:435` only after a suffix miss; cue is only `\n`/`\"`, `json_copy.zig:161-164`; prompt cap 16,384, `json_copy.zig:7,97`; priced with single-slot `bestK`, `lookup.zig:475`). 86.8% acceptance still pays a full verify on the miss.

**`L2PF_EXPERTS=0` as a global default is the wrong summary of a correct A/B.** It is right for C=4/6 bandwidth and for the +2.0/+1.2 GiB headroom. It is wrong for C=1, where the same A/B is +3.4 tok/s and the only cell that beats `0128` decode. The expert prefetcher is already dynamic over `uids` (`l2pf.cu:104-118`). Gate it on active slots, do not delete it and do not turn 64 back on for C=6.

## 3. Wildcards

**GB10 ATS / GPUDirect pull of `L.moe`.** Producer writes normal L2 stores only. The CX7 on the Grace side reads the GPU VA over C2C; `mhc` keeps `v_mine` from `a.g` and `v_peer` from `roce_recv`. One release flag per layer, not 16 sys stores per 128-column tile per row per MoE layer. This is the same coherence domain that made host-mapped `roce_send` possible, used in the expensive direction. Clock-lock stays untouched. Go/no-go is R=16 calib, not a new all-reduce.

**Grace E-core Engram shadow in the freed unified RAM.** 4.53 GB read and a 12% hit rate means the 524,288-record cache (`config.sh:143`) is not the decode working set. A 1–2 GiB pin of the last unique n-gram rows, hashed on an E-core, SQPOLL on a P-core, with two staging generations, removes the launch-thread `pthread_cond_wait` (`engram_gate.zig:320-333`). The GPU gate kernel already spins on `ctl_ready`. The host join is the bug, not the GPU wait (`gate_failed=0`).

## 4. Cheapest falsification tests

**T1, no rebuild: `TF_DSV41_DRAFT_DEPTH=4` vs unset (cap 15) on `multi.4` only, same salt, greedy thinking.** Go if median recovers by ≥3 tok/s toward `0129v2`’s 139.17 without dropping `multi.6` by more than 1 tok/s. No-go if `multi.4` falls further: then the pricer is not over-drafting and the S=4 kernel win is being lost elsewhere. This is the `0130`-specific `multi.4` question. `MOE_DIRECT_RDMA=0` will not answer it; that knob was already shown to hurt decode on `0129v2` (56.31 vs 60.76).

**T2, no rebuild: `TF_DSV41_WIN_PROF=1` for a few hundred decode rounds** (`engram_gate.zig:125,176-178` logs sync / previous-wait / push in µs). Go if previous-round wait or `gated_end` sync is ≥1,000 µs/round: the 2.5 ms is the join, and double-buffer plus earlier warm is the patch. No-go if push dominates and sync+wait are under 300 µs: then `engram.wait` is phase-timer sync double-counting GPU (`phases.zig:92-96`) and the next millisecond is the `x3ld` sys store, not NVMe.

## Findings

- R=16 +1.141 ms vs `0128` is a per-row sys store still inside the epilogue loop: `zig/kernels/cuda/exl3_block/x3ld_epi.cu:414-424` and `:448-452`. Profiles: `docs/research/profiles/calib-0128-final-4e7c31dd733b69b3.json:3-18`, `calib-0129-v2-a0c8c0f39b58af10.json:3-18`, `calib-0130v2-l2exp0-e4822010bfd1e6c6.json:3-18`.
- Draft 3.196 → 3.320 is S=1 only: `dspark_emit.zig:414-415`. Host chain is not on that path: `dspark_gpu_device.zig:131-133`.
- Greedy over-draft: `draft/costs.zig:98-108`, `draft/calib_env.zig:257-260`. S=4 R=8 kernel faster (`calib-0129-v2` 51.146 vs `calib-0130v2-l2exp0` 49.716) while `multi.4` throughput fell.
- Engram join: `engram_gate.zig:259-286`, `engram_rows_linux.zig:271-291`, early cap 3 at `engram_gate.zig:403`.
- Grammar host sync: `grammar_gpu.zig:208-231`. `candidates` is the greedy drain: `forward_sample.zig:17-18`.
- Single-rail small MoE: `mhc_cuda.cu:490`.
- `L2PF_EXPERTS` default 0: `scripts/config.sh:552`. C=1-only arm is not the falsified C=4/6 experiment.

## Files inspected

`scripts/config.sh`, `docs/research/2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md`, the three calib JSONs above, `phases.zig`, `phases_timed.zig`, `forward_sample.zig`, `forward_engram.zig`, `engram_gate.zig`, `engram_gate_fwd.zig`, `engram_rows_linux.zig`, `batch.zig`, `batch_engram.zig`, `grammar_gpu.zig`, `costs.zig`, `depth.zig`, `calib_env.zig`, `lookup.zig`, `json_copy.zig`, `dspark_emit.zig`, `dspark_gpu_device.zig`, `x3ld_epi.cu`, `mhc_cuda.cu`, `l2pf.cu`, `round_graph.zig`, `block.zig`, `config.zig`, `serve_engine.zig`. `ph_0130.json` is not in the repo; phase numbers are taken from the brief and checked against these timers.

**Confidence:** 0.78. The per-row store and the pricing mismatch are direct. The 2.5 ms split between event-sync and io_uring join needs T2.

**Next step:** Run T1 (`DRAFT_DEPTH=4` on `multi.4`) and T2 (`WIN_PROF=1`) before any kernel edit. If T1 goes, fix `verifyMsFor` before touching `x3ld_epi.cu`.
