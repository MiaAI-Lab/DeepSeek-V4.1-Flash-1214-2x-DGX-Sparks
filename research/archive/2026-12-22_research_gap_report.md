> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# Research gap report — `docs/research/` (2026-12-22)

> **Patch numbers here are from before the rebase onto `v1.5.2` (2026-12-22).** In the repo, `0114`–`0118` are now `0119`–`0123` and `0122`–`0147` are `0124`–`0149`; the image in production still carries the old numbers.

**Question:** what research, tests, ideas, experiments, and approaches are missing from `docs/research/`?
**Goal:** the largest possible performance gain on the 2x DGX Spark pair, including out-of-the-box ideas.

## 0. Scope and method

- **Read depth (agreed with the user):** all synthesis documents, the validation receipts, the
  `2026-12-22` repo review, and the newest swarm (`opt0143_prod_workload_frontier`, 7 raw transcripts).
  The older raw transcripts (`opt0122` to `opt0133`, 48 files) were not read; their content is already
  adjudicated in the syntheses.
- **External research:** yes — NVIDIA GB10 documentation, NVIDIA developer forum measurements,
  arXiv work on MoE inference, speculative decoding, KV cache, and serving.
- **Targets (agreed with the user):** decode tok/s, prefill and TTFT, tail latency and p99,
  memory headroom.
- **No GPU time was used. No code was changed. No measurement in this report is mine to claim.**

Evidence labels used below:

| Label | Meaning |
|---|---|
| **[D]** | Stated in a document I read. |
| **[W]** | Stated on the web by a source I fetched. |
| **[C]** | My calculation or inference. Not measured. Must be tested. |

> **Status, 2026-12-22 evening.** Crossed-off rows are tested, fixed or refuted; open rows carry their state. Numbers and
> methods: `2026-12-22_repo_review_and_experiment_plan.md`, sections 7 and 8.

## 1. The size of the gap

Four mining passes classified every idea in the documents that were read.

| Document set | Ideas found | Tested, promoted | Tested, falsified | Proposed, never run | Deferred or blocked |
|---|---|---|---|---|---|
| `opt0126`, `opt0127`, `opt0129`, Exp1/Exp2, `tp2` | about 75 | 14 | 5 | about 45 | 10 |
| `opt0131`, `opt0133`, community audit, `0134`/`0135` | about 180 | most of `0133`–`0135` | about 10 | about 60 | 2 |
| `opt0143` raw transcripts (newest swarm) | 62 solo ideas | 0 | 0 | 53 | 9 |

Read that last row again. **The newest swarm produced 62 new ideas and ran none of them.** Every one of
its proposals is still unmeasured. The swarm also reported at least 9 defects in `tools/ab_bench.py` and 3
scheduler defects in patch `0141`.

Two qualifications on that row:

- The count of 62 comes from one miner reading the seven transcripts. I could not reconcile it with the
  31 solo and rare rows in the carbon synthesis. The two counts use different granularity.
- **The working tree has moved since the documents were written.** `tools/ab_bench.py` has uncommitted
  fixes for several of the named defects (dual-rank NVMe counters, leg-first bootstrap, symmetric A/A
  drift, broken-group reporting, edge-crossing writer pauses), and two new untracked patches exist:
  `0144` charges a prompt's last pass to prompt time, and `0145` makes an admission wait only for the
  writes whose pages it needs. Both patches carry test files. **[D, from the working tree]** The
  documents and the `2026-12-22` review do not mention `0144` or `0145`, so this report treats them as new
  work that still needs a receipt, not as a defect that nobody fixed.

Two structural facts frame everything else:

1. **Production differs from the benchmark.** 62% of decode time is at 128K context or more, 72% is at
   1 to 2 live streams, 95% of requests use thinking, and 79% of prefill time is a short append to a
   cached prompt. The headline benchmark is 6 streams, 37-token prompts, thinking off, temperature 0. **[D]**
2. **No receipt exists for the promoted stack at long context.** The `2026-12-22` review found one
   matched production request above 128K. **[D]**

## 2. Missing measurements (do these before any new kernel)

These are cheap. Each one decides the value of several expensive ideas.

| # | Missing measurement | Cost | What it decides |
|---|---|---|---|
| ~~M1~~ **Answered by phase timing: 90% verify window** | **A hardware profile of one production long-context round** with CUPTI activity records (KERNEL, MEMCPY, RUNTIME, DRIVER, OVERHEAD, SYNCHRONIZATION, MEMORY2) at 128K and 512K, R=1 and R=6. CUPTI works on GB10; only `UNIFIED_MEMORY_COUNTER`, `CONCURRENT_KERNEL`, and `INSTRUCTION_EXECUTION` fail. **[W]** | 1 day, no restart | Whether the round is weight-bound, index-bound, Engram-bound, or launch-bound. Every kernel idea below depends on this. |
| ~~M2~~ **Done: 0.02 ms a decode round; 9-13% of cold reads** | **Engram `engram.wait` split into `sync_ns`, `wait_ns`, `push_ns`.** The counter exists (`phases.zig:14`) and nobody reads it. Live value: `2.063 ms/call` at `ENGRAM_CACHE=1468006` (it was `2.501` before `0132`). The 12.1% hit rate, the 5.88M reads, and the 771 B per 264 B row all come from an older profile at `ENGRAM_CACHE=524288`. **[D]** | 5 min (`TF_DSV41_WIN_PROF=1`) | Whether NVMe Engram is a per-token tax on every round, and how much of the 2.063 ms is real I/O. |
| ~~M3~~ **Done: 96K to 393K, 33.7 to 36.6 ms a round, no step** | **A/B at 128K, 256K, and 512K decode and append.** | one quiet window | Everything promoted since `0122` is unverified where 62% of the time goes. |
| ~~M4~~ **Done: the harness reports them apart, with A/A** | **`ms per round`, `tokens per round`, and TTFT reported separately**, with A-B-B-A and an A/A pair. The current harness cannot detect less than 5% on the 6-stream aggregate and 12% on 1-stream tok/s. **[D]** | 1 to 2 days (harness) | Whether any further promotion is real. |
| ~~M5~~ **Refuted: all 153 cubins are `sm_121a`** | **`cuobjdump` of the Triton AOT cubins.** The >184,320-key fallback is a Triton kernel (`_dtopk`, `block_index.zig:206-232`). Triton 3.5.1 and earlier treat SM 12.1 as SM 8.0. **[W]** **C:** if the cubin carries no SM 12.1 code, the over-184K path is a PTX JIT path, and that alone may explain the long-context step. | minutes | Part of the cause of the context tax: one round is 34.1 ms under 2K, 39.4 ms at 64K to 256K, and 47.5 ms above 512K. **[D]** |
| ~~M6~~ **Done: 2,372 and 2,366 MHz, matched** | **The real SM clock on both Sparks under a 2-hour load.** The README requires matching at 2200 MHz. The docs say the clock lock is "strictly untouched" and also recommend locking it. **[D]** | minutes | All millisecond-level comparisons. |
| ~~M7~~ **Done: 109 Gb/s each, 196 together** | **Both ConnectX-7 logical interfaces, benchmarked concurrently.** A two-Spark measurement gives 92.57 + 92.57 = 185.14 Gb/s when both streams run, and half that when only one interface is used. A degraded link after cable work measured 13.4 Gb/s with zero discards until reboot. **[W]** | minutes | Patch `0142` exists because a rail mismatch already cost a 17-minute outage. **[D]** |
| ~~M8~~ **Settled: `clock64()` is right under CUDA 13.3** | **The CUDA minor version in the container image.** CUDA 13.1 and 13.2 break `%clock64` on SM 12.1 (returns 0, or overflows); CUDA 13.0 is correct. **[W]** Patches `0059`, `0124`, and `0126` use `clock64()` as the bound of a spin wait in `mhc_tail.cuh` and the boundary kernel. **[D]** **C:** on 13.1+ the spin bound is wrong, which can lose a drain or hang. | 1 minute, then a boot self-test | A latent hang in the live stack. |

## 3. Experiments that were proposed and never run

The documents contain about 150 distinct unrun ideas. This is the ranked short list. Each was
classified as "proposed, never run" by a reader who checked for a measurement and found none.

### 3.1 Decode (tok/s)

| Idea | Claimed gain **[D]** | Cost | Where |
|---|---|---|---|
| Programmatic dependent launch in the four kernels that still lack it (`glue`, `router_glue`, `engram_gate`, `lm_head`). `mhc_cuda` and `attn_split` already carry `griddepcontrol` | +3% to +8% decode, exact (forecast for the full set) | small | community audit Tier 1.1 |
| `DraftPlan` 3+3 pricing in `costs.zig` plus `draftChainSearchGreedy` outside `use_tail` | +6 to +10 tok/s at C=6 | low | `opt0133` T2.2 |
| ~~Context-bucketed verify pricing (`draft/costs.zig` has no context term)~~ **Not worth it: choices are within 0.3% of the best** | stops mispricing width-5 drafts at 128K+ | low | `opt0143` `C07` |
| ~~Multi-row index scoring (`_scores_rM`): 6 to 16 query rows share one 64-key FP8 tile~~ **Not worth it: all growth from 96K to 393K is 2.9 ms a round** | cuts index DRAM reads 6x to 12x; index is 84.5 MB at 256K and 169 MB at 512K per rank | new kernel | `opt0143` neon N1 |
| `wo_b` direct exchange for the 42 attention exchanges | 0.2 to 0.4 ms per verify | medium | `opt0133` T3.3 |
| Fused `mHC + RMSNorm + fwht128` for R<=8 | -80 `w.out` DRAM round-trips (`opt0133` T4.1); the separate "-58% on the AR-norm-mixer chain" figure is community audit Tier 1.4 | medium | `opt0133` T4.1, community audit 1.4 |
| `K2=6` burst alignment 256 B to 512 B (hits the 202 GB/s request-rate wall) | +5% to +11% on affected kernels | medium | `opt0133` T3.2 |
| Compile-time `<bool PDL>` templates instead of runtime row gates | restores R=16 and R=48 | low | `opt0133` T2.1 |

Three ideas that older documents list as untested were in fact measured. They are not gaps:

| Idea | Outcome | Receipt |
|---|---|---|
| Drop the `K2==10` filter in `denseGb10Enabled()` | Regressed: draft `+0.091 ms`, R=10 and R=12 `+0.43` to `+0.82 ms`. Reverted | `0128` |
| Move `placeProjCoef` after the direct-RDMA `down` | Shipped: `-0.66 ms` at R=6, `-0.75 ms` at R=16 | `0132` |
| `.gpu` atomics on `roce_state + 3` instead of `.sys` | Shipped: removes 1,600 `.sys` atomics per verify | `0132` |

### 3.2 Prefill and TTFT

| Idea | Claimed gain **[D]** | Cost | Where |
|---|---|---|---|
| ~~Enforce the prefill/decode fair share (port PR #287), then size pieces by pause budget instead of a fixed 512 rows~~ **Done: `0141`, 1,024-row pieces chosen** | touches 22% of decode time; measured upstream: one writer went 6.1 to 27.8 tok/s, three writers went 20.0 to 54.4 in total | small port | repo review experiment 1 |
| ~~Layer-20 streaming select that also emits the 2,048 block maxima~~ **Not worth it: 400K costs 0.25 s more than 200K for 500 new tokens** | removes 43 to 71 sort chains per append | new kernel | `opt0143` `C06` |
| ~~Raise `INDEX_BUDGET_MIB` from 64 to 192-256 and split the decode budget from the prefill price~~ **Tested: no gain at 200K or 400K** | 4x fewer Layer-20 chunks | config | `opt0143` `C08` |
| ~~`TF_DSV41_PIECE_RUNS=1`, `REPLAY_RUNS=1`, `TAIL_JOIN=1` (already built, never enabled)~~ **Tested: 7% on a burst of six, stays off** | batched short prefill | config | `opt0143` `C10` |
| ~~Enable `TF_DSV41_SESSION_DELTA=1` and `SESSION_SKIP_COVERED=1` (engine defaults, flipped off)~~ **Both tested, both stay off** | removes O(T^2) NVMe turn rewrites | config | `opt0143` `C05` |
| ~~Decouple host `Snap` RAM trim from GPU KV eviction; `SESSION_RAM_MIB` 256 to 2048~~ **Dropped: 6.5% of resumes miss RAM** | removes 358 to 895 MB per rank NVMe restore per turn | config plus code | `opt0143` carbon C2 |
| Exact strided-sample indexer pruning for prefill (Higham-certified) | -33% to -65% at 128K to 1M | medium | community audit Tier 1.7 |

### 3.3 Tail latency

| Idea | Claimed gain **[D]** | Cost | Where |
|---|---|---|---|
| ~~Bill a prompt's last pass (`runFinals`) to prefill, not decode~~ **Live in `165b0e41ae61`** | correct fair share | small | `opt0143` `C04`; **patched in the working tree as `0144`, no receipt yet** |
| ~~`settleFor(need)` instead of `settleAll()` on admission~~ **Live in `165b0e41ae61`** | removes the park convoy | medium | `opt0143` `C03`; **patched in the working tree as `0145`, no receipt yet** |
| ~~Fix the `short=512` bypass and the `0 -> 1` round reset in `kv/sched.zig`~~ **Refuted** | correct fair share | small | `opt0143` `C04` |
| ~~Isolate the `mlx5` MSI-X interrupts from the Grace cores that run the wait loops; pin the Engram gate loop to a P-core~~ **Already so: the engine runs on cores 10-19, the card's interrupts on 0-9** | removes 20 to 50 microsecond preemption spikes | zero, no rebuild | `tp2` adjudication; `opt0129` T1-3 |
| ~~Fix the `settleReady` head-of-line block on `pending[0]`~~ **Refuted: one FIFO thread** | removes cross-rank stalls | small | `opt0143` helium H5 |

## 4. Blocked ideas whose blocker is gone, or can be cleared cheaply

| Idea | Named blocker | State now |
|---|---|---|
| `R=18` bucket, greedy `r>=17` verify pricing | "do not unblock until mid-M DRAM-once weight reuse ships" | Tested once in `0134` v1: `R=18` measured `72.06 ms` against `R=16` at `59.77 ms`, and unblocking `r>=17` dropped `multi.6` to `140.62`. Rejected. It has not been re-run since the final `0134` `lin2` reuse shipped. The `+6 to +10 tok/s` forecast is the rejected one, not a live one. |
| 2-half direct exchange (`x3ld_epi.down` to half-polling `mhc_cuda`), the largest claimed per-round win (-1.2 to -2.4 ms) | a standalone `tf-tp-test` microbenchmark | The gate has never been run. It is a tool run, not a build. |
| ~~`0129` v2 and everything built on it~~ **Refuted: the shipped kernel waits for every active HCA** | `mhc_cuda.cu:540` acquires only HCA 0's flag | Still open. `MOE_DIRECT_RDMA=0/1` A/B isolates it with no rebuild. |
| Host-supplied `seq` in split CUDA graphs | epoch aliasing under graph replay | Still open. Needs the eager-versus-captured share measured first. |
| Engram cache expansion | "measure `WIN_PROF` first" | M2 above is that measurement. |
| ~~`KV_SPLIT=1` with a larger pool~~ **Shelved: hardly any waiting left to save** | "never tested at long context or with a full pool" | Repo review experiment 3. Also note the companions default off in the engine and on in `config.sh`, so a bare `TF_DSV41_KV_SPLIT=1` measures the slow path. **[D]** |

## 5. Out-of-the-box ideas that no document contains

I scanned every Markdown file under `docs/research/`, including the raw transcripts, for these terms.
Zero hits for: green context, pipeline parallel, megakernel, lookahead decoding, n-gram draft, prompt
lookup, Medusa, EAGLE, layer skip, IVF, centroid. Two caveats: the stack already has a raw-token n-gram copy
proposer (`draft/lookup.zig`, `COPY_FIRST=1`, "zero-GPU-cost" in the docs), so a plain n-gram drafter is not
new; and the RoCE region is already registered as device-mapped, so the "zero-bounce RDMA" idea is already
live and only its hugepage form (5.6) is open.
The ideas below are therefore new to this project. Each has a ceiling estimate and a cheap way to falsify it.

### 5.1 Spatial SM partitioning with CUDA green contexts

- **Idea:** run prefill on a 16-SM green context and decode on the remaining 32 SMs, instead of time-slicing
  the whole GPU between them. Green contexts need no kernel changes, are supported on compute capability
  12.x, and the minimum partition is 8 SMs. MIG is not supported on GB10. **[W]**
- **Why here:** prefill interference is 22% of decode time (42% including the 12-19 incident). **[D]** A fair
  share fixes order, not concurrency. With 72% of decode time at 1 to 2 streams, most SMs are idle at low
  row counts.
- **Ceiling [C]:** removes prefill stalls from decode completely, but not bandwidth contention. Decode and
  prefill share one 273 GB/s bus (measured 161 to 190 GB/s idle, far lower under load **[W]**), so the gain
  is latency, not throughput. Expect a better p99 and probably no change in aggregate tok/s.
- **Falsify cheaply:** a host-only test with `cuDevSmResourceSplit` on one Spark, measuring the W2 writer
  pause distribution against a 20K prefill. One restart.

### 5.2 A free draft source that the stack does not have yet: the grammar itself

- **What already exists:** a zero-GPU-cost raw-token n-gram proposer in `draft/lookup.zig` under
  `COPY_FIRST=1` (JsonCopy). Receipts: `json_copy 189.1 tok/s`, and the OpenAI `prediction` path at
  `196.4 tok/s` against `95.0` off with zero diffs. **[D]** So "add an n-gram drafter" is not new here.
- **What is missing:** three things that no document proposes.
  (a) Grammar-valid drafts. The stack already builds GPU grammar masks, so the per-step valid token set
  already exists; emit multi-token continuations that are valid by construction and merge them with the
  DSpark tree. Published as "grammar as a drafter", with 1.6x to 3.2x on structured requests. **[W]**
  (b) Copy-draft hits measured on thinking prose at 128K and above. Every JsonCopy receipt is JSON, tool, or
  code traffic; thinking text is 95% of requests. **[D]**
  (c) Drafts seeded from the Engram 4-gram rows, which are already resident on NVMe and in the 1.47M-row
  cache.
- **Why here:** the DSpark drafter costs 3.11 to 5.83 ms per round for a 3- to 6-token draft. **[D]** A
  proposal that the verifier must reject on grammar grounds wastes the whole verify window.
- **Ceiling [C]:** not estimable without a trace. One extra accepted token per 22 to 47 ms round is 3% to 5%.
- **Falsify cheaply:** offline. Replay 200 production turns and count, per round, how many grammar-valid
  continuations and how many raw n-gram continuations of length 3 to 5 match the emitted token. Under 20%,
  drop it. No GPU.

### 5.3 Replay the previous turn's thinking through the same copy drafter

- **Idea:** extend the existing `prediction` / JsonCopy path to thinking text: when a new turn's prompt and
  tool results hash equal to the previous turn's, draft the first N thinking tokens from that trace.
- **Why here:** agent loops repeat reasoning across turns, and the copy drafter is already exact and free.
  It needs no kernel and no model change.
- **Ceiling [C]:** depends entirely on the traffic. Measure the prefix-repeat rate first.
- **Falsify cheaply:** join production logs; count turns whose opening reasoning matches the previous turn's
  prefix at 32 tokens. Pure log work.

### 5.4 Per-expert mixed precision for the cold expert tail

- **Idea:** keep the hot experts at 2.92 bpw and quantize the cold tail to roughly 1.3 to 1.6 bpw, by measured
  per-expert sensitivity. Published as MxMoE and MODE. **[W]**
- **Why here:** the arithmetic is unusually favourable. From `config.zig`: 40 layers, 384 experts, width 2304,
  hidden 5120, top-6 routing, 2.92 bpw. Each rank holds a slice of the expert width
  (`partition.zig:29` `expertShare`), so each rank reads half of every selected expert. **C:** one expert is
  about 12.9 MB, a token selects 6 experts per layer, so a token reads about 3.1 GB of expert weights, or
  1.55 GB per rank, which is about 6.7 ms at 230 GB/s inside a 22 ms R=1 round. The 99 GiB per rank is nearly
  all experts. The live `EXPERT_TOPP=0.85` default may select fewer than 6, which lowers this figure.
- **Two effects:** (1) fewer DRAM bytes per token at low row counts, and (2) freed RAM.
- **RAM arithmetic [C]:** going from 2.92 to about 1.45 bpw saves about 6.4 MB per expert per rank. Reaching
  30 GiB per rank needs about half of all experts in the cold tail while the hot ones stay at 2.92 bpw. The
  KV pool is only 2.62 GiB per rank, so even 5 GiB of freed RAM is a large multiple of the pool. Measure the
  real routing distribution before quoting a total.
- **Cost:** it breaks the stated hard constraint that the stock 2.92 bpw checkpoint is served without
  repacking. That is a decision, not a technical problem.
- **Falsify cheaply:** sensitivity on one layer only. Quantize the 300 coldest experts of one layer, run the
  existing needle and NLL gates. No repack of the live image.

### 5.5 A coarse index tier for the sparse indexer at 128K and above

- **Idea:** the indexer today scans every key and selects an exact top 512, with 8-key candidate block maxima
  as the only coarse structure. Add a centroid tier: about 4,096 centroids over the 128-dimension FP8 keys,
  scan the centroids, then refine inside the chosen clusters. **C:** this turns an O(n) scan into roughly
  O(sqrt(n)) at 512K.
- **Why here:** decode at 128K and above is 62% of decode time, and one round grows from 34.1 ms under 2K to
  39.4 ms at 64K to 256K and 47.5 ms above 512K. **[D]**
- **Cost:** it is not bit-exact, so it needs a quality gate (needle tests, NLL) that no receipt in the corpus has run at long context.
- **Falsify cheaply:** M1 first. If `_scores_b` plus `topk` is under 2.0 ms of the 32K-to-512K growth, drop the idea.

### 5.6 Hugepage regions for the RDMA and NVMe paths

- **What already exists:** the RoCE region is registered as device-mapped host memory on the live path.
  `roce.zig:249-252` calls `cuMemHostRegister(PORTABLE | DEVICEMAP)` and `cuMemHostGetDevicePointer_v2`, and
  the kernel receives `r.dev`-derived slots. The `tp2` carbon report says the same. **[D, from the code]** So
  the "zero-bounce RDMA" idea is done, not open.
- **What is still open:** the same region is deliberately pinned to 4 KiB pages
  (`roce_verbs.zig:45` `prepareRegion`, `MADV_NOHUGEPAGE`), and 4 KiB SMMU or GMMU thrashing is a named
  finding. "MADV_HUGEPAGE / MAP_HUGETLB MR" is listed in `opt0131` as proposed and never run. **[D]** The
  session NVMe path (`kv/device.zig`) still does O_DIRECT to staging to `@memcpy` to HtoD, and its
  zero-bounce form is a separate unrun wildcard.
- **Why here:** GB10 has no GPUDirect RDMA and no GPUDirect Storage, **[W]** so page pinning and C2C access
  are the only levers on the wire path. The exchange is an activation tensor (`w.recv.moe`, `world x n x D`).
- **Falsify cheaply:** a standalone verbs ping-pong at 4 KiB, 16 KiB, and 1 MiB for three buffer kinds
  (4 KiB host, 2 MiB host, 2 MiB device-mapped). No engine change, no restart of production.

### 5.7 Separate the two workloads by context class, not only by fair share

- **Idea:** admission that keeps a 128K+ decode stream out of the same verify window as a 20K prefill, and
  prefers short appends to ride the tail of a long round.
- **Why here:** the 0.8 to 1.0 s append penalty above 128K and the 22% to 42% interference are both
  context-driven; a fixed piece size cannot be right for both.
- **Status:** partly proposed (`opt0143` context-aware pricing, `PREFILL_OLDEST_PCT=25`). The context-class
  admission rule is new.
- **Falsify cheaply:** simulate on production logs with the existing scheduler replay if one exists; otherwise
  fold into the repo review's W2 and W3 workloads.

### 5.8 Ideas that the evidence says to drop

- **Prefill/decode disaggregation across the two nodes.** The link carries about 0.3% of its capacity during
  decode. **[W]** **C:** a 128K KV hand-off is about 234 MB at the live 1,790 B/token, or about 139 MB at
  1,060 B/token with `KV_SPLIT=1`, which is about 10 ms at 185 Gb/s. Feasible, but splitting the stages
  costs each node read-only weight traffic. Not worth an architecture change.
- **Expert parallelism.** Already falsified here at +1.5 to +9.2 ms per round. **[D]** External work agrees:
  on a latency-bound link, maximize TP. **[W]**
- **Pipeline parallelism.** A two-Spark study measured TP=2 ahead of PP=2 in 93 of 96 comparisons. **[W]**
  Nothing local has costed it, and it should stay that way.
- **CPU-side drafting or attention help.** Measured GB10 CPU read bandwidth is about 7.6 GB/s against GPU
  read of 161 to 166 GB/s. **[W]** CPU write is 58 to 66 GB/s, so CPU work here should be write-heavy only
  (session serialization, tokenization, grammar walking).
- **MPS.** A second CUDA process on GB10 can get `CUDA_ERROR_NO_DEVICE` with a 20 to 60 s recovery window. **[W]**
  Green contexts are the safer partitioning tool.

## 6. Static facts that contradict each other and must be settled

| Fact | Version A | Version B |
|---|---|---|
| ~~GPU clock~~ **Settled: both are capped at 2,400 MHz since 2026-12-17** | README: matched `-lgc 0,2200` on both Sparks | Research docs: clock lock "strictly untouched"; `opt0126` also recommends locking as the highest-value zero-cost action |
| ~~`DENSE_PDL` default~~ **Settled by `0136`: both `0`** | engine `true` | `scripts/config.sh` `0` |
| `DSPARK_INT4_HEAD` default **Deliberate: `config.sh` opts in** | engine `false` | `scripts/config.sh` `1` |
| "Direct RDMA" naming | Receipts call `TF_DSV41_MOE_DIRECT_RDMA` a "Direct-RDMA MoE boundary" | It is a kernel-driven RoCE exchange of the expert-output tensor, over host memory that is both device-mapped (`roce.zig:249-252`) and registered with `ibv_reg_mr` (`roce_verbs.zig:274`). GB10 has no GPUDirect RDMA, so this is the only kind possible. Nothing is broken, and the name is the only thing that could mislead |
| ~~`KV_SPLIT` companions~~ **Settled: arms go through `config.sh`** | engine defaults `dedup`/`early` off | `config.sh` sets them on |
| Acceptance `0.52` | receipts | `0126_metrics` shows `0.690`; `0135` shows `0.774` |

The last row matters: one receipt grades the promoted INT4 drafter head as "undetermined", yet it costs
177.5 MiB per rank permanently.

## 7. What this report did not do

- It read no raw transcript older than `opt0143`. Solo ideas from the `opt0122` to `opt0133` swarms that
  never entered a synthesis are therefore not counted here. One miner reports that the outlier section of
  `opt0129_exotic_frontier_combined_hydrogen.md` is partly unreadable with the read tool.
- It ran no GPU test and no build. Every gain figure in sections 3 and 4 is quoted from a document, and
  most of those are estimates, not measurements.
- The GB10 GPUDirect claim rests on NVIDIA forum posts, including staff answers. One other post says the
  `nvidia_peermem` load failure "is not specific to DGX Spark", so the boundary may be a driver and OFED
  install order rather than the silicon. Not verified.
- The measured bandwidth figures (161 to 166 GB/s read, 229 GB/s copy, about 90 GB/s under load) come from
  forum probes with PTX loads. The local documents independently measure 202 GB/s and 230 GB/s for
  224-byte and 448-byte warp requests, so the two bodies of evidence agree in magnitude.
- External papers about DSpark, CSA2, and Engram were read at abstract level only.

## 8. Suggested order of work

1. **Reconcile the working tree with the documents.** Patches `0144` and `0145` and the `ab_bench.py` fixes
   are uncommitted and have no receipt. Write receipts for them, or the next review starts from a stale map.
   Settle the facts in section 6 in the same pass.
2. **M1, M2, M5, M6, M7, M8.** All cheap, all decisive.
3. **The `$0` offline falsifications:** the grammar and n-gram match rate (5.2), the thinking-repeat rate
   (5.3), the production log join for the 0.9 s append penalty, and the CPU replays for the verify pricing
   bugs.
4. **The already-proposed config arms in one restart:** `INDEX_BUDGET_MIB`, `SESSION_RAM_MIB`,
   `SESSION_DELTA`, `SKIP_COVERED`, `PIECE_RUNS`, `KV_SPLIT=1` with its companions.
5. **The rest of the scheduler fix bundle** (`short=512` bypass, the `0 -> 1` round reset, `settleReady`
   ordering), after `0144` and `0145` are receipted.
6. **One indexer kernel**, chosen by M1.
7. **One of the big structural bets** (5.1 green contexts, 5.4 mixed precision, 5.6 hugepage regions),
   chosen by the measurements in step 2.
