> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# `opt0122_0123_spark` Swarm Synthesis (`8/8` Completed Models)

**Scope & Panel:** Synthesis of all 8 completed independent transcripts (`google.gemini-4-carbon`, `google.gemini-4-hydrogen`, `google.gemini-4-neon`, `google.gemini-helium`, `xai.grok-4.7`, `openai.gpt-6.1-terra`, `openai.gpt-6.2-sol`, `openai.gpt-6.3-astra`) reviewing DeepSeek-V4.1-Flash-1214 on 2× DGX Spark GB10 (`sm_121`, dual-rail 200 GbE CX7 RoCEv2, `0122`/`0123` + `261ff8521`..`becbe196f`). Slot 6 (`bedrock.amazon-ergo-1.0`) was unavailable and not substituted; all counts are out of `8`.

---

## 1. Major Cross-Model Agreements (`5–8/8`)

1. **7 refused `dsv41_x3gm::gm_kernel` symbols are pre-existing Hopper `GM_GU3` tiles, NOT a `0123` `x3gm3` regression (`8/8`: all models).**
   - The logged symbols decode to v1 `x3gm.cu:314` (`GM_GU3`, `MATS=2, XM=2, MTL=1, NG=16, KS=4, NSA=3`, `gu_tiles[3] = {1,16,4,3,4}`) across `gm_k2s = {3,4,5,6,7,8,10}` (`/tmp/tf1214-src/zig/src/cuda/exl3_block_x3gm.zig:14-18,29-39`; `/tmp/tf1214-src/zig/kernels/cuda/exl3_block/x3gm.cu:56-68`).
   - Exact dynamic SMEM is `3 * (32768 + 1024 * K2) = 107,520..129,024 B` + `528 B` static, exceeding GB10's `101,376 B` cap (`exl3_block_exl3.zig:216-218`). Prefill uses `GM_V2=1, GM_V3=1` (`scripts/config.sh:177-178`, `block_prefill_moe.zig:122-150`); `x3gm3.cu` (`gm3_kernel`) is unaffected.

2. **`calibConfigId()` hashes raw `Process.get` env strings, ignoring compiled default flips and binary/fatbin digests (`8/8`: all models).**
   - `/tmp/tf1214-src/zig/src/families/deepseek_v41/serve_engine.zig:238-335` and `draft/calib_env.zig:160-169` hash `"dsv41-calib-v13-p0070\x00"` plus `env.Process.get` only when set.
   - Because `.env` omits `TF_DSV41_DENSE_PDL`, `TF_DSV41_ATTN_SPLIT_SWA_ROWS`, and `TF_DSV41_X3LD_EPI_PD` (`scripts/config.sh:536,562`), `--opt` silently reused `calib-zig-38b747bc5bd654fd.json` (`22.519 / 65.367 / 3.234 ms`), confounding DSpark depth pricing (`0.58 -> 0.54` acceptance shift) and kernel ablations.

3. **`bench.py` `rep 0 != rep 1` is intentional (`salt-rep`), so stock `rep 0 != rep 1` is NOT non-determinism, while matched-rep (`f0ead5d2-0`) stock-vs-opt greedy divergence at chars 255/329 remains unexplained by prompt salt (`8/8`: all models).**
   - `tools/bench.py:192-201` appends `f"{c.salt}-{rep}"` (and `f"{c.salt}-m{n}-{rep}-{i}"` at `:214`), making `rep 0` and `rep 1` distinct prompts. Same-rep stock-vs-opt pairs (`f0ead5d2-0` vs `f0ead5d2-0`) ran identical prompts yet diverged at char 329/255, while `--opt` matched `2/2` internally on fresh prompts.

4. **71K joiner `-23.7%` speedup (`35.5s -> 27.1s`, gap p50 `12ms -> 4ms`) is NOT standalone prefill kernel acceleration (`8/8`: all models).**
   - Standalone `prefill.64000` was flat (`2971.8 -> 2965.3 tok/s`). The 71K joiner (`PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `scripts/config.sh:131-132`; `0119` patch `:242-264`) interleaves ~139 decode/RoCE/session-cache transitions, reflecting `ce198b5cb` RoCE proxy CPU relief (`roce.zig:371-399`, `roce_verbs.zig:606-635,725-733`), `5ee90e52b` `topk` pass-2 removal (`topk_cuda.cu:196-205`), or session/cache/scheduler state rather than `x3gm3` math.

5. **`ce198b5cb` `__nanosleep(64)` inside `wait_flag`/`wait_flag_shared` + dual-rail CX7 completion polling is a primary `sm_121` tail-latency wildcard (`8/8`: all models).**
   - `/tmp/tf1214-src/zig/src/fabric/tp/mailbox_common.cuh:374-431` enters `__nanosleep(64)` immediately after a single failed `ld_acquire_sys(flag)` check (`v0 != seq`), interacting with `TF_TP_ROCE_STAGGER_NS=150` (`mailbox_ce.cuh:438-441`, `scripts/config.sh:509`) and `roce_verbs.zig:728-732` `needsReap()` across ~96–240 TP collectives/round.

6. **`0122` `preIngest` (`before_sample_sync`) + `takeDevice` `top_k` gating explains `+23.5%` C1 / `+12.2%` C4 `top_k=20` and why `T=0` greedy saw none of `0122`'s overlap (`7/8`: `carbon`, `hydrogen`, `neon`, `helium`, `grok`, `sol`, `astra`; `terra` flags `preIngest` cancellation separately).**
   - `before_sample_sync` is installed/called only on the nucleus path (`sampling_gpu.zig:451-453`, `dspark_slots.zig:356-358`, `dspark_slots_device.zig:112-128`), absent from `Forward.greedy` (`forward_sample.zig:41-74`), where `tryLaunch` stalls synchronously on `ingestRound` (`dspark_slots_device.zig:261`).

7. **`0122` changed sampled nucleus (`dsv41_ds_nuc64_chunk`) from FP64 `exp()` to FP32 `expf()` + `-88.0f` cutoff — breaking bit-exactness on sampled (`T>0`) paths, though NOT executed on `T=0` greedy (`7/8`: `hydrogen`, `neon`, `helium`, `grok`, `terra`, `sol`, `astra`).**
   - `/tmp/tf1214-src/zig/kernels/cuda/deepseek_v41/sampling.cu:2993-3005` (`diff:546-566`); greedy drafts bypass this sum (`sampling.cu:204-207,3020-3027`).

8. **`ATTN_SPLIT_SWA_ROWS` (`2 -> 6`) affects ONLY `n=3..6` rows on SWA-only layers (`L0, L1`), leaving `C=1` untouched while targeting `C=4` (`7/8`: `carbon`, `hydrogen`, `neon`, `helium`, `grok`, `terra`, `astra`; `sol` notes `3–6` row scope and requests row-matched isolation).**
   - `block_index.zig:61-67`, `block_attn.zig:371-378`, `config.zig:66,72-74` (`compress_ratios == 0` and `window = 128` on only `L0, L1`; DSpark `40..42` uses `DRAFT_ATTN_SPLIT_ROWS=2`).

9. **Ephemeral `relaunch.py` bind-mounts bypass `memguard`, `image_hash()`, and `start.sh` lifecycle on a tight-RAM host (`4.81–5.3 GiB` free on Rank 1 with `VISION_ON_WORKER=1`), requiring full recipe packaging & AOT/contract gates (`5/8`: `carbon`, `hydrogen`, `neon`, `terra`, `sol`).**
   - `scripts/config.sh:81-89,298-303`, `start.sh:333-351`, `.env:39`.

---

## 2. Sharp Disagreements & Fault Lines

| Topic | Camp A | Camp B / C | Underlying `path:line` & Clash | Direct Source Spot-Check Adjudication |
| :--- | :--- | :--- | :--- | :--- |
| **`dense3.cu:283` `pdl_trigger()` placement** | **`hydrogen`**: Claims premature `pdl_trigger()` creates a live **RAW race** on `L.qa`/`L.wo_b.xh`, blaming it for greedy drift. | **`carbon`, `neon`, `helium`**: No RAW race; causes **SM + L2/LPDDR5X contention** with `Z` reduction/`L2PF=1`. **`grok`, `terra`, `sol`, `astra`**: Scheduling/toggle risk. | `dense3.cu:256-283,312-405`; `x3seg.cu:342-355,466`; `qmm_frag.cuh:89-98`; `block_attn.zig:258-262,404-408`. Clash over CUDA `griddepcontrol.wait` semantics. | **Camp A's RAW race is DISPROVED; Camp B's contention is VERIFIED.** `x3seg.cu:343` (`seg_rot_in_kernel`) calls `pdl_wait()` on line 1 before `load4_act` (`:355`); `dense3.cu:257` calls `pdl_wait()` before `load_a` (`:259`); `qmm_frag.cuh:91` emits `griddepcontrol.wait` + `"memory"`, blocking consumer reads until primary exit. Early `pdl_trigger()` at `:283` *does* launch `wo_b` `load_group` (`:256`) early, creating SM/L2 contention. (`swaStore` at `block_attn.zig:259` forks to `side` stream, outside same-stream PDL.) |
| **`dense3.cu:93-103` `take_split` (`K2=10,12`) negative `rsh`** | **`grok`**: Claims `rsh = 64 - n - bo` goes **negative** for `K2=10` when `bo > 24`, corrupting `__funnelshift_r` and causing `T=0` drift. | **`carbon`, `helium`**: Assert `pair_frags` (`dense3.cu:43-156`) is strictly bit-exact for `K2 ∈ {4,6,8,10,12}` with `rsh ∈ [0,24]`. | `dense3.cu:93-104,565-594`. Clash over reachable values of `bo = (idx * 4 * K2) & 31`. | **Camp A is DISPROVED; Camp B is MATHEMATICALLY VERIFIED.** At `dense3.cu:97-99`, `n = 4*K2`. For `K2=10` (`n=40`), `p = idx*40`, so `bo = p & 31 = (idx*8) & 31 ∈ {0,8,16,24}` (`bo > 24` is unreachable), giving `rsh ∈ {0,8,16,24}`. For `K2=12` (`n=48`), `bo ∈ {0,16}`, giving `rsh ∈ {0,16}`. Odd `K2` are not instantiated (`dense3.cu:565-594`). |
| **Root cause of same-salt (`f0ead5d2`) greedy SHA drift** | **`carbon`**: Blames **`SESSIONS=1` RAM prefix caching** (`Opt fresh` warmed 16-tok `DECODE_PROMPT` -> FP16 KV vs Stock FP8 `PF_DENSE_FP8=1`). | **`neon`, `helium`, `terra`, `sol`, `astra`**: Suspect **plain `*tk = 0`/ticket-reset sync edits**, removed `"memory"` clobbers, or `DENSE_PDL`/`SWA` shape dispatch. (**`hydrogen`**: `DENSE_PDL` RAW; **`grok`**: `take_split`.) | `sessions_gpu.zig:25-43`; `attn_split.cuh:980-986`; `mhc_cuda.cu:337-360`; `mhc_tail.cuh:434-436`; `x3ld_epi.cu:275,314`. | **Open empirical split.** `dense3` arithmetic/shifts and `sampling.cu` `expf` are ruled out for `T=0`. Both `SESSIONS=1` prefix-hit (`carbon`) and ticket-reset/sync memory ordering under graph replay (`neon`/`terra`/`sol`/`astra`) remain live hypotheses. |
| **Removal of `: "memory"` on `ld_evict_last32` (`cp_async.cuh:46`)** | **`grok`**: Safe—`griddepcontrol.wait` (`qmm_frag.cuh:89-91`) retains `"memory"`, preventing hoisting above `pdl_wait()`. | **`neon`, `helium`, `terra`**: Flag `: "memory"` removal (`cp_async.cuh:46`, `glue.cu:163,177,195`, `x3seg.cu:1440,1454`) as reordering risk. | `opt0122_0123_combined.diff:37-46`; `qmm_frag.cuh:89-93`. | **Verified (`qmm_frag.cuh:91`):** `grid_wait()` keeps `::: "memory"`, protecting `pdl_wait` boundaries (`grok` right on `pdl_wait`), though intra-kernel reordering in `glue.cu`/`x3seg.cu` still justifies replay verification. |
| **Flat C1 `ms/round` (`30.76`) & `C=4` dip (`152.6 -> 148.6 tok/s`)** | **`grok`, `sol`**: **No cancelled C1 win**—`30.76` is inside stock's `30.52–30.87` band; C1 `-3.3%` tok/s comes from `+3.2%` more rounds (`281.5 -> 290.5`), not slower rounds. | **`carbon`, `hydrogen`, `neon`, `helium`**: Genuine `0123`/`topk` gains were masked/cancelled by `gu_pd=2` spills, `DENSE_PDL=1`, `SWA_ROWS=6`, and `__nanosleep(64)`. | `findings.md:78-107,127-129`; `block_moe.zig:297-305`; `block_index.zig:61-67`; `mailbox_common.cuh:386`. | Both hold pieces: `0122` didn't touch greedy (`30.76` matches stock `ms/r`), and `sol`'s round-count math (`281.5 -> 290.5`) explains C1 `tok/s`; `C=4` (`n=3..6`) regressions (`SWA_ROWS=6`, `gu_pd=2`, `DENSE_PDL=1`, `__nanosleep`) require ablation. |
| **`ATTN_SPLIT_SWA_ROWS=6` (`L0/L1` `P=4`) overhead** | **`carbon`, `hydrogen`, `neon`**: `P=4` adds `st_peer` + `cl_arrive`/`cl_wait` (`48` CTAs saturating SMs) and recomputes K/`QK^T` **4×** over 128 keys. | **`astra`**: Notes `merge_direct_swa` (`attn_split.cuh:949-962`) **skips** `a.po`/global `a.ticket` on SWA-only layers, creating a genuine `P=1` vs `P=4` crossover (plus `MHC_PROJ_MIN_ROWS=6`). | `attn_split.cuh:208-237,896-907,949-962`; `scripts/config.sh:603-604`. | **Verified (`attn_split.cuh:896-961`):** Both mechanisms occur—lines `896-907` execute DSMEM `st_peer` + `cl_arrive`/`cl_wait` + 4× `QK^T`, and lines `949-961` take `merge_direct_swa` skipping `a.po`/`a.ticket`. |
| **Zero-rebuild toggleability of `TF_DSV41_X3LD_EPI_PD`** | **`carbon`, `grok`, `terra`**: Warn `TF_DSV41_X3LD_EPI_PD` is **not** forwarded by `scripts/config.sh:440-615`. | **`neon`, `helium`**: List `-e TF_DSV41_X3LD_EPI_PD=1` as a zero-rebuild container env ablation. | `scripts/config.sh:435-615`. | **Verified (`scripts/config.sh:435-615`):** `TF_DSV41_X3LD_EPI_PD` is absent from `config.sh` forwarding—`.env` edits silently do nothing; only direct `docker run -e` / `relaunch.py` injection reaches the binary. |

---

## 3. Solo (`1/8`) & Rare (`2–3/8`) Unique Differences / Outliers

1. **`[1/8 — astra] VERIFIED CORRECTNESS BUG: Double-application of `draft_temp_scale` in `dspark_slots_device.zig:378, 447`.**
   - `lanes.zig:554` already builds `asks` via `dspark.Params.ofScaled` (`dspark.zig:70-75`), multiplying `s.temperature * scale`. Yet `0122` (`diff:1870-1889`) multiplies `a.params.temperature * x.draft_temp_scale` **again** in `takeDevice` (`dspark_slots_device.zig:378`, rejecting valid pending launches against `sampling_gpu.zig:668`'s single-scaled `si.temperature * x.draft_temp_scale` and incrementing `device_dropped`) and in `devLaunchRound` (`dspark_slots_device.zig:447`, running ordinary full proposals at `T * scale^2`, e.g. `0.49` instead of `0.70` when `scale=0.7`). *(Spot-checked & confirmed in source; inactive at default `scale=1.0`.)*

2. **`[1/8 — carbon]` `all_gb10` (`denseGb10Enabled`) dead-code heuristic on `2.92 bpw` (`block.zig:498-516`, `exl3_block_dense.zig:20`).**
   - `all_gb10` rejects any fused group containing `k2 != 10` (except MTP `k2 == 8`). On the `2.92 bpw` checkpoint (`K2 = 4, 6, 8`), groups fall back to Hopper-sized `dense.plan` (`blocks = 192`, launching `SK=8, WK=4` = 256 CTAs on 48 SMs for `wo_a`).

3. **`[1/8 — carbon]` Redundant `kx_dense` RoCE exchanges on `SHORT_IDX_SKIP=1` layers (`block_attn.zig:297-305`, `block_prefetch.zig:12-18`).**
   - When `end <= idx_ratio * 512` (`<=1024` on `L2,L8,L14`; `<=512` on `L20..L36`), `iota_vis` skips the indexer, yet `block_attn.zig:304-305` still exchanges full `n * 512 * 584 B` (~`14.3 MiB/round` at `n=6`) instead of caching prefix rows in `w.kx.recv` and sending only `n` new rows (`<= 3.5 KiB` inline RDMA at `mailbox_ce.cuh:428`).

4. **`[1/8 — carbon]` `Depth.reset` leaks `Depth.cal`/`Depth.agg` confidence histograms across runs (`draft/depth.zig:139-144,195`) + stale `dsv41_pending_1.zig:4-21` (`later_pending = true` pre-`0123` `120–168` reg counts).**

5. **`[3/8 — carbon, helium, grok]` Missing `before_sample_sync` (`preIngest`) hook in `Forward.greedy` (`forward_sample.zig:41-74`, `dspark_slots.zig:356-358`, `batch_target.zig:44`).**
   - `carbon` pinpoints `forward_sample.zig:46` to recover ~`1.1–1.6 ms/round` on `T=0` by overlapping taps ingestion with LM head + RoCE `allGather`.

6. **`[3/8 — neon, sol, terra]` `preIngest` per-slot vs single-boolean cancellation & multi-segment gap (`dspark_slots_device.zig:112-128,245-252`, `sampling_gpu.zig:452-500`).**
   - `preIngest` filters slots individually, sets one `x.pre_ingested` bool, and writes taps before Tier-2 `all_cert` / `wholeRow` fallback or `tryLaunch` decline; `neon` also notes `if (x.pre_ingested) return` (`:115`) skips overlap on subsequent segments in multi-segment batches.

7. **`[3/8 — hydrogen, neon, helium]` Decouple `TF_DSV41_X3LD_EPI_PD` into `GU_PD` vs `DN_PD` (`block_moe.zig:297-311`, `x3ld_epi.cu:47-65,369`, `x3ld.cu:54,222`, `nvcc_133_records.zig:112-113`).**
   - `gateup` (`mats=2, SK=4`) hits the `168–170` reg/thread `__launch_bounds__(128, 3)` ceiling; doubling `PD` adds `+12..16` regs (`ring[2][3]`, `a_ring[2][4]`), risking LPDDR5X local spills at `C=4` (`~1,728` CTAs).

8. **`[1/8 — helium]` Silent odd-`K2` corruption hazard in `dense3.cu:64-87` (`else /* K2 == 8 */`) + `sm_121` SMEM build filter to drop the 7 dead `GM_GU3` specializations (`x3gm.cu:314`).**

9. **`[1/8 — hydrogen]` Selective `evict_first` removal on MTP layers `40..42` (`x3ld.cu:25`, `config.zig:74,101`, `dspark_emit.zig`).**
   - Tagging all expert trellises `L2::evict_first` evicts hot 128-expert MTP tables across the 5-step DSpark draft chain on GB10's shared L2.

10. **`[1/8 — neon]` Cluster-DSMEM K-broadcast SWA kernel (`P=2/4` without 4× K redundancy) + split-stripe `x3ld_epi` `down` RoCE early doorbell (`x3ld_epi.cu:321-334`).**

11. **`[1/8 — grok]` `stage_piece` (`attn_split.cuh:131-140`, `diff:58-59`) `cp.async.cg` 16-byte promotion on 16B-aligned `src`.**
    - Replaces two `cp.async.ca` (L1-allocate) copies with `cp.async.cg` (L2-touching), shifting shared-L2 eviction against `L2PF=1` and Engram rows (`HEAD_ENGRAM_DIR`/`WORKER_ENGRAM_DIR`).

12. **`[2/8 — grok, helium]` `gm2Shape` NSA ring cut (`exl3_block_x3gm.zig:47-58`)** could resurrect the 128-row `gm_kernel` tile under `sm_121`'s `101,376 B` cap (`int4.zig:192-193`), while **`[3/8 — grok, helium, astra]`** flag **`roce_verbs.zig:728-732` `needsReap()`** (`posted % 16 == 0` or half-ring) stranding Rail B completions while Rail A posts.

13. **`[1/8 — astra]` Host RoCE proxy `20 µs × 64` = `~1.28 ms` abort-detection latency (`diff:1568-1585`) + `MHC_PROJ_MIN_ROWS=6` (`scripts/config.sh:603-604`)** triggering right at `n=6` alongside `ATTN_SPLIT_SWA_ROWS=6`.

14. **`[1/8 — sol]` `x3ld_epi` `evict_last` partial stores + Engram `evict_last` L2 contention on mixed shapes (`diff:135-148,1350-1365`)**; **`[2/8 — terra, sol]`** flag `nuc_top_merge_bf16` key inversion (`sampling.cu:878-880`, `diff:538-542`) + `TF_DSV41_PHASES=1`/`WIN_PROF=1` (`phases.zig:5-30`, `batch_prof.zig:6-15`); **`[3/8 — terra, sol, astra]`** demand row-conditioned histograms (`rowtab.zig:5,18-20`) & acceptance-per-round accounting; **`[1/8 — terra]`** notes signed-zero/NaN FWHT and adversarial sampling ties for the CPU oracle.

15. **`[4/8 — neon, terra, sol, astra]` Non-atomic counter/ticket resets (`*tk = 0` / `a.cnt = 0` in `attn_split.cuh:986`, `mhc_cuda.cu:337-360`, `mhc_tail.cuh:434-436`, `x3ld_epi.cu:275,314`)** as a graph-replay/multi-CTA memory-order risk surface (`attn_split.cuh:949-987`).

---

## 4. Unified Master Catalog & Top 5 Zero-Regret Actions

### Master Catalog

| ID | Finding / Mechanism | Category | Support | Cost | Citations |
| :--- | :--- | :--- | :---: | :--- | :--- |
| M1 | Double-scaled `draft_temp_scale` (`0.7 -> 0.49`) in `takeDevice`/`devLaunchRound` | Correctness Bug | `1/8` (verified) | Rebuild (2 lines) | `dspark_slots_device.zig:378,447`, `lanes.zig:554` |
| M2 | `calibConfigId()` blind to unset defaults & binary/fatbin digests | Correctness / Obs | `8/8` | Rebuild (small) / Env (`CALIB=measure`) | `serve_engine.zig:238-335`, `calib_env.zig:160-169` |
| M3 | Same-rep greedy SHA drift (`f0ead5d2-0`): `SESSIONS=1` prefix vs sync/ticket resets | Correctness Bug | `8/8` (`1/8` vs `4/8`) | `$0` JSON + Zero-rebuild test | `tools/bench.py:199`, `sessions_gpu.zig:25-43`, `attn_split.cuh:986` |
| M4 | `sampling.cu` FP32 `expf()` + `-88` clamp on sampled nucleus (non-bit-exact `T>0`) | Correctness / Num | `7/8` | `$0` CPU oracle / Rebuild | `sampling.cu:2993-3005`, `diff:546-566` |
| M5 | `preIngest` single-bool / Tier-2 fallback & multi-segment skip | Correctness Bug | `3/8` | Host/GPU test + Small patch | `dspark_slots_device.zig:112-128,245-252`, `sampling_gpu.zig:452-500` |
| M6 | Odd-`K2` `dense3` `else` branch guard (`static_assert`) | Correctness Bug | `1/8` | Rebuild (1 line) | `dense3.cu:64-87` |
| M7 | `dense3.cu:283` premature `pdl_trigger()` SM/L2/LPDDR5X contention (not RAW) | Performance | `4/8` | Zero-rebuild toggle (`DENSE_PDL=0`) / Rebuild | `dense3.cu:256-283,312-405`, `block.zig:462` |
| M8 | `ATTN_SPLIT_SWA_ROWS=6` (`P=4` DSMEM + 4× K on `L0/L1` `n=3..6`, `MHC_PROJ_MIN_ROWS=6`) | Performance | `8/8` | Zero-rebuild toggle (`=2`) | `block_index.zig:61-67`, `attn_split.cuh:896-962`, `config.sh:603` |
| M9 | `X3LD_EPI_PD=2` `gateup` 168-reg spill cliff at `C=4` (decouple `GU_PD`/`DN_PD`) | Performance | `3/8` | `$0` `cuobjdump` / `-e` toggle / Rebuild | `block_moe.zig:297-311`, `x3ld_epi.cu:369`, `x3ld.cu:54` |
| M10 | `ce198b5cb` `__nanosleep(64)` on poll 0 + dual-rail `needsReap()` skew | Performance | `8/8` | Fatbin swap (`tp_mailbox.fatbin`) / Rebuild | `mailbox_common.cuh:386,421`, `roce_verbs.zig:728-732` |
| M11 | `Forward.greedy` missing `before_sample_sync` (`preIngest`) | Performance | `3/8` | Minimal rebuild (`forward_sample.zig:46`) | `forward_sample.zig:41-74`, `dspark_slots.zig:356` |
| M12 | `all_gb10` skips `K2 != 10` on `2.92 bpw` (`K2=4,6,8` Hopper fallback) | Performance | `1/8` | Minimal rebuild | `block.zig:498-516`, `exl3_block_dense.zig:20` |
| M13 | 7 refused `GM_GU3` kernels (pre-existing Hopper tiles, unused under `GM_V2/V3=1`) | Observability | `8/8` | `$0` CPU intersection / Filter | `x3gm.cu:56-68,314`, `exl3_block_x3gm.zig:14-39` |
| M14 | 71K joiner attribution, `PHASES=1`/`WIN_PROF=1`, row-conditioned & `Depth` reset | Observability | `8/8` (`3/8` row-hist) | `$0`–low (env diagnostic) | `phases.zig:5-30`, `rowtab.zig:5-20`, `depth.zig:139-195` |
| M15 | Ephemeral `relaunch.py` bind-mounts bypass `memguard`, `image_hash`, `aot-needs`, `pending_1` | Rollout Safety | `5/8` | `$0` host tests + Recipe patch | `start.sh:333-351`, `aot_needs.zig:565`, `dsv41_pending_1.zig` |
| M16 | Host RoCE proxy `~1.28 ms` idle abort-check tail (`20 µs × 64`) | Rollout Safety | `1/8` | Minimal rebuild | `diff:1568-1585`, `roce.zig:373-381` |
| M17 | Short-context `kx_dense` RoCE bypass (`14.3 MiB -> 3.5 KiB/round`) | Wildcard | `1/8` | Rebuild (medium) | `block_attn.zig:297-305`, `mailbox_ce.cuh:428` |
| M18 | Selective L2 residency: MTP `evict_first` removal + `cp.async.cg` vs `ca` + `x3ld_epi` `evict_last` | Wildcard | `3/8` (`1/8` ea) | Kernel rebuild | `x3ld.cu:25`, `attn_split.cuh:131-140`, `diff:135-148` |
| M19 | Cluster-DSMEM K-broadcast SWA (`P=2/4` w/o 4× K) + `x3ld_epi` split-stripe doorbell | Wildcard | `1/8` | Kernel rebuild (large) | `attn_split.cuh:896-962`, `x3ld_epi.cu:321-334` |

### Top 5 Zero-Regret Actions (Ordered Strictly by Cost-to-Signal Ratio)

1. **`$0` CPU Verification: Host Contract Tests, `cuobjdump` Register/Spill Audit & `cached_tokens` Check**
   - **Actions:** (a) Inspect saved `bench-int0121.json` vs `opt0123` same-salt JSONs for `cached_tokens` and `rounds`/`draft.drafted`; (b) run `cuobjdump --dump-resource-usage` on `dsv41_x3ld_epi_gu_{1,2}_{8_8,2_10,2_12}` and `lanes_linear_kernel` (`build-host`, zero GPU downtime); (c) run `zig build test-dsv41-bounds-host test-dsv41-cuda-host test-dsv41-assets-host` + `tf-dsv41 aot-needs` + exact `x3gm` refusal-vs-emitted-plan intersection; (d) run CPU bit-oracle for `draft_temp_scale` (`0.7, 1.0`) and `sampling.cu` `expf` vs `exp`.
   - **Go/No-Go Gate:** **NO-GO** for any `gu_pd=2` deployment if `lmem > 0 B` on any `K2 ∈ {4,6,8,10,12}`; **NO-GO** for promotion if any host test fails or any emitted launch intersects the 7 refused `GM_GU3` symbols.

2. **`$0` Rebuild / Zero-Rebuild Parity & Calibration Isolation (`SESSIONS=0`, `CALIB=measure`, `DRAFTS=0`)**
   - **Actions:** Clear `/sessions` RAM (or set `SESSIONS=0`) and pin/refresh `/cache/calib` (`TF_DSV41_CALIB=measure`, plus a calibration-pinned control using `TF_DSV41_CALIB_FILE`) on `--stock` vs `--opt` using `--salt f0ead5d2 --reps 2` (and a fresh unseen salt), checking `rep 0 == rep 0` and `rep 1 == rep 1` across all 512 tokens.
   - **Go/No-Go Gate:** **GO** (proves `SESSIONS=1`/FP8 prefill caused char-255/329 drift) if `cached_tokens == 0` yields `100%` identical SHA-256 across all 512 tokens on both arms; **NO-GO** (proves a live kernel/sync bug) if `cached_tokens == 0` still diverges, triggering immediate `DRAFTS=0` + ticket-reset (`attn_split.cuh:986`) replay bisection.

3. **Zero-Rebuild Spark Env-Var Ablation Matrix (`ATTN_SPLIT_SWA_ROWS=2`, `DENSE_PDL=0`, `-e TF_DSV41_X3LD_EPI_PD=1`)**
   - **Actions:** On `--opt` with pinned calibration table and >=10 paired warmed reps (`C=1` greedy, `C=4` greedy, row-conditioned logs), toggle one knob per run: (A) `TF_DSV41_ATTN_SPLIT_SWA_ROWS=2`, (B) `TF_DSV41_DENSE_PDL=0`, (C) direct container `-e TF_DSV41_X3LD_EPI_PD=1` (NOT `.env`, since `scripts/config.sh` does not forward it), (D) all three reverted.
   - **Go/No-Go Gate:** Revert any single default permanently if toggling it improves `C=4` greedy by **`>= +2.0%`** (`>= 151.6 tok/s`, or `>= 152.6 tok/s` restoring stock) with a 95% CI excluding zero, or cuts `C=1` greedy by **`>= 0.5 ms/r`** (`<= 30.25 ms/r`). If (D) remains `>= 30.5 ms/r` on `C=1` and `< 152 tok/s` on `C=4`, proceed immediately to Action 4.

4. **Minimal Fatbin Swap Only: Isolate `ce198b5cb` `__nanosleep(64)` via `tp_mailbox.fatbin` Bind-Mount**
   - **Actions:** Bind-mount stock `tp_mailbox.fatbin` (or rebuild *only* `tp_mailbox.fatbin` with 16–32 tight `ld_acquire_sys` spins before `__nanosleep(64)` at `mailbox_common.cuh:386,421`) over `/opt/tensorfold/share/tp_mailbox.fatbin` (`scripts/config.sh:510`), keeping the `--opt` engine unchanged; re-run `C=1` greedy, `C=4` greedy, and the `0119` 71K joiner (`tools/prefill_yield_check.py`).
   - **Go/No-Go Gate:** Ship spin-first backoff in `mailbox_common.cuh` if `C=1` drops by **`>= 0.5 ms/r`** (`<= 30.25 ms/r`) or `C=4` gains **`>= +2.5%`**, while retaining **`>= 75%`** of the `0119` 71K joiner gain (`<= 29.2s` vs `27.1s`, decode gap p50 `<= 5 ms`).

5. **Minimal Engine Patch & Durable Recipe Rollout (`0122+` in `zig/patches-upstream/`)**
   - **Actions:** Before replacing stock in production, apply surgical fixes for verified bugs/gaps: (a) remove double `draft_temp_scale` multiplication in `dspark_slots_device.zig:378,447`; (b) wire `before_sample_sync` (`preIngest`) into `forward_sample.zig:46` for `T=0` greedy; (c) move `dense3.cu:283` `pdl_trigger()` after `store_or_rot` (or gate `SK > 1`) and decouple `X3LD_EPI_GU_PD=1` / `DN_PD=2`; (d) admit `K2 ∈ {4,6,8,10,12}` in `all_gb10` (`block.zig:498-516`) + `static_assert` in `dense3.cu:64`; (e) hash resolved defaults + fatbin/ELF digest into `calibConfigId()`; (f) bake into `zig/patches-upstream/` so `start.sh` manages `memguard` and `spark-attic`.
   - **Go/No-Go Gate:** Promote to production only when **all** host/AOT contracts pass (`0` missing keys, `0 B` `lmem` spills), `draft_temp_scale=0.7` shows `0` temperature-induced `device_dropped`, `T=0` `ms/round` drops **`>= 1.0 ms/r`** (`<= 29.75 ms/r`), `Rank 1` minimum free RAM stays above `MEMGUARD_GIB=2.0` (`>= 4.5 GiB` post-capture with `VISION_ON_WORKER=1`), and a cold `start.sh` restart reconciles sessions cleanly.