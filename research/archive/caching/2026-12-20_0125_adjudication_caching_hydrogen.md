> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Adjudicator: google.gemini-4-hydrogen | Scope: Caching Reports (#4) | Date: 2026-12-20 -->

### Independent Technical Adjudication: Caching & Cross-Request Reuse Reports (`0126`)

Every disagreement and every `1/3` solo finding across `docs/research/caching/2026-12-20_caching_{gemini_4_hydrogen,gpt_6_3_astra,grok_4_7,convergence_hydrogen}.md` was verified directly against `/tmp/tf1214-src`, `scripts/config.sh`, `start.sh`, `.env`, and `tools/vision/vision_encoder.py`.

---

## 1. Direct Disagreements Across the Caching Reports (Adjudicated Against Source)

### 1.1 `saveTurn` on Slot Release (`target.zig:851`) vs Pre-`<｜Assistant｜><think>` Mark (`kv/marks.zig` / `serve/template.zig:458,519`)
- **Verdict on `saveTurn` under `PREFILL_MODE=replay`:** **NOT safe as a small patch, and Gemini's sketch (`2026-12-20_caching_gemini_4_hydrogen.md:34`) is incomplete/unsafe.**
  - `target.zig:850-857` skips `b.saveTurn(slot, ss)` when `t.own_prefill and t.prompt_tail == .verify` (required by `PREFILL_MODE=replay` at `cuda_model.zig:482-485`).
  - `Batch.saveTurn` (`batch.zig:420-425`) calls `b.keep(slot, p.n - 1)` then `ss.save()` (`sessions_gpu.zig:415-431`).
  - During decode, `Batch.keep` (`batch.zig:327-359`) updates `carry`, KV pages, `sess.commitAt`, Engram `tail`, and `st.pos`, **but does NOT update `f.slot.ced` host bookkeeping (`ced.extend`) and does NOT write the 5 device CED stash rings (`ced.roles`: `s.ced.x`, `s.ced.out`, `s.ced.pre`, `s.ced.post`, `s.ced.comb`, `ced.zig:127`)**.
  - Unlike `savePrompt()` (`sessions_gpu.zig:437`), `save()` (`sessions_gpu.zig:415-431`) does **not** assert `s.f.slot.ced.hi == s.f.slot.pos` and `session_codec.zig:41` permits `m.stash.hi <= pos`.
  - **Failure modes if enabled naively:**
    1. *Without `ced.extend`:* Turn 2 resumes at `pos > sl.ced.hi`, `forward_prefill.zig:465` (`f.slot.ced.extend(start, ids)`) sees `s.hi != start` and resets `s.from = start` (`forward_types.zig:21-25`). Any Turn-2 extension `< 127` tokens fails `f.slot.ced.covers(t.r0, end)` and crashes `finishPrompt()`/`finishMulti()` with **`error.StashGap`** (`forward_prefill_finish.zig:145-148,196-199`).
    2. *With host-only `ced.extend` (Gemini's `:34` sketch):* `covers()` passes, **but GPU `s.ced.*` rings still hold pre-decode activations**, silently feeding stale layer-20 inputs into Turn 2's CED decoder replay (`layers 20..42`).
  - **Exact code required for safe `saveTurn` under `replay`:** Either:
    - *(Zero decode-loop overhead)* Before `ss.save()` in `saveTurn` (`batch.zig:420-425` / `target.zig:851`), run a single `encoderLayers` (`0..19` + `glue.ced_stash`) pass over `[pos - min(pos, ced.keep), pos)` (or `[ced.hi, pos)` when contiguous) into the slot's swapped `s.ced.*` (`cuda_model.zig:489`) and update `f.slot.ced.extend(...)`; **or**
    - *(Decode-time)* Capture layer-20's `(x, out, pre, post, comb)` into per-slot `s.ced.*` inside `Batch.keep` (`batch.zig:327-359`) + `st.ced.extend(...)`.
  - **Do NOT put `saveTurn` into `0126`**; defer to a dedicated, tested follow-up PR.
- **Verdict on Grok's pre-`<｜Assistant｜><think>` mark (`2026-12-20_caching_grok_4_7.md:15,27,47`):** **FALSE ALARM / ALREADY HANDLED by `ced.savePoint`.**
  - Grok claimed (`:15`) *"The stored end-of-prompt entry includes `<think>` and does not prefix the next request."*
  - In `serve/template.zig:509,520-521`, `generationPrefix(true)` appends `<｜Assistant｜><think>` (`2` tokens: `ASSISTANT` at `ids.len - 2`, `THINK_OPEN` at `ids.len - 1`, confirmed at `deepseek_starts.zig:40-44` & `prompt.zig:20-28`).
  - `ced.savePoint(n, at)` (`ced.zig:41-50`) uses `snapshotPoint(n) = (n - 1) / 16 * 16`. Because `n - 1` is `<think>`, `snapshotPoint(n) <= n - 1` **always excludes `<think>`** (at most including `<｜Assistant｜>` when `(n - 1) % 16 == 0`, which still matches Turn 2's `<｜Assistant｜></think>` at `template.zig:496-501`).
  - Moreover, `marks.zig:94` enforces `c + gap <= end` (`gap = 512`), so a pre-`<think>` mark near `end` would be filtered out anyway.
  - Note: For `drop_thinking=true` (non-tool) chats (`template.zig:458`), once `saveTurn` lands in a follow-up, Turn 1's `savePoint` (`savePrompt`) remains valid and Turn 2 resumes there (`n1 - (1..16)`), whereas `saveTurn`'s reply entry is skipped unless `drop_thinking=false` (tool chats) or `thinking=false`.

### 1.2 Vision Cache Placement & Sizing: Rank 0 `--vision-image-cache-mib` vs Rank 1 `VISION_EMBED_CACHE_MIB` vs `0`
- **Source wiring verified:**
  - `tensorfold-dsv41` (`zig/build/dsv41_serve.zig:18`, `zig/build/dsv41_draft.zig:68-74`) uses `server/cli.zig` -> `server/serve.zig:238` -> `server/server.zig:177` -> `server/images.zig:265` -> `server/image_cache.zig:15-89`.
  - **CRITICAL CLI TRAP:** `server/cli.zig:269` enforces `if (out.vision_image_cache_mib > 0 and !out.vision) return fail(u, a, "--vision-image-cache-mib needs --vision", .{});`. However, `start.sh:225-234` **does NOT pass `--vision` to `tensorfold-dsv41 serve`** (DeepSeek activates vision via `TF_DSV41_VISION_ADDR` env var at `scripts/config.sh:518` -> `serve_engine.zig:169-186`). Passing `--vision-image-cache-mib` alone to `start.sh` will **abort startup at `cli.zig:269`** unless `--vision` is also passed (or `cli.zig:269` is relaxed for `TF_DSV41_VISION_ADDR`). Note `cli.zig:573` + `main.zig:183-186` make passing `--vision` benign (`serve_engine.zig:73` ignores `o.vision` and uses `TF_DSV41_VISION_ADDR`), though unverified on live boot.
  - Meanwhile, Rank 1's `VISION_EMBED_CACHE_MIB` (`scripts/config.sh:243`, `start.sh:131,156`, `vision_encoder.py:57,104-131,342-375`) is **already wired end-to-end** with zero code changes inside `--memory=6g` (`start.sh:124`), though it spends Rank 1 host RAM (`5.7 GiB` free / `4.81 GiB` worst serving point) and still pays the CX7 TCP transfer (`vision_sidecar.zig:208-210`).
- **Adjudication:** Keep **`0 MiB` on both ranks during Phase 0 / `0126` text-only validation** (`0125_metrics.txt:24,44` confirms `image_changed=0`; `0` gain on text, preserves Rank 1 margin for `SESSION_MARKS=1`). For VLM workloads, prefer Rank 0 `--vision-image-cache-mib=64..128` (once `--vision` / `cli.zig:269` wiring is updated in `start.sh` or `cli.zig`) to use Rank 0's `1.9 GiB` extra headroom and eliminate CX7 TCP hops; or use `VISION_EMBED_CACHE_MIB=64` on Rank 1 if config-only is needed immediately.

### 1.3 `PREFILL_SAVE_ROWS=131072` (Engine Default vs `scripts/config.sh`)
- **Adjudication:** **The engine default is `0` (off), NOT `131072`.**
  - `kv/sched.zig:179,232-236` (`saveRowsEnv`) returns `0` when `TF_DSV41_PREFILL_SAVE_ROWS` is unset; `platform/environment_dsv41_rules.zig:128` documents `"unset: 0, off"`.
  - `scripts/config.sh:138,493` leaves `PREFILL_SAVE_ROWS` unset by default and omits `TF_DSV41_PREFILL_SAVE_ROWS` when empty.
  - The reason `0125_rank0.log:87` logged `131072 rows (TF_DSV41_PREFILL_SAVE_ROWS)` is that the `0122–0125` deployment environment explicitly set `PREFILL_SAVE_ROWS=131072` (documented in `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:12`; absent from the current repo `.env`).
  - Either way, all 3 reports agree `PREFILL_SAVE_ROWS` retires shallower checkpoints (`sessions_gpu.zig:102-104,448`, `kv/sched.zig:565-573`) and does not replace `SESSION_MARKS=1`.

### 1.4 `engram_host.zig:152` `prefetch()` `shardIndex` vs `shardIndexAll()` Under `ENGRAM_GATE=1`
- **Adjudication:** **`engram_host.zig:152` IS still called when `ENGRAM_GATE=1`, specifically on prefill read-ahead (`forward_prefill.zig:407-421`).**
  - Caller audit across `families/deepseek_v41`:
    1. `forward_engram.zig:130-142` (`prefetchEngram` — used by `target.zig:604` warm & `forward_follow.zig:198,348`): **bypassed** when `ENGRAM_GATE=1` (`if (f.gate) |g| return hooks.set.gate.?.warm(g, ...)` at `:140`, which runs `shardIndexAll()` in `engram_gate.zig:392`).
    2. `forward_engram.zig:122-127` (`issueEngram`): called from `forward.zig:348` & `forward_graph.zig:71` with `if (!f.gated)` (and `batch_engram.zig:97-105` with `if (f.gated) return;`), so **bypassed** when `f.gated` is true (only fallback when `fill > gate_max`).
    3. `forward_prefill.zig:309,316,401-421` (`ahead()` -> `readAhead()`): **NOT bypassed by `f.gate`!** Line `:410` calls `f.engramSource(h)` (which returns `gate.source(g)` at `forward_engram.zig:87`) and line `:420` calls `h.prefetch(...)` (`engram_host.zig:152`), which loops over `L=2` Engram layers calling `h.shardIndex(...)` separately (hashing all `2048` rows × `2` layers twice and allocating per layer).
  - Switching `engram_host.zig:152-159` to `shardIndexAll()` is valid and exercised during prefill even with `ENGRAM_GATE=1`.
  - Also verified `engram_rows_linux.zig:222-224`: `bulk_limit = @min(r.cap / 4, 16384)` = `16,384` at `ENGRAM_CACHE=524288`, so `PREFILL_ROWS=2048` batches (`<= 16,384`) **do** read-through into the shared decode LRU.

### 1.5 `ds_valid` / Markov Anchor Carry-Over on Prefix Hits (`draft/lanes.zig:238`, `sessions_gpu.zig:95-101`, `ced.zig:62-65`)
- **Adjudication:** **BOTH Grok proposals (`ds_valid = at - window` and Markov anchor carry-over) are FALSE ALARMS / NO-OPS under `PREFILL_MODE=replay`.**
  - **`ds_valid = at - window` (`grok_4_7.md:49`):**
    1. On every `replay` request, `finish()` (`target.zig:544-555`) runs `finishPrompt()` (`forward_prefill_finish.zig:189-224`) over `[end - min(end, 127), end)` and calls `handTaps()` (`target.zig:686-701`), which ingests **all `min(end, 127)` taps rows** into DSpark's rings (`s.L43..45.ring`), followed by `lanes.finished()` (`draft/lanes.zig:307-315`) ingesting the final verify row at `ids.len - 1`. Thus **all `128` rows `[ids.len - 128, ids.len)` are already freshly ingested**.
    2. In `dspark_rows.zig:68` (`stage`), `c0 = @max(m.start -| window, m.valid)`. At the first draft pass (`m.start = ids.len`, `window = 128`), `m.start -| window = ids.len - 128`. Since `at < ids.len`, `at - window < ids.len - window`, so setting `valid = at - window` vs `valid = 0` yields the **exact same `c0 = ids.len - 128`** and skips zero GPU work! (And `SlotPass.reset` at `dspark_slots.zig:469-478` does zero GPU work; the `40–70 ms` hit overhead is `finishPrompt()` + `handTaps()`, not `ds_valid`).
  - **Markov anchor carry-over (`grok_4_7.md:41`):**
    - Verified in `draft/lanes.zig:541,554`, `dspark_rows.zig:64`, `dspark_slots.zig:592`: the Markov anchor is **always the just-sampled token `anchor`** (`st.first` from `ids[ids.len - 1]`, or `bonus` after `verify`), not a per-slot state cleared by `reset()`.

---

## 2. Every Solo Finding (`1/3`) — Deep-Dive & Verdict

| # | Solo Finding (Model) | Source Verification (`path:line`) | Classification & Rationale |
|---|---|---|---|
| **1** | **`server/prompt.zig:235`: `srv.info.vision != null` kills `prompt_memo` for 100% of text requests** (`gemini-4-hydrogen`) | `server/prompt.zig:224-235`; `serve_engine.zig:169-186`; `server/prompt_memo.zig:16-17`; `server/images.zig:51-70,204`; `scripts/config.sh:234,518`. `VISION=1` always sets `srv.info.vision != null`; `memoKey()` returns `null` before even checking `input.messages`, disabling the already-allocated `64 MiB` `prompt_memo` (`prompt_memo.zig:16`). `prompt.zig:228` already guards `put()` on `out.images.len == 0` and `memoKey` hashes `media` flags (`:263-266`). Replacing `srv.info.vision != null` with a fast check that `input.messages` has no media parts (`image_url` / `media.image_type` / `video_url`) is ~10 lines and zero risk. | **DO NOW (Phase 0 / `0126`)** — tiny surgical fix, `0` extra RAM (uses existing `64 MiB` `prompt_memo`), immediately unlocks whole-prompt memoization for repeated text/eval prompts. |
| **2** | **`PROGRAMS_MAX=64 -> 256` host row-program cache** (`gemini-4-hydrogen`) | `scripts/config.sh:112,499`; `graphs.zig:31,56,118-159`; `batch_graph.zig:27-45,176`; `batch.zig:73,236`; `platform/environment_deepseek.zig:46`. `config.sh:112` overrides the engine's own `@max(128, 2 * GRAPHS_MAX)` default down to `64`! With `16` row buckets (`graphs.zig:11`) × `16+` context buckets, `C4`/`C6` mixed workloads exceed `64` `(rows, ctx)` keys, triggering `Programs.lookup` LRU eviction (`graphs.zig:139-151`) and `block.emit`+`rowmode.transform` rebuild stalls (`build_ns`). `256` holds ~`192` extra host arenas (~`10–20 MiB` host RAM, `0` GPU RAM). | **DO NOW (Phase 0 / `0126`)** — zero-risk config knob in `.env` / `scripts/config.sh:112`, `< 20 MiB` host RAM. |
| **3** | **4× redundant prompt rendering / single-pass `renderInner` provenance** (`gemini-4-hydrogen`) | `server/prompt.zig:295-311,315-329,352-368,371-389`; `server/chat.zig:432`; `serve/template.zig:452-511`; `server/deepseek_starts.zig:17-34`. Confirmed: every normal chat runs `renderStarts(gen=true)` (`:295`), `renderIds(gen=false)` (`:296`), `rewindLen` (`:310`), and `systemPrefixLen` (`chat.zig:432`) = **4 full `renderDeepseek` + `encode` passes** (5 if last role is `tool`). However, replacing probe diffs with byte-offset/slice tokenization must preserve exact BPE merge boundaries vs `prepareFull` oracle. | **DO NEXT (dedicated follow-up)** — high CPU/TTFT ROI (`3–4×` prompt prep speedup, `0 B` RAM), but needs careful BPE boundary tests before shipping. |
| **4** | **`server/grammar.zig:81-83` `xgrammar` `Compiled` handle cache** (`gemini-4-hydrogen`, tempered by `gpt-6.3-astra`) | `core/lanes/grammar.zig:80,99-148`; `server/server.zig:371-396,405`; `server/grammar.zig:14,81-83,128`; `scripts/config.sh:427`. `core/lanes/grammar.zig:80` already hits xgrammar's internal C++ text cache, and `TENSORFOLD_TOOL_GRAMMAR=0` disables auto tool grammars. Only `schemaText` re-stringify + xgrammar's compile mutex + per-handle `free()` remain on structured requests. | **DO NEXT (low-priority, structured-output workloads only)** — partially handled by xgrammar; not needed for `0126`. |
| **5** | **Short-context `iota_vis` `kvDedup` kernel skip** (`gemini-4-hydrogen`) | `block_attn.zig:297-305`; `block_prefetch.zig:12-18`; `glue.cu:1023-1036`; `cuda_kv.zig:226-240,350-373`; `kv/split.zig:85-89,440-449`; `kvsplit.cu:180-240`. Confirmed: when `skip_index` (`end <= 512/1024`) uses `iota_vis`, `KV_SPLIT_DEDUP=1` still launches `dedup`'s 4 kernels per index layer. However, `tok` and `send` still depend on per-slot `table` & `rslot` when `R > 1` (only `R == 1` has zero duplicates and can skip `dedup` for 1-kernel `densePacked`). | **DO NEXT (Phase 2 micro-opt)** — tiny kernel-launch savings inside CUDA graphs, zero prefix-reuse impact. |
| **6** | **Adaptive divergence-point mark promotion** (`gpt-6.3-astra`) | `kv/marks.zig:56-112`; `sessions/prefix.zig:320-363`; `sessions/store_miss.zig:50-67`. Only helps un-delimited internal forks inside a single message; `0125`'s `80,950` `prompt_changed` tokens (`5b` `at=9895`) are `[system + tools]` / message cuts already handled by `SESSION_MARKS=1`. Adds metadata state and `max=2` budget contention. | **DO NEXT (conditional)** — revisit only if post-`SESSION_MARKS=1` `/metrics` still shows high `between_marks`/`prompt_changed`. |
| **7** | **DSpark `(conf_ema, slot_wide)` carry-over across turns** (`gemini-4-hydrogen`) | `draft/lanes.zig:58,230,237-239,554,624`; `draft/dspark.zig:475-477`; `dspark_slots.zig:469-478,500-526`; `dspark_slots_device.zig:83`; `scripts/config.sh:161,224`. `conf_ema` is **dead** under default `DRAFT_TEMP_ADAPT=0` (`config.sh:224`), and `slot_wide` updates on the **very first verify round** (`arm()` -> `noteVerify()`), affecting at most 1 round (`< 1 ms`). | **FALSE ALARM / NEGLIGIBLE ROI** — drop. |
| **8** | **Post-decoder `L20..39.swa` + `L43..45.ring` turn-end snapshot** (`gemini-4-hydrogen`) & **32 MiB projected draft-ring cache** (`gpt-6.3-astra`) | `sessions_gpu.zig:142-188`; `forward_prefill_finish.zig:189-224`; `dspark_slots_ingest.zig:75-128`. Post-decoder snapshot (`~1.64 MiB/entry`) is the real way to cut `40–70 ms` CED replay on short-delta follow-ups, whereas caching only `main_proj` saves `< 1 ms` while `finishPrompt()` still runs layers `20..42`. Requires new snapshot metadata/tag bit (`has_dec_swa`) + NVMe codec versioning. | **DO NEXT (Phase 2)** — defer behind `SESSION_MARKS=1` + safe `saveTurn`. |
| **9** | **Remote compressed-row (`kx_dense`) RoCE cache** (`gpt-6.3-astra`) | `block_attn.zig:107-113,304-306`; `kv/split.zig:439-462`; `sessions/pool.zig`. High engineering risk (page-generation invalidation + two-rank collective lockstep) with no measured RoCE bottleneck in `0125`. | **DO NEXT / DEFER (Phase 2+)** — only if decode profiling isolates `kx_dense` RoCE bytes. |
| **10** | **`warm_turns=false` background next-turn prefill** (`gemini-4-hydrogen`) | `serve_engine.zig:574-603`; `server/warm.zig:44-98`. Disabled intentionally (`serve_engine.zig:596`); steals slot concurrency (`PARALLEL=6`) and KV pool pages for speculative un-sent turns. | **DO NEXT (Phase 2, opt-in only)** — after `SESSION_MARKS=1` + `saveTurn`. |
| **11** | **Engram `shardIndexAll()` in `prefetch()` + LRU protection / pinning inside `524,288` slots** (`gemini-4-hydrogen`, `grok-4.7`, `gpt-6.3-astra`) | `engram_host.zig:122-131,152-159`; `forward_prefill.zig:407-421`; `engram_rows_linux.zig:222-224`. `readAhead()` still calls `prefetch()` under `ENGRAM_GATE=1`, and `PREFILL_ROWS=2048 <= 16,384` admits prefill batches into the decode LRU. Zero Engram counters in `0125_metrics.txt`. | **DO NEXT (Phase 1/2)** — ship `shardIndexAll()` (`0 B`) + Engram hit/miss metrics first, then 2Q/SLRU split inside `524,288` if mixed-load misses show up. |

---

## 3. Exact Consolidated Action List for `#4` (`0126` + `.int0126/.env`)

Only **100%-verified, RAM-safe, zero/minimal-risk** changes belong in `0126` right now:

### A. `.int0126/.env` (and `.env` / `scripts/config.sh` defaults if desired) — Zero-Risk Config
1. **`SESSION_MARKS=1`** (`scripts/config.sh:129,431`, `cuda_model.zig:477-480`, `kv/marks.zig:29-112`):
   - Recovers the `80,950` `prompt_changed` lost tokens (`0125_metrics.txt:42`, `5b` `at=9895 lost=9895 ttft=3.318s` at `0125_rank0.log:177`) with **`0` GPU pool allocation increase** (`Pool.share()`, bounded host snapshot `~8.25 MiB` inside existing `SESSION_RAM_MIB=256` + `SESSION_DISK_GIB=80`).
2. **`PROGRAMS_MAX=256`** (`scripts/config.sh:112,499`, `graphs.zig:56,133-158`):
   - Eliminates `row programs` LRU eviction on `C4`/`C6` mixed buckets at `< 20 MiB` host RAM (`0` GPU RAM).
3. **Keep `VISION_EMBED_CACHE_MIB=0`, `ENGRAM_CACHE=524288`, and `PREFILL_SAVE_ROWS` unset** during `0126` Phase 0 validation so Rank 1 memory headroom (`5.7 GiB` free, `4.81 GiB` worst point vs `FLOOR_GIB=3.5`) is cleanly isolated for `SESSION_MARKS=1`. *(Note: when testing VLM later, remember `server/cli.zig:269` requires `--vision` alongside `--vision-image-cache-mib`, or use `VISION_EMBED_CACHE_MIB=64` on Rank 1.)*

### B. Safe Surgical Patch for `0126` (Rank 0 Host Only, `0` Extra RAM, `0` GPU/TP Risk)
1. **Fix `prompt_memo` Vision Guard (`server/prompt.zig:235` + helper using `server/images.zig:51-70` logic):**
   - In `memoKey()` (`server/prompt.zig:235`), change:
     ```zig
     if (!srv.prompt_memo.enabled or input.prefill or srv.info.vision != null or srv.info.audio != null) return null;
     ```
     to check `srv.info.audio != null` plus whether `input.messages` actually contains any media part (`type == "image_url"`, `media.image_type`, or `type == "video_url"`, matching `images.zig:51-70`), rather than rejecting all requests whenever `srv.info.vision != null`.
   - `prepare()` (`server/prompt.zig:228`) already guards `put()` with `out.images.len == 0 and out.audios.len == 0 and out.cache_key.len == 0 and out.frames.len == 0`, and `memoKey` (`:263-266`) already includes `srv.media()` in the key, so text-only requests on `VISION=1` safely hit the existing `64 MiB` `prompt_memo` (`server/prompt_memo.zig:16`).
   - Add a unit test in `server/prompt_memo_test.zig` (or `server/prompt.zig`) verifying text requests hit `prompt_memo` when `srv.info.vision != null` while image requests bypass it cleanly.

*(Explicitly excluded from `0126` and queued for dedicated follow-up PRs: `saveTurn` with GPU `s.ced.*` re-stash, single-pass `renderInner` + `[system+tools]` memo, `engram_host.zig:152` `shardIndexAll()` + Engram/vision/program telemetry, and `server/cli.zig:269` / `start.sh` `--vision-image-cache-mib` wiring.)*

---

### Research Summary
- **Key Findings:**
  - `saveTurn` under `PREFILL_MODE=replay` (`target.zig:851`, `batch.zig:420-425`) cannot safely work with host-only `ced.extend`: `Batch.keep` (`batch.zig:327-359`) does not populate GPU `s.ced.*` rings (`ced.zig:127`), causing either `error.StashGap` (`forward_prefill_finish.zig:196-199`) or silent CED replay corruption unless `s.ced.*` device tensors are also updated/re-stashed.
  - Grok's pre-`<think>` mark (`grok_4_7.md:27`) is already handled by `ced.snapshotPoint(n) = (n - 1) / 16 * 16` (`ced.zig:43`), which always falls strictly before `<think>` at `n - 1` (`template.zig:509,520-521`).
  - Rank 0 `--vision-image-cache-mib` (`server/cli.zig:269`) fails startup unless `--vision` is also passed on the CLI (`start.sh:225-234` relies on `TF_DSV41_VISION_ADDR` and omits `--vision`).
  - `PREFILL_SAVE_ROWS` engine default is `0` (`kv/sched.zig:232-236`); `131072` in `0125_rank0.log:87` came from deployment env.
  - `engram_host.zig:152` `prefetch()` IS exercised under `ENGRAM_GATE=1` via prefill `readAhead()` (`forward_prefill.zig:410,420`).
  - Grok's `ds_valid = at - window` and Markov anchor carry-over (`grok_4_7.md:41,49`) and Gemini's `(conf_ema, slot_wide)` carry-over (`gemini_4_hydrogen.md:72`) are no-ops/false alarms under `PREFILL_MODE=replay` (`target.zig:549-550,686-701`, `dspark_rows.zig:64,68`, `scripts/config.sh:224`).
  - Gemini's `server/prompt.zig:235` (`prompt_memo` disabled by `VISION=1`) and `PROGRAMS_MAX=64 -> 256` (`scripts/config.sh:112`, `graphs.zig:56`) are 100% verified, zero-risk immediate wins for `0126`.
- **Files Inspected:** `docs/research/caching/2026-12-20_caching_{gemini_4_hydrogen,gpt_6_3_astra,grok_4_7,convergence_hydrogen}.md`, `docs/research/profiles/2026-12-20_{0125_metrics.txt,profile_0125_rank0.log,profile_0125_workload.txt}`, `docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md`, `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md`, `.env`, `scripts/config.sh`, `start.sh`, `tools/vision/vision_encoder.py`, `zig/Dockerfile`, and `/tmp/tf1214-src/zig/{build/dsv41_serve.zig,kernels/cuda/deepseek_v41/{glue.cu,kvsplit.cu},src/families/deepseek_v41/{target,ced,forward_types,forward_prefill,forward_prefill_finish,forward_prefill_glue,sessions_gpu,session_codec,session_snapshot,cuda_model,sched_host,serve_engine,serve_line,batch,batch_graph,graphs,block_attn,block_prefetch,cuda_kv,engram_host,engram_gate,forward_engram,engram_rows_linux,batch_engram,dspark_slots,dspark_slots_device,dspark_slots_ingest,dspark_emit,dspark_gpu,dspark_rows,vision_sidecar,tool_main}.zig,src/families/deepseek_v41/{kv/{marks,marks_resume_test,sched,sess,split},draft/{lanes,lane_ingest,spec},serve/template}.zig,src/server/{prompt,prompt_memo,chat,server,serve,cli,images,image_cache,hf_text,deepseek_starts,grammar,warm}.zig,src/core/lanes/grammar.zig,src/platform/environment_dsv41_rules.zig}`.
- **Confidence:** `0.98`
- **Next Step for Parent:** Put `SESSION_MARKS=1` + `PROGRAMS_MAX=256` in `.int0126/.env` and apply the 10-line `server/prompt.zig:235` media-part guard patch in `0126`, then validate with `0125` workload + `bench.py` + `concurrent_check.py` before queueing `saveTurn` (with GPU `s.ced.*` re-stash) and single-pass `renderInner` for `0127`.