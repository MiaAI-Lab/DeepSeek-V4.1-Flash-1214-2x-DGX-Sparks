> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

<!-- Model: openai.gpt-6.3-astra | Panel: caching_reuse | Date: 2026-12-20 -->

## 1. Audit of current caching gaps and missed reuse

**The strongest measured opportunity is recovering shared prompt prefixes that have no restorable snapshot, not increasing the KV pool.** The live dump records 112 requests, 367,599 prompt tokens and 2,016 cached tokens: **0.55% token reuse**. There were 49 cold lookups, 35 `prompt_changed` and 28 `none`; `prompt_changed` accounts for all **80,950 shared-but-recomputed tokens**, or 22.02% of total input. `reply_changed`, `between_marks`, `off_grid`, eviction and restore failures are zero. The idle KV gauge is zero because no requests were running; it does not establish that retained sessions are empty. MTP accepted 13,553/20,517 drafts (66.06%). There are no dedicated Engram, vision-cache or session-residency counters in this dump (`docs/research/profiles/2026-12-20_0125_metrics.txt:1–67,108–109,212–215,293`).

At measured 2,725–2,968 prefill tok/s, those 80,950 tokens represent an **optimistic 27.3–29.7 seconds of aggregate prefill work**, before snapshot overhead and irrecoverable boundaries. This is not a measured TTFT improvement. The baseline includes 20.74 s 64K needle TTFT, 201 ms C1 greedy TTFT and 129.12/124.04 C4 aggregate tok/s (`docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md:65–72,81–85`). Post-test available memory was 7.6/5.7 GiB; the preceding deployment estimated Rank 1 worst-case 4.81 GiB (`docs/research/2026-12-20_opt0124_swarm_fixes_and_validation.md:55`; `docs/research/2026-12-20_opt0122_0123_spark_deployment_findings.md:59–61`).

**Important corrections to the proposed causes:**

- `SESSION_SLOTS=1` is a **Boolean enabling sessions across multiple live slots**, not a one-chat limit. Idle chat count and resident bytes default unlimited, separate from the 256 MiB snapshot RAM budget. The deployment enables sessions, split KV, 1,572,864 pool tokens and 80 GiB disk (`.env:25–29,38,50`; `scripts/config.sh:123–130,429–434`; engine `cuda_model.zig:460–471`; `sessions_gpu.zig:33–57,70–76`).
- The actual session store labels a shared path with **no valid matching entry** `prompt_changed`; if an earlier entry exists but the shared path extends beyond it, that becomes `between_marks`. The DSpark reporting adapter does not map `reply_changed` or `off_grid` from this store. Zeros therefore cannot establish that reasoning removal or alignment never loses reuse (`/tmp/tf1214-src/zig/src/sessions/store_miss.zig:50–67`; `draft/iface.zig:135–146`).
- `SESSION_MARKS` defaults **off**. CED normally saves only the last 16-aligned point strictly before prompt end, minimum 64 rows. `PREFILL_SAVE_ROWS=131072` is supported but **not verified active**: the local default is unset and the variable is emitted only when configured. Periodic saves retain the deepest checkpoint, not arbitrary stable-prefix anchors (`scripts/config.sh:128–138,493`; `scripts/test_scripts.py:757`; `ced.zig:10–17,41–49`).

Engine-relative citations below resolve under `/tmp/tf1214-src/zig/src/families/deepseek_v41/`; `server/`, `core/` and `sessions/` resolve under `/tmp/tf1214-src/zig/src/`.

## 2. Six high-impact caching and memoization opportunities

### 1. Enable existing system/tool and rewind checkpoints — cross-request and multi-turn

Set `SESSION_MARKS=1` on both ranks. The implementation already chooses up to two extra grid-aligned snapshots, prioritizing the last internal system-message boundary, system end and a rewind point. It requires 512-row separation; rewind applies from 4,096 rows. A particularly compelling existing test resumes **13,904 rather than zero** tokens after project-specific system text changes (`kv/marks.zig:1–40,56–95`; `kv/marks_resume_test.zig:101–117`; `cuda_model.zig:477–480`).

Keep the existing 256 MiB RAM and 80 GiB disk budgets initially; monitor separate idle-page residency, snapshot writes and piece batching. Identity must remain exact token/content keys, model and CED tag, never fuzzy text similarity. Best-case savings on that fixture are roughly **4.7–5.1 s**. Recovering half of observed lost tokens would avoid approximately 14 seconds of aggregate prefill.

### 2. Add adaptive shared-prefix and reasoning-boundary marks — multi-turn and cross-request

Existing marks can miss repeated edits inside a message, and short-message cuts may fail the 512-row gap. The template defaults `drop_thinking=true`, except when the first message has tools; reasoning effort also changes the opening system text. Historical assistant reasoning is emitted only when thinking is enabled, dropping is disabled and reasoning exists (`serve/template.zig:41,457–479,495–509`).

Track repeated divergence positions by salted prefix identity and promote one recurrent cut into the existing two-mark budget on subsequent prefills. Prefer a pre-assistant boundary when reasoning disappears. Use ≤8 MiB metadata; reuse the current snapshot pool. Never graft stripped reasoning onto different model state; floor to the grid and move cuts outside images (`kv/vision_pieces.zig:195–226`). Expected benefit: approximately **0.34–0.37 s per additional 1K rows recovered**, workload-dependent.

### 3. Cache native system/tools rendering and tokenization — cross-request

The existing prompt memo stores **whole** prepared requests and bypasses vision-capable configurations, prefill and unsupported template contexts. Follow-ups change message arrays. Native DeepSeek reconstructs options, renders tool schemas and response format, then encodes prompt text and derives message boundaries (`server/prompt.zig:161–165,215–252`; `server/hf_text.zig:366–393`; `serve/template.zig:266–294,470–480`).

Add a 16–32 MiB host LRU for rendered system/tool bytes, provenance spans and independently safe token segments. Key by tokenizer/template/model identity, salt, ordered schema bytes, tool choice, reasoning budget and generation flags. Require byte-for-byte IDs and identical provenance against full encoding; re-encode boundary overlap where token merges are possible. This saves CPU preparation/TTFT, especially large tool catalogs; measure before claiming milliseconds. Do not duplicate xgrammar’s existing compiled-text cache (`core/lanes/grammar.zig:80`).

### 4. Reuse Engram shard indices and protect hot rows — intra-request and cross-request

Engram already has an LRU, asynchronous io_uring with fallback, in-flight suppression and bulk-admission protection. Its configured capacity is 524,288 records **per layer**, not an unimplemented cache (`scripts/config.sh:140–144,441–442`; `engram_rows_linux.zig:26,76–90,187,219–230`; `forward_engram.zig:75–81`).

The non-gated prefetch loop invokes `shardIndex` separately per layer, each allocating and hashing all layers. `shardIndexAll` exists and the gate already uses it (`engram_host.zig:113–130,151–158`; `engram_gate.zig:386–392`). Reuse that implementation and retain a bounded 8–16 MiB cache of frequent shard-index vectors, keyed by exact four-token context, map identity, layer and rank/world (`engram_hash.zig:4–10`). Avoid increasing row capacity. Expect lower CPU/hash work and potentially fewer NVMe stalls; first prove this path is exercised under `ENGRAM_GATE=1`.

### 5. Enable bounded vision embedding reuse — retries and multi-turn

The worker-side encoder already hashes raw bytes with SHA-256 and stores BF16 embeddings, grid and row metadata in a byte-budgeted CPU LRU. Default is zero; `start.sh` forwards the knob (`scripts/config.sh:243`; `start.sh:121–131`; `tools/vision/vision_encoder.py:57,104–131,342–371,455`).

Trial **64 MiB on Rank 1**, not gigabytes. Preserve model/preprocessing identity and clear on reload; scope by trust boundary where necessary. Exact repeated image bytes skip the encoder and host copy, not transmission or changed surrounding text. Compare cached versus uncached encoder timing in existing logs; do not infer a gain on text-only traffic.

### 6. Cache stable remote compressed rows — intra-request, then shared-prefix reuse

`kx_dense` is selected by **window rows ≤16 or row mode**, not context length alone. Packed dedup sends each selected slot row once within an exchange, not across successive windows (`block_attn.zig:101–120`; `kv/split.zig:61–72,439–465`). Indexer scores and top-k depend on the current rotated query (`block_index.zig:89–109`).

Prototype a 32–64 MiB/rank bounded remote-row cache for immutable completed compressed pages. Key by page generation, source layer, ratio, owner, row and KV format; invalidate on rollback, remap or eviction. Both ranks must coordinate identical collective schedules. Reuse row bytes, **not query-dependent selections or attention outputs**. Potential decode benefit depends on repeated remote selections and measured RoCE bytes; high engineering risk.

## 3. Under-appreciated compute and existing reuse

**DSpark is not universally uncached.** Admission resets pass and depth, then ingests prompt taps. Full-mode snapshots already include draft rings; deployed-default replay mode instead restores the stash and regenerates up to 127 decoder-tail rows, handing taps to the drafter (`draft/lanes.zig:196–215`; `sessions_gpu.zig:154–172,387–394`; `forward_types.zig:6–8`; `target.zig:621–627,691–700`; `scripts/config.sh:173–174`).

A later experiment could retain exact replay-boundary projected draft rings instead of repeated `main_proj`/normalization, capped at 32 MiB. Require matching replay cone, committed positions, drafter weights and valid window; never reuse stochastic proposals or mutable Markov/depth decisions. Existing batched projection explicitly checks bitwise parity (`dspark_slots_ingest.zig:75–128`). Calibration is already shape/config keyed (`serve_engine.zig:118–130,238`).

Likewise, RoPE tables already exist, CUDA graphs are cached by rows/context bucket with memory admission, and compressed/index keys are separate stored pools (`block_attn.zig:33–35`; `graphs.zig:1,200–239`; `kv/layout.zig:61–62`). Avoid blanket additional graph or position caches.

## 4. Ranked implementation candidates and Go/No-Go

| Rank | Smallest change | Proposed Go/No-Go |
|---|---|---|
| 1 | Enable `SESSION_MARKS=1`; replay identical salted mixed-turn trace | ≥40% reduction in `prompt_changed` lost tokens; ≥20% lower affected p50 TTFT; ≤2% C4 throughput regression |
| 2 | Enable 64 MiB vision LRU; repeat identical images with changed questions | ≥90% warm exact-image hits, identical embeddings, ≥50% lower encoder time; reject if memory pressure rises materially |
| 3 | Instrument native render/tokenization and prototype 16 MiB system/tool memo | ≥30% lower repeated preparation CPU time, measurable TTFT reduction, zero ID/span/mark mismatches |

Across all experiments preserve deterministic correctness, needle accuracy, zero restore errors and at least 4.5 GiB Rank 1 available during stress; measure disk writes and cold-request p95 separately.

**Files inspected:** deployment `.env`, scripts, vision encoder, both research reports, metrics dump, and cited TensorFold session/store, KV, DSpark, Engram, attention, template, grammar and graph implementations. Read-only; no SSH, edits or benchmarks.

**Confidence:** 0.94 on implementation and metrics interpretation; 0.65 on prospective gains pending trace replay.

**Next step:** run the existing marks-off/on comparison first, preserving the exact request order, salts, model and generation settings, and capture before/after counters rather than relying on cumulative cache ratios.
