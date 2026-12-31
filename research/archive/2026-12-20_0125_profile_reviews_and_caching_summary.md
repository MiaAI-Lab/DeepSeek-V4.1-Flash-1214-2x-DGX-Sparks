> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](README.md). Host names, addresses and local paths were replaced.

# DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — `0125` Durable Rollout, Profile Dump, Reviews & Caching Convergence Record

**Date:** 2026-12-20  
**Durable Image Deployed:** `tensorfold-dsv41:dsv41-mul1-tp2-dc301dce2cc2` (patches `0001`–`0125` + `9000`, byte-for-byte verified against `/tmp/tf1214-src` `5861897bb`)  
**Recipe Directory on `<spark0-ip>`:** `~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.int0125` (`memguard.sh` active; `.int0121` kept untouched for instant rollback)

---

## 1. Adopted Patches & Durable State
- `zig/patches-upstream/0122-dsv41-0122-topk-device-draft-overlap-ingest-sfu.patch`
- `zig/patches-upstream/0123-dsv41-0123-exl3-ptx-hoist-smem-x3ld-dense3-pdl.patch`
- `zig/patches-upstream/0124-dsv41-0124-attn-mhc-router-topk-kv-glue-roce-polish.patch`
- `zig/patches-upstream/0125-dsv41-0125-swarm-fixes-temp-scale-greedy-preingest-pdl-calib.patch`
- `scripts/config.sh:563` forwards `X3LD_EPI_PD`, `X3LD_EPI_GU_PD`, `X3LD_EPI_DN_PD`.
- Clean boot via `./start.sh restart`: `354 s`, smoke test `OK: '391'`, `8.6 GiB` available Rank 0 / `7.5 GiB` available Rank 1, `status: ok`, `vision: ok`, zero ephemeral `/tmp/tf-opt` bind-mounts.

## 2. Live Profile Dump Artifacts (`docs/research/profiles/`)
- `calib-stock-38b747bc5bd654fd.json` vs `calib-0125-f008a0bdd41364b3.json`
- `2026-12-20_0125_metrics.txt` & `2026-12-20_profile_0125_metrics_post.txt`
- `2026-12-20_profile_0125_workload.txt`
- `2026-12-20_profile_0125_rank0.log` & `2026-12-20_profile_0125_rank1.log`

Key telemetry:
- `dsv41 diag` (250 rounds): `rows[1..12]=[18,42,90,52,4,4,0,9,1,1,0,21] 13+=8` (`narrow=245`, `wide=12`, `z0=30`) — `rows=3,4` are 56.8% of rounds.
- Calibration `R=1..32` improved `-3.7%..-6.7%` (`R=1`: `22.52 -> 21.69 ms`, `R=16`: `65.37 -> 62.72 ms`), while `R=64` regressed `+2.09%` (`+3.94 ms`) and `slot` regressed `+8.38%`.
- Dual-rail RoCEv2 (`rank1.log:121`): `HCA 0 posted 33896, completed 33896`; `HCA 1 posted 31675, completed 31675`; `still posted 0`.
- Live shared-prefix cache miss (`rank0.log:177`): Req `5b` (`9,912` tok sharing `9,895` identical prefix tokens with `5a`) logged `cached=0 ttft=3.318 cache=prompt_changed at=9895 lost=9895`.
- Observability gap: `serve.zig:397` calls `std.process.exit(0)` on idle HTTP keep-alive sockets, skipping `PHASES`/`WIN_PROF` `deinit()` flushes, and `scripts/config.sh:546` does not forward `TF_DSV41_PHASES_OUT`.

## 3. Independent Review Reports (`#3`)
- Carbon: `docs/research/reviews/2026-12-20_0125_review_carbon.md`
- Neon: `docs/research/reviews/2026-12-20_0125_review_neon.md`
- Convergent (`2/2`) items queued for patch `0126`:
  1. `[HIGH]` `preIngest` / `pre_ingested_mask` stale-state leak, `w.taps` cross-stream race & Rank 1 follower desync under mixed greedy+host-fallback sampled or 1-slot `greedy()` paths.
  2. `[HIGH/MEDIUM]` PTX MCM gap (`atom.release.gpu` vs `atom.acq_rel.gpu` + fence ordering + `x3ld_epi.cu` `*tk = 0` ordering) on last-arriver CTA barriers.
  3. `[MEDIUM]` `PHASES` / `WIN_PROF` SIGTERM flush + `TF_DSV41_PHASES_OUT` forwarding in `scripts/config.sh`.

## 4. Caching & Reuse Convergence Reports (`#4`)
- Synthesis: `docs/research/caching/2026-12-20_caching_convergence_hydrogen.md`
- Individual reports: `docs/research/caching/2026-12-20_caching_{gemini_4_hydrogen,gpt_6_3_astra,grok_4_7}.md`
- Convergent (`3/3`) items queued for Phase 0 & Phase 1:
  - Phase 0: `SESSION_MARKS=1` (recovers `80,950` `prompt_changed` tokens + Req `5b`'s `9,895` tokens at `0` GPU pool growth) and `PROGRAMS_MAX=256`.
  - Phase 1: Fix `server/prompt.zig:235` (`--vision` disabling `prompt_memo` for 100% of text requests), thinking-drop pre-`<think>` mark / turn-end continuity, single-pass `renderInner` provenance / `[system+tools]` memoization, and bounded vision embedding cache when serving VLM.
