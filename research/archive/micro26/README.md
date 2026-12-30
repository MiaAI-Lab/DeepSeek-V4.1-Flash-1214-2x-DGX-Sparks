> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Micro26 build and review

**Upstream through #361.** [Review against the four priorities](../2026-12-27_upstream_356_361_review.md) · Branch compatibility · Model shapes and host tests. Keep the cached-turn work first and W2 as the first ready serving comparison. Test #357 for output consistency separately.

**December 27 follow-up.** [Four-way results and remaining headroom](followup/RESULTS.md) · Separate patch batches · Test kit (SHA-256) · GPU tests and instructions · Recovery checks · [Network counter correction](followup/PORTS.md). Measured cold input throughput rose 10.77% with both changes enabled. The draft and concurrent parity checks remain open.

**ARM64 exports for the next comparisons.** These image deltas require the matching NVIDIA PyTorch 26.07 base. The W2 image has a runtime switch. The mHC test uses two builds. No serving performance has been measured for these trial images.

| Batch | Export | SHA-256 |
|---|---|---|
| Shared W2 and routed sum | 5efe701cddfe | Digest |
| mHC control | 7d273f91f174 | Digest |
| mHC aligned stores | f190bcd26cef | Digest |

The [greedy repeatability analysis](followup/PARITY.md) includes an offline generator for the two shortest sequential differences and the eight concurrent prompts.

**December 27 update.** [Overnight results on both Sparks](overnight/RESULTS.md) · [Kernel and fusion opportunities](overnight/FUSION_REVIEW.md) · [Comparison of 54 repositories](overnight/GITHUB_RECIPES.md).

Use the tested kit and SHA-256 checksum. The new archive contains the corrected expert probe, the unchanged integration image delta and an 18-branch Git bundle. Instructions explain how to verify it and recover the separate sources and numerical evidence for [draft #349](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/349) and [draft #351](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/351). Rebuild the standalone images from their respective branches. The original archive below is kept for provenance. Its expert probe read discarded scratch.

## Original build, December 26

The 337 MiB test kit contains an ARM64 Docker delta, the full recipe and review branches, runtime options and three executable probes. Verify the archive checksum, extract it on a test machine and read START.md. The experiment runbook covers exact-output checks, settings, cold and warm workloads and PR criteria.

When originally built, the following kit had no device timings. The complete image is on `build-host` under `tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a`. For the smaller export, both test nodes need the same NVIDIA PyTorch 26.07 base layers. The image receipt lists its tag, ID and size. The offline verifier checked every included blob, all 52 omitted base digests, both image manifests, the pinned TensorFold revision and eight runtime file hashes against the installed ARM64 environment. The later overnight campaign used the same integrated image and a corrected expert test fixture.

## Where to start

Keep the original RC and same-image controls separate. Verify A/A at six slots, matched pricing, the same cache state, drafts on and off, then repeat affected cases with mHC projection defer 14 and 0. The previous drafts-on differences remain unresolved. Run the corrected probes on both idle Sparks. Then try `engram`, `index`, `grid`, `match` and `waiters` individually before `solo`. Compare `merge` to `direct` on the original search assets before installing the separate #318 variant. See all 35 settings.

The [independent sweep](../2026-12-26_independent_micro_sweep.md) found 1,791 continuous solo rounds above 90K context, with 8.77% of wall time between commit and the next choice. That includes host and waiting time. The three additional ideas implemented here are counting the shared expert once, grouping narrow routes with warp matches, and reading split winners without a gather. The [kernel review](../2026-12-26_community_kernel_opportunities.md) and [cross-repository review](../2026-12-26_community_performance_followup.md) document source timings. At unchanged yield, full exposure of the reported 0.72 ms and 0.164 ms projection savings would move 60.09 to about 61.7 tokens/s. Real exposure, overlap and acceptance are unknown. See the [historical review](../2026-12-26_performance_headroom_review.md) for the assumptions behind the headroom estimates.

## What was built

The integration worktree is `recipe/` on `integrate/micro26`, commit `f766b55`. It carries 12 TensorFold patches over the eight-PR RC and the opt-in #318 recipe adaptation. New optimization controls default off. Launch metadata is corrected unconditionally. The test-only expert fixture is added when building the runner. It does not change the engine image. Short-join scheduling, prompt repartitioning, compact expert tiles, graph-by-graph instrumentation and alternate precision policies remain outside this batch.

| Check | Evidence |
|---|---|
| Reconstructed TensorFold | Full patch replay matched all three expected trees, including the integrated engine. |
| Integrated engine | 42 of 42 steps, 2,507 test passes and 14 skips. 26 of 26 additional steps including the server, device adapter and 28 passing asset checks. Counts are build summaries and may include repeated tests. |
| Isolated gates | The #316 base reproduced two existing catalog failures. The separate fix passed all 684 checks. Every performance and diagnostic branch passed the expanded build and host tests with that fix. |
| Recipe | 236 script checks, 10 swap checks and 4 driver checks passed. The full recipe rerun passed after one variable-memory placement failure under compiler load. |
| CUDA | Runtime build, kernel compilation, attention, rotation, search cubins and native runner interface. Compiled for ARM64 and SM121. |
| AOT planning | 88 candidate parser checks covered 44 configurations on two ranks with four input groups. The complete inventory comparison found zero missing signatures on either rank for the two representative configurations at 1,048,576 tokens. Each rank needed 134 variants with drafts and 127 without. Of eight stream search entries, four multi-split and two one-split records were eligible. Two keep Triton. |
| Portability | Bundle verified, cloned into a fresh repository and checked with `git fsck`. All 13 mail batches reproduced their branch trees using `git am`. All 331 files in the recipe archive matched the clone. |

## How to promote a winner

Review branches and required measurements · Machine-readable parents, source links and patch hashes · All mail patches

The catalog fix targets #316. The 11 performance and diagnostic branches each depend on that fix alone. The separate #318 test branch targets #316 directly. Review a winner against the current upstream, account for intervening changes such as #341 and repeat the output and performance gates on the final standalone build. The original kit targeted combined-image experiments. The [overnight results](overnight/RESULTS.md) identify the subsequent standalone builds and draft PRs.
