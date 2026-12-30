# Archive: older notes, not reviewed

Notes from December 2026 and from the predecessor recipe, kept as a starting point for others. **Nobody has checked them as a whole.** AI agents wrote almost all of them. Many claims have no source, some are guesses, some are wrong.

**How to use them**

- Look here for ideas, mechanisms and places in the code. Do not quote a number from here as a result.
- Search [FINDINGS.md](../decode-speed/FINDINGS.md) and [the hardware page](../hardware/README.md) first. Where they disagree with the archive, they are right.
- When you have checked something from here, move it to one of those two pages and say how you checked it.
- "Production" means one pair of Sparks in daily use. Its numbers are totals only.
- Line numbers and paths refer to code as it was then. Many links pointed to files that are not included and are plain text now.

**Known to be wrong or outdated**

| Claim in older notes | Correct |
|---|---|
| The network is "dual 400 GbE" or 50 GB/s | 196 Gb/s, 24.5 GB/s in all |
| An exchange between the Sparks costs 20 to 45 us | About 12 us |
| `PF_MOE_FP8`, `PF_MOE_BF16_Y` and `PF_ROUTER_TC` are free speed | They change replies |
| 3 ms of a round are idle | That is the draft pass |
| Ideas listed as new | Several were built before or after the note was written. Check the code |

Not included: raw server logs, merged patches, request dumps, and notes on operating our own machines.

## Start here if you look for something

| Note | Title | KB |
|---|---|---:|
| [2026-12-22_research_gap_report](2026-12-22_research_gap_report.md) | Research gap report — docs/research/ (2026-12-22) | 27 |
| [2026-12-22_unvalidated_and_dropped_ideas_index](2026-12-22_unvalidated_and_dropped_ideas_index.md) | Index — unvalidated and silently-dropped ideas (docs/research/, 2026-12-22) | 44 |
| [2026-12-25_unexplored_performance_frontier_roadmap](2026-12-25_unexplored_performance_frontier_roadmap.md) | Unexplored Performance Frontier Roadmap: 2× NVIDIA DGX Spark GB10 (DeepSeek-V4.1-Flash-1214) | 100 |
| [2026-12-26_performance_headroom_review](2026-12-26_performance_headroom_review.md) | Where performance remains on two DGX Sparks | 37 |
| [BENCHMARK_REGISTRY](BENCHMARK_REGISTRY.md) | Hardware-Variation Benchmark Registry (2× NVIDIA DGX Spark / GB10 sm_121) | 60 |
| [INDEX-2026-12-21](INDEX-2026-12-21.md) | Local Research, Reviews & Profile Archive (2026-12-20 – 2026-12-21) | 18 |

## Hardware, kernels and measuring, from the predecessor recipe (1017)

| Note | Title | KB |
|---|---|---:|
| [baseten-ultrafast-plan](recipe-1017/baseten-ultrafast-plan.md) | Implementation plan: four ideas from basetenlabs/deepseek-ultrafast | 61 |
| [benchmark-gaps-and-moe-review](recipe-1017/benchmark-gaps-and-moe-review.md) | Benchmark gaps, Baseten follow-ups and the MoE byte budget: findings and action items | 49 |
| [cuda-kernel-microbenchmark-process](recipe-1017/cuda-kernel-microbenchmark-process.md) | CUDA Kernel Compilation, Block Microbenchmarking & Opcode Evaluation Process (GB10 / sm_121) | 39 |
| [device-accept](recipe-1017/device-accept.md) | Device accept for greedy chain windows (TF_DS_DEVICE_ACCEPT) | 8 |
| [draft-lora](recipe-1017/draft-lora.md) | Runtime LoRA for the DSpark drafter (TF_DS_LORA) | 6 |
| [energy-per-request](recipe-1017/energy-per-request.md) | Energy per request (phase 1: the log line and rank 0's metric) | 8 |
| [engram-staging](recipe-1017/engram-staging.md) | Engram staging to the device (item E, proper) — design verdict | 7 |
| [fused-c-d-scoping](recipe-1017/fused-c-d-scoping.md) | Fused candidates C and D: scope, launch inventory and bit-identity risk | 7 |
| [fused-kernel-rebenchmark-audit](recipe-1017/fused-kernel-rebenchmark-audit.md) | Fused kernel benchmark audit through image 2bb052f | 20 |
| [gb10-hardware-performance-guide](recipe-1017/gb10-hardware-performance-guide.md) | GB10 (sm_121) Hardware Performance & Kernel Design Guide | 26 |
| [kernel-kit-provenance](recipe-1017/kernel-kit-provenance.md) | The kernel kit: what is in it, and where its source is | 6 |
| [measurements](recipe-1017/measurements.md) | Status and measurements | 13 |
| [memory-and-safety](recipe-1017/memory-and-safety.md) | Memory and safety | 7 |
| [prefix-cache-hitrate-review](recipe-1017/prefix-cache-hitrate-review.md) | Prefix-cache hit-rate review | 27 |
| [spill-and-kv-sharding](recipe-1017/spill-and-kv-sharding.md) | Spill v2 and KV sharding (ported, off by default) | 9 |
| [zig-engine](recipe-1017/zig-engine.md) | The engine: what is in the image, and what is not verified | 6 |

## Tests and deployments, 20 to 21 December

| Note | Title | KB |
|---|---|---:|
| [2026-12-20_0125_profile_reviews_and_caching_summary](2026-12-20_0125_profile_reviews_and_caching_summary.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0125 Durable Rollout, Profile Dump, Reviews & Caching Convergence Record | 3 |
| [2026-12-20_exp1_exp2_tuning_and_tp2_research](2026-12-20_exp1_exp2_tuning_and_tp2_research.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — Roofline Tuning Experiments (Exp 1 & Exp 2), Hardware Audit & TP=2 Staggered E | 8 |
| [2026-12-20_opt0122_0123_spark_deployment_findings](2026-12-20_opt0122_0123_spark_deployment_findings.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0122/0123 + Kernel/RoCE Polish Deployment Findings & Research Notes | 14 |
| [2026-12-20_opt0124_swarm_fixes_and_validation](2026-12-20_opt0124_swarm_fixes_and_validation.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0124 Swarm Fixes, Deployment & Validation Receipts | 9 |
| [2026-12-20_opt0126_adjudication_fixes_and_validation](2026-12-20_opt0126_adjudication_fixes_and_validation.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0126 Adjudicated Fixes, Phase 0/1 Caching & Validation Receipts | 8 |
| [2026-12-20_opt0127_tp2_fixes_and_validation](2026-12-20_opt0127_tp2_fixes_and_validation.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0127 TP=2 Optimizations, Build & Validation Receipts | 6 |
| [2026-12-20_opt0128_swarm_tuning_and_validation](2026-12-20_opt0128_swarm_tuning_and_validation.md) | DeepSeek-V4.1-Flash-1214 (2× DGX Spark) — 0128 Post-Swarm Tuning, Build & Validation Receipts | 8 |
| [2026-12-21_external_pr_and_community_repo_audit](2026-12-21_external_pr_and_community_repo_audit.md) | External PR (#307–#309) & 10-Repo Community Audit vs. 0122–0132 | 10 |
| [2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation](2026-12-21_opt0129_0130v2_direct_rdma_swarm_and_tensorpop_validation.md) | 0129 (v1–v3) + 0130v2 Direct-RDMA, Post-Swarm & TensorPop Validation (2× DGX Spark) | 9 |
| [2026-12-21_opt0132_grammar_gpu_direct_rdma_and_swarm_validation](2026-12-21_opt0132_grammar_gpu_direct_rdma_and_swarm_validation.md) | 0132 Post-Swarm Benchmark & Production Validation (2× DGX Spark) | 6 |
| [2026-12-21_opt0133_rowgated_decode_pdl_greedy_chain_and_ram_reclaim](2026-12-21_opt0133_rowgated_decode_pdl_greedy_chain_and_ram_reclaim.md) | 0133 Row-Gated Decode PDL (R<=4), 32-Warp Greedy Draft Chain & Memory Reclaim Validation (2× DGX Spark) | 5 |
| [2026-12-21_opt0133_swarm_ab_matrix_and_0134_falsification](2026-12-21_opt0133_swarm_ab_matrix_and_0134_falsification.md) | Post-0133 Swarm Benchmark Matrix & 0134 Controlled Falsification (2× DGX Spark) | 6 |
| [2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head](2026-12-21_opt0134_0135_midm_lin2_and_dspark_int4_head.md) | 0134 Mid-M lin2 (M=17..64) & 0135 DSpark Full-Vocab Group-32 INT4 Drafter Head (2× DGX Spark) | 13 |

## Reviews and plans, 22 to 27 December

| Note | Title | KB |
|---|---|---:|
| [2026-12-22_repo_review_and_experiment_plan](2026-12-22_repo_review_and_experiment_plan.md) | Repo review and experiment plan (2026-12-22) | 36 |
| [2026-12-25_todo_followup_and_frontier_combined](2026-12-25_todo_followup_and_frontier_combined.md) | Combined Cross-Family Synthesis: todo.md Follow-Up Audit & Unexplored 2× DGX Spark Performance Frontier (2026-12-25) | 39 |
| [2026-12-26_community_kernel_opportunities](2026-12-26_community_kernel_opportunities.md) | Small kernel improvements worth combining on two DGX Sparks | 26 |
| [2026-12-26_community_performance_followup](2026-12-26_community_performance_followup.md) | What four other two-Spark builds tell us about performance | 36 |
| [2026-12-26_independent_micro_sweep](2026-12-26_independent_micro_sweep.md) | Second pass over Spark traces and four kernel implementations | 12 |
| [2026-12-27_upstream_356_361_review](2026-12-27_upstream_356_361_review.md) | Upstream PRs #356–361 and the next four performance experiments | 18 |
| [sm-partition](plans/sm-partition.md) | Reading prompts beside writing on a split GPU | 6 |

## Kernel trials of 26 and 27 December (micro26)

| Note | Title | KB |
|---|---|---:|
| [MICRO26](micro26/MICRO26.md) | Micro26 on two DGX Sparks | 12 |
| [README](micro26/README.md) | Micro26 build and review | 7 |
| [PARITY](micro26/followup/PARITY.md) | Greedy output and repeatability | 3 |
| [PLAN](micro26/followup/PLAN.md) | Four-setting prefill follow-up, 27 December 2026 | 2 |
| [PORTS](micro26/followup/PORTS.md) | Worker counter coverage, December 27 | 2 |
| [PROBES](micro26/followup/PROBES.md) | Small-kernel experiments on SM121 | 5 |
| [RESULTS](micro26/followup/RESULTS.md) | Cold prompts, cached turns and GPU kernel tests | 12 |
| [coverage](micro26/followup/coverage.md) | coverage.md | 1 |
| [headline](micro26/followup/headline.md) | Verified long-prompt search and weight prefetch on two DGX Sparks | 2 |
| [method](micro26/followup/method.md) | Which code ran | 6 |
| [quality](micro26/followup/quality.md) | Correctness and hardware | 1 |
| [registry-rows](micro26/followup/registry-rows.md) | registry-rows.md | 2 |
| [writers](micro26/followup/writers.md) | Cached writers | 1 |
| [FUSION_REVIEW](micro26/overnight/FUSION_REVIEW.md) | Where to save work after Micro26 | 27 |
| [GITHUB_RECIPES](micro26/overnight/GITHUB_RECIPES.md) | Faster DeepSeek V4.1 Flash 1214 recipes for two Sparks | 21 |
| [NEW_EXPERIMENTS](micro26/overnight/NEW_EXPERIMENTS.md) | Tests prompted by the second review | 5 |
| [PLAN](micro26/overnight/PLAN.md) | Overnight Spark tests, December 26–27, 2026 | 3 |
| [RESULTS](micro26/overnight/RESULTS.md) | Two-Spark performance results, December 26–27, 2026 | 18 |
| [controls](micro26/overnight/controls.md) | Six-slot controls | 1 |

## Splitting work between two Sparks

| Note | Title | KB |
|---|---|---:|
| [2026-12-20_tp2_adjudication_hydrogen](tp2/2026-12-20_tp2_adjudication_hydrogen.md) | 1. Source-Verified Adjudication of ALL Carbon vs. Neon Disagreements | 22 |
| [2026-12-20_tp2_work_dist_staggered_carbon](tp2/2026-12-20_tp2_work_dist_staggered_carbon.md) | 1. Exact Current TP=2 Symmetry, Duplication & Latency Anatomy | 22 |
| [2026-12-20_tp2_work_dist_staggered_neon](tp2/2026-12-20_tp2_work_dist_staggered_neon.md) | TP=2 Work Distribution, Staggered Execution & Latency-Baked Kernels for DeepSeek-V4.1-Flash-1214 on 2× DGX Sparks | 22 |

## Caching

| Note | Title | KB |
|---|---|---:|
| [2026-12-20_0125_adjudication_caching_hydrogen](caching/2026-12-20_0125_adjudication_caching_hydrogen.md) | Independent Technical Adjudication: Caching & Cross-Request Reuse Reports (0126) | 23 |
| [2026-12-20_caching_convergence_hydrogen](caching/2026-12-20_caching_convergence_hydrogen.md) | Convergence Synthesis Report: Caching & Cross-Request Reuse (DeepSeek-V4.1-Flash-1214, 2× DGX Sparks) | 19 |
| [2026-12-20_caching_gemini_4_hydrogen](caching/2026-12-20_caching_gemini_4_hydrogen.md) | 1. Audit of Current Caching Gaps & Missed Reuse | 19 |
| [2026-12-20_caching_gpt_6_3_astra](caching/2026-12-20_caching_gpt_6_3_astra.md) | 1. Audit of current caching gaps and missed reuse | 11 |
| [2026-12-20_caching_grok_4_7](caching/2026-12-20_caching_grok_4_7.md) | 1. Audit of current gaps | 16 |

## Reviews of patches and results

| Note | Title | KB |
|---|---|---:|
| [2026-12-20_0125_adjudication_reviews_hydrogen](reviews/2026-12-20_0125_adjudication_reviews_hydrogen.md) | Independent Technical Adjudication: 0122–0125 Reviews (Carbon vs. Neon) | 28 |
| [2026-12-20_0125_review_carbon](reviews/2026-12-20_0125_review_carbon.md) | 1. Findings (Severity-First, Exact path:line Citations) | 27 |
| [2026-12-20_0125_review_neon](reviews/2026-12-20_0125_review_neon.md) | Independent Technical Review: 0122–0125 Patches, Validation Receipts & Live Spark Profile Dump | 22 |
| [2026-12-25_roadmap_review_astra](reviews/2026-12-25_roadmap_review_astra.md) | Review verdict | 10 |
| [2026-12-25_roadmap_review_carbon](reviews/2026-12-25_roadmap_review_carbon.md) | Adversarial Technical Review: docs/research/2026-12-25_unexplored_performance_frontier_roadmap.md | 21 |
| [2026-12-25_roadmap_review_opus](reviews/2026-12-25_roadmap_review_opus.md) | Adversarial review: 2026-12-25_unexplored_performance_frontier_roadmap.md | 14 |
| [2026-12-25_unselected_patches_audit_carbon](reviews/2026-12-25_unselected_patches_audit_carbon.md) | Carbon Adversarial Audit: All Results, Open PRs (#331/#334/#338/#339), and Unselected Local Patches (0136–0160) | 136 |
| [2026-12-26_pf_router_tc_root_cause_and_bit_exact_fix](reviews/2026-12-26_pf_router_tc_root_cause_and_bit_exact_fix.md) | 1. Exact Dispatch & Kernel Diff | 16 |
| [2026-12-26_post_overnight_results_and_followup_carbon](reviews/2026-12-26_post_overnight_results_and_followup_carbon.md) | 1. Critical Audit of Current Results (PRs #331–#344 & 2026-12-26 Overnight Findings) | 25 |
| [2026-12-26_step0_4_audit_carbon](reviews/2026-12-26_step0_4_audit_carbon.md) | 1. Audit of Step 0–4 Verdicts — Solid Calls vs. False Negatives & Unexercised Paths | 21 |
| [2026-12-26_step0_4_audit_neon](reviews/2026-12-26_step0_4_audit_neon.md) | Adversarial Systems & Benchmark Audit: 2026-12-26 Step 0–4 Results & Open PR Stack (#331–#344) | 18 |
| [2026-12-26_tradeoff_knobs_fixability_audit](reviews/2026-12-26_tradeoff_knobs_fixability_audit.md) | Ranked Summary Table | 24 |

## Ideas from several AI models, summarized

| Note | Title | KB |
|---|---|---:|
| [opt0122_0123_spark_combined_hydrogen](opt0122_0123_spark_combined_hydrogen.md) | opt0122_0123_spark Swarm Synthesis (8/8 Completed Models) | 25 |
| [opt0126_spark_perf_ceiling_combined_hydrogen](opt0126_spark_perf_ceiling_combined_hydrogen.md) | opt0126_spark_perf_ceiling Synthesis (8/8 Active Panelists) | 27 |
| [opt0127_next_frontier_combined_hydrogen](opt0127_next_frontier_combined_hydrogen.md) | opt0127_next_frontier Cross-Family Synthesis & Adjudication (0127 / 04a31aff438b) | 25 |
| [opt0129_exotic_frontier_combined_hydrogen](opt0129_exotic_frontier_combined_hydrogen.md) | opt0129_exotic_frontier — Eight-Model Swarm Synthesis (google.gemini-4-hydrogen) | 30 |
| [opt0131_post_validation_combined_hydrogen](opt0131_post_validation_combined_hydrogen.md) | opt0131_post_validation Swarm Synthesis (8/8 Active Zone Models) | 29 |
| [opt0133_post_0133_and_community_frontier_combined_hydrogen](opt0133_post_0133_and_community_frontier_combined_hydrogen.md) | Post-0133 & Community Frontier Expansion Swarm — Combined Hydrogen Synthesis | 30 |
| [opt0143_prod_workload_frontier_combined_carbon](opt0143_prod_workload_frontier_combined_carbon.md) | 1. Major Cross-Model Agreements (4–7/7) | 29 |

## The same, each model's own answer

| Note | Title | KB |
|---|---|---:|
| [2026-12-25_todo_followup_and_frontier_gemini_4_carbon](raw/2026-12-25_todo_followup_and_frontier_gemini_4_carbon.md) | 1. Ranked Fixes & Follow-Ups to Try First (Ordered by Expected Impact ÷ Effort/Risk) | 23 |
| [2026-12-25_todo_followup_and_frontier_gemini_4_neon](raw/2026-12-25_todo_followup_and_frontier_gemini_4_neon.md) | 1. Ranked Fixes & Follow-Ups to Try First (Impact ÷ Effort/Risk) | 17 |
| [2026-12-25_todo_followup_and_frontier_gemini_helium](raw/2026-12-25_todo_followup_and_frontier_gemini_helium.md) | 1. Ranked Fixes & Follow-Ups to Try First (Impact ÷ Effort/Risk) | 18 |
| [2026-12-25_todo_followup_and_frontier_gpt_6_1_terra](raw/2026-12-25_todo_followup_and_frontier_gpt_6_1_terra.md) | Findings | 13 |
| [2026-12-25_todo_followup_and_frontier_gpt_6_2_sol](raw/2026-12-25_todo_followup_and_frontier_gpt_6_2_sol.md) | 1. Ranked fixes and follow-ups | 11 |
| [2026-12-25_todo_followup_and_frontier_gpt_6_3_astra](raw/2026-12-25_todo_followup_and_frontier_gpt_6_3_astra.md) | Independent GB10 inference expansion review | 14 |
| [2026-12-25_todo_followup_and_frontier_grok_4_7](raw/2026-12-25_todo_followup_and_frontier_grok_4_7.md) | 1. Ranked fixes and follow-ups | 15 |
| [opt0122_0123_spark_gemini_4_carbon](raw/opt0122_0123_spark_gemini_4_carbon.md) | 1. Four Net-New / Expanded Operational Ideas & Fixes | 16 |
| [opt0122_0123_spark_gemini_4_hydrogen](raw/opt0122_0123_spark_gemini_4_hydrogen.md) | 1. Net-New & Expanded Ideas / Operational Modes | 14 |
| [opt0122_0123_spark_gemini_4_neon](raw/opt0122_0123_spark_gemini_4_neon.md) | 1. Net-New / Expanded Ideas & Operational Modes | 15 |
| [opt0122_0123_spark_gemini_helium](raw/opt0122_0123_spark_gemini_helium.md) | Findings & Expansion Analysis — 0122/0123 + Kernel/RoCE Polish (sm_121 2× DGX Spark) | 15 |
| [opt0122_0123_spark_gpt_6_1_terra](raw/opt0122_0123_spark_gpt_6_1_terra.md) | 1. Net-new or expanded ideas | 11 |
| [opt0122_0123_spark_gpt_6_2_sol](raw/opt0122_0123_spark_gpt_6_2_sol.md) | 1. Four net-new operational ideas | 9 |
| [opt0122_0123_spark_gpt_6_3_astra](raw/opt0122_0123_spark_gpt_6_3_astra.md) | 1. Four expanded ideas and operational modes | 10 |
| [opt0122_0123_spark_grok_4_7](raw/opt0122_0123_spark_grok_4_7.md) | 1. Net-new operational modes | 11 |
| [opt0126_spark_perf_ceiling_gemini_4_carbon](raw/opt0126_spark_perf_ceiling_gemini_4_carbon.md) | Roofline & Telemetry Baseline (0126, Per Spark, TP=2) | 18 |
| [opt0126_spark_perf_ceiling_gemini_4_hydrogen](raw/opt0126_spark_perf_ceiling_gemini_4_hydrogen.md) | Roofline Baseline & Where the Milliseconds Hide | 16 |
| [opt0126_spark_perf_ceiling_gemini_4_neon](raw/opt0126_spark_perf_ceiling_gemini_4_neon.md) | Hardware Byte-Roofline Audit (Per DGX Spark, TP=2, GB10 sm_121, 273 GB/s LPDDR5X) | 18 |
| [opt0126_spark_perf_ceiling_gemini_helium](raw/opt0126_spark_perf_ceiling_gemini_helium.md) | Roofline Baseline: Observed vs. Physical GB10 (sm_121, 273 GB/s) Ceiling | 16 |
| [opt0126_spark_perf_ceiling_gpt_6_1_terra](raw/opt0126_spark_perf_ceiling_gpt_6_1_terra.md) | 1. Performance opportunities and missing reviews | 10 |
| [opt0126_spark_perf_ceiling_gpt_6_2_sol](raw/opt0126_spark_perf_ceiling_gpt_6_2_sol.md) | 1. Net-new performance opportunities | 10 |
| [opt0126_spark_perf_ceiling_gpt_6_3_astra](raw/opt0126_spark_perf_ceiling_gpt_6_3_astra.md) | 1. Expanded performance opportunities and missing reviews | 10 |
| [opt0126_spark_perf_ceiling_grok_4_7](raw/opt0126_spark_perf_ceiling_grok_4_7.md) | 1. Net-new opportunities | 13 |
| [opt0127_next_frontier_gemini_4_carbon](raw/opt0127_next_frontier_gemini_4_carbon.md) | 1. Net-New High-ROI Experiments, Knobs & 0128 Builds | 16 |
| [opt0127_next_frontier_gemini_4_hydrogen](raw/opt0127_next_frontier_gemini_4_hydrogen.md) | 1. Net-New / Untested High-ROI Experiments, Knobs, and 0128 Builds | 15 |
| [opt0127_next_frontier_gemini_4_neon](raw/opt0127_next_frontier_gemini_4_neon.md) | 1. Five Net-New / Untested High-ROI Experiments, Knobs & 0128 Builds | 17 |
| [opt0127_next_frontier_gemini_helium](raw/opt0127_next_frontier_gemini_helium.md) | Findings & Grounded Technical Audit (0127 / 04a31aff438b) | 15 |
| [opt0127_next_frontier_gpt_6_1_terra](raw/opt0127_next_frontier_gpt_6_1_terra.md) | Findings: next steps after 0127 | 10 |
| [opt0127_next_frontier_gpt_6_2_sol](raw/opt0127_next_frontier_gpt_6_2_sol.md) | 1. Five experiments worth running after 0127 | 10 |
| [opt0127_next_frontier_gpt_6_3_astra](raw/opt0127_next_frontier_gpt_6_3_astra.md) | 1. Net-new experiments and builds, ranked | 10 |
| [opt0127_next_frontier_grok_4_7](raw/opt0127_next_frontier_grok_4_7.md) | 1. Net-new experiments | 13 |
| [opt0129_exotic_frontier_gemini_4_carbon](raw/opt0129_exotic_frontier_gemini_4_carbon.md) | 1. Five Net-New / Expanded Ideas & Operational Modes | 16 |
| [opt0129_exotic_frontier_gemini_4_hydrogen](raw/opt0129_exotic_frontier_gemini_4_hydrogen.md) | 1. Net-New / Expanded Ideas & Operational Modes (Mined from Sibling Lanes & 0129 Follow-Ons) | 15 |
| [opt0129_exotic_frontier_gemini_4_neon](raw/opt0129_exotic_frontier_gemini_4_neon.md) | 1. Net-New / Expanded Ideas & Operational Modes (Mined From 0129 + Previous-Model Lanes) | 16 |
| [opt0129_exotic_frontier_gemini_helium](raw/opt0129_exotic_frontier_gemini_helium.md) | 1. Net-New / Expanded Ideas & Operational Modes (Mined From Sibling Research Lanes) | 14 |
| [opt0129_exotic_frontier_gpt_6_1_terra](raw/opt0129_exotic_frontier_gpt_6_1_terra.md) | Independent review | 11 |
| [opt0129_exotic_frontier_gpt_6_2_sol](raw/opt0129_exotic_frontier_gpt_6_2_sol.md) | 1. Net-new and expanded operating modes | 10 |
| [opt0129_exotic_frontier_gpt_6_3_astra](raw/opt0129_exotic_frontier_gpt_6_3_astra.md) | 1. Four expanded optimization ideas | 10 |
| [opt0129_exotic_frontier_grok_4_7](raw/opt0129_exotic_frontier_grok_4_7.md) | 1. Net-new / expanded ideas | 11 |
| [opt0131_post_validation_gemini_4_carbon](raw/opt0131_post_validation_gemini_4_carbon.md) | 1. Remaining High-Leverage Improvements (0131 Stack on 2× DGX Spark) | 16 |
| [opt0131_post_validation_gemini_4_hydrogen](raw/opt0131_post_validation_gemini_4_hydrogen.md) | 1. Net-New / Remaining High-Leverage Improvements | 15 |
| [opt0131_post_validation_gemini_4_neon](raw/opt0131_post_validation_gemini_4_neon.md) | 1. Five Net-New / Remaining High-Leverage Improvements | 14 |
| [opt0131_post_validation_gemini_helium](raw/opt0131_post_validation_gemini_helium.md) | 1. Net-New / Remaining High-Leverage Improvements | 13 |
| [opt0131_post_validation_gpt_6_1_terra](raw/opt0131_post_validation_gpt_6_1_terra.md) | 1. Remaining high-leverage improvements | 10 |
| [opt0131_post_validation_gpt_6_2_sol](raw/opt0131_post_validation_gpt_6_2_sol.md) | 1. Net-new improvements, ranked | 9 |
| [opt0131_post_validation_gpt_6_3_astra](raw/opt0131_post_validation_gpt_6_3_astra.md) | Findings — opt0131_post_validation | 10 |
| [opt0131_post_validation_grok_4_7](raw/opt0131_post_validation_grok_4_7.md) | 1. Net-new improvements | 11 |
| [opt0133_post_0133_and_community_frontier_gemini_4_carbon](raw/opt0133_post_0133_and_community_frontier_gemini_4_carbon.md) | 1. Net-New / Expanded Ideas & Operational Modes (0134–0136) | 16 |
| [opt0133_post_0133_and_community_frontier_gemini_4_hydrogen](raw/opt0133_post_0133_and_community_frontier_gemini_4_hydrogen.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 15 |
| [opt0133_post_0133_and_community_frontier_gemini_4_neon](raw/opt0133_post_0133_and_community_frontier_gemini_4_neon.md) | 1. Net-New / Expanded Ideas & Operational Modes (0134–0136) | 13 |
| [opt0133_post_0133_and_community_frontier_gemini_helium](raw/opt0133_post_0133_and_community_frontier_gemini_helium.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 13 |
| [opt0133_post_0133_and_community_frontier_gpt_6_1_terra](raw/opt0133_post_0133_and_community_frontier_gpt_6_1_terra.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 10 |
| [opt0133_post_0133_and_community_frontier_gpt_6_2_sol](raw/opt0133_post_0133_and_community_frontier_gpt_6_2_sol.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 10 |
| [opt0133_post_0133_and_community_frontier_gpt_6_3_astra](raw/opt0133_post_0133_and_community_frontier_gpt_6_3_astra.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 10 |
| [opt0133_post_0133_and_community_frontier_grok_4_7](raw/opt0133_post_0133_and_community_frontier_grok_4_7.md) | 1. 3–5 Net-New / Expanded Ideas or Operational Modes | 12 |
| [opt0143_prod_workload_frontier_gemini_4_carbon](raw/opt0143_prod_workload_frontier_gemini_4_carbon.md) | 1. Four Net-New / Expanded Architectural & Operational Modes | 15 |
| [opt0143_prod_workload_frontier_gemini_4_neon](raw/opt0143_prod_workload_frontier_gemini_4_neon.md) | 1. Net-New / Expanded Ideas and Operational Modes | 14 |
| [opt0143_prod_workload_frontier_gemini_helium](raw/opt0143_prod_workload_frontier_gemini_helium.md) | 1. Net-New / Expanded Ideas and Operational Modes | 13 |
| [opt0143_prod_workload_frontier_gpt_6_1_terra](raw/opt0143_prod_workload_frontier_gpt_6_1_terra.md) | 1. Net-new or expanded ideas | 11 |
| [opt0143_prod_workload_frontier_gpt_6_2_sol](raw/opt0143_prod_workload_frontier_gpt_6_2_sol.md) | 1. Net-new operating modes | 9 |
| [opt0143_prod_workload_frontier_gpt_6_3_astra](raw/opt0143_prod_workload_frontier_gpt_6_3_astra.md) | 1. Four expanded ideas and operational modes | 11 |
| [opt0143_prod_workload_frontier_grok_4_7](raw/opt0143_prod_workload_frontier_grok_4_7.md) | 1. Net-new ideas | 11 |

## Working notes

| Note | Title | KB |
|---|---|---:|
| [notes](working/notes.md) | Notes — research-gap review (docs/research/) | 13 |
| [todo](working/todo.md) | Follow-Up Investigation & Re-Test Roadmap (2026-12-25) | 26 |

## Data

| Files | What |
|---|---|
| [profiles/](profiles) | Cost tables that the engine measured for each build, and host times per phase |
| [ab-perf-v1.6.1/compare.json](ab-perf-v1.6.1/compare.json) | One comparison of two builds, two starts each |
| [2026-12-26_community_patch_checks.csv](2026-12-26_community_patch_checks.csv) | 329 patches of other projects and whether they apply here |
| [2026-12-26_performance_headroom_review.csv.gz](2026-12-26_performance_headroom_review.csv.gz) | Data behind the headroom review |

## Where the rest is

- Raw results of the predecessor recipe: [its `runs/` folder](https://github.com/volfco/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/tree/main/runs). The notes in `recipe-1017/` come from there and are under the Apache License 2.0, like this recipe. Paths that start with `runs/` or `continue.md` refer to it.
- The [GLM recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-DGX-Sparks/tree/main/docs) has more notes on Sparks. It is under the AGPL, so we link to it and copy nothing.
