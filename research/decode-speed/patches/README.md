# Draft patches

**Do not start here if you want the gains.** The parts that helped are open pull requests against `main`, listed in [FINDINGS.md](../FINDINGS.md). These files are the drafts behind them, for whoever wants to repeat or continue a test. Each is off by default. All but 0751 and 0710 have run on two Sparks; results are in FINDINGS.md. Their builders report that 0700, 0710 and 0720 pass the engine's host tests, except the 11 that already fail on the base
(`../data/baseline-host-tests.txt`). The builder of 0750 to 0754 reports the same, for each patch and for all five together ([counts](../reports/ideas/README.md#tests)). Expected gains, first tests and stop values are in [IDEAS.md](../IDEAS.md).

## What they apply to

The engine of the measurements: [TensorFold](https://github.com/ashhart/TensorFold) `83b5b7f1`, the 134 patches of this recipe's `main` (`1035d44`, v1.6.1), and the 25 patches in [`base/`](base). **They do not apply to `main` alone**:
three to seven files differ, mostly tables of settings and kernel records.

```bash
# in a clean checkout of the recipe at v1.6.1
P=/path/to/these/notes/research/decode-speed/patches     # not in v1.6.1 itself
cp $P/base/*.patch zig/patches-upstream/
cp $P/0754-kv-keep.patch zig/patches-upstream/     # one patch, or 0750-0754-all.patch
```

The image build then applies everything in order of the numbers.

**Pass the new switches to the containers.** `scripts/config.sh` forwards only names it knows. Add this line behind the one with `TF_DSV41_ACCEPT_LOG`; without it every test measures the unchanged engine:

```bash
for _n in PF_CED_JOIN PF_W2_COMBINE PF_MHC_STORES PF_GM32 PF_GM_HIST EMC_TOPK EMC_LOG PROFILE_ROWS DEPTH ROUTER_R4_WARPS GAP FRONT_SPLIT DEAD_TRACE ROUND_PREFETCH DRAFT_FOLD KV_KEEP; do _v=TF_DSV41_$_n; [[ -z "${!_v:-}" ]] || _out+=("$_v=${!_v}"); done
```

We rebuilt this tree from the three parts and compared it with the engine we measured: no difference. Each patch below applies to it.

| Patch | Applies alone | State |
|---|---|---|
| 0173 to 0176 | in order: 0174, 0175 and 0176 need the ones before them | measured. 0173 changes replies. 0174 and 0175 are #369 and #370 |
| 0700 | yes | final: the parts of both versions, repaired where needed. **Changes the text for a given seed when on** |
| 0710 | yes | final: every part of both versions, repaired where needed. A measurement, not a speed-up |
| 0720 | yes | final: every part of both versions, repaired where needed |
| 0750 to 0754 | yes, each | 0750, 0752, 0753 and 0754 measured, 0751 never ran; `0750-0754-all.patch` holds all five |

**0700, 0710, 0720 and 0750-0754-all conflict with each other** in `cuda_model.zig`, `session_protocol.zig`, `env_validate_test.zig` and a few more: all add settings in the same places. Merge them by hand, check that their
bits in the start message do not overlap, and keep 0720 from starting layer 0 early in windows that 0710 times.

## base/

| Patches | Where they come from |
|---|---|
| 0138 | [#316](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/316) by hackenschere |
| 0146, 0147 | [#331](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/331) |
| 0148 | [#334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) |
| 0150 | [#338](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/338) |
| 0151 | [#339](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/339) |
| 0152 to 0155 | [#341](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341), **an older version**: 0152 here can leave one rank waiting after a disk error. Take the pull request's version for anything but a comparison |
| 0156 | [#343](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/343) |
| 0157, 0158 | [#344](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/344), as they were on 26 December |
| 0160 to 0171 | Kernel trials of 26 December, off by default. Several adapt work by PLI Labs (ProprietaryLegal), Jay Leaton, Robert Wojciechowski and others; each file names its sources |

All of these are under the Apache License 2.0, like the recipe.
