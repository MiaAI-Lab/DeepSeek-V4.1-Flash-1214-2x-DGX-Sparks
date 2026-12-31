> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Micro26 on two DGX Sparks

This is an opt-in test build for DeepSeek V4.1 Flash 1214 EXL3 mul1, SM121, TP2. The serving recipe starts with its existing defaults. The experiments need measurements on both GPUs. Nothing in the test driver starts a service.

| Role | Recipe | Docker tag |
|---|---|---|
| Original eight-PR control | `6f4230c` | `tensorfold-dsv41:dsv41-mul1-tp2-44f5e7f96d3a` |
| Same-image control and candidates | `integrate/micro26` | `tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a` |

The built candidate ID is `sha256:efd73fd4cc6d67f74a04fb4d82dcf4fa03f3697dad06c337644c4a1d56efaafd`. The original control on the builder is `sha256:e7bcbaaf874e5118baf41b7715332c80efa4b61d30e6162659f0c682ad6109d9`.

Both use TensorFold `83b5b7f186570f74066f31454b43f499d54a8628`. The integration starts with #316, #331, #334, #338, #339, #341, #342, #343 and #344. The assembled candidate engine has Git tree `8fe87c159d9356ebe0e545c538cc83f1c9b56be5`. The Docker hash covers the patches, Dockerfile and pinned build inputs. The test driver and #318 preparation scripts run outside the engine image.

## Start with the controls

1. Use a test pair configured per the [recipe](README.md). Keep the same weights, packed shards, grammar, fabric, memory limits, graph buckets and six slots on every arm. Keep separate test state, logs, session directories on both nodes and an isolated copy of the prepared assets. Keep any active service out of the experiment. The ordinary start and prepare scripts can stop a server and synchronize files.
2. Load the image on both test nodes. A Docker delta requires the exact layers of `nvcr.io/nvidia/pytorch:26.07-py3` already present. The base image ID on the builder is `sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c`. Verify its checksum before `docker load -i micro26.tar`. A full `docker save` of the candidate is the fallback when layers are missing. Compare full image IDs across ranks.
3. Use the integration checkout for the commands below. Configure the actual worker, paths and network using your test environment or `scripts/local.sh`. Every generated arm sets `PREPARE=0` for an already prepared pair. **Never prepare the rc tag from this checkout.** Automatic preparation would rebuild the new recipe under the old tag. Prepare the original from its own checkout if needed.
4. Check the files on each Spark with its local path. Compare the printed IDs and cubin digests across ranks. For ordinary arms compare the cubin digests with a clean Triton reference too. An absent swap marker by itself cannot prove the files are original.

```bash
python3 -IB tools/micro26.py list
python3 -IB tools/micro26.py check
python3 -IB tools/micro26.py matrix --json > arms.json
python3 -IB tools/micro26.py preflight base --assets "$ASSETS_DIR"
mkdir -p runs
python3 -IB tools/micro26.py env base --drafts 0 --defer 14 > runs/base.env
( source runs/base.env && DRY_RUN=1 ./start.sh )
```

Inspect the dry run on the test head. After the preflight on both ranks, a real test start uses `( source runs/base.env && ./start.sh )`. Generate a new file and start afresh for every leg. The environment sets the six-slot configuration, `EXPERT_TOPP=0.85`, FP8 dense prefill, 512 mixed rows and the other controls in COMMON. Unspecified machine settings still come from the local recipe. Save effective rank settings without secrets.

## Device checks before serving

The test executables are separate ARM64 files. Use the supplied binaries or run `bash tools/build_micro26_probes.sh /path/to/empty-output` on a compatible ARM64 Docker builder. The builder compiles the same patched TensorFold sources for SM121. Run these probes separately on each idle test GPU, with the binary directory in `PROBES` and its absolute paths accessible to Docker.

```bash
image=tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a
probe() {
    docker run --rm --network none --gpus all -v "$PROBES:/tests:ro" \
        --entrypoint "/tests/$1" "$image" "${@:2}"
}
probe tf-dsv41-test symbols
probe tf-dsv41-test ix-wp-bits
probe tf-dsv41-test x3ld-epi 1,2,3,4,5,6,12,16 31
probe tf-dsv41-test mhc-probe 16
probe router
probe merge
```

* router runs the real row tiles for 1–16 rows, 128 and 384 experts, with ties, random inputs and pruning. It compares logits, picks and weights byte for byte, checks the shared-first grouping independently on the CPU and checks ticket reuse. Watch the 28/35-pick and 32/36-pick transitions.
* merge compares both selection kernels and the direct layout with a signed-key CPU sort. It includes exact ties, missing keys, poisoned gaps, partial lists, 512 and 2,048 winners and one through nine splits. The first timing compares the existing kernel with caching. The second compares cached gather with direct reads.
* The two CUDA probes print medians of ten warmed launch batches per arm with alternating order. They are synthetic. They cannot measure service overlap or model quality. The test-only fixture extension in this runner checks nine expert variants on pruned, maximally spread and repeated routes. It includes all three fill widths and two capped grids with the down read-ahead held at two. Repeat with real requests and captured graphs.
* The Engram startup check repacks the actual BF16 weights on each rank, checks round trips and validates sample GEMMs. Check the additional memory and the index projection's tested row mask. A failed check or an empty mask disqualifies that configuration. Keep the separate lossy Engram mode off.

## Pick one change at a time

Use `rc` for original-image A/A, then `base` for same-image A/A. Compare `rc` with `base` before measuring any opt-in. Inactive flags can still affect compiled code and register use. The [settings table](README.md) gives every option. Use `python3 -IB tools/micro26.py list` for exact arm definitions.

| Engine patch | Review branch suffix | Arms and first comparison |
|---|---|---|
| 0160 | catalog | Four missing launch records and selector geometry. No performance switch. |
| 0161 | projections | `engram`, `index`, then `projections`. Focus on R2–4 and actual index hits. Check roughly 150 MiB extra per rank for Engram. |
| 0162 | experts | `grid` alone. Compare `read2`, `wide`, `wide2`, then `fill1/2/4` against `wide2`. Fill uses idle blocks, so leave the grid cap off. |
| 0163 | prefetch | `prefetch` moves Engram I/O with a writer present. `ahead` prefetches v3 expert weights. Include both 512 and 2,048-row segments. |
| 0164 | waiters | `waiters` bounds blocks waiting at mHC tails. Check long repeated graphs for stalls. |
| 0165 | merge | `merge` then `direct`. Only 2–8 splits of 512 use the direct layout. Verify the gather fallback above eight. |
| 0166 | attention | `few` for R1–4 and `write` for R3–32. In `both`, few takes precedence at R3–4. Verify actual dispatch. |
| 0167 | router | `match` for ≤32 folded picks. `router` for R9–16 backbone GEMV. |
| 0168 | draft | `markov`, `split2` and the existing threshold control `split4`. Check actual five-row draft launches. |
| 0169 | rotation | `rotation` on prefill. Include masked picks and the unaligned scalar fallback. |
| 0170 | search | `search` vs base, `index_first` vs index. Measure exposed join waits. |
| 0171 | profile | Fix pricing and record prompt pieces as described below. Diagnostic only. |
| #318 | stream-search | `stream`, `stream_merge`, `stream_direct`. Separate asset preparation required. |

For small effects, measure `solo` (projections, waiters, grid and match), `pair` (write plus fill4), `four` (write plus router) or `cold` (direct, rotation and ahead) and remove one change at a time. The names describe the workload, never a change in slot count. R counts rows including padding.

## Keep draft pricing and greedy output comparable

Historical #316 at four slots and the RC at six differed in 11 of 23 drafts-on cases. Drafts-off comparisons matched. A cold versus repeat mismatch within the RC also needs a matched control. These observations do not isolate a patch. Repeat A/A at the same slot count with `--drafts 0` and `--drafts 1`. Repeat each affected pair with `--defer 14` and `--defer 0`. A control that changes on its own is inconclusive.

For each comparison use one compatible, immutable six-slot table at the same path under the mounted `/cache` on both nodes. After sourcing each environment, set `export CALIB=zig CALIB_FILE=/cache/calib/fixed.json` to read that file. With the candidate, `CALIB=measure` plus the same `CALIB_FILE` also measures and saves live prices while planning from the fixed table. Check the log for the actual chosen cost table. A normal `CALIB=zig` start without a fixed file can select different tables per arm. Use `TF_DSV41_PROFILE=/cache/unique-leg.json` only in a separate diagnostic pass. The profile covers eager calls and prompt pieces and is written on graceful close. Disable profiling for timing.

```bash
# Run the first record on A and the second after a matched restart on B.
python3 -IB tools/exact.py record --streams 4 --drafts off --label A --out runs/a.json
python3 -IB tools/exact.py record --streams 4 --drafts off --label B --like runs/a.json --out runs/b.json
python3 -IB tools/exact.py compare runs/a.json runs/b.json
```

`--drafts` on the recorder is a label. Set the engine mode with the environment generator and verify observed drafts. Require server token hashes. Save the first divergence, row bucket, graph flags, rank logs and cold or cached state. Repeat with drafts on. Do not promote an unexplained mismatch.

## Time only after parity

Use balanced A/B/B/A restarts with the same prompt order, budget, clock conditions, image labels and cold or warm state. Warm both sides identically. Reuse a salt only when the prefix and session cache state match. Give every run a unique filename.

```bash
python3 -IB tools/bench.py --suite decode,multi --streams 1,2,4 --reps 3 \
    --decode-tokens 512 --salt paired01 --label A1 --out runs/a1.json
python3 -IB tools/bench.py --suite prefill --prefill-sizes 8192,32768,95824 \
    --reps 3 --salt cold01 --label A1 --out runs/a1-cold.json
```

Keep raw requests and compare per-round latency, emitted tokens per round, draft acceptance, writer gap p95/p99, cold and cached first-token latency and both ranks' peak memory. Reject foreign traffic and accidental cache hits on cold tests. Repeat with a writer present, four writers, and a six-slot stress pass. Require a gain larger than same-day A/A variation with a paired interval excluding zero. A fast kernel alone is insufficient.

## Isolate #318

The existing #318 CUDA source is an optional, reversible test path. The image does not replace the Triton files. Start with a separate clean copy of both ranks' test assets. On each rank compare on the device before installation.

```bash
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" \
    -v "$ASSETS_DIR:/assets:ro" -v "$PWD/tools/stream_search:/src:ro" \
    --entrypoint python3 "$image" /src/swap.py check /assets
```

For `stream` arms set distinct test-only `ASSETS_DIR`, `WORKER_ASSETS_DIR` and `STATE_DIR`. Prepare once on the idle candidate pair with `STREAM_SEARCH=1 STREAM_RB=2 ./scripts/prepare.sh` under the selected environment. It compares on the head, records verified backups, then syncs to the worker with deletion enabled. Never target shared assets. Run preflight on both ranks. Restore on the candidate pair by preparing with `STREAM_SEARCH=0` and rechecking both original digests. Toggling the variable with `PREPARE=0` cannot change installed cubins.

## From measurement to a pull request

Use the integration branch for screening. The independent branches use #316 `937dbe8` and one common fix `fix/micro26-catalog`. Each `perf/micro26-<suffix>` adds an independent review batch on that fix. `test/micro26-stream-search` is based directly on #316 and is for feedback on #318. No pull requests were opened. Keep the upstream notices and the per-patch source links.

Rebase the winning review branch onto the current upstream after the catalog fix lands, check patch numbering, regenerate against any intervening engine changes and rerun the gates on that branch. The RC includes #341 and other fixes absent from the #316 comparison base. The separate patches each update shared environment and launch counts. Combining several standalone patch files requires reconciling those counts and the patch context. The integration branch already contains that reconciliation. Include the exact commit, image ID, settings, output comparisons and repeated measurements in the PR.
