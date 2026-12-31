> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Small-kernel experiments on SM121

These are differential tests on generated inputs. The runner uses the two idle GB10s separately after serving tests. Every launch is local to one GPU. These tests cannot measure token throughput, model accuracy, RDMA overlap, production dispatch coverage or the actual frequency of each fixture. The comparison pairs use the same device and process. They alternate order and have ten warmed timing pairs per shape. See the timing helper, analysis and container entrypoint.

## Reproduction

Use the ARM64 test image `tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a` with ID `sha256:efd73fd4cc6d67f74a04fb4d82dcf4fa03f3697dad06c337644c4a1d56efaafd`. The earlier `micro26-tested.tar` kit provides the image delta and build inputs. The new binary archive contains executables, compiler logs and checksums. The original serving weights are unnecessary. Reserve the test devices first. Never share a GPU with serving traffic.

To rebuild from this directory on the ARM64 build host, run `bash compile-gm32.sh`, `bash compile-w2.sh` and `bash compile-mhc.sh` using the supplied test source archive. These scripts verify its digest, use the pinned image with networking disabled and compile for `sm_121`. For a prebuilt test, extract `probe-binaries.tgz` into an empty directory and enter that directory.

The Docker wrapper uses the included, verified `finish.cubin`. For a manual test with the original parent, the mHC test also needs the serving `_finish_k` with 128 threads, 2,048 B shared memory, `D=5120`, `NB=40`, `COEF=1`, `ITERS=20`, `BLOCK=1024`, `UNROLL=1` and `NORM_FIRST=1`. It is a local Triton AOT asset. Copy the kit’s verified `finish.cubin` to `mhc/finish.cubin`, or use the equivalent local asset as shown. Only use an asset built with the same signature.

```bash
set -eu
image=tensorfold-dsv41:dsv41-mul1-tp2-ecd828a6cd0a
cp "$ASSETS_DIR/aot/cubins/c3f7d9bd4821899776f446a1bcd9119dc41b2910ede1e2c1d8fb80bc12acd325.cubin" mhc/finish.cubin
echo '2ebf111163e9590a76c57f1038442dd78838f84093771e11999cbce80083f0cf  mhc/finish.cubin' | sha256sum -c -
for task in gm32 w2 mhc; do
    (cd "$task" && sha256sum -c "$task.sha256")
    docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" \
        -v "$PWD/$task:/probe:ro" --entrypoint timeout "$image" -k 2 120 "/probe/$task"
done
```

## Routed expert pass size

gm32.cu calls the real `plan_kernel` with caps 64 and 32 and compares both tables against independent CPU grouping. The GPU test specializes `gm3_kernel` and `gm3a_kernel` for 32 members. It preserves 256 threads, two separate inputs for gate/up, 5120 hidden features, 1152 intermediate features per rank, 384 experts, six distinct selections per row, persistent ticket scheduling, K order and the gate limit of 10. Both projection inputs use generated ragged EXL3 matrices rotating through K2 = 3, 4, 5, 6, 7, 8 and 10. All slots use the same test data in both variants.

Uniform, inverse-rank and six-hot-expert routes cover 1, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127 and 128 rows. Concentrated routing deliberately triggers extra passes at the boundaries. The test poisons output, requires a finite, nontrivial baseline and compares every FP16 gate/up result and FP32 down output bit. Timing includes the ticket reset and projection. Planning, input rotation and the downstream combination are excluded. The serving compiler flags are `-O3` from `dsv41_units.zig`. Only the explicit template instantiation list is dropped from the test copy. The test cannot determine a production routing histogram.

## Shared W2 and routed sum

The test measures the FP8 input, stored-trellis, FP32 routed output path. The generator copies the original body and replaces its store block with an ordered six-way sum. The original `combine_add_kernel` stays the reference. The test uses 5120 columns, 1152 intermediate features, K2 = 10 and 12, whole and partial tiles. It preserves six FP32 FMAs in slot order from zero, then adds shared W2 last with `__fadd_rn` and rounds once to BF16. It replays CUDA graphs after changing the weights to zero, extreme values and ordinary FP16-rounded values.

The `fused` path avoids materializing the shared FP32 scratch. `unroll` specializes a separate combine kernel for six slots while retaining the original grid. `linear` also schedules the five column tiles of each row consecutively. Each compares the full W2 and combine time against the original two-kernel path. The `_only` rows time just the combine portion. The synthetic path uses disjoint allocations. Deployment still requires checking scratch aliases, graph dispatch, unsupported shapes and overlap cases.

## mHC partial stores

mhc.cu calls the original producer and the serving Triton finish kernel. The generator keeps all arithmetic unchanged and swaps the last partial stores. Variant 1 packs aligned stores into vectors. Variant 2 adds two unconditional barriers, reuses the input tile for a 64 × 33 FP32 transpose and writes a contiguous output record per warp. Both maintain the original optional column and padding.

The test checks partials, collapsed rows, stream outputs, optional strided taps, all coefficient arrays and the result of the real finish kernel. The timing matrix covers boundary with and without taps, initial and carried streams, 256, 512 and 2048 rows, using a separate destination and BF16 gathers. Extra correctness cases cover partial CTAs, aliased outputs, FP32 gathers and FP32 coefficients. The `finish=1` results include the immediate consumer. Static store instruction counts from `cuobjdump` do not measure dynamic DRAM traffic or shared bank conflicts.
