<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0076`).

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 76 CUDA/Zig patches (`zig/patches-upstream/0001`–`0076`), TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision`, on rank 1 by default via `VISION_ON_WORKER=1`).
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `2.62 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`). With `VISION_ON_WORKER=1`, head `MemAvailable` stays `>= 4.26 GiB` under full speed + quality load (safely above `FLOOR_GIB=3.5`).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (`spark5` + `spark6`, dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, strictly 100% unbiased sampling):

### Decode — SparkDash Prose (`temp 0.7`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **64.5** | **64.5** | `270 ms` |
| **×2** | **91.8** | **47.6** | `423 ms` |
| **×3** | **102.7** | **37.5** | `562 ms` |
| **×4** | **117.9** | **31.4** | `684 ms` |

### Prefill — SparkDash (2K → 256K)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **2K** | `2,068` | **3,010.2** | `911 ms` |
| **4K** | `4,114` | **2,734.2** | `1.73 s` |
| **8K** | `8,208` | **2,920.1** | `3.03 s` |
| **16K** | `16,402` | **3,021.9** | `5.65 s` |
| **32K** | `32,788` | **3,016.1** | `11.09 s` |
| **64K** | `65,554` | **2,915.1** | `22.71 s` |
| **128K** | `131,090` | **2,712.9** | `48.55 s` |
| **256K** | `262,160` | **2,375.6** | `110.58 s` |

### Decode — Non-Greedy Prose (`T=1.0`, thinking on) & Additional Workloads

| Benchmark | Result | Notes |
| --- | ---: | --- |
| **Prose `T=1.0` (`top_p=1.0 / 0.95`, C=1..4)** | **60.4 / 82.9 / 98.9 / 112.6 tok/s** | up to **65.5 tok/s** C=1, **115.1 tok/s** C=4 |
| **Code `T=1.0 / T=0.7` (`top_p=0.95`, C=1)** | **86–93 tok/s** | up to **99.0 tok/s** peak |
| **OpenAI `prediction` Copy-Drafting (`T=0`, C=1)** | **196.4 tok/s** | **2.07×** speedup vs `95.0 tok/s` off (0 diffs; `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`) |
| **`tools/bench.py` Decode C=1 / Multi C=4 (`T=0`)** | **55.9 / 119.3 tok/s** | **124.7 tok/s** peak C=4 |
| **Structured `T=0` (C=1)** | **131.6 tok/s** | exact greedy SHA parity |
| **Needle-in-a-Haystack (8K / 32K / 128K)** | **3/3 PASS** | `2,621–2,745 tok/s` prefill |

### Verified Baseline vs. Optimized Comparison (2× DGX Spark, `reps=6`)

We benchmarked the `2× DGX Spark` cluster (`121.625 GiB` unified memory per node, `gb10-clock-cap` at `2200 MHz`, dual-rail 200 GbE RoCEv2) across repeatable controlled sweeps (`reps=6` medians, [ctx-eval-bench](https://github.com/Mikehutu/ctx-eval-bench) at `32K` / `128K` / `256K`).

**What changed and why (plain-English summary):**
- **`VISION_ON_WORKER=1` (new default):** Each Spark shares one 121 GiB memory pool between CPU and GPU. The head Spark already runs the HTTP server, tokenizer, and session store, so keeping `dsv41-vision` on the head pushed `MemAvailable` down to `2.955–3.049 GiB` (below `FLOOR_GIB=3.5`). Moving `dsv41-vision` to the worker over ConnectX-7 adds `+1.2–1.3 GiB` of head headroom (`>= 4.26 GiB` min) with zero decode penalty and passing vision checks.
- **`POOL_TOKENS=1572864` (1.5M KV pool):** Gives +50% more shared KV capacity than `1.0M` (`1048576`) while keeping both Sparks safely above `FLOOR_HARD_GIB=2.0` (`4.27 GiB` head min, `3.04–3.75 GiB` worker min). `2.0M` (`2097152`) pushed both Sparks below `3.5 GiB` (`3.18 / 2.70 GiB`) and is not recommended with `VISION=1`.
- **`DERISKED=1` (`DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`):** `DERISKED=0` remains the default for Quick Start compatibility. When you need top long-context reliability (`256K`), `DERISKED=1` scored **`100.0%` (`7/7` PASS at `256K`)** vs **`85.7%` (`6/7`, `var_track 256K = 0%`)** on stock `1214`, plus `100.0%` (`14/14`) on Tier-1 (`32K, 128K`) in 2 of 3 full runs, `12/12` coding in 3 of 3 runs, and `0` special-token leaks in 3 of 3 runs.
- **Scoped `POSIX_FADV_DONTNEED` in `scripts/prepare.sh`:** TensorFold opens weights and Engram files with `O_DIRECT` (bypassing the Linux page cache), so steady-state cache stays low. After `prepare.sh` copies or packs ~300+ GiB, Linux leaves copy buffers in RAM. `prepare.sh` now drops page cache (`DROP_PAGE_CACHE=1`) strictly on regular files inside `$MODEL_DIR`, `$PREPARED_DIR`, and `$HEAD_ENGRAM_DIR` (head) and `$WORKER_MODEL_DIR`, `$WORKER_PREPARED_DIR`, and `$WORKER_ENGRAM_DIR` (worker)—never on parent mounts or `HF_CACHE/hub`.
- **Expert pruning (`EXPERT_TOPP=0.85`) and FP8 dense prefill (`PF_DENSE_FP8=1`):** MoE top-p pruning skips low-weight experts per token so the GPU reads fewer bytes from memory. Raising `EXPERT_TOPP` to `0.90` on stock `1214` fixed `32K` `var_track` (`100%` Tier-1), but slowed decode by `-2.9%` to `-9.6%`. Setting `EXPERT_TOPP=1.0` cost `-3.6%` to `-10.7%` decode without fixing `var_track_32768`. Turning `PF_DENSE_FP8=0` slowed 8K–128K prefill by `-5.1%` to `-6.0%`. Both defaults stay `EXPERT_TOPP=0.85` and `PF_DENSE_FP8=1`.

| Metric | Condition (Temp / Thinking) | Baseline `1214` (`1.0M`, `VOW=0`) | Std-`1214` + UMA (`1.5M`, `VOW=1`) | `DERISKED=1` + UMA (`1.5M`, `VOW=1`) |
| --- | --- | ---: | ---: | ---: |
| **Short TTFT** | Short prompt | `178.40 ms` | `186.45 ms` | `180.20 ms` |
| **Decode C=1 Prose** | `T=1.0`, Thinking ON | `53.51 tok/s` | `53.66 tok/s` | `54.04 tok/s` (`52.64` A/B) |
| **Decode C=1 Prose** | `T=1.0`, Thinking OFF | `53.97 tok/s` | `52.05 tok/s` | `52.34 tok/s` |
| **Decode C=1 Code** | `T=1.0`, Thinking OFF | `78.67 tok/s` | `91.47 tok/s` | `80.01 tok/s` |
| **Decode C=1 Code** | `T=0.0`, Thinking OFF | `86.96 tok/s` | `87.14 tok/s` | `84.00 tok/s` |
| **Decode C=1 Structured** | `T=0.0`, Thinking OFF | `112.81 tok/s` | `116.73 tok/s` | `115.38 tok/s` |
| **Decode C=1 Copy Prediction** | `T=0.0`, OpenAI `prediction` | `171.88 tok/s` | `172.97 tok/s` | `172.46 tok/s` |
| **Decode C=2 Aggregate (`per-stream`)** | `T=1.0`, Thinking OFF | `76.55` (`39.69`) | `77.22` (`40.45`) | `76.84` (`39.48`) |
| **Decode C=4 Aggregate (`per-stream`)** | `T=1.0`, Thinking OFF | `103.28` (`27.79`) | `102.92` (`27.31`) | `104.32` (`27.55`) |
| **Cold Prefill (`2K / 8K / 32K / 128K`)** | `max_tokens=1` | `1991 / 2565 / 2846 / 2629` | `1997 / 2531 / 2788 / 2635` | `2155 / 2592 / 2846 / 2642` |
| **Extended Prefill (`256K`)** | `ctx-eval-bench` | — | `2,100 tok/s` (`125.73 s`) | `2,097 tok/s` (`125.89 s`) |
| **Reasoning / Coding / Tool Use** | `T=0.0` (Think ON for reasoning; 6 OFF + 6 ON coding) | `10/10` / `11/12` / `4/4` | `10/10` / `12/12` / `4/4` | `10/10` / `12/12` / `4/4` |
| **Long Context Tier-1 (`32K, 128K`)** | `ctx-eval-bench` (`T=0.0`) | `92.9%` (`13/14`) | `92.9%` (`13/14`) | **`100.0%` (`14/14`, 2/3 runs)** |
| **Long Context `256K`** | `ctx-eval-bench` (`T=0.0`) | — | `85.7%` (`6/7`) | **`100.0%` (`7/7`)** |
| **Head `MemAvailable` Min** | Under full `speed,quality` load | `5.121 GiB` (`2.955` A/B ctrl) | **`4.262 GiB`** | **`4.268 GiB`** (`4.276` A/B) |

*Note on `tools/validate.py` `concurrent == solo` check:* Under greedy `T=0.0`, TensorFold matches token-for-token for the first 10–30 tokens, then occasionally diverges on near-tie logits between `M=1` and `M=k` batch kernels (`4/8–6/8` equal across all tested configs, including `EXPERT_TOPP=1.0` and `PF_DENSE_FP8=0`). Keep `validate.py`'s `concurrent == solo` check intact when auditing strict batch invariance.

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~4.4 GiB FP8 KV pool per Spark (~6.2 GiB free RAM after load).
- **Matched GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
# Download the EXL3 mul1 checkpoint (198 GiB) to MODEL_DIR on the head; prepare.sh does not fetch it, only syncs it to the worker
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
./scripts/prepare.sh   # builds Docker image (0001-0076), syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test

# Or serve the DERISKED EXL3 variant (reuses the same packed Engram shards):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED=1 ./scripts/prepare.sh && DERISKED=1 ./start.sh
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
```

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`) |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `SESSIONS`, `SESSION_SLOTS` | `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `256 MiB` RAM + `64 GiB` NVMe `/sessions`) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES` | `1`, `1`, `50` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames, 40K visual tokens; runs on the worker over CX7 by default to free `+1.2–1.3 GiB` head RAM—set `0` to run on `127.0.0.1:18950`) |
| `ROCE_POLLERS`, `PREFILL_PIECES` | `1`, *(unset)* | Optional RoCE poller count (`TF_TP_ROCE_POLLERS`) and prefill chunking (`TF_DSV41_PREFILL_PIECES`) overrides |
| `DROP_PAGE_CACHE` | `1` | Runs scoped `POSIX_FADV_DONTNEED` on served model, prepared, and Engram files at the end of `scripts/prepare.sh` |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5` / `2.0` / `2.0` / `2.0` | Memory admission floors, serve-dip reserve (`4.0 GiB` post-boot required), and `memguard` watchdog |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. You can also cap graph memory growth with `GRAPH_FLOOR_GIB=3.5` and `GRAPHS_MAX=24`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/memguard.sh          OOM memory watchdog on both Sparks
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0076 applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0). Full contributor list in [`CREDITS.md`](CREDITS.md).
