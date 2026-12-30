> **Five patches for the decode round, 0750 to 0754.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. Patches: ../../patches/075*.patch. The scripts named out/... are in ../../tools/. The test plan is in ARMS.md.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# 0750 to 0754: five test patches for the decode round

Base `ce801c33`. Labels: **M** measured (where), **C** computed, **G** guessed. No GPU here: **not one speed below is measured on a Spark**.
C times are bytes over 231 GB/s (the brief's figure). One stream, 96K of context, two ranks. Wanted: 3.1 ms less a round.

**In short.** All five are off by default and were tested on the host. If every one of them reached its upper figure, together they
would save about 0.5 ms net of the new exchanges (C): they do not reach 70 tokens/s. `ARMS.md` finds out in six server starts whether they pay.
**`scripts/config.sh` does not pass the new names to the containers: without the line in `ARMS.md` every arm measures the base.**

| # | What it does | Switch and values | Expected, basis | Proven on the host | Only a GPU can say | Biggest risk |
| --- | --- | --- | --- | --- | --- | --- |
| 0750 | Both ranks share the KV and Q projections and mHC's sums, which both compute whole today | `TF_DSV41_FRONT_SPLIT` = `off`, `probe`, `mhc`, `wkv`, `all` | `mhc` 0.11 ms, `wkv` 0.11, `all` 0.60 before and 0.18 after 40 exchanges of 10.4 us counted in full (C) | each output column computed once, at the old K split; same exchanges on both ranks; coefficients sent before they are read | bits equal, price of an exchange | an exchange costs more than half a projection saves |
| 0751 | Trace only: what the state at layers 16 to 32 says of the next draft | `TF_DSV41_DEAD_TRACE` = a path | 0; a probe would bring 0.14 to 0.27 at 30% found (C, CACHING.md 3.2) | the program but for five copies; the file's layout; the scorer on made-up traces | whether the signal exists | none for serving; a traced run is slow |
| 0752 | L2 prefetch of the drafter's first block behind the head, of layer 0 behind the draft pass, with timers | `TF_DSV41_ROUND_PREFETCH` = `off`, `time`, `layer0`, `draft`, `both` | 0.08 ms (G: another study's L2 model) | order of events and launches; nothing on main waits | whether the lines are still there | later loads push them out |
| 0753 | One matrix a drafter block for `main_proj`, `main_norm` and `wkv` | `TF_DSV41_DRAFT_FOLD` = `off`, `bf16`, `fp8` | `fp8` 0.085 ms, 19.6 MB less (C); `bf16` none | the algebra on a small drafter; only the ingest changes | acceptance | fewer accepted drafts: 0.3 points cost all of it (C) |
| 0754 | The 512 selected KV rows stay in L2 for the 4 to 6 layers that read them | `TF_DSV41_KV_KEEP` = `off`, `after`, `before` | 0.04 ms when a window's rows pick the same, 0.115 when they do not (C) | the launch gets the rows, pages and slots the attention gets; each keep has its release | survival, and whether a hint on a line already in L2 counts | GB10 may ignore the priority |

Every switch: unset, the program is the base's, launch for launch and argument for argument, for the row counts tested (a SHA-256 of the
emitted calls, taken from the untouched base, pinned in each patch's test; 0752 changes no program, and its test shows that it makes no
driver call). Not provable here: that the binary runs equally fast with new code beside it. All settings go through
`platform/environment.zig` and the rules table, are refused when malformed, and are compared by both ranks at the start.

## 0750 `0750-front-split.patch`

**Code.** `front_split.zig:102` (this rank's blocks, `front`), `:158` to `:191` (mHC part, tails, exchange), `:211` (settings both ranks compare);
`block.zig:577` (K split of the whole group, `kSplits`); `block_attn.zig:306` (projections); `block_moe.zig:73`; `mhc_part.cuh` (two kernels, 108 and
102 registers, 20,656 B static, no spill: M, nvcc 13.3 for sm_121; the 16 existing mHC kernels keep their machine code: M).

- `mhc`: rank 0 sums 16 of the 24 outputs, rank 1 the other 8; the finished coefficients (64 B a row) ride behind the next exchange. No new
  exchange. 75 of 80 sites; windows of 6 rows and more stay whole because of `TF_DSV41_MHC_PROJ_DEFER=14`. The slower rank saves 24.6 MB (C).
- `wkv`: 32 layers without an indexer, halves gathered on the side stream, 26.2 MB (C). `all`: every layer, `wq_a` too, one exchange on the
  main stream a layer, 139 MB with mHC (C). `probe`: the base's launches plus that exchange and its unpacking.
- **Left out:** the compressor. It runs in cuBLASLt (`float_linear.zig`), whose sums for a column range are not provably the same.
- Falls back to whole windows past 16 rows, or when a needed setting is missing; the log says why once.

**Spark test.** 1. `probe` against `time` (ARMS.md, arms 1 and 2), window time from the log. **Kill** above 0.5 ms a round: then only `mhc` stays, the
one part without an exchange of its own. The 40 exchanges alone are 0.42 ms (C), so this will be close. 2. Bits: `accept_same.py` must find the drafter's
confidences equal to five digits in every round, against the base; one difference kills the word. `TF_DSV41_LAYER_HASH` is no help: a traced
program runs whole (`front_split.zig:47`). 3. Speed: **pass** at a window 0.08 ms shorter (`mhc`, `wkv`) or 0.15 ms (`all`).

## 0751 `0751-dead-trace.patch`

**Code.** `dead_trace.zig:40` (copy at layers 16, 20, 24, 28, 32), `:147` (after a window), `:215` (whose candidates); `batch.zig:222`; `block.zig:734`.

A window copies its normed rows aside. Then the engine waits, runs its own head over them, and each rank writes for its half of the
vocabulary: the next draft's logit, the logits of the drafter's 8 best candidates, the layer's own 8 best; rank 0 also the raw rows (50 KB a
row); at the commit the accepted count. This needs no head weights outside the engine. `dead_score.py` joins the files. The threshold comes
from one half of the rounds and is scored on the other. A copied draft, or one the Markov step brought in from outside the 8, is left out of the
candidates' column. **No probe kernel and no dead flag**: they wait for this verdict.

**Spark test.** `python3 tools/dead_score.py T.rank0.bin T.rank1.bin`. **Pass** (exit 0): a layer up to 28 finds 30% of the lost drafts at 0.2% good
ones dropped. **Kill** (exit 1): none does, or only against the whole vocabulary, which costs 248 MB a look. Needs 5,000 good and 500 lost drafts.

## 0752 `0752-round-prefetch.patch`

**Code.** `round_prefetch.zig:131` (launch), `:193` to `:223` (hooks); `batch.zig:292`; `dspark_slots_device.zig:233`, `:311`, `:373`; `run.zig` (`issueOn` public).

Both are launched outside every captured graph on the stream of `TF_DSV41_L2PF`, behind an event of their own; an open fork would have made the next
window wait for them. Each word logs every 256 windows the mean time of layer 0, of the window and of the draft pass, with counts. Only passes started
from the device's pick are served (nearly all), so compare the printed counts too. **Step two, the table by token id, is not built:** its gain (0.05 to
0.10 ms more, computed in CACHING.md) needs 139 MB and a second graph a shape; it is worth a look only if `layer0` shows a gain.

**Spark test.** `both` against `time`. **Pass:** layer 0 at least 30 us shorter, and the draft pass not longer. **Kill** below 30 us. Take the draft pass's
time from rank 1's log if the two differ: rank 0's can include waiting for the host.

## 0753 `0753-draft-fold.patch`

**Code.** `draft_fold.zig:69` (`build`), `:171` (`load`, with the check), `:46` (the launch); `dspark_emit.zig:116`, `:148`; `cuda_model.zig:418`.

`kv_norm` divides each row by its size, so `main_norm`'s division cancels and `wkv` x diag(`main_norm`) x `main_proj` is left, 512 x 15,360 a block. Each
rank makes the three at boot from the weights it has loaded: unit rows go through the engine's own `main_proj` and `wkv` (960 steps, a few
seconds: G). It then compares random rows both ways at 1, 2, 3, 4, 6, 8, 16 and 32 rows and **refuses to start** past 0.02 (`bf16`) or 0.06
(`fp8`). Rounding alone gives 0.029, and 0.039 where the taps are rounded too (M, CPU, `fold_rounding.py`). `TF_DSV41_DRAFT_BATCH_PROJ`
is off with it: no change for one stream, one projection a slot for several. A stored chat's drafter rings hold rows of the other kind
until 256 new rows have passed: start both arms with empty sessions.

**Spark test.** 1. The start: the two ranks must log the same `matrix` number for each block. 2. `bf16`, then `fp8`, against the base with
`TF_DSV41_ACCEPT_LOG`; same prompts, same seeds, one stream, 50,000 drafts an arm; `python3 tools/accept_pair.py base.jsonl new.jsonl` compares the
rounds that start at the same place in both arms. **Pass** (exit 0): a fall of 0.2 points is ruled out at 95%. **Kill** (exit 1). `fp8` must also shorten
the round by 0.05 ms, else it is not worth its risk.

## 0754 `0754-kv-keep.patch` and `check_kv_keep.cu`

**Code.** `kv_keep.zig:49` (`launch`), `:69`, `:74` (keep, release); `kv_keep.cuh` (16 registers, no spill; `prefetch.global.L2::evict_last` and
`applypriority` become `CCTL.E.PML2` and `CCTL.E.DML2`: M, sm_121 machine code); `block_attn.zig:349`, `:435`; `rowmode.zig:132` (slots and pages).

The served setting is `TF_DSV41_KV_SPLIT=0`: the attention reads the pool through the page table, and so does this launch. With `=1` it takes the
exchange's buffer. `after` marks the lines behind the first attention that reads them and costs that attention nothing; `before` marks them
behind the selection, so the first reader gains too, but on the critical path. A release follows the last reader. Without the prefetch
stream, or past `TF_DSV41_L2PF_ROWS`, neither is launched.

**Spark test.** 1. `check_kv_keep` on one idle Spark, no server: it launches the same kernel, streams 134 MB, then times each line's load alone.
**Kill** below 70% (exit 1). It prints `plain`, `after` and `before`; take the better word. `released` should be near `plain`. 2. That word
against the base: **pass** at 0.04 ms a round less.

## The combined patch `0750-0754-all.patch`

`ideas_pair_test.zig` emits every combination of `FRONT_SPLIT`, `KV_KEEP`, `DRAFT_FOLD` and `DEAD_TRACE` at 1, 4, 16 and 24 rows on both ranks: taking one
switch's launches out leaves exactly the program without it. Layer 0's prefetch table follows the split's sources. Every combination has its own
start frame. **No pair is refused.** Nothing can be timed together with `DEAD_TRACE`.

## Where the two CACHING.md files disagree, settled from the code

- **Layers for `wkv`:** 31 (report B, without layer 0) or all 40 (report A). The code has 32 without an indexer. Layer 0 qualifies: its input is the same on both
  ranks. The 8 with one take `wkv` only in `all`, where the gather is on the main stream.
- **Where to gather:** before `wq_b` (report A) or beside it (report B). `wq_b` reads only `wq_a`'s rows and the SWA store is already on the side stream
  (`block_attn.zig`), so `wkv` alone goes beside it; with `wq_a` it cannot.
- **mHC's saving:** report A counts half of 78.6 MB, report B the heavier rank, 26.2 MB. The round waits for the heavier rank, so report B is right; 75 sites give 24.6.
- **K split:** both say 2 must stay. The code would choose 4 for half the blocks; `kSplits` keeps the whole group's.
- **Entry projections:** report B stores results by token (0.10 to 0.15 ms, 639 MB), report A prefetches first. The prefetch needs no second graph: built.
- **Selected KV rows:** version A's 0.115 ms assumes that each row picks other keys. Neighbouring rows of one text pick mostly the same (G), so the gain lies
  between 0.04 and 0.115 (C).

## Overlap with 0700, 0710 and 0720 (`overlaps.sh`, M: `git apply --check` on base plus each of them)

- **Every pair:** `env_validate_test.zig` (counts: add them up). All but the version B 0700 and 0710 also `cuda_model.zig` and `session_protocol.zig`;
  both 0710 `docs/environment.md`; both 0720 with 0750 `docs/environment-names.md`. Neighbouring lines: keep both. Ours use bits 48 to 58
  of the start frame, 0710 bits 8 and 40 upwards; they do not collide.
- **0700:** `launch_bounds_test.zig` with 0750 and 0754 (add the counts). An EMC start disables `MARKOV_FULL=2`: measure 0753's acceptance again under it.
- **0710:** `block_moe.zig` with 0750 and `batch.zig` with 0752; version A's also `cuda_test.zig` with all and `run.zig` with 0752 (one word). 0710's decode profile runs with graphs off, where
  0752 cannot time layer 0; the two measure the same thing in two ways. Its router choice at 4 rows is independent of all five.
- **0720:** `batch.zig` (report A) with 0752. 0720 fills the gap in which 0752 prefetches: test them together before keeping both.

## Tests

`run_tests.sh` runs the nine steps of `../../data/baseline-host-tests.txt` and `test-dsv41-device-host`, with zig 0.17 and `-j3`:

| Branch | Commit | Passed | Skipped | Failed | Failures not on the base |
| --- | --- | --- | --- | --- | --- |
| `idea-0750` | `15dbcdf6` | 1766/1785 | 8 | 11 known | 0 |
| `idea-0751` | `6331efb1` | 1762/1781 | 8 | 11 known | 0 |
| `idea-0752` | `4a2fd8e2` | 1754/1773 | 8 | 11 known | 0 |
| `idea-0753` | `e5eed8fe` | 1756/1775 | 8 | 11 known | 0 |
| `idea-0754` | `cc4872c2` | 1763/1782 | 8 | 11 known | 0 |
| `ideas-all` | `ae2d0f26` | 1789/1808 | 8 | 11 known | 0 |

```bash
bash out/run_tests.sh TAG compile-dsv41-server test-dsv41-bounds-host test-dsv41-cuda-host test-dsv41-serve-host test-dsv41-env-host \
  test-dsv41-forward test-dsv41-state test-dsv41-kv test-dsv41-draft test-dsv41-device-host
```

"11 known" are the 11 failures of the untouched base; none was changed or skipped. `lean_check.py`: 639 findings on the base, 0 new on every branch (M).
`zig fmt`: no new finding; `block.zig`, `block_moe.zig` and `dspark_slots_device.zig` were unformatted on the base and keep those lines. Each patch
passes `git apply --check` on a clean `base` and gives its branch's tree (`export.sh`). `check_kv_keep.cu` compiles for sm_121; it could not be linked here
(no `libcudart_static`) and has not run. `accept_pair.py` and `dead_score.py` gave the right verdict on made-up logs with a known answer,
`accept_same.py` on a real log of 3,855 drafted rounds, unchanged and with one confidence changed in the fifth digit.
