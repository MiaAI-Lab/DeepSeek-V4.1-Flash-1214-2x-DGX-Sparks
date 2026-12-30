# Faster decoding on two DGX Sparks

> **Start with [FINDINGS.md](FINDINGS.md).** It has the current state (30 December): `main` with the open pull requests writes 5.0% faster and reads a 96K prompt 9.4% faster, with the same replies. A research build reached 73.1 tokens/s.
>
> **This page is the starting point of 27 December**, before most tests ran. Where the two disagree, FINDINGS.md is right.

For anyone who works on DeepSeek-V4.1-Flash (EXL3 2.9 bpw, TensorFold engine, TP=2) on a pair of DGX Sparks. The question was: **can one writer
with 96K tokens of context go from about 64 to 70 tokens/s without changing a single output token?**

**Short answer: the known changes end at about 66 to 68.** About 90% of the bytes a round reads cannot be compressed, so what is left there are many small savings.

**But the memory's own limit is higher.** A round reads 6.61 GB on each Spark. At the 236 GB/s that the expert kernels reach, that takes 28.0 ms, or about 80 tokens/s. A round takes 35.2 ms. So for about 7 ms the bus is empty or only partly
used (computed). *Later:* the research build closed about 4 of these 7 ms, and the [decode trace](reports/decode-trace/README.md) exists.

> **Read this first.** On this page, everything not marked *measured* had **not run on a GPU** when it was written: gains are computed, modelled or guessed. All patches in
> [`patches/`](patches/README.md) are drafts, off by default. The reports were written by AI agents working separately and reviewed by other agents, not by people. Several early
> conclusions were wrong and are listed below. The measurements come from one pair of Sparks and mostly one benchmark text.

| Page | What is in it |
|---|---|
| [RESULTS-MAIN-2026-12-29.md](RESULTS-MAIN-2026-12-29.md) | **The open pull requests measured on `main`, mixed and one by one (December 29 and 30)** |
| [RESULTS-2026-12-29.md](RESULTS-2026-12-29.md) | **The latest: 73.1 tokens/s with identical replies, what brought it, what failed, traps** |
| [RESULTS.md](RESULTS.md) | **What the Sparks measured on 28 December: +4.2% with identical replies so far** |
| [FINDINGS.md](FINDINGS.md) | **Every tested idea and its result, open questions, corrections** |
| [IDEAS.md](IDEAS.md) | The ideas behind them: what was expected, and the test that decides |
| [TESTING.md](TESTING.md) | How to measure small gains here, and the traps we fell into |
| [patches/](patches/README.md) | Draft patches and the engine they apply to |
| [reports/](#reports) | The full reports with their scripts and output |
| [data/](data/README.md) | The measurements behind the numbers |
| [tools/](tools) | Pass/fail checks for test runs, GPU probes |

## The numbers to start from

| One writer, 96K cached context, temperature 1, top_k 20 | Value | Basis |
|---|---|---|
| Decode speed, average of three replies | 63.9 tokens/s | measured, 8 starts |
| The often quoted 63.1 tokens/s | is the *median* reply | measured |
| A round | 35.2 ms, 2.25 tokens, 2.95 rows verified | measured |
| To reach 70 tokens/s | 3.1 ms less per round, or 0.215 more tokens | computed |
| Verification of 1, 2, 3, 4 rows | 22.8, 27.5, 30.0, 34.1 ms | measured, 220-token text |
| Draft pass | 3.0 to 3.5 ms | measured |
| Host work in a round, all of it | 0.24 to 0.3 ms | measured |
| Memory read rate of one Spark | 231 to 242 GB/s in kernels, 273 nominal | measured |
| Weights read per round and Spark | about 6.6 GB | computed from the checkpoint |

These use the engine in [`patches/base`](patches/README.md) with `ENGRAM_X8=0`.

## What we learned

1. **Memory is the main cost, but it is not fully used.** Reading takes about 28 of 35 ms (computed). The rest are steps that read little (mHC, attention, router, exchanges, top-k) and big reads below full speed: in another build's trace the attention
   matrices came in at 157 to 201 GB/s ([jayleaton, G9](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/main/docs/campaign/G9-RESULTS.md)). A round took 35.0 ms on 32 of the 48 GPU cores and 33.5 on all of them (measured). A dozen kernel variants that read the same bytes landed
   within 34.4 to 34.8 ms, like their controls. The one that reads less, `ENGRAM_X8=1`, saved 0.87 ms.
2. **Experts decide the cost of a row.** One more distinct expert in every layer costs about 1.1 ms (computed; 6 new experts in a layer cost about 200 us, measured). How many distinct experts a
   round of this benchmark loads has not been logged; jayleaton counted 4.9, 8.2, 11.3 and 13.9 per layer at 1 to 4 rows on another text. That is the most useful missing measurement.
3. **EXL3 weights cannot be packed further**: at least 7.998 of 8 bits per byte are used (measured on seven slices). Only the 16-bit router and mHC weights have slack.
4. **The link between the Sparks is nearly idle, but that does not help much.** 90% of the bytes each Spark reads are already different. A perfect split over a free link would end near 68.4 tokens/s.
   One exchange costs about 12 us, as long as reading 2.8 MB from memory. So send small results, never weights. A second cable adds nothing: one already fills both PCIe links of the network chip. ([report](reports/link/README.md))
5. **There is no idle gap to hide.** The 3 ms between two verifications are the draft pass on the GPU. ([report](reports/gap-final/README.md))
6. **There is no jump at 2 or 4 rows** in real replies. The one in the calibration tables comes from the calibration text. ([report](reports/rows-final/README.md))
7. **Drafts have some room.** The first draft is accepted 69% of the time. The best possible rule would reach about 73% in simulation (+0.08 to +0.14 tokens per round), but it gives
   other text for the same seed. ([report](reports/emc-final/README.md))
8. **Prompts have more room than decoding.** Two known switches gave +10.8% speed with 6% less GPU energy (measured). Giving each Spark half of the rows of the work both repeat should save another 8 to 12% (computed; two other
   projects measured 8 to 14%).

## Where the 3.1 ms could come from

| Change | ms per round | Basis | State |
|---|---|---|---|
| `ENGRAM_X8=1` (#325, #349) | 0.87 | **measured** | built, off in the baseline |
| 4-bit head for the drafter | 0.21 to 0.25 | **measured** on an older build | not in the baseline build |
| Better split between the Sparks | 0.44 to 0.77 | computed | partly built (0750) |
| Skip experts behind a lost draft | 0.15 to 0.45 | guessed | only the measurement is built (0751) |
| 12-bit router and mHC weights | 0.16 to 0.23 | computed | not built; costs about 185 MB per Spark |
| Keep reused context rows in L2 | 0.04 to 0.12 | computed | built (0754) |
| Host work behind the draft pass | 0.07 to 0.12 | half guessed | built (0720) |
| Fold the drafter's context matrices | 0.09 | computed | built (0753) |
| Prefetch the first layers in idle moments | 0.08 | modelled | built (0752) |

The middle values add up to about 2.5 ms, or 68 to 69 tokens/s, if every one works and none overlap. Expect less: the builder of 0750 to 0754 puts those five
together at 0.5 ms at most. Exact maximal coupling (0700) could add 2 to 3 tokens/s, for readers who accept
other text for the same seed.

## Conclusions we withdrew

| We said | It is |
|---|---|
| "The weights already fill the memory bus" (an earlier version of this page) | They fill about 80% of a round |
| "3 ms per round are idle, half can be hidden" | It is the draft pass. About 0.1 ms can move |
| "4 rows cost 1 ms too much" | Only on the calibration text. Real rounds cost an even 3.6 to 3.8 ms per row |
| "A smaller word list for the drafter saves 0.7 ms" | It needs 97.6% coverage to break even. On unseen text a list of 8,192 words reached 77 to 96%, so it would lose speed. Lists of 24,576 to 45,056 rows a rank look better: +1.4 to +2.5% (computed), see [IDEAS.md](IDEAS.md) |
| "12-bit weights save 59 MB and free memory" | 43 to 54 MB less to read, but about 185 MB *more* memory, because prompt processing needs the 16-bit copy |
| "The existing EMC switch only lacks top_k" | It also turns off the fast draft path, so turning it on does not test the idea |
| "70 tokens/s needs 3.6 ms" | That mixed a median with averages. It needs 3.1 |

## If you want to continue, in this order

*Written on 27 December. Items 1 and 2 are done, and so is most of 5; see "Not tried" in [FINDINGS.md](FINDINGS.md#not-tried).*

1. Turn on `ENGRAM_X8=1` and check that replies are token for token the same.
2. Record a decode trace (`nsys`, both ranks) and work out GB/s for each launch: it shows where the 7 ms are lost. Then record a decode profile and the number of distinct experts per layer (0710). There is none for this engine version. It tells how much of the 35 ms is unavoidable.
3. Run the cheap probes before building anything: `TF_DSV41_FRONT_SPLIT=probe` (0750), `TF_DSV41_EMC_LOG=1` (0700), `TF_DSV41_DEAD_TRACE` (0751), `tools/check_kv_keep.cu` (0754).
4. For long contexts, time the search over old context alone. A faster kernel or a split between the Sparks could save about 2 ms per round at 393K.
5. For prompts, split mHC, router and search by rows. This has the largest computed gain in this folder.

[IDEAS.md](IDEAS.md) has the pass and stop values for each. If you test one, please add your result to [FINDINGS.md](FINDINGS.md): engine commit, both arms, number of starts, and the effect with its spread.

## Reports

| Topic | Report |
|---|---|
| Splitting work over the RDMA link | [link](reports/link/README.md), [cost of one exchange](reports/link/exchange.md) |
| Reading fewer bytes, caching | [A](reports/caching-a/README.md), [B](reports/caching-b/README.md) (written separately) |
| Exact maximal coupling (0700) | [final](reports/emc-final/README.md), [A](reports/emc-a/README.md), [B](reports/emc-b/README.md) |
| Cost of 2 and 4 rows (0710) | [final](reports/rows-final/README.md), [A](reports/rows-a/README.md), [B](reports/rows-b/README.md) |
| Gap between verifications (0720) | [final](reports/gap-final/README.md), [A](reports/gap-a/README.md), [B](reports/gap-b/README.md) |
| Five caching ideas (0750 to 0754) | [report](reports/ideas/README.md), [test plan](reports/ideas/ARMS.md) |
| Decode trace of both Sparks (28 December) | [report](reports/decode-trace/README.md), [a later build](reports/decode-trace/best2.txt) |
| Compression | [output](reports/compression/measure.txt) |
| Review of our first conclusions | [review](reports/claims-review/README.md), [the claims](reports/claims-review/claims.md) |
| Review of process, patches and tests | [review](reports/process-review/README.md) |

**Still open when this was written (27 December):** patches for the word list and 12-bit weights, a second review of all patches, and every GPU test.

In the reports: **M** measured, **C** computed, **R** modelled, **P** published by others, **G** guessed. Paths without a folder are in the engine's `zig/src/families/deepseek_v41/`.
References to `docs/research/...` or "[unpublished notes]" point to working notes that are not included.

## Sources

Measurements by others are quoted with their project's name. The versions we read:

| Project | Commit | Licence |
|---|---|---|
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (the engine) | `83b5b7f1` | Apache-2.0 |
| [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) | `5e559800` | Apache-2.0 |
| [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) | `954444a8` | Apache-2.0 |
| [PlusTen-AI/Deepseek-V4.1-1214-TP2](https://github.com/PlusTen-AI/Deepseek-V4.1-1214-TP2) | `9dd36485` | Apache-2.0 |
| [ProprietaryLegal/MegaSpeed-Honeypot-...](https://github.com/ProprietaryLegal/MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2) | `e1172400` | Apache-2.0 |
| [npushkarev/dsv41-1214-dgx-spark-toolkit](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit) | `90117909` | MIT |
| [jasonchen18616/dsgb10](https://github.com/jasonchen18616/dsgb10) | `efd55f47` | MIT |
| [fly9i/spark-engine](https://github.com/fly9i/spark-engine) | `87873707` | MIT + NO CLAUDE (MITNC-1.0) |

**fly9i/spark-engine** carries a licence that excludes some parties and must stay on derived works. This folder only names its design and quotes a few timings; it contains none of its code. If you build the
context search split, write it from the description in the link report, not from that code, or its licence comes with it.
