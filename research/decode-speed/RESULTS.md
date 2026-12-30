# Results on the Sparks, 28 December 2026

Everything on this page is **measured** on one pair of DGX Sparks. The other pages mostly hold computed values; where they disagree, this page is right.

**How it was measured.** One writer, 96K tokens of cached context, temperature 1, top_k 20, 50 replies of 192 tokens with fixed seeds, a fixed draft table, one start per row. Replies are compared one by one with
the control. "Equal" means the same tokens **and** the same number of rounds. All replies continue one benchmark text, so expect other absolute speeds on other texts. Energy is the two GPUs only, one reading about every 4 s.

**Noise.** Two starts of the same setting lay 0.04 to 0.05 ms per round apart, and up to 1.1% apart in energy. An energy difference below about 1% proves nothing here.

## Patch numbers upstream

The patches in this folder keep their working numbers (07xx). The pull requests continue the recipe's own series:

| Here | Setting | Upstream patch | Pull request |
|---|---|---|---|
| 0720 | `GAP` | 0178 | #365 |
| 0750 | `FRONT_SPLIT` | 0179 | #366 |
| 0740 (the older form, with `1`, `2`, `3`) | `PACK12` | 0180 | #367 |
| found in round two | none | 0177 | #368 |

The upstream files are the same patches moved onto `main` alone. They differ from the ones here where our build has code that `main` lacks.

## Found in round two: the Engram reader shared the engine thread's CPU

`TF_TP_PLAN_PIN=auto` binds the engine thread to one CPU. The threads it starts later inherit that, so the Engram reader and the NVMe keepalive had to wait for the engine thread. Moving both to other fast CPUs took **0.391 ms less a round** (standard error 0.020), with 50 of 50 replies equal. Patch 0177 does this in the engine.

**How to test such a thing.** Repeating the same replies in a running server showed no difference (0.004 ms), because their rows were already in memory. Only two fresh starts with the same warm-up showed it. A warm-up also changes the sampled replies, so both starts need the same one.

## What exact maximal coupling (EMC) would change

`TF_DSV41_EMC_LOG=1` (patch 0700) only records; its start gave 50 of 50 equal replies. It logged 4,134 rounds of one writer with 8,210 verified drafts, and for each the chance that today's rule and EMC would keep the draft. **Measured** chances, not a run with EMC on:

| | Today | EMC |
|---|---|---|
| First draft kept | 69.7% | 71.9% |
| Second draft kept | 58.2% | 60.4% |
| Third draft kept | 54.5% | 56.7% |
| Tokens per round | 2.250 | 2.295 (+2.0%) |

- **The text changes.** At any one position EMC picks another token with a chance of 4.1%. A reply first differs after about 35 tokens on average, and a reply of 192 tokens almost never stays the same throughout.
- **The probabilities do not**, by design: every token still follows the model's own distribution. That was tested on a host model only, not on a GPU.
- **+2.0% was the forecast from the log.** Before the test, one estimate was +4.2%.

**One start with `TF_DSV41_EMC_TOPK=1`**, the same 50 requests: 69.14 tokens/s against 67.78 and 67.74. That is 1.9% less time per token with a standard error of 1.0%, so it fits the forecast but is not proven. A round gave 2.39 tokens instead of 2.28 and took 34.55 ms instead of 33.6, partly because it checked more drafts. None of the 50 replies was equal to the control's.

**Three short replies**, same questions and seed, both as the first requests after a fresh start: a story first differed after 126 characters, an explanation after 8, and a coding answer after 538. The code itself was the same; only the sentence that explains it changed.

**A seed does not always repeat today either.** With EMC off, one of these three replies changed when it was asked again in the same start. In the speed test, 17 of 50 replies had other tokens when 12 short requests came first, which is about 0.2% for each token against EMC's 4.1%. Our guess: another number of drafts means other kernels, and a rounding difference decides a close call. So "equal replies" on this page always means starts with the same requests before them.

**One known cause, and why it is not enough.** The engine drafts in a simpler way for its first 8 draft rounds after each start, because it checks the GPU against the host there (`check_rounds` in `dspark_dev.zig`, also in `main`). That can change the first reply after a start. It cannot explain the 17 replies above: they are spread from the first to the 48th, and 13 more had the same text in another number of rounds. What differs for the rest of a start is still open.

The self-check holds: 6,634 drafts were kept, 6,622 were expected from the logged chances (z = 0.44).

## Round one: switches that already existed

Engine: v1.6.1 with the patches in `patches/base` and 0173 to 0176. Control: 64.97 tokens/s, 1.769 J per token; second start 65.04 and 1.788.

| Change | tokens/s | ms per round | J per token | Equal replies | Verdict |
|---|---|---|---|---|---|
| `ENGRAM_X8=1` alone | 66.39 | -0.749 | 1.745 | 50/50 | in |
| `L2PF_X_MB=9` alone (was 16) | 65.86 | -0.475 | 1.768 | 50/50 | in |
| Ten exact switches together (below) | 66.90 | -1.018 | 1.743 | 50/50 | in |
| **All of these plus 0174, 0175, 0176: "best set"** | **67.79 and 67.70** (two starts) | **-1.462 and -1.415** | 1.758 and 1.759 | 50/50 twice | **+4.2%** |

The ten switches: `ENGRAM_X8=1 IX_WP_KERNEL=1 MHC_BOUND_WAITERS=1 ROUTER_MATCH=1 X3LD_EPI_PD_GU=2 X3LD_EPI_GU_WIDE=1 X3LD_EPI_GU_FILL=4 ATTN_WRITE_FEW=1 MARKOV_SNAKE=1 DRAFT_ATTN_SPLIT_ROWS=5`.

- **The gain of `L2PF_X_MB=9` was not predicted.** Our model of the memory bus said +0.02 ms. It takes no code. Our guess at the reason: the last 7 MB per layer were fetched for nothing. Do not trust that model to accept or reject a change.
- The best set also passed the 23 sequential greedy cases with drafts on.

### Draft settings

These change the drafts, not what the model may say, but sampled replies differ. Judged by time per token; the standard error is about 0.65%, so none of them is proven.

| Setting (was 1, or off) | Time per token | Verdict |
|---|---|---|
| `DRAFT_ALPHA_TAIL=0.9` | -1.18% | repeat |
| `DRAFT_ALPHA=0.9` | -0.60% | no clear effect |
| `DRAFT_TOPP=0.95` | +0.04% | no clear effect |
| `DRAFT_BETA_TAIL=0.9` | +0.58% | no clear effect |
| `DRAFT_BETA=1.1` | +1.23% | no clear effect |
| `DRAFT_BETA=0.9` | +1.77% | slower |

### Prompt patches 0173 to 0176

Cold prompts of 96K tokens; control 2,929 tokens/s.

| Patch | tokens/s | 23 greedy cases | Verdict |
|---|---|---|---|
| 0173 CED join | 2,927 | **differ** | changes the output, as predicted: out of the exact set |
| 0174 W2 combine | 2,921 | equal | speed effect not shown |
| 0175 mHC stores | 2,929 | equal | speed effect not shown |
| 0176 GM32 | 2,922 | equal | speed effect not shown |
| All four | 2,967 | differ (0173) | |
| Best set, with 0174 to 0176 | 2,966 | equal | |

The four single results add up to about -0.5%, but together they read +1.3%. So **different starts are at least 1% apart in prompt speed, and one start per arm cannot judge these patches.** They need the order A B B A.

**That run is done, and 0174, 0175 and 0176 together are 1.4% faster on cold prompts.** Four fresh starts in the order off, on, on, off, each with four cold prompts of about 95,870 tokens:

| Start | 0174 + 0175 + 0176 | tokens/s | GPU energy, J per 1,000 tokens |
|---|---|---|---|
| 1 | off | 2,915 | 49.68 |
| 2 | on | 2,956 | 49.51 |
| 3 | on | 2,957 | 49.57 |
| 4 | off | 2,915 | 49.66 |

- A prompt takes 32.43 instead of 32.88 s. Each of the four prompts was 1.36 to 1.43% faster.
- Equal starts lay less than 0.01% apart here, so the gain is far outside the noise. The faster settings of round one were on in all four starts.
- Energy is 0.3% lower, which is too small to be sure of.
- Which of the three brings how much was not measured.
