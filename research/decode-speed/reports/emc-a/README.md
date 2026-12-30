> **Exact maximal coupling, version A.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. The final patch builds on this version and adds the parts of version B: see ../emc-final/README.md.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# 0700: exact maximal coupling (EMC) for top_k 1 to 64

Words used here: a **row** is one drafted token that the target checks. **p** and **q** are the target's and the drafter's
probabilities for that row. **d** is the draft. **t** is the token today's rule emits. Every number says if it was *measured*
(and where), *computed*, or is a *guess*. There was no GPU, so **no speed here is measured**. The *twin* is the engine's CPU
test model: the real lane code over a small made-up model.

## 1. Result

- Each reply still follows the target's probabilities exactly. The text for a given seed changes, on average after about 18 tokens.
- Computed gain: about **+4%** (63.1 to about 65.7 tokens/s), at most about +14%. Its p and q are made up, so treat +4% as a
  guess. EMC alone does not reach 70 unless the real rows are near the ceiling.
- `TF_DSV41_EMC_LOG` forecasts the gain from W1's own p and q without changing a token. **Run that first** (section 10): it says go or no-go.
- Both switches are off by default. Unset, launches, arguments and plan messages are the same as before (host test).

## 2. What limits this area today (lines of the base)

- Today a draft counts only when d = t. That is less often than p and q allow.
- The existing `TF_DSV41_EMC` needs `top_k == 0` (`sampling.cu:1362`, `sampling_gpu.zig:107`). W1 uses top_k 20, so it never ran.
- It also turns off the fast FULL draft pass and the Markov tail (`dspark_dev.zig:126`, `:133`, `:205`).
- The depth rule reads the noise margin of the draft itself (`draft/policy.zig:71`, `draft/depth.zig:252`). Today that is harmless,
  because t is emitted whatever the depth is. Under any EMC it would bias the text.

## 3. How the output changes

**The rule** (`draft/emc.zig:231`, `:269`). Draft and target already share noise E_i = -ln u_i: d has the least E/q, t the least E/p.
With v = q/p, Phi(v) = 1 + sum_j (p_j v - q_j)+ and G(v) = integral of 1/Phi^2 from 0 to v:
P(t = d | d) = 1/Phi(v_d), and P(d, t) = q_d p_t (G(v_d) - G(v_t))+ for d != t. Knowing these, the rule keeps t where it may:
1. If q_d < p_d or t = d, emit d.
2. Else emit d just often enough that it lands with total mass p_d. First use up the cases where t could not be emitted anyway.
3. Else emit t with chance min(1, (p_t - q_t) / mass left for t). Else draw from what is still owed.

Token y is emitted with mass min(p_y, q_y) + (p_y - q_y)+ = p_y. Acceptance is sum min(p, q) = 1 - TV(p, q), the most any rule can have.

**Is the emitted distribution exactly the target's? Yes, to rounding.**
- p and q come from the f32 logits with today's own top_k and top_p cut and tie order (`serve/sampling.zig:139`, now one shared function).
- Largest total variation error of a row: **4.9e-16** (computed against 50 digits, 1,500 rows a kind: ties, near-equal, far and peaked
  laws; `error_bound.py`). The 53-bit uniforms add at most 3.3e-16. A reply of a million tokens stays below 1e-9.
- The 128-entry proposal limit is never reached: top_k stops at 64, which the draft pass cuts exactly over both ranks' best 64.
- `TF_DSV41_DS_NUC_GAMMA=0.5` (set in production) does not matter: with top_k 1 to 64 that kernel never takes its gamma path.
- If the host cannot reproduce the draft's own draw (rounding, about 1e-16 a row), the row keeps t.
- Two requests with the same seed share noise, and averages are shared too. Measured on the twin (30,000 pairs, one after the other and
  side by side): every reply within 0.7 sigma of the exact law. The keyed hash is assumed random, as today.

**For one seed** (computed, made-up p and q weighted to the measured acceptance bands; `emc_rules.py`, `first_difference.py`):

| | today's rule | this patch | patch 0027's rule | best any EMC can do |
|---|---:|---:|---:|---:|
| first draft accepted | 0.687 | 0.725 | 0.725 | 0.725 |
| first draft row emits today's token | 1 | **0.930** | 0.446 | at most 0.961 |
| an emitted token differs from today's | 0 | **5.6%** | 43% | |
| tokens until the reply first differs, mean (half, 95%) | never | **18** (12, 53) | 2.3 (2, 7) | |

So a better coupling exists and the patch uses it. A linear program over all rules with this acceptance reaches 0.9265 where the patch
reaches 0.9241 (same 100 rows). After the first difference the two replies are different texts.

**What holds today, and what is lost with `EMC_TOPK=1`** (last column: share of 3-token replies that stay the same, measured on the twin,
30,000 seeds, `properties_twin.txt`; today's rule scores 100% everywhere there):

| property | today | with EMC_TOPK | twin |
|---|---|---|---:|
| same request and seed again, alone | same text (measured: 24 of 24 on the Sparks) | **lost**: depth follows earlier requests | 98.3% |
| alone against beside others | same by rule; measured: beside a second writer 3 of 6 requests vary between starts | **lost** by rule too | 93.3% |
| drafts on against off | same by rule | **lost** | 84.8% |
| another draft depth or batch mix, parking | same by rule | **lost** | 82.6% |
| early draft passes on or off | same | same | 100% |
| logprobs | of the emitted token under p | same meaning, same value for the same text | |
| greedy, top_k 0 or above 64, min_p, draft hint, grammar | keyed draw | unchanged rule | |

"Grammar" means strict tools, JSON mode and forced tool calls. The Sparks cells come from `../../data/requests.csv` (`today_properties.py`).

## 4. What the patch changes (929 lines of engine code, 1,367 of tests)

- **Laws of the drafts.** The FULL pass already gathers each step's 64 best keys a rank. The patch keeps every step's keys, not only the
  last, and copies them to rank 0 with the pass (`dspark_dev.zig:272`). No extra gather. MARKOV_FULL and MARKOV_FP8 stay on.
- **Coupling.** Rank 0 decides on the host (`sampling_pipe.zig:412`). A small kernel, `dsv41_sampling_emc_topk`, does the same on both
  devices, so the next draft pass still starts early. If device and host ever differ, that pass is dropped, as today.
- **Depth rule** (`draft/blind.zig`). Draft k is settled from confidences 0 to k, which the drafts before k fix. Later drafts and other
  streams count at running averages. Learned state ignores rows after a rejection: the next round uses their noise again.
- **Fallback.** Rows keep today's draw when the round had no FULL pass: the first 8 passes after a start, more than four streams, or a
  greedy, min_p or top_k > 64 stream in the same round. The reason is logged once.

## 5. Switches (both ranks must agree, or both refuse to start)

- `TF_DSV41_EMC_TOPK` = 0 or 1 (default 0). 1 changes sampled output.
- `TF_DSV41_EMC_LOG` = 0, 1 or 2 (default 0). 1 logs both rules' acceptance per row to `TF_DSV41_ACCEPT_LOG`. 2 also uses the new depth
  rule, so its averages are unbiased. Neither changes a token.
- Refused by name: `TF_DSV41_EMC=1`; sampling, drafts, slot drafts or draft graphs off; one slot; any FULL pass setting off; draft trees; greedy
  drafts; EMC_LOG without `ACCEPT_LOG`; EMC_TOPK or LOG=2 with `DRAFT_TEMP_ADAPT`, `ADAPT_BYPASS`, `LANE_ALLOC` (rounds sized by later draws).

**Cost of the log**, one writer: 5.6 KB more copied to the host in a pass of 5 drafts (computed), 2.3 us of CPU a row (measured on this laptop at
top_k 20; 14 us at 64), about 0.6 KB of log a round (computed). Guess: under 0.1 ms of a 35 ms round.

## 6. Expected gain and its basis

| case | first draft accepted | tokens/round | tokens/s in the replay | change |
|---|---:|---:|---:|---:|
| today | 0.689 | 2.228 | 62.4 | |
| new depth rule alone | 0.689 | 2.228 | 62.2 | -0.4% |
| EMC, made-up p and q | 0.727 | 2.363 | 65.0 | **+4.2%** |
| ceiling 2a / (1 + a) on every row | 0.794 | 2.641 | 70.9 | +13.6% |

Computed by `margin_value.py`: 1,854 measured long solo rounds of an older build, priced with `fixed-p6.json`.

## 7. Risks

1. **The gain is unknown.** Close real laws leave little to win: at a = 0.97 EMC adds 0.005.
2. **Reproducible replies are lost**, even for one user alone. This is why it can only be an option.
3. The new kernel's time is unknown. Guess: 20 to 50 us a window at top_k 20 (one GPU thread a row).
4. A later change that lets a draft's own noise pick depth, width or copies would bias the text. The tests below catch it for depth and width.
5. When the loop guard cuts a reasoning loop, the averages have already seen some draws that are used again. At most once a request.

## 8. What was tested (this host, no GPU)

- `zig build -j3 compile-dsv41-server test-dsv41-{bounds,cuda,serve,env}-host test-dsv41-{forward,state,kv,draft} test-dsv41-device-host`:
  HEAD `7db0ee9a`, empty cache: **1,783 of 1,802 pass, 8 skipped, 11 fail. The same 11 fail on the base** (`host-tests.txt`).
- 17 new tests. **Rule:** 400 pairs of laws by enumeration to 1e-13. 12 pairs with 20,000 keys each, accept and residual path apart: below
  5 sigma, while a planted wrong rule passes 50. The CUDA kernel compiled as C++ gives the host's token on 60,000 rows.
- **Lane engine on the twin:** 18,000 replies each for one stream, early passes and three streams against the exact law: below 4 sigma.
  **Control:** the same coupling under today's depth rule is caught (above 6 sigma). Depth and width also have their own tests.
- **Off path:** every launch, gather, copy and plan word of a FULL pass and the keyed calls equals a recording made before the patch.
- **The forecast, end to end on the twin** (`twin_clock.txt`: 12,000 replies of 48 tokens, each round priced by a made-up cost table): LOG=1 and
  LOG=2 foresaw +1.71% +- 0.03, `EMC_TOPK=1` then gave +1.26% +- 0.06. So it can be too high: with EMC the depth rule verifies more drafts, and
  the twin's confidences say nothing about them. Tokens/round, expected and emitted: 1.5710, 1.5715 (LOG=2); 1.6524, 1.6525 (EMC_TOPK=1).
- **nvcc 13.3.73**, `-std=c++17 -O3 --fmad=false -gencode arch=compute_121,code=sm_121 -Xptxas -v -cubin sampling.cu`: the new kernel uses 84
  registers and 9,240 bytes shared, no stack, no spill. All 34 sampling kernels equal their records (`records_check.py`).
- `zig fmt` clean (two touched files were not before). `lean_new.py`: 0 new. A separate agent read the patch (same kind of model,
  no tests run): no bias, rank or request defect; its two real gaps are fixed.
- Four defects found and fixed on the way, each with a test: a pass that starts mid-window overwrote laws still needed; the fallback
  width read later draws; a lone neighbour kept the new prices; one-slot servers were accepted.
- **Scripts in this folder**, each with its output in a `.txt`: `emc_rules`, `first_difference`, `error_bound`, `margin_value`, `cost.cpp`,
  `today_properties`, `records_check`, `twin_clock`, `properties_twin.diff` (the twin's probes). For the Sparks: `emc_log`, `two_sample`.

## 9. What only a GPU can tell
The real p and q; the kernel's time; whether device and host tokens always agree; tokens/s; the depth rule's cost; a whole round with both unset.

## 10. Test plan for the Sparks

W1 as in the 63.1 runs, same environment on both ranks, one setting changed a start. From step 2 also `TF_DSV41_ACCEPT_LOG`, a new file a start
(it appends). FAIL is anything that misses a PASS line: stop there and leave both switches unset.
1. **Both unset.** PASS: W1/1 token hashes start 11ee23e5, 55af92df, 58bc1a07; 254 rounds, 495 drafts, 319 accepted; 63.1 tokens/s within 1%.
2. **`EMC_LOG=1`**, W1/1, then 60 seeds one at a time (rank 0's file: LOG1). PASS: step 1's hashes and counts, at least 99% of its speed.
3. **`EMC_LOG=2`**, the same requests in the same order (LOG2), then `python3 emc_log.py LOG2 --from 90000 --today LOG1`. PASS: every hash as in
   step 2, |z| of the self-check below 4, emitted tokens/round within 3 errors of "today", no verified row without a law. Then its verdict:
   **GO** above +2% by two errors, **NO-GO** below +2%, else more seeds. Do not compare with 63.1: the log's own rate for those runs is 64.1.
4. **`EMC_TOPK=1`**, only after GO and the owner's yes: off, on, on, off, 100 seeds a start, new ones for the second pair (speed varies 6% from
   text to text, so +-0.6% in all). PASS: at least +2%; the stop log's share of unused early rounds ("slot drafts: ...") no higher than off;
   no error logged. Then `two_sample.py collect`, 2,000 seeds, off and on, and `compare`: PASS at p > 0.001 (a 4% shift fails 99 times in 100).
5. **`EMC_TOPK=1`, W1/2 and a tool request beside a writer.** PASS: no error or refused round, combined speed no lower than off.
