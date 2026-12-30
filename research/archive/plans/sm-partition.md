> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../README.md). Host names, addresses and local paths were replaced.

# Reading prompts beside writing on a split GPU

Status 2026-12-23: G0 passed. G1 and D1 are staged (code written, not run). Nothing past G1 is written on purpose.

## What it is for

Today a prompt piece and a decode round take turns on the whole GPU. While a prompt is read, writers get about half their
speed and stop for up to 0.5 s at a time. On separate SMs (CUDA green contexts) both would run at once.

| On its own, same engine | 48 SMs | 32 SMs | 16 SMs |
|---|---|---|---|
| Decoding, 1 stream at 100K | 33.5 ms a round | 35.0 | 44.0 |
| Cold read, 96K | 3,246 tok/s | 2,579 | 1,498 |

Upper bound of a 32 + 16 split: 0.96 + 0.46 = 1.42 of a GPU's work. The memory bus is shared, so the real figure is lower.

## Facts it rests on

- The smallest part is 8 SMs, in steps of 8. Four are not possible.
- Split with `MAX_POTENTIAL_CLUSTER_SIZE`. In the engine's container (CUDA 13.3 over driver 580) a part split without it
  refuses the attention kernel's clusters of 4 (`CUDA_ERROR_INVALID_CLUSTER_SIZE`).
- Memory and kernels of the primary context work on a part's streams, and stay on its SMs.
- One thread drives everything (`core/lane_rounds.zig`): pieces, wait, decode round, last passes.
- Prompt and decode code name the same work buffers: `w.c cand cnt kx.recv lo logits out pos pos64 recv recv.moe sel taps
  trace x`. `block_prefill_emit.ownCalls` already gives a workload its own copies (used by `PF_4K`).
- RoCE has one mailbox: one sequence, two slots, one proxy. Exchanges of two workloads in a different order on the two ranks
  would mix them up. NCCL needs the same order on both ranks, too.
- `MemAvailable` in service is 6 to 8 GiB; the floors are 3.5 and 2.0.

## Gates

A gate that says STOP ends the work: write the numbers here and in `todo.md`, leave the code off, do not tune and retry.

| Gate | Question | Entry | Go on if | Cost |
|---|---|---|---|---|
| G0 | Does the engine run on a part? | - | **Passed 2026-12-23** (table above) | done |
| G1 | What is left when both use the memory bus? | shim built, server idle | forecast at least 1.15 of a GPU's work, and at most 45 ms a round beside a read | about 30 min, no engine change |
| G2 | Is it right when both really run? | G1 passed | 200 mixed pairs of a piece and a round: same tokens as in turns, no hang, at least 5 GiB `MemAvailable` | about 2 days, one build |
| G3 | Is it better for users? | G2 passed | W2: writers keep at least 80% (turns: 50%), longest pause at most 150 ms, the 20K prompt's first token at most 10% later. W1 and W3 unchanged with no read running | one build, 4 starts |
| G4 | Production | G3 passed, twice, A-B-B-A | a day in service without an engine error | - |

### G1: the bus (staged)

`tools/probes/sm_gates.sh joint OUT SHIM`. The real engine decodes on 32 SMs beside a load on the other 16 that reads 0, 40, 80,
120 GiB/s and all it can get; then it reads prompts on 16 beside a load on 32. `sm_verdict.py joint` takes from both sweeps
what each side uses, and works out where they settle together. The load only reads memory, which is harsher than a prompt's
mix of reading and computing at the same rate, so a pass is safe and a narrow stop is not proof.

### G2: two workloads in one engine (only after G1)

In this order, each with its own host tests, behind `TF_DSV41_SM_SPLIT` (0: today's path, byte for byte):

1. `cuda/partition.zig`: the split, two contexts, streams on them. Falls back to the whole GPU, on both ranks alike.
2. The piece's own work buffers through `ownCalls`; their size counted in the boot's memory check.
3. A second RoCE mailbox and proxy for pieces, and a second NCCL communicator: each workload keeps one order of its own.
4. `lane_rounds.zig`: a piece is started, not waited for; rounds go on; the piece's end is an event polled between rounds.
   A prompt's last pass and its snapshot stay in turns, because they write what a round reads.
5. Splits only while a prompt is read and somebody writes. Alone, either side has the whole GPU. CUDA graphs keep the SMs they were
   captured on, so rounds need a second set: count its memory first.

Stop inside G2 if step 2 or 5 costs more than 2 GiB on a rank, or if step 4 needs a lock on the decode path.

### Order of the exchanges is the main risk

Wrong bytes would not crash. G2 therefore compares tokens, and runs with a tag of its workload in every exchange's sequence
word that the receiver checks.

## Smaller changes looked at

| Idea | Finding | Verdict |
|---|---|---|
| Drafter on its own 4 SMs | 8 is the least. A pass starts from the main step's output (its last token and layer taps), so it cannot run beside the step it follows: on fewer SMs it only gets slower. Starting early on a guess pays when every draft is kept: 51% of 4,388 drafted rounds. At most 1.6 of 33.5 ms, before the taps problem | Not worth building. D1 would settle it in 20 min |
| Drafts of one stream beside the main step of another | Two streams in one step cost 43 ms, one costs 33.5: the shared step saves 24 ms, a hidden draft pass at most 3 | No |
| Drafter on 8 SMs, only while a prompt is read | A piece could use 40 SMs for the 3 ms of a pass. Needs G2's buffers and mailbox, for at most 9% of a round | Fold into G3 if it gets there |
| Only the prompt's side work on a part (index scoring, Engram) | Needs neither a second mailbox nor a second graph set. How long these kernels take in a piece is not measured | Look at it if G1 passes but G2 stops |
| Shorter pieces (`PREFILL_DECODE_ROWS=512`) | Works today: longest pause 0.32 s instead of 0.51, a 20K prompt 18% later | A setting, if pauses matter more than reading |

**D1** (staged, optional): `tools/probes/sm_gates.sh drafter OUT SHIM` measures a draft pass on 48 and on 8 SMs. Go on if at most 1.3
times as long. Not recommended before G1: even a pass leaves at most 5%.

## Running a gate

On rank 0, in the folder that serves production, with no request running:

    tools/probes/sm_gates.sh joint ~/.local/state/dsv41-tensorfold/g1 /path/to/sm_limit.so

It stops the engine, tests on port 8123, and starts production again at the end, also after a failure. `DRY=1` shows the
settings of its starts and touches nothing. Exit code: 0 go on, 10 stop, others: not decided.
