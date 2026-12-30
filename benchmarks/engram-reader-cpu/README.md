# The Engram reader shared the engine thread's CPU

On December 28, 2026 UTC, moving two threads off the engine thread's CPU took **0.32 to 0.39 ms less a round** with one writer on two DGX Sparks: 68.2 to 69.0 tokens/s (+1.2%). All 50 replies were the same token for token, and each of the 50 was faster.

## On `main`, with the patch

Measured on December 30, 2026 UTC. Run `python3 -IB on_main.py` in this folder to recompute the table from `on-main.csv`. One writer, 96K tokens, 10 replies a start.

| Start, in this order | Patch `0177` | tokens/s | ms a round |
|---|---|---:|---:|
| **B1** | **with** | **60.45** | **38.01** |
| A1 | without | 59.33 | 38.72 |
| A2 | without | 59.45 | 38.65 |
| **B2** | **with** | **60.28** | **38.11** |

All 10 replies had the same tokens and rounds in every start. The patch has no switch, so two images were compared: `main` with my ten open patches, all others switched off, against `main` with only `0182`, switched off. So the difference is not from `0177` alone beyond doubt, but the other patches do nothing while they are off. It is also larger than the 0.32 to 0.39 ms from moving the threads by hand.

## What was wrong

With `TF_TP_PLAN_PIN=auto`, which `scripts/config.sh` always sets, the engine thread binds itself to one CPU when it sends or receives its first plan. The Engram gate's reader and the NVMe keepalive are started later by that thread, and a new thread inherits the binding. All three then shared CPU 19 on both Sparks.

Time the threads spent ready to run but waiting for the CPU, from `/proc/PID/task/TID/schedstat`, for one start with the same work:

| Thread | Head, shared | Head, moved | Worker, shared | Worker, moved |
|---|---:|---:|---:|---:|
| Engram reader | 590 ms | 21 ms | 919 ms | 14 ms |
| Engine thread | 680 ms | 39 ms | 1,042 ms | 97 ms |

## Result

Run `python3 -IB reproduce.py` in this folder to recompute it from `replies.csv`.

| Start | Engram threads | tokens/s | ms a round | Paired difference | Equal replies |
|---|---|---:|---:|---:|---:|
| W | on the engine's CPU, as today | 68.15 | 33.67 | | |
| **M** | **moved to CPUs 16-18** | **68.95** | **33.27** | **-0.391 against W** | **50/50** |

W and M are fresh starts of the same image. Both first answered 12 short requests, because the threads exist only after a first request. In M the two threads were then moved by hand with `taskset -pc 16-18 TID` on both Sparks, before the 50 replies. Patch `0177` does the same from inside the engine.

Two more starts, A1 and A2, had no short requests first. They lay 0.021 ms apart, which shows the noise between starts. Against the mean of these two, M is 0.32 ms faster and W 0.07 ms slower, so 0.39 is the upper end.

**The short requests also change the replies.** 17 of the 50 replies differ between W and A1, although nothing but those 12 requests differs. We do not know why yet. "Equal" on this page therefore means: between starts that served the same requests before.

**It only helps rounds that read rows from the drive.** When the same 50 replies were repeated in a running server, their rows were already in memory, and moving the threads made no difference (0.004 ms).

## Setup

- Two GB10 (SM121), TP2, dual-port 200 Gb/s RoCE, `ROCE_CPU=15`. DeepSeek-V4.1-Flash-1214-DERISKED EXL3 2.9 bpw, `CONTEXT=1048576`, `PARALLEL=6`, `VISION=1`, `EXPERT_TOPP=0.85`, `DRAFTS=1`.
- One writer on a cached context of 100K nominal tokens, temperature 1, `top_k` 20, 50 replies of 192 tokens, a fixed seed for each reply and a fixed table of draft costs.
- The engine was v1.6.1 (`1035d44`, TensorFold `83b5b7f1`) plus #316 and further patches that are not in `main`, with the same faster settings on in every start. Expect other absolute speeds on `main`.

## Limits

- One start with the threads moved, one benchmark text, one writer, one pair of Sparks.
- The table of this section was measured by moving the threads by hand. The patch itself was measured on `main`, see above.
- A container that may use only one fast CPU was not measured. There the threads move to a slower CPU.
