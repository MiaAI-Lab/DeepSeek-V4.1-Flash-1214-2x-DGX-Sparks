> **The gap between two verifications, version A.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. The final patch builds on this version, with one part of version B: see ../gap-final/README.md.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# 0720 gap: the time between two verifications

**Result.** The 3.05 ms is the draft pass on the GPU, not host work, and it cannot start earlier at a profit. What can
move is about 0.1 ms of host work around it. The patch moves that, off by default, with counters.
Expected: **0.07 to 0.12 ms a round, +0.13 to +0.22 tok/s at 63.1** (computed; about half of it rests on guesses, section 4).
This area cannot give the 3.6 ms that 70 tok/s needs: all host work of a round is 0.24 ms (timers of Dec 20) to 0.3 ms (Dec 22).

Labels: **[M]** measured, with the place; **[C]** computed, script named; **[G]** guessed. Nothing here was run on a GPU.
Paths are under `zig/src/`; `D/` is `families/deepseek_v41/`, `L/` is `core/lanes/`. Lines are the base tree's (`ce801c33`).
Dec 20 is `docs/research/profiles/2026-12-20_phases_exp1.json`, Dec 22 is `2026-12-22_repo_review_and_experiment_plan.md` 10.7.

## 1. One solo round, from the last layers to the next first launch

GPU, both ranks, in stream order. The host queues all of it about 30 ms ahead, right behind the window's graphs.

| # | GPU work | where | waits for |
|---|---|---|---|
| G1 | layers 37-39 write the drafter's inputs, then a mark | `D/config.zig:99` | the layer before |
| G2 | head, top-k of each row, candidates exchanged | `D/sampling_pipe.zig:205` `:206` | G1, peer |
| G3 | candidates to the host + mark; token choice on the GPU | `D/sampling_gpu.zig:656` `:657` `:658` | G2 |
| G4 | choices copied; accepted rows + bonus found; copy to rank 0 + mark | `D/dspark_slots_device.zig:139` `:244` `:247` | G3 |
| G5 | side stream: the window's rows into the drafter's rings | `D/dspark_slots_ingest.zig:23` `:45` | G1 only: **already overlaps** G2-G4 |
| G6 | the pass: rows staged; 3 blocks on 3 rows; head | `D/dspark_slots_device.zig:285` `:304` | **G4 (bonus token), G5**, peer |
| G7 | 3 times: Markov scores, local top 64, 560 B exchanged, merge | `D/dspark_dev.zig:436` `:441` `:443` `:444` | G6, peer, the step before |
| G8 | confidences; 192 B to rank 0 + mark | `D/dspark_dev.zig:454` `:457`, `D/dspark_slots_device.zig:307` | G7 |
| G9 | **idle** until the next window's first graph | | H8 on each rank |

| # | Host, rank 0 | where | waits for |
|---|---|---|---|
| H1 | waits for the candidates (the whole verify), picks the tokens | `D/sampling_gpu.zig:660`, `D/sampling_pipe.zig:231` | G3 |
| H2 | checks the accepted rows, commits: **`commit` in the log** | `D/dspark_slots_device.zig:343`, `L/engine.zig:244`, `D/draft/policy.zig:179` | G4 |
| H3 | some draft rejected: message + 3 carry launches (queued behind the pass) | `L/engine.zig:246`, `D/batch.zig:336` `:349` | nothing |
| H4 | **waits for the pass** | `L/engine.zig:257`, `D/dspark_slots_device.zig:494` | **G8** |
| H5 | two Engram read-ahead messages; drafts stored | `D/draft/lanes.zig:559` `:605` | H4 (the first need not) |
| H6 | tokens delivered, planner, loop | `core/lane_rounds.zig:227` `:228` `:141` | H4 (need not) |
| H7 | copy lookup, depth: **`choose` in the log** | `L/engine.zig:233`, `D/draft/policy.zig:39` | H4 |
| H8 | arm message; all drafts kept: message + 3 launches (need not wait); rows message | `D/draft/lanes.zig:389`, `D/batch.zig:208` `:223` | H7 |
| | pages, program, row table; Engram arm; 3 carry copies; fingerprint; **first graph** | `D/batch.zig:232` `:237` `:242` `:244` `:251` `:292` `:302` | |

| # | Host, rank 1: rank 0's messages in their order (`D/forward_follow.zig:239`) | where | waits for |
|---|---|---|---|
| F1 | sample message: queues G2-G8 as rank 0 does and waits for the candidates too; its tokens are dropped | `D/sampling_gpu.zig:632` `:660` | G3 |
| F2 | H3's keep message: 3 carry launches; H5's messages: its Engram reads start | `D/batch.zig:452` `:458` | the messages |
| F3 | H8's arm, keep and rows messages: the same steps from "pages" to its own **first graph** | `D/dspark_slots.zig:651`, `D/batch.zig:470` | H8's sends, never the pass |

Rank 1's first graph is rank 0's send, the wire and its own F3 behind H7; layer 0's first exchange waits for the later rank.
Rank 1 polls the plan socket for 5 ms (`TF_TP_PLAN_LINK=rdma`), longer than the pass, so it does not sleep in the gap.

## 2. What the 3.05 ms is

`accept-20261222.jsonl`: 1,854 long solo drafted rounds, 1,828 with the same reply's next choice. `commit` to `choose`, median ms [C, `log_gap.py`]:

| all | rows 2 / 3 / 4 | kept 1 / 2 / 3 / 4 | all kept / some rejected | next pass 3 / 5 drafts |
|---|---|---|---|---|
| 3.052 (p5 2.867, p95 3.379) | 3.056 / 3.042 / 3.055 | 3.059 / 3.040 / 3.046 / 3.058 | 3.052 / 3.052 | 3.049 / 3.600 (n 31) |

The later half of the log: 3.032; rows 3.048 / 3.015 / 3.043; kept 3.041 / 3.022 / 3.024 / 3.053. Context 90-150K 3.057, past 250K 3.041,
while the verify goes from 30.7 to 33.8 ms. So the gap depends on nothing but the pass's width. The pass is 3.0 ms a round
[M, Sparks, Dec 22, one stream, 96K] and the host's time in the pass call is all waiting: 3.507 of 3.509 ms [M, Sparks, Dec 20].
The gap is H4, plus at most about 0.1 ms of H5-H7 [C]. No round looks like a missed device start: the six gaps past 3.8 ms are
five-draft passes, and none lies between 5 and 50 ms.

**Starting the pass on a guess loses**, for two independent reasons [C, `log_gap.py`]:
- The pass's first row is the bonus token. A guess is right only if every draft lands and the next draft is the bonus: 161 of
  1,854 rounds, 8.7 %, by the calibrated chance (11.6 % by raw confidence; the log has no tokens). In 54 % of rounds a draft is
  rejected, so the bonus is by definition not the draft.
- Its inputs come from layers 37-39, so a right guess hides only G2-G4, 1.0 to 1.5 ms [G]: 0.09 to 0.13 ms a round before any
  cost. Several guesses at once cost 0.166 ms a row [C from M, `fixed-p6.json`: 3.279 ms at 3 rows, 3.611 at 5], 3 rows each.

The patch counts this ceiling live from the tokens, to check the log's 8.7 % on real traffic.

## 3. What the patch does

One switch, `TF_DSV41_GAP`. Unset or 0: today's order and no new clock read. `1`: all. Or words, by comma or space:

| word | what changes | falls back to today's order, reason logged once |
|---|---|---|
| `count` | nothing but counters (every word counts too): the arm to compare with | |
| `collect` | rank 0: a lone writer's H4 moves into the next round, so H6 runs beside the pass and tokens leave about 3 ms earlier. H5's first message and H8's whole-window keep go out before the wait. | several writers, wall-clock pricing, reply ended, no drafts asked, grammar or logprobs, no pass running, a pass for another path or token |
| `head` | both ranks, every window: the head graph (layer 0, at 96K calls 0-22 of 928) goes out right after the row table; Engram arm, carry copies and bookkeeping follow while it runs, then the tail graph | graphs off, `TF_DSV41_ROUND_GRAPH` not split and gate, a head that reads Engram rows or a carry |

Nothing is speculative: no work starts that today's order would not run, so a miss has nothing to undo. Prompt work, a cancel, a
handover, a second writer or a save first drafts the held request, as if it had never waited (`L/engine.zig` `settle`). One case
differs, with sessions off only: a writer cancelled right after a round that kept every draft has it kept before its slot is emptied, not dropped.
The setting goes through the rules table, is refused when malformed, and joins the boot frame: ranks that differ refuse to start.
No CUDA symbol, no launch argument and no message content changes.
Counters: `dsv41 gap:` (rank 0: collects moved, stayed and why, commit to choice, wait, pass in to window call, guess ceiling) and
`gap (rank N):` (both: head first or why not, window call to first launch, host work behind it), at shutdown.

## 4. Expected gain

| part | ms a round | basis |
|---|---|---|
| `head`: Engram arm, carry copies, bookkeeping, fingerprint | 0.03 - 0.055 | [M, Sparks, Dec 20, `host_cost.py`] stage 0.029 and launch 0.074 without captures; minus the row table and two graph launches [G] |
| `collect`: delivery, planner, loop | 0.02 - 0.05 | [G] |
| `collect`: whole windows kept early | 0.010 | [C] 0.0226 a keep [M, same] x 45.7 % of rounds |
| `collect`: first Engram message | 0.01 | [G] |
| **sum** | **0.07 - 0.12** | 0.2 - 0.35 % of 35.2 ms |

## 5. Tests on this host (x86, no GPU)

| what | command (`zig build -j3 STEP...`; the base is a clean export in /tmp) | result |
|---|---|---|
| the base's nine steps, on base + this patch file | `compile-dsv41-server test-dsv41-{bounds,cuda,serve,env}-host test-dsv41-{forward,state,kv,draft}` | 1,416 pass, 7 skipped, the base's 11 failures and no other (base: 1,399 pass) |
| the same, test by test | both trees' forward, draft, serve and cuda test binaries, names and verdicts compared | 1,186 named tests equal, 15 new, all pass |
| engine, rows, boot | `test-lanes-host test-dsv41-device-host test-dsv41-startup-env-host test-lane-{invariance,slot-reuse,strand,interrupted}-host test-lanes-stage-host test-dsv41-serve-line-host` | 605 pass, 1 skipped, 0 fail |
| the golden tape is the base's | the rig on the clean export | 139 lines equal on both ranks |
| the tests can fail | `mutants.py`: the patch broken in 8 ways, one at a time | all 8 fail a new test |
| style | `zig fmt --check`; `lean_check.py` + `lean_new.py`; `env_names.py` | clean; 0 new; the base's 103 problems, 0 new |

- **Off is today** (`batch_gap_test.zig`): production `Batch`es of both ranks over a fake driver. Unset and `count` give the base tree's calls,
  with arguments, in order: kept and cut windows, a second writer, a cancel, a saved turn.
- **`collect`** (`draft/gap_test.zig`): 150 random schedules of 1 to 3 writers with joins, cancels, handovers and host work between rounds.
  Windows, keyed draws, passes, ingests, warms, drafter rings, depths, tokens and the rows a save would hold equal the run without it.
- **`head`** (`batch_gap_test.zig`): the served emitter at 11 row counts, 5 contexts, both ranks: the head reads nothing staged after it.

## 6. Risks

- **Engram reads start later under `head`**, by one graph launch (0.02-0.03 ms [G]), while layer 1 starts earlier. A row that is
  not warm would make the GPU wait there. `choose` to `commit` would show it.
- **The tail must be queued before the head ends** (about 0.7 ms [G], a 43rd of the window). `host work behind it` in the counters shows it.
- A round that fails after its head went out has written layer 0's rows past the kept ones. The next window rewrites them before
  any read, as after a rejected draft (tested on the host for a refused Engram round). Under `collect` a failed Engram read of a
  round that kept every draft is raised at that round's end, not at the next one's start.
- Rank 0's fair-share clock books a held pass (at most 3 ms) with the prompt piece that collected it, once a piece while a
  second writer's prompt is read. It moves when pieces run, not what is computed.

## 7. What only a GPU can tell

The gain. Whether the ranks' first graphs both move. Bit equality on the real kernels: the host test shows the same calls and that
the head shares no buffer with what moved behind it, not the results. The full window's launches with their real arguments were
not compared either: the host rig runs production code over a five-call window.

## 8. Test on the Sparks

1. Both ranks alike, production settings plus `TF_DSV41_ACCEPT_LOG=/cache/gap-<arm><n>.jsonl` (rank 0). Keep
   `TF_DSV41_CALIB_FILE=/cache/fixed-p6.json`, so both arms price depths from one table. Arms: `TF_DSV41_GAP=count` and `TF_DSV41_GAP=1`.
2. W1 with a fixed seed, 96K cached, 3 prompts of 1,500 tokens; order count, 1, 1, count, a restart between runs. About 2,000 rounds a run.
3. `python3 gap_ab.py count1.jsonl,count2.jsonl on1.jsonl,on2.jsonl` checks every round's depth, confidences, rows and kept rows,
   then pairs the rounds. On copies of the archived log with 1 ms of added noise a round, 2 x 1,828 rounds give +-0.045 ms (`--self-test`).
4. Stop the server with SIGTERM and read `dsv41 gap:` (rank 0) and `gap (rank N):` (each rank).
5. Then W2 to W6 once an arm, with a client that leaves mid-reply and a chat that is saved and resumed.

**Pass:** replies byte-equal; `gap_ab.py` says identical and PASS (trimmed mean -0.05 ms or better, interval below 0); at least 95 % of
W1's rounds moved (98.7 % of the log's long solo rounds lead into another choice), all windows head first on both ranks; ms a round of W2 to W6 within 0.5 %.
**Fail:** any different token, draft or depth (stop, leave it unset), or an interval that reaches 0 (drop the patch, keep `count`).
If only one part pays, `collect` shortens `commit` to `choose`, `head` shortens `choose` to `commit`; run the words alone.

**Next, not built:** start layer 0 of the next window on the GPU behind the pass, for the widest window, without waiting for the
host. That could hide the whole idle time (up to about 0.2 ms [G]), but needs equal bits at every row count, which no host test shows.
