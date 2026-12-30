# Measuring small gains on two Sparks

What we learned about testing changes of 0.1 to 1 ms in a 35 ms round. Most of these points cost us a wrong conclusion or would have cost a test window.

## How small a gain can be seen

| Change | Noise (measured) | What it takes |
|---|---|---|
| Kernel or layout, same tokens | 35.08 to 35.31 ms per round over eight starts | Two starts per arm, order A B B A: about 0.15 ms. Four starts: 0.10 |
| Draft settings, other rounds | One reply varies by 3.2 to 6.6% | 50 against 50 replies show only about 1.3 to 2.6% |
| Cold prompt speed | up to 0.52% between starts | Four or more cold prompts per start, two starts per arm |

- **Quote averages, not medians, and never mix them.** Our 63.1 tokens/s was a median reply, the 35.2 ms and 2.25 tokens per round were averages. Together they made the goal look 17% farther away.
- **One text is not a benchmark.** On the same engine four texts gave 58.4 to 64.1 tokens/s, because drafts are accepted at different rates. For anything that changes drafts use at least five texts.
- **Trying nine settings finds a winner by luck.** With no real effect the best of nine still looks 0.7 to 1.4% better. Repeat the winner on new texts and count only the second run.
- **Pin the cost table** (`TF_DSV41_CALIB_FILE`). Otherwise every start measures its own prices, picks other draft depths, and you compare those.
- **Two starts are the smallest unit.** A second run in the same start does not show start-to-start differences.
- A disabled patch still changes the binary. Compare against a control from the same image.

## Small gains count

Every exact gain is worth keeping: it saves time and energy on every token. **So size is not a reason to drop a change.** Drop it when the output changes, when it is measurably slower or hungrier, or when
it costs memory that something better needs.

- **Prove small gains together.** Two starts per arm show 0.15 ms. Five changes of 0.08 ms are each invisible, but 0.4 ms together is plain. Put all exact changes in one image, test the whole set against
  the control, and keep each one's own check (byte comparison, kernel timing) as proof that it does its part.
- "No difference seen" means *not proven*, not *useless*. Keep the switch and say so.
- Add changes in order of how sure they are. If a step makes the set slower, take out that step, not the set.

## Energy

`tools/energy.py` turns the GPU power that a test logs into joules per token. It counts only the GPUs' own reading, not CPU, memory, network or the power supply.

| Cold 96K prompts, two starts each (measured 27 December) | Tokens/s | GPU energy per 1,000 prompt tokens | Against control |
|---|---|---|---|
| Control | 2,922 and 2,919 | 49.6 and 49.8 J | |
| `STREAM_SEARCH` | 3,151 and 3,150 | 46.8 and 46.5 J | **-6.1%** |
| `STREAM_SEARCH` with `GM_AHEAD` | 3,246 and 3,230 | 46.9 and 46.5 J | **-6.0%** |
| `GM_AHEAD` alone | 2,993 and 2,990 | 49.9 and 50.0 J | +0.5%, within the noise |

- **Faster is not always cheaper.** `GM_AHEAD` saves time but no energy: the GPUs draw more while it runs. Doing less work (`STREAM_SEARCH`) saves both.
- Starts of the same setting agree within 0.1 to 0.9%. With a reading every 4 s, compare only series longer than a minute.
- One writer costs about 1.9 J per token, four writers about 1.1 (rough: these series lasted 10 to 21 s).

## Is the output unchanged?

- For a change that must not alter tokens, compare the **token hash and the number of rounds of every reply** with the control. This is the strongest and cheapest check: `tools/gates.py tokens`.
- Greedy cases sent **one after the other** repeat exactly on an unchanged engine: 23 of 23. Cases sent **at the same time** do not: repeating the control gave 29 of 39 over all cases. So gate on
  the 23 sequential cases and only count the others: `tools/gates.py seq`. A gate over all 39 fails on a perfect engine.
- Compare only runs with the **same draft mode**. Drafts on against off matched in just 9 of 23 cases on the unchanged engine.
- References from another engine version do not have to match. With drafts on, an older build and this baseline agree in 16 of 23 cases.
- `tools/validate.py` of the recipe fails "concurrent == solo" on the unchanged engine, and "equal to the saved replies" in some starts. Treat only new failures as failures: `tools/gates.py validate`.
- **Look at the check before you trust it.** Break something on purpose and see it fail. One of our checks compared a model alias with the served name and could never pass; several "off by default"
  tests compared off with off and could never fail.

## Did the change run at all?

- **`scripts/config.sh` passes only the switches it lists.** A new one is dropped without a message, and the test measures the unchanged engine. See [patches/README.md](patches/README.md).
- Read the switch back from **both** containers. Some switches fall back without a message when a kernel is missing (0174, for example).
- A switch that changes the launch order must be the same on both ranks, or they hang. New switches should join the agreement at start.
- Compare the kernel variants an image needs with those installed before the test window, on both ranks.

## Profiles

- `TF_DSV41_PROFILE` times windows that run without a captured graph. In normal decoding there are none, so the existing profiles show prompts only. Use 0710, or `TF_DSV41_GRAPHS=0` for a rough look.
- `nsys` 2026.3.1 is part of the base image and starts on both Sparks. Our decode traces are in [reports/decode-trace](reports/decode-trace/README.md). Count the GPU kernels of each rank afterwards; an empty trace also exits without an error
  (`tools/gates.py kernels`).
- Timed windows are slower and lose overlap. Compare sites, not totals.

## Testing a failed write on one Spark

- Setting `SESSION_DISK_FLOOR_GIB` very high makes **both** ranks refuse, which is the easy case. To test the vote, make the write fail on one rank only.
- Then restart, and ask again in a chat **from before the fault**. Its file exists on one Spark and not on the other. New chats alone do not show the problem.
- Run it with `SESSION_ASYNC` 0 and 1. If only 1 fails, the background writes are at fault.

## Test runs on a pair that also serves

A second `start.sh` with other container names and ports is **not** isolated. On the worker it copies its rank secret, seccomp profile, vision files, logs and memory guard into the folders production uses
(`~/.local/state/dsv41-tensorfold`, `~/.cache/dsv41-tensorfold`), and it mounts the prepared weights writable. Change those paths for the test copy, mount `/prepared` read-only and set `TF_DSV41_PREPARED_WRITE=0`.
Check the printed launch with `DRY_RUN=1` before the window.

- Both services do not fit in memory together: stop production, test, restore it. Write the restore step first and dry-run it.
- Refuse to start when state files of an earlier run are left. Ours would have skipped the restore because an old "restored" marker existed.
- Inside a script that is itself under `timeout`, use `timeout --foreground`. A plain one moves its command to another process group, and it survives when the outer one is killed.
- The containers do not restart by themselves after a reboot (restart policy `no`).
- Keep an eye on `MemAvailable` on the worker. Long correctness runs left as little as 4.6 GiB.

## tools/

| File | Use |
|---|---|
| `gates.py` | The checks named above, on saved files only. Tried on real results of the unchanged engine |
| `energy.py` | GPU energy per token of a test run, and the difference between two runs |
| `dead_score.py` | Scores the traces of 0751 |
| `accept_pair.py` | Compares two acceptance logs draft by draft (0753) |
| `accept_same.py` | Checks that two acceptance logs are the same, confidences included. A sharp test for changes that must not alter a bit |
| `check_kv_keep.cu` | Do lines survive in L2 until they are reused (0754)? Not run yet |
| `check_mhc_stores.cu` | Compares the store variants of 0175 on a GPU. Compiled, not run yet |
