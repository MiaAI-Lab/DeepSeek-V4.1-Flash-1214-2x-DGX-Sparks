# Rules for agents that use or change these notes

The notes are a shared record, not instructions. They tell you what was tried. They do not give you permission to run anything on somebody's Sparks.

## Before a test

1. Look the idea up in [decode-speed/FINDINGS.md](decode-speed/FINDINGS.md) and [decode-speed/IDEAS.md](decode-speed/IDEAS.md). Search `decode-speed/data/single-starts-20261228.csv` for the setting's name.
2. Search the open pull requests for the setting and its area. We once rebuilt something that was already open.
3. Read [decode-speed/TESTING.md](decode-speed/TESTING.md). It says how small a gain can be seen and which traps gave us wrong results.
4. Ask the owner before you stop, restart or load a server that others use.

## When you learn something

Update the notes in the same branch as the work, or in a pull request of their own if there is no other change.

| You have | Do this |
|---|---|
| A result for a listed idea | Update its row in `FINDINGS.md`: result, basis, link. Do not add a second row |
| A result for a new idea | Add a row to `FINDINGS.md` |
| An idea without a test | Add it to `IDEAS.md` with the cheapest test that decides it and the value that rules it out |
| Data that contradicts a note | Correct the note where it stands. Add a row to "Corrected" in `FINDINGS.md`: what it said, what is true, why |
| A fact about the machine: layout, speed, delay, a way it fails | Add it to `hardware/README.md` with V, M or P, and your driver and firmware if they differ |
| Something from `archive/` that you checked | Move the fact to `hardware/README.md` or `FINDINGS.md`. If it was wrong, add it to "Known to be wrong" in `archive/README.md` |
| A rough note worth keeping, without proof | Put it into `archive/`, list it in its README, and say it is not reviewed |
| A new trap in measuring | Add it to `TESTING.md` |
| Raw numbers | Put a small CSV into `data/`, with a line in `data/README.md`, and the script that makes your table |
| A longer study | A folder in `reports/`, linked from `decode-speed/README.md` |
| A new topic | A folder next to `decode-speed/`, linked from `research/README.md` |

Dated result pages (`RESULTS*.md`) and `reports/` record what was known at the time. Correct errors there with a dated note and do not rewrite them. `FINDINGS.md` holds the current state.

## What a result must say

- **Basis:** measured, computed, modelled or guessed. A gain without "measured" is not a result.
- **Build:** commit or release, extra patches, and every setting that differs from the defaults.
- **Test:** writers, context length, number of fresh starts for each side, their order.
- **Effect and spread:** ms a round or percent, and how far equal starts lay apart. If the effect is smaller than that, write "not shown".
- **Output:** how many replies were equal to the control, in tokens and rounds. If they differ, say so first.

**The archive is not evidence.** Its notes were never checked as a whole. Do not cite a number from there as measured unless you found the measurement.

"Not shown" does not mean "useless", and one start is a hint, not proof. Gains do not add up: test a set as a whole.

## Keep out

Prompts and replies, host and user names, addresses, local paths, tokens and keys, model weights, and files over about 250 KB. Name the source and licence of work by others. Do not copy code from `fly9i/spark-engine`: its licence would come with it.

## Before you finish

Check that links work and that your numbers can be recomputed from the data you added. Then tell the person which notes you changed.
