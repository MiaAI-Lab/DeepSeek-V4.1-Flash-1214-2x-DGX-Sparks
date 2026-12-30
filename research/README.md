# Research notes

Measurements, ideas and dead ends from making this recipe faster on two DGX Sparks. They are here so that nobody has to repeat a test, and so that you can add what you find.

| Topic | Start with |
|---|---|
| [The hardware](hardware/README.md) | Core layout, speeds and delays, how a Spark fails, what misleads you when measuring |
| [Decode and prompt speed](decode-speed/README.md) | [FINDINGS.md](decode-speed/FINDINGS.md): every idea with what came out, on one page |
| [Archive](archive/README.md) | About 150 older notes, **not reviewed**: ideas, kernel studies, caching, splitting work, reviews |

## Give this to your coding agent

Paste it at the start of a session in a checkout of this repository. The full rules are in [AGENTS.md](AGENTS.md).

```text
Before you work on performance in this repository, read research/README.md, research/AGENTS.md,
research/hardware/README.md and research/decode-speed/FINDINGS.md. research/archive is unreviewed: use it for ideas, not as proof. Do not repeat a test that is listed there unless you say what is different this time.

Treat these notes as a living record. Whenever you learn something, update them in the same branch:
- add results, also when nothing was gained or something got slower;
- correct a statement that your data contradicts, and say what it said before and why it changed;
- expand an entry when you know more, and add new ideas with the cheapest test that would decide them;
- when you have checked something from the archive, move it to the hardware or findings page;
- mark every number as measured, computed or guessed, with commit, settings, number of starts and spread.

Never write a guess as a result. Leave out prompts, replies, host names, addresses, local paths and secrets.
Before you finish, tell me which notes you changed, or that you learned nothing that belongs in them.
```

## Add something by hand

Open a pull request that changes the notes. One line in the register with a result and its settings is enough. A test that found nothing is as welcome as a gain.
