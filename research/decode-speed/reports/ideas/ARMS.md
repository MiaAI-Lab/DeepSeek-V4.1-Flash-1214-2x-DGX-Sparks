# Spark arms for 0750 to 0754

One image for everything: today's image with `0750-0754-all.patch`. Every switch is read at the start, so an arm is a start. Six starts and one
program without a server. **None of this has run on a GPU.** Times are computed from 35.2 ms a round; loading is not counted.

## Before the first start

1. **`scripts/config.sh` passes only the names it lists. Without this line, every arm silently measures the base.** Behind its
   `TF_DSV41_ACCEPT_LOG` line add:

   ```bash
   for _n in FRONT_SPLIT DEAD_TRACE ROUND_PREFETCH DRAFT_FOLD KV_KEEP; do _v=TF_DSV41_$_n; [[ -z "${!_v:-}" ]] || _out+=("$_v=${!_v}"); done
   ```

   After each start check both containers: `docker exec CONTAINER env | grep -E 'FRONT_SPLIT|DEAD_TRACE|ROUND_PREFETCH|DRAFT_FOLD|KV_KEEP'`.
2. All other settings as served today (`evidence/baseline-env.rank0`, `.rank1`), the fixed cost table `/cache/fixed-p6.json` too. One exception,
   in every arm: `SESSION_DISK=0`. Sessions stored under one drafter must not be read by another (0753), and every arm shall start equally cold.
3. Same clocks, no other request, one stream. The ranks refuse to start when a switch differs between them.

## The load

```bash
# LONG: 151 replies of 384 tokens, about 25,000 rounds and 50,000 drafts, about 15 minutes
python3 -I tools/ab_bench.py run --label ARM --container CONTAINER --workloads W1 --w1-streams 1 --context 96000 \
  --reps 151 --decode-tokens 384 --salt ideas --out runs/ARM.json
# SHORT: the same with --reps 20, about 2 minutes
```

The fixed `--salt` and the seeds give every arm the same prompts, so arms can be compared round by round. W1 is one kind of text (stories).
If 0753 passes, repeat its pair once on code before keeping it.

## Order: probes first

| # | Arm | Settings on top of today's | Load | Read | Decides |
| --- | --- | --- | --- | --- | --- |
| P | `check_kv_keep`, one idle Spark, no server | none; build line in its header | seconds | exit code, `after` and `before` | 0754: **kill** below 70% of the lines |
| 1 | `base1` | `TF_DSV41_ROUND_PREFETCH=time` `TF_DSV41_ACCEPT_LOG=/cache/base1.jsonl` | LONG | log lines `round prefetch (time, ...)` | the numbers all others are compared with |
| 2 | `probe` | `TF_DSV41_FRONT_SPLIT=probe` `TF_DSV41_ROUND_PREFETCH=time` | SHORT | `window` minus base1's | 0750: **kill** `wkv` and `all` above 500 us; `mhc` stays |
| 3 | `trace` | `TF_DSV41_DEAD_TRACE=/cache/dead` | SHORT, `--reps 40` | `dead_score.py` on both ranks' files | 0751: **kill** unless a layer up to 28 finds 30% at 0.2% wrong |
| 4 | `bits` | `TF_DSV41_FRONT_SPLIT=all` (`mhc` if 2 killed it) `TF_DSV41_KV_KEEP=<better word of P>` `TF_DSV41_ROUND_PREFETCH=both` `TF_DSV41_ACCEPT_LOG=/cache/bits.jsonl` | LONG | `accept_same.py`; `layer 0`, `window`, `draft pass` | bits of three patches at once; 0752: **kill** below 30 us at layer 0; the sum of the gains |
| 5 | `fold` | as 4, and `TF_DSV41_DRAFT_FOLD=fp8` `TF_DSV41_ACCEPT_LOG=/cache/fold.jsonl` | LONG | `accept_pair.py`; the `matrix` numbers of both ranks | 0753: **kill** at 0.2 points less acceptance |
| 6 | `base2` | as 1, log `/cache/base2.jsonl` | LONG | the same lines | how far two equal starts lie apart |

- Leave out `KV_KEEP` in 4 and 5 if P killed it. If 2 and P both kill, 4 is `mhc` with `both`.
- Arm 3 writes about 50 KB a row on rank 0, some 1 GB in all: look at the free space of `/cache` first.
- Arms 1, 4, 5, 6 are the order A B B' A: a drift shows as base1 against base2.

## Reading

```bash
python3 tools/accept_same.py base1.jsonl base2.jsonl    # must say "the same", or the load does not repeat and 4 proves nothing
python3 tools/accept_same.py base1.jsonl bits.jsonl     # must say "the same": 0750, 0752 and 0754 change no bit
python3 tools/accept_pair.py base1.jsonl fold.jsonl     # 0: a fall of 0.2 points is ruled out; 1: kill; 2: more drafts
python3 tools/dead_score.py dead.rank0.bin dead.rank1.bin
python3 -I tools/ab_bench.py compare --a runs/base1.json runs/base2.json --b runs/bits.json
```

- **Stop rule.** If arm 4's round is less than 0.2 ms shorter than the mean of 1 and 6, or less than twice their distance, drop 0750, 0752 and 0754
  together. No more starts.
- **If arm 4 pays,** find out who did it with one start a patch, the largest first: `FRONT_SPLIT` alone, `KV_KEEP` alone, both with `ROUND_PREFETCH=time`.
  0752 needs none: its own lines show it.
- **If arm 4 is not "the same",** the first suspect is 0750: start it alone with `mhc`, then `wkv`, then `all`. A changed bit kills the word.
- **If arm 5 fails,** one start with `DRAFT_FOLD=bf16` tells whether the idea or the 8 bits are to blame. `bf16` saves no time.
- Read `window` and `draft pass` from the same rank in every arm, best rank 1. `ACCEPT_LOG` is written by rank 0.
- `DEAD_TRACE` slows the server by waiting in every window. Never read a speed from arm 3.
