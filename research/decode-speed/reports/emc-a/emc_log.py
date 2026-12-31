"""Go or no-go from TF_DSV41_EMC_LOG: both rules' acceptance on the same tokens, read from TF_DSV41_ACCEPT_LOG's file.

    python3 emc_log.py LOG2 [--from START] [--today LOG1]

LOG2 comes from a start with TF_DSV41_EMC_LOG=2. LOG1 comes from one with TF_DSV41_EMC_LOG=1 that served the same requests in
the same order, one at a time: no token differs, so reply i is the same text in both and only the depth rule's price is left.
A line {"ev":"emc","r":round,"slot":s,"start":position,"rows":[...]} is one coupled window. Each row is
[a, A, today, land, agree, hit]: today's exact acceptance of the row, EMC's, the chance this very draft is kept by
either rule, the chance EMC's token is today's, and whether today's draw did equal the draft. The last row is the first
draft left out of the window. `null`: the pass gave no law for the row.
Tokens a round under a rule: 1 + sum over drafts i of the product of the chances of drafts 0 .. i, over the verified rows.
Under EMC_LOG=2 no row was chosen by its own draw, so both averages are unbiased; under EMC_LOG=1 the depth rule saw the
noise margin and only the per-row columns a and A are safe to compare.
Self-check (EMC_LOG=2): today's draw equals the draft with the chance the row's own laws give it, so the hits must add up to
the sum of those chances. If they do not, the logged p or q are not the engine's and no other number here means anything.
Speed of a reply: the tokens and the time between its first "choose" line and its last. The gain is EMC's tokens a round over
today's in LOG2, times LOG2's speed over LOG1's. Do not put a benchmark's own tokens/s in: its definition differs by 1.6%.
The forecast can be too high: under EMC the depth rule verifies more drafts than it did in LOG2. On the twin, whose confidences
say nothing about acceptance, +1.7% was foreseen and +1.3% came (twin_clock.txt). Only a run with TF_DSV41_EMC_TOPK=1 decides.
Errors are bootstraps, over 20-round blocks for tokens a round and over whole replies for the gain.
"""
import argparse
import json
import random
import statistics as st

WORTH = 0.02  # GO above this gain by two errors: what step 4 of REPORT.md's plan asks of the switch itself


def read(path, first):
    """Lone coupled windows in order: (rows, kept tokens, time in ns, start)."""
    out, cur = [], {}
    for line in open(path, encoding="utf-8"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e["ev"] == "choose":
            cur = {"t": e["t"], "lone": e["windows"] == 1}
        elif e["ev"] == "emc" and cur.get("lone") and e["start"] >= first:
            cur["rows"], cur["start"] = e["rows"], e["start"]
        elif e["ev"] == "commit" and cur.get("rows") and "keep" not in cur:  # the window's own; undrafted rounds log no "choose"
            cur["keep"] = e["keep"]
            out.append((cur["rows"], cur["keep"], cur["t"], cur["start"]))
    return out


def tokens(rows, at):
    """Expected tokens of the window when draft j is kept with chance rows[j][at]."""
    run = total = 1.0
    for r in rows[:-1]:
        run *= r[at] if r else 0.0
        total += run
    return total


def differs(rows):
    """Expected emitted tokens of the window that EMC changes, each reached under EMC."""
    run, total = 1.0, 0.0
    for r in rows[:-1]:
        if not r:
            break
        total += run * (1 - r[4])
        run *= r[3]
    return total


def fits(windows):
    """Standard deviations between the hits and what the rows' laws promise, over every logged row; and the rows without a law."""
    got = [r for rows in windows for r in rows if r]
    var = sum(r[2] * (1 - r[2]) for r in got)
    none = sum(1 for rows in windows for r in rows[:-1] if not r)
    return len(got), sum(r[5] for r in got), sum(r[2] for r in got), (sum(r[5] - r[2] for r in got) / var**0.5 if var else 0.0), none


def replies(w):
    """Reply by reply (a start that does not grow opens the next): EMC's and today's expected tokens, then its tokens and ms."""
    out, prev = [], None
    for rows, _, t, start in w:
        if prev is None or start <= prev[1]:
            out.append([0.0, 0.0, 0, 0.0])
        else:
            out[-1][2] += start - prev[1]
            out[-1][3] += (t - prev[0]) / 1e6
        out[-1][0] += tokens(rows, 3)
        out[-1][1] += tokens(rows, 2)
        prev = (t, start)
    return out


def speeds(today, coupled):
    """Tokens/s: today, under the new depth rule with today's draws, and EMC's expected on the same replies."""
    a, b = ([sum(c) for c in zip(*x)] for x in (today, coupled))
    now, blind = 1000 * a[2] / a[3], 1000 * b[2] / b[3]
    return now, blind, blind * b[0] / b[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--from", dest="first", type=int, default=0, help="only windows that start at this position or later")
    ap.add_argument("--today", metavar="LOG1", help="the log of the same requests under TF_DSV41_EMC_LOG=1")
    o = ap.parse_args()
    w = read(o.log, o.first)
    if not w:
        raise SystemExit("no lone coupled window in the log")
    print(f"{len(w)} lone rounds, {sum(len(r) - 1 for r, *_ in w)} drafts verified")
    print("row        n   today a   EMC A   today|draft  EMC|draft   same token   hit")
    for j in range(max(len(r) for r, *_ in w)):
        got = [r[j] for r, *_ in w if j < len(r) and r[j]]
        if len(got) >= 20:
            m = [st.fmean(g[c] for g in got) for c in range(6)]
            print(f"{j + 1:3d} {len(got):8d} {m[0]:9.4f} {m[1]:7.4f} {m[2]:13.4f} {m[3]:10.4f} {m[4]:12.4f} {m[5]:5.3f}")
    n, hits, want, z, none = fits([r for r, *_ in w])
    print(f"self-check: {hits} hits in {n} rows, {want:.1f} expected, z = {z:+.2f}{'' if abs(z) < 4 else ': THE LAWS DO NOT FIT THE DRAWS (or EMC_LOG=1)'}; "
          f"{none} verified rows without a law")
    per = [(tokens(r, 2), tokens(r, 3), k, differs(r)) for r, k, *_ in w]

    def summary(x):
        today, emc, kept, off = (st.fmean(c) for c in zip(*x))
        return emc - today, emc / today - 1, today, emc, kept, emc / off if off else float("inf")

    got = summary(per)
    blocks = [per[i:i + 20] for i in range(0, len(per), 20)]
    rng = random.Random(1)
    draws = [summary([x for b in rng.choices(blocks, k=len(blocks)) for x in b]) for _ in range(200)]
    err = [st.pstdev(d[i] for d in draws) for i in range(6)]
    print(f"tokens/round: today {got[2]:.4f} (emitted {got[4]:.4f} +- {err[4]:.4f}), EMC {got[3]:.4f}, "
          f"difference {got[0]:+.4f} +- {err[0]:.4f} ({100 * got[1]:+.2f}% +- {100 * err[1]:.2f})")
    print(f"tokens until a reply first differs from today's: {got[5]:.1f} on average")
    if o.today:
        a, b = replies(read(o.today, o.first)), replies(w)
        if len(a) != len(b):
            raise SystemExit(f"{len(a)} replies in {o.today} and {len(b)} in {o.log}: not the same requests, no verdict")
        now, blind, emc = speeds(a, b)
        picks = [rng.choices(range(len(a)), k=len(a)) for _ in range(200)]
        some = [speeds([a[i] for i in p], [b[i] for i in p]) for p in picks]
        gain, off = emc / now - 1, st.pstdev(e / n - 1 for n, _, e in some)
        verdict = "GO" if gain - 2 * off > WORTH else "NO-GO" if gain < WORTH else "UNDECIDED, log more replies"
        print(f"tokens/s on the same {len(a)} replies: today {now:.2f}, new depth rule alone {blind:.2f}, EMC {emc:.2f} expected, "
              f"{100 * gain:+.2f}% +- {100 * off:.2f}: {verdict}")


if __name__ == "__main__":
    main()
