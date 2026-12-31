#!/usr/bin/env python3
"""accept_pair.py BASE.jsonl NEW.jsonl [KILL_POINTS]: two arms' TF_DSV41_ACCEPT_LOG files compared draft by draft (0753).

Both arms ran the same requests one at a time, greedy or with fixed seeds, so they emitted the same tokens. A round that
starts at the same position of the same request then drafts the same tokens' successors in both arms, and only the drafter
differs. Prints acceptance in each arm, the paired difference with its standard error, and the verdict (exit 0, 1, 2)."""
import json
import math
import sys


def requests(path):
    """Per request in order of its first commit: {start position: (drafts, accepted)}."""
    open_, done = {}, []
    for line in open(path):
        try:
            e = json.loads(line)
        except ValueError:
            continue  # a line cut off by a stop
        if e.get("ev") != "commit":
            continue
        s = open_.get(e["slot"])
        if s is None or e["generated"] < s[-1]["generated"]:
            s = open_[e["slot"]] = []
            done.append(s)
        s.append(e)
        if e["finished"]:
            open_.pop(e["slot"])
    out = []
    for s in done:
        # `generated` counts the round's own tokens or stops before them: the steps between commits tell which
        own = sum(b["generated"] - a["generated"] == b["keep"] for a, b in zip(s, s[1:]))
        before = sum(b["generated"] - a["generated"] == a["keep"] for a, b in zip(s, s[1:]))
        r = {}
        for e in s:
            if e["drafted"] and e["rows"] > 1 and not e["finished"]:
                start = e["generated"] - (e["keep"] if own >= before else 0)
                r[start] = (e["rows"] - 1, max(0, min(e["keep"], e["rows"]) - 1))
        out.append(r)
    return out


def rate(rs):
    d = sum(n for r in rs for n, _ in r.values())
    a = sum(k for r in rs for _, k in r.values())
    return d, a


def main():
    base, new = requests(sys.argv[1]), requests(sys.argv[2])
    kill = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    if len(base) != len(new) or not base:
        print(f"{len(base)} and {len(new)} requests: the arms did not run the same ones")
        return 2
    for name, rs in (("base", base), ("new", new)):
        d, a = rate(rs)
        rounds = sum(len(r) for r in rs)
        print(f"{name}: {len(rs)} requests, {rounds} rounds, {d} drafts, {100 * a / max(d, 1):.2f}% accepted, {a / max(rounds, 1):.3f} a round")
    drafts = lost = won = 0
    diffs = []  # per shared round: (drafts, accepted new - accepted base)
    for b, n in zip(base, new):
        for at in b.keys() & n.keys():
            m = min(b[at][0], n[at][0])
            x = min(n[at][1], m) - min(b[at][1], m)
            drafts += m
            won += max(x, 0)
            lost += max(-x, 0)
            diffs.append((m, x))
    if drafts == 0:
        print("no round starts at the same place in both arms")
        return 2
    p = (won - lost) / drafts
    se = math.sqrt(sum((x - p * m) ** 2 for m, x in diffs)) / drafts
    print(f"paired: {len(diffs)} rounds, {drafts} drafts; new wins {won}, loses {lost}: {100 * p:+.3f} points, standard error {100 * se:.3f}")
    if 100 * (p + 1.64 * se) < -kill or 100 * p <= -kill:
        print(f"KILL: acceptance falls by {kill} points or more")
        return 1
    if 100 * (p - 1.64 * se) > -kill:
        print(f"PASS: a fall of {kill} points is ruled out at 95%")
        return 0
    print("UNDECIDED: more drafts")
    return 2


sys.exit(main())
