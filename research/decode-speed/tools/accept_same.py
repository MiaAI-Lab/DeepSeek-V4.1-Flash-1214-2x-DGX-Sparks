#!/usr/bin/env python3
"""accept_same.py BASE.jsonl NEW.jsonl: did two arms compute the same bits? (0750, 0752, 0754: they must.)

Reads two TF_DSV41_ACCEPT_LOG files of the same requests, sent one at a time with fixed seeds. The drafter's raw confidences
of a round come from the backbone's states, so a changed bit shows up there to five digits before it shows up in a token.
Compares, per request and position, the confidences and what was kept, and prints each arm's median time between rounds.
Exit 0: the same, 1: not, 2: too little in common."""
import json
import statistics
import sys


def read(path):
    """[(per request {start: (confidences, rows, kept)})], round times in ms."""
    reqs, asks, last, times = [], {}, {}, []
    for line in open(path):
        try:
            e = json.loads(line)
        except ValueError:
            continue  # a line cut off by a stop
        if e.get("ev") == "choose":
            for a in e["asks"]:
                asks[a["slot"]] = a
        elif e.get("ev") == "commit":
            s = e["slot"]
            if s not in last or last[s]["finished"] or e["generated"] < last[s]["generated"]:
                reqs.append({})
            elif e["drafted"]:
                times.append((e["t"] - last[s]["t"]) / 1e6)
            a = asks.pop(s, None)
            if a and e["drafted"]:
                reqs[-1][a["start"]] = (a["conf"], e["rows"], e["keep"])
            last[s] = e
    return reqs, times


def main():
    (a, ta), (b, tb) = read(sys.argv[1]), read(sys.argv[2])
    common = conf = kept = 0
    first = None
    for i, (x, y) in enumerate(zip(a, b)):
        for at in sorted(x.keys() & y.keys()):
            common += 1
            other = x[at][0] != y[at][0]
            conf += other
            # what is kept can only be compared when both windows had as many rows
            wrong = x[at][1] == y[at][1] and x[at][2] != y[at][2]
            kept += wrong
            if (other or wrong) and first is None:
                first = (i, at, x[at], y[at])
    seen = max(sum(map(len, a)), sum(map(len, b)))
    print(f"requests {len(a)} and {len(b)}; rounds at the same position {common} of {seen}")
    for name, t in (("base", ta), ("new", tb)):
        if t:
            print(f"{name}: median {statistics.median(t):.3f} ms from commit to commit, {len(t)} rounds")
    print(f"other confidences: {conf}; other kept counts at the same rows: {kept}")
    if first:
        print("first: request {}, position {}: {} against {}".format(*first))
    if conf or kept:
        print("NOT THE SAME")
        return 1
    if common < 200 or common < 0.95 * seen:
        print("too little in common: the arms did not write the same text, or got other requests")
        return 1 if common >= 200 else 2
    print("the same")
    return 0


if __name__ == "__main__":
    sys.exit(main())
