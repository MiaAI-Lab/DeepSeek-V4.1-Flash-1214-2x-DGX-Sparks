"""What cached context adds to a round, and what splitting the search over the keys would take off again.

1. Measured rounds at 96K (data/requests.csv) less what the start's cost table, taken at 220 tokens, says for the same rows.
2. Measured rounds of one writer by context (M, 22 December, seven runs each: 2026-12-22_repo_review_and_experiment_plan.md:390).
   With the keys split by position each Spark searches as many keys as a context half as long has, so the round becomes that of
   half the context plus four exchanges (12 us each, 9 for packing and one more selection: C). Nothing else in a round grows
   with the context: 512 rows are read however long it is.
Run: python3 context.py > context.txt"""
import csv
import json
import os

DSV = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
F = json.load(open(f"{DSV}/data/fixed-p6.json"))
R = [r for r in csv.DictReader(open(f"{DSV}/data/requests.csv")) if r["tag"].startswith("W1/")]
CURVE = [(95.819, 33.7), (167.698, 34.3), (196.356, 34.5), (349.649, 36.0), (392.751, 36.6)]     # M: thousand tokens, ms
SPLIT = 4 * (12 + 9) / 1e3


def lerp(t, x):
    i = int(x)
    a, b = t[i - 1], t[min(i, len(t) - 1)]
    return a + (b - a) * (x - i)


def curve(k):
    """ms of a round at k thousand tokens; beyond the measured range at the nearest slope."""
    p = CURVE
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        if k <= x1 or (x1, y1) == p[-1]:
            return y0 + (y1 - y0) * (k - x0) / (x1 - x0)


if __name__ == "__main__":
    for tag in ("W1/1", "W1/2", "W1/4"):
        rows = [r for r in R if r["tag"] == tag]
        k = int(tag[3:])
        rounds = sum(int(r["rounds"]) for r in rows)
        drafted = sum(int(r["drafted"]) for r in rows)
        ms = sum(float(r["decode_s"]) for r in rows) / rounds * 1e3
        a = 1 + drafted / rounds                          # rows of a writer a round
        n = a * k                                         # rows of the window when all write
        ver = lerp(F["verify"] if k == 1 else F["verify_multi"][k - 1], n)
        dr = F["draft_narrow"][k - 1]
        left = ms - ver - dr - 0.3
        print(f"{tag}: {len(rows)} replies, {rounds} rounds, {a:.2f} rows a writer, window {n:.1f} rows: measured {ms:.2f} ms; table at 220 tokens: verify {ver:.2f} + draft {dr:.2f} + host 0.3 = {ver + dr + 0.3:.2f}; "
              f"left for all effects of the context {left:+.2f} ms, half of it less the exchanges {-left / 2 + SPLIT:+.2f}")
    slope = (CURVE[-1][1] - CURVE[0][1]) / (CURVE[-1][0] - CURVE[0][0]) * 100
    print(f"\none writer by context, M: " + ", ".join(f"{k:.0f}K {v}" for k, v in CURVE) + f"; {slope:.2f} ms per 100K tokens")
    for k in (196.356, 300, 392.751):
        print(f"  {k:4.0f}K: keys split = the search of {k / 2:.0f}K: {curve(k):.1f} -> {curve(k / 2):.1f} ms, with four exchanges {curve(k / 2) + SPLIT - curve(k):+.2f} ms ({100 * (curve(k / 2) + SPLIT - curve(k)) / curve(k):+.1f}%)")
    for k in (96, 1000):
        d = -slope * k / 200 + SPLIT
        print(f"  {k:4.0f}K: outside the measured range, at the mean slope {d:+.2f} ms")
