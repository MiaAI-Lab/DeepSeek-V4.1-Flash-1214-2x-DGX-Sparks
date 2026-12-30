"""What the search over the cached keys costs, from the live draft log of 22 December (M: data/accept-20261222.jsonl, rank 0,
older build): time from the choice of drafts to the commit = one verification window, with its rows and its place in the context.

1. Window ms by rows and context, medians of rounds with one writer.
2. A fit over all of them: a level for each row count + (a + b x rows) for each 100K tokens. b > 0: the search costs time a row.
3. The same below and above 100K: does the growth start at zero, or only where the keys no longer fit in L2?
4. What halving the keys would take off, from the fit.
Run: python3 search_live.py > search_live.txt
"""
import collections
import json
import os

import numpy as np

DSV = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
out, ask = [], None
for l in open(f"{DSV}/data/accept-20261222.jsonl"):
    d = json.loads(l)
    if d["ev"] == "choose":
        ask = d if d["windows"] == 1 and len(d["asks"]) == 1 and not d["others"] else None
    elif ask and d["r"] == ask["r"]:
        a = ask["asks"][0]
        if not d["finished"]:
            out.append((a["start"] / 1e5, d["rows"], (d["t"] - ask["t"]) / 1e6))
        ask = None
X = np.array(out)
print(f"{len(X)} rounds of one writer; context {X[:, 0].min() * 100:.0f}K to {X[:, 0].max() * 100:.0f}K")
X = X[(X[:, 1] <= 6) & (X[:, 2] < 70)]
EDGES = [0, .01, .04, .16, .32, .64, .9, 1.1, 1.8, 2.6, 3.4, 4.2, 6, 11]
print("\nmedian window, ms (rounds)")
print("context, K   " + "".join(f"{f'{r} rows':>15}" for r in range(1, 7)))
for lo, hi in zip(EDGES, EDGES[1:]):
    s = X[(X[:, 0] >= lo) & (X[:, 0] < hi)]
    if len(s):
        cells = []
        for r in range(1, 7):
            v = s[s[:, 1] == r, 2]
            cells.append(f"{np.median(v):7.2f} ({len(v):4d})" if len(v) >= 4 else f"{'-':>14}")
        print(f"{lo * 100:4.0f} to {hi * 100:4.0f} " + " ".join(cells))


def fit(s, by_row=True, note=""):
    """Robust least squares (three passes, rounds beyond 3 sd dropped)."""
    keep = np.ones(len(s), bool)
    R = sorted({int(r) for r in s[:, 1]})
    for _ in range(4):
        q = s[keep]
        A = np.column_stack([(q[:, 1] == r).astype(float) for r in R] + [q[:, 0]] + ([q[:, 0] * (q[:, 1] - 3)] if by_row else []))
        c, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        res = q[:, 2] - A @ c
        sd = np.sqrt(res @ res / max(1, len(q) - A.shape[1]))
        se = np.sqrt(np.diag(np.linalg.pinv(A.T @ A))) * sd
        full = np.column_stack([(s[:, 1] == r).astype(float) for r in R] + [s[:, 0]] + ([s[:, 0] * (s[:, 1] - 3)] if by_row else []))
        keep = np.abs(s[:, 2] - full @ c) < 3 * sd
    i = len(R)
    tail = f", {c[i + 1]:+.2f} +- {se[i + 1]:.2f} more for each row over 3" if by_row else ""
    print(f"  {note:28s} n {keep.sum():5d} of {len(s):5d}, sd {sd:.2f}: {c[i]:+.2f} +- {se[i]:.2f} ms per 100K tokens at 3 rows{tail}; levels " + ", ".join(f"{r}: {v:.1f}" for r, v in zip(R, c)))
    return c[i], (c[i + 1] if by_row else 0.0)


print("\nfits (se is that of the rounds; starts and texts add more)")
D = X[(X[:, 1] >= 2) & (X[:, 1] <= 6)]
every = fit(D[D[:, 0] > .02], note="all, 2K and more")
low = fit(D[(D[:, 0] > .02) & (D[:, 0] < 1.0)], note="2K to 100K")
high = fit(D[D[:, 0] >= .9], note="90K and more")
fit(D[D[:, 0] >= .9], by_row=False, note="90K and more, no row term")

print("\nhalving the keys, ms a window at 3 rows, four exchanges of 21 us paid")
for k, (name, sl) in ((.96, ("slope below 100K", low[0])), (.96, ("slope above 90K", high[0])), (1.96, ("slope above 90K", high[0])), (3.93, ("slope above 90K", high[0]))):
    print(f"  {k * 100:4.0f}K, {name}: {-sl * k / 2 + 0.084:+.2f}")
