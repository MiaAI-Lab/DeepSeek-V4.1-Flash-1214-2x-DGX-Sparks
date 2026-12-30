#!/usr/bin/env python3
"""Recomputes the effect of every setting from main-24-starts-20261229.csv. Usage: python3 -IB on_main.py

24 starts. Each setting is on in 12 and off in 12, and any two settings are on together in 6 starts, so in "12 starts with it against
12 without it" the other settings cancel out, as long as settings do not change each other's effect. "+-" is one standard error,
from what the sum of all effects leaves unexplained.
"""
import csv
import math
import statistics as st
from pathlib import Path

with open(Path(__file__).with_name("main-24-starts-20261229.csv"), newline="") as f:
    rows = list(csv.DictReader(f, delimiter=";"))
settings = list(rows[0])[1:-4]
n = len(rows)
x = {s: [int(r[s]) for r in rows] for s in settings}
assert n == 24 and all(sum(v) == 12 for v in x.values())
assert all(sum(p * q for p, q in zip(x[a], x[b])) == 6 for a in settings for b in settings if a < b)


def effects(y):
    out = {s: st.mean(v for v, on in zip(y, x[s]) if on) - st.mean(v for v, on in zip(y, x[s]) if not on) for s in settings}
    rest = [v - st.mean(y) - sum(e * (x[s][i] - 0.5) for s, e in out.items()) for i, v in enumerate(y)]
    return out, math.sqrt(sum(r * r for r in rest) / (n - 1 - len(settings))) * 2 / math.sqrt(n)


tps = [int(r["prompt_tokens"]) / float(r["prefill_s"]) for r in rows]
ms = [float(r["ms_a_round"]) for r in rows]
(p, pe), (d, de) = effects(tps), effects(ms)
print(f"replies equal in every start: {all(r['equal_replies'] == '10' for r in rows)} (10 each)\n")
print(f"{'':50} {'prompt, tokens/s':>26} {'change':>16}   {'writing, ms a round':>20}")
for s in settings:
    on, off = (st.mean(v for v, o in zip(tps, x[s]) if o == k) for k in (1, 0))
    print(f"{s:50} {off:11,.1f} to {on:9,.1f} {100 * p[s] / off:+9.2f}% +-{100 * pe / off:.2f}   {d[s]:+8.2f} +-{de:.2f}")
