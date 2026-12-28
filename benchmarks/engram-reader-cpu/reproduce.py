#!/usr/bin/env python3
"""Recomputes the numbers of README.md from replies.csv. Usage: python3 -IB reproduce.py"""
import csv
import statistics as st
from pathlib import Path

legs = {}
with open(Path(__file__).with_name("replies.csv"), newline="") as f:
    for r in csv.DictReader(f):
        legs.setdefault(r["start"], {})[int(r["reply"])] = (int(r["tokens"]), int(r["rounds"]), float(r["decode_s"]), r["token_sha256"])
for name, d in legs.items():
    print(f"{name:2}  {sum(v[0] for v in d.values()) / sum(v[2] for v in d.values()):6.2f} tokens/s  {1000 * sum(v[2] for v in d.values()) / sum(v[1] for v in d.values()):6.2f} ms a round")
for a, b in (("W", "M"), ("A1", "A2")):
    x, y = legs[a], legs[b]
    ms = [1000 * (y[k][2] / y[k][1] - x[k][2] / x[k][1]) for k in sorted(x.keys() & y.keys())]
    same = sum(x[k][3] == y[k][3] and x[k][1] == y[k][1] for k in x.keys() & y.keys())
    print(f"{b} against {a}: {st.mean(ms):+.3f} ms a round (standard error {st.stdev(ms) / len(ms) ** 0.5:.3f}), {sum(v < 0 for v in ms)} of {len(ms)} faster, {same} equal")
