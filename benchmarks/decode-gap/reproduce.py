#!/usr/bin/env python3
"""Recomputes the table of README.md from replies.csv. Usage: python3 -IB reproduce.py"""
import csv
import statistics as st
from pathlib import Path

legs = {}
with open(Path(__file__).with_name("replies.csv"), newline="") as f:
    for r in csv.DictReader(f):
        legs.setdefault((r["start"], r["setting"]), {})[int(r["reply"])] = (int(r["tokens"]), int(r["rounds"]), float(r["decode_s"]), r["token_sha256"])
controls = {k: v for k, v in legs.items() if k[0].startswith("A")}
for (start, setting), b in legs.items():
    line = f"{start}  {setting or 'off':20} {sum(v[0] for v in b.values()) / sum(v[2] for v in b.values()):6.2f} tokens/s"
    for (name, _), a in controls.items():
        if name == start:
            continue
        ms = [1000 * (b[k][2] / b[k][1] - a[k][2] / a[k][1]) for k in sorted(a.keys() & b.keys())]
        same = sum(a[k][3] == b[k][3] and a[k][1] == b[k][1] for k in a.keys() & b.keys())
        line += f"   against {name}: {st.mean(ms):+.3f} ms a round (standard error {st.stdev(ms) / len(ms) ** 0.5:.3f}), {same}/{len(ms)} equal"
    print(line)
