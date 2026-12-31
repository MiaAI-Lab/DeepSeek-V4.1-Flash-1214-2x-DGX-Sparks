#!/usr/bin/env python3
"""Recomputes the numbers of README.md from replies.csv. Usage: python3 -IB reproduce.py"""
import csv
import statistics as st
from pathlib import Path

starts = {}
with open(Path(__file__).with_name("replies.csv"), newline="") as f:
    for r in csv.DictReader(f):
        starts.setdefault((r["start"], r["setting"]), {})[int(r["reply"])] = (int(r["tokens"]), int(r["rounds"]), float(r["decode_s"]), r["token_sha256"])
first = next(iter(starts.values()))
ms = {k: st.mean(1000 * v[2] / v[1] for v in x.values()) for k, x in starts.items()}
groups = [{k: v for k, v in ms.items() if (k[0][0] in "AB") == ab} for ab in (True, False)]
for g in groups:
    off = [v for k, v in g.items() if not k[1]]
    for (start, setting), v in g.items():
        x = starts[start, setting]
        same = sum(x[k][1] == first[k][1] and x[k][3] == first[k][3] for k in first)
        print(f"{start}  {v:6.2f} ms a round  {v - st.mean(off):+.2f} against {len(off)} starts with it off ({min(off):.2f} to {max(off):.2f})  {same}/{len(first)} replies equal  {setting or 'off'}")
